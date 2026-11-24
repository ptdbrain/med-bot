"""Durable orchestration with checkpointed read-only tools and separate approvals."""

from __future__ import annotations

import hashlib
import json
from uuid import uuid4

from pydantic import ValidationError

from app.agent.composer import AnswerComposer
from app.agent.confirmation import ConfirmationManager
from app.agent.content import redact_value
from app.agent.engine import create_executor
from app.agent.external_sources import ExternalSourceAdapter, validate_public_url
from app.agent.observability import agent_event
from app.agent.planner import AgentPlanner
from app.agent.policy import validate_request
from app.agent.schemas import (
    AgentPlan,
    AgentRequest,
    AgentRunResponse,
    AgentSource,
    AgentTrace,
    PendingAction,
    verification_method,
)
from app.agent.session_store import TERMINAL, TraceBusy, TraceConflict, request_fingerprint
from app.agent.tools.evidence_tools import CompareSourcesTool, SummarizeEvidenceTool
from app.agent.tools.registry import ToolRegistry
from app.agent.tools.retrieval_tools import RetrieveTool, SearchDocumentsTool
from app.agent.verifier import draft_from_trace, verify_claims
from app.llm.mock_llm import INSUFFICIENT_CONTEXT_MESSAGE
from app.observability import tracing
from app.safety.medical_guardrails import MedicalGuardrails
from app.safety.pii_redaction import redact_pii


class AgentService:
    def __init__(
        self,
        rag_service,
        registry=None,
        planner=None,
        composer=None,
        session_store=None,
        external_adapter=None,
        external_ingestion_enabled=None,
        engine=None,
    ):
        self.guardrails = MedicalGuardrails()
        self.session_store = session_store
        settings = getattr(rag_service, "settings", None)
        self.registry = registry or ToolRegistry(
            [
                RetrieveTool(rag_service),
                SearchDocumentsTool(rag_service),
                CompareSourcesTool(),
                SummarizeEvidenceTool(
                    rag_service.llm,
                    getattr(rag_service, "generation_context", None),
                    timeout_seconds=getattr(settings, "agent_answer_timeout_seconds", None),
                ),
            ]
        )
        self.planner = planner or AgentPlanner()
        self.executor = create_executor(engine or getattr(settings, "agent_engine", "native"), self.registry)
        self.composer = composer or AnswerComposer(self.guardrails)
        self.external_ingestion_enabled = (
            getattr(getattr(rag_service, "settings", None), "agent_external_ingestion_enabled", False)
            if external_ingestion_enabled is None
            else external_ingestion_enabled
        )
        self.external_adapter = external_adapter or (
            ExternalSourceAdapter(rag_service) if self.external_ingestion_enabled else None
        )
        self._rag_service = rag_service
        if self.session_store is not None:
            self.session_store.delete_expired()

    def _safe_request(self, request):
        return request.model_copy(update={"question": redact_pii(request.question)})

    def _safety_response(self, request, safety):
        # Check safety before idempotency or preferences; never cache/replay a prior
        # educational answer in response to a new emergency.
        trace = AgentTrace(session_id=request.session_id)
        trace.fail(safety.safety_warning or "unsafe_request", blocked=True)
        response = AgentRunResponse(answer=safety.message or "", trace=trace, safety_warning=safety.safety_warning)
        if self.session_store is not None:
            safe = request.model_copy(
                update={
                    "question": "[blocked medical request]",
                    "idempotency_key": None,
                    "preferences": None,
                    "remember_preferences": False,
                }
            )
            self.session_store.save(trace, request=safe)
            self.session_store.save(trace, response=response)
        agent_event("safety_blocked", trace)
        return response

    def _plan(self, request, trace):
        preferences = request.preferences.model_dump() if request.preferences else {}
        if not preferences and self.session_store is not None and request.session_id:
            preferences = self.session_store.get_preferences(request.session_id)
        if request.remember_preferences and self.session_store is not None:
            self.session_store.remember_preferences(request.session_id, preferences)
        trace.learning_preferences = preferences
        plan = self.planner.plan(request.question)
        plan = AgentPlan.model_validate(redact_value(plan.model_dump()))
        if plan.answer_style == "definition" and preferences.get("preferred_style"):
            plan.answer_style = preferences["preferred_style"]
        return validate_request(request, plan)

    def run(self, request: AgentRequest) -> AgentRunResponse:
        safety = self.guardrails.check(request.question)
        if not safety.allowed:
            return self._safety_response(request, safety)
        request = self._safe_request(request)
        trace = AgentTrace(session_id=request.session_id)
        if self.session_store is not None:
            record, created = self.session_store.create_run(trace, request, request_fingerprint(request))
            if not created:
                return self._stored_response(record)
            trace = record.trace
        agent_event("run_created", trace)
        try:
            trace.plan = self._plan(request, trace)
        except (ValidationError, ValueError, TypeError, AttributeError):
            trace.fail("invalid_plan", blocked=True)
            return self._finish(trace, self.guardrails.with_disclaimer("Không thể tạo kế hoạch hợp lệ."))
        except (RuntimeError, OSError, KeyError):
            trace.fail("planner_failed")
            return self._finish(trace, self.guardrails.with_disclaimer("Không thể tạo kế hoạch lúc này."))
        if self.session_store is not None:
            self.session_store.save(trace)
        return self._execute(trace, request)

    def _execute(self, trace, request):
        settings = getattr(self._rag_service, "settings", None)
        with tracing.trace(
            "agent",
            listeners=getattr(self._rag_service, "trace_listeners", None),
            price_input_per_mtok=getattr(settings, "llm_price_input_per_mtok", 0.0),
            price_output_per_mtok=getattr(settings, "llm_price_output_per_mtok", 0.0),
            engine=self.executor.engine,
            plan_steps=len(trace.plan.steps),
            run_id=trace.trace_id,
        ) as active:
            response = self._execute_traced(trace, request)
            active.score("agent_completed", response.trace.status == "completed")
            active.score("answered", bool(response.sources))
            return response

    def _execute_traced(self, trace, request):
        owner = uuid4().hex
        if self.session_store is not None:
            record = self.session_store.claim(trace.trace_id, owner, request.max_duration_seconds + 30)
            trace = record.trace

        def checkpoint(current):
            if self.session_store is not None:
                self.session_store.save(current, owner=owner)
            agent_event("checkpoint", current)

        cancelled = (
            (lambda: self.session_store.is_cancelled(trace.trace_id)) if self.session_store is not None else None
        )
        try:
            trace = self.executor.run(
                trace.plan, request=request, trace=trace, on_checkpoint=checkpoint, is_cancelled=cancelled
            )
            if self.session_store is not None and self.session_store.is_cancelled(trace.trace_id):
                return self.get_response(trace.trace_id)
            return self._render(trace, request, owner=owner)
        except TraceConflict:
            record = self.session_store.get_record(trace.trace_id) if self.session_store is not None else None
            if record and record.trace.status == "cancelled":
                return self._stored_response(record)
            raise
        finally:
            if self.session_store is not None:
                self.session_store.release(trace.trace_id, owner)

    def _render(self, trace, request, *, owner=None):
        if trace.status != "completed":
            if trace.status == "cancelled":
                message = "Tác vụ đã được hủy. Kết quả đến muộn sẽ không được sử dụng."
            elif "insufficient_comparison_evidence" in trace.errors:
                message = INSUFFICIENT_CONTEXT_MESSAGE
            elif trace.status == "blocked":
                message = "Không thể chạy kế hoạch với các giới hạn hoặc công cụ được phép."
            else:
                message = "Không thể hoàn tất tác vụ trong giới hạn hoặc với các công cụ hiện có."
            return self._finish(trace, self.guardrails.with_disclaimer(message), owner=owner)
        draft = draft_from_trace(trace)
        claims = draft.claims
        with tracing.span("agent.verify", claims=len(claims)):
            verification = verify_claims(claims, trace)
        with tracing.span("agent.compose"):
            answer = self.composer.compose(
                request.question,
                claims,
                trace,
                short_answer=draft.short_answer,
                answer_style=trace.plan.answer_style,
            )
        used = (
            {key for claim in claims for key in claim.source_ids}
            if verification.valid and INSUFFICIENT_CONTEXT_MESSAGE not in answer
            else set()
        )
        sources = {}
        for result in trace.tool_results:
            if result.tool_name == "retrieve" and result.ok:
                for row in result.observation.get("results", []):
                    if row["chunk_id"] in used:
                        meta = row["metadata"]
                        sources.setdefault(
                            row["chunk_id"],
                            AgentSource(
                                chunk_id=row["chunk_id"],
                                score=row["score"],
                                **{
                                    key: meta[key]
                                    for key in ("title", "source_path", "source_type", "page_number", "section_title")
                                },
                            ),
                        )
        rejected = draft.rejected or (claims and not verification.valid)
        if rejected and "draft_verification_failed" not in trace.errors:
            trace.errors.append("draft_verification_failed")
        public = self._public_trace(trace, len(claims) if verification.valid else 0, verification.valid)
        response = AgentRunResponse(
            answer=answer,
            trace=public,
            sources=list(sources.values()),
            verification_method=verification_method(draft.verifier),
        )
        if self.session_store is not None:
            # After verification, replace transient draft checkpoints with their public form.
            self.session_store.save(public, response=response, owner=owner)
        agent_event("run_finished", public)
        return response

    def _finish(self, trace, answer, *, owner=None):
        public = self._public_trace(trace, 0, False)
        response = AgentRunResponse(answer=answer, trace=public)
        if self.session_store is not None:
            self.session_store.save(public, response=response, owner=owner)
        agent_event("run_finished", public)
        return response

    @staticmethod
    def _public_trace(trace, claim_count=0, valid=False):
        public = trace.model_copy(deep=True)
        for result in public.tool_results:
            if result.tool_name == "summarize_evidence":
                # The draft is transient: only its verified text is shown, as the answer.
                for key in ("short_answer", "claims", "summary"):
                    result.observation.pop(key, None)
                result.observation.setdefault("verified_claim_count", claim_count)
                result.observation.setdefault("draft_verified", valid)
        return public

    def _stored_response(self, record):
        trace = self._public_trace(record.trace)
        if trace.status == "running" and (
            not record.lease_owner or (record.lease_until or 0) <= self.session_store.clock()
        ):
            if record.action_state == "executing":
                trace.status = "failed"
                trace.errors.append("external_action_outcome_uncertain")
            else:
                trace.status = "interrupted"
        if record.response is not None:
            return record.response.model_copy(update={"trace": trace}, deep=True)
        messages = {
            "cancelled": "Tác vụ đã được hủy. Không chạy tiếp các bước còn lại.",
            "interrupted": "Tác vụ bị gián đoạn; có thể tiếp tục các bước chỉ đọc chưa hoàn thành.",
            "running": "Tác vụ đang chạy.",
            "planned": "Kế hoạch đã được lưu.",
            "awaiting_confirmation": "Cần xác nhận nguồn bên ngoài trước khi tải và lập chỉ mục.",
            "failed": "Tác vụ không hoàn tất. Kiểm tra trạng thái trước khi thử một tác vụ mới.",
            "blocked": "Tác vụ bị chặn theo chính sách.",
            "completed": "Tác vụ đã thực thi; kết quả chưa được hoàn tất.",
        }
        response = AgentRunResponse(answer=self.guardrails.with_disclaimer(messages[trace.status]), trace=trace)
        if trace.status == "awaiting_confirmation" and record.confirmation:
            response.pending_action = self._pending_action(record)
        return response

    def _confirmation_manager(self):
        return ConfirmationManager(self.session_store.get_secret(), clock=self.session_store.clock)

    @staticmethod
    def _action_hash(trace, request, confirmation):
        bound = {key: value for key, value in confirmation.items() if key not in {"plan_hash", "execution_owner"}}
        payload = {"plan": trace.plan.model_dump(), "request": request.model_dump(), "action": bound}
        return hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()).hexdigest()

    def _pending_action(self, record):
        values = record.confirmation
        token = self._confirmation_manager().issue(
            record.trace.trace_id,
            values["plan_hash"],
            "ingest_url:" + values["action_id"],
            expires_at=values["expires_at"],
        )
        return PendingAction(
            **{key: values[key] for key in ("action_id", "kind", "url", "reason", "scope", "plan_hash", "expires_at")},
            confirmation_token=token,
            enabled=self.external_ingestion_enabled,
        )

    def propose_source(self, request, url):
        safety = self.guardrails.check(request.question)
        if not safety.allowed:
            return self._safety_response(request, safety)
        if self.session_store is None:
            raise TraceConflict("persistence_not_configured")
        # Validate syntax here; DNS and network access occur only after approval.
        url = validate_public_url(url)
        request = self._safe_request(request)
        trace = AgentTrace(session_id=request.session_id)
        fingerprint = request_fingerprint(request, url=url)
        if request.idempotency_key:
            existing = self.session_store.get_by_idempotency(request.idempotency_key)
            if existing:
                record = self.session_store.get_record(existing.trace_id)
                if record.fingerprint != fingerprint:
                    raise TraceConflict("idempotency_key_conflict")
                return self._stored_response(record)
        trace.plan = self._plan(request, trace)
        trace.status = "awaiting_confirmation"
        action = {
            "action_id": uuid4().hex,
            "kind": "ingest_url",
            "url": url,
            "reason": "Bổ sung nguồn học tập do người dùng cung cấp.",
            "scope": "Tải một URL công khai và lập chỉ mục nội dung văn bản.",
            "expires_at": self.session_store.clock() + 300,
        }
        action["plan_hash"] = self._action_hash(trace, request, action)
        record, _ = self.session_store.create_run(trace, request, fingerprint, confirmation=action)
        agent_event("source_proposed", record.trace)
        return self._stored_response(record)

    def confirm(self, trace_id, confirmation):
        if self.session_store is None:
            raise TraceConflict("persistence_not_configured")
        record = self.session_store.get_record(trace_id)
        if record is None:
            raise KeyError("trace_not_found")
        action = record.confirmation
        if record.trace.status != "awaiting_confirmation" or record.action_state != "pending" or not action:
            raise TraceConflict("confirmation_already_used_or_trace_changed")
        if action["expires_at"] <= self.session_store.clock():
            raise TraceConflict("confirmation_expired")
        digest = self._action_hash(record.trace, record.request, action)
        if (
            confirmation.plan_hash != digest
            or action["plan_hash"] != digest
            or not self._confirmation_manager().verify(
                confirmation.token, trace_id, digest, "ingest_url:" + action["action_id"]
            )
        ):
            raise TraceConflict("confirmation_invalid_or_plan_changed")
        if not confirmation.approve:
            return self.cancel_response(trace_id)
        if not self.external_ingestion_enabled:
            raise TraceConflict("external_ingestion_disabled")
        if self.external_adapter is None:
            raise TraceConflict("external_ingestion_adapter_not_configured")
        owner = uuid4().hex
        record = self.session_store.authorize_action(trace_id, record.trace.version, owner, 120)
        agent_event("external_action_started", record.trace)
        try:
            self.external_adapter.ingest(action["url"])
        except (OSError, RuntimeError, ValueError):
            # Providers may fail after a write. Persist uncertainty without leaking their error text.
            record = self.session_store.finish_action(
                trace_id, owner, success=False, result={"error": "external_action_outcome_uncertain"}
            )
            return self._stored_response(record)
        record = self.session_store.finish_action(trace_id, owner, success=True, result={"status": "indexed"})
        agent_event("external_action_finished", record.trace)
        if record.trace.status == "cancelled":
            return self._stored_response(record)
        return self._execute(record.trace, record.request)

    def get_response(self, trace_id):
        if self.session_store is None:
            return None
        self.session_store.delete_expired()
        record = self.session_store.get_record(trace_id)
        return self._stored_response(record) if record else None

    def get_trace(self, trace_id):
        response = self.get_response(trace_id)
        return response.trace if response else None

    def resume(self, trace_id):
        if self.session_store is None:
            raise TraceConflict("persistence_not_configured")
        record = self.session_store.get_record(trace_id)
        if record is None:
            raise KeyError("trace_not_found")
        if record.request is None or record.trace.plan is None:
            raise TraceConflict("trace_has_no_resumable_checkpoint")
        safety = self.guardrails.check(record.request.question)
        if not safety.allowed:
            return self._safety_response(record.request, safety)
        if record.action_state in {"executing", "uncertain"}:
            raise TraceConflict("external_action_requires_manual_review")
        if record.trace.status == "completed" and record.response is None:
            if record.lease_owner and (record.lease_until or 0) > self.session_store.clock():
                raise TraceBusy("trace_already_running")
            return self._render(record.trace, record.request)
        if record.trace.status in TERMINAL or record.trace.status == "awaiting_confirmation":
            raise TraceConflict("trace_not_resumable")
        return self._execute(record.trace, record.request)

    def cancel_response(self, trace_id):
        if self.session_store is None:
            return None
        record = self.session_store.cancel(trace_id)
        if record is None:
            return None
        agent_event("run_cancelled", record.trace)
        return self._stored_response(record)

    def cancel(self, trace_id):
        response = self.cancel_response(trace_id)
        return response.trace if response else None

    def close(self):
        self.registry.close()
        if self.session_store is not None:
            self.session_store.close()
