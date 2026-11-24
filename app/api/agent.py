"""Agent management API with stable response and conflict semantics."""

from fastapi import APIRouter, HTTPException, Request

from app.agent.schemas import AgentRequest, AgentRunResponse, ConfirmationRequest, SourceProposalRequest
from app.agent.session_store import TraceBusy, TraceConflict
from app.api.scope import request_scope
from app.retrieval.access_scope import document_scope
from app.security.access import USER, USER_CHAT

router = APIRouter(prefix="/agent", tags=["agent"])


def service(request):
    return request.app.state.agent_service


def invoke(fn, *args, request=None):
    try:
        if request is None:
            return fn(*args)
        with document_scope(request_scope(request)):  # tools run in threads that copy this context
            return fn(*args)
    except KeyError as exc:
        raise HTTPException(404, str(exc)) from exc
    except (TraceBusy, TraceConflict, ValueError) as exc:
        message = str(exc)
        code = (
            403
            if "disabled" in message
            else (
                400
                if "invalid_public_url" in message
                else (
                    409
                    if (
                        "conflict" in message
                        or "used" in message
                        or "resumable" in message
                        or "expired" in message
                        or "manual" in message
                        or "invalid" in message
                    )
                    else 400
                )
            )
        )
        raise HTTPException(code, message) from exc


@router.get("/capabilities", dependencies=[USER])
def capabilities(request: Request):
    agent = service(request)
    return {
        "version": 1,
        "external_ingestion_enabled": agent.external_ingestion_enabled,
        "retention_seconds": agent.session_store.retention_seconds if agent.session_store else None,
        "tools": sorted(agent.registry._tools),
        "planner": type(agent.planner).__name__,
        "engine": agent.executor.engine,
    }


@router.post("/run", response_model=AgentRunResponse, dependencies=[USER_CHAT])
def run_agent(payload: AgentRequest, request: Request):
    return invoke(service(request).run, payload, request=request)


@router.post("/source-proposals", response_model=AgentRunResponse, dependencies=[USER_CHAT])
def propose(payload: SourceProposalRequest, request: Request):
    return invoke(service(request).propose_source, payload.request, payload.url, request=request)


@router.get("/{trace_id}", response_model=AgentRunResponse, dependencies=[USER])
def get_trace(trace_id: str, request: Request):
    response = service(request).get_response(trace_id)
    if response is None:
        raise HTTPException(404, "trace_not_found")
    return response


@router.post("/{trace_id}/resume", response_model=AgentRunResponse, dependencies=[USER_CHAT])
def resume(trace_id: str, request: Request):
    return invoke(service(request).resume, trace_id, request=request)


@router.post("/{trace_id}/cancel", response_model=AgentRunResponse, dependencies=[USER])
def cancel(trace_id: str, request: Request):
    response = service(request).cancel_response(trace_id)
    if response is None:
        raise HTTPException(404, "trace_not_found")
    return response


@router.post("/{trace_id}/confirm", response_model=AgentRunResponse, dependencies=[USER_CHAT])
def confirm(trace_id: str, payload: ConfirmationRequest, request: Request):
    return invoke(service(request).confirm, trace_id, payload, request=request)
