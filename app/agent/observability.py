"""Small structured audit events; questions, documents, URLs and tokens are excluded."""

import json
import logging

logger = logging.getLogger("medtutor.agent")


def agent_event(event, trace, *, tool=None):
    logger.info(
        json.dumps(
            {
                "event": event,
                "trace_id": trace.trace_id,
                "status": trace.status,
                "version": trace.version,
                "step_id": trace.current_step_id,
                "tool": tool,
                "tool_calls": trace.tool_call_count,
                "steps": trace.step_count,
                "elapsed_ms": trace.budget.get("elapsed_ms", 0),
            },
            ensure_ascii=False,
            sort_keys=True,
        )
    )
