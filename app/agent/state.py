"""Run-local execution state; deliberately not a session or persistent memory store."""

from dataclasses import dataclass, field

from app.agent.schemas import EvidenceSource


@dataclass
class ExecutionState:
    evidence: dict[str, EvidenceSource] = field(default_factory=dict)
    step_sources: dict[str, list[str]] = field(default_factory=dict)
