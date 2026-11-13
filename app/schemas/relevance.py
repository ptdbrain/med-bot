"""Why a retrieved chunk was accepted or rejected as evidence (kept out of the numeric `signals`)."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class RelevanceDecision:
    chunk_id: str
    accepted: bool
    reasons: list[str]
    scores: dict[str, float] = field(default_factory=dict)
    # "provisional" until thresholds are selected on the dev split (Task 15).
    calibration_status: str = "provisional"

    def to_dict(self) -> dict:
        return {"accepted": self.accepted, "reasons": list(self.reasons), "scores": dict(self.scores)}
