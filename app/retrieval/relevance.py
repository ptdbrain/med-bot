"""Relevance gate: decide, with readable reasons, whether a retrieved chunk is evidence for the question.

Order of evidence: a cross-encoder score (normalized logit) accepts or, when strongly negative, rejects outright —
a shared word cannot rescue it; otherwise a dense cosine above its threshold accepts (cross-language evidence
needs no shared tokens); otherwise lexical evidence must carry an entity anchor (`HbA1c`, `IL-6`, `Na+`) or cover
at least half of the meaningful query terms in the chunk text or section heading. Document titles are not
evidence: loaders derive them from file names. Thresholds come from a calibration artifact per model and are
provisional until selected on the dev split.
"""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

from app.observability import tracing
from app.retrieval.query_normalizer import normalize_query, sparse_tokens
from app.retrieval.vector_store import tokenize
from app.schemas.document import SearchResult
from app.schemas.relevance import RelevanceDecision

DEFAULT_ARTIFACT = Path(__file__).resolve().parents[2] / "configs" / "relevance" / "provisional.json"

QUESTION_STOPWORDS = {
    "about",
    "ai",
    "an",
    "and",
    "are",
    "at",
    "between",
    "bi",
    "by",
    "cac",
    "cai",
    "can",
    "cau",
    "cho",
    "co",
    "compare",
    "cua",
    "den",
    "difference",
    "do",
    "does",
    "dong",
    "dung",
    "duoc",
    "education",
    "explain",
    "for",
    "from",
    "gi",
    "giong",
    "giup",
    "gom",
    "hay",
    "hoat",
    "hoi",
    "how",
    "in",
    "is",
    "khac",
    "khong",
    "la",
    "lam",
    "lieu",
    "mot",
    "nao",
    "nay",
    "neu",
    "nghia",
    "nhau",
    "nhieu",
    "nhu",
    "nhung",
    "no",
    "noi",
    "of",
    "on",
    "sanh",
    "sao",
    "so",
    "tai",
    "the",
    "thi",
    "thong",
    "tin",
    "to",
    "toi",
    "tro",
    "trong",
    "tu",
    "va",
    "vai",
    "ve",
    "versus",
    "voi",
    "vs",
    "what",
    "when",
    "which",
    "why",
    "with",
    "xin",
}
# Kept for imports elsewhere; the active threshold comes from the calibration artifact.
SEMANTIC_RELEVANCE_THRESHOLD = 0.45
_DEFAULTS = {"reranker_accept": 0.5, "reranker_reject": 0.12, "dense_accept": 0.45, "lexical_min_coverage": 0.5}


def meaningful_query_terms(query: str) -> set[str]:
    """Topic words of a question: no scaffolding words and no single letters."""
    return {term for term in tokenize(query) if term not in QUESTION_STOPWORDS and (len(term) > 1 or term.isdigit())}


@lru_cache(maxsize=256)
def _query_features(query: str) -> tuple[frozenset[str], frozenset[str]]:
    """Topic words and entity keys of a question, computed once per question rather than once per candidate."""
    return frozenset(meaningful_query_terms(query)), frozenset(_entity_keys(query))


def _anchor_text(result: SearchResult) -> str:
    return " ".join(filter(None, (result.chunk.text, result.chunk.metadata.section_title)))


def _entity_keys(query: str) -> set[str]:
    """Folded forms of codes, ions and acronyms (FAST, ATP) in the question; plain numbers and words are not."""
    keys = set()
    for entity in normalize_query(query).entities:
        acronym = len(entity) >= 2 and entity.isalpha() and entity.isupper()
        coded = any(char.isalpha() for char in entity) and (
            any(char.isdigit() for char in entity) or entity[-1] in "+-"
        )
        if acronym or coded:
            tokens = sparse_tokens(entity)
            if tokens:
                keys.add(max(tokens, key=len))
    return keys


class RelevancePolicy:
    def __init__(
        self,
        *,
        reranker_accept: float = _DEFAULTS["reranker_accept"],
        reranker_reject: float = _DEFAULTS["reranker_reject"],
        dense_accept: float = _DEFAULTS["dense_accept"],
        lexical_min_coverage: float = _DEFAULTS["lexical_min_coverage"],
        missing_score_policy: str = "lexical",
        calibration_status: str = "provisional",
        reranker_calibrated: bool = True,
        dense_calibrated: bool = True,
    ) -> None:
        if missing_score_policy not in {"lexical", "reject"}:
            raise ValueError("missing_score_policy must be lexical or reject")
        if not 0.0 <= reranker_reject <= reranker_accept <= 1.0:
            raise ValueError("reranker thresholds must satisfy 0 <= reject <= accept <= 1")
        self.reranker_accept = reranker_accept
        self.reranker_reject = reranker_reject
        self.dense_accept = dense_accept
        self.lexical_min_coverage = lexical_min_coverage
        self.missing_score_policy = missing_score_policy
        self.calibration_status = calibration_status
        self.reranker_calibrated = reranker_calibrated
        self.dense_calibrated = dense_calibrated

    @classmethod
    def default(cls) -> RelevancePolicy:
        return _default_policy()

    @classmethod
    def from_artifact(
        cls, path: Path, *, reranker_model: str | None = None, embedding: str | None = None
    ) -> RelevancePolicy:
        data = json.loads(resolve_artifact(path).read_text(encoding="utf-8"))
        defaults = {**_DEFAULTS, **(data.get("default") or {})}
        rerankers = data.get("rerankers") or {}
        embeddings = data.get("embeddings") or {}
        reranker = rerankers.get(reranker_model, {}) if reranker_model else {}
        dense = embeddings.get(embedding, {}) if embedding else {}
        return cls(
            reranker_accept=float(reranker.get("accept", defaults["reranker_accept"])),
            reranker_reject=float(reranker.get("reject", defaults["reranker_reject"])),
            dense_accept=float(dense.get("accept", defaults["dense_accept"])),
            lexical_min_coverage=float(defaults["lexical_min_coverage"]),
            missing_score_policy=str(data.get("missing_score_policy", "lexical")),
            calibration_status=str(data.get("calibration_status", "provisional")),
            reranker_calibrated=reranker_model is None or reranker_model in rerankers,
            dense_calibrated=embedding is None or embedding in embeddings,
        )

    def describe(self) -> dict:
        return {
            "calibration_status": self.calibration_status,
            "missing_score_policy": self.missing_score_policy,
            "thresholds": {
                "reranker_accept": self.reranker_accept,
                "reranker_reject": self.reranker_reject,
                "dense_accept": self.dense_accept,
                "lexical_min_coverage": self.lexical_min_coverage,
            },
        }

    def evaluate(self, query: str, result: SearchResult) -> RelevanceDecision:
        terms, entities = _query_features(query)
        anchor_tokens = set(tokenize(_anchor_text(result)))
        overlap = terms & anchor_tokens
        coverage = len(overlap) / len(terms) if terms else 0.0
        scores = {"lexical_coverage": round(coverage, 6)}
        reasons: list[str] = []

        def decide(accepted: bool, *why: str) -> RelevanceDecision:
            return RelevanceDecision(result.chunk.chunk_id, accepted, [*reasons, *why], scores, self.calibration_status)

        reranker = result.signals.get("reranker_score")
        dense = result.signals.get("semantic_score")
        if reranker is not None:
            scores["reranker_score"] = float(reranker)
            flags = () if self.reranker_calibrated else ("uncalibrated_model",)
            if reranker >= self.reranker_accept:
                return decide(True, "reranker_accept", *flags)
            if reranker <= self.reranker_reject:
                return decide(False, "reranker_strong_negative", *flags)
            reasons.append("reranker_uncertain")
        if dense is not None:
            scores["dense_cosine"] = float(dense)
            if dense >= self.dense_accept:
                return decide(True, "dense_accept", *(() if self.dense_calibrated else ("uncalibrated_model",)))
        if not terms:  # only model scores can accept a question without topic words
            return decide(False, "no_query_terms")
        if reranker is None and dense is None and self.missing_score_policy == "reject":
            return decide(False, "missing_model_score")
        if entities and entities & set(sparse_tokens(_anchor_text(result))):
            return decide(True, "entity_anchor")
        if coverage >= self.lexical_min_coverage:
            return decide(True, "lexical_coverage")
        return decide(False, "lexical_coverage_low" if overlap else "no_lexical_anchor")

    @tracing.traced("relevance")
    def decisions(self, query: str, results: list[SearchResult]) -> list[RelevanceDecision]:
        return [self.evaluate(query, result) for result in results]

    @tracing.traced("relevance")
    def filter(self, query: str, results: list[SearchResult]) -> list[SearchResult]:
        return [result for result in results if self.evaluate(query, result).accepted]


def resolve_artifact(path: Path) -> Path:
    """A relative artifact path is looked up in the working directory, then in the repository."""
    path = Path(path)
    if path.is_absolute() or path.exists():
        return path
    return DEFAULT_ARTIFACT.parents[2] / path


@lru_cache(maxsize=1)
def _default_policy() -> RelevancePolicy:
    return RelevancePolicy.from_artifact(DEFAULT_ARTIFACT)


def filter_relevant_results(
    query: str, results: list[SearchResult], policy: RelevancePolicy | None = None
) -> list[SearchResult]:
    """Compatibility wrapper: keep only accepted results."""
    return (policy or RelevancePolicy.default()).filter(query, results)
