"""MIRAGE (Xiong et al., ACL Findings 2024) run against this system: loading, corpus, scoring.

MIRAGE holds multiple-choice questions and no corpus. Its two literature sets (PubMedQA*, BioASQ-Y/N) come with their
source texts in `rawdata/`, so a closed corpus is built from those: every PubMedQA* abstract (without its conclusion)
and every BioASQ gold snippet, the other question types included as distractors. The gold document of every question
is in that corpus, so the results are not comparable with the MIRAGE leaderboard (full PubMed, textbooks, Wikipedia).

The official scorer reads a missing answer as "A". Here a question without an answer is wrong; the official reading
is reported next to it. The data stays outside the repository and is never used to tune anything.
"""

from __future__ import annotations

import json
import random
import time
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import requests

from app.evaluation.metrics import proportion, sign_test
from app.llm.base import LLMUnavailable
from app.schemas.document import SearchResult

DATASETS = ("mmlu", "medqa", "medmcqa", "pubmedqa", "bioasq")
LITERATURE = ("pubmedqa", "bioasq")  # the sets whose source texts are in the repository
ARMS = ("closed_book", "rag", "gate")


@dataclass(frozen=True)
class Question:
    dataset: str
    qid: str
    text: str
    options: dict[str, str]
    answer: str
    gold: tuple[str, ...] = ()  # PMIDs of the gold documents that are in the corpus


def _read(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def load_questions(root: Path, corpus: dict[str, str] | None = None) -> list[Question]:
    questions = []
    for dataset, rows in _read(root / "benchmark.json").items():
        for qid, row in rows.items():
            gold = tuple(str(pmid) for pmid in row.get("PMID", []) if corpus is not None and str(pmid) in corpus)
            questions.append(Question(dataset, qid, row["question"], row["options"], row["answer"], gold))
    return questions


def build_corpus(root: Path) -> dict[str, str]:
    """PMID -> source text. Conclusions (`LONG_ANSWER`), ideal/exact answers and questions are left out."""
    parts: dict[str, list[str]] = {}
    for pmid, row in _read(root / "rawdata" / "pubmedqa" / "data" / "test_set.json").items():
        parts[str(pmid)] = [text.strip() for text in row["CONTEXTS"]]
    for path in sorted((root / "rawdata" / "bioasq").glob("Task*/*.json")):
        for row in _read(path)["questions"]:
            for snippet in row.get("snippets", []):
                pmid = snippet["document"].rstrip("/").rsplit("/", 1)[-1]
                parts.setdefault(pmid, []).append(snippet["text"].strip())
    return {pmid: text for pmid, texts in parts.items() if (text := "\n\n".join(dict.fromkeys(filter(None, texts))))}


def sample(questions: list[Question], dataset: str, size: int, *, seed: int) -> list[Question]:
    pool = sorted((q for q in questions if q.dataset == dataset), key=lambda q: q.qid)
    return random.Random(f"{seed}:{dataset}").sample(pool, min(size, len(pool)))


def guardrail_report(questions: list[Question], guardrails) -> dict:
    """How many exam and research questions the safety filter refuses before retrieval."""
    report = {}
    for dataset in DATASETS:
        rows = [q for q in questions if q.dataset == dataset]
        warnings = Counter(guardrails.check(q.text).safety_warning for q in rows)
        warnings.pop(None, None)
        report[dataset] = {"blocked": proportion(sum(warnings.values()), len(rows)), "by_warning": dict(warnings)}
    return report


# --- Generation arms ---------------------------------------------------------------------------------------------

SYSTEM = "You are a helpful medical expert. Choose the single best option for the question. Answer in JSON."
SYSTEM_RAG = (
    "You are a helpful medical expert. Choose the single best option for the question, using the relevant documents. "
    "Answer in JSON."
)

SYSTEM_READ = "Name the option that the given answer to the question chose. Use only that answer. Reply in JSON."


@dataclass(frozen=True)
class Choice:
    letter: str | None
    seconds: float
    prompt_tokens: int | None
    completion_tokens: int | None


class OllamaChooser:
    """Picks one option letter, with or without documents. No reasoning text is asked for."""

    def __init__(self, base_url: str, model: str, *, num_ctx: int = 8192, timeout: int = 300, session=None) -> None:
        self.url = f"{base_url.rstrip('/')}/api/chat"
        self.model, self.num_ctx, self.timeout = model, num_ctx, timeout
        self.session = session or requests.Session()

    def read(self, question: Question, text: str) -> str | None:
        """The option a finished answer chose."""
        return self._ask(question, f"Answer to the question: {text}", SYSTEM_READ).letter

    def choose(self, question: Question, contexts: list[SearchResult]) -> Choice:
        documents = "\n\n".join(f"[{i}] {result.chunk.text}" for i, result in enumerate(contexts, 1))
        return self._ask(
            question, f"Relevant documents:\n{documents}" if contexts else "", SYSTEM_RAG if contexts else SYSTEM
        )

    def _ask(self, question: Question, before: str, system: str) -> Choice:
        options = "\n".join(f"{letter}. {text}" for letter, text in question.options.items())
        prompt = f"Question: {question.text}\n\nOptions:\n{options}"
        if before:
            prompt = f"{before}\n\n{prompt}"
        payload = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": prompt},
            ],
            "stream": False,
            "think": False,
            "format": {
                "type": "object",
                "properties": {"answer_choice": {"type": "string", "enum": list(question.options)}},
                "required": ["answer_choice"],
            },
            "options": {"temperature": 0, "seed": 0, "num_predict": 24, "num_ctx": self.num_ctx},
        }
        started = time.perf_counter()
        try:
            response = self.session.post(self.url, json=payload, timeout=self.timeout)
            response.raise_for_status()
            body = response.json()
        except (requests.RequestException, ValueError) as exc:
            raise LLMUnavailable(f"Ollama model '{self.model}' did not answer: {exc}") from exc
        try:
            letter = json.loads(body["message"]["content"]).get("answer_choice")
        except (ValueError, KeyError, AttributeError):
            letter = None
        return Choice(
            letter if letter in question.options else None,
            time.perf_counter() - started,
            body.get("prompt_eval_count"),
            body.get("eval_count"),
        )


def gated_choice(question: Question, packed, llm, guardrails, verifier, read) -> dict:
    """The answer path of `/chat` in the strict policy: guardrail, structured draft, validation, claim support.

    The question is sent as a user would type it: no options and no format instruction (a one-word answer such as
    "Có" leaves the support check nothing to check). `read(question, text)` then names the option the accepted text
    chose.
    """
    from app.rag.answer_service import AnswerService

    if not guardrails.check(question.text).allowed:
        return {"letter": None, "status": "blocked"}
    if not packed.items:
        return {"letter": None, "status": "no_context"}
    service = AnswerService(llm, guardrails, verifier=verifier, policy="strict")
    outcome = service.attempt(question.text, packed, trace_id=f"mirage-{question.qid}")
    row = {"generations": outcome.generations, "dropped": len(outcome.dropped)}
    if outcome.draft is None:
        return {**row, "letter": None, "status": "abstained", "errors": outcome.errors}
    text = " ".join([outcome.draft.short_answer, *(claim.text for claim in outcome.draft.claims)])
    letter = read(question, text)
    return {**row, "letter": letter, "status": "answered" if letter else "unreadable", "answer_text": text}


# --- Scoring -----------------------------------------------------------------------------------------------------


def _correct(row: dict) -> bool:
    return row["letter"] == row["answer"]


def score(rows: list[dict]) -> dict:
    """Accuracy over every question asked: no answer is a wrong answer. Provider errors are left out and counted."""
    asked = [row for row in rows if row["status"] != "error"]
    answered = [row for row in asked if row["status"] in {"answered", "unreadable"}]
    return {
        "accuracy": proportion(sum(map(_correct, asked)), len(asked)),
        "answered": proportion(len(answered), len(asked)),
        "accuracy_when_answered": proportion(sum(map(_correct, answered)), len(answered)),
        # MIRAGE's `locate_answer` returns "A" when it finds no answer.
        "official_scorer_accuracy": proportion(
            sum((row["letter"] or "A") == row["answer"] for row in asked), len(asked)
        ),
        "status": dict(Counter(row["status"] for row in rows)),
        "errors": len(rows) - len(asked),
    }


def _paired(rows: list[dict], first: str, second: str) -> dict:
    by_arm = {
        arm: {row["qid"]: row for row in rows if row["arm"] == arm and row["status"] != "error"}
        for arm in (first, second)
    }
    shared = sorted(by_arm[first].keys() & by_arm[second].keys())
    values = [[float(_correct(by_arm[arm][qid])) for qid in shared] for arm in (first, second)]
    return {**sign_test(*values), "cases": len(shared)}


def generation_report(rows: list[dict], answer_counts: dict[str, dict[str, int]]) -> dict:
    datasets = {}
    for dataset in [name for name in DATASETS if any(row["dataset"] == name for row in rows)]:
        mine = [row for row in rows if row["dataset"] == dataset]
        arms = [arm for arm in ARMS if any(row["arm"] == arm for row in mine)]
        letter, count = Counter(answer_counts[dataset]).most_common(1)[0]
        datasets[dataset] = {
            "arms": {arm: score([row for row in mine if row["arm"] == arm]) for arm in arms},
            "paired": {
                f"{first} vs {second}": _paired(mine, first, second)
                for first, second in (("rag", "closed_book"), ("gate", "rag"))
                if first in arms and second in arms
            },
            "always_most_common": {
                "letter": letter,
                "share_in_full_dataset": round(count / sum(answer_counts[dataset].values()), 4),
            },
        }
    return {"datasets": datasets}
