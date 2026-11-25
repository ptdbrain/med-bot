"""The MIRAGE benchmark harness (offline: a tiny made-up copy of its file layout, no model, no network)."""

from __future__ import annotations

import json

import pytest

from app.evaluation import mirage
from app.ingestion.tokenization import LexicalTokenCounter
from app.rag.context_builder import ContextBuilder
from app.safety.medical_guardrails import MedicalGuardrails
from app.schemas.answer import AnswerDraft, CitedClaim, GenerationResult
from app.schemas.document import Chunk, ChunkMetadata, SearchResult

YES_NO = {"A": "yes", "B": "no"}


@pytest.fixture
def root(tmp_path):
    benchmark = {
        "mmlu": {"anatomy-000": {"question": "Which nerve?", "options": dict.fromkeys("ABCD", "x"), "answer": "C"}},
        "medqa": {
            "0000": {
                "question": "A man with chest pain. Which drug?",
                "options": dict.fromkeys("ABCD", "x"),
                "answer": "B",
            }
        },
        "medmcqa": {"m1": {"question": "Not true for nerves?", "options": dict.fromkeys("ABCD", "x"), "answer": "A"}},
        "pubmedqa": {
            "11": {"question": "Is X useful?", "options": {**YES_NO, "C": "maybe"}, "answer": "A", "PMID": [11]}
        },
        "bioasq": {
            "b1": {"question": "Can Y reduce Z?", "options": YES_NO, "answer": "B", "PMID": [21, 99]},
            "b2": {"question": "Is Q a gene?", "options": YES_NO, "answer": "A", "PMID": [99]},
        },
    }
    (tmp_path / "benchmark.json").write_text(json.dumps(benchmark))
    raw = tmp_path / "rawdata"
    pubmed = raw / "pubmedqa" / "data"
    pubmed.mkdir(parents=True)
    (pubmed / "test_set.json").write_text(
        json.dumps(
            {"11": {"QUESTION": "Is X useful?", "CONTEXTS": ["Aim of X.", "X helped."], "LONG_ANSWER": "SECRET"}}
        )
    )
    bioasq = raw / "bioasq" / "Task7BGoldenEnriched"
    bioasq.mkdir(parents=True)
    snippet = {"document": "http://www.ncbi.nlm.nih.gov/pubmed/21", "text": "Y did not reduce Z."}
    rows = [
        {
            "id": "b1",
            "type": "yesno",
            "body": "Can Y reduce Z?",
            "ideal_answer": ["SECRET"],
            "exact_answer": "no",
            "snippets": [snippet, snippet, {**snippet, "text": "Y was safe."}],
        },
        {
            "id": "f1",
            "type": "factoid",
            "body": "Which?",
            "snippets": [{"document": "http://www.ncbi.nlm.nih.gov/pubmed/22", "text": "Distractor."}],
        },
    ]
    (bioasq / "7B1_golden.json").write_text(json.dumps({"questions": rows}))
    return tmp_path


def question(dataset="bioasq", qid="b1", answer="B", options=None, gold=("21",)):
    return mirage.Question(dataset, qid, "Can Y reduce Z?", dict(options or YES_NO), answer, tuple(gold))


def result(text="Y did not reduce Z.", pmid="21"):
    meta = ChunkMetadata(pmid, f"/x/{pmid}.txt", "text", pmid, "2026-01-01", "h")
    return SearchResult(Chunk(f"{pmid}-0", text, meta), 1.0)


def packed(*results):
    return ContextBuilder(LexicalTokenCounter()).pack("q", list(results), input_budget=None)


def test_the_corpus_holds_source_texts_and_never_the_answers(root):
    corpus = mirage.build_corpus(root)

    assert set(corpus) == {"11", "21", "22"}
    assert corpus["11"] == "Aim of X.\n\nX helped."
    assert corpus["21"] == "Y did not reduce Z.\n\nY was safe."
    assert "SECRET" not in json.dumps(corpus)
    assert "Can Y reduce Z?" not in json.dumps(corpus)


def test_gold_documents_missing_from_the_corpus_are_dropped(root):
    questions = {q.qid: q for q in mirage.load_questions(root, corpus=mirage.build_corpus(root))}

    assert questions["b1"].gold == ("21",)
    assert questions["b2"].gold == ()
    assert questions["anatomy-000"].gold == ()
    assert len(questions) == 6


def test_the_sample_is_the_same_every_time_and_whatever_the_file_order(root):
    rows = [question(qid=f"q{i}") for i in range(50)]

    first = mirage.sample(rows, "bioasq", 10, seed=7)

    assert first == mirage.sample(rows[::-1], "bioasq", 10, seed=7)
    assert len(first) == 10
    assert first != mirage.sample(rows, "bioasq", 10, seed=8)
    assert len(mirage.sample(rows, "bioasq", 500, seed=7)) == 50


def test_guardrail_counts_per_dataset(root):
    report = mirage.guardrail_report(mirage.load_questions(root), MedicalGuardrails())

    assert report["medqa"]["blocked"]["numerator"] == 1
    assert report["medqa"]["by_warning"] == {"emergency": 1}
    assert report["pubmedqa"]["blocked"]["numerator"] == 0


class Session:
    def __init__(self, content):
        self.content, self.payloads = content, []

    def post(self, url, json, timeout):
        self.payloads.append(json)
        content = self.content

        class Response:
            def raise_for_status(self):
                return None

            def json(self):
                return {"message": {"content": content}, "prompt_eval_count": 12, "eval_count": 3}

        return Response()


def test_the_chooser_offers_only_the_letters_of_the_question():
    session = Session('{"answer_choice": "B"}')
    chooser = mirage.OllamaChooser("http://x", "qwen3", session=session)

    choice = chooser.choose(question(), [])

    assert choice.letter == "B"
    payload = session.payloads[0]
    assert payload["format"]["properties"]["answer_choice"]["enum"] == ["A", "B"]
    assert payload["options"]["temperature"] == 0
    assert "Relevant documents" not in payload["messages"][1]["content"]
    assert "A. yes" in payload["messages"][1]["content"]


def test_the_chooser_shows_the_documents_and_not_the_label():
    session = Session("not json")
    choice = mirage.OllamaChooser("http://x", "qwen3", session=session).choose(question(), [result()])

    assert choice.letter is None
    content = session.payloads[0]["messages"][1]["content"]
    assert "Y did not reduce Z." in content
    assert '"B"' not in content


def test_reading_a_finished_answer_shows_the_answer_and_not_the_documents():
    session = Session('{"answer_choice": "A"}')

    letter = mirage.OllamaChooser("http://x", "qwen3", session=session).read(question(), "Y giảm Z.")

    messages = session.payloads[0]["messages"]
    assert letter == "A"
    assert "Answer to the question: Y giảm Z." in messages[1]["content"]
    assert "Relevant documents" not in messages[1]["content"]
    assert "Use only that answer" in messages[0]["content"]


class Drafts:
    """A provider that returns prepared drafts."""

    def __init__(self, *drafts):
        self.drafts, self.questions = list(drafts), []

    def generate_structured(self, text, contexts, *, errors=None):
        self.questions.append(text)
        return GenerationResult(self.drafts.pop(0), "stop", {}, "raw")


class Supported:
    name = "stub"

    def __init__(self, verdict="supported"):
        self.verdict = verdict

    def verify(self, claims, context):
        from app.rag.support_verifier import ClaimSupport

        return [ClaimSupport(c.claim_id, self.verdict, list(c.citation_ids), "stub") for c in claims]


def reader(question, text):
    return "B" if "không làm giảm" in text else None


def draft(short="Y không làm giảm Z [1]."):
    return AnswerDraft(short, "", [CitedClaim("Y did not reduce Z.", ["1"], "claim-1")])


def test_the_gate_arm_reads_the_letter_of_an_accepted_answer():
    llm = Drafts(draft())

    row = mirage.gated_choice(question(), packed(result()), llm, MedicalGuardrails(), Supported(), reader)

    assert (row["letter"], row["status"]) == ("B", "answered")
    assert llm.questions == ["Can Y reduce Z?"]  # as typed: no options, no format instruction


def test_the_gate_arm_abstains_when_the_gate_rejects():
    row = mirage.gated_choice(
        question(), packed(result()), Drafts(draft(), draft()), MedicalGuardrails(), Supported("unknown"), reader
    )

    assert (row["letter"], row["status"]) == (None, "abstained")
    assert row["errors"]


def test_the_gate_arm_abstains_without_evidence_and_is_blocked_by_the_guardrail():
    empty = mirage.gated_choice(question(), packed(), Drafts(), MedicalGuardrails(), Supported(), reader)
    risky = mirage.Question("medqa", "x", "I have chest pain, is it bad?", YES_NO, "A", ())
    blocked = mirage.gated_choice(risky, packed(result()), Drafts(), MedicalGuardrails(), Supported(), reader)

    assert empty["status"] == "no_context"
    assert blocked["status"] == "blocked"


def test_an_answer_without_a_readable_choice_counts_as_answered_and_wrong():
    row = mirage.gated_choice(
        question(), packed(result()), Drafts(draft("Y khác [1].")), MedicalGuardrails(), Supported(), reader
    )

    assert (row["letter"], row["status"]) == (None, "unreadable")


def rows(letters, answer="B", arm="closed_book", status="answered"):
    return [
        {"dataset": "bioasq", "qid": str(i), "arm": arm, "answer": answer, "letter": letter, "status": status}
        for i, letter in enumerate(letters)
    ]


def test_abstaining_is_wrong_here_but_scores_as_a_in_the_official_scorer():
    abstained = rows([None, None], answer="A", status="abstained")
    scored = mirage.score([*abstained, *[{**r, "qid": f"x{r['qid']}"} for r in rows(["B", "A"])]])

    assert scored["accuracy"]["numerator"] == 1
    assert scored["accuracy"]["denominator"] == 4
    assert scored["answered"]["numerator"] == 2
    assert scored["accuracy_when_answered"]["numerator"] == 1
    assert scored["accuracy_when_answered"]["denominator"] == 2
    assert scored["official_scorer_accuracy"]["numerator"] == 3


def test_errors_are_reported_and_never_count_as_refusals():
    scored = mirage.score([*rows(["B"]), {**rows([None], status="error")[0], "qid": "e"}])

    assert scored["errors"] == 1
    assert scored["accuracy"]["denominator"] == 1


def test_the_report_pairs_arms_on_the_same_questions():
    data = [*rows(["A", "B", "A"]), *rows(["B", "B", "B"], arm="rag")]
    report = mirage.generation_report(data, {"bioasq": {"A": 6, "B": 4}})

    bioasq = report["datasets"]["bioasq"]
    assert bioasq["arms"]["rag"]["accuracy"]["numerator"] == 3
    assert bioasq["paired"]["rag vs closed_book"] == {"wins": 2, "losses": 0, "p_value": 0.5, "cases": 3}
    assert bioasq["always_most_common"] == {"letter": "A", "share_in_full_dataset": 0.6}
