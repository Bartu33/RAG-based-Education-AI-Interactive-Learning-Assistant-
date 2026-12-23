"""Generated tests are balanced (the correct option is not always A/B, True/False answers are mixed)
and open answers that do not address the question are not rewarded."""
import json
from collections import Counter

import numpy as np
import pytest

from backend.llm.prompts import build_question_messages
from backend.tasks import evaluator as ev
from backend.tasks import question_gen as qg


def mcq(i):
    opts = [f"right {i}", f"w1 {i}", f"w2 {i}", f"w3 {i}"]
    return {"question": f"q{i}", "options": opts, "correct_answer": opts[0]}


def test_correct_option_is_spread_over_a_to_d():
    qs = [mcq(i) for i in range(8)]                      # the model put every answer in A
    qg.shuffle_options(qs)
    positions = Counter(q["options"].index(q["correct_answer"]) for q in qs)
    assert positions == {0: 2, 1: 2, 2: 2, 3: 2}         # evenly over A-D
    for i, q in enumerate(qs):
        assert sorted(q["options"]) == sorted(mcq(i)["options"])   # same options, only reordered


def test_shuffle_leaves_odd_items_alone():
    dup = {"question": "q", "options": ["a", "a", "b", "c"], "correct_answer": "a"}
    tf = {"question": "t", "options": None, "correct_answer": "True"}
    qg.shuffle_options([dup, tf])
    assert dup["options"] == ["a", "a", "b", "c"] and tf["options"] is None


def test_true_false_targets_are_half_true():
    plan = [("tf", "True/False")] * 4 + [("mcq", "Multiple Choice")]
    for _ in range(20):
        t = qg.tf_targets(plan)
        assert len(t) == 4 and t.count(True) == 2
    assert {qg.tf_targets([("tf", "TF")] * 3).count(True) for _ in range(40)} == {1, 2}   # odd: extra one random


def test_targets_reach_the_prompt():
    chunks = [{"text": "ctx", "metadata": {"source_type": "pdf", "document": "a.pdf", "page": 1}}]
    user = build_question_messages(chunks, ["mcq", "tf", "tf"], "Medium", tf_answers=[False, True])[1]["content"]
    lines = [l for l in user.splitlines() if l.startswith("Question")]
    assert "MUST be 'False'" in lines[1] and "MUST be 'True'" in lines[2] and "MUST" not in lines[0]
    assert "shuffled" in lines[0]


def grade(monkeypatch, reply, answer="some answer", reference=None):
    chunk = {"text": "ctx", "metadata": {"source_type": "pdf", "document": "k.pdf", "page": 1}}
    monkeypatch.setattr(ev, "retrieve", lambda *a, **k: {"chunks": [chunk]})
    monkeypatch.setattr(ev, "terminology_score", lambda a, c: 0.5)
    monkeypatch.setattr(ev, "chat_with_fallback", lambda *a, **k: (json.dumps(reply), "groq"))
    return ev.evaluate_answer("q", answer, "C", reference_answer=reference)


def test_off_topic_answer_gets_no_points(monkeypatch):
    # the grader judged the statements true and a key term appears, but the answer is about something else
    r = grade(monkeypatch, {"relevance": 0.0, "factual_accuracy": 0.9, "completeness": 0.2,
                            "key_concepts": ["aliasing"], "feedback": ["ok"]}, answer="aliasing is a word")
    assert r["total"] == 0 and r["relevance"] == 0.0
    assert "does not address" in r["feedback"][0]


def test_partly_relevant_answer_is_scaled(monkeypatch):
    r = grade(monkeypatch, {"relevance": 0.35, "factual_accuracy": 1.0, "completeness": 1.0,
                            "key_concepts": [], "feedback": []})
    # every dimension 1.0 (terminology: a correct, complete answer is not penalised for wording),
    # then halved by relevance 0.35 / 0.7; the bars show the same reduction as the total
    assert r["total"] == 50 and "partly" in r["feedback"][0]
    assert [d["score"] for d in r["dims"]] == [0.5, 0.5, 0.5, 0.5]


def test_restating_the_question_earns_nothing(monkeypatch):
    r = grade(monkeypatch, {"relevance": 0.1, "factual_accuracy": 0.3, "completeness": 0.1,
                            "key_concepts": ["y(-8)"], "feedback": []}, answer="y(-8)")
    assert r["total"] == 0 and all(d["score"] == 0 for d in r["dims"])


def test_exact_short_answer_gets_full_marks(monkeypatch):
    chunk = {"text": "A function prototype tells the compiler the return type, the name and the parameter "
                     "types of a function before it is used. " * 5,
             "metadata": {"source_type": "pdf", "document": "f.pdf", "page": 26}}
    monkeypatch.setattr(ev, "retrieve", lambda *a, **k: {"chunks": [chunk]})
    monkeypatch.setattr(ev, "embed_texts", lambda texts: [np.array([1.0, 0.0]) if t.startswith("int") else
                                                          np.array([0.6, 0.8]) for t in texts])
    reply = {"relevance": 1, "factual_accuracy": 1, "completeness": 1, "key_concepts": [], "feedback": ["ok"]}
    monkeypatch.setattr(ev, "chat_with_fallback", lambda *a, **k: (json.dumps(reply), "groq"))
    r = ev.evaluate_answer("Write the prototype", "int compute(double x, double y);", "C",
                           reference_answer="int compute(double x, double y);")
    assert r["total"] == 100


def test_relevant_answer_is_not_penalised(monkeypatch):
    r = grade(monkeypatch, {"relevance": 0.9, "factual_accuracy": 1.0, "completeness": 0.0,
                            "key_concepts": ["aliasing"], "feedback": ["good"]}, answer="aliasing happens")
    assert r["total"] == 80 and r["feedback"] == ["good"]


def test_terminology_ignores_the_baseline_similarity_of_unrelated_text(monkeypatch):
    vectors = {"answer": np.array([1.0, 0.0]), "context": np.array([0.35, (1 - 0.35 ** 2) ** 0.5])}
    monkeypatch.setattr(ev, "embed_texts", lambda texts: [vectors[t] for t in texts])
    assert ev.terminology_score("answer", "context") == pytest.approx(0.0, abs=1e-6)
