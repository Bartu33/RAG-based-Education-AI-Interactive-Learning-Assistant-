import re
from difflib import SequenceMatcher
from typing import Optional

import numpy as np

from backend.config import get_config
from backend.indexing.embedder import embed_texts
from backend.llm.prompts import build_eval_messages
from backend.llm.providers import chat_with_fallback, parse_json, resolve_provider_name
from backend.retrieval.retriever import retrieve
from backend.schemas import format_location

_WORD = re.compile(r"\w+", re.UNICODE)
RELEVANT = 0.7          # relevance from this value up: no penalty; below it the total shrinks in proportion
OFF_TOPIC = 0.2         # relevance below this: no points at all
EMB_FLOOR = 0.35        # BGE-m3 cosine of unrelated texts of the same language is about this high


def _clip(x: float) -> float:
    return float(min(1.0, max(0.0, x)))


def _tokens(text: str) -> list[str]:
    return [t.lower() for t in _WORD.findall(text)]


def _covered(concept: str, answer_tokens: list[str]) -> bool:
    parts = _tokens(concept)
    return bool(parts) and all(
        any(SequenceMatcher(None, p, a).ratio() >= 0.85 for a in answer_tokens) for p in parts)


def concept_coverage(answer: str, concepts: list) -> Optional[float]:
    """Share of key concepts the answer covers. A concept counts when the grader marked it covered
    (catches paraphrases) or its words appear in the answer (fuzzy token match, a deterministic
    check that does not depend on the LLM). Items are {"concept", "covered"} dicts or plain strings."""
    if not concepts:
        return None
    toks = _tokens(answer)
    hits = 0
    for c in concepts:
        name, judged = (c.get("concept", ""), c.get("covered") is True) if isinstance(c, dict) else (str(c), False)
        hits += judged or _covered(name, toks)
    return hits / len(concepts)


def terminology_score(answer: str, context: str) -> float:
    """Deterministic: mean of TF-IDF cosine and embedding cosine between the answer and the expected
    content (model answer + the most relevant excerpts). The embedding cosine is rescaled above
    EMB_FLOOR, so an unrelated text in the same language no longer gets about half the points."""
    from sklearn.feature_extraction.text import TfidfVectorizer
    try:
        m = TfidfVectorizer().fit_transform([context, answer])
        tfidf = float(m[0].multiply(m[1]).sum())
    except ValueError:  # empty vocabulary
        tfidf = 0.0
    emb = embed_texts([answer, context])
    emb_sim = _clip((float(np.dot(emb[0], emb[1])) - EMB_FLOOR) / (1 - EMB_FLOOR))
    return _clip(0.5 * tfidf + 0.5 * emb_sim)


def relevance_factor(relevance: float) -> float:
    """1 for an answer that addresses the question; shrinks to 0 for an off-topic one (below
    OFF_TOPIC it is 0: restating the question or a stray symbol earns nothing)."""
    return 0.0 if relevance < OFF_TOPIC else _clip(relevance / RELEVANT)


def evaluate_answer(question: str, student_answer: str, course: str,
                    lecture: Optional[int] = None, provider: Optional[str] = None,
                    reference_answer: Optional[str] = None) -> dict:
    r = retrieve(question, course, lecture)
    chunks = r["chunks"]
    if not chunks:
        raise ValueError("No indexed material found for this question.")

    text, _ = chat_with_fallback(build_eval_messages(question, student_answer, chunks, reference_answer),
                                 provider=resolve_provider_name(provider),
                                 temperature=0.0, max_tokens=900, json_mode=True)
    data = parse_json(text)
    relevance = _clip(float(data.get("relevance", 1)))   # older graders without the field: no penalty
    accuracy = _clip(float(data.get("factual_accuracy", 0)))
    completeness = _clip(float(data.get("completeness", 0)))
    coverage = concept_coverage(student_answer, data.get("key_concepts", []))
    coverage = completeness if coverage is None else coverage
    # compared with the model answer and with the best excerpts separately: a short exact answer
    # (e.g. a one-line prototype) matches the model answer, not a long excerpt
    terminology = max(terminology_score(student_answer, t) for t in
                      ([reference_answer] if reference_answer else []) + ["\n".join(c["text"] for c in chunks[:2])])
    # a correct and complete answer is not penalised for its wording
    terminology = max(terminology, min(accuracy, completeness))

    w = get_config()["rubric"]
    dims = [
        {"name": "Factual accuracy", "weight": w["factual_accuracy"], "score": round(accuracy, 2)},
        {"name": "Key concept coverage", "weight": w["concept_coverage"], "score": round(coverage, 2)},
        {"name": "Course terminology", "weight": w["terminology"], "score": round(terminology, 2)},
        {"name": "Completeness", "weight": w["completeness"], "score": round(completeness, 2)},
    ]
    feedback = data.get("feedback", [])
    feedback = feedback if isinstance(feedback, list) else [str(feedback)]
    factor = relevance_factor(relevance)
    for d in dims:   # the bars show the same reduction as the total
        d["score"] = round(d["score"] * factor, 2)
    if factor < 1:
        feedback = [f"The answer only partly addresses the question (relevance {relevance:.0%}), so the "
                    "score is reduced." if factor > 0 else
                    "The answer does not address this question, so it gets no points."] + feedback
    return {"total": round(sum(d["weight"] * d["score"] for d in dims) * 100),
            "dims": dims, "relevance": round(relevance, 2),
            "feedback": feedback,
            "source": format_location(chunks[0]["metadata"]),
            "follow_up_question": data.get("follow_up_question", "")}