"""Personalization: which topics / weeks a student has mastered and which need more practice.

- Topics: the main topics of each document, extracted once by the LLM (`extract_topics`) from a
  sample of its indexed chunks and stored in SQLite (`topics`). A question or a Q&A question is
  matched to the nearest topic of its course locally (BGE-m3 similarity, no LLM call).
- Signals: answers in practice tests (choice 1 / 0, open questions rubric score / 100, from the
  existing `attempts` table) and, with a lower weight, repeated questions about a topic (Q&A,
  study buddy, "Explain again"), stored as events (`events`).
- Mastery: 0-100 per topic and per lecture (week); recent answers count more than old ones. With
  fewer than MIN_ANSWERS answers there is not enough data and no score is given.

Only the student sees their own progress; suggestions are light (the student decides what to do).
"""
import json
import math
import re
from contextlib import closing
from datetime import datetime, timezone
from typing import Optional

from backend.db import LOCK, connect

MIN_ANSWERS = 3             # fewer answers than this: "not enough data yet"
HALF_LIFE_DAYS = 14         # an answer two weeks old counts half as much as one from today
WEAK_BELOW = 70             # mastery under this is suggested as a topic to focus on
ASK_WINDOW_DAYS = 14        # questions asked in this window count as a (small) struggle signal
ASK_PENALTY, ASK_PENALTY_MAX = 2, 10   # points per recent question, at most this many in total
MATCH_THRESHOLD = 0.35      # cosine similarity needed to tag a text with a topic
MAX_TOPICS, SAMPLE_CHUNKS, SAMPLE_CHARS = 5, 12, 700
MERGE_THRESHOLD = 0.80       # a new topic this close to an existing one of the course is the same topic
EVENT_KINDS = ("ask", "study", "explain_again")
_EMB_CACHE: dict = {}       # topic list -> their embeddings


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


# --- topics -----------------------------------------------------------------------------------
def _clean_topics(raw) -> list[str]:
    seen, out = set(), []
    for t in raw if isinstance(raw, list) else []:
        t = re.sub(r"\s+", " ", str(t)).strip(" .-•*\t")
        t = t[:1].upper() + t[1:]
        if 2 <= len(t) <= 80 and t.lower() not in seen:
            seen.add(t.lower())
            out.append(t)
    return out[:MAX_TOPICS]


def _sample(chunks: list[dict]) -> list[dict]:
    """Evenly spread chunks in reading order, so the topics cover the whole document."""
    chunks = sorted(chunks, key=lambda c: (c["metadata"].get("page") or 0,
                                           c["metadata"].get("timestamp_start_ms") or 0))
    if len(chunks) <= SAMPLE_CHUNKS:
        return chunks
    step = len(chunks) / SAMPLE_CHUNKS
    return [chunks[int(i * step)] for i in range(SAMPLE_CHUNKS)]


def topic_messages(document: str, chunks: list[dict], existing: Optional[list[str]] = None) -> list[dict]:
    excerpts = "\n\n".join(f"[{i}] {c['text'][:SAMPLE_CHARS]}" for i, c in enumerate(chunks, 1))
    reuse = ("\n\nTopics already listed for other documents of this course (reuse a name exactly when "
             "this document teaches the same topic):\n" + "\n".join(f"- {t}" for t in existing)) if existing else ""
    return [{"role": "system", "content":
             "You list the main topics of a piece of course material for a study tracker. Reply with "
             'JSON only: {"topics": ["...", ...]}. Give 3 to 5 broad topics, each a short noun phrase '
             "(1-4 words) at the level of a chapter or section title (e.g. \"Pointers\", not \"Pointer "
             "arithmetic\" and \"Constant pointers\" separately), in the language of the material. Only "
             "topics the excerpts actually teach; no administrative items (grading, schedule, references)."},
            {"role": "user", "content": f"Document: {document}{reuse}\n\nExcerpts:\n{excerpts}"}]


def _merge(topics: list[str], existing: list[str]) -> list[str]:
    """Replace a topic with the course's existing name for the same topic (exact, or very similar)."""
    if not existing:
        return topics
    lower = {t.lower(): t for t in existing}
    out = []
    for t in topics:
        name = lower.get(t.lower())
        if not name:
            sims = _similarities(t, existing, merge=True)
            best = max(range(len(existing)), key=lambda i: sims[i])
            name = existing[best] if sims[best] >= MERGE_THRESHOLD else t
        if name.lower() not in {o.lower() for o in out}:
            out.append(name)
    return out


def extract_topics(course: str, document: str, provider: Optional[str] = None, store=None) -> list[str]:
    """Ask the LLM for the document's topics and store them (replacing earlier ones)."""
    from backend.indexing.vectorstore import and_filter, get_store
    from backend.llm.providers import chat_with_fallback, parse_json, resolve_provider_name
    store = store or get_store()
    chunks = store.get(where=and_filter([{"course": {"$eq": course}}, {"document": {"$eq": document}}]))
    if not chunks:
        raise LookupError(f"{document} is not indexed in {course}")
    existing = _course_topics(course, exclude_document=document)
    text, _ = chat_with_fallback(topic_messages(document, _sample(chunks), existing),
                                 provider=resolve_provider_name(provider), temperature=0.2,
                                 max_tokens=300, json_mode=True)
    topics = _merge(_clean_topics(parse_json(text).get("topics")), existing)
    if not topics:
        raise ValueError("The model returned no topics")
    save_topics(course, document, chunks[0]["metadata"].get("lecture"), topics)
    return topics


def save_topics(course: str, document: str, lecture: Optional[int], topics: list[str]) -> None:
    with LOCK, closing(connect()) as con, con:
        con.execute("DELETE FROM topics WHERE course = ? AND document = ?", [course, document])
        con.executemany("INSERT INTO topics (course, document, lecture, topic, position, created) "
                        "VALUES (?, ?, ?, ?, ?, ?)",
                        [(course, document, lecture, t, i, _now()) for i, t in enumerate(topics)])


def list_topics(course: Optional[str] = None) -> list[dict]:
    """[{course, document, lecture, topic}] in document order."""
    sql, args = "SELECT course, document, lecture, topic FROM topics", []
    if course:
        sql, args = sql + " WHERE course = ?", [course]
    with closing(connect()) as con:
        rows = con.execute(sql + " ORDER BY course, lecture, document, position", args).fetchall()
    return [dict(r) for r in rows]


def documents_without_topics(course: str, store=None) -> list[str]:
    from backend.indexing.vectorstore import get_store
    done = {t["document"] for t in list_topics(course)}
    return [d["document"] for d in (store or get_store()).list_documents()
            if d["course"] == course and d["document"] not in done]


def delete_topics(course: str, document: Optional[str] = None) -> int:
    with LOCK, closing(connect()) as con, con:
        if document:
            return con.execute("DELETE FROM topics WHERE course = ? AND document = ?", [course, document]).rowcount
        return con.execute("DELETE FROM topics WHERE course = ?", [course]).rowcount


def _course_topics(course: str, lecture: Optional[int] = None,
                   exclude_document: Optional[str] = None) -> list[str]:
    rows = [r for r in list_topics(course) if r["document"] != exclude_document]
    if lecture:
        rows = [r for r in rows if r["lecture"] == int(lecture)] or rows
    seen, out = set(), []
    for r in rows:
        if r["topic"].lower() not in seen:
            seen.add(r["topic"].lower())
            out.append(r["topic"])
    return out


def _words(text: str) -> set[str]:
    return {w for w in re.findall(r"\w+", text.lower()) if len(w) > 2}


def _similarities(text: str, topics: list[str], merge: bool = False) -> list[float]:
    """Cosine similarity of the text to each topic (BGE-m3); word overlap if the model is missing
    (merge=True: share of the shorter phrase's words, so "Pointers" ~ "Pointers and arrays")."""
    try:
        from backend.indexing.embedder import embed_query, embed_texts
        key = tuple(topics)
        if key not in _EMB_CACHE:
            if len(_EMB_CACHE) > 64:
                _EMB_CACHE.clear()
            _EMB_CACHE[key] = [list(map(float, v)) for v in embed_texts(list(topics))]
        q = embed_query(text)
        return [sum(a * b for a, b in zip(q, v)) for v in _EMB_CACHE[key]]
    except Exception:  # noqa: BLE001  (no model: a rough but deterministic fallback)
        words = _words(text)
        if merge:
            return [len(words & _words(t)) / (min(len(words), len(_words(t))) or 1) * 0.85 for t in topics]
        return [len(words & _words(t)) / math.sqrt(len(_words(t)) or 1) if words else 0.0 for t in topics]


def assign_topic(course: str, text: str, lecture: Optional[int] = None) -> Optional[str]:
    """The course topic nearest to the text, or None (no topics yet / nothing close enough)."""
    topics = _course_topics(course, lecture)
    if not topics or not (text or "").strip():
        return None
    sims = _similarities(text, topics)
    best = max(range(len(topics)), key=lambda i: sims[i])
    return topics[best] if sims[best] >= MATCH_THRESHOLD else None


def tag_questions(course: str, questions: list[dict]) -> list[dict]:
    """Add `topic` to generated questions (in place). Never fails: untagged questions still count
    for their lecture."""
    for q in questions:
        try:
            q["topic"] = assign_topic(course, f"{q.get('question', '')} {q.get('correct_answer', '')}",
                                      q.get("lecture"))
        except Exception:  # noqa: BLE001
            q["topic"] = None
    return questions


def retag_tests(course: str) -> int:
    """Match the stored questions of every test of the course to the current topics again (after
    topics were listed or re-listed). Returns the number of questions whose topic changed."""
    with closing(connect()) as con:
        tests = con.execute("SELECT id, lecture, questions FROM tests WHERE course = ?", [course]).fetchall()
    changed, updates = 0, []
    for t in tests:
        qs = json.loads(t["questions"])
        for q in qs:
            old = q.get("topic")
            try:
                q["topic"] = assign_topic(course, f"{q.get('question', '')} {q.get('correct_answer', '')}",
                                          q.get("lecture") or t["lecture"])
            except Exception:  # noqa: BLE001
                continue
            changed += q["topic"] != old
        updates.append((json.dumps(qs, ensure_ascii=False), t["id"]))
    if updates:
        with LOCK, closing(connect()) as con, con:
            con.executemany("UPDATE tests SET questions = ? WHERE id = ?", updates)
    return changed


# --- events -----------------------------------------------------------------------------------
def add_event(student_no: str, kind: str, course: str, lecture: Optional[int] = None,
              text: str = "", topic: Optional[str] = None) -> Optional[str]:
    """Record a question asked about the course; returns the topic it was matched to."""
    if kind not in EVENT_KINDS:
        raise ValueError(f"kind must be one of {', '.join(EVENT_KINDS)}")
    if not (course or "").strip():
        raise ValueError("course is required")
    topic = topic or assign_topic(course, text, lecture)
    with LOCK, closing(connect()) as con, con:
        con.execute("INSERT INTO events (student_no, time, kind, course, lecture, topic) VALUES (?, ?, ?, ?, ?, ?)",
                    [student_no, _now(), kind, course, lecture, topic])
    return topic


# --- mastery ----------------------------------------------------------------------------------
def _age_days(iso: str, now: datetime) -> float:
    t = datetime.fromisoformat(iso)
    if t.tzinfo is None:
        t = t.replace(tzinfo=timezone.utc)
    return max(0.0, (now - t).total_seconds() / 86400)


def _answers(student_no: str) -> list[dict]:
    """Latest answer per question: {course, lecture, topic, value 0..1, time}."""
    with closing(connect()) as con:
        tests = con.execute("SELECT id, course, lecture, questions FROM tests WHERE student_no = ?",
                            [student_no]).fetchall()
        attempts = con.execute(
            "SELECT a.test_id, a.question_id, a.time, a.is_correct, a.score FROM attempts a "
            "JOIN tests t ON t.id = a.test_id WHERE t.student_no = ? ORDER BY a.id", [student_no]).fetchall()
    latest = {(a["test_id"], a["question_id"]): a for a in attempts}
    out = []
    for t in tests:
        for q in json.loads(t["questions"]):
            a = latest.get((t["id"], q["id"]))
            if not a:
                continue
            value = a["is_correct"] if a["is_correct"] is not None else (a["score"] or 0) / 100
            out.append({"course": t["course"], "lecture": q.get("lecture") or t["lecture"],
                        "topic": q.get("topic"), "value": float(value), "time": a["time"]})
    return out


def _score(items: list[dict], now: datetime) -> Optional[float]:
    w = [0.5 ** (_age_days(i["time"], now) / HALF_LIFE_DAYS) for i in items]
    return 100 * sum(wi * i["value"] for wi, i in zip(w, items)) / sum(w) if items else None


def _entry(items: list[dict], asks: int, now: datetime) -> dict:
    base = _score(items, now)
    enough = len(items) >= MIN_ANSWERS
    mastery = None
    if enough:
        mastery = round(max(0.0, base - min(ASK_PENALTY_MAX, ASK_PENALTY * asks)))
    return {"answers": len(items), "questions_asked": asks, "mastery": mastery,
            "status": "not_enough_data" if not enough else "weak" if mastery < WEAK_BELOW else "ok"}


def progress(student_no: str, course: Optional[str] = None) -> dict:
    """{"courses": [{course, topics: [...], lectures: [...], focus: [up to 3 weakest topics]}]}."""
    now = datetime.now(timezone.utc)
    answers = [a for a in _answers(student_no) if not course or a["course"] == course]
    with closing(connect()) as con:
        rows = con.execute("SELECT course, lecture, topic, time FROM events WHERE student_no = ?",
                           [student_no]).fetchall()
    recent = [r for r in rows if _age_days(r["time"], now) <= ASK_WINDOW_DAYS
              and (not course or r["course"] == course)]
    topic_rows = list_topics(course)
    names = sorted({a["course"] for a in answers} | {r["course"] for r in recent}
                   | {t["course"] for t in topic_rows})
    out = []
    for c in names:
        mine = [a for a in answers if a["course"] == c]
        docs = {}
        for t in topic_rows:
            if t["course"] == c:
                docs.setdefault(t["topic"].lower(), t)
        current = lambda name: bool(name) and (not docs or name.lower() in docs)  # noqa: E731
        topics = {}
        for a in mine:
            if current(a["topic"]):
                topics.setdefault(a["topic"], []).append(a)
        asked = {}
        for r in recent:
            if r["course"] == c and current(r["topic"]):
                asked[r["topic"]] = asked.get(r["topic"], 0) + 1
        topic_list = []
        for name in sorted(set(topics) | set(asked)):
            meta = docs.get(name.lower(), {})
            topic_list.append({"topic": name, "lecture": meta.get("lecture"), "document": meta.get("document"),
                               **_entry(topics.get(name, []), asked.get(name, 0), now)})
        lectures = {}
        for a in mine:
            if a["lecture"]:
                lectures.setdefault(int(a["lecture"]), []).append(a)
        lecture_list = [{"lecture": n, **_entry(items, 0, now)} for n, items in sorted(lectures.items())]
        focus = sorted([t for t in topic_list if t["status"] == "weak"], key=lambda t: t["mastery"])[:3]
        out.append({"course": c, "topics": topic_list, "lectures": lecture_list, "focus": focus,
                    "has_topics": bool(docs), "answers": len(mine)})
    return {"courses": out, "min_answers": MIN_ANSWERS, "weak_below": WEAK_BELOW}


def delete_student_data(student_no: str) -> int:
    with LOCK, closing(connect()) as con, con:
        return con.execute("DELETE FROM events WHERE student_no = ?", [student_no]).rowcount
