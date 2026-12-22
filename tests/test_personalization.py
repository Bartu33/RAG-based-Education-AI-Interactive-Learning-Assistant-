"""Personalization (backend/personalization.py): document topics, topic tagging, study events and
mastery per topic / lecture, through the HTTP endpoints, in a temporary SQLite file. No model is
loaded: the LLM is a fake and topic matching uses its word-overlap fallback."""
from datetime import datetime, timedelta, timezone

import pytest

pytest.importorskip("fastapi")
from fastapi.testclient import TestClient  # noqa: E402

import backend.main as main  # noqa: E402
import backend.personalization as pz  # noqa: E402
from backend import config  # noqa: E402

client = TestClient(main.app)


@pytest.fixture(autouse=True)
def tmp_db(monkeypatch, tmp_path):
    monkeypatch.setitem(config.get_config(), "database", {"path": str(tmp_path / "app.db")})

    def no_model(*a, **k):
        raise OSError("no embedding model in tests")
    import backend.indexing.embedder as emb
    monkeypatch.setattr(emb, "embed_texts", no_model)
    monkeypatch.setattr(emb, "embed_query", no_model)


def auth(student_no="220201032"):
    r = client.post("/auth/register", json={"student_no": student_no, "password": "secret1"})
    assert r.status_code == 200, r.text
    return {"Authorization": f"Bearer {r.json()['token']}"}


def chunk(text, page, lecture=3, document="L3.pdf"):
    return {"id": f"c{page}", "text": text, "score": 0.0,
            "metadata": {"course": "DSP", "lecture": lecture, "document": document, "page": page,
                         "source_type": "pdf", "timestamp_start_ms": None}}


class Store:
    def __init__(self, chunks):
        self.chunks = chunks

    def get(self, where=None, limit=None, with_embeddings=False):
        return self.chunks

    def list_documents(self):
        return [{"document": "L3.pdf", "course": "DSP", "lecture": 3, "type": "pdf", "chunks": 2},
                {"document": "L4.pdf", "course": "DSP", "lecture": 4, "type": "pdf", "chunks": 0}]


def save_test(headers, questions, lecture=3):
    r = client.post("/tests", json={"course": "DSP", "lecture": lecture, "difficulty": "Medium",
                                    "questions": questions}, headers=headers)
    assert r.status_code == 200, r.text
    return r.json()["id"]


def answer(headers, test_id, qid, correct=None, score=None):
    r = client.post("/attempts", json={"test_id": test_id, "question_id": qid, "student_answer": "x",
                                       "is_correct": correct, "score": score}, headers=headers)
    assert r.status_code == 200, r.text


def test_extract_topics_samples_the_document_and_stores_clean_topics(monkeypatch):
    import backend.llm.providers as prov
    sent = {}

    def fake_chat(messages, provider=None, **kw):
        sent["messages"] = messages
        return '```json\n{"topics": ["Sampling theorem", " sampling theorem ", "Aliasing", "", 7]}\n```', "groq"
    monkeypatch.setattr(prov, "chat_with_fallback", fake_chat)
    chunks = [chunk(f"part {i}", i) for i in range(30)]
    topics = pz.extract_topics("DSP", "L3.pdf", store=Store(chunks))
    assert topics == ["Sampling theorem", "Aliasing"]   # duplicates, blanks and junk dropped
    assert sent["messages"][1]["content"].count("part ") == pz.SAMPLE_CHUNKS   # sampled, not all 30
    assert [t["topic"] for t in pz.list_topics("DSP")] == topics
    assert pz.list_topics("DSP")[0]["lecture"] == 3
    pz.save_topics("DSP", "L3.pdf", 3, ["Aliasing"])           # re-extraction replaces
    assert [t["topic"] for t in pz.list_topics("DSP")] == ["Aliasing"]


def test_extract_endpoint_covers_documents_without_topics(monkeypatch):
    monkeypatch.setattr(main, "get_store", lambda: Store([chunk("sampling", 1)]), raising=False)
    import backend.indexing.vectorstore as vs
    monkeypatch.setattr(vs, "get_store", lambda: Store([chunk("sampling", 1)]))
    calls = []

    def fake_extract(course, document, provider=None, store=None):
        calls.append(document)
        if document == "L4.pdf":
            raise LookupError("L4.pdf is not indexed in DSP")
        pz.save_topics(course, document, 3, ["Sampling theorem"])
        return ["Sampling theorem"]
    monkeypatch.setattr(pz, "extract_topics", fake_extract)
    r = client.post("/topics/extract", json={"course": "DSP"}).json()
    assert r["topics"] == {"L3.pdf": ["Sampling theorem"]} and "L4.pdf" in r["failed"]
    calls.clear()
    client.post("/topics/extract", json={"course": "DSP"})
    assert calls == ["L4.pdf"]                                   # L3 already has topics
    assert client.get("/topics", params={"course": "DSP"}).json()["topics"][0]["topic"] == "Sampling theorem"
    assert client.post("/topics/extract", json={"course": "DSP", "document": "L4.pdf"}).status_code == 404


def test_assign_topic_prefers_the_lecture_and_needs_a_match():
    pz.save_topics("DSP", "L3.pdf", 3, ["Sampling theorem", "Aliasing"])
    pz.save_topics("DSP", "L4.pdf", 4, ["Z transform", "Region of convergence"])
    assert pz.assign_topic("DSP", "What does the sampling theorem require?") == "Sampling theorem"
    assert pz.assign_topic("DSP", "Find the region of convergence", lecture=4) == "Region of convergence"
    assert pz.assign_topic("DSP", "completely unrelated words") is None
    assert pz.assign_topic("OTHER", "sampling theorem") is None   # course without topics


def test_tag_questions_never_fails(monkeypatch):
    def boom(*a, **k):
        raise RuntimeError("db locked")
    monkeypatch.setattr(pz, "assign_topic", boom)
    qs = pz.tag_questions("DSP", [{"question": "q"}])
    assert qs[0]["topic"] is None


def test_mastery_per_topic_and_lecture_with_minimum_data():
    pz.save_topics("DSP", "L3.pdf", 3, ["Sampling theorem", "Aliasing"])
    me = auth()
    qs = [{"id": f"s{i}", "question": f"s{i}", "topic": "Sampling theorem", "lecture": 3} for i in range(3)] + \
         [{"id": "a1", "question": "a1", "topic": "Aliasing", "lecture": 3}]
    tid = save_test(me, qs)
    answer(me, tid, "s0", correct=True)
    answer(me, tid, "s1", correct=False)
    answer(me, tid, "s2", score=40)
    answer(me, tid, "a1", correct=True)
    p = client.get("/me/progress", headers=me).json()
    dsp = p["courses"][0]
    topics = {t["topic"]: t for t in dsp["topics"]}
    s = topics["Sampling theorem"]
    assert s["answers"] == 3 and s["mastery"] == 47 and s["status"] == "weak"   # (1 + 0 + 0.4) / 3
    assert s["document"] == "L3.pdf" and s["lecture"] == 3
    assert topics["Aliasing"]["status"] == "not_enough_data" and topics["Aliasing"]["mastery"] is None
    assert dsp["lectures"] == [{"lecture": 3, "answers": 4, "questions_asked": 0, "mastery": 60, "status": "weak"}]
    assert [t["topic"] for t in dsp["focus"]] == ["Sampling theorem"]
    answer(me, tid, "s1", correct=True)          # the latest answer counts
    s = {t["topic"]: t for t in client.get("/me/progress", headers=me).json()["courses"][0]["topics"]}
    assert s["Sampling theorem"]["mastery"] == 80 and s["Sampling theorem"]["status"] == "ok"


def test_recent_answers_weigh_more():
    now = datetime.now(timezone.utc)
    old = (now - timedelta(days=28)).isoformat()
    items = [{"value": 0.0, "time": old}, {"value": 1.0, "time": now.isoformat()}]
    assert pz._score(items, now) == pytest.approx(80.0)            # weights 0.25 and 1


def test_questions_asked_lower_mastery_a_little_and_stay_private():
    pz.save_topics("DSP", "L3.pdf", 3, ["Sampling theorem"])
    me, other = auth(), auth("220201099")
    tid = save_test(me, [{"id": f"s{i}", "question": "q", "topic": "Sampling theorem"} for i in range(3)])
    for i in range(3):
        answer(me, tid, f"s{i}", correct=True)
    for _ in range(8):
        r = client.post("/me/events", json={"kind": "ask", "course": "DSP", "lecture": 3,
                                            "text": "why does the sampling theorem need 2x?"}, headers=me)
        assert r.json()["topic"] == "Sampling theorem"
    t = client.get("/me/progress", headers=me).json()["courses"][0]["topics"][0]
    assert t["questions_asked"] == 8 and t["mastery"] == 100 - pz.ASK_PENALTY_MAX
    assert client.get("/me/progress", headers=other).json()["courses"][0]["topics"] == []
    assert client.post("/me/events", json={"kind": "mouse", "course": "DSP"}, headers=me).status_code == 400
    assert client.get("/me/progress").status_code == 401
    assert client.delete("/me/events", headers=me).json() == {"deleted_events": 8}


def test_generated_questions_carry_topic_and_lecture(monkeypatch):
    import backend.tasks.question_gen as qg
    pz.save_topics("C", "L5.pdf", 5, ["Fourier series"])
    monkeypatch.setattr(qg, "chat_with_fallback", lambda *a, **k: (
        '{"questions": [{"format": "tf", "question": "A Fourier series is periodic", '
        '"correct_answer": "True", "source_index": 1}]}', "groq"))
    meta = {"course": "C", "lecture": 5, "document": "L5.pdf", "page": 2, "source_type": "pdf"}

    class S:
        def get(self, where=None, limit=None):
            return [{"text": "Fourier series", "metadata": meta}]
    out = qg.generate_questions("C", None, counts={"True/False": 1}, store=S())
    assert out[0]["topic"] == "Fourier series" and out[0]["lecture"] == 5


def test_topics_are_capitalised_capped_and_merged_with_the_course(monkeypatch):
    import backend.llm.providers as prov
    pz.save_topics("DSP", "L3.pdf", 3, ["Pointers", "Sampling theorem"])
    sent = {}

    def fake_chat(messages, provider=None, **kw):
        sent["user"] = messages[1]["content"]
        return '{"topics": ["pointers", "Pointers and arrays", "continue statement", "a1", "b2", "c3", "d4"]}', "groq"
    monkeypatch.setattr(prov, "chat_with_fallback", fake_chat)
    topics = pz.extract_topics("DSP", "L4.pdf", store=Store([chunk("x", 1, lecture=4, document="L4.pdf")]))
    assert "- Pointers" in sent["user"] and "- Sampling theorem" in sent["user"]   # reuse offered
    assert topics[0] == "Pointers"                      # same name as the course's existing topic
    assert "Pointers and arrays" not in topics          # very similar: merged into "Pointers"
    assert "Continue statement" in topics               # first letter capitalised
    assert len(topics) <= pz.MAX_TOPICS


def test_relist_replaces_topics_and_rematches_old_answers(monkeypatch):
    import backend.indexing.vectorstore as vs
    monkeypatch.setattr(vs, "get_store", lambda: Store([]))
    monkeypatch.setattr(main, "get_store", lambda: Store([]))
    pz.save_topics("DSP", "L3.pdf", 3, ["Pointer arithmetic", "Constant pointers"])
    me = auth()
    tid = save_test(me, [{"id": f"p{i}", "question": "What do pointers store?", "topic": "Pointer arithmetic",
                          "lecture": 3} for i in range(3)])
    for i in range(3):
        answer(me, tid, f"p{i}", correct=False)

    def fake_extract(course, document, provider=None, store=None):
        pz.save_topics(course, document, 3 if document == "L3.pdf" else 4, ["Pointers"])
        return ["Pointers"]
    monkeypatch.setattr(pz, "extract_topics", fake_extract)
    r = client.post("/topics/extract", json={"course": "DSP", "refresh": True}).json()
    assert set(r["topics"]) == {"L3.pdf", "L4.pdf"} and r["retagged"] == 3
    assert {t["topic"] for t in pz.list_topics("DSP")} == {"Pointers"}
    topics = client.get("/me/progress", headers=me).json()["courses"][0]["topics"]
    assert [(t["topic"], t["answers"], t["status"]) for t in topics] == [("Pointers", 3, "weak")]
