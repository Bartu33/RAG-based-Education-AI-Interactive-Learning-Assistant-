"""Questions come only from the chosen course (real ChromaDB with two courses); removing one document;
code blocks in generated questions survive."""
import json
import sys
from pathlib import Path

import numpy as np
import pymupdf
import pytest

pytest.importorskip("chromadb")
from backend.indexing.vectorstore import ChromaStore  # noqa: E402
from backend.llm.providers import parse_json  # noqa: E402
from backend.schemas import Segment  # noqa: E402
from backend.tasks import figure_questions as fq, figures, question_gen as qg  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "rag_ui"))
CODE = "What does this print?\n```cpp\n#include <iostream>\nint main() {\n  return 0;\n}\n```"


@pytest.fixture()
def store(tmp_path):
    s = ChromaStore(collection="two_courses", path=str(tmp_path / "chroma"), fresh=True)
    items = [Segment(f"{word} {p}", "pdf", doc, page=p, course=course, lecture=1)
             for course, doc, word in (("DSP", "z.pdf", "z-transform"), ("CPP", "cpp.pdf", "relational operators"))
             for p in range(1, 13)]
    v = np.random.default_rng(0).normal(size=(len(items), 8)).astype(np.float32)
    s.add(items, v / np.linalg.norm(v, axis=1, keepdims=True))
    return s


def test_questions_use_only_the_chosen_course(store, monkeypatch):
    seen = []

    def llm(messages, **kw):
        seen.append(messages[1]["content"])
        return json.dumps({"questions": [{"format": "short", "question": CODE, "correct_answer": "nothing",
                                          "explanation": "1. a 2. b", "source_index": 1}]}), "groq"
    monkeypatch.setattr(qg, "chat_with_fallback", llm)
    monkeypatch.setattr("backend.personalization.tag_questions", lambda c, qs: qs)
    for _ in range(10):      # the excerpts are a random sample
        out = qg.generate_questions("DSP", None, counts={"Short Answer": 1}, store=store)
    assert out[0]["source"].startswith("z.pdf") and out[0]["question"] == CODE
    assert all("z-transform" in s and "relational" not in s for s in seen)


def test_figures_use_only_the_chosen_course(store, tmp_path, monkeypatch):
    doc = pymupdf.open()
    for _ in range(12):
        doc.new_page().draw_rect(pymupdf.Rect(100, 200, 500, 500), color=(0, 0, 1), fill=(0.8, 0.8, 1))
    pdf = tmp_path / "any.pdf"; doc.save(pdf)
    monkeypatch.setattr("backend.tasks.board.pdf_for", lambda course, document: pdf)
    figures._box.cache_clear()
    assert {p["document"] for p in fq.figure_pages("DSP", None, store, 10)} == {"z.pdf"}


def test_remove_one_document(store, monkeypatch):
    from fastapi.testclient import TestClient
    from backend import main, personalization as pz
    monkeypatch.setattr(main, "get_store", lambda: store)
    cleaned = []
    monkeypatch.setattr(pz, "delete_topics", lambda c, d=None: cleaned.append((c, d)) or 1)
    monkeypatch.setattr(pz, "retag_tests", lambda c: cleaned.append(c))
    client = TestClient(main.app)
    assert client.delete("/documents", params={"course": "DSP", "document": "cpp.pdf"}).status_code == 404
    assert client.delete("/documents", params={"course": "CPP", "document": "cpp.pdf"}).json() == {"deleted": 12}
    assert cleaned == [("CPP", "cpp.pdf"), "CPP"]
    assert store.count({"course": {"$eq": "DSP"}}) == 12 and store.count({"course": {"$eq": "CPP"}}) == 0


def test_code_blocks_inside_json_are_kept():
    assert parse_json("```json\n" + json.dumps({"q": CODE}) + "\n```")["q"] == CODE


def test_code_blocks_stay_inside_their_step():
    from core.steps import as_list
    assert as_list("1. Read:\n```cpp\nint x;\n```\n2. Done.") == "1. Read:\n   ```cpp\n   int x;\n   ```\n2. Done."


def test_code_fences_are_put_on_their_own_line():
    pytest.importorskip("streamlit")      # core.board draws the page; CI installs only the backend
    from core.board import fix_markdown
    assert fix_markdown("Output? ```cpp\nint x;```") == "Output?\n```cpp\nint x;\n```"
    assert fix_markdown(CODE) == CODE
