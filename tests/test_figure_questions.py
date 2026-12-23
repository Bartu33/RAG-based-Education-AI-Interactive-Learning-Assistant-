"""Questions about figures (vision model), the step list of explanations, figure-aware /generate."""
import json
import sys
from pathlib import Path

import pymupdf
import pytest

from backend.tasks import figure_questions as fq, figures, question_gen as qg

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "rag_ui"))
from core.steps import as_list, steps_of  # noqa: E402


# --- explanations shown one step per line ---
def test_steps_in_one_paragraph_are_split():
    t = ("1. Recognize that $|x|$ equals $x$ when $x>0$ and $-x$ when $x<0$. 2. Differentiate each piece. "
         "3. At $x=0$ the limits differ. 4. Combine the pieces.")
    assert steps_of(t) == ["Recognize that $|x|$ equals $x$ when $x>0$ and $-x$ when $x<0$.",
                           "Differentiate each piece.", "At $x=0$ the limits differ.", "Combine the pieces."]
    assert as_list(t).splitlines()[1] == "2. Differentiate each piece."


@pytest.mark.parametrize("text", ["Since x < 0. 2 is not a step here.", "Plain explanation.", ""])
def test_text_without_numbered_steps_is_kept(text):
    assert as_list(text) == text and len(steps_of(text)) <= 1


def test_steps_on_their_own_lines_and_step_labels():
    assert steps_of("Intro.\n1. a\n2. b") == ["Intro.\n\na", "b"]
    assert steps_of("**Step 1:** look **Step 2:** apply") == ["look", "apply"]


# --- which image model ---
def test_vision_models_order_keys_and_privacy(monkeypatch):
    cfg = {"llm": {"vision": {"groq": "scout", "openai": "4o-mini", "ollama": None}}}
    monkeypatch.setattr(fq, "get_config", lambda: cfg)
    monkeypatch.setenv("GROQ_API_KEY", "x"); monkeypatch.setenv("OPENAI_API_KEY", "y")
    assert fq.vision_models("openai") == [("openai", "4o-mini"), ("groq", "scout")]
    monkeypatch.delenv("OPENAI_API_KEY")
    assert fq.vision_models("groq") == [("groq", "scout")]
    assert fq.vision_models("ollama") == []          # privacy mode never sends images to a cloud
    cfg["llm"]["vision"]["ollama"] = "qwen2.5vl:7b"
    assert fq.vision_models("ollama") == [("ollama", "qwen2.5vl:7b")]


# --- generation ---
@pytest.fixture
def course_pdf(tmp_path, monkeypatch):
    doc = pymupdf.open()
    for i in range(3):
        page = doc.new_page()
        page.insert_text((72, 72), f"Slide {i + 1}")
        if i != 1:   # pages 1 and 3 have a figure
            page.draw_rect(pymupdf.Rect(100, 200, 500, 500), color=(0, 0, 1), fill=(0.8, 0.8, 1))
    pdf = tmp_path / "L.pdf"; doc.save(pdf)
    from backend.tasks import board
    monkeypatch.setattr(board, "pdf_for", lambda course, document: pdf)
    figures._box.cache_clear()
    return pdf


class Store:
    def get(self, where=None, limit=None, with_embeddings=False):
        return [{"text": f"text of page {p}", "metadata": {"source_type": "pdf", "document": "L.pdf",
                                                            "page": p, "lecture": 1, "course": "C"}}
                for p in (1, 2, 3)]


def check_reply(messages, reply, **changes):
    """What a checker that agrees with `reply` answers; `changes` make it disagree."""
    r = {"seen": "a box", "premise_ok": True}
    if messages[0]["content"] == fq.CHECK_MCQ:
        lines = messages[1]["content"][0]["text"].split("OPTIONS:\n")[1].splitlines()
        r.update(also_right=[], answer=next(int(l[0]) for l in lines if l[3:] == reply["correct_answer"]))
    else:
        r["agrees"] = True
    return {**r, **changes}


def vision_reply(monkeypatch, reply, **check):
    sent = []

    class P:
        def chat(self, messages, **kw):
            sent.append((messages, kw))
            writing = messages[0]["content"] == fq.FIGURE_SYSTEM
            return json.dumps(reply if writing else check_reply(messages, reply, **check))
    monkeypatch.setattr(fq, "vision_models", lambda p: [("groq", "scout")])
    monkeypatch.setattr(fq, "get_provider", lambda name: P())
    monkeypatch.setattr("backend.personalization.tag_questions", lambda c, qs: qs)
    return sent


def test_only_figure_questions(monkeypatch, course_pdf):
    sent = vision_reply(monkeypatch, {"format": "mcq", "question": "In the figure, what does the box show?",
                                      "options": ["a", "b", "c", "d"], "correct_answer": "c",
                                      "explanation": "1. Look. 2. Read."})
    notes = []
    out = qg.generate_questions("C", None, counts={"Multiple Choice": 0}, figures=2, store=Store(), notes=notes)
    assert len(out) == 2 and notes == []
    assert {q["figure"]["page"] for q in out} == {1, 3}          # page 2 has no figure
    assert all(q["type"] == "Multiple Choice" and q["figure_question"] for q in out)
    image = sent[0][0][1]["content"][1]
    assert image["type"] == "image_url" and image["image_url"]["url"].startswith("data:image/png;base64,")
    assert sent[0][1]["model"] == "scout"


def test_too_few_figures_gives_a_note(monkeypatch, course_pdf):
    vision_reply(monkeypatch, {"format": "short", "question": "What does the figure show?",
                               "options": None, "correct_answer": "a box", "explanation": ""})
    notes = []
    out = qg.generate_questions("C", None, counts={}, figures=4, store=Store(), notes=notes)
    assert len(out) == 2 and out[0]["type"] == "Short Answer" and "Only 2 of 4" in notes[0]


def test_no_image_model_gives_a_note(monkeypatch, course_pdf):
    monkeypatch.setattr(fq, "vision_models", lambda p: [])
    monkeypatch.setattr("backend.personalization.tag_questions", lambda c, qs: qs)
    notes = []
    assert qg.generate_questions("C", None, counts={}, figures=1, store=Store(), notes=notes) == []
    assert "reads images" in notes[0]


def test_figures_count_toward_the_test_limit():
    with pytest.raises(ValueError):
        qg.generate_questions("C", None, counts={"Multiple Choice": 10, "True/False": 10}, figures=1, store=Store())


def test_explanation_given_as_a_list():
    from backend.llm.providers import as_text
    steps = ["1. Recall the definition.", "Check x(n)=x(-n) for all 2 cases.", ""]
    assert steps_of(steps) == ["Recall the definition.", "Check x(n)=x(-n) for all 2 cases."]
    assert as_list(steps) == "1. Recall the definition.\n2. Check x(n)=x(-n) for all 2 cases."
    assert as_text(steps) == "1. Recall the definition.\n2. Check x(n)=x(-n) for all 2 cases."
    assert as_text(None) == "" and as_text("plain") == "plain"


def test_retired_model_falls_back_and_errors_are_shown(monkeypatch, course_pdf):
    cfg = {"llm": {"vision": {"groq": ["old", "new"], "ollama": None}}}
    monkeypatch.setattr(fq, "get_config", lambda: cfg)
    monkeypatch.setenv("GROQ_API_KEY", "x"); monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    assert fq.vision_models("groq") == [("groq", "old"), ("groq", "new")]
    reply = {"format": "short", "question": "What does the figure show?", "correct_answer": "a box"}

    class P:
        def chat(self, messages, model=None, **kw):
            if model == "old":
                raise RuntimeError("model_not_found")
            return "<think>{x}</think>" + json.dumps(
                reply if messages[0]["content"] == fq.FIGURE_SYSTEM else check_reply(messages, reply))
    monkeypatch.setattr(fq, "get_provider", lambda name: P())
    monkeypatch.setattr("backend.personalization.tag_questions", lambda c, qs: qs)
    assert len(qg.generate_questions("C", None, counts={}, figures=1, store=Store())) == 1
    cfg["llm"]["vision"]["groq"] = ["old"]
    notes = []
    qg.generate_questions("C", None, counts={}, figures=1, store=Store(), notes=notes)
    assert "groq/old: model_not_found" in notes[0]


# --- the answer check ---
MCQ = {"format": "mcq", "question": "What does the blue line in the figure show?",
       "options": ["secant", "tangent", "normal", "chord"], "correct_answer": "tangent",
       "explanation": "1. Look at the marked point.\n2. This corresponds to the second option provided."}


@pytest.mark.parametrize("check", [{"premise_ok": False}, {"answer": None}, {"answer": 9},
                                   {"also_right": [9]}])
def test_unconfirmed_mcq_is_dropped(monkeypatch, course_pdf, check):
    sent = vision_reply(monkeypatch, MCQ, **check)
    notes = []
    assert qg.generate_questions("C", None, counts={}, figures=1, store=Store(), notes=notes) == []
    assert "Only 0 of 1" in notes[0] and "2 did not pass the answer check" in notes[0]
    asked = sent[1][0][1]["content"][0]["text"]
    assert "Look at the marked point" not in asked and "correct_answer" not in asked   # solved without the key


def test_unconfirmed_short_answer_is_dropped(monkeypatch, course_pdf):
    vision_reply(monkeypatch, {"format": "short", "question": "Why?", "correct_answer": "x"}, agrees=False)
    assert qg.generate_questions("C", None, counts={}, figures=1, store=Store()) == []


def test_option_position_is_replaced_by_its_text(monkeypatch, course_pdf):
    vision_reply(monkeypatch, MCQ)
    q = qg.generate_questions("C", None, counts={}, figures=1, store=Store())[0]
    assert q["explanation"].endswith("This corresponds to tangent.")


@pytest.mark.parametrize("text, expected", [
    ("Option B is wrong, (C) is not named.", "b is wrong, (C) is not named."),
    ("Doğru cevap ikinci seçenektir.", "Doğru cevap b."),
    ("İkinci şık yanlış; D şıkkı doğru.", "b yanlış; d doğru."),
    ("The second equation and an optional step; option a is lower case.",
     "The second equation and an optional step; option a is lower case.")])
def test_name_options(text, expected):
    assert qg.name_options(text, ["a", "b", "c", "d"]) == expected


def test_question_that_gives_its_answer_away_is_not_used():
    q = {"format": "mcq", "question": "Which storage class has the keyword 'static'?",
         "options": ["Static", "Register", "Automatic", "External"], "correct_answer": "Static"}
    assert not fq._usable(q)
    assert fq._usable({**q, "question": "Is a register or a static variable kept after the call?"})
    assert fq._usable({**q, "question": "Which class keeps its value between calls?"})


@pytest.mark.parametrize("question, ok", [
    ("The page text states that the converse is false. Why does the function fail?", False),
    ("Based on the definition provided in the text, what is the limit of the slope?", False),
    ("Metne göre şekildeki doğru neyi gösterir?", False),
    ("In the figure, what does the text label next to the arrow mean?", True),
    ("Based on the graph in the figure, why is the function not differentiable at 0?", True)])
def test_question_must_not_lean_on_unseen_text(question, ok):
    assert fq._usable({"format": "short", "question": question, "correct_answer": "x"}) is ok


def test_cut_off_reply_skips_the_figure_and_rate_limit_is_explained(monkeypatch, course_pdf):
    replies = ["<think>never ends", json.dumps(MCQ), None]

    class P:
        def chat(self, messages, **kw):
            r = replies.pop(0)
            return r if r is not None else json.dumps(check_reply(messages, MCQ))
    monkeypatch.setattr(fq, "vision_models", lambda p: [("groq", "q")])
    monkeypatch.setattr(fq, "get_provider", lambda name: P())
    monkeypatch.setattr("backend.personalization.tag_questions", lambda c, qs: qs)
    assert len(qg.generate_questions("C", None, counts={}, figures=1, store=Store())) == 1

    class Limited:
        def chat(self, messages, **kw):
            raise RuntimeError("Error code: 429 - rate_limit_exceeded")
    monkeypatch.setattr(fq, "get_provider", lambda name: Limited())
    notes = []
    qg.generate_questions("C", None, counts={}, figures=1, store=Store(), notes=notes)
    assert "wait a minute" in notes[0]


# --- size of the image ---
def _size(png):
    pix = pymupdf.Pixmap(png)
    return pix.width * pix.height


def test_figure_of_a_large_slide_is_sent_at_a_lower_resolution(tmp_path, monkeypatch):
    doc = pymupdf.open()
    doc.new_page(width=1920, height=1080).draw_rect(pymupdf.Rect(200, 150, 1700, 950), color=(0, 0, 1),
                                                    fill=(0.8, 0.8, 1))
    pdf = tmp_path / "big.pdf"; doc.save(pdf)
    monkeypatch.setattr("backend.tasks.board.pdf_for", lambda course, document: pdf)
    figures._box.cache_clear()
    assert _size(figures.render_figure("C", "big.pdf", 1)) > 4_500_000                 # what the student sees
    assert 850_000 < _size(figures.render_figure("C", "big.pdf", 1, 900_000)) < 920_000


def test_too_large_request_is_retried_with_a_smaller_image(monkeypatch, course_pdf):
    sizes = []

    class TooLarge(Exception):
        body = {"message": "Request too large for model `q` in organization `org_01abc` service tier `on_demand` "
                           "on tokens per minute (TPM): Limit 8000, Requested 9100"}

    class P:
        limit = 100_000

        def chat(self, messages, **kw):
            import base64
            url = messages[1]["content"][1]["image_url"]["url"]
            sizes.append(_size(base64.b64decode(url.split(",")[1])))
            if sizes[-1] > self.limit:
                raise TooLarge("Error code: 429")
            return json.dumps(MCQ if messages[0]["content"] == fq.FIGURE_SYSTEM else check_reply(messages, MCQ))
    monkeypatch.setattr(fq, "IMAGE_PIXELS", (200_000, 50_000))
    monkeypatch.setattr(fq, "vision_models", lambda p: [("groq", "q")])
    monkeypatch.setattr(fq, "get_provider", lambda name: P())
    monkeypatch.setattr("backend.personalization.tag_questions", lambda c, qs: qs)
    assert len(qg.generate_questions("C", None, counts={}, figures=1, store=Store())) == 1
    assert sizes[0] > 100_000 > sizes[1]
    monkeypatch.setattr(P, "limit", 0)
    notes = []
    qg.generate_questions("C", None, counts={}, figures=1, store=Store(), notes=notes)
    assert "Limit 8000, Requested 9100" in notes[0] and "org_" not in notes[0]
    assert "too large for this account" in notes[0] and "wait a minute" not in notes[0]
