"""Generated questions never point at something the student cannot see: a question about a figure
gets the figure of its source page (cut out of the PDF), otherwise it is dropped; questions that
point at an exam are always dropped (backend/tasks/figures.py)."""
import json

import pytest

pymupdf = pytest.importorskip("pymupdf")
from backend.tasks import figures  # noqa: E402


@pytest.mark.parametrize("text", [
    "What does the figure above show?", "In the following graph, what is the cut-off frequency?",
    "Using Figure 3, find the period.", "Aşağıdaki şekilde gösterilen sinyalin periyodu nedir?",
    "Şekildeki devrenin çıkışı nedir?", "Verilen grafikte hangi frekans baskındır?", "Tabloda verilen değerlere göre"])
def test_figure_references_are_found(text):
    assert figures.refers_to_figure(text)


@pytest.mark.parametrize("text", [
    "What is the average lookup time of a hash table?", "Bir sinyalin periyodu nasıl bulunur?",
    "Explain what a truth table lists.", "Draw the block diagram of an FIR filter in words."])
def test_ordinary_questions_are_not_figure_questions(text):
    assert not figures.refers_to_figure(text)


@pytest.mark.parametrize("text", ["As in the midterm figure, what is x?", "Vizedeki soruya göre", "Sınavdaki grafikte"])
def test_exam_references_are_found(text):
    assert figures.refers_to_exam(text)


@pytest.fixture
def pdf(tmp_path, monkeypatch):
    """Page 1: text and a picture (the figure); page 2: text only."""
    path = tmp_path / "L1.pdf"
    doc = pymupdf.open()
    p1 = doc.new_page(width=600, height=800)
    p1.insert_text((50, 60), "The signal x(n) is shown below; its period is 4.")
    pix = pymupdf.Pixmap(pymupdf.csRGB, pymupdf.IRect(0, 0, 60, 40), False)
    pix.set_rect(pix.irect, (30, 90, 200))
    p1.insert_image(pymupdf.Rect(100, 200, 500, 500), pixmap=pix)
    doc.new_page(width=600, height=800).insert_text((50, 60), "Only text on this page.")
    doc.save(path)
    import backend.tasks.board as board
    monkeypatch.setattr(board, "pdf_for", lambda course, document: path)
    figures._box.cache_clear()
    return path


def test_figure_box_finds_the_picture_and_not_text_pages(pdf):
    x0, y0, x1, y1 = figures.figure_box("C", "L1.pdf", 1)
    # the picture keeps its 3:2 aspect inside the 400x300 box: y 216.7-483.3, plus the margin
    assert 90 <= x0 <= 100 and 205 <= y0 <= 215 and 500 <= x1 <= 510 and 485 <= y1 <= 495
    assert figures.figure_box("C", "L1.pdf", 2) is None
    png = figures.render_figure("C", "L1.pdf", 1)
    assert png[:4] == b"\x89PNG"
    with pytest.raises(LookupError):
        figures.render_figure("C", "L1.pdf", 2)


def meta(page):
    return {"course": "C", "document": "L1.pdf", "page": page, "source_type": "pdf"}


def test_attach_figure_decides_per_question(pdf):
    q = {"question": "What is the period of the signal in the figure above?"}
    assert figures.attach_figure(q, meta(1)) and q["figure"] == {"document": "L1.pdf", "page": 1}
    q = {"question": "What is the period of the signal in the figure above?"}
    assert not figures.attach_figure(q, meta(2))              # no figure on that page: dropped
    q = {"question": "Sketch it", "options": None}
    assert figures.attach_figure(q, meta(1), wants_figure=True) and "figure" in q
    q = {"question": "What is the period of x(n)=cos(pi n/2)?"}
    assert figures.attach_figure(q, meta(2)) and "figure" not in q   # self-contained: kept as is
    q = {"question": "As in the midterm, what is the period?"}
    assert not figures.attach_figure(q, meta(1))              # never refers to an exam
    q = {"question": "Period?"}
    assert not figures.attach_figure(q, {"document": "v.mp4", "source_type": "video", "course": "C"},
                                     wants_figure=True)


def test_generation_drops_questions_about_figures_the_student_cannot_see(pdf, monkeypatch):
    import backend.tasks.question_gen as qg
    reply = {"questions": [
        {"format": "tf", "question": "The graph shown above is periodic.", "correct_answer": "True", "source_index": 2},
        {"format": "tf", "question": "The signal in the figure above has period 4.", "correct_answer": "True",
         "source_index": 1},
        {"format": "tf", "question": "Vizedeki şekle göre sinyal periyodiktir.", "correct_answer": "False",
         "source_index": 1},
        {"format": "tf", "question": "A periodic signal repeats itself.", "correct_answer": "True", "source_index": 2}]}
    monkeypatch.setattr(qg, "chat_with_fallback", lambda *a, **k: (json.dumps(reply), "groq"))

    class S:
        def get(self, where=None, limit=None):
            return [{"text": "page 1", "metadata": {**meta(1), "lecture": 1}},
                    {"text": "page 2", "metadata": {**meta(2), "lecture": 1}}]
    monkeypatch.setattr(qg.random, "sample", lambda pool, k: pool[:k])
    out = qg.generate_questions("C", None, counts={"True/False": 4}, store=S())
    assert [q["question"] for q in out] == ["The signal in the figure above has period 4.",
                                            "A periodic signal repeats itself."]
    assert out[0]["figure"] == {"document": "L1.pdf", "page": 1} and "figure" not in out[1]


@pytest.mark.parametrize("text, missing", [
    ("In the program fragment shown, what value is printed for count after the loop terminates?", True),
    ("What is the output of the code shown?", True),
    ("Aşağıdaki kodun çıktısı nedir?", True),
    ("What does the following code print?\n```cpp\nint x = 1;\ncout << x;\n```", False),
    ("Given function f(x)=x^2, find f(3).", False),
    ("Given the output y(n)=x(2n), find y(1).", False),
    ("What does a while loop do?", False)])
def test_questions_about_code_must_contain_it(text, missing):
    assert figures.refers_to_missing_code(text) is missing
    assert figures.attach_figure({"question": text}, meta(2)) is not missing
