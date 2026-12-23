"""Questions about the figures of the course material ("Questions about figures" in Question Generation).

The text models only see page text, so they cannot ask about a diagram's boxes and arrows. Here the
figure of a page is cut out (backend/tasks/figures.py) and sent, with the page text, to a model that
reads images (config llm.vision); the question is shown next to the same figure. A second call then
solves the question without the answer key; only confirmed questions reach the student.
"""
import base64
import logging
import os
import random
import re
import uuid
from typing import Optional

from backend.config import get_config
from backend.indexing.vectorstore import VectorStore, and_filter
from backend.llm.prompts import MATH_RULE
from backend.llm.providers import as_text, get_provider, parse_json
from backend.schemas import format_location
from backend.tasks.figures import figure_box, render_figure

log = logging.getLogger(__name__)
MAX_FIGURE_QUESTIONS = 5
MAX_PAGES_CHECKED = 60        # pages looked at for a figure before giving up
PAGE_TEXT_CHARS = 1500
SPARE_PAGES = 3               # extra figures, for the ones whose question is not usable
WRITE_TOKENS, CHECK_TOKENS = 1500, 1500
# resolution of the figure sent to the model; the smaller one is the second try when the provider says
# the request is too large (Groq's free plan allows a few thousand tokens per minute, image included)
IMAGE_PIXELS = (900_000, 400_000)

FIGURE_SYSTEM = (
    "You write ONE practice question about the figure in the image, for a university course. The "
    "student sees the same figure next to the question, so the question may refer to 'the figure'. "
    "First look carefully: state only what is really drawn (marked points, labels, arrows, values). "
    "Never claim a point, label or connection that is not there, and do not mix up two drawings of "
    "the same image. The question must need the figure AND some thinking: what a part means, why it "
    "holds, what follows from it, what happens if something changes. Do not ask for something that "
    "can simply be copied from the figure, and do not give the answer away in the question. It must "
    "be answerable from the figure and the background. The student does not see the background: never "
    "write 'the text', 'the page' or 'the definition provided'; state what is needed in the question. "
    "The right answer must be exactly true as worded, not just the best of four. Do not carry a "
    "definition over to a case it does not cover (e.g. 'touches at exactly one point' defines the "
    "tangent of a circle, not of any curve). Use the symbols of the figure; if a handwritten letter "
    "is unclear, take the one that is standard for the topic. Write in the language of the background."
    + MATH_RULE + " "
    "Respond with JSON only: "
    '{"format":"mcq|short","question":"...","options":["...","...","...","..."],"explanation":"...",'
    '"correct_answer":"..."}. format mcq: 4 plausible options of which exactly one is right, '
    "correct_answer is one of them word for word, no 'all/none of the above'. format short: options "
    "null, correct_answer is a 1-3 sentence model answer. 'explanation' teaches the solution to a "
    "student who got it wrong, as a numbered Markdown list of 3-5 steps of 1-2 full sentences: what "
    "to look at in the figure, the rule or definition behind it, how it leads to the answer (show the "
    "intermediate algebra or reasoning; 'the figure says so' is not a reason), and for mcq why the "
    "most tempting other option is wrong. Never refer to options by letter or position ('the second "
    "option'): they are shuffled. If the image has no meaningful figure (logo, decoration, "
    'unreadable), respond {"question":null}.'
)

CHECK_SYSTEM = (
    "You check a practice question about the figure in the image before students see it. Be strict: a "
    "wrong question is worse than none. Work in this order. 1) 'seen': what the figure really shows "
    "about the subject of the question (marked points, labels, arrows, values), in one or two "
    "sentences. 2) 'premise_ok': false if the question states or assumes anything about the figure "
    "that is not there or is different (e.g. it speaks of two marked points where one is drawn, or "
    "calls a tangent a secant). 3) Solve the question yourself from the figure, the background and "
    "your knowledge of the subject. An answer counts as right only if it is exactly true as worded, "
    "for the case the question asks about: 'the best of the four' is not enough, and a definition "
    "that holds only for a special case (e.g. the tangent of a circle) is wrong for the general one. "
)
CHECK_MCQ = CHECK_SYSTEM + (
    "'answer': the number of the right option, or null if none is right. 'also_right': the numbers of "
    "other options that could also be defended as right (usually empty). Respond with JSON only: "
    '{"seen":"...","premise_ok":true,"answer":1,"also_right":[]}'
)
CHECK_SHORT = CHECK_SYSTEM + (
    "Then compare with the PROPOSED ANSWER. 'agrees': true only if it is correct and says the same as "
    'your solution. Respond with JSON only: {"seen":"...","premise_ok":true,"agrees":true}'
)


def vision_models(provider: Optional[str]) -> list[tuple[str, str]]:
    """[(provider, model)] that read images, the chosen provider first. Privacy mode (ollama) only
    uses a local model; cloud providers need their API key."""
    models = (get_config()["llm"].get("vision") or {})
    if provider == "ollama":
        return [("ollama", m) for m in _names(models["ollama"])] if models.get("ollama") else []
    order = ([provider] if provider in models else []) + [p for p in models if p != provider]
    return [(p, m) for p in order if p != "ollama" and models.get(p) and os.getenv(f"{p.upper()}_API_KEY")
            for m in _names(models[p])]


def _names(value) -> list[str]:
    """One model name or a list of them (later ones are fallbacks, e.g. when Groq retires a model)."""
    return [str(v) for v in value if v] if isinstance(value, (list, tuple)) else [str(value)]


def figure_pages(course: str, lecture: Optional[int], store: VectorStore, want: int,
                 prefer: Optional[list[dict]] = None) -> list[dict]:
    """Up to `want` (document, page, text, meta) of PDF pages / slides that have a figure; pages of
    `prefer` (the chunks a focus topic found) first, then random pages of the course."""
    where = and_filter([{"course": {"$eq": course}},
                        {"lecture": {"$eq": int(lecture)}} if lecture else None])
    pool = store.get(where=where, limit=2000)
    random.shuffle(pool)
    pages: dict = {}
    for c in (prefer or []) + pool:
        m = c.get("metadata") or {}
        if m.get("source_type") not in ("pdf", "pptx") or not m.get("page"):
            continue
        pages.setdefault((m["document"], int(m["page"])), []).append(c)
    out = []
    for (doc, page), chunks in list(pages.items())[:MAX_PAGES_CHECKED]:
        if figure_box(course, doc, page):
            text = "\n".join(dict.fromkeys(c["text"] for c in chunks))[:PAGE_TEXT_CHARS]
            out.append({"document": doc, "page": page, "text": text, "meta": chunks[0]["metadata"]})
            if len(out) == want:
                break
    return out


class Unreadable(ValueError):
    """The model answered, but not with usable JSON (e.g. cut off): skip this figure, go on."""


def _too_large(message: str) -> bool:
    return bool(re.search(r"too large|\b413\b", message, re.IGNORECASE))


def _error_text(exc: Exception) -> str:
    """The provider's own sentence (with its limits), without the account id."""
    body = getattr(exc, "body", None)
    text = str(body.get("message") or exc) if isinstance(body, dict) else str(exc)
    return re.sub(r"\s*(?:in organization\s*)?`?org_\w+`?", "", text)[:300]


def _hint(message: str) -> str:
    if _too_large(message):
        return "The figure is too large for this account's limit: try another lecture, or fewer questions."
    if re.search(r"\b429\b|rate.?limit", message, re.IGNORECASE):
        return "The rate limit is reached: wait a minute and generate again."
    return "Set another model under llm.vision in config.yaml."


def _vision(models: list[tuple[str, str]], system: str, text: str, images: list[bytes],
            temperature: float, max_tokens: int) -> dict:
    """JSON reply of the first model that answers. `images`: the same figure at falling resolution;
    the next one is used when the request is too large. The model that answered moves to the front of
    `models`, so a retired one is tried only once per test."""
    errors = []
    for provider, model in list(models):
        reply = None
        for png in images:
            url = "data:image/png;base64," + base64.b64encode(png).decode()
            messages = [{"role": "system", "content": system},
                        {"role": "user", "content": [{"type": "text", "text": text},
                                                     {"type": "image_url", "image_url": {"url": url}}]}]
            try:
                reply = get_provider(provider).chat(messages, temperature=temperature, max_tokens=max_tokens,
                                                    json_mode=True, model=model)
                break
            except Exception as exc:  # noqa: BLE001
                log.warning("figure question with %s/%s failed: %s", provider, model, exc)
                error = _error_text(exc)
                if not _too_large(error):
                    break
        if reply is None:
            errors.append(f"{provider}/{model}: {error}")
            continue
        models.remove((provider, model))
        models.insert(0, (provider, model))
        try:
            # reasoning models (e.g. Qwen) may write their thinking first
            data = parse_json(re.sub(r"<think>.*?</think>", "", reply, flags=re.S))
        except ValueError as exc:
            raise Unreadable(str(exc)) from exc
        return data
    raise RuntimeError("; ".join(errors) or "no model that reads images is configured")


# the question leans on the page text, which the student does not see
_UNSEEN_TEXT = re.compile(r"\b(?:page|background|provided|given|accompanying)\s+text\b"
                          r"|\b(?:in|by|to|from)\s+the\s+(?:text|background)\b|\bthe\s+text\s+(?:states|says|defines)\b"
                          r"|\bmetin(?:de|deki|e göre)\b|\bmetne göre\b", re.IGNORECASE)


def _usable(q: dict) -> bool:
    answer, opts = q.get("correct_answer"), q.get("options")
    if not q.get("question") or not answer or _UNSEEN_TEXT.search(q["question"]):
        return False
    if str(q.get("format") or "").lower() != "mcq":
        return True
    if not (isinstance(opts, list) and len(opts) == 4 and len(set(map(str, opts))) == 4 and answer in opts):
        return False
    # "Which class has the keyword 'static'?" -> "Static": only the right option is named in the question
    named = [o for o in opts if len(str(o)) > 2
             and re.search(rf"(?<!\w){re.escape(str(o).lower())}(?!\w)", q["question"].lower())]
    return named != [answer]


def _confirmed(models, q: dict, images: list[bytes], page_text: str) -> bool:
    """A second look at the figure: is what the question says about it true, and does solving it
    without knowing the key give the same answer?"""
    text = f"BACKGROUND:\n{page_text}\n\nQUESTION:\n{q['question']}\n\n"
    if str(q.get("format") or "").lower() == "mcq":
        opts = random.sample(q["options"], 4)      # not the writer's order: it favours some positions
        text += "OPTIONS:\n" + "\n".join(f"{i}. {o}" for i, o in enumerate(opts, 1))
        r = _vision(models, CHECK_MCQ, text, images, 0.0, CHECK_TOKENS)
        right = str(opts.index(q["correct_answer"]) + 1)
        also = r.get("also_right")
        also = also if isinstance(also, list) else [also] if also else []
        ok = str(r.get("answer")) == right and not [x for x in also if str(x) != right]
    else:
        r = _vision(models, CHECK_SHORT, f"{text}PROPOSED ANSWER:\n{q['correct_answer']}", images, 0.0,
                    CHECK_TOKENS)
        ok = r.get("agrees") is True
    ok = ok and r.get("premise_ok") is True
    if not ok:
        log.info("figure question dropped by the check: %s | %s", q["question"], r)
    return ok


def figure_questions(course: str, lecture: Optional[int], n: int, difficulty: str,
                     provider: Optional[str], store: VectorStore,
                     prefer: Optional[list[dict]] = None) -> tuple[list[dict], Optional[str]]:
    """(questions, note). Every question is checked by a second look at the figure and dropped if that
    does not confirm it. note says why fewer than n came back (no figures, no image model, ...)."""
    n = max(0, min(int(n or 0), MAX_FIGURE_QUESTIONS))
    if not n:
        return [], None
    models = vision_models(provider)
    if not models:
        return [], ("Questions about figures need a model that reads images: set GROQ_API_KEY or "
                    "OPENAI_API_KEY, or llm.vision.ollama in config.yaml for privacy mode.")
    pages = figure_pages(course, lecture, store, n + SPARE_PAGES, prefer)
    out, dropped = [], 0
    for p in pages:
        if len(out) == n:
            break
        try:
            images = [render_figure(course, p["document"], p["page"], size) for size in IMAGE_PIXELS]
            q = _vision(models, FIGURE_SYSTEM, f"Difficulty: {difficulty}.\nBACKGROUND:\n{p['text']}", images,
                        0.5, WRITE_TOKENS)
            if not _usable(q):
                continue
            if not _confirmed(models, q, images, p["text"]):
                dropped += 1
                continue
        except Unreadable as exc:
            log.warning("figure question on %s p. %s: unreadable reply: %s", p["document"], p["page"], exc)
            continue
        except Exception as exc:  # noqa: BLE001
            return out, f"The model that reads images could not be used — {exc} {_hint(str(exc))}"
        mcq = str(q.get("format") or "").lower() == "mcq"
        out.append({"id": uuid.uuid4().hex[:8], "type": "Multiple Choice" if mcq else "Short Answer",
                    "difficulty": difficulty, "question": q["question"],
                    "options": q["options"] if mcq else None, "correct_answer": q["correct_answer"],
                    "explanation": as_text(q.get("explanation")), "source": format_location(p["meta"]),
                    "kind": None, "final_answer": None, "lecture": p["meta"].get("lecture"),
                    "figure": {"document": p["document"], "page": p["page"]}, "figure_question": True})
    if len(out) == n:
        return out, None
    why = ("the selected material has few pages with a figure" if len(pages) < n else
           "no usable question could be written about the other figures")
    if dropped:
        why = f"{dropped} did not pass the answer check" + (f", and {why}" if len(pages) < n else "")
    return out, f"Only {len(out)} of {n} questions about figures: {why}."
