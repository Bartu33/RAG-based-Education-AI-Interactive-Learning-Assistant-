"""Figures for generated questions.

A question may only refer to a figure, graph or table that the student can see. When a generated
question does (it says so, or its text points at "the figure" / "aşağıdaki şekil" ...), the figure
of its source page is cut out of the PDF / slide and shown next to the question. If that page has
no figure, the question is dropped. Questions that point at an exam ("in the midterm figure") are
always dropped: the student never sees that exam.

Only the figure region is shown, not the whole page, so the page text does not give the answer away.
"""
import re
from functools import lru_cache
from typing import Optional

MIN_AREA = 0.04      # a figure covers at least this share of the page (logos, icons are smaller)
MAX_AREA = 0.80      # larger regions are slide backgrounds / page frames, not figures
MIN_SIDE_RATIO = 0.15  # thinner regions (header / footer bars, rules) are decoration, not figures
MARGIN = 8           # points around the figure
ZOOM = 2.0

_FIGURE_EN = re.compile(
    r"\b(?:the|this|these|following|above|below|given|shown|attached|accompanying)\s+"
    r"(?:figures?|fig\.?|diagrams?|graphs?|plots?|charts?|tables?|images?|pictures?|slides?|circuits?|drawings?)\b"
    r"|\b(?:figure|fig\.?|table)\s*\d|\bshown\s+(?:above|below|in\s+the)\b", re.IGNORECASE)
_FIGURE_TR = re.compile(
    r"(?:aşağıdaki|yukarıdaki|verilen|gösterilen|ekteki|şu)\s+(?:\w+\s+)?"
    r"(?:şekil|grafi[kğ]|tablo|diyagram|görsel|resim|devre|slayt|çizim)\w*"
    r"|\bşekil\s*\d|\bşekil(?:de|deki|e|i)\b|\bgrafi(?:kte|kteki|ğe|ği)\b|\btablo(?:da|daki|ya|yu)\b|\bslayt(?:ta|taki)\b",
    re.IGNORECASE)
_EXAM = re.compile(r"\b(?:midterm|final\s+exam|past\s+exam|previous\s+exam|in\s+the\s+exam)\b"
                   r"|\bvize\w*|\bfinal\s+sınav\w*|\bsınav(?:da|daki)\b", re.IGNORECASE)


_CODE_REF = re.compile(
    r"\b(?:the|this|following|above|below|given|shown)\s+(?:\w+\s+)?"
    r"(?:code|program|fragment|snippet|listing|loop|pseudocode)\b(?:\s+(?:shown|above|below))?"
    r"|\b(?:code|program|fragment|snippet|listing|pseudocode)\s+(?:shown|above|below|given)\b"
    r"|(?:aşağıdaki|yukarıdaki|verilen|gösterilen)\s+(?:\w+\s+)?(?:kod|program|fonksiyon|döngü|çıktı)\w*", re.IGNORECASE)
_DEICTIC_CODE = re.compile(r"\b(?:shown|above|below|following|given)\b|aşağıdaki|yukarıdaki|verilen|gösterilen",
                           re.IGNORECASE)


def refers_to_missing_code(text: str) -> bool:
    """The question points at code ("the program fragment shown") but does not contain any."""
    if "```" in (text or "") or len([l for l in (text or "").splitlines() if l.strip()]) >= 3:
        return False
    return any(_DEICTIC_CODE.search(m.group(0)) for m in _CODE_REF.finditer(text or ""))


def refers_to_exam(text: str) -> bool:
    return bool(_EXAM.search(text or ""))


def refers_to_figure(text: str) -> bool:
    return bool(_FIGURE_EN.search(text or "") or _FIGURE_TR.search(text or ""))


def _regions(page) -> list:
    """Candidate figure rectangles of a PyMuPDF page: raster images and clusters of vector drawings."""
    import pymupdf
    rects = []
    for img in page.get_images(full=True):
        try:
            rects += page.get_image_rects(img[0])
        except Exception:  # noqa: BLE001
            continue
    try:
        rects += page.cluster_drawings()
    except Exception:  # noqa: BLE001  (older PyMuPDF)
        pass
    area = abs(page.rect)
    out = []
    for r in rects:
        r = pymupdf.Rect(r) & page.rect
        thin = min(r.width, r.height) < MIN_SIDE_RATIO * max(r.width, r.height)
        if area and MIN_AREA <= abs(r) / area <= MAX_AREA and not thin:
            out.append(r)
    return out


@lru_cache(maxsize=256)
def _box(pdf: str, mtime: float, page: int) -> Optional[tuple]:
    import pymupdf
    with pymupdf.open(pdf) as doc:
        if not 1 <= page <= doc.page_count:
            return None
        p = doc[page - 1]
        regions = _regions(p)
        if not regions:
            return None
        best = max(regions, key=lambda r: abs(r))
        # parts of the same figure (e.g. a plot and its axis image) next to the biggest one join it
        for r in regions:
            if r != best and best.intersects(r + (-MARGIN, -MARGIN, MARGIN, MARGIN)):
                best |= r
        best = (best + (-MARGIN, -MARGIN, MARGIN, MARGIN)) & p.rect
        return tuple(best)


def figure_box(course: str, document: str, page: Optional[int]) -> Optional[tuple]:
    """(x0, y0, x1, y1) of the main figure on that PDF page / slide, or None."""
    if not page:
        return None
    from backend.tasks.board import pdf_for
    try:
        pdf = pdf_for(course, document)
        return _box(str(pdf), pdf.stat().st_mtime, int(page))
    except Exception:  # noqa: BLE001  (missing file, no LibreOffice, damaged PDF: no figure)
        return None


def render_figure(course: str, document: str, page: int, max_pixels: Optional[int] = None) -> bytes:
    """The figure region of the page as PNG; with max_pixels at a lower resolution when it is larger
    (slides can be 1920 points wide, and every pixel sent to a model costs tokens)."""
    import pymupdf
    from backend.tasks.board import pdf_for
    box = figure_box(course, document, page)
    if box is None:
        raise LookupError(f"No figure on page {page} of {document}")
    zoom = ZOOM
    if max_pixels:
        zoom = min(zoom, (max_pixels / max(1.0, (box[2] - box[0]) * (box[3] - box[1]))) ** 0.5)
    with pymupdf.open(pdf_for(course, document)) as doc:
        pix = doc[int(page) - 1].get_pixmap(matrix=pymupdf.Matrix(zoom, zoom), clip=pymupdf.Rect(box), alpha=False)
        return pix.tobytes("png")


def attach_figure(q: dict, meta: dict, wants_figure: bool = False) -> bool:
    """Decide what to do with a generated question. Returns False when it must be dropped; when it
    needs a figure that exists, q["figure"] = {"document", "page"} is set."""
    text = f"{q.get('question', '')} {' '.join(map(str, q.get('options') or []))}"
    if refers_to_exam(text) or refers_to_missing_code(q.get("question", "")):
        return False
    if not (wants_figure or refers_to_figure(text)):
        return True
    if meta.get("source_type") not in ("pdf", "pptx") or not meta.get("page"):
        return False
    if figure_box(meta["course"], meta["document"], meta["page"]) is None:
        return False
    q["figure"] = {"document": meta["document"], "page": int(meta["page"])}
    return True
