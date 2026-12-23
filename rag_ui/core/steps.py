"""Worked solutions shown one step per line (like the Q&A board), whatever form the model wrote them in.

Models write "1. … 2. … 3. …" sometimes on separate lines and sometimes in one paragraph; both are
split into steps here. Only a numbering that counts up from 1 is taken as steps, so "x < 0. 2 is …"
or "version 2. Then …" are not split by mistake. No Streamlit, no backend import: testable alone.
"""
import re

_MARK = re.compile(r"(?:(?<=^)|(?<=\s))(?:\*\*)?(?:step\s*|adım\s*)?(\d{1,2})[.):](?:\*\*)?\s+", re.IGNORECASE)


def steps_of(text) -> list[str]:
    """The steps of an explanation; a single item when it has no 1, 2, 3 … numbering.
    A list (some models return the steps as a JSON array) is taken step by step."""
    if isinstance(text, (list, tuple)):
        items = (str(x).strip() for x in text)
        return [s for s in ((_MARK.sub("", x, count=1) if _MARK.match(x) else x).strip() for x in items) if s]
    text = str(text or "").strip()
    if not text:
        return []
    cuts, want = [], 1
    for m in _MARK.finditer(text):
        if int(m.group(1)) == want:
            cuts.append(m)
            want += 1
    if len(cuts) < 2:
        return [text]
    steps = []
    intro = text[:cuts[0].start()].strip()
    for i, m in enumerate(cuts):
        end = cuts[i + 1].start() if i + 1 < len(cuts) else len(text)
        steps.append(text[m.end():end].strip())
    if intro:
        steps[0] = f"{intro}\n\n{steps[0]}"
    return [s for s in steps if s]


def as_list(text) -> str:
    """The explanation as a Markdown numbered list (one step per line), or unchanged."""
    steps = steps_of(text)
    if len(steps) < 2:
        return steps[0] if steps else ""
    # following lines are indented, so a code block stays a code block inside its step
    return "\n".join(f"{n}. " + s.replace("\n", "\n   ") for n, s in enumerate(steps, 1))
