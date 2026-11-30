"""Split notebooks into parts by markdown headings and match parts loosely by heading text."""
import difflib
import re
from collections import Counter

MATCH_THRESHOLD = 0.8
HANDOUT_SHARE = 0.6
MIN_NOTEBOOKS = 3


def _source(cell) -> str:
    src = cell["source"]
    return "".join(src) if isinstance(src, list) else src


def _heading_line(cell):
    """First non-empty line of a markdown cell if it is a '#' heading, else None."""
    if cell["cell_type"] != "markdown":
        return None
    for line in _source(cell).splitlines():
        if line.strip():
            return line.strip() if line.strip().startswith("#") else None
    return None


def split_by_headings(cells) -> list[dict]:
    parts = [{"heading": "", "level": 0, "cells": []}]
    for cell in cells:
        line = _heading_line(cell)
        if line is not None:
            level = len(line) - len(line.lstrip("#"))
            heading = re.sub(r"[#*_]", "", line).strip()
            parts.append({"heading": heading, "level": level, "cells": []})
        parts[-1]["cells"].append(cell)
    if not parts[0]["cells"]:
        parts.pop(0)
    return parts


def norm_heading(text: str) -> str:
    t = re.sub(r"[#*_`]", "", text).lower().strip()
    t = re.sub(r"^\d+(\.\d+)*\.?\s+", "", t)
    t = re.sub(r"[^\w\s]", "", t)
    return re.sub(r"\s+", " ", t).strip()


POINTS_NOTE = re.compile(r"\(\s*\d+(\.\d+)?\s*(points?|pts?|marks?)?\s*\)", re.I)


def heading_key(text: str) -> tuple[tuple, str]:
    """(digit runs, text without digits): numbers are compared exactly, words loosely.
    A points note such as "(1 point)" is not part of the heading's name and is dropped."""
    text = POINTS_NOTE.sub(" ", text)
    words = re.sub(r"\d+", " ", norm_heading(text))
    return tuple(re.findall(r"\d+", text)), re.sub(r"\s+", " ", words).strip()


TIE = 0.02  # parts scoring this close to the best match are as good a match


def _scores(parts, heading: str) -> list[tuple[float, int]]:
    """(similarity, index) of every part whose heading can match `heading`."""
    want_digits, want = heading_key(heading)
    out = []
    for i, p in enumerate(parts):
        have_digits, have = heading_key(p["heading"])
        if not want or not have:
            continue
        if want_digits and have_digits and want_digits != have_digits:
            continue
        out.append((difflib.SequenceMatcher(None, want, have).ratio(), i))
    return out


def match_count(parts, heading: str) -> int:
    """How many parts match `heading` as well as the best one does (0 when none passes MATCH_THRESHOLD)."""
    scores = _scores(parts, heading)
    best = max((r for r, _ in scores), default=0.0)
    if best < MATCH_THRESHOLD:
        return 0
    return sum(1 for r, _ in scores if r >= best - TIE)


def find_part(parts, heading: str):
    """Cells of the closest part (the first on a tie) plus its deeper subsections; None below MATCH_THRESHOLD."""
    best, best_i = 0.0, None
    for ratio, i in _scores(parts, heading):
        if ratio > best:
            best, best_i = ratio, i
    if best_i is None or best < MATCH_THRESHOLD:
        return None
    cells = list(parts[best_i]["cells"])
    for p in parts[best_i + 1:]:
        if p["level"] <= parts[best_i]["level"]:
            break
        cells += p["cells"]
    return cells


def derive_handout(notebooks: list[list]) -> list:
    """Cells shared by most notebooks: the template the students started from."""
    if len(notebooks) < MIN_NOTEBOOKS:
        return []
    counts = Counter()
    for cells in notebooks:
        counts.update({_source(c).strip() for c in cells if _source(c).strip()})
    keep = {s for s, n in counts.items() if n >= HANDOUT_SHARE * len(notebooks)}
    best = max(notebooks, key=lambda cells: len({_source(c).strip() for c in cells} & keep))
    seen, out = set(), []
    for c in best:
        s = _source(c).strip()
        if s in keep and s not in seen:
            seen.add(s)
            out.append(c)
    return out


def outline(parts, lines: int = 3) -> str:
    blocks = []
    for p in parts:
        head = "#" * p["level"] + " " + p["heading"]
        src = [ln for c in p["cells"] for ln in _source(c).splitlines() if ln.strip()]
        body = [ln for ln in src if ln.strip("# *_") != p["heading"].strip("# *_")] if p["level"] else src
        blocks.append("\n".join([head] + body[:lines]))
    return "\n\n".join(blocks)


def parts_text(parts, headings: list[str], render) -> str:
    out = []
    for h in headings:
        cells = find_part(parts, h)
        if cells is not None:
            out.append(f"### {h}\n{render(cells)}")
    return "\n\n".join(out)
