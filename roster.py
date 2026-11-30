"""Match submission files to gradebook rows by login, student ID or name, with no per-assignment regex."""
import re
import unicodedata
from pathlib import Path

SUFFIXES = {".ipynb", ".docx"}
MIN_LOGIN = 3  # shorter logins match too easily inside other words


def normalize_name(s):
    """Lowercase ascii form of a name, accents dropped."""
    return unicodedata.normalize("NFKD", str(s or "")).encode("ascii", "ignore").decode().lower()


def tokens(s):
    """Normalized letter-only tokens of a string."""
    return re.findall(r"[a-z]+", normalize_name(s))


def read_roster(ws, gb):
    """One dict per roster row: row, login (email prefix), sid, name_tokens.
    Rows after `last_row` (the rubric's own last row) were added by the agent and are not the roster."""
    out = []
    for r in range(gb["first_row"], (gb.get("last_row") or ws.max_row) + 1):
        def cell(key):
            col = gb.get(key)
            return ws[f"{col}{r}"].value if col else None

        name = tokens(f"{cell('first_name_col') or ''} {cell('last_name_col') or ''}")
        sid = str(cell("id_col") or "").strip().split(".")[0]
        login = str(cell("email_col") or "").split("@")[0].strip().lower()
        if not (name or sid or login):
            continue
        out.append({"row": r, "login": login, "sid": sid, "name_tokens": name})
    return out


def _unique(rows):
    return rows[0] if len(rows) == 1 else None


def _has_login(text, login):
    pat = rf"(?<![a-z0-9.]){re.escape(login)}(?![a-z0-9.])"
    return re.search(pat, text) is not None


def match_row(text, roster):
    """Row matched by login, then ID, then name; each step must give exactly one row."""
    low = normalize_name(text)
    hits = [p["row"] for p in roster if len(p["login"]) >= MIN_LOGIN and _has_login(low, p["login"])]
    if _unique(hits) is not None:
        return hits[0]
    runs = set(re.findall(r"\d+", low))
    hits = [p["row"] for p in roster if p["sid"] and p["sid"] in runs]
    if _unique(hits) is not None:
        return hits[0]
    toks = tokens(text)
    hits = []
    for p in roster:
        n = p["name_tokens"]
        if n and any(toks[i:i + len(n)] == n for i in range(len(toks) - len(n) + 1)):
            hits.append(p["row"])
    return _unique(hits)


def _identity(row, label, roster):
    """Identity of a group; `label` (folder name or file stem) stands in when the row is unknown."""
    if row is None:
        return {"row": None, "tag": label, "name": label}
    p = next(p for p in roster if p["row"] == row)
    return {"row": row, "tag": p["login"] or p["sid"] or label,
            "name": " ".join(t.capitalize() for t in p["name_tokens"])}


def _safe(tag):
    return re.sub(r"[^\w.-]+", "_", tag).strip("._") or "unmatched"


def _unique_tags(groups):
    """Make tags safe for file names and unique across groups, in a stable order."""
    used = set()
    for ident, files in groups:
        base = tag = _safe(ident["tag"])
        if tag.lower() in used and len(files) == 1:
            base = tag = _safe(f"{tag}-{files[0].stem}")
        n = 2
        while tag.lower() in used:
            tag = f"{base}-{n}"
            n += 1
        used.add(tag.lower())
        ident["tag"] = tag
    return groups


def group_submissions(paths, roster):
    """Group .ipynb/.docx files by student: list of (identity, files) with unique tags.

    A folder's files form one group when the folder name matches a row; otherwise each file is matched
    on its own, files agreeing on a row are grouped, and unmatched files stand alone.
    """
    by_folder = {}
    for p in sorted(Path(x) for x in paths):
        if p.is_file() and p.suffix.lower() in SUFFIXES:
            by_folder.setdefault(p.parent, []).append(p)
    groups = {}

    def add(key, row, label, files):
        if key not in groups:
            groups[key] = (_identity(row, label, roster), [])
        groups[key][1].extend(files)

    for folder, files in by_folder.items():
        row = match_row(folder.name, roster)
        if row is not None:
            add(row, row, folder.name, files)
            continue
        for f in files:
            r = match_row(f"{folder.name}/{f.name}", roster)
            # a folder of one submission is that student's folder; in a shared folder the file names the student
            add(r if r is not None else f, r, folder.name if len(files) == 1 else f.stem, [f])
    return _unique_tags(list(groups.values()))
