import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


class FakeLLM:
    """Stands in for a model: returns the queued replies in order and records each prompt and think flag.
    A queued exception is raised instead of replied."""

    def __init__(self, replies):
        self.replies = list(replies)
        self.calls = []
        self.thinks = []

    def chat(self, system, user, think=True):
        self.calls.append((system, user))
        self.thinks.append(think)
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return reply, {"prompt_tokens": 0, "completion_tokens": 0}


def make_roster_sheet(rows):
    """Roster sheet: header in rows 1-2, students from row 3 as (first, last, id, email) in A, B, C, E."""
    from openpyxl import Workbook

    ws = Workbook().active
    ws["A1"], ws["B1"], ws["C1"], ws["E1"] = "First", "Last", "ID", "Email"
    for i, (first, last, sid, email) in enumerate(rows, start=3):
        ws[f"A{i}"], ws[f"B{i}"], ws[f"C{i}"], ws[f"E{i}"] = first, last, sid, email
    return ws


def nb(*cells):
    """Build nbformat cells from ("md", text) / ("code", src) tuples."""
    import nbformat

    make = {"md": nbformat.v4.new_markdown_cell, "code": nbformat.v4.new_code_cell}
    return [make[kind](text) for kind, text in cells]


def make_rubric(layout_name):
    """Synthetic rubric sheet; one student in each of the first two data rows.
    "two_row": group header over F-G, criteria in row 2, students from row 3.
    "one_row": single header row (with a deduction note and a penalties column), students from row 2."""
    from openpyxl import Workbook

    ws = Workbook().active
    people = [("Ann", "Lee", 31234, "ann@example.edu"), ("Bob", "Ray", 31235.0, "bob@example.edu")]
    if layout_name == "two_row":
        for col, text in zip("ABCDEFGHI", ["First", "Last", "ID", "Email", "Grader", "(2pt) Part A", None, "Total", "Feedback"]):
            ws[f"{col}1"] = text
        ws["F2"], ws["G2"] = "(1.5) Impl", "(0.5) Runs"
        first = 3
    elif layout_name == "one_row":
        for col, text in zip("ABCDEFGHIJ", ["First", "Last", "ID", "Email", "Grader", "Q1 (0.5)\n-0.2: missing X", "Code (1)", "Penalties", "Total", "Feedback"]):
            ws[f"{col}1"] = text
        first = 2
    else:
        raise ValueError(layout_name)
    for i, (f, l, sid, em) in enumerate(people, start=first):
        ws[f"A{i}"], ws[f"B{i}"], ws[f"C{i}"], ws[f"D{i}"] = f, l, sid, em
    return ws
