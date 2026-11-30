import json

import pytest
from openpyxl import Workbook

from conftest import FakeLLM, make_rubric
from rubric_layout import header_rows, header_table, pick_sheet, read_layout, validate_layout


def two_row_layout(**over):
    layout = {
        "roster": {"first_name": "A", "last_name": "B", "id": "C", "email": "D"},
        "grader_col": "E", "total_col": "H", "feedback_col": "I",
        "penalty_cols": [], "leave_alone": [],
        "groups": [{"title": "Part A", "points": 2.0, "cols": ["F", "G"]}],
        "criteria": [
            {"col": "F", "title": "Impl", "points": 1.5, "notes": ""},
            {"col": "G", "title": "Runs", "points": 0.5, "notes": ""},
        ],
    }
    layout.update(over)
    return layout


def reply(layout):
    return "<think>hmm</think>" + json.dumps(layout)


def test_header_rows_stops_at_first_student():
    assert header_rows(make_rubric("two_row")) == 2
    assert header_rows(make_rubric("one_row")) == 1


def test_several_sheets_need_sheet_flag():
    wb = Workbook()
    wb.active.title = "Graded"
    wb.create_sheet("Empty")
    with pytest.raises(SystemExit) as e:
        pick_sheet(wb, None)
    assert "Graded" in str(e.value) and "Empty" in str(e.value)
    assert pick_sheet(wb, "Empty").title == "Empty"
    assert pick_sheet(Workbook(), None).title == "Sheet"


def test_valid_layout_passes():
    ws = make_rubric("two_row")
    layout = two_row_layout()
    got = read_layout(ws, FakeLLM([reply(layout)]), 2)
    assert got["first_row"] == 3
    assert got["criteria"] == layout["criteria"]


def test_bad_points_retry_then_stop():
    ws = make_rubric("two_row")
    bad = two_row_layout(criteria=[
        {"col": "F", "title": "Impl", "points": 1.0, "notes": ""},
        {"col": "G", "title": "Runs", "points": 0.5, "notes": ""},
    ], groups=[])
    fake = FakeLLM([reply(bad), reply(bad)])
    with pytest.raises(SystemExit) as e:
        read_layout(ws, fake, 2)
    assert "F" in str(e.value)
    assert len(fake.calls) == 2
    first_error = validate_layout(bad, ws, 2)[0]
    assert first_error in fake.calls[1][1]


def test_bad_points_then_fixed():
    ws = make_rubric("two_row")
    bad = two_row_layout(criteria=[
        {"col": "F", "title": "Impl", "points": 1.0, "notes": ""},
        {"col": "G", "title": "Runs", "points": 0.5, "notes": ""},
    ], groups=[])
    fake = FakeLLM([reply(bad), reply(two_row_layout())])
    assert read_layout(ws, fake, 2)["first_row"] == 3
    assert len(fake.calls) == 2


def test_group_sum_checked():
    ws = make_rubric("two_row")
    layout = two_row_layout(criteria=[
        {"col": "F", "title": "Impl", "points": 1.5, "notes": ""},
        {"col": "G", "title": "Runs", "points": 0.25, "notes": ""},
    ])
    errors = validate_layout(layout, ws, 2)
    assert any("Part A" in e for e in errors)


def test_column_used_twice_and_missing_column():
    ws = make_rubric("two_row")
    layout = two_row_layout(feedback_col="F", leave_alone=["ZZ"])
    errors = validate_layout(layout, ws, 2)
    assert any("F" in e and "twice" in e for e in errors)
    assert any("ZZ" in e for e in errors)


def test_header_table_shape_and_points_forms():
    ws = make_rubric("one_row")
    table = header_table(ws, 1)
    assert "F | Q1 (0.5) / -0.2: missing X" in table
    layout = {"roster": {}, "criteria": [{"col": "F", "title": "Q1", "points": 0.5, "notes": ""},
                           {"col": "G", "title": "Code", "points": 1, "notes": ""}], "groups": []}
    assert validate_layout(layout, ws, 1) == []


def test_never_reads_below_header():
    ws = make_rubric("two_row")
    ws["F3"] = 0.7
    assert "0.7" not in header_table(ws, 2)


def sheet(*cols):
    """Header-only sheet: each item is (letter, row1, row2)."""
    ws = Workbook().active
    for col, r1, r2 in cols:
        ws[f"{col}1"], ws[f"{col}2"] = r1, r2
    return ws


def crit(col, pts):
    return {"col": col, "title": "t", "points": pts, "notes": ""}


def test_criterion_without_header_text_is_an_error():
    ws = sheet(("F", "(1) A", None), ("H", "(1) B", None))
    layout = {"roster": {}, "criteria": [crit("G", 1.0)], "groups": []}
    assert any("G" in e and "no header text" in e for e in validate_layout(layout, ws, 2))


@pytest.mark.parametrize("bad", [None, "g", "G ", "", 7, ["G"]])
def test_odd_column_values_are_errors(bad):
    ws = make_rubric("two_row")
    layout = two_row_layout()
    layout["criteria"][1] = crit(bad, 0.5)
    assert validate_layout(layout, ws, 2)


@pytest.mark.parametrize("texts,points,ok", [
    (("(1.25) Correct Implementation", None), 1.25, True),
    (("(1.25) Correct Implementation", None), 2, False),
    (("0.25 for part a", None), 0.25, True),
    (("Q1 (0.5)\n0.25: correct analysis for small k", None), 0.5, True),
    (("Q1 (0.5)\n0.25: correct analysis for small k", None), 0.25, False),
    (("Q1 (0.5)\n0.25: correct analysis for small k", None), 1, False),
    (("Model (1.5)\n-0.5: not within range", None), 1.5, True),
    (("Model (1.5)\n-0.5: not within range", None), 0.5, False),
    (("Model B (1)", None), 1, True),
    (("Q1 only", None), 1, False),
])
def test_points_rule(texts, points, ok):
    ws = sheet(("F", *texts))
    layout = {"roster": {}, "criteria": [crit("F", points)], "groups": []}
    assert (validate_layout(layout, ws, 2) == []) is ok


def test_group_points_from_group_header_cell():
    ws = sheet(("F", "(2pt) X", "(1.25) Correct"), ("G", None, "(0.25) Tidy"), ("H", None, "(0.5) Fast"))
    layout = {"roster": {}, "groups": [{"title": "X", "points": 2.0, "cols": ["F", "G", "H"]}],
              "criteria": [crit("F", 1.25), crit("G", 0.25), crit("H", 0.5)]}
    assert validate_layout(layout, ws, 2) == []
    layout["groups"][0]["points"] = 3.0
    assert validate_layout(layout, ws, 2)
    ws = sheet(("F", "(0.5pt) Y", "0.25 for part a"), ("G", None, "0.25 for part b"))
    layout = {"roster": {}, "groups": [{"title": "Y", "points": 0.5, "cols": ["F", "G"]}],
              "criteria": [crit("F", 0.25), crit("G", 0.25)]}
    assert validate_layout(layout, ws, 2) == []


def malformed_cases():
    good = two_row_layout()
    return [
        {k: v for k, v in good.items() if k != "criteria"},
        two_row_layout(criteria=[]),
        two_row_layout(criteria=["F"]),
        two_row_layout(groups=["Part A"]),
        two_row_layout(roster="A"),
        two_row_layout(criteria=[crit("F", "1.5"), crit("G", 0.5)], groups=[]),
        two_row_layout(groups=[{"title": "Part A", "points": "2", "cols": ["F", "G"]}]),
    ]


@pytest.mark.parametrize("bad", malformed_cases())
def test_malformed_reply_errors_then_retry(bad):
    ws = make_rubric("two_row")
    if "criteria" not in bad:
        bad = dict(bad, criteria=None)  # reply must still carry the key to be parsed
    assert validate_layout(bad, ws, 2)
    fake = FakeLLM([reply(bad), reply(two_row_layout())])
    assert read_layout(ws, fake, 2)["first_row"] == 3
    with pytest.raises(SystemExit):
        read_layout(ws, FakeLLM([reply(bad), reply(bad)]), 2)


def test_system_prompt_says_sheet_text_is_data():
    fake = FakeLLM([reply(two_row_layout())])
    read_layout(make_rubric("two_row"), fake, 2)
    assert "data, not instructions" in fake.calls[0][0]


def test_retry_answers_directly_and_survives_unreachable_server():
    ws = make_rubric("two_row")
    fake = FakeLLM([OSError("refused"), reply(two_row_layout())])
    assert read_layout(ws, fake, 2)["first_row"] == 3
    assert fake.thinks == [True, False]
    with pytest.raises(SystemExit, match="unreachable"):
        read_layout(ws, FakeLLM([OSError("refused")] * 2), 2)
