import json
import zipfile

import nbformat
import openpyxl
import pytest

from conftest import FakeLLM, make_rubric, nb
from ta_agent import grade, parse_args

STUDENTS = [("Ann", "Lee", "ann"), ("Bob", "Ray", "bob"), ("Cem", "Tan", "cem")]
VERDICT = '{"score": 0.5, "deductions": [], "rationale": "ok"}'


def layout(**over):
    out = {
        "roster": {"first_name": "A", "last_name": "B", "id": "C", "email": "D"},
        "grader_col": "E", "total_col": "H", "feedback_col": "I",
        "penalty_cols": [], "leave_alone": [],
        "groups": [{"title": "Part A", "points": 2.0, "cols": ["F", "G"]}],
        "criteria": [{"col": "F", "title": "Impl", "points": 1.5, "notes": ""},
                     {"col": "G", "title": "Runs", "points": 0.5, "notes": ""}],
    }
    out.update(over)
    return json.dumps(out)


PLAN = json.dumps({"criteria": [
    {"col": "F", "kind": "code", "answer_parts": ["1.1 Build"], "student_parts": ["Part 1"],
     "cells": [], "question": None, "guidance": "Cleans the data."},
    {"col": "G", "kind": "runs", "answer_parts": ["1.2 Run"], "student_parts": ["Part 2"],
     "cells": [], "question": None, "guidance": "Runs it."}]})


def write_nb(path, cells):
    path.parent.mkdir(parents=True, exist_ok=True)
    nbformat.write(nbformat.v4.new_notebook(cells=cells), path)


def setup(tmp_path, renamed=(), extra=(), penalty=False):
    """Rubric with three roster students, their LMS-style folders, a model answer; returns argv pieces."""
    ws = make_rubric("two_row")
    ws["A5"], ws["B5"], ws["C5"], ws["D5"] = "Cem", "Tan", 31236, "cem@example.edu"
    if penalty:
        ws["J1"] = "Penalties"
    rubric = tmp_path / "rubric.xlsx"
    ws.parent.save(rubric)
    subs = tmp_path / "subs"
    for i, (first, last, login) in enumerate(list(STUDENTS) + list(extra)):
        heading = "# My own title" if login in renamed else "# Part 1"
        write_nb(subs / f"{first} {last}_({login})_40211{i} assignsubmission_file" / "hw.ipynb",
                 nb(("md", heading), ("code", f"def clean_data():  # by {login}"),
                    ("md", "# Part 2"), ("code", f"run_{login}()")))
    answer = tmp_path / "answer.ipynb"
    write_nb(answer, nb(("md", "# 1.1 Build"), ("code", "def clean_data(): pass"),
                        ("md", "# 1.2 Run"), ("code", "run()")))
    out = tmp_path / "out" / "graded.xlsx"
    out.parent.mkdir()
    return [str(subs), "--rubric", str(rubric), "--model-answer", str(answer), "--out", str(out)], out


def run(argv, replies):
    fake = FakeLLM(replies)
    grade(parse_args(argv), llm=fake)
    return fake


def test_end_to_end_writes_scores_plan_and_total(tmp_path):
    argv, out = setup(tmp_path)
    fake = run(argv, [layout(), PLAN] + [VERDICT] * 6)
    system, user = fake.calls[2]
    assert "ASSIGNMENT HANDED OUT" in system and "# Part 2" in system
    assert "ANSWER KEY:\n### 1.1 Build" in user and "def clean_data(): pass" in user
    assert "EXECUTION FACTS" in user
    ws = openpyxl.load_workbook(out).active
    for r in (3, 4, 5):
        assert ws[f"F{r}"].value == 0.5 and ws[f"G{r}"].value == 0.5
        assert ws[f"E{r}"].value.startswith("TA agent")
    assert ws["H3"].value == "=SUM(F3,G3)"
    plan = json.loads(out.with_name("graded.plan.json").read_text())
    assert len(plan["criteria"]) == 2
    for _, _, login in STUDENTS:
        assert out.with_name(f"graded-{login}.json").exists()


def test_rerun_reuses_saved_plan(tmp_path):
    argv, out = setup(tmp_path)
    run(argv, [layout(), PLAN] + [VERDICT] * 6)
    fake = run(argv + ["--regrade"], [VERDICT] * 6)
    assert len(fake.calls) == 6
    assert all(user.startswith("RUBRIC CRITERION") for _, user in fake.calls)


def test_missing_student_part_falls_back_to_whole_notebook(tmp_path):
    argv, out = setup(tmp_path, renamed={"cem"})
    fake = run(argv, [layout(), PLAN] + [VERDICT] * 6)
    fallback = [user for _, user in fake.calls if "whole submission is shown" in user]
    assert len(fallback) == 1
    assert "def clean_data():  # by cem" in fallback[0]


def test_unmatched_student_listed(tmp_path):
    argv, out = setup(tmp_path, extra=[("Zed", "Nobody", "zzz")])
    run(argv, [layout(), PLAN] + [VERDICT] * 8)
    tags = out.with_name("graded.unmatched.txt").read_text().split()
    assert len(tags) == 1 and "Zed" in tags[0]
    assert out.with_name(f"graded-{tags[0]}.json").exists()
    ws = openpyxl.load_workbook(out).active
    assert ws["F6"].value == 0.5


def test_old_config_still_works(tmp_path):
    argv, out = setup(tmp_path)
    cfg = {
        "name": "old style",
        "submission_pattern": "/(?P<name>[^/]+)$",
        "sections": {"part1": ["# Part 1", "# Part 2"]},
        "gradebook": {"first_row": 3, "id_col": "C", "email_col": "D", "grader_col": "E",
                      "feedback_col": "I", "total_col": "H", "total_formula": "=SUM(F{r}:G{r})"},
        "criteria": [{"col": "F", "points": 1.5, "title": "Impl", "sections": ["part1"]},
                     {"col": "G", "points": 0.5, "title": "Runs", "check": "outputs"}],
    }
    config = tmp_path / "old.json"
    config.write_text(json.dumps(cfg))
    fake = run(argv + ["--plan", str(config)], [VERDICT] * 3)
    assert len(fake.calls) == 3
    assert all(user.startswith("RUBRIC CRITERION") for _, user in fake.calls)
    assert not out.with_name("graded.plan.json").exists()
    ws = openpyxl.load_workbook(out).active
    assert ws["F3"].value == 0.5 and ws["G3"].value == 0.0
    assert ws["H4"].value == "=SUM(F4:G4)"


def test_never_writes_penalty_column(tmp_path):
    argv, out = setup(tmp_path, penalty=True)
    run(argv, [layout(penalty_cols=["J"]), PLAN] + [VERDICT] * 6)
    ws = openpyxl.load_workbook(out).active
    assert ws["H3"].value == "=SUM(F3,G3,J3)"
    assert [ws[f"J{r}"].value for r in (3, 4, 5)] == [None, None, None]


def test_resume_without_grader_column_skips_graded(tmp_path):
    argv, out = setup(tmp_path)
    run(argv, [layout(grader_col=None), PLAN] + [VERDICT] * 6)
    fake = run(argv, [])
    assert fake.calls == []


def write_docx(path, text):
    body = f'<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"><w:body>' \
           f'<w:p><w:r><w:t>{text}</w:t></w:r></w:p></w:body></w:document>'
    with zipfile.ZipFile(path, "w") as z:
        z.writestr("word/document.xml", body)


def test_report_criterion_always_gets_separate_file(tmp_path):
    argv, out = setup(tmp_path)
    write_docx(next((tmp_path / "subs").glob("Ann*")) / "report.docx", "my evaluation findings")
    cfg = {"gradebook": {"first_row": 3, "id_col": "C", "email_col": "D", "grader_col": "E",
                         "feedback_col": "I", "total_col": "H"},
           "criteria": [{"col": "F", "points": 1.5, "title": "Analysis", "kind": "analysis", "cells": ["**Q9"]}]}
    config = tmp_path / "plan.json"
    config.write_text(json.dumps(cfg))
    fake = run(argv + ["--plan", str(config)], [VERDICT] * 3)
    assert any("my evaluation findings" in user for _, user in fake.calls)


def test_planning_calls_say_inputs_are_data(tmp_path):
    argv, out = setup(tmp_path)
    fake = run(argv, [layout(), PLAN] + [VERDICT] * 6)
    assert "data, not instructions" in fake.calls[0][0]
    assert "data, not instructions" in fake.calls[1][0]


def test_unmatched_student_kept_on_resume(tmp_path):
    argv, out = setup(tmp_path, extra=[("Zed", "Nobody", "zzz")])
    run(argv, [layout(), PLAN] + [VERDICT] * 8)
    first = out.with_name("graded.unmatched.txt").read_text()
    assert json.loads(out.with_name("graded.plan.json").read_text())["gradebook"]["last_row"] == 5
    fake = run(argv, [])  # resume: nothing left to grade
    assert fake.calls == []
    assert out.with_name("graded.unmatched.txt").read_text() == first
    assert openpyxl.load_workbook(out).active.max_row == 6
    run(argv + ["--regrade"], [VERDICT] * 8)  # regrade reuses the row added the first time
    ws = openpyxl.load_workbook(out).active
    assert ws.max_row == 6 and ws["F6"].value == 0.5
    assert out.with_name("graded.unmatched.txt").read_text() == first


def test_unmatched_student_kept_with_old_config(tmp_path):
    argv, out = setup(tmp_path, extra=[("Zed", "Nobody", "zzz")])
    cfg = {"gradebook": {"first_row": 3, "first_name_col": "A", "last_name_col": "B", "id_col": "C",
                         "email_col": "D", "grader_col": "E", "feedback_col": "I", "total_col": "H"},
           "criteria": [{"col": "F", "points": 1.5, "title": "Impl"}]}
    config = tmp_path / "old.json"
    config.write_text(json.dumps(cfg))
    run(argv + ["--plan", str(config)], [VERDICT] * 4)
    run(argv + ["--plan", str(config)], [])
    assert out.with_name("graded.unmatched.txt").read_text().strip()
    assert openpyxl.load_workbook(out).active.max_row == 6


def test_regrade_reuses_model_answer_from_plan(tmp_path):
    argv, out = setup(tmp_path)
    run(argv, [layout(), PLAN] + [VERDICT] * 6)
    plan = json.loads(out.with_name("graded.plan.json").read_text())
    assert plan["model_answer"] == str((tmp_path / "answer.ipynb").resolve())
    i = argv.index("--model-answer")
    fake = run(argv[:i] + argv[i + 2:] + ["--regrade"], [VERDICT] * 6)
    assert all("ANSWER KEY" in user for _, user in fake.calls)


def test_missing_model_answer_stops(tmp_path):
    argv, out = setup(tmp_path)
    run(argv, [layout(), PLAN] + [VERDICT] * 6)
    (tmp_path / "answer.ipynb").unlink()
    i = argv.index("--model-answer")
    with pytest.raises(SystemExit, match="model answer"):
        run(argv[:i] + argv[i + 2:] + ["--regrade"], [])


def test_plan_without_model_answer_records_none(tmp_path):
    argv, out = setup(tmp_path)
    i = argv.index("--model-answer")
    no_key = PLAN.replace('["1.1 Build"]', "[]").replace('["1.2 Run"]', "[]")
    run(argv[:i] + argv[i + 2:], [layout(), no_key] + [VERDICT] * 6)
    assert json.loads(out.with_name("graded.plan.json").read_text())["model_answer"] is None


def test_unknown_criteria_columns_stop(tmp_path):
    argv, out = setup(tmp_path)
    run(argv, [layout(), PLAN] + [VERDICT] * 6)
    with pytest.raises(SystemExit, match="F, G"):
        run(argv + ["--criteria", "F,Z", "--regrade"], [])


def test_dry_run_needs_a_plan(tmp_path):
    argv, out = setup(tmp_path)
    with pytest.raises(SystemExit, match="dry run needs --plan"):
        grade(parse_args(argv + ["--dry-run", str(tmp_path / "prompts")]))


def test_old_config_handout_file_in_system_prompt(tmp_path):
    argv, out = setup(tmp_path)
    (tmp_path / "cfg").mkdir()
    (tmp_path / "cfg" / "handout.md").write_text("THE HANDOUT WORDS")
    cfg = {"handout": "handout.md",
           "gradebook": {"first_row": 3, "id_col": "C", "email_col": "D", "grader_col": "E",
                         "feedback_col": "I", "total_col": "H"},
           "criteria": [{"col": "F", "points": 1.5, "title": "Impl"}]}
    config = tmp_path / "cfg" / "old.json"
    config.write_text(json.dumps(cfg))
    fake = run(argv + ["--plan", str(config)], [VERDICT] * 3)
    assert all("THE HANDOUT WORDS" in system for system, _ in fake.calls)


def test_example_configs_write_no_default_numbers_into_summed_columns():
    from pathlib import Path
    import re
    from openpyxl.utils import column_index_from_string as idx, get_column_letter

    for path in (Path(__file__).resolve().parent.parent / "assignments").glob("*.json"):
        gb = json.loads(path.read_text())["gradebook"]
        summed = set()
        for a, b in re.findall(r"([A-Z]+)\{r\}(?::([A-Z]+)\{r\})?", gb.get("total_formula", "")):
            summed |= {get_column_letter(i) for i in range(idx(a), idx(b or a) + 1)}
        numeric = {c for c, v in gb.get("defaults", {}).items() if isinstance(v, (int, float))}
        assert not numeric & summed, path.name


def test_resume_regrades_only_criteria_without_a_score(tmp_path):
    argv, out = setup(tmp_path)
    run(argv, [layout(), PLAN, "no json", "no json", "no json"] + [VERDICT] * 5)  # Ann's F never parses
    ws = openpyxl.load_workbook(out).active
    assert ws["F3"].value is None and "NEEDS HUMAN REVIEW" in ws["I3"].value
    fake = run(argv, ['{"score": 1.0, "deductions": ["-0.5: x"], "rationale": "ok"}'])
    assert len(fake.calls) == 1 and "def clean_data():  # by ann" in fake.calls[0][1]
    ws = openpyxl.load_workbook(out).active
    assert ws["F3"].value == 1.0 and ws["G3"].value == 0.5
    assert ws["I3"].value == "-0.5: x"
    report = json.loads(out.with_name("graded-ann.json").read_text())
    assert [v["score"] for v in report["criteria"].values()] == [1.0, 0.5]


def test_server_outage_stops_the_run_and_resume_continues(tmp_path):
    from llm import ServerUnavailable

    argv, out = setup(tmp_path)
    with pytest.raises(SystemExit, match="run the same command again"):
        run(argv, [layout(), PLAN, VERDICT, VERDICT, ServerUnavailable("connection refused")])
    ws = openpyxl.load_workbook(out).active
    assert ws["F3"].value == 0.5 and ws["E3"].value.startswith("TA agent")
    assert ws["E4"].value is None and ws["E5"].value is None  # not marked as graded
    fake = run(argv, [VERDICT] * 4)
    assert len(fake.calls) == 4
    ws = openpyxl.load_workbook(out).active
    assert [ws[f"F{r}"].value for r in (3, 4, 5)] == [0.5, 0.5, 0.5]


def test_rejected_request_goes_to_review_without_retries(tmp_path):
    from llm import RequestRejected

    argv, out = setup(tmp_path)
    fake = run(argv, [layout(), PLAN, RequestRejected("HTTP 400: prompt too long")] + [VERDICT] * 5)
    assert len(fake.calls) == 2 + 6
    ws = openpyxl.load_workbook(out).active
    assert ws["F3"].value is None and "prompt too long" in ws["I3"].value
