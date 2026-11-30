"""The demo assignment runs through the whole agent with a stand-in model."""
import json
import shutil
from pathlib import Path

import openpyxl

from conftest import FakeLLM
from ta_agent import grade, parse_args

DEMO = Path(__file__).resolve().parent.parent / "demo"
GRADED = ["maya.chen", "leo.martins", "sofia.novak", "omar.haddad", "ines.duarte", "tom.becker"]

LAYOUT = {
    "roster": {"first_name": "A", "last_name": "B", "id": "C", "email": "D"},
    "grader_col": "E", "total_col": "N", "feedback_col": "P", "penalty_cols": [], "leave_alone": ["O"],
    "groups": [{"title": "Data Preparation", "points": 3, "cols": ["F", "G"]},
               {"title": "Exploratory Analysis", "points": 2, "cols": ["H", "I"]},
               {"title": "Modelling", "points": 4, "cols": ["J", "K", "L"]}],
    "criteria": [
        {"col": "F", "title": "Correct cleaning and feature engineering", "points": 2, "notes": ""},
        {"col": "G", "title": "Code runs without errors and outputs are kept", "points": 1, "notes": ""},
        {"col": "H", "title": "Summary statistics and plots", "points": 1, "notes": ""},
        {"col": "I", "title": "Interpretation of findings", "points": 1, "notes": ""},
        {"col": "J", "title": "Correct training and evaluation", "points": 2,
         "notes": "-0.5: metrics computed on the training set"},
        {"col": "K", "title": "Code runs without errors and outputs are kept", "points": 0.5, "notes": ""},
        {"col": "L", "title": "Evaluation analysis", "points": 1.5, "notes": ""},
        {"col": "M", "title": "Report: conclusions and limitations", "points": 1, "notes": ""}],
}


def entry(col, kind, parts):
    return {"col": col, "kind": kind, "answer_parts": parts, "student_parts": parts,
            "cells": [], "question": None, "guidance": "As in the model answer."}


PLAN = {"criteria": [
    entry("F", "code", ["1.2 Clean the data", "1.3 Feature engineering"]),
    entry("G", "runs", ["Part 1: Data Preparation (3 points)"]),
    entry("H", "code", ["2.1 Summary statistics and plots"]),
    entry("I", "analysis", ["2.2 Interpretation"]),
    entry("J", "code", ["3.1 Train/test split", "3.2 Train the models", "3.3 Evaluate"]),
    entry("K", "runs", ["Part 3: Modelling (4 points)"]),
    entry("L", "analysis", ["3.4 Evaluation analysis"]),
    entry("M", "report", ["Part 4: Report (1 point)"])]}
VERDICT = '{"score": 0.25, "deductions": ["-0.1: example"], "rationale": "ok"}'


def test_demo_grades_every_submission(tmp_path):
    rubric = tmp_path / "rubric.xlsx"
    shutil.copy(DEMO / "rubric.xlsx", rubric)
    out = tmp_path / "graded.xlsx"
    fake = FakeLLM([json.dumps(LAYOUT), json.dumps(PLAN)] + [VERDICT] * 8 * len(GRADED))
    grade(parse_args([str(DEMO / "submissions"), "--rubric", str(rubric),
                      "--model-answer", str(DEMO / "model-answer.ipynb"), "--out", str(out)]), llm=fake)

    assert not fake.replies  # every queued reply was used: layout and plan passed their checks
    ws = openpyxl.load_workbook(out).active
    rows = {ws[f"D{r}"].value.split("@")[0]: r for r in range(3, 10)}
    for login in GRADED:
        r = rows[login]
        assert ws[f"E{r}"].value.startswith("TA agent"), login
        assert all(ws[f"{c}{r}"].value == 0.25 for c in "FGHIJKLM"), login
    assert ws[f"E{rows['lena.fischer']}"].value is None  # did not submit
    assert not out.with_name("graded.unmatched.txt").exists()

    prompts = [user for _, user in fake.calls[2:]]
    assert any("Section 2. Evaluation analysis" in p or "2. Evaluation analysis (Part 3.4)" in p for p in prompts)
    assert any("KeyError" in p for p in prompts)
