"""Build the demo: a mock data-science assignment, its model answer, an empty rubric,
six invented student submissions (run for real, so their outputs are genuine) and the
reference grades they were written to earn.

Everything here is invented: the dataset is simulated, and the students and their work
were written for this demo. Run from the repository root:

    .venv/bin/python demo/make_demo.py
"""
import copy
from pathlib import Path

import nbformat
import numpy as np
import openpyxl
import pandas as pd
from nbclient import NotebookClient
from openpyxl.styles import Alignment, Font

from demo_content import ANSWER, REFERENCE, STUDENTS, TEMPLATE

DEMO = Path(__file__).resolve().parent


# ------------------------------------------------------------------ dataset

def make_dataset(path, seed=7):
    """Two years of simulated daily bike rentals, with the mess a real export has:
    humidity stored as text with a % sign, missing temperatures, duplicated days
    and a few negative counts from a faulty counter."""
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2024-01-01", "2025-12-30", freq="D")
    n = len(dates)
    doy = dates.day_of_year.to_numpy()
    temp = 12 + 11 * np.sin(2 * np.pi * (doy - 110) / 365) + rng.normal(0, 3, n)
    humidity = np.clip(70 - 0.8 * (temp - 12) + rng.normal(0, 10, n), 25, 99)
    wind = np.clip(rng.gamma(4, 3.5, n), 0, 60)
    p_rain = np.clip((humidity - 55) / 60, 0.02, 0.6)
    u = rng.random(n)
    weather = np.where(u < p_rain, "rain", np.where(u < p_rain + 0.3, "cloudy", "clear"))
    holiday = rng.random(n) < 0.03
    weekend = dates.day_of_week >= 5
    season = np.select([np.isin(dates.month, [12, 1, 2]), np.isin(dates.month, [3, 4, 5]),
                        np.isin(dates.month, [6, 7, 8])], ["winter", "spring", "summer"], "autumn")
    rentals = (1800 + 140 * temp - 3.2 * np.maximum(temp - 24, 0) ** 2 - 9 * humidity - 18 * wind
               - np.select([weather == "rain", weather == "cloudy"], [1300, 350], 0)
               + 450 * weekend + 300 * holiday + 550 * (dates.year == 2025) + rng.normal(0, 380, n))
    df = pd.DataFrame({
        "date": dates.strftime("%Y-%m-%d"), "season": season, "temperature_c": temp.round(1),
        "humidity": [f"{h:.0f}%" for h in humidity], "wind_kmh": wind.round(1), "weather": weather,
        "is_holiday": holiday.astype(int), "rentals": np.maximum(rentals, 0).round().astype(int)})
    df.loc[rng.choice(n, 26, replace=False), "temperature_c"] = np.nan
    df.loc[rng.choice(n, 4, replace=False), "rentals"] = -1
    df = pd.concat([df, df.iloc[rng.choice(n, 12, replace=False)]]).sort_values("date", kind="stable")
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
    return df


# ------------------------------------------------------------------ notebooks

def build(slots):
    """The assignment template with each `slot` cell replaced by the given cells."""
    nb = nbformat.v4.new_notebook()
    nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
    for kind, text in TEMPLATE:
        if kind == "slot":
            fill = slots.get(text)
            if fill is None:  # left as the template's placeholder
                fill = [("md", "_Your answer here._")] if text in ("2.2", "3.4", "4") else [("code", "# YOUR CODE HERE")]
            for k, t in fill:
                nb.cells.append(nbformat.v4.new_markdown_cell(t) if k == "md" else nbformat.v4.new_code_cell(t))
        else:
            nb.cells.append(nbformat.v4.new_markdown_cell(text))
    return nb


def run(nb, stop_at_error=True):
    """Execute in demo/ like "Run All": with `stop_at_error`, cells after the first error never run."""
    client = NotebookClient(copy.deepcopy(nb), timeout=300, kernel_name="python3",
                            resources={"metadata": {"path": str(DEMO)}}, allow_errors=True)
    out = client.execute()
    if stop_at_error:
        hit = False
        for cell in out.cells:
            if cell.cell_type != "code":
                continue
            if hit:
                cell.outputs, cell.execution_count = [], None
            elif any(o.get("output_type") == "error" for o in cell.outputs):
                hit = True
    return out


def write_docx(path, paragraphs):
    from docx import Document
    doc = Document()
    for style, text in paragraphs:
        if style == "h":
            doc.add_heading(text, level=2)
        else:
            doc.add_paragraph(text)
    path.parent.mkdir(parents=True, exist_ok=True)
    doc.save(path)


# ------------------------------------------------------------------ rubric

ROSTER = [  # invented people; lena.fischer did not submit
    ("Maya", "Chen", 610231, "maya.chen@example.edu"),
    ("Leo", "Martins", 610245, "leo.martins@example.edu"),
    ("Sofia", "Novak", 610258, "sofia.novak@example.edu"),
    ("Omar", "Haddad", 610262, "omar.haddad@example.edu"),
    ("Ines", "Duarte", 610277, "ines.duarte@example.edu"),
    ("Tom", "Becker", 610289, "tom.becker@example.edu"),
    ("Lena", "Fischer", 610293, "lena.fischer@example.edu"),
]

HEADER = {  # column: (row 1, row 2); a group header in row 1 spans its criteria
    "A": ("First name", None), "B": ("Last name", None), "C": ("Student ID", None),
    "D": ("Email address", None), "E": ("Grader", None),
    "F": ("(3pt) Data Preparation", "(2) Correct cleaning and feature engineering"),
    "G": (None, "(1) Code runs without errors and outputs are kept"),
    "H": ("(2pt) Exploratory Analysis", "(1) Summary statistics and plots"),
    "I": (None, "(1) Interpretation of findings"),
    "J": ("(4pt) Modelling", "(2) Correct training and evaluation. -0.5: metrics computed on the training set"),
    "K": (None, "(0.5) Code runs without errors and outputs are kept"),
    "L": (None, "(1.5) Evaluation analysis"),
    "M": ("(1pt) Report: conclusions and limitations", None),
    "N": ("Total", None), "O": ("Late days used", None), "P": ("Feedback", None),
}
MERGE = ["A1:A2", "B1:B2", "C1:C2", "D1:D2", "E1:E2", "F1:G1", "H1:I1", "J1:L1", "M1:M2", "N1:N2", "O1:O2", "P1:P2"]
CRITERIA = "FGHIJKLM"


def make_rubric(path, grades=None):
    wb = openpyxl.Workbook()
    ws = wb.active
    ws.title = "Rubric"
    for col, (r1, r2) in HEADER.items():
        ws[f"{col}1"], ws[f"{col}2"] = r1, r2
        for r in (1, 2):
            ws[f"{col}{r}"].font = Font(bold=True)
            ws[f"{col}{r}"].alignment = Alignment(wrap_text=True, vertical="top")
        ws.column_dimensions[col].width = 22 if col in CRITERIA else 14
    for m in MERGE:
        ws.merge_cells(m)
    for i, (first, last, sid, email) in enumerate(ROSTER):
        r = 3 + i
        ws[f"A{r}"], ws[f"B{r}"], ws[f"C{r}"], ws[f"D{r}"] = first, last, sid, email
        ws[f"N{r}"] = f"=SUM(F{r}:M{r})"
        login = email.split("@")[0]
        if grades and login in grades:
            scores, feedback = grades[login]
            ws[f"E{r}"] = "Reference"
            for col, s in zip(CRITERIA, scores):
                ws[f"{col}{r}"] = s
            ws[f"P{r}"] = feedback
    ws.column_dimensions["P"].width = 60
    wb.save(path)


# ------------------------------------------------------------------ main

def main():
    make_dataset(DEMO / "data" / "bike_rentals.csv")
    nbformat.write(build({}), DEMO / "assignment.ipynb")
    nbformat.write(run(build(ANSWER["slots"]), stop_at_error=False), DEMO / "model-answer.ipynb")
    subs = DEMO / "submissions"
    for login, s in STUDENTS.items():
        nb = run(build(s["slots"]))
        if s.get("report"):
            folder = subs / login
            folder.mkdir(parents=True, exist_ok=True)
            nbformat.write(nb, folder / "assignment.ipynb")
            write_docx(folder / "report.docx", s["report"])
        else:
            subs.mkdir(parents=True, exist_ok=True)
            nbformat.write(nb, subs / f"{login}_assignment.ipynb")
    make_rubric(DEMO / "rubric.xlsx")
    make_rubric(DEMO / "reference-grades.xlsx", REFERENCE)
    print("demo built in", DEMO)


if __name__ == "__main__":
    main()
