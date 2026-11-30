# Demo: Bike Rental Demand

A mock data-science assignment for trying the agent. Everything here is invented: the
dataset is simulated by [`make_demo.py`](make_demo.py), and the six students and their
work were written for this demo. Their notebooks were really run, so every output, plot
and error in them is genuine.

| File | What it is |
|---|---|
| [`assignment.ipynb`](assignment.ipynb) | the notebook handed out to students (10 points, 4 parts) |
| [`model-answer.ipynb`](model-answer.ipynb) | the full solution, run |
| [`rubric.xlsx`](rubric.xlsx) | the empty rubric with the class roster |
| [`reference-grades.xlsx`](reference-grades.xlsx) | the grades each submission was written to earn |
| [`data/bike_rentals.csv`](data/bike_rentals.csv) | two years of simulated daily rentals, with deliberate mess |
| [`submissions/`](submissions/) | six student submissions |
| [`results/`](results/) | the agent's grades from a real run, and their comparison with the reference |

## The assignment

1. **Data preparation (3 pts):** load the data; fix duplicated days, humidity stored as
   text, missing temperatures and impossible negative counts; add month, year and weekend
   features.
2. **Exploratory analysis (2 pts):** summary statistics and plots, then interpret what
   drives demand and the seasonal pattern.
3. **Modelling (4 pts):** a mean baseline, linear regression and a random forest,
   evaluated on a held-out test set, then an analysis of the results.
4. **Report (1 pt):** conclusions for the operator and at least two limitations.

## The students

| Student | What they handed in | Reference grade |
|---|---|---|
| Maya Chen | Complete and correct, with her own cleaning approach and plots; thorough analysis | 10 / 10 |
| Leo Martins | Correct code; one-line interpretation and analysis; one limitation | 8.25 / 10 |
| Sofia Novak | Skips duplicates and negative counts; **evaluates on the training set** and calls the over-fitted forest "exact" | 8 / 10 |
| Ines Duarte | Folder with notebook and **`report.docx`** holding her analysis; trains no random forest | 9.25 / 10 |
| Omar Haddad | Never encodes weather, so Part 3 **fails with a KeyError** and nothing after it runs; no report | 5 / 10 |
| Tom Becker | Loads and describes the data, one plot, one sentence; Parts 3 and 4 not done | 1.5 / 10 |

Lena Fischer is on the roster but did not submit, so her row stays empty.

## The agent's grades

[`results/`](results/) holds a real run: the filled rubric, the grading plan the agent made,
one JSON per student with every score, deduction and rationale, and the comparison with the
reference grades. It ran with Qwen3.8-27B (4-bit, MLX) on a MacBook Pro in 67 minutes.

![The agent's total for each student next to the reference grade](results/agent-vs-reference.png)

| Student | Agent | Reference | What the agent found |
|---|---|---|---|
| Maya Chen | 9.8 | 10 | no plot of rentals by day of the week (-0.2) |
| Ines Duarte | 8.0 | 9.25 | no random forest, deducted under training, running and analysis |
| Leo Martins | 6.95 | 8.25 | no direction of effects, no reason the linear model wins, one limitation |
| Sofia Novak | 6.8 | 8 | duplicates and negative counts kept; **metrics on the training set**; "exact" claim |
| Omar Haddad | 4.0 | 5 | weather never encoded; **KeyError** in 3.1, so nothing in Part 3 ran |
| Tom Becker | 0.8 | 1.5 | data not cleaned, one plot, Parts 3 and 4 not done |

The agent ranked the six students in the same order as the reference grades (correlation
0.99) and found every planted mistake. It was 0.94 points lower on average: it gives less
partial credit for thin written answers, and it can deduct for one omission under several
criteria (Ines's missing random forest) or deduct more than the rubric says (-1 instead of
-0.5 for Sofia's training-set metrics). Review its feedback before releasing grades.

## Run it

From the repository root:

```bash
.venv/bin/python ta_agent.py demo/submissions \
    --rubric demo/rubric.xlsx \
    --model-answer demo/model-answer.ipynb \
    --out runs/demo/graded.xlsx

.venv/bin/python tools/compare_grades.py runs/demo/graded.xlsx Rubric \
    demo/reference-grades.xlsx Rubric runs/demo/compare.csv \
    --cols F,G,H,I,J,K,L,M --email-col D --grader-col E --feedback-col P
```

`demo/plot_results.py` draws the chart above from `results/compare.csv`.

To rebuild the demo itself (dataset, notebooks, rubric):

```bash
uv pip install -p .venv/bin/python -r requirements-demo.txt
.venv/bin/python demo/make_demo.py
```
