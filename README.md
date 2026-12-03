# Notebook TA agent

A teaching-assistant agent that grades Jupyter-notebook assignments against a rubric
spreadsheet, using an open-weights LLM on your own hardware. It reads every student's
notebook (and a separate report file, if they hand one in), grades it one rubric criterion
at a time, and fills in a copy of the rubric with scores and TA-style feedback.

- **No per-assignment setup.** Give it the empty rubric and a model-answer notebook. It
  reads the rubric's layout and makes its own grading plan, which you can check and edit.
- **Private by design.** The model runs locally (MLX on a Mac) or on your own GPU server
  (vLLM). Student work never leaves your machines.
- **A first pass, not the final word.** Every score comes with deductions and a short
  rationale, so a TA can review and adjust quickly. Anything it cannot grade is marked
  `NEEDS HUMAN REVIEW`.

## Try it on the demo

[`demo/`](demo/) holds a complete mock assignment: a simulated bike-rental dataset, the
assignment notebook, a model answer, an empty rubric and six invented students whose work
ranges from complete to unfinished. One has a cell that fails, and one hands in the
analysis as a separate Word report. All of it is invented.

```bash
uv venv -p 3.12 .venv
uv pip install -p .venv/bin/python -r requirements-mac.txt    # on Apple Silicon

.venv/bin/python ta_agent.py demo/submissions \
    --rubric demo/rubric.xlsx \
    --model-answer demo/model-answer.ipynb \
    --out runs/demo/graded.xlsx
```

The first run downloads the model (about 15 GB). On a MacBook Pro the six students take about
an hour. The agent ranked them in the same order as the reference grades (correlation 0.99),
found every planted mistake (a KeyError, metrics computed on the training set, uncleaned
data) and was 0.94 points lower out of 10 on average. See [demo/README.md](demo/README.md) for
each student and [`demo/results/`](demo/results/) for the full output.

![The agent's total for each demo student next to the reference grade: same order, about one point lower](demo/results/agent-vs-reference.png)

## How it works

```
rubric.xlsx ──► 1. read layout ──┐
model answer ─► 2. make a plan ──┼──► 3. grade each criterion ──► graded.xlsx
submissions ──────────────────────┘      (one focused prompt each)   + one JSON per student
```

1. **Read the layout.** The model reads the rubric's header rows and finds the criterion
   columns, their points, the roster and the feedback column. Code checks the answer:
   columns must exist, points must appear in the header text and add up within each group.
2. **Make a grading plan.** For every criterion the model reads the model answer and the
   student template and decides which part of the notebook holds the evidence, what kind of
   criterion it is (code, runs, style, analysis, report) and what full credit looks like.
   The plan is checked and saved as `OUT.plan.json`.
3. **Grade each criterion.** The prompt holds only what that criterion needs: the planned
   section of the student's notebook with its real outputs, execution facts (cells that never
   ran, errors) for criteria about running code, the separate report for analysis and report
   criteria, and the matching part of the model answer.
4. **Parse the verdict.** The model answers with JSON: `score`, `deductions` and `rationale`.
   A malformed answer is retried, then marked `NEEDS HUMAN REVIEW`.

Results go into a **copy** of the rubric, in each student's row. Submissions are matched to
rubric rows by login, student ID or name; any that match no row are added at the bottom and
listed in `OUT.unmatched.txt`.

## Grading your own class

Put all submissions in one folder: one notebook per student, or one folder per student with
a notebook and an optional `.docx` report. Then:

```bash
.venv/bin/python ta_agent.py submissions/ \
    --rubric rubric.xlsx --model-answer model-answer.ipynb --out runs/hw/graded.xlsx
```

| Option | What it does |
|---|---|
| `--sheet NAME` | pick the sheet when the workbook has several |
| `--plan OUT.plan.json` | reuse or hand-edit a plan instead of making a new one |
| `--criteria I,L --regrade` | regrade only some columns, keeping the rest |
| `--regrade` | grade everyone again (by default a re-run resumes where it stopped, and grades again any criterion marked `NEEDS HUMAN REVIEW`) |
| `--dry-run DIR` | write the prompts to `DIR` without calling a model |
| `--server URL --model NAME --workers N` | use an OpenAI-compatible server such as vLLM |

The rubric needs a roster (one row per student, with a name, ID or email) and each
criterion's points written in its header cell, e.g. `(1.5) Evaluation analysis`.

### On a GPU server

```bash
vllm serve Qwen/Qwen3.8-27B-FP8 --data-parallel-size 2 --max-model-len 32768 \
    --max-num-seqs 64 --enable-prefix-caching

.venv/bin/python ta_agent.py submissions/ --rubric rubric.xlsx --model-answer model-answer.ipynb \
    --out runs/hw/graded.xlsx --server http://127.0.0.1:8000/v1 --model Qwen/Qwen3.8-27B-FP8 --workers 24
```

With `--server`, requests run in parallel and the server batches them. If the server is busy or
briefly unreachable, requests are retried with growing waits. If it stays down, the run stops
with a message: everything graded so far is saved, and running the same command again continues
from there. A request the server refuses, such as a prompt longer than `--max-model-len`, is not
retried: that criterion is marked `NEEDS HUMAN REVIEW`.

### Comparing with human grades

```bash
.venv/bin/python tools/compare_grades.py runs/hw/graded.xlsx Rubric human-graded.xlsx Rubric compare.csv \
    --cols F,G,H,I,J,K,L,M --email-col D --grader-col E --feedback-col P
```

It matches students by email and prints, per criterion and for the total, both means, the
average difference, exact and within-0.25 agreement, and the correlation.

## Speed

| Hardware | 100 notebooks, 10 criteria |
|---|---|
| 2× 48 GB GPUs, vLLM, 24 parallel requests | about 1.5 hours |
| MacBook Pro (M5 Pro, 24 GB), MLX, one request at a time | about 20 hours |

Each notebook took about 140,000 prompt and 26,000 generated tokens over 10 criteria.

## Model

[Qwen3.8-27B](https://huggingface.co/Qwen) (Apache-2.0), with thinking mode on:
4-bit with MLX on a Mac, FP8 with vLLM on a GPU server. Any model served behind an
OpenAI-compatible API can be used with `--server` and `--model`.

## Repository layout

```
ta_agent.py         command line and grading loop
rubric_layout.py    reads and checks the rubric's header rows
planning.py         makes and checks the grading plan
notebook_parts.py   splits notebooks into parts by heading
roster.py           matches submission files to rubric rows
llm.py              model backends (MLX, OpenAI-compatible server, dry run)
tools/              grade comparison
demo/               mock assignment, invented submissions and reference grades
tests/              unit tests and a demo run with a stand-in model
```

## Tests

```bash
uv pip install -p .venv/bin/python -r requirements-dev.txt
.venv/bin/python -m pytest -q
```

## Limitations

- It grades the outputs saved in the notebook; it does not re-run student code.
- Points must be written in the rubric's header cells; it does not guess them.
- Sections are found by headings. A student who renames them is graded on the whole notebook.
- It tends to be stricter than human TAs and rarely gives full marks. Review its
  feedback, especially borderline analysis answers.
- Criteria are graded separately, so one omission can be deducted under several of them,
  and a deduction written in the rubric is not always applied at exactly that size.

## License

MIT
