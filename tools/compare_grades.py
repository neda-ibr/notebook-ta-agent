"""Compare the agent's grades with the TAs' grades, column by column.

Students are matched by email. Only students the agent graded (who submitted) are
compared. Writes a per-student CSV and prints a per-column summary.

usage: python compare_grades.py AGENT.xlsx AGENT_SHEET TA.xlsx TA_SHEET OUT.csv \
           --cols G,H,I,J,K,L,M,N,O,P --email-col E --first-row 3
"""
import argparse
import csv
import statistics

import openpyxl


def num(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def rows_by_email(ws, email_col, first_row):
    out = {}
    for r in range(first_row, ws.max_row + 1):
        email = str(ws[f"{email_col}{r}"].value or "").strip().lower()
        if email:
            out[email] = r
    return out


def pearson(xs, ys):
    if len(xs) < 3 or statistics.pstdev(xs) == 0 or statistics.pstdev(ys) == 0:
        return float("nan")
    return statistics.correlation(xs, ys)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("agent"); p.add_argument("agent_sheet"); p.add_argument("ta"); p.add_argument("ta_sheet"); p.add_argument("out")
    p.add_argument("--cols", required=True)
    p.add_argument("--email-col", default="E")
    p.add_argument("--first-row", type=int, default=3)
    p.add_argument("--grader-col", default="F", help="agent rows are those with a grader set in this column")
    p.add_argument("--feedback-col", default="S")
    args = p.parse_args()
    cols = args.cols.split(",")

    wa = openpyxl.load_workbook(args.agent)[args.agent_sheet]
    wt = openpyxl.load_workbook(args.ta, data_only=True)[args.ta_sheet]
    agent_rows = rows_by_email(wa, args.email_col, args.first_row)
    ta_rows = rows_by_email(wt, args.email_col, args.first_row)

    pairs = []  # (email, name, agent row, ta row)
    for email, ra in agent_rows.items():
        if str(wa[f"{args.grader_col}{ra}"].value or "").startswith("TA agent") and email in ta_rows:
            pairs.append((email, f"{wa[f'A{ra}'].value} {wa[f'B{ra}'].value}", ra, ta_rows[email]))

    headers = {c: f"{wa[f'{c}1'].value or ''} {wa[f'{c}2'].value or ''}".strip() for c in cols}
    records = []
    for email, name, ra, rt in pairs:
        rec = dict(email=email, name=name)
        for c in cols:
            rec[f"{c}_agent"], rec[f"{c}_ta"] = num(wa[f"{c}{ra}"].value), num(wt[f"{c}{rt}"].value)
        # a criterion the agent could not grade (NEEDS HUMAN REVIEW) leaves the total undefined
        complete = all(rec[f"{c}_agent"] is not None for c in cols)
        rec["total_agent"] = sum(rec[f"{c}_agent"] for c in cols) if complete else None
        rec["total_ta"] = sum(rec[f"{c}_ta"] or 0 for c in cols)
        rec["agent_feedback"] = wa[f"{args.feedback_col}{ra}"].value or ""
        rec["ta_feedback"] = wt[f"{args.feedback_col}{rt}"].value or ""
        records.append(rec)

    with open(args.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(records[0]))
        w.writeheader()
        w.writerows(records)

    print(f"{len(records)} students compared\n")
    print(f"{'col':<4}{'TA mean':>9}{'agent':>8}{'bias':>8}{'MAE':>7}{'exact':>7}{'<=0.25':>8}{'r':>7}  criterion")
    for c in cols + ["total"]:
        key = c if c == "total" else c
        both = [(r[f"{key}_ta"], r[f"{key}_agent"]) for r in records
                if r[f"{key}_ta"] is not None and r[f"{key}_agent"] is not None]
        ta, ag = [b[0] for b in both], [b[1] for b in both]
        diffs = [a - t for t, a in both]
        print(f"{c:<4}{statistics.mean(ta):>9.2f}{statistics.mean(ag):>8.2f}{statistics.mean(diffs):>+8.2f}"
              f"{statistics.mean(abs(d) for d in diffs):>7.2f}"
              f"{sum(abs(d) < 0.01 for d in diffs) / len(diffs):>7.0%}{sum(abs(d) <= 0.25 + 1e-9 for d in diffs) / len(diffs):>8.0%}"
              f"{pearson(ta, ag):>7.2f}  {headers.get(c, 'Total (G..P)')[:60]}")


if __name__ == "__main__":
    main()
