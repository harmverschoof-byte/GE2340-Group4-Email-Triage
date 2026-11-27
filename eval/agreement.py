"""Inter-annotator agreement for the calibration round (all annotators label the SAME emails).

Usage (from the repo root):
    python src/agreement.py data/annotations/labels_jose.jsonl \
        data/annotations/labels_harm.jsonl data/annotations/labels_nikolaus.jsonl
    python src/agreement.py data/annotations/labels_*.jsonl --out agreement_report.md

Only emails labelled by EVERY file are compared. Prints:
  * raw agreement and Fleiss' kappa for category and urgency
  * pairwise Cohen's kappa for category
  * agreement on deadlines (exact and date-only) and course code
  * a disagreement table to discuss in the meeting

Note: with ~10 emails kappa is very noisy; read it together with the disagreement table.
"""

import argparse
import sys
from collections import Counter
from itertools import combinations
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from label_schema import annotator_name, by_id, deadlines, email_urgency, item_values, read_jsonl  # noqa: E402


def cohen_kappa(a, b):
    n = len(a)
    if n == 0:
        return float("nan")
    po = sum(x == y for x, y in zip(a, b)) / n
    ca, cb = Counter(a), Counter(b)
    pe = sum(ca[k] * cb[k] for k in set(ca) | set(cb)) / (n * n)
    return 1.0 if pe == 1 else (po - pe) / (1 - pe)


def fleiss_kappa(rows):
    """rows: list of per-item label lists, every list the same length (= number of raters)."""
    if not rows:
        return float("nan")
    n_raters = len(rows[0])
    if n_raters < 2:
        return float("nan")
    cats = sorted({c for r in rows for c in r}, key=str)
    N = len(rows)
    p_j = {c: sum(r.count(c) for r in rows) / (N * n_raters) for c in cats}
    P_i = [(sum(r.count(c) ** 2 for c in cats) - n_raters) / (n_raters * (n_raters - 1)) for r in rows]
    P_bar = sum(P_i) / N
    Pe = sum(v * v for v in p_j.values())
    return 1.0 if Pe == 1 else (P_bar - Pe) / (1 - Pe)


def all_agree(values):
    return len(set(values)) == 1


def fmt(v):
    if isinstance(v, float):
        return "n/a" if v != v else f"{v:.2f}"
    return str(v)


def show(v):
    if isinstance(v, (set, frozenset)):
        return ", ".join(sorted(v)) or "(none)"
    return "null" if v is None else str(v)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("files", nargs="+", help="labels_<name>.jsonl files (2 or more)")
    ap.add_argument("--out", help="also write the report as Markdown to this file")
    args = ap.parse_args()

    if len(args.files) < 2:
        sys.exit("Need at least two label files.")

    names, data = [], []
    for f in args.files:
        recs, errs = read_jsonl(f)
        for e in errs:
            print("WARNING:", e, file=sys.stderr)
        names.append(annotator_name(f))
        data.append(by_id(recs))

    shared = sorted(set.intersection(*(set(d) for d in data)))
    lines = [f"# Annotation agreement ({', '.join(names)})", ""]
    lines.append(f"Emails labelled by everyone: **{len(shared)}**")
    for n, d in zip(names, data):
        lines.append(f"- {n}: {len(d)} labelled, {len(set(d) - set(shared))} not shared")
    lines.append("")
    if not shared:
        lines.append("No shared email_ids. Everyone must label the same emails (same email_id).")
        print("\n".join(lines))
        return

    fields = {
        "category": lambda r: r.get("category"),
        "urgency": lambda r: email_urgency(r),            # most urgent item if urgency is per item
        "item_categories": lambda r: item_values(r, "item_category"),
        "item_urgencies": lambda r: item_values(r, "urgency"),
        "course_code": lambda r: (r.get("course") or {}).get("code"),
        "n_items": lambda r: len(r.get("items") or []),
        "deadlines": lambda r: frozenset(deadlines(r)),
        "deadline_dates": lambda r: frozenset(deadlines(r, date_only=True)),
    }
    table = {f: [[fn(d[eid]) for d in data] for eid in shared] for f, fn in fields.items()}

    lines += ["## Summary", "", "| Field | All agree | Fleiss' kappa |", "| --- | --- | --- |"]
    for f, rows in table.items():
        agree = sum(all_agree(r) for r in rows)
        kappa = fleiss_kappa([[str(x) for x in r] for r in rows]) if f in ("category", "urgency") else float("nan")
        lines.append(f"| {f} | {agree}/{len(rows)} ({agree / len(rows):.0%}) | {fmt(kappa)} |")
    lines.append("")
    lines.append("Kappa guide: <0.40 poor, 0.40-0.60 moderate, 0.60-0.80 substantial, >0.80 almost perfect.")
    lines.append("")

    lines += ["## Pairwise Cohen's kappa (category)", "", "| Pair | Agreement | Kappa |", "| --- | --- | --- |"]
    for (i, a), (j, b) in combinations(enumerate(names), 2):
        ca = [r[i] for r in table["category"]]
        cb = [r[j] for r in table["category"]]
        po = sum(x == y for x, y in zip(ca, cb)) / len(ca)
        lines.append(f"| {a} vs {b} | {po:.0%} | {fmt(cohen_kappa(ca, cb))} |")
    lines.append("")

    lines += ["## Disagreements to discuss", "", "| email_id | field | " + " | ".join(names) + " |",
              "| --- | --- | " + " | ".join("---" for _ in names) + " |"]
    found = False
    for k, eid in enumerate(shared):
        for f in ("category", "urgency", "item_categories", "item_urgencies", "course_code", "deadline_dates", "deadlines"):
            vals = table[f][k]
            if f == "deadlines" and not all_agree(table["deadline_dates"][k]):
                continue  # already shown as a date disagreement
            if not all_agree(vals):
                found = True
                lines.append(f"| {eid} | {f} | " + " | ".join(show(v) for v in vals) + " |")
    if not found:
        lines.append("| (none) | | " + " | ".join("" for _ in names) + " |")
    lines.append("")

    cat_counts = Counter(c for r in table["category"] for c in r)
    lines += ["## Category use (all annotators)", ""]
    lines += [f"- {c}: {n}" for c, n in cat_counts.most_common()]

    report = "\n".join(lines)
    print(report)
    if args.out:
        Path(args.out).write_text(report + "\n", encoding="utf-8")
        print(f"\nSaved to {args.out}", file=sys.stderr)


if __name__ == "__main__":
    main()
