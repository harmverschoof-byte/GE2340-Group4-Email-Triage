"""Dataset statistics per split, as Markdown tables for the report (Section 2).

Usage (from the repo root):
    python src/dataset_stats.py --split-dir data/splits --out results/dataset_stats.md

Counts only (no email text is printed), so it is safe to run on the test split.
"""
import argparse
import json
import statistics
from collections import Counter
from pathlib import Path

SPLITS = ("train", "val", "test")
URG = ["high", "medium", "low", "neutral", None]


def table(title, keys, counts, totals):
    lines = [f"### {title}", "", "| | " + " | ".join(SPLITS) + " | total |", "|---|" + "---|" * (len(SPLITS) + 1)]
    for k in keys:
        row = [counts[s][k] for s in SPLITS]
        lines.append(f"| {k if k is not None else 'none (no action)'} | " + " | ".join(
            f"{v} ({100 * v / totals[s]:.0f}%)" if totals[s] else "0" for v, s in zip(row, SPLITS)) + f" | {sum(row)} |")
    return lines + [""]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--split-dir", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    data = {s: [json.loads(l) for l in open(Path(args.split_dir) / f"{s}.jsonl", encoding="utf-8") if l.strip()] for s in SPLITS}
    emails = {s: len(data[s]) for s in SPLITS}
    items = {s: [i for r in data[s] for i in r["label"]["items"]] for s in SPLITS}
    n_items = {s: len(items[s]) for s in SPLITS}

    cat = {s: Counter(r["label"]["category"] for r in data[s]) for s in SPLITS}
    icat = {s: Counter(i.get("category") for i in items[s]) for s in SPLITS}
    urg = {s: Counter(i.get("urgency") for i in items[s]) for s in SPLITS}
    owner = {s: Counter(r["owner"] for r in data[s]) for s in SPLITS}
    cats = sorted({c for s in SPLITS for c in cat[s]} | {c for s in SPLITS for c in icat[s] if c})

    lines = ["# Dataset statistics (frozen split)", "",
             "| | " + " | ".join(SPLITS) + " | total |", "|---|" + "---|" * (len(SPLITS) + 1),
             "| emails | " + " | ".join(str(emails[s]) for s in SPLITS) + f" | {sum(emails.values())} |",
             "| items | " + " | ".join(str(n_items[s]) for s in SPLITS) + f" | {sum(n_items.values())} |",
             "| items per email (mean) | " + " | ".join(f"{n_items[s] / emails[s]:.2f}" for s in SPLITS) + " | |",
             "| items with a deadline | " + " | ".join(str(sum(1 for i in items[s] if i.get('deadline_resolved'))) for s in SPLITS)
             + f" | {sum(1 for s in SPLITS for i in items[s] if i.get('deadline_resolved'))} |",
             "| emails with attachments | " + " | ".join(str(sum(1 for r in data[s] if r.get('attachments'))) for s in SPLITS)
             + f" | {sum(1 for s in SPLITS for r in data[s] if r.get('attachments'))} |",
             "| shared (calibration) emails | " + " | ".join(str(sum(1 for r in data[s] if r.get('shared'))) for s in SPLITS)
             + f" | {sum(1 for s in SPLITS for r in data[s] if r.get('shared'))} |",
             "| body length, median characters | " + " | ".join(
                 str(int(statistics.median(len(r['clean_body'] or '') for r in data[s]))) for s in SPLITS) + " | |", ""]
    lines += table("Email category", cats, cat, emails)
    lines += table("Item category", cats, icat, n_items)
    lines += table("Item urgency", URG, urg, n_items)
    lines += table("Annotator (inbox owner)", sorted({o for s in SPLITS for o in owner[s]}), owner, emails)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
