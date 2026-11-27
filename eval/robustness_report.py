"""Pass/fail per trap email for each method (robustness table for Section 4).

A trap is PASSED when the method gets all three right: the email category, the set of deadline dates
(date part only) and the email urgency. A missing or broken prediction is a fail.

Usage (from the repo root):
    python src/robustness_report.py --gold robustness/robustness_gold.jsonl \
        --pred results/preds_rules_robust.jsonl results/preds_qwen_prompt_robust.jsonl --out results/robustness_table.md
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from label_schema import annotator_name, by_id, deadlines, email_urgency, read_jsonl  # noqa: E402


def check(g, p):
    if p is None:
        return False, "no prediction"
    why = []
    if p.get("category") != g.get("category"):
        why.append(f"category {p.get('category')}")
    if deadlines(p, True) != deadlines(g, True):
        why.append("dates " + (", ".join(sorted(deadlines(p, True))) or "none"))
    if email_urgency(p) != email_urgency(g):
        why.append(f"urgency {email_urgency(p)}")
    return not why, "; ".join(why)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--gold", required=True)
    ap.add_argument("--pred", nargs="+", required=True)
    ap.add_argument("--out")
    args = ap.parse_args()
    gold = read_jsonl(args.gold)[0]
    preds = {annotator_name(f).replace("_robust", ""): by_id(read_jsonl(f)[0]) for f in args.pred}
    names = list(preds)
    lines = ["| trap | " + " | ".join(names) + " |", "|---|" + "---|" * len(names)]
    passed = dict.fromkeys(names, 0)
    notes = []
    for g in gold:
        cells = []
        for n in names:
            ok, why = check(g, preds[n].get(g["email_id"]))
            passed[n] += ok
            cells.append("✓" if ok else "✗")
            if not ok:
                notes.append(f"- {g['email_id']} / {n}: {why}")
        lines.append(f"| {g['email_id'][5:]} | " + " | ".join(cells) + " |")
    lines.append("| **passed** | " + " | ".join(f"**{passed[n]}/{len(gold)}**" for n in names) + " |")
    report = "\n".join(lines + ["", "Why each fail:", *notes])
    print(report)
    if args.out:
        Path(args.out).write_text(report + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
