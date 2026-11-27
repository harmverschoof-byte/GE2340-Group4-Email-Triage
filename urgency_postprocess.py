"""Post-processing: recompute every dated item's urgency with the team day rule (code, not the model).

high = same day/+1/+2, medium = +3..+5, low = later, counted in calendar days from the email date.
Items without a deadline keep the model's urgency; the email urgency becomes the most urgent item.

Usage (from the repo root):
    python eval/urgency_postprocess.py --pred results/preds_qwen_lora.jsonl --inputs data/eval/val_inputs.jsonl \
        --out results/preds_qwen_lora_rule.jsonl
"""
import argparse
import json
from datetime import date

ORDER = {"high": 0, "medium": 1, "low": 2, "neutral": 3, None: 4}


def day_rule(sent, due):
    d = (date.fromisoformat(due[:10]) - date.fromisoformat(sent[:10])).days
    return None if d < 0 else "high" if d <= 2 else "medium" if d <= 5 else "low"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pred", required=True)
    ap.add_argument("--inputs", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    sent = {json.loads(l)["email_id"]: json.loads(l).get("date") for l in open(args.inputs, encoding="utf-8") if l.strip()}
    changed = 0
    with open(args.out, "w", encoding="utf-8") as f:
        for line in open(args.pred, encoding="utf-8"):
            if not line.strip():
                continue
            r = json.loads(line)
            for it in r.get("items") or []:
                due, s = it.get("deadline_resolved"), sent.get(r["email_id"])
                if due and s:
                    try:
                        new = day_rule(s, due)
                    except ValueError:
                        continue
                    if new and new != it.get("urgency"):
                        it["urgency"] = new; changed += 1
            r["urgency"] = min((i.get("urgency") for i in r.get("items") or []), key=lambda u: ORDER.get(u, 4), default=None)
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"urgency recomputed on {changed} item(s) -> {args.out}")


if __name__ == "__main__":
    main()
