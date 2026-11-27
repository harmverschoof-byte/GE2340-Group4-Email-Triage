"""Majority baseline: the floor every method must beat.

Learns from the TRAIN labels only: the most frequent email category, item category and item urgency.
For every email it predicts that category, one item (title = subject) with that item category and urgency,
and no deadline. Output uses the team JSON format, so evaluate.py can score it like any method.

Usage (from the repo root):
    python src/baseline_majority.py --train data/eval/train_gold.jsonl --inputs data/eval/val_inputs.jsonl \
        --out results/preds_majority.jsonl
"""
import argparse
import json
from collections import Counter


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--train", required=True, help="train_gold.jsonl")
    ap.add_argument("--inputs", required=True, help="*_inputs.jsonl to predict")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    train = [json.loads(l) for l in open(args.train, encoding="utf-8") if l.strip()]
    cat = Counter(r["category"] for r in train).most_common(1)[0][0]
    items = [i for r in train for i in r["items"]]
    icat = Counter(i.get("category") for i in items).most_common(1)[0][0]
    urg = Counter(i.get("urgency") for i in items).most_common(1)[0][0]

    n = 0
    with open(args.out, "w", encoding="utf-8") as f:
        for line in open(args.inputs, encoding="utf-8"):
            if not line.strip():
                continue
            e = json.loads(line)
            item = {"title": e.get("subject") or "email", "summary": e.get("subject") or "email", "action_required": None,
                    "deadline_text": None, "deadline_resolved": None, "evidence": None, "link": None,
                    "category": icat, "course": {"code": None, "name": None}, "urgency": urg}
            f.write(json.dumps({"email_id": e["email_id"], "category": cat, "sub_group": None, "sender": e.get("sender", ""),
                                "course": {"code": None, "name": None}, "items": [item], "urgency": urg},
                               ensure_ascii=False) + "\n")
            n += 1
    print(f"majority baseline (category={cat}, item category={icat}, urgency={urg}): {n} predictions -> {args.out}")


if __name__ == "__main__":
    main()
