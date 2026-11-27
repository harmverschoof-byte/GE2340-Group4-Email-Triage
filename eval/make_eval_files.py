"""Turn Harm's frozen split files into what the methods and evaluate.py need.

Usage (from the repo root):
    python src/make_eval_files.py --split-dir data/splits --out-dir data/eval

For each of train / val / test it writes
    <split>_inputs.jsonl  the emails WITHOUT labels  -> give this to every method (A, B, C, D)
    <split>_gold.jsonl    the labels only            -> evaluate.py --gold
The test files are for the final evaluation only (do not tune anything on them).
"""
import argparse
import json
from pathlib import Path

INPUT_KEYS = ["email_id", "owner", "date", "sender", "subject", "clean_body", "attachments", "shared"]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--split-dir", required=True, help="folder with train.jsonl, val.jsonl, test.jsonl")
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args()
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    for split in ("train", "val", "test"):
        rows = [json.loads(l) for l in open(Path(args.split_dir) / f"{split}.jsonl", encoding="utf-8") if l.strip()]
        with open(out / f"{split}_inputs.jsonl", "w", encoding="utf-8") as fi, \
             open(out / f"{split}_gold.jsonl", "w", encoding="utf-8") as fg:
            for r in rows:
                assert r["label"]["email_id"] == r["email_id"], r["email_id"]
                fi.write(json.dumps({k: r.get(k) for k in INPUT_KEYS}, ensure_ascii=False) + "\n")
                fg.write(json.dumps(r["label"], ensure_ascii=False) + "\n")
        print(f"{split}: {len(rows)} emails -> {split}_inputs.jsonl, {split}_gold.jsonl")


if __name__ == "__main__":
    main()
