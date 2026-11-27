"""Email length in tokens vs the Qwen2.5-3B context window (answers the Phase 1 feedback "justify a 3B model
for long emails").

Usage (from the repo root):
    # exact counts with the real Qwen tokenizer (needs internet + `pip install transformers`, e.g. in Colab):
    python src/token_lengths.py --split-dir data/splits --tokenizer Qwen/Qwen2.5-3B-Instruct --out results/token_lengths.md
    # rough estimate without any download (4 characters per token, 1 token per CJK character):
    python src/token_lengths.py --split-dir data/splits --out results/token_lengths.md

Counts subject + body of each email. --overhead adds the prompt/instructions and the expected JSON answer
so the table shows how much of the 32,768-token window a full request uses.
"""
import argparse
import json
import re
import statistics
from pathlib import Path

CONTEXT = 32768
CJK = re.compile(r"[　-鿿豈-﫿＀-￯]")


def estimator(name):
    if name:
        from transformers import AutoTokenizer  # noqa: WPS433 (optional dependency)
        tok = AutoTokenizer.from_pretrained(name)
        return (lambda t: len(tok.encode(t))), f"exact, tokenizer {name}"
    return (lambda t: len(CJK.findall(t)) + round(len(CJK.sub("", t)) / 4)), "ESTIMATE (4 chars/token, 1 per CJK char)"


def pct(values, q):
    v = sorted(values)
    return v[min(len(v) - 1, int(round(q * (len(v) - 1))))]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--split-dir", required=True)
    ap.add_argument("--tokenizer", help="e.g. Qwen/Qwen2.5-3B-Instruct; without it the length is estimated")
    ap.add_argument("--overhead", type=int, default=2000, help="prompt + JSON answer tokens added per request (default 2000)")
    ap.add_argument("--extra", nargs="*", default=[], help="extra jsonl files to measure, e.g. robustness/robustness_inputs.jsonl")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    count, how = estimator(args.tokenizer)

    groups = {}
    for split in ("train", "val", "test"):
        p = Path(args.split_dir) / f"{split}.jsonl"
        groups[split] = [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()]
    for f in args.extra:
        groups[Path(f).stem] = [json.loads(l) for l in open(f, encoding="utf-8") if l.strip()]
    allrows = [r for s in ("train", "val", "test") for r in groups[s]]
    groups["all (train+val+test)"] = allrows

    lines = [f"# Email length in tokens ({how})", "",
             f"Context window Qwen2.5-3B-Instruct: {CONTEXT:,} tokens. Request = email + {args.overhead:,} tokens of prompt and answer.", "",
             "| set | emails | median | p90 | max | > 2,000 | > 8,000 | request > context |", "|---|---|---|---|---|---|---|---|"]
    longest = []
    for name, rows in groups.items():
        n = [count((r.get("subject") or "") + "\n" + (r.get("clean_body") or "")) for r in rows]
        if not n:
            continue
        lines.append(f"| {name} | {len(n)} | {int(statistics.median(n)):,} | {pct(n, .9):,} | {max(n):,} | "
                     f"{sum(x > 2000 for x in n)} | {sum(x > 8000 for x in n)} | {sum(x + args.overhead > CONTEXT for x in n)} |")
        if name == "all (train+val+test)":
            longest = sorted(zip(n, (r["email_id"] for r in rows)), reverse=True)[:5]
    lines += ["", "Longest emails: " + ", ".join(f"{eid} ({n:,})" for n, eid in longest), ""]
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
