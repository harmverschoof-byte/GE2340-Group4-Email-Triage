import json
from pathlib import Path
from statistics import median
from transformers import AutoTokenizer

tok = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-3B-Instruct")

def stats(path):
    rows = [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]
    body_lens = [len(tok.encode(r.get("clean_body") or "")) for r in rows]
    json_lens = [
        len(tok.encode(json.dumps(
            {k: r.get(k) for k in ("email_id", "date", "sender", "subject", "clean_body")},
            ensure_ascii=False,
        )))
        for r in rows
    ]
    s_b, s_j = sorted(body_lens), sorted(json_lens)
    p90_idx = min(len(s_b) - 1, int(0.90 * len(s_b)))
    return {
        "n": len(rows),
        "body_tokens": {"min": s_b[0], "p50": round(median(s_b), 1), "p90": s_b[p90_idx], "max": s_b[-1]},
        "input_json_tokens": {"min": s_j[0], "p50": round(median(s_j), 1), "p90": s_j[p90_idx], "max": s_j[-1]},
    }

summary = {
    "train": stats("data/splits/train.jsonl"),
    "val": stats("data/eval/val_inputs.jsonl"),
    "robustness": stats("data/robustness/robustness_inputs.jsonl"),
}

out_path = Path("results/token_stats_qwen25_3b.json")
out_path.parent.mkdir(parents=True, exist_ok=True)
out_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

print(json.dumps(summary, indent=2))