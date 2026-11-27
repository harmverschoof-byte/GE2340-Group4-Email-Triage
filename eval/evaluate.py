"""Score one or more methods (A/B/C/D) against the gold test labels.

Usage (from the repo root):
    python src/evaluate.py --gold data/splits/test.jsonl \
        --pred results/preds_rules.jsonl results/preds_tfidf.jsonl \
               results/preds_qwen_prompt.jsonl results/preds_qwen_lora.jsonl \
        --inputs data/raw_parsed_inputs/inputs_*.jsonl \
        --out results/main_results.md --details

Prediction files use the SAME schema as the label files (one JSON object per line,
same email_id as the gold file). Optional extra field per line: "latency_s" (seconds).
A missing or unparseable prediction counts as wrong, so methods that sometimes break the
JSON format are penalised, not ignored. "valid" reports the strict schema rate (same error
rules as validate_labels.py); the other metrics score whatever fields a method did produce,
so baseline B (category only, no items) is still scored fairly on category.

Metrics (one row per method):
  valid        share of gold emails with a fully schema-valid prediction
  cat_acc      category accuracy
  cat_macroF1  category macro-F1 (each category weighs the same)
  urg_acc      urgency level exactly right (high / medium / low / neutral / null)
  urg_recall   of the emails gold-labelled urgency=high, how many the method marked high
  urg_prec     of the emails the method marked high, how many really were
  dl_P/R/F1    deadlines: precision / recall / F1 on (email, "YYYY-MM-DD HH:MM") pairs
  dlday_F1     same but only the date (ignores the time)
  grounded     share of predicted evidence strings that really appear in the email
               (a cheap hallucination check; needs --inputs)
  latency_s    mean seconds per email, if the predictions record it
"""

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from label_schema import (CATEGORIES, annotator_name, by_id, deadlines,  # noqa: E402
                          email_urgency, input_text, norm_text, read_jsonl, schema_problems)


def prf(tp, fp, fn):
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    f = 2 * p * r / (p + r) if p + r else 0.0
    return p, r, f


def score(gold, pred, inputs):
    ids = sorted(gold)
    present = {i for i in ids if i in pred}
    valid = {i for i in present if not schema_problems(pred[i])}

    # category
    y_true = [gold[i].get("category") for i in ids]
    y_pred = [pred[i].get("category") if i in present else "__missing__" for i in ids]
    acc = sum(t == p for t, p in zip(y_true, y_pred)) / len(ids)
    per_class = {}
    for c in CATEGORIES:
        tp = sum(t == c and p == c for t, p in zip(y_true, y_pred))
        fp = sum(t != c and p == c for t, p in zip(y_true, y_pred))
        fn = sum(t == c and p != c for t, p in zip(y_true, y_pred))
        per_class[c] = (*prf(tp, fp, fn), tp + fn)
    gold_cats = [c for c in CATEGORIES if per_class[c][3] > 0]
    macro_f1 = sum(per_class[c][2] for c in gold_cats) / len(gold_cats) if gold_cats else 0.0

    # urgency (the "did we miss something urgent" metric)
    g_urg = [email_urgency(gold[i]) for i in ids]
    p_urg = [email_urgency(pred[i]) if i in present else "__missing__" for i in ids]
    urg_acc = sum(g == p for g, p in zip(g_urg, p_urg)) / len(ids)
    u_true = [g == "high" for g in g_urg]
    u_pred = [p == "high" for p in p_urg]
    u_tp = sum(t and p for t, p in zip(u_true, u_pred))
    u_p, u_r, _ = prf(u_tp, sum(p and not t for t, p in zip(u_true, u_pred)),
                      sum(t and not p for t, p in zip(u_true, u_pred)))

    # deadlines
    def dl(date_only):
        tp = fp = fn = 0
        for i in ids:
            g = deadlines(gold[i], date_only)
            p = deadlines(pred[i], date_only) if i in present else set()
            tp += len(g & p)
            fp += len(p - g)
            fn += len(g - p)
        return prf(tp, fp, fn)

    dl_p, dl_r, dl_f = dl(False)
    _, _, dlday_f = dl(True)

    # evidence grounding
    grounded = None
    if inputs:
        total = ok = 0
        for i in present:
            text = norm_text(input_text(inputs.get(i, {})))
            if not text:
                continue
            items = pred[i].get("items")
            for it in items if isinstance(items, list) else []:
                ev = it.get("evidence") if isinstance(it, dict) else None
                if ev:
                    total += 1
                    ok += norm_text(ev) in text
        grounded = ok / total if total else None

    lat = [float(pred[i]["latency_s"]) for i in ids if i in pred and isinstance(pred[i].get("latency_s"), (int, float))]

    confusion = Counter(zip(y_true, y_pred))
    return {
        "n": len(ids), "valid": len(valid) / len(ids), "cat_acc": acc, "cat_macroF1": macro_f1,
        "urg_acc": urg_acc, "urg_recall": u_r, "urg_prec": u_p, "dl_P": dl_p, "dl_R": dl_r, "dl_F1": dl_f,
        "dlday_F1": dlday_f, "grounded": grounded,
        "latency_s": sum(lat) / len(lat) if lat else None,
        "_per_class": per_class, "_confusion": confusion,
    }


COLS = ["valid", "cat_acc", "cat_macroF1", "urg_acc", "urg_recall", "urg_prec",
        "dl_P", "dl_R", "dl_F1", "dlday_F1", "grounded", "latency_s"]


def cell(v, col):
    if v is None:
        return "-"
    return f"{v:.2f}" if col == "latency_s" else f"{v:.2f}"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--gold", required=True, help="gold labels for the test split (jsonl)")
    ap.add_argument("--pred", nargs="+", required=True, help="preds_<method>.jsonl files")
    ap.add_argument("--inputs", nargs="*", default=[], help="parsed inputs_*.jsonl (for the grounded check)")
    ap.add_argument("--out", help="write the Markdown report here")
    ap.add_argument("--json-out", help="write the raw numbers as JSON here")
    ap.add_argument("--details", action="store_true", help="add per-category F1 and confusion matrices")
    args = ap.parse_args()

    gold_recs, errs = read_jsonl(args.gold)
    for e in errs:
        print("WARNING:", e, file=sys.stderr)
    gold = by_id(gold_recs)
    if not gold:
        sys.exit("Gold file has no usable records.")

    inputs = {}
    for f in args.inputs:
        recs, _ = read_jsonl(f)
        inputs.update(by_id(recs))

    results = {}
    for f in args.pred:
        recs, errs = read_jsonl(f)
        for e in errs:
            print("WARNING:", e, file=sys.stderr)
        results[annotator_name(f)] = score(gold, by_id(recs), inputs)

    lines = [f"# Evaluation on {len(gold)} gold emails", "",
             "| Method | " + " | ".join(COLS) + " |",
             "| --- | " + " | ".join("---" for _ in COLS) + " |"]
    for name, r in results.items():
        lines.append(f"| {name} | " + " | ".join(cell(r[c], c) for c in COLS) + " |")
    lines.append("")

    if args.details:
        for name, r in results.items():
            lines += [f"## {name}: per-category", "", "| Category | P | R | F1 | gold n |", "| --- | --- | --- | --- | --- |"]
            for c, (p, rr, f1, n) in r["_per_class"].items():
                if n:
                    lines.append(f"| {c} | {p:.2f} | {rr:.2f} | {f1:.2f} | {n} |")
            lines += ["", f"Confusion (gold -> predicted), {name}:", ""]
            for (t, p), n in sorted(r["_confusion"].items(), key=lambda x: -x[1]):
                if t != p:
                    lines.append(f"- {t} -> {p}: {n}")
            lines.append("")

    report = "\n".join(lines)
    print(report)
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(report + "\n", encoding="utf-8")
    if args.json_out:
        clean = {k: {c: v[c] for c in ["n"] + COLS} for k, v in results.items()}
        Path(args.json_out).write_text(json.dumps(clean, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
