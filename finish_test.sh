#!/usr/bin/env bash
# Final test evaluation in one go: urgency rule on every method -> evaluate.py -> figures.
# Usage (from the repo root):  bash eval/finish_test.sh upload
#   expects <dir>/eval/{train,test}_{inputs,gold}.jsonl and <dir>/results/preds_<method>_test.jsonl (RAW)
set -euo pipefail
D=${1:-upload}
R=$D/results
mkdir -p "$R/test_rule"
python3 eval/baseline_majority.py --train "$D/eval/train_gold.jsonl" --inputs "$D/eval/test_inputs.jsonl" \
  --out "$R/test_rule/preds_majority_test.jsonl"
PREDS=("$R/test_rule/preds_majority_test.jsonl")
for m in rules tfidf qwen_prompt qwen_lora; do
  f="$R/preds_${m}_test.jsonl"
  if [ -f "$f" ]; then
    python3 eval/urgency_postprocess.py --pred "$f" --inputs "$D/eval/test_inputs.jsonl" --out "$R/test_rule/preds_${m}_test.jsonl"
    PREDS+=("$R/test_rule/preds_${m}_test.jsonl")
  else
    echo "missing $f (skipped)"
  fi
done
python3 eval/evaluate.py --gold "$D/eval/test_gold.jsonl" --inputs "$D/eval/test_inputs.jsonl" --pred "${PREDS[@]}" \
  --out "$R/test_results.md" --json-out "$R/test_results.json" --details > "$R/test_details.txt"
cat "$R/test_results.md"
python3 eval/make_figures.py --test "$R/test_results.json" --robust "$R/robustness_table_rule.md" \
  --size "$R/ablation_model_size.md" --rule "$R/rule_effect_C.json" --n-high 5 --out figures/figures.html
node eval/render_figures.js figures/figures.html figures
