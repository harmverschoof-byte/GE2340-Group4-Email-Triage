# GE2340 Group 4 – AI triage of CityU student emails

Code for our GE2340 (AI: Past, Present & Future, Semester A 2026/27) course project.
The system reads a student's university emails and turns them into a to-do list:
category, actions, deadlines and urgency per email.

**The email data is not included.** The emails come from our own inboxes and are
only used inside the group, as agreed in our consent log.

## Contents

| Folder / file | What it does |
|---|---|
| `src/parser.py` | Reads `.eml` files, cleans the text, masks personal information, optional OCR for images |
| `Group4_Parser_Colab.ipynb` | Runs the parser and the labelling steps in Google Colab |
| `src/make_label_sheet.py`, `src/sheet_to_labels.py`, `src/validate_labels.py` | Labelling spreadsheet → JSON labels, with checks |
| `src/make_split.py` | Frozen 70/15/15 train/val/test split (stratified, grouped by thread, seed 2340) |
| `src/dates.py`, `config/academic_calendar.json` | Finds and resolves dates ("tomorrow", "end of week 8") |
| `src/approach_a_rules.py` | Approach A: rules + date parsing |
| `src/approach_b_tfidf.py` | Approach B: TF-IDF + logistic regression |
| `notebooks/qwen_prompt_and_lora.ipynb` | Approaches C and D: Qwen2.5-3B with LoRA fine-tuning and with few-shot prompting (Google Colab, T4 GPU) |
| `eval/` | Agreement (kappa), dataset statistics, majority baseline, evaluation and robustness scoring |

## Run

```
pip install -r requirements.txt scikit-learn
python src/parser.py --name <your_name>
python src/make_split.py
python src/approach_a_rules.py --inputs <inputs.jsonl> --out results/preds_rules.jsonl
python src/approach_b_tfidf.py --inputs <inputs.jsonl> --out results/preds_tfidf.jsonl
python eval/evaluate.py --gold <gold.jsonl> --pred results/preds_*.jsonl
```

## Evaluation, app and figures (Role 3)

| Folder / file | What it does |
|---|---|
| `eval/urgency_postprocess.py` | Recomputes urgency in code from the extracted deadline (0–2 days high, 3–5 medium, 6+ low), applied to every method before scoring |
| `eval/finish_test.sh` | One command: majority baseline + urgency rule on all methods + evaluate.py on test + figures |
| `eval/make_figures.py`, `eval/render_figures.js` | Charts for the report and slides (PNG in `figures/`) |
| `robustness/` | 15 synthetic trap emails (prompt injection, phishing, tricky dates, …) with gold labels |
| `app/app.py` | Streamlit prototype: one card per to-do, most urgent first, with the evidence sentence |
| `app_demo.mp4` | Short screen recording of the app |
| `examples/` | 3 fake emails to try the app without real data |

Try the app with the fake examples:

```
pip install streamlit
streamlit run app/app.py -- --labels examples/labels_harm.jsonl --inputs examples/inputs_demo.jsonl
```
