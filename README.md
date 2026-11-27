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
