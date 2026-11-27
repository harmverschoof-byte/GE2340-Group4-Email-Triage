"""Approach B: TF-IDF + logistic regression (classic machine-learning baseline).

Usage (from the repository root):
    python src/approach_b_tfidf.py --train data/splits/train.jsonl \
        --inputs data/eval/val_inputs.jsonl data/robustness/robustness_inputs.jsonl \
        --out results/preds_tfidf.jsonl results/preds_tfidf_robust.jsonl

What it learns (from the 210 TRAIN emails only, never from val or test):
- classifier 1: email category (7 classes)
- classifier 2: email urgency (high / medium / low / neutral / none)
Features: TF-IDF of words and word pairs over sender + subject + body.
The regularisation strength C is picked with 5-fold cross-validation on train.

What it cannot do (by design, this is the point of the baseline): it does not read dates,
so it never fills in deadline_resolved, and it outputs one item per email (no digest split).
Urgency is guessed from the words alone ("tonight", "reminder", ...), not from a real deadline.
"""
from __future__ import annotations

import argparse
import pickle
import sys
import time
from pathlib import Path

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline

sys.path.insert(0, str(Path(__file__).resolve().parent))
from predict_utils import (clean_title, course_of, make_item, make_record, read_jsonl,  # noqa: E402
                           write_jsonl)

SEED = 2340
NONE = "none"  # urgency null as a class label


def features(e: dict) -> str:
    return " ".join([e.get("sender") or "", e.get("subject") or "", e.get("subject") or "",
                     (e.get("clean_body") or "")[:5000], e.get("image_text") or ""])


def train_model(texts, labels):
    pipe = Pipeline([
        ("tfidf", TfidfVectorizer(lowercase=True, ngram_range=(1, 2), min_df=2, max_df=0.9,
                                  sublinear_tf=True, token_pattern=r"(?u)\b[a-zA-Z][a-zA-Z0-9]+\b")),
        ("clf", LogisticRegression(max_iter=3000, class_weight="balanced", random_state=SEED)),
    ])
    n_splits = max(2, min(5, min(labels.count(c) for c in set(labels))))
    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=SEED)
    grid = GridSearchCV(pipe, {"clf__C": [0.5, 1, 2, 5, 10, 20, 50]}, cv=cv, scoring="f1_macro", n_jobs=1)
    grid.fit(texts, labels)
    return grid.best_estimator_, grid.best_params_["clf__C"], grid.best_score_


def main() -> None:
    ap = argparse.ArgumentParser(description="Approach B: TF-IDF + logistic regression")
    ap.add_argument("--train", default="data/splits/train.jsonl")
    ap.add_argument("--inputs", nargs="+", required=True)
    ap.add_argument("--out", nargs="+", required=True)
    args = ap.parse_args()
    if len(args.inputs) != len(args.out):
        sys.exit("give one --out file per --inputs file")

    train = read_jsonl(args.train)
    X = [features(r) for r in train]
    y_cat = [r["label"]["category"] for r in train]
    y_urg = [r["label"].get("urgency") or NONE for r in train]

    t0 = time.perf_counter()
    cat_model, cat_c, cat_cv = train_model(X, y_cat)
    urg_model, urg_c, urg_cv = train_model(X, y_urg)
    train_s = time.perf_counter() - t0
    size_kb = (len(pickle.dumps(cat_model)) + len(pickle.dumps(urg_model))) / 1024
    print(f"trained on {len(train)} emails in {train_s:.1f} s (incl. 5-fold CV grid search); "
          f"model size {size_kb:.0f} KB")
    print(f"  category: C={cat_c}, CV macro-F1 {cat_cv:.2f}   urgency: C={urg_c}, CV macro-F1 {urg_cv:.2f}")

    for inp, out in zip(args.inputs, args.out):
        preds = []
        for e in read_jsonl(inp):
            t = time.perf_counter()
            x = [features(e)]
            cat = cat_model.predict(x)[0]
            urg = urg_model.predict(x)[0]
            urg = None if urg == NONE else urg
            title = clean_title(e.get("subject"))
            item = make_item(title, None, action=("Act on: " + title) if urg else None,
                             category=cat, course=course_of(e.get("subject"), e.get("clean_body")), urgency=urg)
            preds.append(make_record(e, cat, [item], time.perf_counter() - t))
        write_jsonl(out, preds)
        lat = sum(p["latency_s"] for p in preds) / len(preds)
        print(f"{len(preds)} predictions -> {out}  (mean {lat * 1000:.2f} ms per email)")


if __name__ == "__main__":
    main()
