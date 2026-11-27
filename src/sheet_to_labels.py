"""Convert a filled-in labelling sheet (CSV) into the label file (JSONL) and check it.

Usage (from the repository root):
    python src/sheet_to_labels.py --name harm            # sheet_harm.csv        -> labels_harm.jsonl
    python src/sheet_to_labels.py --name harm --shared   # sheet_shared_harm.csv -> labels_shared_harm.jsonl

Rows without a category are treated as "not labelled yet" and left out, so you can convert halfway.
Works with CSV saved by Excel (comma or semicolon) and by Google Sheets.
"""
from __future__ import annotations

import argparse
import csv
import io
import json
import re
import subprocess
import sys
from collections import OrderedDict
from datetime import datetime
from pathlib import Path

INPUT_DIR = Path("data/raw_parsed_inputs")
ANN_DIR = Path("data/annotations")
ITEM_FIELDS = ["title", "summary", "action_required", "deadline_text", "deadline_resolved", "evidence", "link"]
URGENCY_ORDER = ["high", "medium", "low", "neutral", None]  # most urgent first
DIGEST_CATEGORIES = {"posting_digest", "canvas_report"}  # emails that bundle several messages
DATE_FORMATS = ["%Y-%m-%d %H:%M", "%Y-%m-%d %H:%M:%S", "%Y-%m-%d", "%d/%m/%Y %H:%M", "%d/%m/%Y",
                "%d-%m-%Y %H:%M", "%d-%m-%Y", "%Y/%m/%d %H:%M", "%Y/%m/%d"]


def read_csv(path: Path) -> list[dict]:
    raw = path.read_bytes()
    for enc in ("utf-8-sig", "cp1252", "latin-1"):
        try:
            text = raw.decode(enc)
            break
        except UnicodeDecodeError:
            continue
    first = text.split("\n", 1)[0]
    delim = ";" if first.count(";") > first.count(",") else ","  # Excel in NL/EU saves with ';'
    return list(csv.DictReader(io.StringIO(text), delimiter=delim))


def val(row: dict, key: str):
    v = (row.get(key) or "").strip()
    return None if v == "" or v.lower() in {"null", "none", "-", "n/a"} else v


def norm_date(v: str | None, problems: list, where: str):
    if v is None:
        return None
    v = re.sub(r"\s+", " ", v.replace("T", " ")).strip()
    for f in DATE_FORMATS:
        try:
            d = datetime.strptime(v, f)
            if "%H" not in f:
                d = d.replace(hour=23, minute=59)  # no time given -> 23:59
            return d.strftime("%Y-%m-%d %H:%M")
        except ValueError:
            continue
    problems.append(f"{where}: deadline_resolved '{v}' not understood, write it as YYYY-MM-DD HH:MM")
    return v


def main() -> None:
    ap = argparse.ArgumentParser(description="Sheet (CSV) -> labels (JSONL)")
    ap.add_argument("--name", required=True)
    ap.add_argument("--shared", action="store_true")
    args = ap.parse_args()
    name = args.name.lower()
    sheet = ANN_DIR / (f"sheet_shared_{name}.csv" if args.shared else f"sheet_{name}.csv")
    out = ANN_DIR / (f"labels_shared_{name}.jsonl" if args.shared else f"labels_{name}.jsonl")
    if not sheet.exists():
        sys.exit(f"{sheet} not found.")

    senders = {}
    for p in INPUT_DIR.glob("inputs_*.jsonl"):
        for line in p.read_text(encoding="utf-8").splitlines():
            if line.strip():
                e = json.loads(line)
                senders[e["email_id"]] = e.get("sender")

    emails, problems, unlabelled = OrderedDict(), [], []
    for n, row in enumerate(read_csv(sheet), start=2):  # row 1 = header
        eid = val(row, "email_id")
        if not eid:
            continue
        where = f"row {n} ({eid})"
        if eid not in emails:
            cat = val(row, "category")
            if not cat:
                unlabelled.append(eid)
                emails[eid] = None
                continue
            emails[eid] = {
                "email_id": eid,
                "category": cat.lower().strip(),
                "sub_group": val(row, "sub_group"),
                "sender": senders.get(eid) or val(row, "from") or "",
                "course": {"code": val(row, "course_code"), "name": val(row, "course_name")},
                "items": [],
                "urgency": None,  # = most urgent item, filled in below
            }
        if emails[eid] is None:
            continue
        item = {f: val(row, f) for f in ITEM_FIELDS}
        # per item (each row): its own category, course and urgency
        item_cat = (val(row, "item_category") or "").lower() or None
        if item_cat is None and emails[eid]["category"] not in DIGEST_CATEGORIES:
            item_cat = emails[eid]["category"]  # one-message email: item has the same category as the email
        item["category"] = item_cat
        item["course"] = {"code": val(row, "course_code"), "name": val(row, "course_name")}
        item["urgency"] = (val(row, "urgency") or "").lower() or None
        item["deadline_resolved"] = norm_date(item["deadline_resolved"], problems, where)
        if any(v for k, v in item.items() if k not in ("category", "course")) or any(item["course"].values()):
            emails[eid]["items"].append(item)

    labelled = [e for e in emails.values() if e is not None]
    for e in labelled:  # email course = the course of its items if they all share one, else empty
        courses = {json.dumps(it["course"], sort_keys=True) for it in e["items"] if any(it["course"].values())}
        if len(courses) == 1:
            e["course"] = json.loads(courses.pop())
        elif len(courses) > 1:
            e["course"] = {"code": None, "name": None}  # items from several courses
    for e in labelled:  # email urgency = the most urgent of its items
        urgs = [it["urgency"] for it in e["items"]]
        known = [u for u in urgs if u in URGENCY_ORDER]
        e["urgency"] = min(known, key=URGENCY_ORDER.index) if known else (urgs[0] if urgs else None)
    with open(out, "w", encoding="utf-8") as f:
        for e in labelled:
            f.write(json.dumps(e, ensure_ascii=False) + "\n")
    print(f"{len(labelled)} labelled email(s) -> {out}")
    if unlabelled:
        print(f"{len(unlabelled)} email(s) without a category yet (left out): {', '.join(unlabelled[:8])}"
              + (" ..." if len(unlabelled) > 8 else ""))
    for p in problems:
        print("  ERROR  ", p)

    # run the standard checks on the result
    checker = Path(__file__).resolve().parent / "validate_labels.py"
    sys.exit(subprocess.run([sys.executable, str(checker), str(out)]).returncode or (1 if problems else 0))


if __name__ == "__main__":
    main()
