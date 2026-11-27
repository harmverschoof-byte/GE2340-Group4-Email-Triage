"""Make an EMPTY labelling spreadsheet (CSV) from the parser output.

Usage (from the repository root):
    python src/make_label_sheet.py --name harm            # your own emails
    python src/make_label_sheet.py --name harm --shared   # the 30 shared emails (everyone labels these)

Reads   : data/raw_parsed_inputs/inputs_<name>.jsonl        (own emails)
          data/raw_parsed_inputs/inputs_*.jsonl             (shared emails, from everyone)
          data/annotations/shared_ids.txt                   (one email_id per line, the 30 shared emails)
Writes  : data/annotations/sheet_<name>.csv  or  sheet_shared_<name>.csv

Columns A-F show the email; columns G onwards are filled in BY HAND. They start empty on purpose:
pre-filled guesses would make our labels look like the rule-based approach A and bias the training
data. Only course_code is suggested (a plain code like GE2340 found in the subject/text) - check it.
One row = one item. A digest with several messages gets extra rows with the same email_id and
item_no 2, 3, ...  Emails whose pictures could not be read (image_unreadable) are left out.
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from pathlib import Path

INPUT_DIR = Path("data/raw_parsed_inputs")
ANN_DIR = Path("data/annotations")
SHARED_FILE = ANN_DIR / "shared_ids.txt"

COLUMNS = ["email_id", "item_no", "subject", "from", "date", "email_text",
           "category", "sub_group",                                   # per EMAIL (first row only)
           "item_category", "course_code", "course_name", "urgency",  # per ITEM (every row)
           "title", "summary", "action_required", "deadline_text", "deadline_resolved", "evidence", "link"]
MAX_TEXT = 32000  # characters shown in the sheet (Excel allows 32,767 per cell, Google Sheets 50,000)
COURSE_RE = re.compile(r"\b([A-Z]{2,4})\s?(\d{4}[A-Z]?)\b")


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def email_text(e: dict) -> str:
    text = (e.get("clean_body") or "")[:MAX_TEXT]
    if e.get("attachments"):  # only the names; the content of attachments is not read
        text += "\n\n[ATTACHMENTS: " + ", ".join(e["attachments"]) + "]"
    return text


def main() -> None:
    ap = argparse.ArgumentParser(description="Make an empty labelling sheet (CSV)")
    ap.add_argument("--name", required=True)
    ap.add_argument("--shared", action="store_true", help="make the sheet for the shared emails")
    args = ap.parse_args()
    name = args.name.lower()

    shared_ids = []
    if SHARED_FILE.exists():
        shared_ids = [l.strip() for l in SHARED_FILE.read_text(encoding="utf-8").splitlines() if l.strip()]

    if args.shared:
        if not shared_ids:
            sys.exit(f"{SHARED_FILE} is missing or empty: put the 30 shared email_ids in it (one per line).")
        all_emails = {e["email_id"]: e for p in sorted(INPUT_DIR.glob("inputs_*.jsonl")) for e in read_jsonl(p)}
        missing = [i for i in shared_ids if i not in all_emails]
        if missing:
            print(f"WARNING: {len(missing)} shared id(s) not found in {INPUT_DIR}/: {', '.join(missing[:10])}")
        emails = [all_emails[i] for i in shared_ids if i in all_emails]
        out = ANN_DIR / f"sheet_shared_{name}.csv"
    else:
        src = INPUT_DIR / f"inputs_{name}.jsonl"
        if not src.exists():
            sys.exit(f"{src} not found: run the parser first.")
        emails = [e for e in read_jsonl(src) if e["email_id"] not in set(shared_ids)]
        out = ANN_DIR / f"sheet_{name}.csv"

    skipped = [e["email_id"] for e in emails if e.get("image_unreadable")]
    emails = [e for e in emails if not e.get("image_unreadable")]

    ANN_DIR.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8-sig", newline="") as f:  # utf-8-sig: Excel opens it correctly
        w = csv.DictWriter(f, fieldnames=COLUMNS)
        w.writeheader()
        for e in emails:
            row = {c: "" for c in COLUMNS}
            row.update(email_id=e["email_id"], item_no=1, subject=e.get("subject", ""), date=e.get("date") or "",
                       **{"from": e.get("sender", ""), "email_text": email_text(e)})
            m = COURSE_RE.search(e.get("subject", "")) or COURSE_RE.search(e.get("clean_body", ""))
            if m:
                row["course_code"] = m.group(1) + m.group(2)  # suggestion only: check it
            w.writerow(row)

    print(f"{len(emails)} emails -> {out}  (columns G onwards are empty: fill them in yourself)")
    if not args.shared and shared_ids:
        print(f"({len(shared_ids)} shared emails left out: they go in the shared sheet)")
    if skipped:
        print(f"{len(skipped)} email(s) left out because their pictures could not be read: {', '.join(skipped)}")


if __name__ == "__main__":
    main()
