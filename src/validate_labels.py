"""Check annotation files before pushing them to GitHub.

Usage (from the repository root):
    python src/validate_labels.py                                  # checks every data/annotations/labels_*.jsonl
    python src/validate_labels.py data/annotations/labels_harm.jsonl

For each line it checks: valid JSON on ONE line, all schema fields present, allowed category and
urgency values, date format "YYYY-MM-DD HH:MM", evidence given for every deadline, duplicate
email_ids, and (if data/raw_parsed_inputs/inputs_<name>.jsonl exists) that every email_id
matches an input email. Exit code 1 if there are errors, so it can also run in a GitHub Action.
"""
from __future__ import annotations

import json
import re
import sys
from datetime import date, datetime
from pathlib import Path

CATEGORIES = {"grade_feedback", "action_deadline", "canvas_announcement", "canvas_report",
              "posting_digest", "personal_email", "other"}
URGENCY = {"high", "medium", "low", "neutral", None}
# Urgency rule (README): day 0 = the day the email was sent; deadlines count until the end of a day.
#   high   : deadline by the end of day 2      medium : by the end of day 5      low : later
#   neutral: action needed but no deadline      null   : no action needed
TOP_FIELDS = ["email_id", "category", "sub_group", "sender", "course", "items", "urgency"]
ITEM_FIELDS = ["title", "summary", "action_required", "deadline_text", "deadline_resolved", "evidence", "link",
               "urgency", "category", "course"]
DIGEST_CATEGORIES = {"posting_digest", "canvas_report"}
URGENCY_ORDER = ["high", "medium", "low", "neutral", None]  # most urgent first
DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2} \d{2}:\d{2}$")
DATE_ONLY_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")


def expected_urgency(items: list, sent: date) -> str | None:
    """Urgency from the earliest deadline on or after the day the email was sent (None if no deadline)."""
    days = []
    for it in items:
        dr = it.get("deadline_resolved") if isinstance(it, dict) else None
        if dr and (DATE_RE.match(str(dr)) or DATE_ONLY_RE.match(str(dr))):
            d = datetime.strptime(str(dr)[:10], "%Y-%m-%d").date()
            if d >= sent:
                days.append((d - sent).days)
    if not days:
        return None
    first = min(days)
    return "high" if first <= 2 else "medium" if first <= 5 else "low"


def check_file(path: Path) -> tuple[int, int]:
    errors, warnings = [], []
    name = path.stem.replace("labels_", "")
    shared = name.startswith("shared_")
    in_dir = Path("data/raw_parsed_inputs")
    # own labels are checked against your own inputs file; shared labels against everyone's
    sources = sorted(in_dir.glob("inputs_*.jsonl")) if shared else [in_dir / f"inputs_{name}.jsonl"]
    sources = [p for p in sources if p.exists()]
    inputs_path = in_dir / ("inputs_*.jsonl" if shared else f"inputs_{name}.jsonl")
    input_ids = None
    sent_dates = {}  # email_id -> date the email was sent (for the urgency check)
    if sources:
        input_ids = set()
        for src in sources:
            for line in src.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    try:
                        e = json.loads(line)
                        input_ids.add(e["email_id"])
                        if e.get("date"):
                            sent_dates[e["email_id"]] = datetime.strptime(e["date"][:10], "%Y-%m-%d").date()
                    except Exception:
                        pass
    ids_file = Path("data/annotations/shared_ids.txt")
    if input_ids is not None and ids_file.exists():
        wanted = {l.strip() for l in ids_file.read_text(encoding="utf-8").splitlines() if l.strip()}
        if wanted:  # shared labels: only the shared ids; own labels: everything except the shared ids
            input_ids = (wanted & input_ids) if shared else (input_ids - wanted)

    seen = {}
    labelled = 0
    for n, line in enumerate(path.read_text(encoding="utf-8-sig").splitlines(), start=1):
        if not line.strip():
            continue
        def err(msg): errors.append(f"line {n}: {msg}")
        def warn(msg): warnings.append(f"line {n}: {msg}")
        try:
            obj = json.loads(line)
        except json.JSONDecodeError as e:
            err(f"not valid JSON ({e.msg} at character {e.colno}). Common causes: missing comma or quote, "
                f"line break inside the object, or ' instead of \"")
            continue
        if not isinstance(obj, dict):
            err("line is not a JSON object {...}")
            continue
        labelled += 1

        for f in TOP_FIELDS:
            if f not in obj:
                err(f'missing field "{f}"')
        for f in obj:
            if f not in TOP_FIELDS and f != "latency_s":  # latency_s: optional, in prediction files
                warn(f'unknown field "{f}" (typo?)')

        eid = obj.get("email_id")
        if not eid:
            warn("email_id is empty (fill it in before merging)")
        else:
            if eid in seen:
                err(f'email_id "{eid}" also used on line {seen[eid]}')
            seen[eid] = n
            if input_ids is not None and eid not in input_ids:
                err(f'email_id "{eid}" does not exist in {inputs_path}')

        if obj.get("category") not in CATEGORIES:
            err(f'category "{obj.get("category")}" is not one of: {", ".join(sorted(CATEGORIES))}')
        if obj.get("urgency", "missing") not in URGENCY:
            err(f'urgency "{obj.get("urgency")}" must be one of "high", "medium", "low", "neutral" or null')

        course = obj.get("course")
        if not isinstance(course, dict) or set(course) != {"code", "name"}:
            err('course must look like {"code": ... , "name": ...} (values may be null)')

        items = obj.get("items")
        if isinstance(items, list) and items and all(isinstance(it, dict) for it in items):
            item_urg = [it.get("urgency") for it in items]
            if all(u in URGENCY for u in item_urg):
                most = min(item_urg, key=URGENCY_ORDER.index)
                if obj.get("urgency") != most:
                    err(f'email urgency "{obj.get("urgency")}" must be the most urgent item urgency ("{most}")')
            if eid in sent_dates:
                for i, it in enumerate(items, start=1):
                    expected, got = expected_urgency([it], sent_dates[eid]), it.get("urgency")
                    if expected and got != expected:
                        warn(f'item {i}: urgency "{got}" but its deadline gives "{expected}" (check the rule)')
                    if expected is None and got in {"high", "medium", "low"}:
                        warn(f'item {i}: urgency "{got}" but no upcoming deadline (no deadline + action = "neutral")')
        if not isinstance(items, list):
            err("items must be a list [ {...} ] (use [] only for category other)")
            continue
        if not items and obj.get("category") != "other":
            err("items is empty; only category other may have no items")
        for i, item in enumerate(items, start=1):
            if not isinstance(item, dict):
                err(f"item {i} is not an object {{...}}")
                continue
            for f in ITEM_FIELDS:
                if f not in item:
                    err(f'item {i}: missing field "{f}"')
            ic = item.get("category")
            if ic is not None and ic not in CATEGORIES:
                err(f'item {i}: category "{ic}" is not one of: {", ".join(sorted(CATEGORIES))}')
            if ic is None and obj.get("category") in DIGEST_CATEGORIES:
                warn(f"item {i}: no item_category (what kind of message is this item inside the digest?)")
            ic_course = item.get("course")
            if not isinstance(ic_course, dict) or set(ic_course) != {"code", "name"}:
                err(f'item {i}: course must look like {{"code": ..., "name": ...}} (values may be null)')
            if item.get("urgency", "missing") not in URGENCY:
                err(f'item {i}: urgency "{item.get("urgency")}" must be one of "high", "medium", "low", "neutral" or null')
            if not item.get("title"):
                err(f"item {i}: title may not be empty (summary may be empty if the title says it all)")
            dr = item.get("deadline_resolved")
            if dr is not None:
                if DATE_ONLY_RE.match(str(dr)):
                    warn(f'item {i}: deadline_resolved "{dr}" has no time; use "YYYY-MM-DD HH:MM" (e.g. 23:59) if a time is known')
                elif not DATE_RE.match(str(dr)):
                    err(f'item {i}: deadline_resolved "{dr}" must be "YYYY-MM-DD HH:MM" or null')
                if not item.get("evidence"):
                    err(f"item {i}: a deadline needs an evidence sentence copied from the email")
                if not item.get("deadline_text"):
                    warn(f"item {i}: deadline_resolved is filled but deadline_text is empty")
            elif item.get("deadline_text"):
                warn(f'item {i}: deadline_text "{item["deadline_text"]}" but deadline_resolved is null (fine only if it cannot be resolved)')

    print(f"\n=== {path} : {labelled} labelled email(s) ===")
    for e in errors:
        print("  ERROR  ", e)
    for w in warnings:
        print("  warning", w)
    if input_ids is not None:
        missing = len(input_ids - set(seen))
        print(f"  progress: {len(input_ids) - missing} of {len(input_ids)} input emails labelled")
    if not errors:
        print("  OK – no errors" + (f" ({len(warnings)} warning(s))" if warnings else ""))
    return len(errors), len(warnings)


def main() -> None:
    paths = [Path(p) for p in sys.argv[1:]] or sorted(Path("data/annotations").glob("labels_*.jsonl"))
    if not paths:
        sys.exit("No label files found in data/annotations/")
    total_errors = sum(check_file(p)[0] for p in paths)
    sys.exit(1 if total_errors else 0)


if __name__ == "__main__":
    main()
