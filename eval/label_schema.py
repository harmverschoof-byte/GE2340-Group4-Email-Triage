"""Shared helpers for the label schema (role 3: evaluation and app).

Only uses the Python standard library, so it runs in Google Colab or on a
locked-down laptop without installing anything.

Schema (one JSON object per line in every labels_*.jsonl / preds_*.jsonl):
{
  "email_id": "string",
  "category": one of CATEGORIES,
  "sub_group": "string or null",
  "sender": "string",
  "course": {"code": "string or null", "name": "string or null"},
  "items": [
    {"title": "string", "summary": "string",
     "action_required": "string or null",
     "deadline_text": "string or null",
     "deadline_resolved": "YYYY-MM-DD HH:MM or null",   (Hong Kong time)
     "evidence": "string or null",
     "link": "string or null"}
  ],
  "urgency": "high" | "medium" | "low" | "neutral" | null   (team rule of 10 Nov, see URGENCY_RULE)
}
"""

import json
import re
from pathlib import Path

CATEGORIES = [
    "grade_feedback",
    "action_deadline",
    "canvas_announcement",
    "canvas_report",
    "posting_digest",
    "personal_email",
    "other",
]
URGENCY = ["high", "medium", "low", "neutral", None]
URGENCY_ORDER = {"high": 0, "medium": 1, "low": 2, "neutral": 3, None: 4}  # for sorting cards
URGENCY_RULE = """Urgency (team rule, counted in days from the day the email was sent):
  high     deadline the same day, +1 or +2 days
  medium   deadline +3 to +5 days (Monday email, Saturday 23:59 deadline = medium)
  low      deadline later than that
  neutral  action required but no deadline
  null     no action required (empty cell in the spreadsheet)"""
DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2} \d{2}:\d{2}$")
DATE_ONLY_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")  # allowed, but validate_labels.py warns
TOP_KEYS = ["email_id", "category", "sub_group", "sender", "course", "items", "urgency"]
ITEM_KEYS = ["title", "summary", "action_required", "deadline_text",
             "deadline_resolved", "evidence", "link"]


def read_jsonl(path):
    """Return (records, errors). Blank lines are skipped; broken lines are reported, not fatal."""
    records, errors = [], []
    with open(path, encoding="utf-8") as fh:
        for n, line in enumerate(fh, 1):
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError as exc:
                errors.append(f"{Path(path).name} line {n}: broken JSON ({exc.msg})")
                continue
            if not isinstance(obj, dict):
                errors.append(f"{Path(path).name} line {n}: not a JSON object")
                continue
            records.append(obj)
    return records, errors


def write_jsonl(path, records):
    with open(path, "w", encoding="utf-8") as fh:
        for rec in records:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")


def by_id(records):
    """Index records by email_id (last one wins if an id is duplicated)."""
    return {r.get("email_id"): r for r in records if r.get("email_id")}


def schema_problems(rec):
    """List what is wrong with one record. Empty list = valid.

    Mirrors the ERROR rules of the team's src/validate_labels.py (Harm), so a record that
    passes here also passes there (warnings such as a date without a time are not errors).
    """
    items_have_urgency = any(isinstance(i, dict) and "urgency" in i for i in rec.get("items") or [])
    probs = [f"missing field {k!r}" for k in TOP_KEYS
             if k not in rec and not (k == "urgency" and items_have_urgency)]
    if not rec.get("email_id"):
        probs.append("missing email_id")
    if rec.get("category") not in CATEGORIES:
        probs.append(f"bad category {rec.get('category')!r}")
    if "urgency" in rec and norm_urgency(rec.get("urgency")) not in URGENCY:
        probs.append(f"bad urgency {rec.get('urgency')!r}")
    course = rec.get("course")
    if not isinstance(course, dict) or set(course) != {"code", "name"}:
        probs.append('course must be {"code": ..., "name": ...}')
    items = rec.get("items")
    if not isinstance(items, list):
        probs.append("items is not a list")
        return probs
    if not items and rec.get("category") != "other":
        probs.append("items is empty; only category other may have no items")
    for i, it in enumerate(items, 1):
        if not isinstance(it, dict):
            probs.append(f"item {i} is not an object")
            continue
        probs += [f"item {i}: missing field {k!r}" for k in ITEM_KEYS if k not in it]
        if not it.get("title"):  # team rule 15 Nov: summary may stay empty when the title says it all
            probs.append(f"item {i}: title may not be empty")
        if "urgency" in it and norm_urgency(it.get("urgency")) not in URGENCY:
            probs.append(f"item {i}: bad urgency {it.get('urgency')!r}")
        icat = it.get("item_category", it.get("category"))
        if icat not in CATEGORIES + [None, ""]:
            probs.append(f"item {i}: bad item category {icat!r}")
        d = it.get("deadline_resolved")
        if d is not None:
            if not (DATE_RE.match(str(d)) or DATE_ONLY_RE.match(str(d))):
                probs.append(f"item {i}: deadline_resolved {d!r} is not 'YYYY-MM-DD HH:MM'")
            if not it.get("evidence"):
                probs.append(f"item {i}: deadline without evidence")
    return probs


def norm_urgency(u):
    """'none' / '' (spreadsheet words) mean JSON null."""
    if isinstance(u, str) and u.strip().lower() in ("none", "null", ""):
        return None
    return u.strip().lower() if isinstance(u, str) else u


def email_urgency(rec):
    """Urgency of the whole email: the top-level field, or (per-item labelling, 11 Nov) the most urgent item."""
    top = norm_urgency(rec.get("urgency"))
    if top is not None:
        return top
    levels = [norm_urgency(i.get("urgency")) for i in rec.get("items") or [] if isinstance(i, dict)]
    levels = [u for u in levels if u in URGENCY_ORDER]
    return min(levels, key=URGENCY_ORDER.get) if levels else None


def item_values(rec, key):
    """Sorted tuple of one item field over all items, e.g. item_category or urgency (for agreement)."""
    def get(i):
        if key == "urgency":
            return norm_urgency(i.get("urgency"))
        if key == "item_category":  # team JSON stores it as items[].category
            return i.get("item_category", i.get("category"))
        return i.get(key)
    vals = [str(get(i)) for i in rec.get("items") or [] if isinstance(i, dict)]
    return tuple(sorted(vals))


def deadlines(rec, date_only=False):
    """Set of resolved deadlines in a record (optionally just the date part)."""
    out = set()
    items = rec.get("items")
    for it in items if isinstance(items, list) else []:
        if isinstance(it, dict) and it.get("deadline_resolved"):
            d = str(it["deadline_resolved"]).strip()
            out.add(d[:10] if date_only else d)
    return out


def norm_text(s):
    return re.sub(r"\s+", " ", str(s or "")).strip().lower()


def input_body(inp):
    """Body of a parsed input email. The team parser (src/parser.py) calls it clean_body."""
    for k in ("clean_body", "body", "text", "content"):
        if inp.get(k):
            return str(inp[k])
    return ""


def input_text(inp):
    """Best-effort full text of a parsed input email (field names may differ per parser version)."""
    parts = [inp.get(k) for k in ("subject", "clean_body", "body", "text", "content") if inp.get(k)]
    return "\n".join(str(p) for p in parts)


def annotator_name(path):
    """labels_jose.jsonl / labels_calib_jose.jsonl -> 'jose'; preds_qwen_prompt.jsonl -> 'qwen_prompt'."""
    stem = Path(path).stem
    for prefix in ("labels_", "preds_", "inputs_"):
        if stem.startswith(prefix):
            stem = stem[len(prefix):]
            break
    for extra in ("shared_", "calib_"):  # labels_shared_harm.jsonl (team convention) -> 'harm'
        if stem.startswith(extra):
            return stem[len(extra):]
    return stem
