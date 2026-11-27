"""Shared helpers for approaches A (rules) and B (TF-IDF + logistic regression).

Both approaches write predictions in exactly the same JSON format as our labels
(one line per email, same email_id), so data/splits/evaluate.py can score them.
"""
from __future__ import annotations

import json
import re
from datetime import datetime
from pathlib import Path

URGENCY_ORDER = ["high", "medium", "low", "neutral", None]  # most urgent first
COURSE_RE = re.compile(r"\b([A-Z]{2,4})\s?(\d{4}[A-Z]?)\b")
# Canvas subjects end with ": <CODE> <course name>", e.g. "Homework 2: GE2340 AI:Past,Present,&Future"
CANVAS_SUFFIX_RE = re.compile(r":\s*([A-Z]{2,4}\s?\d{4}[A-Z]?)\s+(.+)$")


def read_jsonl(path) -> list[dict]:
    return [json.loads(l) for l in Path(path).read_text(encoding="utf-8").splitlines() if l.strip()]


def write_jsonl(path, records) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def email_text(e: dict) -> str:
    """Subject + body + text read from pictures (the same text a human annotator saw)."""
    parts = [e.get("subject") or "", e.get("clean_body") or "", e.get("image_text") or ""]
    return "\n".join(p for p in parts if p)


def course_of(subject: str, body: str = "") -> dict:
    subject = subject or ""
    m = CANVAS_SUFFIX_RE.search(subject)
    if m:
        return {"code": m.group(1).replace(" ", ""), "name": m.group(2).strip()}
    m = COURSE_RE.search(subject) or COURSE_RE.search((body or "")[:1500])
    if m:
        return {"code": m.group(1) + m.group(2), "name": None}
    return {"code": None, "name": None}


def clean_title(subject: str) -> str:
    s = re.sub(r"^\s*((re|fw|fwd)\s*:\s*|\[ext\]\s*)+", "", subject or "", flags=re.I)
    s = CANVAS_SUFFIX_RE.sub("", s).strip()
    return s or (subject or "(no subject)").strip() or "(no subject)"


def urgency_for(deadline: str | None, sent: str | None, action: bool) -> str | None:
    """Team rule: day 0 = the day the email was sent. 0-2 days high, 3-5 medium, 6+ low;
    action without deadline = neutral; no action = null."""
    if not action:
        return None
    if not deadline or not sent:
        return "neutral"
    try:
        d = datetime.strptime(deadline[:10], "%Y-%m-%d").date()
        s = datetime.strptime(sent[:10], "%Y-%m-%d").date()
    except ValueError:
        return "neutral"
    days = (d - s).days
    if days <= 2:
        return "high"
    if days <= 5:
        return "medium"
    return "low"


def make_item(title, summary=None, action=None, deadline_text=None, deadline=None, evidence=None,
              link=None, category=None, course=None, urgency=None) -> dict:
    return {"title": (title or "(no title)")[:200], "summary": summary, "action_required": action,
            "deadline_text": deadline_text, "deadline_resolved": deadline,
            "evidence": evidence if deadline else (evidence or None), "link": link,
            "category": category, "course": course or {"code": None, "name": None}, "urgency": urgency}


def make_record(e: dict, category: str, items: list[dict], latency_s: float | None = None) -> dict:
    """Email-level fields follow the same rules as sheet_to_labels.py:
    urgency = most urgent item; course = the course shared by all items, else empty."""
    urgs = [it["urgency"] for it in items]
    urgency = min(urgs, key=URGENCY_ORDER.index) if urgs else None
    courses = {json.dumps(it["course"], sort_keys=True) for it in items if any(it["course"].values())}
    course = json.loads(courses.pop()) if len(courses) == 1 else {"code": None, "name": None}
    rec = {"email_id": e["email_id"], "category": category, "sub_group": None,
           "sender": e.get("sender") or "", "course": course, "items": items, "urgency": urgency}
    if latency_s is not None:
        rec["latency_s"] = round(latency_s, 6)
    return rec
