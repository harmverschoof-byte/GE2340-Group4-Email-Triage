"""Approach A: hand-written rules + rule-based date parsing (no training, no model).

Usage (from the repository root):
    python src/approach_a_rules.py --inputs data/eval/val_inputs.jsonl --out results/preds_rules.jsonl
    python src/approach_a_rules.py --inputs data/robustness/robustness_inputs.jsonl --out results/preds_rules_robust.jsonl

How it works
1. Category: keyword/sender rules applied in the order of our priority rule
   (digest/report -> grade -> mandatory action -> personal -> course announcement -> other).
2. Items:
   - CAP posting digest: one item per section (Administration, Student Connect, ...),
     plus an extra item for a posting that asks for a mandatory action with a date (rule E).
   - Canvas weekly report: one item per notification block.
   - Every other email: one item (title = subject).
3. Deadline: src/dates.py finds and resolves date expressions ("tonight", "Friday", "week 8",
   "28 Sep"). A date only counts as a deadline when its sentence contains a deadline word
   (due, deadline, submit, by, before, ...) and it is not before the day the email was sent.
4. Urgency: the team rule (0-2 days high, 3-5 medium, 6+ low, action without date neutral, no action null).
The rules were written by looking at the TRAIN split only; val is used to report the score.
"""
from __future__ import annotations

import argparse
import re
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from dates import extract_dates, load_calendar  # noqa: E402
from predict_utils import (clean_title, course_of, email_text, make_item, make_record,  # noqa: E402
                           read_jsonl, urgency_for, write_jsonl)

I = re.I
DIGEST_SUBJ = re.compile(r"\[CAP\]\s*Posting digest|Announcement Portal", I)
REPORT_SUBJ = re.compile(r"^\s*Recent Canvas Notifications", I)
GRADE_SUBJ = re.compile(r"assignment graded|grade[sd]? (released|posted|available)|submission posted|"
                        r"\bresults?\b|\bfeedback\b|\bscore[sd]?\b|marks? (released|available)", I)
ACTION = re.compile(r"\b(must|compulsory|mandatory|required to|is required|are required|due|deadline|"
                    r"submit|submission|mid-?term|exam(ination)?|quiz|settle|"
                    r"please (complete|submit|settle|pay|register|reply|confirm|check|set up|sign|return|fill))\b", I)
REMINDER = re.compile(r"\breminder\b", I)
VOLUNTARY = re.compile(r"\b(optional|voluntary|welcome to (join|attend)|you are (cordially )?invited|invitation|"
                       r"call for|register now|sign up now|free (admission|registration)|join us|enrol(l)? now)\b", I)
DEADLINE_CUE = re.compile(r"\b(due|deadline|submit|submission|by|before|no later than|until|closes?|"
                          r"exam|test|quiz|mid-?term|settle|complete)\b", I)
SYSTEM_SENDER = re.compile(r"noreply|no-reply|no\.reply|notifications@|portal|mailer|system|qualtrics", I)
REPLY_SUBJ = re.compile(r"^\s*(re|aw)\s*:", I)
CANVAS_SENDER = re.compile(r"instructure\.com", I)
COURSE_SUBJ = re.compile(r":\s*[A-Z]{2,4}\s?\d{4}[A-Z]?\s+\S")  # "...: GE2340 AI:Past..."
POSTING = re.compile(r"^\[(?P<unit>[^\]]{1,20})\]\s*(?P<title>.+?)\s*\(Posted:[^)]*\)\s*$")
URL = re.compile(r"https?://\S+")
CAL = load_calendar()


def find_deadline(text: str, sent: str | None):
    """First date in a sentence with a deadline word, on/after the sending day -> (text, 'YYYY-MM-DD HH:MM', evidence)."""
    sent_day = sent[:10] if sent else None
    for d in extract_dates(text, sent or None, CAL):
        if not d["resolved"] or not DEADLINE_CUE.search(d["evidence"] or ""):
            continue
        day = d["resolved"][:10]
        if sent_day and day < sent_day:
            continue
        hhmm = d["resolved"][11:16] if "T" in d["resolved"] else "23:59"
        return d["text"], f"{day} {hhmm}", (d["evidence"] or d["text"]).strip()[:300]
    return None, None, None


def is_action(text: str) -> bool:
    strong = ACTION.search(text)
    if strong:
        return True
    return bool(REMINDER.search(text)) and not VOLUNTARY.search(text)


def classify(e: dict) -> str:
    subj, sender = e.get("subject") or "", e.get("sender") or ""
    body = (e.get("clean_body") or "")[:3000]
    if DIGEST_SUBJ.search(subj) or DIGEST_SUBJ.search(sender):
        return "posting_digest"
    if REPORT_SUBJ.search(subj):
        return "canvas_report"
    if GRADE_SUBJ.search(subj):
        return "grade_feedback"
    head = subj + "\n" + body[:1500]
    if is_action(head) and not (VOLUNTARY.search(head) and not ACTION.search(subj)):
        return "action_deadline"
    if (REPLY_SUBJ.search(subj) or not sender.strip()) and not SYSTEM_SENDER.search(sender):
        return "personal_email"
    if CANVAS_SENDER.search(sender) or COURSE_SUBJ.search(subj):
        return "canvas_announcement"
    return "other"


def first_sentence(text: str) -> str | None:
    text = URL.sub("", text or "")
    for line in text.splitlines():
        line = line.strip()
        if len(line) > 25 and not re.match(r"^(dear|hi|hello)\b", line, I):
            return re.split(r"(?<=[.!?])\s", line)[0][:250]
    return None


def single_item(e: dict, category: str) -> dict:
    text = email_text(e)
    action = category == "action_deadline"
    dl_text, dl, ev = find_deadline(text, e.get("date")) if action else (None, None, None)
    link = (URL.search(e.get("clean_body") or "") or [None])[0]
    return make_item(clean_title(e.get("subject")), first_sentence(e.get("clean_body")),
                     action=("Act on: " + clean_title(e.get("subject"))) if action else None,
                     deadline_text=dl_text, deadline=dl, evidence=ev, link=link, category=category,
                     course=course_of(e.get("subject"), e.get("clean_body")),
                     urgency=urgency_for(dl, e.get("date"), action))


def digest_items(e: dict) -> list[dict]:
    lines = [l.strip() for l in (e.get("clean_body") or "").splitlines()]
    sections, current = {}, None
    for i, line in enumerate(lines):
        if not line:
            continue
        m = POSTING.match(line)
        if m:
            sections.setdefault(current or "Postings", []).append((m.group("title"), line, lines[i + 1] if i + 1 < len(lines) else ""))
            continue
        nxt = next((l for l in lines[i + 1:] if l), "")
        if len(line) < 60 and (POSTING.match(nxt) or nxt.lower().startswith("no new posting")):
            current = line
    items = []
    for sec, posts in sections.items():
        items.append(make_item(f"{sec} updates", "; ".join(t for t, _, _ in posts[:4])[:300], category="other"))
        for title, line, nxt in posts:  # rule E: a mandatory action with a date gets its own item
            chunk = title + ". " + nxt
            if ACTION.search(title) and not VOLUNTARY.search(chunk):
                dl_text, dl, ev = find_deadline(re.sub(r"\(Posted:[^)]*\)", "", line) + "\n" + nxt, e.get("date"))
                if dl:
                    items.append(make_item(title, None, action=title, deadline_text=dl_text, deadline=dl,
                                           evidence=ev, category="action_deadline",
                                           urgency=urgency_for(dl, e.get("date"), True)))
    return items or [make_item(clean_title(e.get("subject")), category="other")]


def report_items(e: dict) -> list[dict]:
    body = (e.get("clean_body") or "").split("You can change your notification settings")[0]
    items = []
    for block in re.split(r"\n-{5,}\n", body):
        lines = [l.strip() for l in block.splitlines() if l.strip()]
        if not lines or lines[0].lower().startswith("you're signed up"):
            continue
        head = lines[0]
        title, _, course_part = head.rpartition(", ") if ", " in head else (head, "", "")
        course = course_of(course_part, "")
        if course_part and course["code"] and not course["name"]:
            rest = course_part.replace(course["code"], "", 1).strip() or None
            m = re.match(r"([A-Z]{2,4}\s?\d{4}[A-Z]?)\s+(.*)", course_part)
            course = {"code": course["code"], "name": (m.group(2) if m else rest)}
        due = next((l for l in lines if l.lower().startswith("due:")), None)
        link = next((l for l in lines if l.startswith("http")), None)
        dl_text = dl = ev = None
        if due:
            dl_text, dl, ev = find_deadline(due, e.get("date"))
            if not dl:  # "due: Sep 3 at 2pm" in the past is still the deadline
                for d in extract_dates(due, e.get("date"), CAL):
                    if d["resolved"]:
                        hhmm = d["resolved"][11:16] if "T" in d["resolved"] else "23:59"
                        dl_text, dl, ev = d["text"], f"{d['resolved'][:10]} {hhmm}", due
                        break
        if re.search(r"graded|submission|grade", head, I):
            cat, action = "grade_feedback", False
        elif due or re.search(r"assignment (created|due)", head, I):
            cat, action = "action_deadline", True
        elif re.search(r"announcement", head, I):
            cat, action = "canvas_announcement", False
        else:
            cat, action = "other", False
        items.append(make_item((title or head)[:200], None, action=(title or head) if action else None,
                               deadline_text=dl_text, deadline=dl, evidence=ev, link=link, category=cat,
                               course=course, urgency=urgency_for(dl, e.get("date"), action)))
    return items or [make_item(clean_title(e.get("subject")), category="canvas_report")]


def predict(e: dict) -> dict:
    t0 = time.perf_counter()
    cat = classify(e)
    if cat == "posting_digest":
        items = digest_items(e)
    elif cat == "canvas_report":
        items = report_items(e)
    else:
        items = [single_item(e, cat)]
    return make_record(e, cat, items, time.perf_counter() - t0)


def main() -> None:
    ap = argparse.ArgumentParser(description="Approach A: rules + date parsing")
    ap.add_argument("--inputs", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    emails = read_jsonl(args.inputs)
    preds = [predict(e) for e in emails]
    write_jsonl(args.out, preds)
    lat = sum(p["latency_s"] for p in preds) / len(preds)
    print(f"{len(preds)} predictions -> {args.out}  (mean {lat * 1000:.2f} ms per email, no training, no model file)")


if __name__ == "__main__":
    main()
