"""Rule-based date extraction and resolution (used for the label-sheet drafts and approach A,
and handy as a pre-fill for annotators).

Finds date expressions in an email, resolves them to ISO dates relative to the
message date and the academic calendar, and keeps the sentence they came from
as evidence. Expressions it cannot resolve get resolved = None (flagged, not guessed).
"""
from __future__ import annotations

import json
import re
from datetime import date, datetime, timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CAL_PATH = ROOT / "config" / "academic_calendar.json"

MONTHS = {m: i for i, m in enumerate(
    ["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"], start=1)}
WEEKDAYS = ["monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday"]

MON = r"(?:jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|june?|july?|aug(?:ust)?|sep(?:t(?:ember)?)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)\.?"
WD = r"(?:mon|tue|wed|thu|fri|sat|sun)(?:day|sday|nesday|rsday|urday)?"
TIME = r"(?:\s*(?:,|at|by|before)?\s*(?P<time>\d{1,2}(?::\d{2})?\s*(?:am|pm)|\d{1,2}:\d{2}))?"

PATTERNS = [
    # week-based: "end of week 8", "week 7 monday", "monday of week 7", "week 9"
    ("week", re.compile(rf"\b(?P<end>end of\s+)?(?:the\s+)?week\s*(?P<wk>\d{{1,2}})(?:\s*\(?\s*(?P<wd>{WD})\)?)?{TIME}", re.I)),
    ("week", re.compile(rf"\b(?P<wd>{WD})\s+(?:of\s+)?week\s*(?P<wk>\d{{1,2}}){TIME}", re.I)),
    # ISO 2026-10-19
    ("iso", re.compile(rf"\b(?P<y>20\d\d)-(?P<m>\d{{1,2}})-(?P<d>\d{{1,2}}){TIME}")),
    # 19 Oct (2026)
    ("dmy_text", re.compile(rf"\b(?P<d>\d{{1,2}})(?:st|nd|rd|th)?\s+(?P<mon>{MON})(?:\s+(?P<y>20\d\d))?{TIME}", re.I)),
    # Oct 19(, 2026)
    ("mdy_text", re.compile(rf"\b(?P<mon>{MON})\s+(?P<d>\d{{1,2}})(?:st|nd|rd|th)?(?:,?\s+(?P<y>20\d\d))?{TIME}", re.I)),
    # 19/10(/2026) - day first, as used in Hong Kong
    ("dmy_num", re.compile(rf"\b(?P<d>\d{{1,2}})[/.](?P<m>\d{{1,2}})(?:[/.](?P<y>(?:20)?\d\d))?\b{TIME}")),
    # relative words
    ("rel", re.compile(rf"\b(?P<rel>today|tonight|tomorrow|day after tomorrow)\b{TIME}", re.I)),
    ("wd_rel", re.compile(rf"\b(?P<mod>next|this|coming|on|by|before|until)\s+(?P<wd>{WD})\b{TIME}", re.I)),
]


def load_calendar(path: str | Path = CAL_PATH) -> dict:
    with open(path, encoding="utf-8") as f:
        cal = json.load(f)
    cal["week1_monday_date"] = date.fromisoformat(cal["week1_monday"])
    return cal


def _wd_index(token: str | None) -> int | None:
    if not token:
        return None
    t = token.lower()[:3]
    for i, w in enumerate(WEEKDAYS):
        if w.startswith(t):
            return i
    return None


def _parse_time(t: str | None) -> str | None:
    if not t:
        return None
    t = t.strip().lower().replace(" ", "")
    m = re.match(r"(\d{1,2})(?::(\d{2}))?(am|pm)?$", t)
    if not m:
        return None
    h, mi, ap = int(m.group(1)), int(m.group(2) or 0), m.group(3)
    if ap == "pm" and h < 12:
        h += 12
    if ap == "am" and h == 12:
        h = 0
    if h > 23 or mi > 59:
        return None
    return f"{h:02d}:{mi:02d}"


def _infer_year(month: int, day: int, ref: date) -> date | None:
    """Pick the year that puts the date closest to (and preferably after) the message date."""
    for y in (ref.year, ref.year + 1, ref.year - 1):
        try:
            cand = date(y, month, day)
        except ValueError:
            return None
        if cand >= ref - timedelta(days=60):
            return cand
    return None


def _sentence_around(text: str, start: int, end: int) -> str:
    left = max(text.rfind(".", 0, start), text.rfind("\n", 0, start), text.rfind("!", 0, start), text.rfind("?", 0, start))
    rights = [i for i in (text.find(".", end), text.find("\n", end), text.find("!", end), text.find("?", end)) if i != -1]
    right = min(rights) if rights else len(text)
    return text[left + 1:right + 1].strip()


def _resolve(kind: str, g: dict, ref: date, cal: dict) -> date | None:
    try:
        if kind == "week":
            wk = int(g["wk"])
            if not 1 <= wk <= cal.get("num_weeks", 13) + 2:
                return None
            monday = cal["week1_monday_date"] + timedelta(weeks=wk - 1)
            wd = _wd_index(g.get("wd"))
            if wd is not None:
                return monday + timedelta(days=wd)
            if g.get("end"):
                return monday + timedelta(days=WEEKDAYS.index(cal.get("end_of_week_day", "friday")))
            return monday  # plain "week 9": start of the week
        if kind == "iso":
            return date(int(g["y"]), int(g["m"]), int(g["d"]))
        if kind in ("dmy_text", "mdy_text"):
            month = MONTHS[g["mon"].lower()[:3]]
            if g.get("y"):
                return date(int(g["y"]), month, int(g["d"]))
            return _infer_year(month, int(g["d"]), ref)
        if kind == "dmy_num":
            d, m = int(g["d"]), int(g["m"])
            if not (1 <= m <= 12 and 1 <= d <= 31):
                return None
            if g.get("y"):
                y = int(g["y"]); y = y + 2000 if y < 100 else y
                return date(y, m, d)
            return _infer_year(m, d, ref)
        if kind == "rel":
            r = g["rel"].lower()
            return ref + timedelta(days={"today": 0, "tonight": 0, "tomorrow": 1, "day after tomorrow": 2}[r])
        if kind == "wd_rel":
            wd = _wd_index(g["wd"])
            ahead = (wd - ref.weekday()) % 7
            if g["mod"].lower() == "next":
                ahead = ahead + 7 if ahead == 0 else ahead
                if ahead < 7 and ref.weekday() <= wd:
                    pass  # "next Friday" said on Monday: ambiguous; we take the coming one
            elif ahead == 0 and g["mod"].lower() in ("by", "before", "until"):
                ahead = 7
            return ref + timedelta(days=ahead)
    except (ValueError, KeyError):
        return None
    return None


def extract_dates(text: str, message_date: str | date | None, cal: dict | None = None) -> list[dict]:
    """Return [{"text", "resolved", "evidence"}] for every date expression found."""
    cal = cal or load_calendar()
    if isinstance(message_date, str) and message_date:
        ref = datetime.fromisoformat(message_date[:19]).date()
    elif isinstance(message_date, date):
        ref = message_date
    else:
        ref = date.today()

    found, taken = [], []
    for kind, pat in PATTERNS:
        for m in pat.finditer(text):
            s, e = m.span()
            if any(s < te and e > ts for ts, te in taken):
                continue  # overlaps an earlier, more specific match
            g = m.groupdict()
            if kind == "dmy_num" and re.match(r"\d{1,2}[.]\d{1,2}$", m.group(0)) and not g.get("y"):
                continue  # skip things like "2.5" that are probably numbers
            resolved = _resolve(kind, g, ref, cal)
            t = _parse_time(g.get("time"))
            iso = None
            if resolved:
                iso = resolved.isoformat() + (f"T{t}" if t else "")
            taken.append((s, e))
            found.append({"text": m.group(0).strip(" ,"), "resolved": iso,
                          "evidence": _sentence_around(text, s, e), "_pos": s, "_end": e, "_kind": kind})
    found.sort(key=lambda d: d["_pos"])
    # "by Monday 19 Oct": drop the weekday match when an explicit date follows directly
    keep = []
    for i, d in enumerate(found):
        nxt = found[i + 1] if i + 1 < len(found) else None
        if d["_kind"] == "wd_rel" and nxt and 0 <= nxt["_pos"] - d["_end"] <= 2:
            continue
        keep.append(d)
    for d in keep:
        for k in ("_pos", "_end", "_kind"):
            d.pop(k)
    return keep


if __name__ == "__main__":
    demo = ("Reminder: submit Phase 1 by Monday 19 Oct at 11:59pm. The midterm is on Week 7 Monday. "
            "Final report due end of week 13. Reply by tomorrow please. Event on 24/10.")
    for d in extract_dates(demo, "2026-10-12T09:00:00"):
        print(d)
