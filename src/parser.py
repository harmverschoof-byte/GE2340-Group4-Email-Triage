"""Parse and anonymise raw .eml emails for the Group 4 email-triage project.

Usage (from the repository root):
    python src/parser.py --name harm
    python src/parser.py --name harm --mask-names "Klaudia, Dr Chan"
    python src/parser.py --name harm --ocr easyocr      # also read text inside pictures (posters)

Reads   : every .eml file in data/raw/ (sub-folders included)
Writes  : data/raw_parsed_inputs/inputs_{name}.jsonl  (one JSON object per line)
Fields  : email_id ("<name>_<file name without .eml>", unique across the group), file_name, sender, date ("YYYY-MM-DD HH:MM", Hong Kong time),
          subject, clean_body
Masks   : student names -> [STUDENT_NAME], student IDs -> [STUDENT_ID],
          phone numbers -> [PHONE], student/personal email addresses -> [STUDENT_EMAIL],
          CityU EID / login names ("EID, abcde2") -> [STUDENT_ID],
          IP addresses -> [IP_ADDRESS], sign-in locations ("Location: Munich") -> [LOCATION],
          staff addresses that contain a hidden name (joann.yiu@cityu.edu.hk) -> [STAFF_EMAIL],
          names in the file name / email_id are hidden too,
          personal share/invite links (tokens, your email inside the link) -> [PRIVATE_LINK]
Attach. : only the FILE NAMES of attachments are kept (field "attachments"), never their content.
          Kept   : addresses of CityU staff/offices, Canvas (instructure.com) and noreply/notification senders
--mask-names: full names, comma-separated, without titles ("Cheng Oi Man", not "Miss CHENG Oi Man").
Images  : with --ocr easyocr|tesseract, text found in attached, inline and linked pictures is added to
          clean_body after a "[TEXT FROM IMAGE]" line (and anonymised like the rest). Small pictures
          (logos, icons, tracking pixels) are ignored.
Raw .eml files never leave data/raw/ (keep that folder in .gitignore).
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import re
import sys
from datetime import timedelta, timezone
from email import policy
from email.parser import BytesParser
from email.utils import getaddresses, parsedate_to_datetime
from pathlib import Path

try:
    from bs4 import BeautifulSoup
except ImportError:  # pragma: no cover
    sys.exit("BeautifulSoup is missing: run  pip install beautifulsoup4")

RAW_DIR = Path("data/raw")
OUT_DIR = Path("data/raw_parsed_inputs")
HKT = timezone(timedelta(hours=8))

# Staff / university addresses are kept (useful context); student and personal ones are masked.
KEEP_EMAIL_DOMAINS = ("cityu.edu.hk", "instructure.com")  # university staff/offices + Canvas
SYSTEM_SENDER_RE = re.compile(r"^(no-?reply|do-?not-?reply|notifications?|mailer-daemon|alerts?)\b", re.I)
STUDENT_EMAIL_DOMAINS = ("my.cityu.edu.hk",)

URL_RE = re.compile(r"https?://[^\s<>\"')\]]+")
# links that identify you or give access: personal share links, invites, tokens, your email inside the link
PRIVATE_URL_RE = re.compile(r"(%40|@|token|[?&](key|sig|signature|auth|code|session|e|pwd|password|invite|share)=|"
                            r"sharepoint\.com/:|1drv\.ms|onedrive|docs\.google\.com/.+/d/|drive\.google|"
                            r"/invite|/join/|accept[-_]?invitation|wp-login|reset[-_]?password)", re.I)
EMAIL_RE = re.compile(r"\b[\w.+-]+@([\w-]+\.)+[\w-]{2,}\b")
IP_RE = re.compile(r"\b(?:(?:25[0-5]|2[0-4]\d|1?\d?\d)\.){3}(?:25[0-5]|2[0-4]\d|1?\d?\d)\b"
                   r"|\b(?:[0-9a-fA-F]{1,4}:){3,7}[0-9a-fA-F]{1,4}\b")
LOCATION_RE = re.compile(r"(location\s+based\s+on\s+(?:your\s+)?IP(?:\s+address)?\s*:\s*)[^\n]+", re.I)  # sign-in location only
EID_RE = re.compile(r"(\b(?:EID|user ?name|login(?: name| ID)?)\b[\s,:]*(?:is\s+)?)([a-z]{2,12}\d{1,3})\b", re.I)
STUDENT_ID_RE = re.compile(r"\b(?:SID[:\s]*)?\d{8}\b")  # CityU student IDs have 8 digits
PHONE_RE = re.compile(
    r"(?:\+\d{1,3}[\s-]?)?(?:\(?\d{2,4}\)?[\s-]?)?\d{3,4}[\s-]\d{4}\b"  # +852 3442 1234, +49 176 4293 5807
    r"|\+\d{8,13}\b"                                                   # +85234421234
)
TIME_RANGE_RE = re.compile(r"([01]\d|2[0-3])[0-5]\d\s?-\s?([01]\d|2[0-3])[0-5]\d")  # 1530-1700 is a time, not a phone
SALUTATION_RE = re.compile(r"\b(Dear|Hi|Hello|Hey)\s+([A-Z][a-zA-Z'-]+(?:\s+[A-Z][a-zA-Z'-]+)?)\s*,")
GENERIC_SALUTATIONS = {"all", "students", "student", "everyone", "team", "colleagues", "class",
                       "sir", "madam", "sir/madam", "friends", "participants", "applicants", "members"}
NEXT_TO_NAME_AFTER = re.compile(r"(?<=\[STUDENT_NAME\] )((?:van |de |der |den )*[A-Z][a-zA-Z'-]+)")
NEXT_TO_NAME_BEFORE = re.compile(r"\b([A-Z][a-zA-Z'-]+) (?=\[STUDENT_NAME\])")
NOT_NAMES = {"miss", "madam", "mx", "dear", "hi", "hello", "hey", "from", "to", "and", "or", "the", "please", "thanks", "thank",
             "regards", "best", "cheers", "contact", "with", "for", "at", "in", "on", "by", "is", "are",
             "was", "will", "has", "have", "can", "could", "would", "should", "if", "as", "mr", "ms", "mrs",
             "dr", "prof", "professor", "sir", "madam", "student", "students", "team", "via", "cc", "re",
             "fw", "fwd", "sent", "date", "subject", "yours", "sincerely", "kind", "warm", "all", "i", "we"}
BLANKS_RE = re.compile(r"[ \t ​‌‍﻿]+")
MANY_NEWLINES_RE = re.compile(r"\n\s*\n\s*\n+")


# ---------------------------------------------------------------- reading
def html_to_text(html: str) -> str:
    soup = BeautifulSoup(html, "html.parser")
    for tag in soup(["style", "script", "head", "title", "meta", "img", "noscript"]):
        tag.decompose()  # CSS, scripts and (tracking) images
    for br in soup.find_all("br"):
        br.replace_with("\n")
    for block in soup.find_all(["p", "div", "li", "tr", "table", "h1", "h2", "h3", "h4", "h5", "h6", "blockquote"]):
        block.insert_after("\n")  # line break after block elements only; bold/links stay inline
    return soup.get_text("")


def get_body(msg) -> str:
    part = msg.get_body(preferencelist=("plain", "html"))
    if part is None:
        return ""
    try:
        text = part.get_content()
    except Exception:  # broken charset
        text = (part.get_payload(decode=True) or b"").decode("utf-8", errors="replace")
    if part.get_content_type() == "text/html" or re.search(r"<(html|div|p|table|br)\b", text, re.I):
        text = html_to_text(text)
    return text


def clean_whitespace(text: str) -> str:
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    lines = [BLANKS_RE.sub(" ", line).strip() for line in text.split("\n")]
    text = "\n".join(lines)
    return MANY_NEWLINES_RE.sub("\n\n", text).strip()


def standard_date(raw: str | None) -> str | None:
    if not raw:
        return None
    try:
        dt = parsedate_to_datetime(raw)
    except Exception:
        return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=HKT)
    return dt.astimezone(HKT).strftime("%Y-%m-%d %H:%M")


# ---------------------------------------------------------------- anonymising
def keep_email(address: str) -> bool:
    domain = address.lower().rsplit("@", 1)[-1]
    if any(domain == d or domain.endswith("." + d) for d in STUDENT_EMAIL_DOMAINS):
        return False
    if SYSTEM_SENDER_RE.match(address):  # automatic senders (noreply@..., notifications@...) are no person
        return True
    return any(domain == d or domain.endswith("." + d) for d in KEEP_EMAIL_DOMAINS)


def has_hidden_name(address: str, names) -> bool:
    """True if the part before @ contains a name you asked to hide (joann.yiu@..., minxie@...)."""
    local = address.split("@", 1)[0].lower()
    parts = set(re.split(r"[._\-+0-9]+", local))
    for name, _whole in names:
        tokens = [t.lower() for t in re.split(r"[\s.]+", name) if len(t) >= 2 and t.lower() not in TITLES]
        if not tokens:
            continue
        long_hit = any(len(t) >= 4 and t in local for t in tokens)          # joann.yiu, xuehui.mao
        short_hits = sum(1 for t in tokens if t in parts or local.startswith(t) or local.endswith(t))
        if long_hit or short_hits >= 2 or (len(tokens) == 1 and tokens[0] in parts):  # minxie, honkyau
            return True
    return False


def anonymise(text: str, names: list[str]) -> str:
    if not text:
        return text
    text = URL_RE.sub(lambda m: "[PRIVATE_LINK]" if PRIVATE_URL_RE.search(m.group(0)) else m.group(0), text)
    text = EMAIL_RE.sub(lambda m: ("[STAFF_EMAIL]" if has_hidden_name(m.group(0), names) else m.group(0))
                        if keep_email(m.group(0)) else "[STUDENT_EMAIL]", text)
    text = STUDENT_ID_RE.sub("[STUDENT_ID]", text)
    text = EID_RE.sub(lambda m: m.group(1) + "[STUDENT_ID]", text)  # CityU login name, e.g. "EID, abcde2"
    text = IP_RE.sub("[IP_ADDRESS]", text)                     # sign-on notifications
    text = LOCATION_RE.sub(lambda m: m.group(1) + "[LOCATION]", text)  # "Approximate location ...: Munich, Germany"
    text = PHONE_RE.sub(lambda m: m.group(0) if TIME_RANGE_RE.fullmatch(m.group(0).strip()) else "[PHONE]", text)

    def salutation(m):
        return m.group(0) if m.group(2).lower() in GENERIC_SALUTATIONS else f"{m.group(1)} [STUDENT_NAME],"
    text = SALUTATION_RE.sub(salutation, text)

    for name, whole in sorted(names, key=lambda n: (not n[1], -len(n[0]))):  # whole names first
        if whole:
            text = re.sub(rf"\b{re.escape(name)}\b", "[STUDENT_NAME]", text, flags=re.I)
        elif len(name) <= 3:
            text = re.sub(rf"\b{re.escape(name)}\b", "[STUDENT_NAME]", text)  # exact CAPITALS only
            # ... or written normally right after an initial or title: "M. Xie", "Prof. Xie", "Dr Yau"
            text = re.sub(rf"\b((?:[A-Z]\.|Prof\.?|Professor|Dr\.?|Mr\.?|Ms\.?|Mrs\.?)\s*){re.escape(name.capitalize())}\b",
                          lambda m: m.group(1) + "[STUDENT_NAME]", text)
        else:
            for form in {name.capitalize(), name.upper(), name}:
                if form[:1].isupper():
                    text = re.sub(rf"\b{re.escape(form)}\b", "[STUDENT_NAME]", text)
    # a capitalised word right next to a hidden name is almost always the other half of that name
    # ("[STUDENT_NAME] Doe", "Tom [STUDENT_NAME]")
    text = NEXT_TO_NAME_AFTER.sub(lambda m: m.group(0) if m.group(1).lower() in NOT_NAMES else "[STUDENT_NAME]", text)
    text = NEXT_TO_NAME_BEFORE.sub(lambda m: m.group(0) if m.group(1).lower() in NOT_NAMES else "[STUDENT_NAME] ", text)
    text = re.sub(r"\[STUDENT_NAME\](?:\s+\[STUDENT_NAME\])+", "[STUDENT_NAME]", text)
    return text


def anonymise_sender(raw_from: str, names: list[str]) -> str:
    pairs = getaddresses([raw_from or ""])
    if not pairs:
        return ""
    display, address = pairs[0]
    if address and keep_email(address):
        display = anonymise(display, names)  # names you asked to hide are hidden here too
        if has_hidden_name(address, names):
            address = "[STAFF_EMAIL]"  # e.g. joann.yiu@cityu.edu.hk when "Joann Yiu" is in --mask-names
        return f"{display} <{address}>".strip() if display else address
    # student / personal sender: hide both name and address
    return "[STUDENT_NAME] <[STUDENT_EMAIL]>" if address else anonymise(display, names)


TITLES = {"dr", "prof", "professor", "mr", "ms", "mrs", "miss", "mx", "sir", "madam", "dear", "teacher", "tutor"}
COMMON_WORDS = {"man", "may", "will", "mark", "rose", "grace", "hope", "joy", "faith", "page", "hall", "king", "young",
                "long", "wing", "ming", "hall", "chan", "wong", "lee", "ho", "li", "lam", "ng", "tam", "yu", "ma", "so"}


def build_name_list(owner: str, extra: str) -> list[tuple[str, bool]]:
    """(name, whole) pairs. Whole names are hidden in any letter case; single name parts only when
    written with a capital (Cheng / CHENG), at least 4 letters, and not a title or common word,
    so 'Miss CHENG Oi Man' hides 'Cheng' but not 'miss' (don't miss the deadline) or 'Man'."""
    names = {(owner.strip(), True)}
    for full in [n.strip() for n in extra.split(",") if n.strip()]:
        parts = [p for p in full.split() if p.lower().strip(".") not in TITLES]
        names.add((" ".join(parts), True))
        for p in parts:
            if len(p) >= 4 and p.lower() not in COMMON_WORDS:
                names.add((p, False))
            elif len(p) == 3 and p.lower() not in COMMON_WORDS:
                names.add((p.upper(), False))  # short surnames only in CAPITALS (YAU, XIE), so "yau"/"Man" stay
    return [n for n in names if n[0]]


SUSPICIOUS = [
    (re.compile(r"\b\d{7,}\b"), "long number"),
    (re.compile(r"\b(Dear|Hi|Hello)\s+(?!\[STUDENT_NAME\])(?!(?:" + "|".join(GENERIC_SALUTATIONS).replace("/", r"\/")
                + r")\b)[A-Z][a-z]+", re.I), "greeting with a name"),
    (re.compile(r"(Best|Kind)?\s*regards,?\s*\n\s*[A-Z][a-z]+", re.I), "signature with a name"),
]


def clean_file_name(path: Path, names) -> str:
    """File name with hidden names/IDs: "Xuehui MAO sent you a message.eml" -> "[STUDENT_NAME] sent you a message.eml" """
    readable = re.sub(r"_+", " ", path.stem)
    return anonymise(STUDENT_ID_RE.sub("[STUDENT_ID]", readable), names) + path.suffix


def make_id(owner: str, path: Path, names) -> str:
    """harm + "Canvas Assignment Due (1).eml" -> "harm_Canvas_Assignment_Due_1" (names in the file name hidden)"""
    stem = clean_file_name(path, names)[: -len(path.suffix) or None]
    stem = stem.replace("[STUDENT_NAME]", "NAME").replace("[STUDENT_ID]", "ID")
    stem = re.sub(r"[^A-Za-z0-9]+", "_", stem).strip("_")[:80] or "email"
    return f"{owner}_{stem}"


# ---------------------------------------------------------------- text inside pictures (OCR)
MIN_W, MIN_H = 200, 100          # smaller pictures are logos, icons or tracking pixels
MAX_IMAGES = 5                   # per email
MAX_DOWNLOAD = 8 * 1024 * 1024   # bytes
_ocr_engine = None
BROWSER_HEADERS = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) "
                                 "Chrome/124.0 Safari/537.36",
                   "Accept": "image/avif,image/webp,image/png,image/jpeg,image/*,*/*;q=0.8",
                   "Accept-Language": "en-GB,en;q=0.9", "Referer": "https://www.cityu.edu.hk/"}


def attachment_names(msg, names) -> list[str]:
    """File names of attached files (PDF, Word, ...). Only the NAME is kept, never the content:
    attachments are often class lists full of names and IDs. Names are anonymised too."""
    found = []
    for part in msg.walk():
        fname = part.get_filename()
        if not fname or part.get_content_maintype() == "multipart":
            continue
        inline_picture = part.get_content_maintype() == "image" and part.get_content_disposition() != "attachment"
        if inline_picture:
            continue  # pictures inside the email text (logos, posters) are not attachments
        readable = re.sub(r"[_.]+(?=[^.]*\.)|_+", " ", fname.strip())  # "Jane_Doe_123.pdf" -> "Jane Doe 123.pdf"
        clean = anonymise(STUDENT_ID_RE.sub("[STUDENT_ID]", readable), names)
        if clean not in found:
            found.append(clean)
    return found


def get_html(msg) -> str:
    part = msg.get_body(preferencelist=("html",))
    if part is None:
        return ""
    try:
        return part.get_content()
    except Exception:
        return (part.get_payload(decode=True) or b"").decode("utf-8", errors="replace")


def find_images(msg, download: bool) -> tuple[list[bytes], int]:
    """Pictures attached to / embedded in the email, plus pictures linked in the HTML (if download).
    Also returns how many linked pictures could not be downloaded."""
    found, failed = [], 0
    for part in msg.walk():
        if part.get_content_maintype() == "image":
            data = part.get_payload(decode=True)
            if data:
                found.append(data)
    if download:
        import urllib.request
        soup = BeautifulSoup(get_html(msg), "html.parser")
        for img in soup.find_all("img"):
            src = (img.get("src") or "").strip()
            w, h = img.get("width", ""), img.get("height", "")
            if not src.startswith(("http://", "https://")):
                continue
            if (str(w).isdigit() and int(w) < MIN_W) or (str(h).isdigit() and int(h) < MIN_H):
                continue  # declared as small: skip without downloading
            try:
                req = urllib.request.Request(src, headers=BROWSER_HEADERS)
                with urllib.request.urlopen(req, timeout=15) as r:
                    ctype = r.headers.get("Content-Type", "")
                    data = r.read(MAX_DOWNLOAD + 1)
                if len(data) <= MAX_DOWNLOAD and not ctype.startswith("text/"):
                    found.append(data)
                else:
                    failed += 1  # e.g. a bot-protection web page instead of the picture
            except Exception:
                failed += 1  # picture no longer online, blocked, ...
    return found, failed


def usable_image(data: bytes):
    from PIL import Image
    try:
        img = Image.open(io.BytesIO(data))
        img.load()
    except Exception:
        return None
    if img.width < MIN_W or img.height < MIN_H:
        return None
    return img.convert("RGB")


def run_ocr(img, engine: str) -> str:
    global _ocr_engine
    if engine == "tesseract":
        import pytesseract
        return pytesseract.image_to_string(img, lang="eng")
    if _ocr_engine is None:  # load the EasyOCR model once (first call downloads it)
        import easyocr
        _ocr_engine = easyocr.Reader(["en"], verbose=False)
    import numpy as np
    return "\n".join(_ocr_engine.readtext(np.array(img), detail=0, paragraph=True))


def clean_ocr_text(text: str) -> str:
    lines = [BLANKS_RE.sub(" ", ln).strip() for ln in text.splitlines()]
    lines = [ln for ln in lines if sum(ch.isalnum() for ch in ln) >= 3]  # drop OCR noise
    return "\n".join(lines)[:3000]


def image_text(msg, engine: str, download: bool) -> tuple[str, int, int]:
    """-> (text found in pictures, pictures read, pictures that could not be read)"""
    texts, used = [], 0
    images, failed = find_images(msg, download)
    for data in images:
        if used >= MAX_IMAGES:
            break
        img = usable_image(data)
        if img is None:
            continue
        used += 1
        t = clean_ocr_text(run_ocr(img, engine))
        if t and t not in texts:
            texts.append(t)
    return "\n\n".join(texts), used, failed + (used if not texts else 0)


# ---------------------------------------------------------------- main
def main() -> None:
    ap = argparse.ArgumentParser(description="Parse + anonymise .eml files into JSONL")
    ap.add_argument("--name", required=True, help="your first name, e.g. harm / nikolaus / jose")
    ap.add_argument("--mask-names", default="", help='extra names to hide, comma-separated, e.g. "Klaudia, Dr Chan"')
    ap.add_argument("--raw-dir", default=str(RAW_DIR))
    ap.add_argument("--ocr", choices=["none", "easyocr", "tesseract"], default="none",
                    help="also read text inside pictures (easyocr is best for posters; needs pip install easyocr)")
    ap.add_argument("--no-download", action="store_true",
                    help="with --ocr: do not download pictures that are only linked in the email")
    args = ap.parse_args()

    names = build_name_list(args.name, args.mask_names)
    files = sorted(p for p in Path(args.raw_dir).rglob("*") if p.suffix.lower() == ".eml")
    if not files:
        sys.exit(f"No .eml files found in {args.raw_dir}/")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_path = OUT_DIR / f"inputs_{args.name.lower()}.jsonl"
    owner = re.sub(r"[^a-z0-9]+", "", args.name.lower())
    seen_ids, seen_content, rows, problems, to_check, little_text = set(), set(), [], [], [], []
    for path in files:
        try:
            with open(path, "rb") as f:
                msg = BytesParser(policy=policy.default).parse(f)
            body = clean_whitespace(get_body(msg))
            n_images, pic_text, unread = 0, "", 0
            if args.ocr != "none":
                pic_text, n_images, unread = image_text(msg, args.ocr, not args.no_download)
            if pic_text:
                body = (body + "\n\n[TEXT FROM IMAGE]\n" + pic_text).strip()
            row = {
                "email_id": make_id(owner, path, names),
                "file_name": clean_file_name(path, names),
                "sender": anonymise_sender(str(msg.get("From", "")), names),
                "date": standard_date(msg.get("Date")),
                "subject": anonymise(clean_whitespace(str(msg.get("Subject", ""))), names),
                "clean_body": anonymise(body, names),
                "image_text": bool(pic_text),
                "image_unreadable": bool(unread and not pic_text),  # pictures there, but no text could be read
                "attachments": attachment_names(msg, names),  # file names only, content is not read
            }
        except Exception as e:  # keep going, report at the end
            problems.append(f"{path.name}: {e}")
            continue
        fingerprint = hashlib.sha1((row["subject"] + row["clean_body"]).encode("utf-8")).hexdigest()
        if fingerprint in seen_content:
            problems.append(f"{path.name}: same email as one already read, skipped")
            continue
        seen_content.add(fingerprint)
        if len(re.sub(r"\s", "", row["clean_body"])) < 60 or row["image_unreadable"]:
            little_text.append(row["email_id"])
        base, k = row["email_id"], 2
        while row["email_id"] in seen_ids:  # two different emails with the same file name
            row["email_id"] = f"{base}_{k}"; k += 1
        seen_ids.add(row["email_id"])
        rows.append(row)
        for line in row["clean_body"].split("\n"):
            for rx, why in SUSPICIOUS:
                if rx.search(line):
                    to_check.append(f"{row['email_id']} | {why} | {line[:120]}")

    with open(out_path, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")  # one object per line

    print(f"Parsed {len(rows)} of {len(files)} .eml files -> {out_path}")
    if args.ocr != "none":
        print(f"Text read from pictures in {sum(r['image_text'] for r in rows)} email(s) (engine: {args.ocr})")
    if little_text:
        tip = (" Pictures could not be read (e.g. blocked download). Do not label them; count them for the report."
               if args.ocr != "none" else " Probably picture-only: run again with --ocr easyocr, or leave them out.")
        print(f"\n{len(little_text)} email(s) with (almost) no text or unreadable pictures.{tip}")
        print("\n".join("  " + i for i in little_text[:30]))
    if problems:
        print(f"\n{len(problems)} problem(s):")
        print("\n".join("  " + p for p in problems))
    print(f"\n{len(to_check)} line(s) to check by hand for private info:")
    print("\n".join("  " + t for t in to_check[:60]) or "  (none)")
    if len(to_check) > 60:
        print(f"  ... and {len(to_check) - 60} more")


if __name__ == "__main__":
    main()
