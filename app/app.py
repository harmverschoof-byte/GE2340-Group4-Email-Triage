"""Streamlit prototype: university emails turned into action cards.

Run (from the repo root):
    pip install streamlit
    streamlit run app/app.py -- --labels results/preds_qwen_lora.jsonl \
        --inputs data/raw_parsed_inputs/inputs_jose.jsonl

--labels can be any file in the label schema: gold labels (to demo) or a model's
predictions. --inputs is optional and lets the card show the original email.
Cards: urgent first, then by nearest deadline; each date shows its evidence sentence.
"""

import argparse
import sys
from datetime import datetime
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "eval"))
from label_schema import CATEGORIES, URGENCY_ORDER, by_id, email_urgency, input_body, norm_urgency, read_jsonl  # noqa: E402

LABELS = {
    "action_deadline": "To do",
    "grade_feedback": "Grade / feedback",
    "personal_email": "Reply needed",
    "canvas_announcement": "Announcement",
    "canvas_report": "Canvas report",
    "posting_digest": "Digest",
    "other": "Other",
}


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels", required=True)
    ap.add_argument("--inputs", nargs="*", default=[])
    return ap.parse_args(sys.argv[1:])


def to_dt(s):
    try:
        return datetime.strptime(s, "%Y-%m-%d %H:%M")
    except (TypeError, ValueError):
        return None


@st.cache_data
def load(labels_path, input_paths):
    recs, errs = read_jsonl(labels_path)
    inputs = {}
    for p in input_paths:
        inputs.update(by_id(read_jsonl(p)[0]))
    return recs, errs, inputs


def cards(recs):
    """One card per item; emails without items still get one card."""
    out = []
    for r in recs:
        items = [i for i in (r.get("items") or []) if isinstance(i, dict)] or [{}]
        for it in items:
            out.append({"rec": r, "item": it, "due": to_dt(it.get("deadline_resolved"))})
    far = datetime.max
    def urg(c):  # the item's own urgency (per-item labels), else the email's
        u = norm_urgency(c["item"].get("urgency")) if "urgency" in c["item"] else email_urgency(c["rec"])
        return URGENCY_ORDER.get(u, 4)
    out.sort(key=lambda c: (urg(c), c["due"] or far))
    return out


def main():
    args = parse_args()
    st.set_page_config(page_title="Email Actions", layout="centered")
    st.title("What do I need to do?")
    recs, errs, inputs = load(args.labels, tuple(args.inputs))
    if errs:
        st.warning(f"{len(errs)} broken lines skipped in {Path(args.labels).name}")

    with st.sidebar:
        chosen = st.multiselect("Show", CATEGORIES, default=CATEGORIES, format_func=lambda c: LABELS[c])
        only_urgent = st.toggle("Urgent only", value=False)
        hide_past = st.toggle("Hide past deadlines", value=False)
        now = datetime.now()

    shown = 0
    for c in cards(recs):
        r, it, due = c["rec"], c["item"], c["due"]
        if r.get("category") not in chosen:
            continue
        u = norm_urgency(it.get("urgency")) if "urgency" in it else email_urgency(r)
        if only_urgent and u != "high":
            continue
        if hide_past and due and due < now:
            continue
        shown += 1
        with st.container(border=True):
            badge = LABELS.get(r.get("category"), r.get("category"))
            urgent = {"high": " · **URGENT (due within 2 days)**", "medium": " · **Due within 5 days**"}.get(u, "")
            course = (r.get("course") or {}).get("code") or ""
            st.markdown(f"`{badge}`{urgent} {course}")
            st.subheader(it.get("title") or r.get("sub_group") or r.get("email_id"))
            if it.get("summary"):
                st.write(it["summary"])
            if it.get("action_required"):
                st.markdown(f"**Do:** {it['action_required']}")
            if it.get("deadline_resolved"):
                st.markdown(f"**Due:** {it['deadline_resolved']}  _(\"{it.get('deadline_text') or ''}\")_")
            if it.get("evidence"):
                st.caption(f"Evidence: “{it['evidence']}”")
            if it.get("link"):
                st.markdown(f"[Open link]({it['link']})")
            src = inputs.get(r.get("email_id"))
            if src:
                with st.expander(f"Original email from {r.get('sender') or src.get('sender', '')}"):
                    st.text(input_body(src))
    if not shown:
        st.info("Nothing to show with these filters.")


main()
