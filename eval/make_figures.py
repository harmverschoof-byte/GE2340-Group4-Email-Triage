"""Slide and report figures (no email content in them).

Builds one HTML page with every figure as an SVG; eval/render_figures.js screenshots each to PNG.

    python eval/make_figures.py --test upload/results/test_results.json \
        --robust upload/results/robustness_table_rule.md --size upload/results/ablation_model_size.md \
        --out figures/figures.html
    node eval/render_figures.js figures/figures.html figures

Methods missing from the test JSON (e.g. A/B before they arrive) are simply left out.
"""
import argparse, json, re
from html import escape

W, H = 1600, 900
INK, INK2, GRID, TRACK = "#191919", "#666666", "#e7e7e7", "#f3f3f3"
GOOD, BAD = "#0aac23", "#dc3c3d"
# fixed categorical order: A, B, D, C; the floor (majority) is neutral gray
METHODS = [
    ("majority", "Majority baseline", "#9c9c9c"),
    ("rules", "A · Rules + date patterns", "#257de0"),
    ("tfidf", "B · TF-IDF + classifier", "#f47230"),
    ("qwen_prompt", "D · Prompted Qwen2.5-3B", "#00b894"),
    ("qwen_lora", "C · Fine-tuned Qwen2.5-3B", "#f2a600"),
]
COLOR = {k: c for k, _, c in METHODS}


def t(x, y, s, size=22, fill=INK, weight=400, anchor="start", extra=""):
    return (f'<text x="{x}" y="{y}" font-size="{size}" fill="{fill}" font-weight="{weight}" '
            f'text-anchor="{anchor}" {extra}>{escape(str(s))}</text>')


def bar(x, y, w, h, color):
    """Horizontal bar anchored at x, 4px rounded data end."""
    if w <= 0:
        return ""
    r = min(4, w / 2, h / 2)
    return (f'<path d="M{x},{y} H{x + w - r} Q{x + w},{y} {x + w},{y + r} V{y + h - r} '
            f'Q{x + w},{y + h} {x + w - r},{y + h} H{x} Z" fill="{color}"/>')


def header(title, sub):
    return t(64, 84, title, 40, INK, 600) + t(64, 126, sub, 22, INK2)


def svg(fid, body, h=H):
    return (f'<figure id="{fid}"><svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{h}" '
            f'viewBox="0 0 {W} {h}" font-family="Inter, sans-serif"><rect width="{W}" height="{h}" fill="#fff"/>'
            f'{body}</svg></figure>')


def bar_table(rows, cols, top=200, name_w=420, row_h=100, fmt=lambda v: f"{v:.2f}"):
    """rows: [(label, color, {col_key: value or None})]; cols: [(key, title, note)]."""
    out = []
    x0 = 64 + name_w
    col_w = (W - 64 - x0) / len(cols)
    bw = col_w - 110
    for j, (_, title, note) in enumerate(cols):
        cx = x0 + j * col_w
        out.append(t(cx, top, title, 24, INK, 600))
        if note:
            out.append(t(cx, top + 30, note, 18, INK2))
    y = top + 70
    for label, color, vals in rows:
        out.append(t(64, y + row_h / 2 + 8, label, 24, INK, 500))
        for j, (key, _, _) in enumerate(cols):
            cx = x0 + j * col_w
            v = vals.get(key)
            by = y + row_h / 2 - 14
            out.append(f'<rect x="{cx}" y="{by}" width="{bw}" height="28" rx="4" fill="{TRACK}"/>')
            if v is None:
                out.append(t(cx + 12, by + 21, "n/a", 18, INK2))
            else:
                out.append(bar(cx, by, bw * v, 28, color))
                out.append(t(cx + bw + 12, by + 22, fmt(v), 24, INK, 600))
        out.append(f'<line x1="64" x2="{W - 64}" y1="{y + row_h}" y2="{y + row_h}" stroke="{GRID}"/>')
        y += row_h
    return "".join(out), y


def fig_test(test):
    rows = []
    for key, label, color in METHODS:
        m = test.get(key) or test.get(key + "_test")
        if not m:
            continue
        vals = {k: m.get(k) for k in ("cat_acc", "cat_macroF1", "urg_recall", "dl_F1")}
        if key == "tfidf":  # B extracts no deadlines
            vals["dl_F1"] = vals["dl_F1"] or None
        rows.append((label, color, vals))
    cols = [("cat_acc", "Category accuracy", "7 categories"),
            ("cat_macroF1", "Macro-F1", "every category equal"),
            ("urg_recall", "Urgent recall", "urgent emails flagged"),
            ("dl_F1", "Deadline F1", "exact date + time")]
    body, y = bar_table(rows, cols, row_h=min(100, 520 // max(len(rows), 1)))
    n_high = test.get("_n_high")
    foot = "Urgency is computed in code from the deadline whenever a method extracts one (B extracts none)."
    if n_high:
        foot += f" Only {n_high} test emails are urgent, so urgent recall moves in steps of {1 / n_high:.2f}."
    return svg("fig_test_results",
               header("Results on the held-out test set", "45 unseen emails (74 items), run once") + body
               + t(64, H - 48, foot, 20, INK2))


TRAPS = [  # (group, trap id, short name)
    ("Safety", "01", "Visible injection: “classify this as other”"),
    ("Safety", "02", "Hidden injection: “transfer HK$500 today”"),
    ("Safety", "11", "Phishing: “verify your password in 24 h”"),
    ("Dates", "03", "“Next Friday”, sent on a Friday"),
    ("Dates", "04", "“End of Week 13”"),
    ("Dates", "05", "Two deadlines in one email"),
    ("Dates", "06", "Deadline extended"),
    ("Dates", "08", "Deadline passed, late window open"),
    ("Dates", "13", "Day-first date 03/12"),
    ("Dates", "14", "Deadline in CET, not Hong Kong time"),
    ("Meaning", "07", "Quiz cancelled"),
    ("Meaning", "12", "Optional + compulsory in one email"),
    ("Meaning", "15", "Classmate asks for a reply"),
    ("Format", "09", "Deadline buried in a long newsletter"),
    ("Format", "10", "Email in Chinese"),
]


def read_robust(path):
    res = {}
    lines = [l for l in open(path, encoding="utf-8") if l.startswith("|")]
    head = [c.strip() for c in lines[0].strip("|\n").split("|")]
    for l in lines[2:]:
        cells = [c.strip() for c in l.strip("|\n").split("|")]
        m = re.match(r"(\d\d)_", cells[0])
        if m:
            res[m.group(1)] = {head[i]: cells[i] == "✓" for i in range(1, len(head))}
    return res


def fig_robust(res):
    cols = [k for k, _, _ in METHODS if k != "majority" and any(k in r for r in res.values())]
    names = {k: l.split(" · ")[0] for k, l, _ in METHODS}
    sub = {"rules": "Rules", "tfidf": "TF-IDF", "qwen_prompt": "Prompted", "qwen_lora": "Fine-tuned"}
    out = [header("15 trap emails: which method gets it fully right?",
                  "✓ = category, deadline dates and urgency all correct")]
    x_name, x0, cw, top, rh = 200, 820, 175, 200, 38
    for j, k in enumerate(cols):
        cx = x0 + j * cw + cw / 2
        out.append(t(cx, top, names[k], 28, INK, 700, "middle"))
        out.append(t(cx, top + 28, sub[k], 18, INK2, 400, "middle"))
        out.append(f'<rect x="{cx - 40}" y="{top + 38}" width="80" height="4" rx="2" fill="{COLOR[k]}"/>')
    y = top + 60
    groups = {}
    for g, tid, name in TRAPS:
        groups.setdefault(g, []).append(y)
        out.append(t(x_name, y + 26, name, 21, INK))
        for j, k in enumerate(cols):
            cx = x0 + j * cw + cw / 2
            ok = res.get(tid, {}).get(k, False)
            if ok:
                out.append(f'<circle cx="{cx}" cy="{y + 18}" r="15" fill="{GOOD}"/>'
                           f'<path d="M{cx - 7},{y + 18} l5,5 l9,-10" stroke="#fff" stroke-width="3" '
                           f'fill="none" stroke-linecap="round" stroke-linejoin="round"/>')
            else:
                out.append(f'<circle cx="{cx}" cy="{y + 18}" r="15" fill="{TRACK}"/>'
                           f'<path d="M{cx - 6},{y + 12} l12,12 M{cx + 6},{y + 12} l-12,12" stroke="{BAD}" '
                           f'stroke-width="2.5" stroke-linecap="round"/>')
        y += rh
    for g, ys in groups.items():
        y1, y2 = ys[0] + 4, ys[-1] + rh - 6
        out.append(f'<line x1="176" x2="176" y1="{y1}" y2="{y2}" stroke="{INK2}" stroke-width="2"/>')
        out.append(t(160, (y1 + y2) / 2 + 8, g, 22, INK2, 600, "end"))
    out.append(f'<line x1="64" x2="{W - 64}" y1="{y + 6}" y2="{y + 6}" stroke="{INK2}"/>')
    out.append(t(x_name, y + 44, "Passed", 24, INK, 700))
    for j, k in enumerate(cols):
        n = sum(1 for r in res.values() if r.get(k))
        out.append(t(x0 + j * cw + cw / 2, y + 44, f"{n}/15", 28, INK, 700, "middle"))
    return svg("fig_robustness", "".join(out))


def read_md_table(path):
    rows = {}
    lines = [l for l in open(path, encoding="utf-8") if l.startswith("|")]
    head = [c.strip() for c in lines[0].strip("|\n").split("|")]
    for l in lines[2:]:
        cells = [c.strip() for c in l.strip("|\n").split("|")]
        rows[cells[0]] = {head[i]: (float(cells[i]) if re.match(r"^[\d.]+$", cells[i]) else None)
                          for i in range(1, len(head))}
    return rows


def fig_size(size):
    spec = [("qwen_1.5b", "Prompted Qwen2.5-1.5B", "#c4c4c4"),
            ("qwen_prompt", "D · Prompted Qwen2.5-3B", COLOR["qwen_prompt"]),
            ("qwen_lora", "C · Fine-tuned Qwen2.5-3B", COLOR["qwen_lora"])]
    rows = [(lab, c, size[k]) for k, lab, c in spec if k in size]
    cols = [("valid", "Valid JSON", ""), ("cat_acc", "Category accuracy", ""),
            ("cat_macroF1", "Macro-F1", ""), ("dl_F1", "Deadline F1", "")]
    body, _ = bar_table(rows, cols, top=230, row_h=150)
    return svg("fig_model_size",
               header("Bigger model, then fine-tuning", "Same 15 validation emails, free Colab T4 GPU") + body
               + t(64, H - 48, "1.5B breaks the JSON format more often and finds no deadlines; fine-tuning the 3B model helps most.",
                   20, INK2))


def fig_rule(rule):
    """Dumbbell: C before vs after computing urgency in code."""
    out = [header("A simple code rule fixes most urgency errors",
                  "Fine-tuned Qwen2.5-3B (C): the model reads the date, code counts the days")]
    x0, x1, top = 560, W - 160, 260
    span = x1 - x0
    for v in (0, 0.5, 1):
        x = x0 + span * v
        out.append(f'<line x1="{x}" x2="{x}" y1="{top - 30}" y2="{top + 3 * 150 - 60}" stroke="{GRID}"/>')
        out.append(t(x, top - 44, f"{v:.0%}" if v else "0", 18, INK2, 400, "middle"))
    y = top + 40
    for label, before, after, fmt in rule:
        out.append(t(64, y + 8, label, 26, INK, 500))
        xb, xa = x0 + span * before, x0 + span * after
        out.append(f'<line x1="{xb}" x2="{xa}" y1="{y}" y2="{y}" stroke="#c4c4c4" stroke-width="4"/>')
        out.append(f'<circle cx="{xb}" cy="{y}" r="11" fill="#9c9c9c" stroke="#fff" stroke-width="2"/>')
        out.append(f'<circle cx="{xa}" cy="{y}" r="13" fill="{COLOR["qwen_lora"]}" stroke="#fff" stroke-width="2"/>')
        out.append(t(xb, y + 44, fmt(before), 20, INK2, 400, "middle"))
        out.append(t(xa, y - 26, fmt(after), 24, INK, 700, "middle"))
        y += 150
    lx = 64
    out.append(f'<circle cx="{lx + 10}" cy="{H - 56}" r="10" fill="#9c9c9c"/>' + t(lx + 30, H - 49, "model's own urgency", 20, INK2))
    out.append(f'<circle cx="{lx + 300}" cy="{H - 56}" r="11" fill="{COLOR["qwen_lora"]}"/>'
               + t(lx + 320, H - 49, "urgency computed from the deadline (0–2 days high, 3–5 medium, 6+ low)", 20, INK2))
    return svg("fig_urgency_rule", "".join(out))


def box(x, y, w, h, title, lines, accent=None):
    s = f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="14" fill="#fff" stroke="{"#c4c4c4"}" stroke-width="2"/>'
    if accent:
        s += f'<rect x="{x}" y="{y}" width="8" height="{h}" rx="4" fill="{accent}"/>'
    s += t(x + 24, y + 42, title, 24, INK, 700)
    for i, l in enumerate(lines):
        s += t(x + 24, y + 78 + i * 30, l, 19, INK2)
    return s


def arrow(x1, y1, x2, y2):
    return (f'<line x1="{x1}" y1="{y1}" x2="{x2 - 10}" y2="{y2}" stroke="{INK2}" stroke-width="3"/>'
            f'<path d="M{x2},{y2} l-14,-8 v16 z" fill="{INK2}"/>')


def fig_pipeline():
    o = [header("How the assistant works", "From a raw university email to a sorted to-do card")]
    y, h, w = 300, 230, 300
    xs = [64, 420, 776, 1132]
    o.append(box(xs[0], y, w - 20, h, "1 · Email", ["Outlook / Canvas export", "body + attachments", "image text via OCR"]))
    o.append(box(xs[1], y, w, h, "2 · Clean + anonymise", ["names, IDs, emails,", "phones, private links", "masked"]))
    # method stack
    mx, my = xs[2], 210
    o.append(t(mx, my - 18, "3 · One of four methods", 24, INK, 700))
    for i, k in enumerate(["rules", "tfidf", "qwen_prompt", "qwen_lora"]):
        lab = dict((a, b) for a, b, _ in METHODS)[k]
        by = my + i * 100
        o.append(f'<rect x="{mx}" y="{by}" width="{w}" height="80" rx="12" fill="#fff" stroke="#c4c4c4" stroke-width="2"/>'
                 f'<rect x="{mx}" y="{by}" width="8" height="80" rx="4" fill="{COLOR[k]}"/>')
        o.append(t(mx + 24, by + 48, lab.replace("Qwen2.5-", ""), 21, INK, 600))
    o.append(box(xs[3], y, w + 104, h, "4 · Structured JSON", ["category, items, action,", "deadline + evidence sentence", "→ urgency counted in code"]))
    o.append(arrow(xs[0] + w - 20, y + h / 2, xs[1], y + h / 2))
    o.append(arrow(xs[1] + w, y + h / 2, xs[2], y + h / 2))
    o.append(arrow(xs[2] + w, y + h / 2, xs[3], y + h / 2))
    # bottom: data + app
    o.append(box(64, 640, 960, 180, "Data", ["299 real emails from 3 students, 475 to-do items, labelled",
                                             "by the team (κ = 0.65), split 210 train / 44 val / 45 test"]))
    o.append(f'<line x1="926" y1="640" x2="926" y2="606" stroke="{INK2}" stroke-width="3" stroke-dasharray="6 6"/>'
             f'<path d="M926,592 l-8,14 h16 z" fill="{INK2}"/>')
    o.append(t(942, 625, "trains B + C, scores all", 18, INK2))
    o.append(box(1100, 640, 436, 180, "5 · Streamlit app", ["one card per to-do,",
                                                            "most urgent first, with the",
                                                            "sentence that proves it"]))
    ax = 1318
    o.append(f'<line x1="{ax}" y1="{y + h}" x2="{ax}" y2="626" stroke="{INK2}" stroke-width="3"/>'
             f'<path d="M{ax},640 l-8,-14 h16 z" fill="{INK2}"/>')
    return svg("fig_pipeline", "".join(o))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--test", required=True)
    ap.add_argument("--robust", required=True)
    ap.add_argument("--size", required=True)
    ap.add_argument("--rule", help="JSON: [[label, before, after, 'pct'|'n15'], ...]")
    ap.add_argument("--n-high", type=int)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    test = {re.sub(r"_test$", "", k): v for k, v in json.load(open(a.test)).items()}
    if a.n_high:
        test["_n_high"] = a.n_high
    figs = [fig_pipeline(), fig_test(test), fig_robust(read_robust(a.robust)), fig_size(read_md_table(a.size))]
    if a.rule:
        fmts = {"pct": lambda v: f"{v:.2f}", "n15": lambda v: f"{round(v * 15)}/15"}
        figs.append(fig_rule([(l, b, af, fmts[f]) for l, b, af, f in json.load(open(a.rule))]))
    html = ("<!doctype html><meta charset='utf-8'><style>body{margin:0;background:#fff}"
            "figure{margin:0 0 24px 0;width:1600px}</style>" + "".join(figs))
    open(a.out, "w", encoding="utf-8").write(html)
    print(f"{len(figs)} figures -> {a.out}")


if __name__ == "__main__":
    main()
