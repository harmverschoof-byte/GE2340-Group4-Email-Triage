"""Combine all labels into one dataset and make the FROZEN train / validation / test split.

Usage (from the repository root):
    python src/make_split.py            # needs labels of all owners
    python src/make_split.py --allow-missing   # dry run with the labels that exist now

Reads   : data/raw_parsed_inputs/inputs_<owner>.jsonl          (the emails)
          data/annotations/labels_<owner>.jsonl                (own emails)
          data/annotations/labels_shared_<owner>.jsonl         (the 30 shared emails)
Writes  : data/splits/train.jsonl, val.jsonl, test.jsonl        (one email per line: input fields + "label")
          data/splits/split_ids.csv                             (email_id, owner, split, category, group)
          data/splits/SPLIT_INFO.md                             (sizes, category table, fingerprint)

Rules (Phase 2 plan):
- Shared emails: the label of the email's OWNER is used as the gold label (the owner knows the context);
  the other two labels are only used for the agreement score.
- Grouped: emails of one thread (same subject after removing Re:/Fw:) or with (almost) the same text always
  go to the same split, so the model never sees a near-copy of a test email during training.
- Stratified by email category, 70/15/15, fixed seed 2340.
- The fingerprint (first 12 characters of a SHA-256 over the sorted ids per split) is posted in the group chat.
  If it changes, the split changed. Nobody touches the test set until the final evaluation.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

OWNERS = ["harm", "nikolaus", "jose"]
IN_DIR, ANN_DIR, OUT_DIR = Path("data/raw_parsed_inputs"), Path("data/annotations"), Path("data/splits")
RATIOS = {"train": 0.70, "val": 0.15, "test": 0.15}
SEED = 2340
GENERIC_SUBJECTS = {"recent canvas notifications"}  # weekly reports: same subject, different content


def read_jsonl(p: Path) -> list[dict]:
    return [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]


def norm_subject(s: str) -> str:
    s = s.lower()
    s = re.sub(r"^\s*((re|fw|fwd|aw|ext)\s*:\s*|\[ext\]\s*)+", "", s)  # only real prefixes ("Re:", not "Recent")
    s = re.sub(r"\[ext\]\s*", "", s)
    return re.sub(r"[^a-z0-9]+", " ", s).strip()


def body_key(text: str) -> str:
    """Same key for emails whose whole text is identical apart from numbers, links and placeholders
    (e.g. 'Homework 2' and 'Homework 4' from one template). Reports that only share a header differ."""
    t = re.sub(r"\[[A-Z_]+\]|https?://\S+", " ", text.lower())
    t = re.sub(r"[^a-z]+", "", t)
    return hashlib.sha1(t.encode()).hexdigest() if len(t) > 80 else ""


class UnionFind:
    def __init__(self): self.p = {}
    def find(self, x):
        self.p.setdefault(x, x)
        while self.p[x] != x:
            self.p[x] = self.p[self.p[x]]; x = self.p[x]
        return x
    def union(self, a, b): self.p[self.find(a)] = self.find(b)


def load(allow_missing: bool):
    emails, labels, missing = {}, {}, []
    for o in OWNERS:
        f = IN_DIR / f"inputs_{o}.jsonl"
        if not f.exists():
            missing.append(str(f)); continue
        for e in read_jsonl(f):
            emails[e["email_id"]] = {**e, "owner": o}
    shared = set()
    sf = ANN_DIR / "shared_ids.txt"
    if sf.exists():
        shared = {l.strip() for l in sf.read_text(encoding="utf-8").splitlines() if l.strip()}
    for o in OWNERS:
        own = ANN_DIR / f"labels_{o}.jsonl"
        if own.exists():
            for l in read_jsonl(own):
                labels[l["email_id"]] = l
        else:
            missing.append(str(own))
        sh = ANN_DIR / f"labels_shared_{o}.jsonl"
        if sh.exists():  # gold for a shared email = the label of its owner
            for l in read_jsonl(sh):
                if l["email_id"].startswith(o + "_"):
                    labels[l["email_id"]] = l
        else:
            missing.append(str(sh))
    if missing and not allow_missing:
        sys.exit("Missing files (use --allow-missing for a dry run):\n  " + "\n  ".join(missing))
    rows = []
    for eid, lab in labels.items():
        if eid not in emails:
            print(f"WARNING: label for unknown email {eid} skipped"); continue
        e = emails[eid]
        rows.append({"email_id": eid, "owner": e["owner"], "date": e.get("date"), "sender": e.get("sender"),
                     "subject": e.get("subject"), "clean_body": e.get("clean_body"),
                     "attachments": e.get("attachments", []), "shared": eid in shared, "label": lab})
    unlabelled = [i for i in emails if i not in labels and not emails[i].get("image_unreadable")]
    return rows, missing, unlabelled


def make_groups(rows):
    uf = UnionFind()
    by_subject, by_body = {}, {}
    for r in rows:
        uf.find(r["email_id"])
        s = norm_subject(r["subject"] or "")
        if s and s not in GENERIC_SUBJECTS:
            k = (r["owner"], s)
            if k in by_subject: uf.union(r["email_id"], by_subject[k])
            else: by_subject[k] = r["email_id"]
        b = body_key(r["clean_body"] or "")
        if b:
            if b in by_body: uf.union(r["email_id"], by_body[b])
            else: by_body[b] = r["email_id"]
    groups = defaultdict(list)
    for r in rows:
        groups[uf.find(r["email_id"])].append(r)
    return list(groups.values())


def split(groups):
    rng = random.Random(SEED)
    rng.shuffle(groups)
    total = Counter(r["label"]["category"] for g in groups for r in g)
    # rare categories first (so each split gets its share), within a category the big groups first
    groups.sort(key=lambda g: (min(total[r["label"]["category"]] for r in g), -len(g)))
    n = sum(total.values())
    have = {s: Counter() for s in RATIOS}
    size = Counter()
    assign = {}
    for g in groups:
        cats = Counter(r["label"]["category"] for r in g)
        def cost(s):  # 1) how many emails of this group's categories the split still lacks (absolute);
                      # 2) tie-break: relative shortfall in total size. Lowest cost = best split.
            need = sum(k * (RATIOS[s] * total[c] - have[s][c]) for c, k in cats.items()) / len(g)
            size_gap = (RATIOS[s] * n - size[s]) / (RATIOS[s] * n)
            return (-round(need, 6), -size_gap)
        best = min(RATIOS, key=lambda s: (cost(s), s))
        for r in g:
            assign[r["email_id"]] = best
        have[best].update(cats); size[best] += len(g)
    return assign


def fingerprint(assign):
    h = hashlib.sha256()
    for s in RATIOS:
        h.update((s + ":" + ",".join(sorted(i for i, v in assign.items() if v == s)) + "\n").encode())
    return h.hexdigest()[:12]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--allow-missing", action="store_true", help="dry run with the labels that exist now")
    args = ap.parse_args()
    rows, missing, unlabelled = load(args.allow_missing)
    groups = make_groups(rows)
    assign = split(groups)
    fp = fingerprint(assign)
    gid = {r["email_id"]: i for i, g in enumerate(groups) for r in g}

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for s in RATIOS:
        with open(OUT_DIR / f"{s}.jsonl", "w", encoding="utf-8") as f:
            for r in sorted(rows, key=lambda r: r["email_id"]):
                if assign[r["email_id"]] == s:
                    f.write(json.dumps(r, ensure_ascii=False) + "\n")
    with open(OUT_DIR / "split_ids.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f); w.writerow(["email_id", "owner", "split", "category", "urgency", "n_items", "group"])
        for r in sorted(rows, key=lambda r: (assign[r["email_id"]], r["email_id"])):
            w.writerow([r["email_id"], r["owner"], assign[r["email_id"]], r["label"]["category"],
                        r["label"].get("urgency"), len(r["label"]["items"]), gid[r["email_id"]]])

    cats = sorted({r["label"]["category"] for r in rows})
    table = ["| category | " + " | ".join(RATIOS) + " | total |", "|---|" + "---|" * (len(RATIOS) + 1)]
    for c in cats + ["**all emails**", "items"]:
        cells = []
        for s in RATIOS:
            sel = [r for r in rows if assign[r["email_id"]] == s]
            if c == "items": cells.append(sum(len(r["label"]["items"]) for r in sel))
            elif c.startswith("**"): cells.append(len(sel))
            else: cells.append(sum(r["label"]["category"] == c for r in sel))
        table.append(f"| {c} | " + " | ".join(map(str, cells)) + f" | {sum(cells)} |")
    owners = Counter(r["owner"] for r in rows)
    multi = [g for g in groups if len(g) > 1]
    info = [
        "# Frozen split", "",
        f"**Fingerprint: `{fp}`**  (seed {SEED}, ratios 70/15/15, stratified by email category, grouped by thread)", "",
        f"Emails: {len(rows)} ({', '.join(f'{o} {n}' for o, n in owners.items())}); "
        f"groups: {len(groups)}, of which {len(multi)} with more than one email (largest {max(map(len, groups))}).", "",
        *table, "",
        "Shared emails use the owner's label as gold label. Do not change the split; do not look at test until the final evaluation.",
    ]
    if missing:
        info += ["", "⚠️ DRY RUN – missing files:", *[f"- {m}" for m in missing]]
    (OUT_DIR / "SPLIT_INFO.md").write_text("\n".join(info) + "\n", encoding="utf-8")
    print("\n".join(info))
    if unlabelled:
        print(f"\nNote: {len(unlabelled)} parsed emails have no label (not in the dataset).")


if __name__ == "__main__":
    main()
