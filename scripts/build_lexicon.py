"""Build the frozen ELSST pole lexicon for the J++ neuron scorer.

Inputs : assets/elsst/ELSST_R7_concepts.csv, lexicon/poles_part*.txt,
         the Qwen3.5-4B tokenizer (assets/qwen_tensors/tokenizer.json),
         assets/jpp_release/excluded_token_ids.json.
Output : lexicon/elsst_poles.json (+ lexicon/build_report.txt).

Two contrast families per concept:
  B (two-pole): written pole A vs pole B lists, only for concepts in poles_part*.txt.
  T (topic)   : every active concept; its own label words vs the label words of its
                ELSST siblings (other narrower terms of the same broader concept;
                top-level concepts use the other top-level concepts).
A word is kept if " word" is one token; otherwise " Word", then " WORD" are tried.
Words in both poles, and excluded (non-alphanumeric) tokens, are dropped.
B needs >= 3 kept words per pole, else status "unreadable".
Split halves for the replication rule are fixed here with a label-seeded shuffle.
"""
from __future__ import annotations

import csv
import functools
import hashlib
import json
import random
import re
import sys
from collections import defaultdict
from pathlib import Path

from tokenizers import Tokenizer

ROOT = Path(__file__).resolve().parents[1]
TOK = ROOT / "assets/qwen_tensors/tokenizer.json"
STOP = {"and", "of", "the", "in", "to", "for", "on", "at", "a", "an", "with", "by", "from", "as", "or", "into", "non",
        # generic ELSST label filler that carries no concept content
        "out", "sub", "against", "general", "other", "related", "special", "use", "type", "types",
        "level", "levels", "persons", "people", "based", "basis", "used"}

tok = Tokenizer.from_file(str(TOK))
excluded = set(json.loads((ROOT / "assets/jpp_release/excluded_token_ids.json").read_text()))


@functools.lru_cache(maxsize=None)
def single_token(word: str, case_fallback: bool):
    """Return (form, token_id) for the first single-token surface form, else None.
    B words use only the form as written; T label words may fall back to Word / WORD
    (labels are upper-case in ELSST, so acronyms and proper nouns need it)."""
    forms = [" " + word]
    if case_fallback:
        forms += [" " + word[:1].upper() + word[1:], " " + word.upper()]
    for f in dict.fromkeys(forms):
        ids = tok.encode(f, add_special_tokens=False).ids
        if len(ids) == 1 and ids[0] not in excluded:
            return f, ids[0]
    return None


def keep(words, case_fallback=False):
    kept, dropped, seen = [], [], set()
    for w in words:
        r = single_token(w, case_fallback)
        if r is None:
            dropped.append(w)
        elif r[1] in seen:
            continue
        else:
            seen.add(r[1])
            kept.append({"word": w, "form": r[0], "token_id": r[1]})
    return kept, dropped


def label_words(label: str):
    label = re.sub(r"\([^)]*\)", " ", label)  # drop parenthetical qualifiers
    return [w.lower() for w in re.findall(r"[A-Za-z]+", label) if len(w) >= 3 and w.lower() not in STOP]


def split(items, label, tag):
    rng = random.Random(int(hashlib.sha256(f"{label}|{tag}".encode()).hexdigest()[:12], 16))
    idx = list(range(len(items)))
    rng.shuffle(idx)
    h = len(idx) // 2
    return sorted(idx[:h]), sorted(idx[h:])


def main():
    rows = [r for r in csv.DictReader(open(ROOT / "assets/elsst/ELSST_R7_concepts.csv", encoding="utf-8-sig"))
            if r["deprecated"] == "false"]
    by_label = {r["prefLabel_en"]: r for r in rows}
    children = defaultdict(list)
    for r in rows:
        for b in filter(None, r["broader_en"].split(" | ")):
            children[b].append(r["prefLabel_en"])
    top = [r["prefLabel_en"] for r in rows if not r["broader_en"]]

    # ---- B lists
    written = {}
    for p in sorted((ROOT / "lexicon").glob("poles_part*.txt")):
        for line in p.read_text(encoding="utf-8").splitlines():
            if not line.strip() or line.startswith("#"):
                continue
            label, a, b, src = [x.strip() for x in line.split("|")]
            if label not in by_label:
                sys.exit(f"unknown ELSST label: {label!r} in {p.name}")
            if label in written:
                sys.exit(f"duplicate B entry: {label}")
            written[label] = ([w.strip() for w in a.split(",") if w.strip()],
                              [w.strip() for w in b.split(",") if w.strip()], src, p.name)
    added = set()
    for line in (ROOT / "lexicon/poles_additions.txt").read_text(encoding="utf-8").splitlines():
        if not line.strip() or line.startswith("#"):
            continue
        label, a, b = [x.strip() for x in line.split("|")]
        if label not in written:
            sys.exit(f"addition for a concept without a B list: {label!r}")
        A0, B0, src, fname = written[label]
        written[label] = (A0 + [w.strip() for w in a.split(",") if w.strip()],
                          B0 + [w.strip() for w in b.split(",") if w.strip()], src, fname)
        added.add(label)

    parents = {r["prefLabel_en"]: [b for b in r["broader_en"].split(" | ") if b in by_label] for r in rows}

    def ancestors(lab):
        out, stack = set(), list(parents[lab])
        while stack:
            x = stack.pop()
            if x not in out:
                out.add(x)
                stack += parents[x]
        return out

    def contrast_set(lab, own_ids):
        """Siblings first; widen one ancestor level at a time until >= 5 contrast words."""
        anc = ancestors(lab)
        level, frontier, S = 0, set(parents[lab]), set()
        if not frontier:
            S = set(top)
        while True:
            for f in frontier:
                S.update(children.get(f, []))
            S -= anc | {lab}
            ws = []
            for s in sorted(S):
                ws += label_words(s)
            kept_ws, _ = keep(list(dict.fromkeys(ws)), case_fallback=True)
            kept_ws = [x for x in kept_ws if x["token_id"] not in own_ids]
            nxt = set().union(*[set(parents[f]) for f in frontier]) if frontier else set()
            if len(kept_ws) >= 5 or not nxt:
                if len(kept_ws) < 5 and parents[lab]:
                    # reached the top of the hierarchy: add the other top-level concepts
                    S |= set(top) - anc - {lab}
                    ws = []
                    for s in sorted(S):
                        ws += label_words(s)
                    kept_ws, _ = keep(list(dict.fromkeys(ws)), case_fallback=True)
                    kept_ws = [x for x in kept_ws if x["token_id"] not in own_ids]
                    level += 1
                break
            level += 1
            frontier = nxt
            # include the new frontier's own children (aunts/uncles of lab)
        if len(kept_ws) > 40:
            rng = random.Random(int(hashlib.sha256(f"{lab}|contrast".encode()).hexdigest()[:12], 16))
            kept_ws = sorted(rng.sample(kept_ws, 40), key=lambda x: x["token_id"])
        return kept_ws, len(S), level

    def own_words(lab):
        r = by_label[lab]
        ws = label_words(lab)
        for alt in filter(None, r["altLabel_en"].split(" | ")):
            ws += label_words(alt)
        return list(dict.fromkeys(ws))

    entries = []
    report = defaultdict(int)
    for r in sorted(rows, key=lambda r: r["prefLabel_en"]):
        lab = r["prefLabel_en"]
        base = {"concept_uri": r["concept_uri"], "label": lab, "broader": r["broader_en"]}
        # B
        if lab in written:
            a_raw, b_raw, src, fname = written[lab]
            overlap = set(a_raw) & set(b_raw)
            a_raw = [w for w in a_raw if w not in overlap]
            b_raw = [w for w in b_raw if w not in overlap]
            A, da = keep(a_raw)
            B, db = keep(b_raw)
            common = {x["token_id"] for x in A} & {x["token_id"] for x in B}
            A = [x for x in A if x["token_id"] not in common]
            B = [x for x in B if x["token_id"] not in common]
            ok = len(A) >= 3 and len(B) >= 3
            e = dict(base, kind="B", source=src, file=fname, added_after_filter=lab in added,
                     status="ok" if ok else "unreadable",
                     poleA=A, poleB=B, dropped=da + db + sorted(overlap),
                     splitA=split(A, lab, "A"), splitB=split(B, lab, "B"))
            entries.append(e)
            report["B_" + e["status"]] += 1
        # T (every concept)
        A, da = keep(own_words(lab), case_fallback=True)
        a_ids = {x["token_id"] for x in A}
        B, n_contrast, level = contrast_set(lab, a_ids)
        status = "ok" if (len(A) >= 2 and len(B) >= 5) else ("single_word" if (len(A) == 1 and len(B) >= 5) else "unreadable")
        e = dict(base, kind="T", source="elsst_hierarchy", status=status, poleA=A, poleB=B,
                 dropped=da, n_contrast_concepts=n_contrast, contrast_level=level,
                 splitA=split(A, lab, "TA"), splitB=split(B, lab, "TB"))
        entries.append(e)
        report["T_" + status] += 1

    out = ROOT / "lexicon/elsst_poles.json"
    out.write_text(json.dumps({"elsst_csv_sha256": hashlib.sha256((ROOT / "assets/elsst/ELSST_R7_concepts.csv").read_bytes()).hexdigest(),
                               "tokenizer": str(TOK.name), "entries": entries}, ensure_ascii=False, indent=1), encoding="utf-8")
    nB = [e for e in entries if e["kind"] == "B"]
    kept_words = sum(len(e["poleA"]) + len(e["poleB"]) for e in nB)
    drop_words = sum(len(e["dropped"]) for e in nB)
    lines = [f"active concepts: {len(rows)}", f"B written: {len(written)}"]
    lines += [f"{k}: {v}" for k, v in sorted(report.items())]
    lines.append(f"B words kept {kept_words}, dropped {drop_words} ({drop_words/(kept_words+drop_words):.1%})")
    lines.append("B unreadable: " + ", ".join(e["label"] for e in nB if e["status"] != "ok"))
    lines.append(f"sha256 elsst_poles.json: {hashlib.sha256(out.read_bytes()).hexdigest()}")
    (ROOT / "lexicon/build_report.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
