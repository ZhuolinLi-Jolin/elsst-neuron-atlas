"""Write results/summary.md from assign.py and name_atlas.py outputs: coverage, layer distribution,
write directions, null calibration, lens agreement, worked examples, and limits.
Usage: report.py [--resultdir results] [--examples LABEL ...]
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def read_csv(p):
    with open(p, encoding="utf-8") as f:
        return list(csv.DictReader(f))


def bar(n, top, width=30):
    return "█" * round(width * n / top) if top else ""


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--resultdir", type=Path, default=ROOT / "results")
    ap.add_argument("--examples", nargs="*", default=["TRUST IN GOVERNMENT", "HOME OWNERSHIP", "INCOME", "TRUST"])
    ap.add_argument("--n-top", type=int, default=15)
    args = ap.parse_args()
    R = args.resultdir
    summ = json.loads((R / "summary.json").read_text(encoding="utf-8"))
    concepts = read_csv(R / "concepts.csv")
    pairs = read_csv(R / "concept_neurons.csv")
    lenses = [c[2:] for c in pairs[0].keys() if c.startswith("S_") and c not in ("S_half1", "S_half2")] if pairs else []
    share = {(p["label"], p["kind"], p["neuron"]): p for p in read_csv(R / "pole_share.csv")}
    by_concept = defaultdict(list)
    for p in pairs:
        by_concept[(p["label"], p["kind"])].append(p)

    L = []
    L.append("# ELSST × J++: summary of MLP write directions in Qwen3.5-4B\n")
    L.append(f"- Main lens: `{summ['main_lens']}`; lexicon sha256 `{summ['lexicon_sha256']}`")
    L.append("- The rules are in `README.md`. A neuron here is the write direction of an MLP channel, not a firing condition.\n")

    L.append("## Coverage\n")
    L.append("| Contrast | Readable | Pass (BH, q ≤ 0.05) | With a neuron | With a non-literal neuron | (concept, neuron) pairs | Literal pairs | Truncated |")
    L.append("| --- | --- | --- | --- | --- | --- | --- | --- |")
    for k, v in summ["by_kind"].items():
        L.append(f"| {k} | {v['readable']} | {v['bh_pass']} | {v['with_neuron']} | {v['with_semantic_neuron']} | "
                 f"{v['pairs']} | {v['lexical_pairs']} | {v['truncated']} |")
    unread = defaultdict(int)
    for c in concepts:
        if c["status"] == "unreadable":
            unread[c["kind"]] += 1
    L.append(f"\nUnreadable: {unread['B']} B and {unread['T']} T concepts (`status` column of `concepts.csv`).")
    L.append(f"\nNamed neurons in layers 0–30: {summ['named_neurons_L0_30']}, of which "
             f"{summ['semantic_named_neurons_L0_30']} have at least one non-literal concept.")
    if "L31_logit" in summ:
        s = summ["L31_logit"]
        L.append(f"Layer 31 (logit lens only): {s['bh_pass']} concepts pass and {s['named_neurons']} neurons are named.")

    L.append("\n## Named neurons per layer\n")
    L.append("```")
    byl = summ["named_neurons_by_layer"]
    top = max(byl) if byl else 0
    for l, n in enumerate(byl):
        L.append(f"L{l:<3d}{n:6d} {bar(n, top)}")
    L.append("```")

    ps = json.loads((R / "pole_share.json").read_text(encoding="utf-8"))
    L.append("\n## Write directions\n")
    L.append("S is a difference between two poles, so one pole alone can give a neuron a high score. The table splits pairs and "
             f"neurons by the share of |S| that the favoured pole supplies: at least {ps['rule']['toward_at_least']:.0%} is `toward` (it raises that pole's words), "
             f"at most {ps['rule']['away_at_most']:.0%} is `away` (it lowers the opposite pole's words), and the rest is `both`. "
             "The values of each pair are in `pole_share.csv`.\n")
    L.append("| | Count | Toward | Both | Away |")
    L.append("| --- | --- | --- | --- | --- |")
    labels = {"B_nonliteral": "B pairs, non-literal", "B_literal": "B pairs, literal",
              "T_nonliteral": "T pairs, non-literal", "T_literal": "T pairs, literal"}
    for nm, c in [(labels[k], v) for k, v in ps["pairs_L0_30"].items()] + [("Named neurons, L0–30", ps["neurons_L0_30"]), ("Named neurons, L31", ps["neurons_L31"])]:
        L.append(f"| {nm} | {c['n']} | " + " | ".join(f"{c[k]} ({c[k] / c['n']:.0%})" for k in ("toward", "both", "away")) + " |")

    L.append("\n## Null calibration\n")
    L.append("Each size stratum has 1,000 null rows per null. The table gives the 95th percentile of the null concept statistic "
             "(the maximum R over all neurons) and the share of lexicon-word null rows above the random-token threshold. "
             "The nominal share is 5%; a larger share means the random-token null alone is too lenient, so the threshold "
             "is the larger of the two.\n")
    L.append("| Stratum | Random-token q95 | Lexicon-word q95 | Lexicon-word null above random-token q95 |")
    L.append("| --- | --- | --- | --- |")
    th = summ["thresholds_q95"]
    for s in sorted({k.split("|")[1] for k in th}):
        L.append(f"| {s} | {th.get('null_random|' + s, '')} | {th.get('null_lexicon|' + s, '')} | "
                 f"{summ['lexicon_null_above_random_q95'].get(s, float('nan')):.1%} |")

    if summ.get("lens_agreement"):
        L.append("\n## Lens comparison\n")
        L.append("| Lens | Pairs passing | Jaccard with J++ | J++ pairs also passing | Same sign of S | Concepts passing |")
        L.append("| --- | --- | --- | --- | --- | --- |")
        for k, v in summ["lens_agreement"].items():
            f = lambda x: "" if x is None else f"{x:.1%}"
            L.append(f"| {k} | {v['n_pairs']} | {f(v['jaccard'])} | {f(v['frac_main_pairs_passing'])} | "
                     f"{f(v['sign_agreement'])} | {v['n_concepts_bh']} |")

    jp = [p for p in pairs if p["lens"] == summ["main_lens"]]
    if jp and lenses:
        L.append("\nShare of J++ pairs that also pass under the other lenses, by layer band:\n")
        L.append("| Layers | Pairs | " + " | ".join(f"Also pass {x}" for x in lenses) + " | Literal |")
        L.append("|" + " --- |" * (3 + len(lenses)))
        for lo, hi in [(0, 4), (5, 11), (12, 19), (20, 25), (26, 30)]:
            ps = [p for p in jp if lo <= int(p["layer"]) <= hi]
            if ps:
                L.append(f"| L{lo}–{hi} | {len(ps)} | "
                         + " | ".join(f"{sum(p['pass_' + x] == '1' for p in ps) / len(ps):.0%}" for x in lenses)
                         + f" | {sum(p['lexical'] == '1' for p in ps) / len(ps):.0%} |")

    cnt = defaultdict(set)
    for p in jp:
        cnt[p["neuron"]].add(f"{p['label']}{'' if p['kind'] == 'B' else '[T]'}{p['sign']}")
    if cnt:
        L.append("\n## Hub neurons\n")
        for k in ("B", "T"):
            ps = [p for p in jp if p["kind"] == k]
            if ps:
                L.append(f"- Of the {k} pairs, "
                         f"{sum(len(cnt[p['neuron']]) >= 5 for p in ps) / len(ps):.0%} sit on neurons assigned to 5 or more concepts, and "
                         f"{sum(len(cnt[p['neuron']]) >= 10 for p in ps) / len(ps):.0%} on neurons assigned to 10 or more.")
        L.append(f"- {sum(len(v) >= 5 for v in cnt.values())} of the {len(cnt)} named neurons are assigned to 5 or more concepts. "
                 "They write a direction shared by several concepts, such as valence. `neuron_atlas.csv` names each neuron after "
                 "its strongest concept only, so read the name together with `n_concepts`.\n")
        L.append("| Neuron | Concepts | First 12 concepts ([T] = topic contrast; +/− = sign of S) |")
        L.append("| --- | --- | --- |")
        for n, v in sorted(cnt.items(), key=lambda kv: -len(kv[1]))[:12]:
            L.append(f"| {n} | {len(v)} | {', '.join(sorted(v)[:12])} |")

    L.append("\n## Examples\n")
    for lab in args.examples:
        for kind in ("B", "T"):
            c = next((c for c in concepts if c["label"] == lab and c["kind"] == kind), None)
            if c is None:
                continue
            L.append(f"### {lab} ({kind})\n")
            L.append(f"- Pole A: {c['poleA']}")
            L.append(f"- Pole B: {c['poleB'][:300]}")
            if c["status"] == "unreadable":
                L.append("- Unreadable\n")
                continue
            L.append(f"- Max R {c['max_R']} (threshold {c['threshold']}), p {c['p']}, q {c['q']}; max-|S| test q {c['q_absS']}; "
                     f"{c['n_neurons']} neurons ({c['n_semantic']} non-literal)\n")
            allp = [share[(lab, kind, p["neuron"])] for p in by_concept[(lab, kind)] if p["lens"] == summ["main_lens"]]
            if allp:
                n = lambda s, d: sum((float(x["S"]) > 0) == s and x["direction"] == d for x in allp)
                L.append(f"- Directions in layers 0–30: {sum(float(x['S']) > 0 for x in allp)} neurons favour pole A ({n(True, 'toward')} toward A, "
                         f"{n(True, 'both')} both, {n(True, 'away')} away from B) and {sum(float(x['S']) < 0 for x in allp)} favour pole B "
                         f"({n(False, 'toward')} toward B, {n(False, 'both')} both, {n(False, 'away')} away from A)\n")
            ps = sorted(by_concept[(lab, kind)], key=lambda p: -abs(float(p["S"])))[: args.n_top]
            if ps:
                head = "| Neuron | S | Writes toward | Writes away from | R | Halves | Literal | Top word (share) |" + "".join(f" S_{x} | pass_{x} |" for x in lenses)
                L.append(head)
                L.append("|" + " --- |" * (8 + 2 * len(lenses)))
                for p in ps:
                    x = share[(lab, kind, p["neuron"])]
                    row = (f"| {p['neuron']} ({p['lens']}) | {float(p['S']):+.2f} | {x['writes_toward']} | {x['writes_away_from']} | {float(p['R']):.2f} | {float(p['S_half1']):+.2f} / {float(p['S_half2']):+.2f} | "
                           f"{'yes' if p['lexical'] == '1' else ''} | {p['top_word']} ({float(p['top_word_share']):.0%}) |")
                    for x in lenses:
                        row += f" {p['S_' + x]} | {p['pass_' + x]} |"
                    L.append(row)
                L.append("")

    L.append("## Concepts with the most non-literal neurons\n")
    ranked = sorted((c for c in concepts if c.get("n_semantic") not in ("", None)), key=lambda c: -int(c["n_semantic"]))[:25]
    L.append("| Concept | Contrast | Non-literal neurons | Literal | Peak layer |")
    L.append("| --- | --- | --- | --- | --- |")
    for c in ranked:
        L.append(f"| {c['label']} | {c['kind']} | {c['n_semantic']} | {c['n_lexical']} | {c['peak_layer']} |")

    L.append("\n## Limits\n")
    L.append("- The 4B J++ lens was fit on 64 WikiText prompts. Its readouts are hypotheses about write directions, not causal labels.")
    L.append("- Only single-token words can be read. A multi-word concept is read through its component words, which bring in their own meanings.")
    L.append("- A write direction is not a firing condition. When a neuron fires and whether it changes the answer need forward passes and interventions.")
    L.append("- A T contrast locates a concept relative to its ELSST neighbours, not relative to its opposite.")
    (R / "summary.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print(f"wrote {R / 'summary.md'} ({len(L)} lines)")


if __name__ == "__main__":
    main()
