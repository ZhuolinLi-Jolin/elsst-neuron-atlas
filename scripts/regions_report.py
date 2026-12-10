"""Write results/regions/regions.md from regions.py outputs, and fill the gist column of
regions.csv from regions_gist.csv (short labels written after reading each region's automatic
name and words; each row repeats the auto_name it was written for, and a mismatch stops the script).
Usage: regions_report.py [--dir results/regions] [--examples NEURON ...]
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BANDS = [(0, 4), (5, 11), (12, 19), (20, 25), (26, 31)]
FORM_TAGS = ("(spelling)", "(word form)", "(grammar)")


def read_csv(p):
    with open(p, encoding="utf-8") as f:
        return list(csv.DictReader(f))


def write_csv(p, rows):
    with open(p, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def kept(r):
    return r["stability_grade"] in ("stable", "moderate")


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", type=Path, default=ROOT / "results/regions")
    ap.add_argument("--examples", nargs="*", default=["L22.N977", "L24.N8150", "L27.N3243"])
    args = ap.parse_args()
    D = args.dir
    meta = json.loads((D / "regions_meta.json").read_text(encoding="utf-8"))
    regs = read_csv(D / "regions.csv")
    units = read_csv(D / "region_neurons.csv")

    gp = D / "regions_gist.csv"
    if gp.exists():
        gist = {g["region"]: g for g in read_csv(gp)}
        for r in regs:
            g = gist.get(r["region"])
            if g:
                assert g["auto_name"] == r["auto_name"], f"gist for {r['region']} was written for another run"
                r["gist"] = g["gist"]
        write_csv(D / "regions.csv", regs)

    L = ["# Neuron regions: summary\n"]
    L.append("The rules are in the Regions section of `README.md`. A region is a group of neurons that write the same concept axis; "
             "it describes write directions, not firing conditions. `gist` is a short label written after reading the automatic "
             "name and the end words, and is an interpretation; the formal name is `auto_name`.\n")
    L.append("## Overview\n")
    L.append(f"- Clustered neurons: {meta['units']} (at least one non-literal pair). The {meta['word_neurons']} word neurons, with literal pairs only, are not clustered.")
    L.append(f"- Features: each neuron's S on {meta['concept_columns']} concepts.")
    L.append(f"- Cut τ = {meta['tau']:.3f}, the {meta['tau_quantile'] * 100:.0f}th percentile of |cos| over {meta['n_null_pairs']:,} random pairs of lens neurons.")
    L.append(f"- Regions (≥ {meta['min_size']} neurons): {meta['n_regions']}, covering {meta['units_in_regions']} neurons "
             f"({meta['units_in_regions'] / meta['units']:.0%}); the largest has {meta['largest_region']}.")
    sc = meta["stability_counts"]
    L.append(f"- Stability over {meta['n_bootstrap']} concept resamples: {sc['stable']} stable (≥ 0.75), {sc['moderate']} moderate (0.6–0.75), {sc['unstable']} unstable (< 0.6).")
    sd = meta.get("sides_counts", {})
    L.append(f"- Ends with the pole words of the top three concepts: both ends {sd.get('both', 0)}, plus end only {sd.get('plus_only', 0)}, "
             f"minus end only {sd.get('minus_only', 0)}, neither {sd.get('neither', 0)}.")
    if meta.get("compare"):
        c = meta["compare"]
        L.append(f"- {c['lens'].upper()} lens: τ = {c['tau']:.3f}, {c['n_regions']} regions covering {c['units_in_regions']} neurons; "
                 f"ARI between the two full partitions = {c['ari_all_clusters']:.2f}.")
    form = [r for r in regs if kept(r) and r["gist"].endswith(FORM_TAGS)]
    if form:
        pk = sorted(int(r["peak_layer"]) for r in form)
        L.append(f"- By gist, {len(form)} of the {sum(kept(r) for r in regs)} stable or moderate regions ({sum(int(r['n_neurons']) for r in form)} neurons) "
                 f"have end words that share a spelling or grammatical form rather than a meaning (gist tagged spelling, word form or grammar; "
                 f"for example words starting with col-, plural nouns, -ing forms). Their peak layers are L{pk[0]}–{pk[-1]}, "
                 f"and {sum(x >= 26 for x in pk)} of them peak at L26 or later.")

    L.append("\n## Stability by region size\n")
    L.append("| Neurons | Regions | Stable | Moderate | Unstable | Median best R-lens Jaccard |")
    L.append("| --- | --- | --- | --- | --- | --- |")
    for lo, hi in [(5, 9), (10, 19), (20, 49), (50, 10 ** 6)]:
        rs = [r for r in regs if lo <= int(r["n_neurons"]) <= hi]
        if rs:
            g = Counter(r["stability_grade"] for r in rs)
            cj = sorted(float(r["compare_jaccard"]) for r in rs if r["compare_jaccard"])
            med = f"{cj[len(cj) // 2]:.2f}" if cj else ""
            L.append(f"| {lo}–{hi if hi < 10 ** 6 else ''} | {len(rs)} | {g['stable']} | {g['moderate']} | {g['unstable']} | {med} |")

    L.append("\n## By peak layer\n")
    L.append("| Peak layers | Regions | Stable or moderate | Neurons |")
    L.append("| --- | --- | --- | --- |")
    for lo, hi in BANDS:
        rs = [r for r in regs if lo <= int(r["peak_layer"]) <= hi]
        L.append(f"| L{lo}–{hi} | {len(rs)} | {sum(kept(r) for r in rs)} | {sum(int(r['n_neurons']) for r in rs)} |")

    L.append("\n## Stable and moderate regions, by size\n")
    L.append("Layers = 10th–90th percentile (peak). Ends: `both` = both ends carry pole words of the top three concepts; `plus_only` / `minus_only` = one end only.\n")
    L.append("| Region | Gist | Neurons | Layers | Stability | R lens | Ends | Automatic name | Plus-end words | Minus-end words |")
    L.append("| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |")
    for r in regs:
        if kept(r):
            L.append(f"| {r['region']} | {r['gist']} | {r['n_neurons']} | {r['layer_q10']}–{r['layer_q90']} ({r['peak_layer']}) | "
                     f"{float(r['stability']):.2f} | {r['compare_jaccard']} | {r['sides']} | {r['auto_name']} | "
                     f"{', '.join(r['words_plus'].split(', ')[:5])} | {', '.join(r['words_minus'].split(', ')[:5])} |")
    n_un = sum(not kept(r) for r in regs)
    L.append(f"\nThe {n_un} unstable regions are listed in `regions.csv` only, without a gist.")

    L.append("\n## Examples\n")
    byreg = {}
    for u in units:
        byreg.setdefault(u["region"], []).append(u)
    rmap = {r["region"]: r for r in regs}
    for n in args.examples:
        u = next((u for u in units if u["neuron"] == n), None)
        if u is None or u["region"] in ("none", "word"):
            L.append(f"- {n}: not in a region ({u['region'] if u else 'unnamed'})\n")
            continue
        r = rmap[u["region"]]
        L.append(f"### {n} → {r['region']}{': ' + r['gist'] if r['gist'] else ''}\n")
        L.append(f"- Automatic name: {r['auto_name']}; domain: {r['domain']}")
        L.append(f"- {r['n_neurons']} neurons ({r['n_L31']} in layer 31), layers {r['layer_min']}–{r['layer_max']}, "
                 f"core {r['layer_q10']}–{r['layer_q90']}, peak L{r['peak_layer']}; {r['n_negative_orientation']} with orientation −1")
        L.append(f"- Stability {r['stability']}, best R-lens Jaccard {r['compare_jaccard']}, mean |cos| {r['mean_abs_cos']}, ends {r['sides']}")
        L.append(f"- Top 10 concepts (loading): {r['top_concepts']}")
        L.append(f"- Plus-end words: {r['words_plus']}")
        L.append(f"- Minus-end words: {r['words_minus']}\n")
        mem = sorted(byreg[u["region"]], key=lambda x: -float(x["cos_to_axis"]))[:12]
        L.append("| Neuron | Orientation | \\|cos\\| to axis | Atlas name | n_concepts |")
        L.append("| --- | --- | --- | --- | --- |")
        for m in mem:
            L.append(f"| {m['neuron']} | {int(m['orientation']):+d} | {float(m['cos_to_axis']):.2f} | {m['atlas_name']} | {m['n_concepts']} |")
        L.append("")

    L.append("## Limits\n")
    L.append("- A region describes write directions, not firing conditions or causal effects.")
    L.append("- The features are S values on ELSST concepts. Domains with many ELSST concepts, such as education topic contrasts, take up more dimensions, so similarity leans toward them.")
    L.append("- In a region with one meaningful end (`plus_only` / `minus_only`), a minus sign in the automatic name only places the contrast pole at the other end; that end need not carry matching words.")
    L.append("- Early-layer neurons differ most between J++ and the other lenses (see `results/summary.md`), so regions centred on early layers depend more on J++ itself.")
    (D / "regions.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print(f"wrote {D / 'regions.md'} ({len(L)} lines)")


if __name__ == "__main__":
    main()
