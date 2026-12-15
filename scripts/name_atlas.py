"""Name the neurons of neuron_atlas.csv by what they actually write.

S = mean z(pole A) - mean z(pole B), so a neuron can pass a concept by writing strongly along one
pole only. assign.py names a neuron from the sign of S alone. This script measures how much of |S|
each pole supplies and rewrites the name columns. It changes neither the concept a neuron is
assigned to nor any score, test or region.

For a pair with sign s, the favoured pole is A if s > 0 and B otherwise. `toward` is the part of |S|
from the favoured pole and `away` the part from the opposite pole; toward + away = |S|.
  toward / |S| >= 0.75  direction "toward"  (writes toward the favoured pole)
  toward / |S| <= 0.25  direction "away"    (writes away from the opposite pole)
  otherwise             direction "both"
Listed words are the pole words the neuron moves most in that direction: up to 4, strongest first,
each with |z| >= 3 in the vocabulary distribution (the strongest one is always listed).

Name format: `LABEL [axis]: toward w` / `away from w` / `toward w, away from w`, where axis is
`a↔b` for a B contrast and `vs neighbours` for a T contrast.

Writes results/pole_share.csv (one row per pair) and pole_share.json (counts), and updates
neuron_atlas.csv and the atlas_name column of regions/region_neurons.csv in place. Run after
assign.py; running it again gives the same files.
"""
import csv
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file

sys.path.insert(0, str(Path(__file__).resolve().parent))
import assign  # noqa: E402
import score  # noqa: E402

RES = score.ROOT / "results"
HI, LO, Z_MIN, N_WORDS = 0.75, 0.25, 3.0, 4
COLS = ["neuron", "layer", "channel", "lens", "n_concepts", "n_semantic", "name", "direction", "writes_toward",
        "writes_away_from", "concept", "kind", "S", "toward_share", "ratio_to_threshold", "lexical", "second_concept"]


def read(path):
    with open(path, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def write(path, rows, cols):
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, cols)
        w.writeheader()
        w.writerows(rows)


def moved(words, z, sign):
    """Pole words pushed in direction `sign`, strongest first."""
    o = sorted(range(len(words)), key=lambda i: -sign * z[i])[:N_WORDS]
    return [words[i] for k, i in enumerate(o) if k == 0 or sign * z[i] >= Z_MIN]


def describe(e, S, za, zb):
    """(direction, share from the favoured pole, words toward, words away) from per-word z-scores."""
    fav, opp = ("poleA", "poleB") if S > 0 else ("poleB", "poleA")
    zf, zo = (za, zb) if S > 0 else (zb, za)
    share = zf.mean() / abs(zf.mean() - zo.mean())
    d = "toward" if share >= HI else "away" if share <= LO else "both"
    tw = moved([x["word"] for x in e[fav]], zf, 1) if d != "away" else []
    aw = moved([x["word"] for x in e[opp]], zo, -1) if d != "toward" else []
    return d, share, tw, aw


def new_name(e, tw, aw):
    axis = f"{e['poleA'][0]['word']}↔{e['poleB'][0]['word']}" if e["kind"] == "B" else "vs neighbours"
    parts = ([f"toward {tw[0]}"] if tw else []) + ([f"away from {aw[0]}"] if aw else [])
    return f"{e['label']} [{axis}]: {', '.join(parts)}"


def main():
    lex = json.loads((score.ROOT / "lexicon/elsst_poles.json").read_text(encoding="utf-8"))
    E = {(e["label"], e["kind"]): e for e in lex["entries"] if e["status"] in ("ok", "single_word")}
    P = read(RES / "concept_neurons.csv")
    atlas = read(RES / "neuron_atlas.csv")

    W, g = score.load_head()
    keep = torch.ones(W.shape[0], dtype=torch.bool)
    keep[torch.tensor(sorted(json.loads((score.ROOT / "assets/jpp_release/excluded_token_ids.json").read_text())))] = False
    mu, Sigma = score.vocab_stats(W, keep)
    downs = load_file(str(score.ROOT / "assets/qwen_tensors/down_proj.safetensors"))
    reader = assign.Reader("jpp", W, g, Sigma, downs)  # layer 31 falls back to the logit lens
    by_layer = defaultdict(list)
    for i, p in enumerate(P):
        by_layer[int(p["layer"])].append(i)
    D = [None] * len(P)
    for l, idx in sorted(by_layer.items()):
        Yn = reader.yn(l)
        for i in idx:
            p, e = P[i], E[P[i]["label"], P[i]["kind"]]
            y = Yn[:, int(p["channel"])]
            za, zb = (((W[[x["token_id"] for x in e[k]]] - mu) @ y).numpy() for k in ("poleA", "poleB"))
            S = float(p["S"])
            assert abs(za.mean() - zb.mean() - S) < 2e-2, (p["neuron"], p["label"], "pole parts do not add up to S")
            d, share, tw, aw = describe(e, S, za, zb)
            D[i] = dict(label=p["label"], kind=p["kind"], neuron=p["neuron"], lens=p["lens"], S=p["S"], lexical=p["lexical"],
                        z_poleA=f"{za.mean():.3f}", z_poleB=f"{zb.mean():.3f}", toward_share=f"{share:.3f}", direction=d,
                        writes_toward="/".join(tw), writes_away_from="/".join(aw))

    # the atlas concept of a neuron is the one assign.py chose; find its pair
    pairs = defaultdict(list)
    for i, p in enumerate(P):
        pairs[p["neuron"]].append(i)
    best = {}
    for a in atlas:
        if not a["name"]:
            continue
        if "concept" in a:
            hit = [i for i in pairs[a["neuron"]] if (P[i]["label"], P[i]["kind"]) == (a["concept"], a["kind"])]
        else:
            hit = [i for i in pairs[a["neuron"]] if assign.name(E[P[i]["label"], P[i]["kind"]], float(P[i]["S"]))[0] == a["name"]
                   and P[i]["kind"] == a["kind"]]
        assert len(hit) == 1 and P[hit[0]]["S"] == a["S"], (a["neuron"], a["name"], hit)
        best[a["neuron"]] = hit[0]
    assert set(best) == set(pairs)

    out = []
    for a in atlas:
        r = {c: a.get(c, "") for c in COLS}
        if a["neuron"] in best:
            i = best[a["neuron"]]
            d, e = D[i], E[P[i]["label"], P[i]["kind"]]
            tw, aw = (d[c].split("/") if d[c] else [] for c in ("writes_toward", "writes_away_from"))
            r.update(name=new_name(e, tw, aw), concept=e["label"],
                     **{c: d[c] for c in ("direction", "toward_share", "writes_toward", "writes_away_from")})
        out.append(r)
    names = {r["neuron"]: r["name"] for r in out if r["name"]}

    def count(rows):
        c = Counter(x["direction"] for x in rows)
        return dict(n=len(rows), **{k: c[k] for k in ("toward", "both", "away")})

    J = [x for x in D if x["lens"] == "jpp"]
    rep = dict(rule=dict(toward_at_least=HI, away_at_most=LO, word_min_abs_z=Z_MIN, max_words=N_WORDS),
               pairs_L0_30={f"{k}_{'literal' if x == '1' else 'nonliteral'}": count([y for y in J if (y["kind"], y["lexical"]) == (k, x)])
                            for k in "BT" for x in "01"},
               neurons_L0_30=count([r for r in out if r["name"] and r["lens"] == "jpp"]),
               neurons_L31=count([r for r in out if r["name"] and r["lens"] == "logit_L31"]))

    write(RES / "pole_share.csv", D, list(D[0]))
    (RES / "pole_share.json").write_text(json.dumps(rep, indent=1), encoding="utf-8", newline="\n")
    write(RES / "neuron_atlas.csv", out, COLS)
    f = RES / "regions/region_neurons.csv"
    if f.exists():
        rows = read(f)
        for r in rows:
            r["atlas_name"] = names[r["neuron"]]
        write(f, rows, list(rows[0]))
    print(json.dumps(rep, indent=1))


if __name__ == "__main__":
    main()
