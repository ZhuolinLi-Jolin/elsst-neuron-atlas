"""Cluster named neurons into numbered regions (rules in the Regions section of README.md).

Units: neurons with at least one non-literal (concept, neuron) pair in concept_neurons.csv
(layers 0-30 under the main lens, layer 31 under the logit lens). Neurons whose pairs are all
literal are listed as word neurons and not clustered.
Features: S of each unit on every concept that has at least one non-literal pair, computed from
the weights: F = Yn' M, M[:, c] = mean_A W - mean_B W (the S formula of score.py).
Similarity |cos| (sign-invariant: a SwiGLU channel can be negative). Average linkage on
1 - |cos| by the nearest-neighbour chain. Cut at tau = the TAU_Q quantile of |cos| over
N_NULL_PAIRS random pairs of lens neurons (layers 0-30) in the same feature space. Clusters with
at least MIN_SIZE units get a region number R001.. by size.
Stability: resample the concept columns with replacement, recompute tau, re-cluster; a region's
stability is the mean over resamples of its best Jaccard with any resampled cluster.
Comparison lens (report only): same rules with the comparison lens features.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file
from tokenizers import Tokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent))
import score  # noqa: E402

ROOT = score.ROOT
NPL = score.N_PER_LAYER
SEED_PAIRS, SEED_BOOT = 20261209, 20261210
N_NULL_PAIRS = 200_000
TAU_Q = 0.99
MIN_SIZE = 5


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


# ---------------------------------------------------------------- clustering primitives
def average_linkage(D):
    """Average linkage by the nearest-neighbour chain. D: (n, n) float64 distances, overwritten.
    Returns merges (n-1, 3) in the order performed: (leaf in cluster a, leaf in cluster b, height).
    Every slot index is a leaf of the cluster stored in it, so the merges can be replayed with a
    union-find over leaves."""
    n = D.shape[0]
    np.fill_diagonal(D, np.inf)
    size = np.ones(n)
    active = np.ones(n, bool)
    merges = np.zeros((max(n - 1, 0), 3))
    chain, m, start = [], 0, 0
    while m < n - 1:
        if not chain:
            while not active[start]:
                start += 1
            chain.append(start)
        a = chain[-1]
        row = D[a]
        b = int(np.argmin(row))
        if len(chain) > 1 and row[chain[-2]] <= row[b]:
            b = chain[-2]
        if len(chain) > 1 and b == chain[-2]:
            chain.pop()
            chain.pop()
            h = D[a, b]
            new = (size[a] * D[a] + size[b] * D[b]) / (size[a] + size[b])
            keep, drop = (a, b) if a < b else (b, a)
            D[keep] = new
            D[:, keep] = new
            D[keep, keep] = np.inf
            D[drop] = np.inf
            D[:, drop] = np.inf
            size[keep] += size[drop]
            active[drop] = False
            merges[m] = (keep, drop, h)
            m += 1
        else:
            chain.append(b)
    return merges


def _find(parent, x):
    r = x
    while parent[r] != r:
        r = parent[r]
    while parent[x] != r:
        parent[x], x = r, parent[x]
    return r


def cut(merges, n, h):
    """Flat clusters from all merges with height <= h (valid because average linkage is monotone)."""
    parent = np.arange(n)
    for a, b, hh in merges:
        if hh <= h:
            ra, rb = _find(parent, int(a)), _find(parent, int(b))
            if ra != rb:
                parent[rb] = ra
    roots = np.array([_find(parent, i) for i in range(n)])
    return np.unique(roots, return_inverse=True)[1]


def to_scipy(merges, n):
    """scipy-style linkage matrix (sorted by height) for later reading of the tree."""
    o = np.argsort(merges[:, 2], kind="stable")
    parent, lab, size = np.arange(n), np.arange(n), np.ones(n, int)
    Z = np.zeros((len(o), 4))
    for k, idx in enumerate(o):
        a, b, h = merges[idx]
        ra, rb = _find(parent, int(a)), _find(parent, int(b))
        Z[k] = (min(lab[ra], lab[rb]), max(lab[ra], lab[rb]), h, size[ra] + size[rb])
        parent[rb] = ra
        lab[ra] = n + k
        size[ra] += size[rb]
    return Z


def unit_rows(F):
    F = torch.as_tensor(F, dtype=torch.float32)
    return F / F.norm(dim=1, keepdim=True).clamp_min(1e-30)


def abscos_dist(F):
    X = unit_rows(F)
    C = (X @ X.T).abs().double().numpy()
    return 1.0 - C


def null_tau(F_bg, pairs, w=None, q=TAU_Q, chunk=50_000):
    """q-quantile of |cos| over the given background pairs; w are column weights (resampling counts)."""
    i, j = pairs
    out = np.empty(len(i), np.float32)
    sw = None if w is None else torch.as_tensor(np.sqrt(w), dtype=torch.float32)
    for s in range(0, len(i), chunk):
        a = torch.as_tensor(F_bg[i[s:s + chunk]])
        b = torch.as_tensor(F_bg[j[s:s + chunk]])
        if sw is not None:
            a, b = a * sw, b * sw
        out[s:s + chunk] = ((a * b).sum(1).abs() / (a.norm(dim=1) * b.norm(dim=1)).clamp_min(1e-30)).numpy()
    return float(np.quantile(out, q)), out


def cluster(F, tau):
    merges = average_linkage(abscos_dist(F))
    return cut(merges, len(F), 1.0 - tau), merges


def regions_from_labels(labels, min_size=MIN_SIZE):
    """Map cluster labels to region numbers 1.. by size (ties by smallest member); 0 = no region."""
    cnt = Counter(labels.tolist())
    first = {}
    for k, c in enumerate(labels.tolist()):
        first.setdefault(c, k)
    big = sorted((c for c, n in cnt.items() if n >= min_size), key=lambda c: (-cnt[c], first[c]))
    rid = {c: r + 1 for r, c in enumerate(big)}
    return np.array([rid.get(c, 0) for c in labels.tolist()])


def axis(F):
    """Sign-invariant axis of a group of feature rows: top right singular vector of the unit rows.
    Returns (v, orientation per row, |cos| to axis, loadings = mean oriented raw row).
    v is signed so that the largest-|loading| column is positive."""
    X = unit_rows(F)
    v = torch.linalg.svd(X, full_matrices=False).Vh[0]
    p = X @ v
    s = torch.where(p >= 0, 1.0, -1.0)
    L = (s[:, None] * torch.as_tensor(F, dtype=torch.float32)).mean(0)
    if L[L.abs().argmax()] < 0:
        v, s, L = -v, -s, -L
    return v.numpy(), s.numpy().astype(int), (X @ v).abs().numpy(), L.numpy()


def sidedness(words_plus, words_minus, top):
    """Which ends of a region axis carry the expected pole words of its top concepts.
    top: [(lexicon entry, loading)]. A concept with loading > 0 expects its pole A words at the
    + end and its pole B words at the - end (reversed for loading < 0). Returns both, plus_only,
    minus_only or neither (report only; T concepts expect their contrast words at the far end)."""
    exp_p, exp_m = set(), set()
    for e, L in top:
        A, B = {x["word"] for x in e["poleA"]}, {x["word"] for x in e["poleB"]}
        exp_p |= A if L > 0 else B
        exp_m |= B if L > 0 else A
    p, m = bool(exp_p & set(words_plus)), bool(exp_m & set(words_minus))
    return {(True, True): "both", (True, False): "plus_only", (False, True): "minus_only"}.get((p, m), "neither")


def best_jaccard(members, labels_other):
    """Best Jaccard of the member index set against any cluster of another partition."""
    sizes = np.bincount(labels_other)
    ov = Counter(labels_other[members].tolist())
    return max(o / (len(members) + sizes[c] - o) for c, o in ov.items())


def ari(x, y):
    def comb2(v):
        v = np.asarray(v, float)
        return (v * (v - 1) / 2).sum()
    cont = Counter(zip(x.tolist(), y.tolist()))
    a = comb2(list(cont.values()))
    b, c = comb2(np.bincount(x)), comb2(np.bincount(y))
    t = comb2([len(x)])
    e = b * c / t
    return float((a - e) / (0.5 * (b + c) - e))


# ---------------------------------------------------------------- features from the weights
def features(lens, concepts_M, W, g, Sigma, downs, keep_members, log=print):
    """S of every lens neuron (layers 0-30) on every concept column, plus member write vectors.
    keep_members: dict layer -> list of channels whose Yn columns are returned (for word readouts).
    Layer 31 members are read with the logit lens (y = g * d)."""
    maps = score.load_lens(lens)
    F_all = np.zeros((31 * NPL, concepts_M.shape[1]), np.float32)
    yn_members = {}
    for l in range(32):
        if l == 31 and 31 not in keep_members:
            break
        t = time.time()
        D = downs[f"down.{l}"].float()
        Jd = D if (maps is None or l == 31) else maps[l].float() @ D
        Y = g[:, None] * Jd
        Yn = Y / ((Sigma @ Y) * Y).sum(0).clamp_min(1e-30).sqrt()
        F = (Yn.T @ concepts_M).numpy()
        if l < 31:
            F_all[l * NPL:(l + 1) * NPL] = F
        if l in keep_members:
            ch = torch.tensor(keep_members[l])
            yn_members[l] = (Yn[:, ch].T.contiguous(), F[keep_members[l]])
        log(f"  {lens} layer {l} {time.time() - t:.1f}s")
    return F_all, yn_members


def elsst_roots():
    rows = list(csv.DictReader(open(ROOT / "assets/elsst/ELSST_R7_concepts.csv", encoding="utf-8-sig")))
    rows = [r for r in rows if r["deprecated"] != "true"]
    by = {r["prefLabel_en"] for r in rows}
    parents = {r["prefLabel_en"]: [b for b in r["broader_en"].split(" | ") if b in by] for r in rows}
    memo = {}

    def roots(x, seen=()):
        if x in memo:
            return memo[x]
        ps = [p for p in parents.get(x, []) if p not in seen]
        out = {x} if not ps else set().union(*(roots(p, seen + (x,)) for p in ps))
        memo[x] = out
        return out
    return roots


# ---------------------------------------------------------------- main
def main():
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--main-lens", default="jpp")
    ap.add_argument("--compare-lens", default="r", help="'none' to skip")
    ap.add_argument("--bootstrap", type=int, default=100)
    ap.add_argument("--out", type=Path, default=ROOT / "results/regions")
    ap.add_argument("--resultdir", type=Path, default=ROOT / "results")
    ap.add_argument("--lexicon", type=Path, default=ROOT / "lexicon/elsst_poles.json")
    ap.add_argument("--examples", nargs="*", default=[], help="neuron ids whose regions are printed in full")
    args = ap.parse_args()
    t0 = time.time()
    log = lambda m: print(m, flush=True)
    args.out.mkdir(parents=True, exist_ok=True)

    # ---- units and concept columns
    pairs = list(csv.DictReader(open(args.resultdir / "concept_neurons.csv", encoding="utf-8")))
    atlas = {r["neuron"]: r for r in csv.DictReader(open(args.resultdir / "neuron_atlas.csv", encoding="utf-8"))
             if r["name"]}
    semantic = sorted({p["neuron"] for p in pairs if p["lexical"] == "0"},
                      key=lambda n: (int(n[1:].split(".")[0]), int(n.split(".N")[1])))
    named = set(p["neuron"] for p in pairs)
    word_neurons = sorted(named - set(semantic))
    ckeys = sorted({(p["label"], p["kind"]) for p in pairs if p["lexical"] == "0"})
    lex = json.loads(args.lexicon.read_text(encoding="utf-8"))
    entry = {(e["label"], e["kind"]): e for e in lex["entries"] if e["status"] in ("ok", "single_word")}
    ents = [entry[k] for k in ckeys]
    log(f"units {len(semantic)} (word neurons {len(word_neurons)}), concept columns {len(ents)}")

    W, g = score.load_head()
    excluded = set(json.loads((ROOT / "assets/jpp_release/excluded_token_ids.json").read_text()))
    keepv = torch.ones(W.shape[0], dtype=torch.bool)
    keepv[torch.tensor(sorted(excluded))] = False
    mu, Sigma = score.vocab_stats(W, keepv)
    M = score.full_rows(ents, W).T.contiguous()  # (2560, K)
    downs = load_file(str(ROOT / "assets/qwen_tensors/down_proj.safetensors"))

    lay = np.array([int(n[1:].split(".")[0]) for n in semantic])
    chn = np.array([int(n.split(".N")[1]) for n in semantic])
    keep_members = defaultdict(list)
    for l, c in zip(lay, chn):
        keep_members[int(l)].append(int(c))

    rng = np.random.default_rng(SEED_PAIRS)
    N = 31 * NPL
    pi = rng.integers(0, N, N_NULL_PAIRS)
    pj = rng.integers(0, N - 1, N_NULL_PAIRS)
    pj = pj + (pj >= pi)

    def member_matrix(ym):
        F = np.zeros((len(semantic), M.shape[1]), np.float32)
        Y = torch.zeros(len(semantic), M.shape[0])
        for l in np.unique(lay):
            sel = np.where(lay == l)[0]
            Y[sel], F[sel] = ym[int(l)][0], ym[int(l)][1]
        return F, Y

    # ---- main lens
    F_all, ym = features(args.main_lens, M, W, g, Sigma, downs, keep_members, log)
    F, Ymem = member_matrix(ym)
    del ym
    tau, null_vals = null_tau(F_all, (pi, pj))
    log(f"tau ({TAU_Q:.0%} of |cos| over {N_NULL_PAIRS} random lens-neuron pairs) = {tau:.4f}  "
        f"[q50 {np.quantile(null_vals, .5):.3f}, q95 {np.quantile(null_vals, .95):.3f}]")
    t = time.time()
    D = abscos_dist(F)
    within = 1.0 - D  # |cos| matrix, kept for region summaries
    merges = average_linkage(D.copy())
    labels = cut(merges, len(F), 1.0 - tau)
    reg = regions_from_labels(labels)
    del D
    log(f"clustered {len(F)} units in {time.time() - t:.1f}s: {reg.max()} regions, "
        f"{(reg > 0).sum()} units in regions, largest {np.bincount(reg)[1:].max() if reg.max() else 0}")
    np.savez_compressed(args.out / "tree.npz", Z=to_scipy(merges, len(F)), units=np.array(semantic), tau=tau)

    # ---- bootstrap over concept columns
    stab = np.zeros(reg.max() + 1)
    brng = np.random.default_rng(SEED_BOOT)
    K = M.shape[1]
    members = [np.where(reg == r)[0] for r in range(reg.max() + 1)]
    boot_tau = []
    for b in range(args.bootstrap):
        t = time.time()
        w = np.bincount(brng.integers(0, K, K), minlength=K).astype(np.float32)
        tb, _ = null_tau(F_all, (pi, pj), w)
        lb, _ = cluster(F * np.sqrt(w)[None, :], tb)
        boot_tau.append(tb)
        for r in range(1, reg.max() + 1):
            stab[r] += best_jaccard(members[r], lb)
        log(f"  bootstrap {b + 1}/{args.bootstrap} tau {tb:.4f} {time.time() - t:.1f}s")
    if args.bootstrap:
        stab /= args.bootstrap
    del F_all

    # ---- comparison lens (report only)
    cmp_j = np.full(reg.max() + 1, np.nan)
    cmp_info = None
    if args.compare_lens != "none":
        Fc_all, ymc = features(args.compare_lens, M, W, g, Sigma, downs, keep_members, log)
        Fc, _ = member_matrix(ymc)
        del ymc
        tc, _ = null_tau(Fc_all, (pi, pj))
        del Fc_all
        lc, _ = cluster(Fc, tc)
        regc = regions_from_labels(lc)
        for r in range(1, reg.max() + 1):
            cmp_j[r] = best_jaccard(members[r], lc)
        cmp_info = dict(lens=args.compare_lens, tau=tc, ari_all_clusters=ari(labels, lc),
                        n_regions=int(regc.max()), units_in_regions=int((regc > 0).sum()))
        log(f"compare {cmp_info}")

    # ---- naming
    tok = Tokenizer.from_file(str(score.TOK))
    lexwords = {}
    for e in lex["entries"]:
        if e["status"] in ("ok", "single_word"):
            for x in e["poleA"] + e["poleB"]:
                lexwords.setdefault(x["token_id"], x["word"])
    lex_ids = torch.tensor(sorted(lexwords))
    vocab_ids = torch.nonzero(keepv).squeeze(1)
    roots = elsst_roots()
    cname = [f"{e['label']}{'' if e['kind'] == 'B' else '[T]'}" for e in ents]

    def z_all(u):  # vocabulary z-scores of a write vector, without copying the head
        return (W @ u - mu @ u) / torch.sqrt(u @ Sigma @ u)

    reg_rows, unit_rows_out, layer_rows = [], [], []
    orient = np.zeros(len(semantic), int)
    cos_axis = np.full(len(semantic), np.nan)
    for r in range(1, reg.max() + 1):
        idx = members[r]
        v, s, ca, L = axis(F[idx])
        orient[idx], cos_axis[idx] = s, ca
        u = (torch.as_tensor(s, dtype=torch.float32)[:, None] * Ymem[idx]).mean(0)
        za = z_all(u)
        zl, zv = za[lex_ids], za[vocab_ids]
        top = np.argsort(-np.abs(L))[:10]
        tc = [f"{cname[k]}({L[k]:+.2f})" for k in top]
        dom = Counter(rt for k in top for rt in roots(ents[k]["label"]))
        dmax = max(dom.values())
        sub = within[np.ix_(idx, idx)]
        ls = lay[idx]
        auto = " / ".join(f"{cname[k]}({'+' if L[k] > 0 else '−'})" for k in top[:3])
        wplus = [lexwords[int(lex_ids[k])] for k in zl.argsort(descending=True)[:8].tolist()]
        wminus = [lexwords[int(lex_ids[k])] for k in zl.argsort()[:8].tolist()]
        sides = sidedness(wplus, wminus, [(ents[k], L[k]) for k in top[:3]])
        reg_rows.append(dict(
            region=f"R{r:03d}", auto_name=auto, gist="", n_neurons=len(idx), n_L31=int((ls == 31).sum()),
            layer_min=int(ls.min()), layer_q10=int(np.quantile(ls, .1)), layer_q90=int(np.quantile(ls, .9)),
            layer_max=int(ls.max()), peak_layer=int(np.bincount(ls).argmax()),
            mean_abs_cos=round(float((sub.sum() - len(idx)) / (len(idx) * (len(idx) - 1))), 3),
            mean_cos_to_axis=round(float(ca.mean()), 3), n_negative_orientation=int((s < 0).sum()),
            stability=round(float(stab[r]), 3) if args.bootstrap else "",
            stability_grade=("stable" if stab[r] >= .75 else "moderate" if stab[r] >= .6 else "unstable") if args.bootstrap else "",
            n_bootstrap=args.bootstrap,
            compare_jaccard=round(float(cmp_j[r]), 3) if cmp_info else "",
            top_concepts="; ".join(tc),
            sides=sides, words_plus=", ".join(wplus), words_minus=", ".join(wminus),
            vocab_plus=" | ".join(repr(tok.decode([int(vocab_ids[k])])) for k in zv.argsort(descending=True)[:6].tolist()),
            vocab_minus=" | ".join(repr(tok.decode([int(vocab_ids[k])])) for k in zv.argsort()[:6].tolist()),
            domain="; ".join(sorted(k for k, c in dom.items() if c == dmax)),
        ))
        for l, c in Counter(ls.tolist()).items():
            layer_rows.append(dict(region=f"R{r:03d}", layer=l, n=c))

    pos = {n: k for k, n in enumerate(semantic)}
    for n in semantic + word_neurons:
        a = atlas.get(n, {})
        k = pos.get(n)
        rr = "word" if k is None else (f"R{reg[k]:03d}" if reg[k] else "none")
        unit_rows_out.append(dict(
            neuron=n, layer=int(n[1:].split(".")[0]), channel=int(n.split(".N")[1]),
            lens="logit_L31" if n.startswith("L31.") else args.main_lens, region=rr,
            orientation=int(orient[k]) if k is not None and reg[k] else "",
            cos_to_axis=round(float(cos_axis[k]), 3) if k is not None and reg[k] else "",
            atlas_name=a.get("name", ""), n_concepts=a.get("n_concepts", ""), n_semantic=a.get("n_semantic", "")))

    def write(name, rows):
        with open(args.out / name, "w", newline="", encoding="utf-8") as f:
            wr = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            wr.writeheader()
            wr.writerows(rows)
    write("regions.csv", reg_rows)
    write("region_neurons.csv", unit_rows_out)
    write("region_layers.csv", sorted(layer_rows, key=lambda x: (x["region"], x["layer"])))
    sizes = np.bincount(reg)[1:]
    meta = dict(
        main_lens=args.main_lens, tau=tau, tau_quantile=TAU_Q, n_null_pairs=N_NULL_PAIRS, min_size=MIN_SIZE,
        seeds=dict(pairs=SEED_PAIRS, bootstrap=SEED_BOOT), n_bootstrap=args.bootstrap,
        bootstrap_tau=[round(x, 4) for x in boot_tau], units=len(semantic), word_neurons=len(word_neurons),
        concept_columns=len(ents), n_regions=int(reg.max()), units_in_regions=int((reg > 0).sum()),
        largest_region=int(sizes.max()) if len(sizes) else 0,
        stability_counts=dict(stable=int((stab[1:] >= .75).sum()), moderate=int(((stab[1:] >= .6) & (stab[1:] < .75)).sum()),
                              unstable=int((stab[1:] < .6).sum())) if args.bootstrap else None,
        sides_counts=dict(Counter(x["sides"] for x in reg_rows)),
        compare=cmp_info,
        inputs=dict(concept_neurons_sha256=sha(args.resultdir / "concept_neurons.csv"),
                    lexicon_sha256=sha(args.lexicon),
                    lens_sha256=sha(ROOT / f"assets/jpp_release/lenses/{args.main_lens}.pt")),
        seconds=round(time.time() - t0, 1))
    (args.out / "regions_meta.json").write_text(json.dumps(meta, indent=1))
    log(json.dumps({k: v for k, v in meta.items() if k != "bootstrap_tau"}))

    for n in args.examples:
        k = pos.get(n)
        if k is None:
            log(f"\n== {n}: not a clustered unit")
            continue
        r = reg[k]
        log(f"\n== {n}: region {'R%03d' % r if r else 'none (cluster of ' + str((labels == labels[k]).sum()) + ')'}")
        if r:
            log(json.dumps(reg_rows[r - 1], ensure_ascii=False, indent=1))
            idx = members[r][np.argsort(-cos_axis[members[r]])]
            for i in idx[:25]:
                log(f"   {semantic[i]:>11s} {orient[i]:+d} cos {cos_axis[i]:.2f}  {atlas.get(semantic[i], {}).get('name', '')}"
                    f"  [n_concepts {atlas.get(semantic[i], {}).get('n_concepts', '')}]")


if __name__ == "__main__":
    main()
