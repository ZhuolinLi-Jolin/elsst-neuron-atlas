"""Apply the pre-registered rules to score.py output and write the neuron tables.

Replication score of a neuron for a concept: R = min(|S_half1|, |S_half2|) if both split-half
scores have the same sign, else 0 (see score.py).
Concept level. M_c = max R over all scored neurons. For each null (random-token and
lexicon-word) and each size stratum, p = (1 + #{null M >= M_c}) / (1 + n_null). A concept's
p is the larger of the two; Benjamini-Hochberg across all readable contrasts (B and T
together), q = 0.05. The same test on max |S| is reported alongside (p_absS, q_absS).
Neuron level, for concepts that pass BH: (a) R >= the stratum's 95th percentile of null M
(the larger of the two nulls), which implies both halves share a sign; (b) both |S_half| are
in the concept's top 1% over all scored neurons.
Lexical flag: one pole word contributes more than half of S.
Layer 31 has no lens map: it is assigned from its own logit-lens run, with its own null and
its own BH, and reported with lens = logit_L31.
The R-lens and logit-lens runs over layers 0-30 are assigned by the same rules and only
reported next to the main lens (agreement), never used as a gate.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file

sys.path.insert(0, str(Path(__file__).resolve().parent))
import score  # noqa: E402

Q_BH = 0.05
LEXICAL_SHARE = 0.5
NPL = score.N_PER_LAYER


def bh(p):
    m = len(p)
    o = np.argsort(p)
    ranked = p[o] * m / np.arange(1, m + 1)
    q = np.minimum.accumulate(ranked[::-1])[::-1]
    out = np.empty(m)
    out[o] = np.minimum(q, 1.0)
    return out


def null_test(stat, grp, strat, K, nulls, strata):
    """Stratified empirical p (larger over the nulls) and per-stratum q95 for a concept statistic."""
    q95, p_by = {}, {}
    for gname in nulls:
        pg = np.ones(K)
        for s in strata:
            nm = np.sort(stat[(grp == gname) & (strat == s)])
            q95[gname, s] = float(np.quantile(nm, 0.95))
            idx = np.where(strat[:K] == s)[0]
            ge = len(nm) - np.searchsorted(nm, stat[idx], side="left")
            pg[idx] = (1 + ge) / (1 + len(nm))
        p_by[gname] = pg
    return q95, p_by, np.max(np.stack([p_by[g] for g in nulls]), 0)


def assign(path, real):
    d = dict(np.load(path))
    meta = json.loads(Path(path).with_suffix(".json").read_text())
    layers = d["layers"]
    grp, strat = d["group"], d["stratum"]
    K = int((grp == "real").sum())
    assert (grp[:K] == "real").all()
    assert [(e["label"], e["kind"]) for e in real] == list(zip(d["labels"][:K], d["kinds"][:K])), "lexicon/run mismatch"
    nulls = [g for g in ("null_random", "null_lexicon") if (grp == g).any()]
    strata = sorted(set(strat[:K]))
    M = d["maxR_layer"][:, layers].max(1)
    q95, p_by, p = null_test(M, grp, strat, K, nulls, strata)
    q = bh(p)
    sig = q <= Q_BH
    MS = d["maxabs_layer"][:, layers].max(1)
    _, _, pS = null_test(MS, grp, strat, K, nulls, strata)
    qS = bh(pS)
    thr = np.array([max(q95[g, s] for g in nulls) for s in strat[:K]])
    tv, ta, ht = d["top_val"], d["top_aux"], d["half_thr"]
    R = np.where(ta[..., 0] * ta[..., 1] > 0, np.minimum(np.abs(ta[..., 0]), np.abs(ta[..., 1])), 0.0)
    a = R >= thr[:, None]
    c = (np.abs(ta[..., 0]) >= ht[0][:, None]) & (np.abs(ta[..., 1]) >= ht[1][:, None])
    ok = a & c & sig[:, None]
    calib = {}
    if "null_lexicon" in nulls:  # share of lexicon-word null rows above the random-token q95
        for s in strata:
            calib[s] = float((M[(grp == "null_lexicon") & (strat == s)] >= q95["null_random", s]).mean())
    r, j = np.nonzero(ok)
    gidx = d["top_idx"][r, j].astype(np.int64)
    P = dict(r=r, rank=j + 1, gidx=gidx, layer=gidx // NPL, ch=gidx % NPL, S=tv[r, j], R=R[r, j],
             S1=ta[r, j, 0], S2=ta[r, j, 1], ratio=R[r, j] / thr[r])
    return dict(d=d, meta=meta, K=K, M=M[:K], p_by=p_by, p=p, q=q, sig=sig, thr=thr, ok=ok, P=P,
                MS=MS[:K], pS=pS, qS=qS, n_a_only=int((a & ~c & sig[:, None]).sum()),
                truncated=sig & (R[:, -1] >= thr),
                q95={f"{g}|{s}": round(v, 3) for (g, s), v in q95.items()}, calib=calib)


class Reader:
    def __init__(self, lens, W, g, Sigma, downs):
        self.maps = score.load_lens(lens)
        self.W, self.g, self.Sigma, self.downs = W, g, Sigma, downs

    def yn(self, l):
        D = self.downs[f"down.{l}"].float()
        Jd = D if (self.maps is None or l == 31) else self.maps[l].float() @ D
        Y = self.g[:, None] * Jd
        return Y / ((self.Sigma @ Y) * Y).sum(0).clamp_min(1e-30).sqrt()


def groups(*keys):
    """Yield index arrays of rows sharing the same key tuple."""
    if len(keys[0]) == 0:
        return
    o = np.lexsort(keys[::-1])
    k = np.stack([x[o] for x in keys], 1)
    cut = np.r_[0, np.nonzero((k[1:] != k[:-1]).any(1))[0] + 1, len(o)]
    for s, e in zip(cut[:-1], cut[1:]):
        yield o[s:e]


def lexical(P, real, reader, W, mu):
    n = len(P["r"])
    share, s_check, word = np.zeros(n), np.zeros(n), np.empty(n, dtype=object)
    cache_l, Yn = None, None
    for sel in groups(P["layer"], P["r"]):
        l, r = int(P["layer"][sel[0]]), int(P["r"][sel[0]])
        if l != cache_l:
            Yn, cache_l = reader.yn(l), l
        e = real[r]
        A = [x["token_id"] for x in e["poleA"]]
        B = [x["token_id"] for x in e["poleB"]]
        Z = (W[A + B] - mu) @ Yn[:, torch.from_numpy(P["ch"][sel])]
        contrib = torch.cat([Z[:len(A)] / len(A), -Z[len(A):] / len(B)])
        S = contrib.sum(0)
        m, ix = (contrib * torch.sign(S) / S.abs()).max(0)
        share[sel], s_check[sel] = m.numpy(), S.numpy()
        words = [x["word"] for x in e["poleA"] + e["poleB"]]
        word[sel] = [words[k] for k in ix.tolist()]
    return share, word, s_check


def cross_S(P, Cf, reader):
    out = np.full(len(P["r"]), np.nan)
    for l in np.unique(P["layer"]):
        if l == 31:
            continue
        sel = np.where(P["layer"] == l)[0]
        Yn = reader.yn(int(l))
        for s0 in range(0, len(sel), 20000):
            ss = sel[s0:s0 + 20000]
            out[ss] = (Cf[torch.from_numpy(P["r"][ss])] * Yn[:, torch.from_numpy(P["ch"][ss])].T).sum(1).numpy()
    return out


def nid(g):
    return f"L{g // NPL}.N{g % NPL}"


def name(e, S):
    sign = "+" if S > 0 else "−"
    toward = e["poleA"] if S > 0 else e["poleB"]
    if e["kind"] == "B":
        nm = f"{e['label']}: {e['poleA'][0]['word']}↔{e['poleB'][0]['word']} ({sign})"
    else:
        nm = f"{e['label']} vs neighbours ({sign})"
    return nm, "/".join(x["word"] for x in toward[:4])


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--main", type=Path, required=True, help="main-lens run over layers 0-30 (J++)")
    ap.add_argument("--l31", type=Path, help="logit-lens run over layer 31 only")
    ap.add_argument("--compare", type=Path, nargs="*", default=[], help="other lens runs over layers 0-30 (r, logit)")
    ap.add_argument("--outdir", type=Path, default=score.ROOT / "results")
    ap.add_argument("--lexicon", type=Path, default=score.ROOT / "lexicon/elsst_poles.json")
    args = ap.parse_args()
    lex = json.loads(args.lexicon.read_text(encoding="utf-8"))
    real = [e for e in lex["entries"] if e["status"] in ("ok", "single_word")]
    W, g = score.load_head()
    excluded = json.loads((score.ROOT / "assets/jpp_release/excluded_token_ids.json").read_text())
    keep = torch.ones(W.shape[0], dtype=torch.bool)
    keep[torch.tensor(excluded)] = False
    mu, Sigma = score.vocab_stats(W, keep)
    downs = load_file(str(score.ROOT / "assets/qwen_tensors/down_proj.safetensors"))
    Cf = score.full_rows(real, W)

    main_res = assign(args.main, real)
    assert list(main_res["d"]["layers"]) == list(range(31))
    assert main_res["meta"]["lexicon_sha256"] == score.sha(args.lexicon), "run was scored on a different lexicon"
    main_lens = main_res["meta"]["lens"]
    P = main_res["P"]
    share, word, s_check = lexical(P, real, Reader(main_lens, W, g, Sigma, downs), W, mu)
    assert np.allclose(s_check, P["S"], atol=1e-3), "per-word contributions do not add up to S"
    P.update(share=share, word=word, lens=np.full(len(P["r"]), main_lens, dtype=object))

    cmp = {}
    for path in args.compare:
        res = assign(path, real)
        assert res["meta"]["lexicon_sha256"] == main_res["meta"]["lexicon_sha256"], path
        lens = res["meta"]["lens"]
        assert list(res["d"]["layers"]) == list(range(31))
        S_o = cross_S(P, Cf, Reader(lens, W, g, Sigma, downs))
        pset = set(zip(res["P"]["r"].tolist(), res["P"]["gidx"].tolist()))
        mset = set(zip(P["r"].tolist(), P["gidx"].tolist()))
        passed = np.array([(int(r), int(x)) in pset for r, x in zip(P["r"], P["gidx"])])
        cmp[lens] = dict(res=res, S=S_o, passed=passed,
                         stats=dict(n_pairs=len(pset), jaccard=len(pset & mset) / max(1, len(pset | mset)),
                                    frac_main_pairs_passing=float(passed.mean()) if len(passed) else None,
                                    sign_agreement=float((np.sign(S_o) == np.sign(P["S"])).mean()) if len(passed) else None,
                                    n_concepts_bh=int(res["sig"].sum())))

    res31 = None
    if args.l31:
        res31 = assign(args.l31, real)
        assert res31["meta"]["lexicon_sha256"] == main_res["meta"]["lexicon_sha256"], args.l31
        assert list(res31["d"]["layers"]) == [31]
        P31 = res31["P"]
        sh31, w31, c31 = lexical(P31, real, Reader("logit", W, g, Sigma, downs), W, mu)
        assert np.allclose(c31, P31["S"], atol=1e-3)
        P31.update(share=sh31, word=w31, lens=np.full(len(P31["r"]), "logit_L31", dtype=object))

    args.outdir.mkdir(parents=True, exist_ok=True)
    # ---- concept_neurons.csv
    blocks = [(main_res, P, cmp)] + ([(res31, res31["P"], {})] if res31 else [])
    with open(args.outdir / "concept_neurons.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        cols = ["concept_uri", "label", "kind", "status", "stratum", "neuron", "layer", "channel", "lens", "S", "sign",
                "rank_in_concept", "R", "S_half1", "S_half2", "threshold", "concept_max_R", "concept_p", "concept_q",
                "lexical", "top_word", "top_word_share"]
        for lens in cmp:
            cols += [f"S_{lens}", f"pass_{lens}"]
        w.writerow(cols)
        for res, PP, cm in blocks:
            for k in range(len(PP["r"])):
                r = int(PP["r"][k])
                e = real[r]
                row = [e["concept_uri"], e["label"], e["kind"], e["status"], res["d"]["stratum"][r], nid(int(PP["gidx"][k])),
                       int(PP["layer"][k]), int(PP["ch"][k]), PP["lens"][k], f"{PP['S'][k]:.4f}", "+" if PP["S"][k] > 0 else "-",
                       int(PP["rank"][k]), f"{PP['R'][k]:.4f}", f"{PP['S1'][k]:.4f}", f"{PP['S2'][k]:.4f}", f"{res['thr'][r]:.4f}",
                       f"{res['M'][r]:.4f}", f"{res['p'][r]:.5f}", f"{res['q'][r]:.5f}",
                       int(PP["share"][k] > LEXICAL_SHARE), PP["word"][k], f"{PP['share'][k]:.3f}"]
                for lens in cmp:
                    row += [f"{cm[lens]['S'][k]:.4f}", int(cm[lens]["passed"][k])] if cm else ["", ""]
                w.writerow(row)

    # ---- neuron_atlas.csv (every neuron of layers 0-30, plus layer 31 from the logit run)
    allP = {key: np.concatenate([b[1][key] for b in blocks]) for key in ("r", "gidx", "S", "ratio", "share")}
    n_neur = 32 * NPL if res31 else 31 * NPL
    order = np.lexsort((-allP["ratio"], allP["gidx"]))
    best, second = {}, {}
    for k in order:
        gi = int(allP["gidx"][k])
        if gi not in best:
            best[gi] = k
        elif gi not in second:
            second[gi] = k
    ncon = np.bincount(allP["gidx"], minlength=n_neur)
    nsem = np.bincount(allP["gidx"][allP["share"] <= LEXICAL_SHARE], minlength=n_neur)
    with open(args.outdir / "neuron_atlas.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["neuron", "layer", "channel", "lens", "n_concepts", "n_semantic", "name", "writes_toward", "kind",
                    "S", "ratio_to_threshold", "lexical", "second_concept"])
        for gi in range(n_neur):
            lens = "logit_L31" if gi >= 31 * NPL else main_lens
            if gi in best:
                k = best[gi]
                e = real[int(allP["r"][k])]
                nm, tw = name(e, allP["S"][k])
                sec = real[int(allP["r"][second[gi]])]["label"] if gi in second else ""
                w.writerow([nid(gi), gi // NPL, gi % NPL, lens, int(ncon[gi]), int(nsem[gi]), nm, tw, e["kind"],
                            f"{allP['S'][k]:.4f}", f"{allP['ratio'][k]:.3f}", int(allP["share"][k] > LEXICAL_SHARE), sec])
            else:
                w.writerow([nid(gi), gi // NPL, gi % NPL, lens, 0, 0, "", "", "", "", "", "", ""])

    # ---- concept_layer_profile.csv and concepts.csv
    K = main_res["K"]
    n_layer = np.zeros((K, 32), int)
    np.add.at(n_layer, (P["r"], P["layer"]), 1)
    if res31:
        np.add.at(n_layer, (res31["P"]["r"], res31["P"]["layer"]), 1)
    mx = main_res["d"]["maxR_layer"][:K, :31]
    mx31 = res31["d"]["maxR_layer"][:K, 31] if res31 else np.full(K, np.nan)
    with open(args.outdir / "concept_layer_profile.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["label", "kind", "peak_layer_by_count", "peak_layer_by_max"] + [f"n_L{l}" for l in range(32)]
                   + [f"maxR_L{l}" for l in range(31)] + ["maxR_L31_logit"])
        for r, e in enumerate(real):
            pk = int(n_layer[r].argmax()) if n_layer[r].any() else ""
            w.writerow([e["label"], e["kind"], pk, int(mx[r].argmax())] + n_layer[r].tolist()
                       + [f"{v:.3f}" for v in mx[r]] + [f"{mx31[r]:.3f}"])
    lexical_r = np.bincount(P["r"][P["share"] > LEXICAL_SHARE], minlength=K)
    n_r = np.bincount(P["r"], minlength=K)
    idx_of = {(e["label"], e["kind"]): r for r, e in enumerate(real)}
    with open(args.outdir / "concepts.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        cols = ["concept_uri", "label", "kind", "status", "n_a", "n_b", "stratum", "max_R", "threshold",
                "p_random", "p_lexicon", "p", "q", "bh_pass", "max_abs_S", "p_absS", "q_absS", "n_neurons", "n_semantic", "n_lexical", "truncated",
                "peak_layer"]
        cols += ["bh_pass_L31", "n_neurons_L31"] if res31 else []
        for lens in cmp:
            cols += [f"bh_pass_{lens}", f"n_neurons_{lens}"]
        w.writerow(cols + ["poleA", "poleB"])
        for e in lex["entries"]:
            r = idx_of.get((e["label"], e["kind"]))
            pa = " ".join(x["word"] for x in e["poleA"])
            pb = " ".join(x["word"] for x in e["poleB"])
            if r is None:
                w.writerow([e["concept_uri"], e["label"], e["kind"], e["status"], len(e["poleA"]), len(e["poleB"])]
                           + [""] * (len(cols) - 6) + [pa, pb])
                continue
            pr = main_res["p_by"]
            row = [e["concept_uri"], e["label"], e["kind"], e["status"], len(e["poleA"]), len(e["poleB"]),
                   main_res["d"]["stratum"][r], f"{main_res['M'][r]:.4f}", f"{main_res['thr'][r]:.4f}",
                   f"{pr['null_random'][r]:.5f}", f"{pr['null_lexicon'][r]:.5f}" if "null_lexicon" in pr else "",
                   f"{main_res['p'][r]:.5f}", f"{main_res['q'][r]:.5f}", int(main_res["sig"][r]),
                   f"{main_res['MS'][r]:.4f}", f"{main_res['pS'][r]:.5f}", f"{main_res['qS'][r]:.5f}", int(n_r[r]),
                   int(n_r[r] - lexical_r[r]), int(lexical_r[r]), int(main_res["truncated"][r]),
                   int(n_layer[r, :31].argmax()) if n_r[r] else ""]
            if res31:
                row += [int(res31["sig"][r]), int(res31["ok"][r].sum())]
            for lens in cmp:
                row += [int(cmp[lens]["res"]["sig"][r]), int(cmp[lens]["res"]["ok"][r].sum())]
            w.writerow(row + [pa, pb])

    # ---- summary.json
    kinds = np.array([e["kind"] for e in real])
    summ = dict(main_lens=main_lens, main_run=main_res["meta"], lexicon_sha256=main_res["meta"]["lexicon_sha256"],
                thresholds_q95=main_res["q95"], lexicon_null_above_random_q95=main_res["calib"], by_kind={})
    for kd in ("B", "T"):
        m = kinds == kd
        summ["by_kind"][kd] = dict(readable=int(m.sum()), bh_pass=int(main_res["sig"][m].sum()),
                                   with_neuron=int((n_r[m] > 0).sum()),
                                   with_semantic_neuron=int(((n_r - lexical_r)[m] > 0).sum()),
                                   pairs=int(n_r[m].sum()), lexical_pairs=int(lexical_r[m].sum()),
                                   truncated=int(main_res["truncated"][m].sum()))
    named = np.unique(P["gidx"])
    summ["named_neurons_L0_30"] = int(len(named))
    summ["concepts_bh_pass_absS_statistic"] = int((main_res["qS"] <= Q_BH).sum())
    summ["pairs_failing_only_top1pct_rule"] = main_res["n_a_only"]
    summ["named_neurons_by_layer"] = np.bincount(named // NPL, minlength=31).tolist()
    summ["semantic_named_neurons_L0_30"] = int(len(np.unique(P["gidx"][P["share"] <= LEXICAL_SHARE])))
    if res31:
        summ["L31_logit"] = dict(bh_pass=int(res31["sig"].sum()), pairs=int(len(res31["P"]["r"])),
                                 named_neurons=int(len(np.unique(res31["P"]["gidx"]))),
                                 thresholds_q95=res31["q95"])
    summ["lens_agreement"] = {lens: v["stats"] for lens, v in cmp.items()}
    for lens, v in cmp.items():
        summ["lens_agreement"][lens]["thresholds_q95"] = v["res"]["q95"]
    (args.outdir / "summary.json").write_text(json.dumps(summ, indent=1, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({k: summ[k] for k in ("by_kind", "named_neurons_L0_30", "semantic_named_neurons_L0_30",
                                           "lexicon_null_above_random_q95", "lens_agreement")}, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
