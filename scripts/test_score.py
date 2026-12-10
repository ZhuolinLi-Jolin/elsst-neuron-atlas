"""Bookkeeping test for score.run on synthetic pole lists (random vocabulary tokens, no
ELSST words). For a few rows and their top neurons it recomputes S, S_half1, S_half2 by the
release's own readout path (z = d @ J.T, RMSNorm, (1+w), tied head, filtered vocab z-scores)
and checks: top values and global neuron ids, split halves, the per-layer max |S|, the
top-1% half thresholds (brute force over all scored neurons), and the single-word rule.
"""
from __future__ import annotations

import json
import random
import sys
from pathlib import Path

import torch
from safetensors.torch import load_file

sys.path.insert(0, str(Path(__file__).resolve().parent))
import score  # noqa: E402

sys.stdout.reconfigure(encoding="utf-8")
lens = sys.argv[1] if len(sys.argv) > 1 else "jpp"
layers = [0, 17, 30] if lens != "logit" else [0, 17, 31]
excluded = set(json.loads((score.ROOT / "assets/jpp_release/excluded_token_ids.json").read_text()))
pool = score.build_null_pool(excluded, set()).tolist()
rng = random.Random(7)


def entry(na, nb, label):
    t = rng.sample(pool, na + nb)
    A = [{"token_id": i} for i in t[:na]]
    B = [{"token_id": i} for i in t[na:]]
    return dict(label=label, kind="T", status="ok", poleA=A, poleB=B,
                splitA=[list(range(na // 2)), list(range(na // 2, na))],
                splitB=[list(range(nb // 2)), list(range(nb // 2, nb))])


real = [entry(1, 6, "single"), entry(2, 5, "two"), entry(4, 4, "four"), entry(6, 30, "six")]
nulls = [entry(3, 3, f"n{j}") for j in range(5)]  # entry() carries splitA/splitB
W, g = score.load_head()
keep = torch.ones(W.shape[0], dtype=torch.bool)
keep[torch.tensor(sorted(excluded))] = False
mu, Sigma = score.vocab_stats(W, keep)
downs = load_file(str(score.ROOT / "assets/qwen_tensors/down_proj.safetensors"))
maps = score.load_lens(lens)
out = score.run(real, nulls, layers, maps, downs, W, g, Sigma, log=lambda m: None)


def zscores(l, i):
    d = downs[f"down.{l}"].float()[:, i]
    z = d if (maps is None or l == 31) else d @ maps[l].float().T
    z = z * torch.rsqrt(z.square().mean() + 1e-6)
    logits = ((z * g) @ W.T).double()
    lk = logits[keep]
    return (logits - lk.mean()) / lk.std(unbiased=False)


def S_of(z, A, B):
    return float(z[A].mean() - z[B].mean())


ok = True
for r, e in enumerate(real):
    A = [x["token_id"] for x in e["poleA"]]
    B = [x["token_id"] for x in e["poleB"]]
    (a1, a2), (b1, b2) = e["splitA"], e["splitB"]
    if not a1 or not a2:
        a1 = a2 = list(range(len(A)))
        ok &= out["half_note"][r] == "A_whole"
    for j in range(3):
        gidx = int(out["top_idx"][r, j])
        l, i = divmod(gidx, score.N_PER_LAYER)
        z = zscores(l, i)
        s = S_of(z, A, B)
        s1 = S_of(z, [A[k] for k in a1], [B[k] for k in b1])
        s2 = S_of(z, [A[k] for k in a2], [B[k] for k in b2])
        got = out["top_val"][r, j], out["top_aux"][r, j, 0], out["top_aux"][r, j, 1]
        err = max(abs(got[0] - s), abs(got[1] - s1), abs(got[2] - s2))
        ok &= l in layers and err < 1e-3
        print(f"{e['label']:6s} top{j} L{l}.N{i}: S={s:+.3f} (stored {got[0]:+.3f}) halves {s1:+.3f}/{s2:+.3f}  err={err:.1e}")
    # top list sorted by R and its first entry equals the overall max R
    a = torch.from_numpy(out["top_aux"][r])
    tr = score.replication(a[:, 0], a[:, 1]).numpy()
    ok &= bool((tr[:-1] >= tr[1:] - 1e-6).all()) and abs(tr[0] - out["maxR_layer"][r].max()) < 1e-4

# brute-force half thresholds and per-layer max for one row
r = 2
e = real[r]
C1, C2, _ = score.half_rows([e], W)
Cf = score.full_rows([e], W)
allS1, allS2, mx = [], [], {}
for l in layers:
    D = downs[f"down.{l}"].float()
    Jd = D if (maps is None or l == 31) else maps[l].float() @ D
    Y = g[:, None] * Jd
    Yn = Y / ((Sigma @ Y) * Y).sum(0).sqrt()
    allS1.append((C1 @ Yn).abs().flatten()); allS2.append((C2 @ Yn).abs().flatten())
    mx[l] = float((Cf @ Yn).abs().max())
k = out["top1pct"]
t1 = float(torch.cat(allS1).topk(k).values[-1]); t2 = float(torch.cat(allS2).topk(k).values[-1])
herr = max(abs(t1 - out["half_thr"][0, r]), abs(t2 - out["half_thr"][1, r]))
# brute-force max R per layer
for l in layers:
    D = downs[f"down.{l}"].float()
    Jd = D if (maps is None or l == 31) else maps[l].float() @ D
    Y = g[:, None] * Jd
    Yn = Y / ((Sigma @ Y) * Y).sum(0).sqrt()
    mR = float(score.replication(C1 @ Yn, C2 @ Yn).max())
    ok &= abs(mR - out["maxR_layer"][r, l]) < 1e-4
merr = max(abs(mx[l] - out["maxabs_layer"][r, l]) for l in layers)
print(f"half thresholds brute {t1:.3f}/{t2:.3f} stored {out['half_thr'][0, r]:.3f}/{out['half_thr'][1, r]:.3f}; max per-layer err {merr:.1e}")
ok &= herr < 1e-4 and merr < 1e-4
# null rows: per-layer max equals direct computation
n0 = nulls[0]
Cn = score.full_rows([n0], W)
for l in layers:
    D = downs[f"down.{l}"].float()
    Jd = D if (maps is None or l == 31) else maps[l].float() @ D
    Y = g[:, None] * Jd
    Yn = Y / ((Sigma @ Y) * Y).sum(0).sqrt()
    ok &= abs(float((Cn @ Yn).abs().max()) - out["maxabs_layer"][len(real), l]) < 1e-4
    N1, N2, _ = score.half_rows([n0], W)
    ok &= abs(float(score.replication(N1 @ Yn, N2 @ Yn).max()) - out["maxR_layer"][len(real), l]) < 1e-4
print("ALL PASS" if ok else "FAIL")
sys.exit(0 if ok else 1)
