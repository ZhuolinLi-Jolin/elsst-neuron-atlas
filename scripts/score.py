"""Score every Qwen3.5-4B MLP neuron's write direction against ELSST pole contrasts.

For neuron (l, i): d = down_proj[l][:, i]; y = (1 + g) * (J_l d), g = final RMSNorm weight,
J_l = lens map (z = J h, as in the release's `h @ J.T`). Token logit ∝ W_U y. With
mu and Sigma the mean and covariance of the filtered vocabulary rows of W_U,
    S = (mean_{t in A} W_U[t] - mean_{t in B} W_U[t]) . y / sqrt(y' Sigma y)
is the pole-A-minus-pole-B difference of vocabulary z-scores (mu cancels, RMS cancels).
Layers 0..30 use the lens; layer 31 has no lens map and is read with the logit lens only.

Replication score of a neuron: R = min(|S_half1|, |S_half2|) when both split-half scores
have the same sign, else 0. A neuron that writes one pole word strongly and the rest weakly
(a literal neuron) gets a small R; R is large only when both halves of each pole agree.

Row groups:
  real          concepts with status ok / single_word: per-layer max |S| and max R, the
                top-N neurons by R with S and both split-half scores, and the top-1% |S_half|
                thresholds.
  null_random   random single-token pole pairs, token-id-decile matched to a real template.
  null_lexicon  random pole pairs drawn from the family's own lexicon words (B: all two-pole
                words; T: all label words). Checks whether real words have heavier tails
                than random vocabulary tokens.
Nulls are drawn per size stratum (B: smaller pole 3/4/5/6+; T: own words 1/2/3/4/5+),
--per-stratum rows each, sizes copied from a random real concept of that stratum.
Null rows use the split halves of their template and keep the per-layer max |S| and max R.
Rules are applied later by assign.py.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file
from tokenizers import Tokenizer

ROOT = Path(__file__).resolve().parents[1]
TOK = ROOT / "assets/qwen_tensors/tokenizer.json"
N_TOP = 2000
N_PER_LAYER = 9216
SEED_RANDOM, SEED_LEXICON = 20261206, 20261208

torch.set_num_threads(16)


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def stratum(kind, na, nb):
    return f"B{min(na, nb, 6)}" if kind == "B" else f"T{min(na, 5)}"


def load_head():
    h = load_file(str(ROOT / "assets/qwen_tensors/head.safetensors"))
    W = h["embed"].float()  # (V, 2560); tied LM head
    g = 1.0 + h["final_norm"].float()
    return W, g


def vocab_stats(W, keep):
    Wk = W[keep]
    mu = Wk.mean(0)
    S = torch.zeros(W.shape[1], W.shape[1])
    for s in range(0, Wk.shape[0], 32768):
        c = Wk[s:s + 32768] - mu
        S += c.T @ c
    return mu, S / Wk.shape[0]


def load_lens(lens):
    if lens == "logit":
        return None
    payload = torch.load(ROOT / f"assets/jpp_release/lenses/{lens}.pt", map_location="cpu", weights_only=True, mmap=True)
    return payload["parameters"]["jacobians"]


def build_null_pool(excluded, used):
    tok = Tokenizer.from_file(str(TOK))
    pool = []
    for _, i in tok.get_vocab().items():
        if i in excluded or i in used:
            continue
        if re.fullmatch(r" [a-z]{3,}", tok.decode([i])):
            pool.append(i)
    return np.array(sorted(pool))


def by_stratum(real):
    g = defaultdict(list)
    for e in real:
        g[stratum(e["kind"], len(e["poleA"]), len(e["poleB"]))].append(e)
    return dict(sorted(g.items()))


def null_entry(label, group, t, s, A, B):
    return dict(label=label, group=group, kind=t["kind"], status=t["status"], stratum=s, template=t["label"],
                poleA=[{"token_id": int(i)} for i in A], poleB=[{"token_id": int(i)} for i in B],
                splitA=t["splitA"], splitB=t["splitB"])


def make_random_nulls(real, pool, per, seed):
    rng = random.Random(seed)
    edges = np.quantile(pool, np.linspace(0, 1, 11))
    by_dec = [pool[(pool >= edges[k]) & (pool <= edges[k + 1])] for k in range(10)]
    dec = lambda i: int(np.clip(np.searchsorted(edges, i, side="right") - 1, 0, 9))
    out = []
    for s, ents in by_stratum(real).items():
        for j in range(per):
            t = rng.choice(ents)
            used, sides = set(), []
            for pole in (t["poleA"], t["poleB"]):
                side = []
                for w in pole:
                    cands = by_dec[dec(w["token_id"])]
                    while True:
                        c = int(cands[rng.randrange(len(cands))])
                        if c not in used:
                            used.add(c)
                            side.append(c)
                            break
                sides.append(side)
            out.append(null_entry(f"NULLR_{s}_{j:04d}", "null_random", t, s, *sides))
    return out


def make_lexicon_nulls(real, per, seed):
    rng = random.Random(seed)
    pools = {k: sorted({x["token_id"] for e in real if e["kind"] == k for x in e["poleA"] + e["poleB"]}) for k in ("B", "T")}
    out = []
    for s, ents in by_stratum(real).items():
        for j in range(per):
            t = rng.choice(ents)
            na = len(t["poleA"])
            ids = rng.sample(pools[t["kind"]], na + len(t["poleB"]))
            out.append(null_entry(f"NULLL_{s}_{j:04d}", "null_lexicon", t, s, ids[:na], ids[na:]))
    return out


def ids(e, side):
    return torch.tensor([x["token_id"] for x in e[side]])


def full_rows(entries, W):
    if not entries:
        return torch.zeros(0, W.shape[1])
    return torch.stack([W[ids(e, "poleA")].mean(0) - W[ids(e, "poleB")].mean(0) for e in entries])


def half_rows(entries, W):
    """Split-half contrast rows. A pole with a single word (single_word T concepts) is used
    whole in both halves, so only the other pole is split; the note records it."""
    h1, h2, notes = [], [], []
    for e in entries:
        A, B = ids(e, "poleA"), ids(e, "poleB")
        (a1, a2), (b1, b2) = e["splitA"], e["splitB"]
        note = []
        if not a1 or not a2:
            a1 = a2 = list(range(len(A)))
            note.append("A_whole")
        if not b1 or not b2:
            b1 = b2 = list(range(len(B)))
            note.append("B_whole")
        h1.append(W[A[a1]].mean(0) - W[B[b1]].mean(0))
        h2.append(W[A[a2]].mean(0) - W[B[b2]].mean(0))
        notes.append("+".join(note))
    if not entries:
        z = torch.zeros(0, W.shape[1])
        return z, z, notes
    return torch.stack(h1), torch.stack(h2), notes


def merge_top(prev_val, prev_idx, prev_aux, val, idx, aux, k):
    v = torch.cat([prev_val, val], 1)
    i = torch.cat([prev_idx, idx], 1)
    a = torch.cat([prev_aux, aux], 1)
    sel = replication(a[..., 0], a[..., 1]).topk(min(k, v.shape[1]), dim=1).indices  # rank by R
    return v.gather(1, sel), i.gather(1, sel), a.gather(1, sel.unsqueeze(-1).expand(-1, -1, a.shape[2]))


def replication(S1, S2):
    return torch.where(S1 * S2 > 0, torch.minimum(S1.abs(), S2.abs()), torch.zeros_like(S1))


def run(real, nulls, layers, maps, downs, W, g, Sigma, log=print):
    """Score real rows (tops by R, halves) and null rows (per-layer max |S| and max R)."""
    Cf = full_rows(real, W)
    C1, C2, notes = half_rows(real, W)
    Cn = full_rows(nulls, W)
    Cn1, Cn2, _ = half_rows(nulls, W)
    K, Kn = len(real), len(nulls)
    top1pct = int(0.01 * N_PER_LAYER * len(layers))
    top_val = torch.zeros(K, 0)
    top_idx = torch.zeros(K, 0, dtype=torch.long)
    top_aux = torch.zeros(K, 0, 2)
    h_thr = torch.zeros(2, K, 0)
    max_real, maxR_real = torch.zeros(K, 32), torch.zeros(K, 32)
    max_null, maxR_null = torch.zeros(Kn, 32), torch.zeros(Kn, 32)
    for l in layers:
        tl = time.time()
        D = downs[f"down.{l}"].float()  # (2560, 9216)
        Jd = D if (maps is None or l == 31) else maps[l].float() @ D
        Y = g[:, None] * Jd
        Yn = Y / ((Sigma @ Y) * Y).sum(0).clamp_min(1e-30).sqrt()  # columns scaled to unit vocab std
        if K:
            S, S1, S2 = Cf @ Yn, C1 @ Yn, C2 @ Yn
            R = replication(S1, S2)
            max_real[:, l] = S.abs().max(1).values
            maxR_real[:, l] = R.max(1).values
            tp = R.topk(min(N_TOP, S.shape[1]), dim=1).indices
            aux = torch.stack([S1.gather(1, tp), S2.gather(1, tp)], -1)
            top_val, top_idx, top_aux = merge_top(top_val, top_idx, top_aux, S.gather(1, tp), tp + l * N_PER_LAYER, aux, N_TOP)
            hk = min(top1pct, S.shape[1])
            hv = torch.stack([S1.abs().topk(hk, dim=1).values, S2.abs().topk(hk, dim=1).values])
            h_thr = torch.cat([h_thr, hv], 2).topk(min(top1pct, h_thr.shape[2] + hk), dim=2).values
            del S, S1, S2, R
        for s0 in range(0, Kn, 4000):
            sl = slice(s0, s0 + 4000)
            max_null[sl, l] = (Cn[sl] @ Yn).abs().max(1).values
            maxR_null[sl, l] = replication(Cn1[sl] @ Yn, Cn2[sl] @ Yn).max(1).values
        log(f"layer {l} done {time.time() - tl:.1f}s")
    return dict(top_val=top_val.numpy(), top_idx=top_idx.numpy().astype(np.int32), top_aux=top_aux.numpy(),
                half_thr=h_thr[:, :, -1].numpy() if h_thr.shape[2] else np.zeros((2, K), np.float32),
                half_note=np.array(notes), maxabs_layer=np.concatenate([max_real.numpy(), max_null.numpy()]),
                maxR_layer=np.concatenate([maxR_real.numpy(), maxR_null.numpy()]),
                top1pct=top1pct)


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--lens", choices=["jpp", "r", "logit"], required=True)
    ap.add_argument("--layers", type=int, nargs="*", default=None,
                    help="default: 0..30 (lens layers); layer 31 only with --lens logit")
    ap.add_argument("--null-only", action="store_true",
                    help="score only the random-token null (no concept rows, no lexicon-word null)")
    ap.add_argument("--per-stratum", type=int, default=1000)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--lexicon", type=Path, default=ROOT / "lexicon/elsst_poles.json")
    args = ap.parse_args()
    if args.layers is None:
        args.layers = list(range(31))
    if args.lens != "logit" and 31 in args.layers:
        raise SystemExit("layer 31 has no lens map; score it with --lens logit")
    t0 = time.time()

    lex = json.loads(args.lexicon.read_text(encoding="utf-8"))
    real = [dict(e, group="real", stratum=stratum(e["kind"], len(e["poleA"]), len(e["poleB"])))
            for e in lex["entries"] if e["status"] in ("ok", "single_word")]
    excluded = set(json.loads((ROOT / "assets/jpp_release/excluded_token_ids.json").read_text()))
    used = {x["token_id"] for e in lex["entries"] for x in e["poleA"] + e["poleB"]}
    pool = build_null_pool(excluded, used)
    nulls = make_random_nulls(real, pool, args.per_stratum, SEED_RANDOM)
    if not args.null_only:
        nulls += make_lexicon_nulls(real, args.per_stratum, SEED_LEXICON)
    rows = [] if args.null_only else real

    W, g = load_head()
    keep = torch.ones(W.shape[0], dtype=torch.bool)
    keep[torch.tensor(sorted(excluded))] = False
    _, Sigma = vocab_stats(W, keep)
    downs = load_file(str(ROOT / "assets/qwen_tensors/down_proj.safetensors"))
    maps = load_lens(args.lens)
    print(f"real {len(rows)}, null {len(nulls)}, random-token pool {len(pool)}, setup {time.time()-t0:.0f}s", flush=True)

    out = run(rows, nulls, args.layers, maps, downs, W, g, Sigma, log=lambda m: print(m, flush=True))
    allrows = rows + nulls
    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        args.out,
        labels=np.array([e["label"] for e in allrows]),
        kinds=np.array([e["kind"] for e in allrows]),
        status=np.array([e["status"] for e in allrows]),
        group=np.array([e["group"] for e in allrows]),
        stratum=np.array([e["stratum"] for e in allrows]),
        n_a=np.array([len(e["poleA"]) for e in allrows]),
        n_b=np.array([len(e["poleB"]) for e in allrows]),
        layers=np.array(args.layers),
        **{k: v for k, v in out.items() if k != "top1pct"},
    )
    meta = dict(lens=args.lens, layers=args.layers, null_only=args.null_only, per_stratum=args.per_stratum,
                lexicon=str(args.lexicon), lexicon_sha256=sha(args.lexicon),
                lens_sha256=None if args.lens == "logit" else sha(ROOT / f"assets/jpp_release/lenses/{args.lens}.pt"),
                n_top=N_TOP, top1pct=out["top1pct"], seconds=round(time.time() - t0, 1))
    args.out.with_suffix(".json").write_text(json.dumps(meta, indent=1))
    json.dump([dict(label=e["label"], group=e["group"], stratum=e["stratum"], template=e["template"],
                    A=[x["token_id"] for x in e["poleA"]], B=[x["token_id"] for x in e["poleB"]]) for e in nulls],
              open(args.out.with_name(args.out.stem + "_nulls.json"), "w"))
    print(json.dumps(meta))


if __name__ == "__main__":
    main()
