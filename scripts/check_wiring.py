"""Wiring checks for score.py, run before any concept is read.

W1 embedding sanity: cos(king, queen) > cos(king, carrot) etc. (weights not garbled)
W2 the release's own readout path (z = h @ J.T, RMSNorm with 1+w, tied head, filtered
   vocab) and score.py's y = (1+g) * (J d) give the same top-10 tokens and the same
   per-token z-scores, for neurons at several layers
W3 analytic vocabulary std sqrt(y' Sigma y) equals the brute-force std over the
   filtered vocabulary
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import torch
from safetensors.torch import load_file
from tokenizers import Tokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent))
from score import ROOT, TOK, load_head, vocab_stats  # noqa: E402

sys.stdout.reconfigure(encoding="utf-8")
lens = sys.argv[1] if len(sys.argv) > 1 else "logit"
tok = Tokenizer.from_file(str(TOK))
W, g = load_head()
excluded = json.loads((ROOT / "assets/jpp_release/excluded_token_ids.json").read_text())
keep = torch.ones(W.shape[0], dtype=torch.bool)
keep[torch.tensor(excluded)] = False
eps = 1e-6
ok = True


def tid(s):
    ids = tok.encode(s, add_special_tokens=False).ids
    assert len(ids) == 1, s
    return ids[0]


# W1
Wn = torch.nn.functional.normalize(W, dim=1)
pairs = [(" king", " queen", " carrot"), (" poverty", " wealth", " bicycle"), (" trust", " distrust", " volcano")]
for a, b, c in pairs:
    ab = float(Wn[tid(a)] @ Wn[tid(b)]); ac = float(Wn[tid(a)] @ Wn[tid(c)])
    print(f"W1 cos({a},{b})={ab:.3f}  cos({a},{c})={ac:.3f}")
    ok &= ab > ac

# W2, W3
mu, Sigma = vocab_stats(W, keep)
downs = load_file(str(ROOT / "assets/qwen_tensors/down_proj.safetensors"))
maps = None
if lens != "logit":
    maps = torch.load(ROOT / f"assets/jpp_release/lenses/{lens}.pt", map_location="cpu", weights_only=True, mmap=True)["parameters"]["jacobians"]
for l, i in [(0, 7), (12, 1234), (20, 4321), (30, 9215)]:
    d = downs[f"down.{l}"].float()[:, i]
    # release path
    z = d if maps is None else d @ maps[l].float().T
    z = z * torch.rsqrt(z.square().mean() + eps)
    logits = (z * g) @ W.T
    logits_f = logits.masked_fill(~keep, float("-inf"))
    top_rel = logits_f.topk(10).indices.tolist()
    # score.py path
    y = g * (d if maps is None else maps[l].float() @ d)
    zs = ((W - mu) @ y) / ((Sigma @ y) @ y).sqrt()
    top_mine = zs.masked_fill(~keep, float("-inf")).topk(10).indices.tolist()
    # brute std over the filtered vocab of the release logits, and z agreement
    lk = logits[keep].double()
    z_brute = (logits.double() - lk.mean()) / lk.std(unbiased=False)
    zdiff = float((z_brute[keep] - zs[keep].double()).abs().max())
    same = top_rel == top_mine
    print(f"W2/W3 L{l}.N{i}: top10 same={same}  max|z_release - z_score|={zdiff:.2e}  top={[tok.decode([t]) for t in top_mine[:5]]}")
    ok &= same and zdiff < 1e-3
print("ALL PASS" if ok else "FAIL")
sys.exit(0 if ok else 1)
