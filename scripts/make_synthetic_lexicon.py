"""Synthetic lexicon for an end-to-end pipeline test (no ELSST words).

Random entries: poles of random vocabulary tokens, sizes like the real lexicon.
Planted entries: for a chosen neuron, pole A = its 6 highest-z tokens, pole B = its 6
lowest-z tokens under the J++ lens; the pipeline should assign that neuron to the entry.
A planted "literal" entry puts one top token of a neuron among random words: it may pass
the |S| threshold but should fail the split-half rule or carry the lexical flag.
Usage: make_synthetic_lexicon.py OUT.json
"""
from __future__ import annotations

import json
import random
import sys
from pathlib import Path

import torch
from safetensors.torch import load_file
from tokenizers import Tokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent))
import score  # noqa: E402

out = Path(sys.argv[1])
tok = Tokenizer.from_file(str(score.TOK))
excluded = set(json.loads((score.ROOT / "assets/jpp_release/excluded_token_ids.json").read_text()))
pool = score.build_null_pool(excluded, set()).tolist()
pool_t = torch.tensor(pool)
rng = random.Random(11)
W, g = score.load_head()
keep = torch.ones(W.shape[0], dtype=torch.bool)
keep[torch.tensor(sorted(excluded))] = False
mu, Sigma = score.vocab_stats(W, keep)
downs = load_file(str(score.ROOT / "assets/qwen_tensors/down_proj.safetensors"))
maps = score.load_lens("jpp")


def w(i):
    return {"word": tok.decode([i]).strip(), "form": tok.decode([i]), "token_id": int(i)}


def split(n):
    idx = list(range(n))
    rng.shuffle(idx)
    return [sorted(idx[: n // 2]), sorted(idx[n // 2:])]


def entry(label, kind, A, B):
    return dict(concept_uri=f"syn:{label}", label=label, broader="", kind=kind, source="synthetic", status="ok" if len(A) > 1 else "single_word",
                poleA=[w(i) for i in A], poleB=[w(i) for i in B], splitA=split(len(A)), splitB=split(len(B)))


def zcol(l, i):
    y = g * (maps[l].float() @ downs[f"down.{l}"].float()[:, i])
    return ((W[pool_t] - mu) @ y) / ((Sigma @ y) @ y).sqrt()


entries, used = [], set()


def fresh(n):
    res = []
    while len(res) < n:
        c = rng.choice(pool)
        if c not in used:
            used.add(c)
            res.append(c)
    return res


for k in range(40):
    na, nb = rng.choice([1, 2, 2, 3, 4, 6]), rng.choice([5, 12, 40])
    entries.append(entry(f"RAND_T{k:02d}", "T", fresh(na), fresh(nb)))
for k in range(20):
    entries.append(entry(f"RAND_B{k:02d}", "B", fresh(rng.choice([3, 4, 5, 6])), fresh(rng.choice([3, 4, 5, 6]))))
planted = {}
PLANTS = [(25, 100, "B"), (12, 2000, "B"), (5, 300, "B"), (18, 777, "B"), (22, 4000, "B"), (27, 1234, "B"),
          (30, 8000, "B"), (9, 6000, "B"), (28, 500, "T"), (15, 3000, "T"), (20, 5000, "T"), (29, 100, "T")]
for (l, i, kind) in PLANTS:
    z = zcol(l, i)
    order = z.argsort(descending=True).tolist()
    n = 6 if kind == "B" else 4
    top = [pool[j] for j in order if pool[j] not in used][:n]
    bot = [pool[j] for j in order[::-1] if pool[j] not in used][:n]
    used.update(top + bot)
    B = bot if kind == "B" else fresh(20)
    lab = f"PLANT_{kind}_L{l}N{i}"
    entries.append(entry(lab, kind, top, B))
    planted[lab] = f"L{l}.N{i}"
z = zcol(29, 4242)
lit = [pool[int(z.argmax())]]
used.update(lit)
entries.append(entry("LITERAL_B_L29N4242", "B", lit + fresh(3), fresh(4)))
planted["LITERAL_B_L29N4242"] = "L29.N4242"
out.parent.mkdir(parents=True, exist_ok=True)
out.write_text(json.dumps({"entries": entries, "planted": planted}, indent=1), encoding="utf-8")
print(f"{len(entries)} entries; planted {planted}")
