"""Compare atlas directions with the J++ token lists Neuronpedia publishes for the same neurons.

For a random sample of named neurons, fetch the public feature page data and take the 20 strongest
tokens at the positive and at the negative end of the J++ list. Every end a name claims is checked:
`writes_toward` should appear at the positive end, `writes_away_from` at the negative end. A claim
is "confirmed" if a token at the claimed end starts with the first five letters of one of its words
(words of up to three letters must match exactly), "reversed" if that happens only at the other end,
and "not listed" if neither end has it. The lists are short and multilingual, so "not listed" is not
evidence against a name.

Read-only requests to a public API; nothing is uploaded.
"""
import argparse
import csv
import json
import random
import time
import urllib.request
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
URL = "https://www.neuronpedia.org/api/feature/qwen3.5-4b/{}/{}"


def fetch(r):
    for k in range(4):
        try:
            req = urllib.request.Request(URL.format(r["layer"], r["channel"]), headers={"User-Agent": "python-urllib"})
            with urllib.request.urlopen(req, timeout=40) as f:
                j = json.load(f)
            t = {x["pole"]: [s.strip().lower() for s in x["tokens"]] for x in j["tokenLists"] if x["name"] == "J++ Lens"}
            return r["neuron"], t["POSITIVE"], t["NEGATIVE"]
        except OSError:
            time.sleep(3 * (k + 1))
    return r["neuron"], None, None


def verdict(words, end, other):
    words = words.split("/")
    hit = lambda toks: any(t == w if len(w) <= 3 else t.startswith(w[:5]) for t in toks for w in words)
    return "confirmed" if hit(end) else "reversed" if hit(other) else "not listed"


def named(path):
    with open(path, encoding="utf-8", newline="") as f:
        return [r for r in csv.DictReader(f) if r["name"]]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--seed", type=int, default=20261216)
    a = ap.parse_args()
    rows = random.Random(a.seed).sample(named(ROOT / "results/neuron_atlas.csv"), a.n)
    with ThreadPoolExecutor(4) as ex:
        T = {n: (p, m) for n, p, m in ex.map(fetch, rows) if p is not None}
    res = dict(sampled=a.n, fetched=len(T), seed=a.seed, toward=Counter(), away=Counter())
    rev = []
    for r in rows:
        if r["neuron"] not in T:
            continue
        pos, neg = T[r["neuron"]]
        for col, end, other, k in (("writes_toward", pos, neg, "toward"), ("writes_away_from", neg, pos, "away")):
            if r[col]:
                v = verdict(r[col], end, other)
                res[k][v] += 1
                if v == "reversed":
                    rev.append((r["neuron"], r["name"], r[col], end[:8], other[:8]))
    print(json.dumps(res, indent=1, ensure_ascii=False))
    for x in rev:
        print("reversed:", *x)


if __name__ == "__main__":
    main()
