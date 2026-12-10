"""Checks for regions.py before any real data is clustered.
1. Nearest-neighbour-chain average linkage == brute-force O(n^3) average linkage
   (same sorted merge heights, same partitions at several cuts).
2. Planted clusters: 8 groups of 25 rows (each row a noisy copy of its group centre with a random
   sign flip) among 300 background rows. With tau = the 99th percentile of |cos| between random
   background rows, every planted group must come back as one region (Jaccard >= 0.9), the
   recovered orientations must match the planted signs up to a global flip, and background rows
   must rarely enter a region.
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import regions as R  # noqa: E402


def brute_average(D0):
    n = len(D0)
    cl = [[i] for i in range(n)]
    heights, parts = [], []
    while len(cl) > 1:
        best = (np.inf, None, None)
        for a in range(len(cl)):
            for b in range(a + 1, len(cl)):
                d = D0[np.ix_(cl[a], cl[b])].mean()
                if d < best[0]:
                    best = (d, a, b)
        d, a, b = best
        cl[a] = cl[a] + cl[b]
        del cl[b]
        heights.append(d)
        parts.append((d, [sorted(c) for c in cl]))
    return np.array(heights), parts


def same_partition(lab, groups):
    canon = sorted(sorted(np.where(lab == c)[0].tolist()) for c in np.unique(lab))
    return canon == sorted(groups)


def test_linkage():
    rng = np.random.default_rng(1)
    for trial in range(5):
        X = rng.normal(size=(60, 10))
        D0 = R.abscos_dist(X)
        merges = R.average_linkage(D0.copy())
        h_bf, parts = brute_average(D0)
        assert np.allclose(np.sort(merges[:, 2]), h_bf, atol=1e-10), "merge heights differ"
        for q in (0.2, 0.5, 0.8, 0.95):
            k = int(q * len(h_bf))
            h = (h_bf[k] + h_bf[k + 1]) / 2 if h_bf[k + 1] > h_bf[k] else h_bf[k]
            groups = next(p for d, p in reversed(parts) if d <= h)
            assert same_partition(R.cut(merges, 60, h), groups), f"partition differs at cut {h:.4f}"
        Z = R.to_scipy(merges, 60)
        assert Z[-1, 3] == 60 and np.all(np.diff(Z[:, 2]) >= 0)
    print("linkage: NN-chain matches brute force on 5 x 60 points: PASS")


def test_planted():
    rng = np.random.default_rng(2)
    K, G, m, nb = 100, 8, 25, 300
    centres = rng.normal(size=(G, K))
    rows, truth, sign = [], [], []
    for gi in range(G):
        for _ in range(m):
            s = rng.choice([-1, 1])
            rows.append(s * (centres[gi] + rng.normal(size=K) * 1.0))
            truth.append(gi)
            sign.append(s)
    bg = rng.normal(size=(nb, K))
    F = np.vstack([np.array(rows), bg]).astype(np.float32)
    truth = np.array(truth + [-1] * nb)
    sign = np.array(sign + [0] * nb)
    big_bg = rng.normal(size=(5000, K)).astype(np.float32)
    pi = rng.integers(0, 5000, 50000)
    pj = rng.integers(0, 4999, 50000)
    pj = pj + (pj >= pi)
    tau, _ = R.null_tau(big_bg, (pi, pj))
    lab, _ = R.cluster(F, tau)
    reg = R.regions_from_labels(lab)
    ok = True
    for gi in range(G):
        mem = np.where(truth == gi)[0]
        j = R.best_jaccard(mem, lab)
        r = np.bincount(reg[mem]).argmax()
        idx = np.where(reg == r)[0]
        _, s, _, _ = R.axis(F[idx])
        gm = truth[idx] == gi
        agree = np.mean(s[gm] * sign[idx][gm] > 0) if r else 0
        agree = max(agree, 1 - agree)
        print(f"  group {gi}: best Jaccard {j:.2f}, region R{r:03d}, orientation agreement {agree:.2f}")
        ok &= j >= 0.9 and r > 0 and agree == 1.0
    leak = np.mean(reg[truth == -1] > 0)
    print(f"  tau {tau:.3f}; regions {reg.max()}; background rows inside a region {leak:.1%}")
    ok &= leak <= 0.05
    # weighted resampling keeps the planted structure
    w = np.bincount(rng.integers(0, K, K), minlength=K).astype(np.float32)
    tb, _ = R.null_tau(big_bg, (pi, pj), w)
    lb, _ = R.cluster(F * np.sqrt(w), tb)
    jb = [R.best_jaccard(np.where(truth == gi)[0], lb) for gi in range(G)]
    print(f"  one column resample: tau {tb:.3f}, min Jaccard {min(jb):.2f}")
    ok &= min(jb) >= 0.8
    # ARI sanity
    assert abs(R.ari(lab, lab) - 1) < 1e-12
    assert ok, "planted test failed"
    print("planted clusters: PASS")


if __name__ == "__main__":
    test_linkage()
    test_planted()
    print("ALL PASS")
