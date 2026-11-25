"""tok.weight's limit a, b per coincidence stratum at B = 1 and B = 256 (P = 32, K = 50304, uniform tokens: the arm (d)
probe's `DataLaw.zipf`; Zipf targets), from the single-coincidence kernel library (patterns.py) and, for B = 1's other
strata, direct recursions (other.py's outputs).

    strata.py b1 | b256 R   (R simulated B = 256 replicas)
"""
import glob
import math
import sys

import torch

sys.path.insert(0, "/home/user/wt-tok/results/pro_answers/kappa_tok_jvp.d")
import limit_tok as L  # noqa: E402

HERE = "/home/user/wt-tok/results/pro_answers/kappa_tok_jvp.d"
P, K = 32, 50304
OMEGA, ETA, EPS, N_BASE = math.sqrt(256 / 3), 1.0, 1e-8, 256      # readout n sigma_o, tok lr, base eps, base width
SIGMA_O = OMEGA / N_BASE
W = 1 / torch.arange(1, K + 1, dtype=L.DT)
LAW = W / W.sum()


def library(samples: int = 2048):
    """{a': [(t, hs, ss), ...]} of the computed patterns."""
    lib = {}
    for f in sorted(glob.glob(f"{HERE}/patterns/p_*_{samples}_*.pt")):
        d = torch.load(f)
        lib.setdefault(d["a"], []).append((d["t"], d["hs"], d["ss"]))
    return lib


def p_single() -> tuple[float, float]:
    """(P(event), P(one clean coincidence: 64 ids distinct but one held-step pair)) at B = 1, exact."""
    lf = lambda k, m: sum(math.log(K - i) for i in range(k, k + m))      # log of K-k falling m
    p_none = math.exp(lf(0, 32) - 32 * math.log(K))     # step ids' distinct count enters: exact via the step's law
    # P(event) = 1 - E[(1 - d/K)^32], d the step's distinct ids (DP over positions)
    dist = torch.zeros(33, dtype=L.DT)
    dist[0] = 1
    for _ in range(32):
        new = torch.zeros_like(dist)
        d = torch.arange(33, dtype=L.DT)
        new += dist * d / K
        new[1:] += dist[:-1] * (K - d[:-1]) / K
        dist = new
    p_event = 1 - float((dist * (1 - torch.arange(33, dtype=L.DT) / K) ** 32).sum())
    p_clean = math.exp(lf(0, 32) + 2 * math.log(32) + lf(32, 31) - 64 * math.log(K))
    del p_none
    return p_event, p_clean


def single_b1(lib, draws: int, gen) -> dict:
    """E[a | clean single], E[b | clean single] at B = 1: per library pattern, step targets drawn ``draws`` times;
    the mean over t within a', then over a' (stratified: a' uniform, t uniform)."""
    per_a = {}
    for a, entries in lib.items():
        vals = []
        for t, hs, ss in entries:
            y = torch.multinomial(LAW, draws * P, True, generator=gen).reshape(draws, P)
            ab = []
            for row in y:
                labels = torch.unique(row)
                x, *_ = L.contribution(hs, ss, row, labels, K, ETA, OMEGA, EPS, SIGMA_O, P)
                ab.append(L.gain_curvature(x, LAW, labels))
            vals.append(torch.tensor(ab, dtype=L.DT).mean(0))
        per_a[a] = torch.stack(vals)
    means = torch.stack([v.mean(0) for v in per_a.values()])            # (a', 2)
    within = torch.stack([v.var(0) / len(v) for v in per_a.values() if len(v) > 1])
    return {"a": float(means[:, 0].mean()), "b": float(means[:, 1].mean()),
            "a_se": float(within[:, 0].sum().sqrt() / len(means)), "b_se": float(within[:, 1].sum().sqrt() / len(means)),
            "per_a": means}


def replica_b256(lib, gen, B: int = 256, cross: float = 0.0) -> dict:
    """One B x 32 replica (uniform tokens, Zipf targets): its coincidences from the library. Each coincident id v
    (once in the held row, at most once per step row, possibly in several rows) contributes its rows' kernels: Pi^HS
    per row is the pattern (a', t_r) (a two-row problem: exact), Pi^SS's within-row blocks the pattern's step block;
    the cross-row blocks (shared id at (t_r, t_r')) are not in the library: ``cross`` in [-1, 1] sets them to that
    fraction of their Cauchy-Schwarz bound sqrt(ss_r(tau, tau) ss_r'(tau', tau')) (0: dropped). t_r is drawn from
    the library's t for a' (t is uniform and independent of the row's i.i.d. targets: a relabelling). A v repeated in
    the held row or within a step row (rare) is superposed from singles and counted in ``rare``."""
    step = torch.randint(0, K, (B, P), generator=gen)
    held = torch.randint(0, K, (P,), generator=gen)
    y = torch.multinomial(LAW, B * P, True, generator=gen).reshape(B, P)
    labels = torch.unique(y)
    x = torch.zeros(P, len(labels), dtype=L.DT)
    where = {}
    for r, row in enumerate(step.tolist()):
        for t, v in enumerate(row):
            where.setdefault(v, []).append((r, t))
    rare, coincident, rows = 0, 0, 0
    for v in set(held.tolist()) & where.keys():
        hpos = (held == v).nonzero().flatten().tolist()
        occ = where[v]
        rare += len(hpos) > 1 or len({r for r, _ in occ}) < len(occ)
        coincident += len(hpos)
        rows += len(occ)
        pick = lambda a: lib[a][int(torch.randint(len(lib[a]), (1,), generator=gen))]
        picks = [pick(hpos[0]) for _ in occ]              # per step occurrence: (t, hs, ss) of pattern (a', t)
        hs = torch.cat([p[1] for p in picks], 1)
        for a in hpos[1:]:                                 # rare: superposed (its own t, not the row's)
            hs = hs + torch.cat([pick(a)[1] for _ in occ], 1)
        m = len(occ)
        ss = torch.zeros(m * P, m * P, dtype=L.DT)
        for i, p in enumerate(picks):
            ss[i * P:(i + 1) * P, i * P:(i + 1) * P] = p[2]
        if cross and m > 1:
            d = ss.diagonal().clamp_min(0).sqrt()
            bound = d[:, None] * d[None, :]
            for i in range(m):
                for j in range(m):
                    if i != j:
                        ss[i * P:(i + 1) * P, j * P:(j + 1) * P] = cross * bound[i * P:(i + 1) * P, j * P:(j + 1) * P]
        yv = torch.cat([y[r] for r, _ in occ])
        x += L.contribution(hs, ss, yv, labels, K, ETA, OMEGA, EPS, SIGMA_O, B * P)[0]
    a, b = L.gain_curvature(x, LAW, labels)
    return {"a": a, "b": b, "coincident": coincident, "rows": rows, "rare": rare}


if __name__ == "__main__":
    lib = library()
    print("library:", sum(map(len, lib.values())), "patterns over", len(lib), "held positions")
    if sys.argv[1] == "b1":
        pe, pc = p_single()
        print(f"P(event) {pe:.10g}  P(clean single) {pc:.10g}  P(clean | event) {pc / pe:.6f}")
        s = single_b1(lib, 200, torch.Generator().manual_seed(11))
        print(f"clean single: E[a] {s['a']:.6g} +- {s['a_se']:.2g}  E[b] {s['b']:.6g} +- {s['b_se']:.2g}  "
              f"kappa {s['b'] / s['a']:.6g}")
        torch.save(s, f"{HERE}/strata_b1_single.pt")
    if sys.argv[1] == "b256":
        R = int(sys.argv[2])
        runs = {}
        for cross in (0.0, 1.0):        # the same replicas (seeded alike): dropped, at + Cauchy-Schwarz (-: V' < 0 possible)
            runs[cross] = [replica_b256(lib, torch.Generator().manual_seed(50_000 + r), cross=cross) for r in range(R)]
        rows = runs[0.0]
        a = torch.tensor([x["a"] for x in rows], dtype=L.DT)
        b = torch.tensor([x["b"] for x in rows], dtype=L.DT)
        m = torch.tensor([x["coincident"] for x in rows])
        print(f"B = 256, {R} replicas: E[a] {a.mean():.5g} +- {a.std() / R ** .5:.2g}  E[b] {b.mean():.5g} +- "
              f"{b.std() / R ** .5:.2g}  kappa {b.mean() / a.mean():.5g}  per-replica CV a {a.std() / a.mean():.3g} "
              f"b {b.std() / b.mean():.3g}")
        for c in (1.0,):
            ac = torch.tensor([x["a"] for x in runs[c]]).mean()
            bc = torch.tensor([x["b"] for x in runs[c]]).mean()
            print(f"  cross-row Pi^SS blocks at {c:+} x their Cauchy-Schwarz bound: E[a] {ac:.5g} ({ac / a.mean() - 1:+.2e})"
                  f"  E[b] {bc:.5g} ({bc / b.mean() - 1:+.2e})")
        rare = sum(x["rare"] for x in rows)
        multi = sum(x["rows"] - x["coincident"] for x in rows)
        print(f"  coincident held positions per replica {m.double().mean():.3f}; rare (repeat in held / within a row) ids"
              f" {rare}; extra step rows (an id in several rows) {multi} over {int(m.sum())} coincidences")
        for k in sorted(set(m.tolist())):
            sel = m == k
            n = int(sel.sum())
            print(f"  stratum m = {k:2d}: P {n / R:.4f}  E[a|m] {a[sel].mean():.5g}" + (
                f" +- {a[sel].std() / n ** .5:.2g}  E[b|m] {b[sel].mean():.5g} +- {b[sel].std() / n ** .5:.2g}"
                if n > 1 else f"  E[b|m] {b[sel].mean():.5g}"))
        torch.save({"a": a, "b": b, "m": m}, f"{HERE}/strata_b256_{R}.pt")
