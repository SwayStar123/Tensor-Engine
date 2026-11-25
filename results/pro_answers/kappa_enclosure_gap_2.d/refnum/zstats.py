"""Task 2: moments of Z, Z1 and their parts at a saved reference state (zsampler, position RoPE, Cholesky root).
Usage: python3 .../refnum/zstats.py <state file> <n groups> <seed> [chunk tag]. Accumulates sums into
zstats_<state>_<seed>.pt; `report` mode combines every chunk of a state: python3 .../zstats.py report <state file>."""
import glob
import os
import sys
import time

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import zsampler as zs  # noqa: E402

torch.set_num_threads(1)
P = zs.P
NAMES = ("T1", "T2a", "T2w", "T3a", "T3w", "T4a", "T4w")
BLOCKS = {"SS": (slice(0, P), slice(0, P)), "HH": (slice(P, 64), slice(P, 64)), "HS": (slice(P, 64), slice(0, P))}


def accumulate(state_path, n, seed):
    st = torch.load(state_path)
    C, e = st["C"], st["e"]
    gen = torch.Generator().manual_seed(seed)
    acc = {f"{x}{p}": torch.zeros(64, 64, dtype=torch.float64) for x in ("s1_", "s2_") for p in NAMES + ("Z", "Z1")}
    t0 = time.time()
    for _ in range(n):
        q, k = zs.sample_X(C, 1, gen)
        parts = zs.Z_parts(q, k, C, e)
        parts["Z"], parts["Z1"] = zs.Z(parts), zs.Z1(parts)
        for name, val in parts.items():
            acc[f"s1_{name}"] += val[0]
            acc[f"s2_{name}"] += val[0] ** 2
    acc["n"] = n
    out = os.path.join(HERE, f"zstats_{os.path.basename(state_path)[:-3]}_{seed}.pt")
    torch.save(acc, out)
    print(f"{state_path}: {n} groups, seed {seed}, {time.time() - t0:.0f} s -> {out}", flush=True)


def report(state_path):
    st = torch.load(state_path)
    files = sorted(glob.glob(os.path.join(HERE, f"zstats_{os.path.basename(state_path)[:-3]}_*.pt")))
    accs = [torch.load(f) for f in files]
    n = sum(a["n"] for a in accs)
    s = {key: sum(a[key] for a in accs) for key in accs[0] if key != "n"}
    mean = {p: s[f"s1_{p}"] / n for p in NAMES + ("Z", "Z1")}
    m2 = {p: s[f"s2_{p}"] / n for p in NAMES + ("Z", "Z1")}
    se = {p: ((m2[p] - mean[p] ** 2).clamp_min(0) / (n - 1)).sqrt() for p in mean}
    e = st["e"]
    print(f"== {os.path.basename(state_path)} (layer {st['layer']}): n = {n} groups ({len(files)} chunks); rho = "
          f"{st['rho']:.4e}, |e|_F = {st['e_fro']:.4e}, theta = {st['theta']:.4f}")
    law_q = mean["T2a"] + mean["T2w"]
    law_k = mean["T3a"] + mean["T3w"] + mean["T4a"] + mean["T4w"]
    for b, sl in BLOCKS.items():
        z, z1, z2 = mean["Z"][sl], mean["Z1"][sl], m2["Z"][sl].sqrt()
        eb = e[sl]
        pos = eb > 0
        rel = (se["Z"][sl] / z.clamp_min(1e-300))[z > 0]
        print(f"  {b}: E Z1 mean/max = {z1.mean():.4e}/{z1.max():.4e}; E Z mean/max = {z.mean():.4e}/{z.max():.4e}"
              f" (rel se max {rel.max():.3f}, mean {rel.mean():.4f}); sqrt(E Z^2) mean/max = {z2.mean():.4e}/"
              f"{z2.max():.4e}; sqrt(E Z^2)/E Z mean = {(z2 / z.clamp_min(1e-300))[z > 0].mean():.4f}")
        print(f"      E Z / e over e > 0: mean {(z[pos] / eb[pos]).mean():.4f}, max {(z[pos] / eb[pos]).max():.4f};"
              f" block-mean ratio {z.mean() / eb.mean():.4f}; e mean/max = {eb.mean():.4e}/{eb.max():.4e}")
        print(f"      split, block means: explicit T1 {mean['T1'][sl].mean():.4e}; q: T2a {mean['T2a'][sl].mean():.4e},"
              f" T2w {mean['T2w'][sl].mean():.4e}; k: T3a {mean['T3a'][sl].mean():.4e}, T3w {mean['T3w'][sl].mean():.4e},"
              f" T4a {mean['T4a'][sl].mean():.4e}, T4w {mean['T4w'][sl].mean():.4e}; (law q + k)/explicit = "
              f"{(law_q[sl].mean() + law_k[sl].mean()) / mean['T1'][sl].mean():.4f}; widening share of Z = "
              f"{(z - z1).mean() / z.mean():.4f}")
        zg = z + (mean["T1"] + mean["T2a"] + mean["T2w"] + mean["T3a"] + mean["T3w"])[sl]
        print(f"      gap-1 literal reading (symmetric terms doubled): E Z_gap1 mean/max = {zg.mean():.4e}/{zg.max():.4e}")
    torch.save(dict(n=n, mean=mean, m2=m2, se=se), os.path.join(HERE, f"zmoments_{os.path.basename(state_path)}"))


if sys.argv[1] == "report":
    report(sys.argv[2])
else:
    accumulate(sys.argv[1], int(sys.argv[2]), int(sys.argv[3]))
