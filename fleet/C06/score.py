"""Scores run.py's results against PREREG.md's frozen bands. `python score.py OUT.json`."""
import collections
import json
import math
import statistics
import sys

import theory

cells = collections.defaultdict(lambda: collections.defaultdict(list))
for row in json.load(open(sys.argv[1])):
    for key in ("batch", "fresh", "ratio"):
        if key in row:
            cells[row["arch"], row["act"], row["cotangent"], row["n"], row["uses"]][key].append(row[key])
mean = {key: {k: statistics.mean(v) for k, v in value.items()} for key, value in cells.items()}
sd = {key: {k: statistics.stdev(v) for k, v in value.items()} for key, value in cells.items()}
CAPPED, CONTROLS = ("relu", "gelu", "silu"), ("tanh", "crelu", "swiglu")
fails = collections.defaultdict(list)


def check(name, ok, what):
    if not ok:
        fails[name].append(what)


def fan_in(arch, n):
    return n if arch == "mlp" else n // 4


print("white cotangents, seed mean (sd): P_fresh | P_batch | predicted P_fresh, P_batch | count T")
for (arch, act, cot, n, uses), m in sorted(mean.items()):
    if cot != "white":
        continue
    k, kappa = theory.moments(act)
    spread = sd[arch, act, cot, n, uses]
    floor = kappa ** 2 / fan_in(arch, n)
    want_fresh = theory.sign_fresh(k) + (0 if act in CAPPED else floor)
    want_batch = theory.sign_batch(k, uses) + (0 if act in CAPPED else floor)
    if n in (256, 2048):
        print(f"{arch:5} {act:6} n={n:4} T={uses:4}  1/Pf={m['fresh']:9.5f} ({spread['fresh']:.5f})  "
              f"1/Pb={m['batch']:9.5f} ({spread['batch']:.5f})  pred {want_fresh:.5f} {want_batch:.5f}  "
              f"Pf={1 / m['fresh']:8.1f} Pb={1 / m['batch']:7.1f} T={uses}")
    tag = f"{arch} {act} n={n} T={uses}"
    if act in CAPPED and n >= 256:
        band = 0.10 if arch == "mlp" else 0.15
        if uses >= 400 or uses == 16:
            miss = m["fresh"] / want_fresh - 1
            check("P1", abs(miss) <= (band if uses >= 400 else 0.25), f"{tag} fresh {miss:+.0%}")
        if uses >= 400:
            check("P1", 1 / m["fresh"] <= 1.1 / k ** 2, f"{tag} P_fresh {1 / m['fresh']:.1f} > 1.1/khat^2")
            check("P2", abs(m["batch"] - want_batch) <= 0.10 * want_batch + 2 / fan_in(arch, n),
                  f"{tag} batch {m['batch'] / want_batch - 1:+.0%}")
        if uses == 1600:
            flat = m["fresh"] / mean[arch, act, cot, n, 400]["fresh"] - 1
            check("P1", abs(flat) <= 0.10, f"{tag} fresh moves {flat:+.0%} from T=400")
        if uses >= 96:
            check("P2", 1 / m["batch"] / uses < 0.5, f"{tag} P_batch/T = {1 / m['batch'] / uses:.2f}")
        if act == "relu" and uses == 1600:
            check("P2", 1 / m["batch"] / uses < 0.05, f"{tag} P_batch/T = {1 / m['batch'] / uses:.3f}")
    if act in CONTROLS:
        check("P3", abs(m["batch"] - want_batch) <= 0.15 * want_batch + 1 / n,
              f"{tag} batch {m['batch']:.5f} vs {want_batch:.5f}")
        if n == 2048 and uses <= 400:
            check("P3", abs(1 / m["batch"] / uses - 1) <= 0.20, f"{tag} P_batch/T = {1 / m['batch'] / uses:.2f}")

print("\nP4 kernel ratio, MLP, n=2048, T=1600, white: P_ratio | predicted | 1/khat^2")
for act in CAPPED:
    k = theory.moments(act)[0]
    got, want = 1 / mean["mlp", act, "white", 2048, 1600]["ratio"], 1 / (theory.ratio_fresh(k) + (1 - k) / 1600)
    print(f"  {act:5} {got:7.2f} {want:7.2f} {1 / k ** 2:7.2f}")
    check("P4", abs(got / want - 1) <= 0.15, f"{act} ratio P {got:.2f} vs {want:.2f}")

print("\nP5 shared-mean cotangent, MLP: P_fresh | predicted 2/(pi k)")
for act in CAPPED:
    k = theory.moments(act)[0]
    for n in (256, 1024, 2048):
        for uses in (400, 1600):
            got = 1 / mean["mlp", act, "shared", n, uses]["fresh"]
            print(f"  {act:5} n={n:4} T={uses:4} {got:6.2f} {1 / theory.sign_shared(k):6.2f}")
            check("P5", abs(got * theory.sign_shared(k) - 1) <= 0.15, f"{act} n={n} T={uses} {got:.2f}")

for name in ("P1", "P2", "P3", "P4", "P5"):
    print(f"\n{name}: {'PASS' if not fails[name] else f'FAIL ({len(fails[name])})'}")
    for what in fails[name]:
        print("   ", what)
