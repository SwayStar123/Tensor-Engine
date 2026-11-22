"""P1 tables from out/b1.jsonl (B = 1, exact sign, constant target, one example)."""
import json, sys
from collections import defaultdict
import numpy as np
L = 16
R = defaultdict(list)
for l in open("out/b1.jsonl"):
    r = json.loads(l)
    R[(r["T"], r["n"])].append(r)
ms = lambda v: f"{np.mean(v):.4f} ± {np.std(v, ddof=1) if len(v) > 1 else 0:.4f}"
M = lambda r, k: r["c"] ** 2 * L * r[k]
for (T, n), rs in sorted(R.items()):
    print(f"\nT = {T}, n = {n}, seeds = {len(rs)}, y = {rs[0]['y']}, c grid {len(rs[0]['rows'])} log-spaced points in [{rs[0]['rows'][0]['c']:.3f}, {rs[0]['rows'][-1]['c']:.3f}]")
    cs = [0.05, 0.1, 0.2]
    for c0 in cs:
        v = [min(r["rows"], key=lambda q: abs(np.log(q["c"] / c0)))["f"][1] for r in rs]
        print(f"   f_1 at c ~ {c0}: {ms(v)}")
    mono = [all(b["f"][1] >= a["f"][1] for a, b in zip(r["rows"][:-1], r["rows"][1:]) if b["c"] < 0.3) for r in rs]
    print(f"   f_1 nondecreasing on the grid below c = 0.3: {sum(mono)}/{len(rs)} seeds")
    nf = [len(r["flips"]) for r in rs]
    up = [sum(M(f["right"], "Jtr") > M(f["left"], "Jtr") for f in r["flips"]) for r in rs]
    print(f"   residual-sign pattern changes per seed: {nf}; of which M jumps up (no root in the gap): {up}")
    if T == 2:
        fl = [r["flips"][0] for r in rs if len(r["flips"]) == 1]
        print(f"   seeds with exactly one flip: {len(fl)}; bracket width (relative) <= {max(f['right']['c']/f['left']['c']-1 for f in fl):.1e}")
        print(f"   c+ = {ms([f['left']['c'] for f in fl])};  |f_1(c+ -) - y| max {max(abs(f['left']['f'][1]-r['y']) for f, r in zip(fl, rs)):.1e}")
        for k, nm in (("Jtr", "train example"), ("Jp", "held-out probe")):
            print(f"   {nm}: J(c+ -) = {ms([f['left'][k] for f in fl])}, J(c+ +) = {ms([f['right'][k] for f in fl])}, ln ratio = {ms([np.log(f['left'][k]/f['right'][k]) for f in fl])},"
                  f" two-root window c_hat^2 in ({np.mean([M(f['right'], k) for f in fl]):.4f}, {np.mean([M(f['left'], k) for f in fl]):.4f})")
    else:
        for k, nm in (("Jtr", "train example"), ("Jp", "held-out probe")):
            ups = [max([np.log(M(f["right"], k) / M(f["left"], k)) for f in r["flips"]] + [0]) for r in rs]
            dns = [max([np.log(M(f["left"], k) / M(f["right"], k)) for f in r["flips"]] + [0]) for r in rs]
            print(f"   {nm}: largest upward jump of ln M per seed {ms(ups)} (seeds with one > 0.05: {sum(u > 0.05 for u in ups)}); largest downward {ms(dns)} (> 0.05: {sum(d > 0.05 for d in dns)})")
        if "-v" in sys.argv:
            for r in rs[:2]:
                print("     seed", r["seed"], "; ".join(f"c+={f['left']['c']:.4f} {f['pl']}>{f['pr']} J {f['left']['Jtr']:.2f}>{f['right']['Jtr']:.2f}" for f in r["flips"]))
