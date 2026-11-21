"""Tables for Q2 from out/q2_*.jsonl (markdown)."""
import json, glob
from collections import defaultdict
import numpy as np
rows = [json.loads(l) for f in sorted(glob.glob("out/q2_*.jsonl")) for l in open(f)]
LS = [8, 16, 32, 64]


def sel(**kw):
    return [r for r in rows if all(r.get(k) == v for k, v in kw.items())]


def ms(v, p=3):
    v = np.array(v, float)
    return "-" if len(v) == 0 else f"{np.mean(v):.{p}f} ± {np.std(v, ddof=1) if len(v) > 1 else 0:.{p}f}"


def slope(rs, key, pos=True):
    out = []
    for s in sorted({r["seed"] for r in rs}):
        xs = [(r["L"], key(r)) for r in rs if r["seed"] == s]
        if len(xs) == 4 and all(v > 0 for _, v in xs):
            out.append(np.polyfit(np.log([a for a, _ in xs]), np.log([b for _, b in xs]), 1)[0])
    return out


print("## (a) c = 1/L, eta = 0.3, n = 512: rho [mean ± sd over seeds] by L; slope = dln rho/dln L per seed\n")
print("| opt | B | teacher | T | rho L=8 | L=16 | L=32 | L=64 | slope rho | J/L at 64 | (Q-D)/L^2 at 8, 64 | slope (Q-D) | seeds |")
print("|---|---|---|---|---|---|---|---|---|---|---|---|---|")
for opt in ["sign", "adam", "null"]:
    for B in [128, 1]:
        for kind in ["lin", "he2"]:
            for T in [2, 5, 20]:
                rs = sel(tag="null" if opt == "null" else "main", opt=opt, B=B, kind=kind, T=T)
                if not rs:
                    continue
                cells = [ms([r["rho"] for r in rs if r["L"] == L], 4) for L in LS]
                od = lambda r: (r["Q"] - r["D"]) / r["L"] ** 2
                print(f"| {opt} | {B} | {kind} | {T} | " + " | ".join(cells) + f" | {ms(slope(rs, lambda r: r['rho']), 2)} | "
                      f"{ms([r['Q'] / r['D'] / 64 for r in rs if r['L'] == 64], 3)} | {ms([od(r) for r in rs if r['L'] == 8], 3)}, {ms([od(r) for r in rs if r['L'] == 64], 3)} | "
                      f"{ms(slope(rs, lambda r: r['Q'] - r['D']), 2)} | {len({r['seed'] for r in rs})} |")

print("\n## (a') same runs: split rho = r_xx + r_xa + r_aa, kappa (trained-part Gram ratio), f (trained energy share), efficiency, makeup at L = 64\n")
print("| opt | B | teacher | T | r_xx | r_xa | r_aa | r_xa/r_aa | kappa L=8 | kappa L=64 | f | eff W1 | eff W2 | makeup s |")
print("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
for opt in ["sign", "adam", "null"]:
    for B in [128, 1]:
        for kind in ["lin", "he2"]:
            for T in [2, 5, 20]:
                rs = sel(tag="null" if opt == "null" else "main", opt=opt, B=B, kind=kind, T=T, L=64)
                r8 = sel(tag="null" if opt == "null" else "main", opt=opt, B=B, kind=kind, T=T, L=8)
                if not rs:
                    continue
                e = [r for r in rs if r["T"] == r["Tmax"]]
                print(f"| {opt} | {B} | {kind} | {T} | " + " | ".join(ms([r[k] for r in rs], 4) for k in ("r_xx", "r_xa", "r_aa"))
                      + f" | {ms([r['r_xa'] / r['r_aa'] for r in rs], 2)} | {ms([r['kappa'] for r in r8])} | {ms([r['kappa'] for r in rs])} | {ms([r['f'] for r in rs])} | "
                      + (f"{ms([r['eff1'] for r in e], 2)} | {ms([r['eff2'] for r in e], 2)}" if e else "- | -") + f" | {ms([r['s'] for r in rs], 2)} |")

print("\n## (b) pair cosine of the trained parts a_l by lag/L (sign and adam, lin, B = 128, eta = 0.3), mean over seeds (sd)\n")
print("| opt | c0 | T | L | lag 1 | L/32 | L/8 | L/4 | L/2 | 3L/4 | L-1 |")
print("|---|---|---|---|---|---|---|---|---|---|---|")
for opt in ["sign", "adam"]:
    for c0 in [0.0625, 0.25, 1.0, 4.0]:
        for T in [2, 5, 20]:
            for L in [16, 32, 64]:
                rs = sel(tag="main" if c0 == 1.0 else "c0", opt=opt, B=128, kind="lin", T=T, L=L, c0=c0)
                if not rs:
                    continue
                keys = [f"{1 / L:.4f}"] + [f"{x:.4f}" for x in (1 / 32, 1 / 8, 1 / 4, 1 / 2, 3 / 4)] + [f"{(L - 1) / L:.4f}"]
                print(f"| {opt} | {c0} | {T} | {L} | " + " | ".join(f"{np.mean([r['lag'][k] for r in rs]):.2f} ({np.std([r['lag'][k] for r in rs], ddof=1):.2f})" for k in keys) + " |")

print("\n## (c) trained-part Gram ratio kappa and its components versus c0 (L = 64, lin, B = 128, eta = 0.3)\n")
print("| opt | T | c0 | rho | kappa | coh own | coh local | coh second | share own | share local | f | r_xa/r_aa | makeup s |")
print("|---|---|---|---|---|---|---|---|---|---|---|---|---|")
for opt in ["sign", "adam"]:
    for T in [2, 5, 20]:
        for c0 in [0.0625, 0.25, 1.0, 4.0]:
            rs = sel(tag="main" if c0 == 1.0 else "c0", opt=opt, B=128, kind="lin", T=T, L=64, c0=c0)
            if rs:
                print(f"| {opt} | {T} | {c0} | {ms([r['rho'] for r in rs], 4)} | " + " | ".join(ms([r[k] for r in rs]) for k in ("kappa", "coh_own", "coh_loc", "coh_sec", "share_own", "share_loc", "f"))
                      + f" | {ms([r['r_xa'] / r['r_aa'] for r in rs], 2)} | {ms([r['s'] for r in rs], 2)} |")

print("\n## (d) attempts to break the premise: c = 1/L, L = 32, n = 512 (3 seeds); efficiency = ||W(T)-W(0)||_F / sum_t ||step_t||_F, block mean\n")
print("| cfg | T | rho | kappa | f | r_xa | eff W1 | eff W2 | makeup s | loss(probe) | last agree |")
print("|---|---|---|---|---|---|---|---|---|---|---|")
base = dict(B=128, kind="lin", opt="sign", eta_out=0.05)
for i in sorted({r["cfg"] for r in rows if r["tag"] == "break"}):
    for T in [5, 20]:
        rs = sel(tag="break", cfg=i, T=T)
        r0 = rs[0]
        name = f"eta={r0['eta']} " + " ".join(f"{k}={r0[k]}" for k in base if r0[k] != base[k])
        e = [r for r in rs if r["T"] == r["Tmax"]]
        print(f"| {name} | {T} | {ms([r['rho'] for r in rs], 4)} | {ms([r['kappa'] for r in rs])} | {ms([r['f'] for r in rs])} | {ms([r['r_xa'] for r in rs], 4)} | "
              + (f"{ms([r['eff1'] for r in e], 2)} | {ms([r['eff2'] for r in e], 2)}" if e else "- | -")
              + f" | {ms([r['s'] for r in rs], 2)} | {ms([r['loss'] for r in rs], 2)} | {ms([r['agree'][T - 2] for r in rs], 2)} |")
for T in [5, 20]:
    rs = sel(tag="main", opt="sign", B=128, kind="lin", T=T, L=32)
    print(f"| reference eta=0.3 | {T} | {ms([r['rho'] for r in rs], 4)} | {ms([r['kappa'] for r in rs])} | {ms([r['f'] for r in rs])} | {ms([r['r_xa'] for r in rs], 4)} | - | - | {ms([r['s'] for r in rs], 2)} | {ms([r['loss'] for r in rs], 2)} | {ms([r['agree'][T - 2] for r in rs], 2)} |")
    rs = sel(tag="null", T=T, L=32)
    print(f"| null (random signs) eta=0.3 | {T} | {ms([r['rho'] for r in rs], 4)} | {ms([r['kappa'] for r in rs])} | {ms([r['f'] for r in rs])} | {ms([r['r_xa'] for r in rs], 4)} | - | - | {ms([r['s'] for r in rs], 2)} | - | - |")

print("\n## (e) init/trained cross term relative to trained/trained, r_xa / r_aa (sign, lin, B = 128, n = 512, 3 seeds); [r_xa, r_aa at L = 64]\n")
print("| law | T | L=8 | L=16 | L=32 | L=64 | r_xa at 64 | r_aa at 64 |")
print("|---|---|---|---|---|---|---|---|")
for name, tag in [("c = 1/L, eta = 0.3", "main"), ("c = L^-1/2, eta = 0.3", "xhalf"), ("c = eta = L^-1/2 (round 1)", "xhalf_r1")]:
    for T in [2, 5]:
        cells = []
        for L in LS:
            rs = sel(tag=tag, opt="sign", B=128, kind="lin", T=T, L=L)
            cells.append(ms([r["r_xa"] / r["r_aa"] for r in rs], 2))
        rs = sel(tag=tag, opt="sign", B=128, kind="lin", T=T, L=64)
        print(f"| {name} | {T} | " + " | ".join(cells) + f" | {ms([r['r_xa'] for r in rs], 4)} | {ms([r['r_aa'] for r in rs], 4)} |")
