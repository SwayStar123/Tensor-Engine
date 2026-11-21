"""Tables for the refocused Q2 from out/q3_*.jsonl (markdown)."""
import json, glob
import numpy as np
rows = [json.loads(l) for f in sorted(glob.glob("out/q3_*.jsonl")) for l in open(f)]
LS = [4, 8, 16, 32, 64]


def sel(**kw):
    return [r for r in rows if all(r.get(k) == v for k, v in kw.items())]


def ms(v, p=2):
    v = np.array([x for x in v if x is not None], float)
    return "-" if len(v) == 0 else f"{np.mean(v):.{p}f} ± {np.std(v, ddof=1) if len(v) > 1 else 0:.{p}f}"


def lstar(rs):
    """Depth at which the seed-mean makeup is twice its L = 4 value (log-log interpolation; extrapolated from the last two depths if not reached)."""
    m = [np.mean([r["s"] for r in rs if r["L"] == L]) for L in LS]
    lx, ly = np.log(LS), np.log(np.array(m) / m[0])
    for i in range(1, len(LS)):
        if ly[i] >= np.log(2):
            return f"{np.exp(lx[i - 1] + (np.log(2) - ly[i - 1]) * (lx[i] - lx[i - 1]) / (ly[i] - ly[i - 1])):.0f}"
    sl = (ly[-1] - ly[-2]) / (lx[-1] - lx[-2])
    return f">64 (extrap {np.exp(lx[-1] + (np.log(2) - ly[-1]) / sl):.0f})" if sl > 0.02 else ">64 (no growth at 32->64)"


def slopes(rs, key):
    out = []
    for s in sorted({r["seed"] for r in rs}):
        v = [np.mean([r[key] for r in rs if r["seed"] == s and r["L"] == L]) for L in LS]
        out.append(np.polyfit(np.log(LS[1:]), np.log(v[1:]), 1)[0])
    return out


def half_table(tag, cfgs):
    print("| run | T | makeup s at L=4 | 8 | 16 | 32 | 64 | dln s/dln L (L>=8) | ||h_L+1||^2/||h_1||^2 at L=4, 64 | L* (makeup x2 vs L=4) | loss(probe) L=4, 64 | eff at 64 |")
    print("|---|---|---|---|---|---|---|---|---|---|---|---|")
    for name, kw in cfgs:
        for T in [0, 2, 5, 20]:
            rs = sel(tag=tag, T=T, **kw)
            if not rs or (T == 0 and name != cfgs[0][0]):
                continue
            c = [ms([r["s"] for r in rs if r["L"] == L]) for L in LS]
            r4, r64 = [r for r in rs if r["L"] == 4], [r for r in rs if r["L"] == 64]
            print(f"| {name} | {T} | " + " | ".join(c) + f" | {ms(slopes(rs, 's'))} | {ms([r['hgrow'] for r in r4])}, {ms([r['hgrow'] for r in r64])} | {lstar(rs)} | "
                  f"{ms([r['loss'] for r in r4])}, {ms([r['loss'] for r in r64])} | {ms([r['eff'] for r in r64]) if T == 20 else '-'} |")


base = [(f"{o} {k} B={B}", dict(opt=o, kind=k, B=B)) for o in ("sign", "adam") for k in ("lin", "he2") for B in (128, 1)]
print("## (i) rho = 0 end: c = L^-1/2, eta = 0.3 depth-free, n = 512, 3 seeds (T = 0 row = init)\n")
half_table("half", base)
print("\n### counterexample attempts at the rho = 0 end (sign unless stated, B = 128 unless stated)\n")
half_table("half_x", [(n, dict(cfg=n)) for n in ("rand", "rand B=1", "rand adam", "eta=3", "eta_out=1", "eta=0.03")])

print("\n## (ii) c = 1/L, eta = 0.3, n = 512, 3 seeds: J and the lower bounds J_w = <w, h_L+1 - h_1>^2 / (c^2 D) (w pooled-unit)\n")
print("| run | T | L | J | J/L | J_w/J: w=moved | read grad | loss grad | y x read grad | embed e1 | blocks with first-order loss change < 0 | realised/first-order | steps with loss up | eff |")
print("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
for tag, cfgs in (("one", base), ("one_x", [(n, dict(cfg=n)) for n in ("rand", "rand B=1", "eta=3", "eta_out=1")])):
    for name, kw in cfgs:
        for T in [2, 5, 20]:
            for L in [4, 64]:
                rs = sel(tag=tag, T=T, L=L, **kw)
                if not rs:
                    continue
                print(f"| {name} | {T} | {L} | {ms([r['J'] for r in rs])} | {ms([r['J'] / L for r in rs], 3)} | "
                      + " | ".join(ms([r["Jw_" + k] / r["J"] for r in rs]) for k in ("moved", "read", "lossgrad", "target", "embed"))
                      + f" | {ms([r['neg_frac'] for r in rs])} | {ms([r['actual'] / r['fo'] for r in rs])} | {ms([r['up_steps'] for r in rs], 1)}/{T} | {ms([r['eff'] for r in rs]) if T == 20 else '-'} |")
print("\n### does J_moved track J across runs? (all c = 1/L runs, T >= 2): correlation of log J_w with log J, and range of J_w/J\n")
for k in ("moved", "read", "lossgrad", "target"):
    rs = [r for r in rows if r["tag"] in ("one", "one_x") and r["T"] >= 2]
    a, b = np.log([r["J"] for r in rs]), np.log([max(r["Jw_" + k], 1e-12) for r in rs])
    q = np.exp(b - a)
    print(f"- w = {k}: corr(log J_w, log J) = {np.corrcoef(a, b)[0, 1]:.3f}; J_w/J quantiles 5/50/95% = {np.quantile(q, .05):.3f} / {np.quantile(q, .5):.3f} / {np.quantile(q, .95):.3f}; runs = {len(rs)}")
    rs = [r for r in rs if r["L"] == 64]
    q = np.array([r["Jw_" + k] / r["J"] for r in rs])
    print(f"  at L = 64 only: quantiles {np.quantile(q, .05):.3f} / {np.quantile(q, .5):.3f} / {np.quantile(q, .95):.3f}; runs = {len(rs)}")
