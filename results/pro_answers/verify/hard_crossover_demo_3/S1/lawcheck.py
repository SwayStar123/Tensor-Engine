"""Check (never input): the two-part law 1/P_in = (rho2/P_G + 1/P_N)/(1+rho2) against the demo-shape probe, block 0.
P_N := the probe's cotangent-weighted P_x (token form: sum p w / sum p^2 w)."""
import json, glob, math, numpy as np
D = "<scratch>/ref3/probe/results/pro_answers/verify/probe_demo_fans/out/"
rows = []
for f in sorted(glob.glob(D + "w*_s*.json")):
    r = json.load(open(f))
    tag = f.split("/")[-1][:-5]
    for t in r["full"]:
        for k in ("wq", "wk", "wv", "w1", "w3"):
            n = f"blocks.0.{'mlp' if k[1] in '13' else 'mixer'}.{k}"
            x = r["full"][t][n]
            rho, se, pg, px = x["rho2"], x["rho2_se"], x["P_G"], x["P_x"]
            if not (rho > 0 and math.isfinite(pg) and pg > 0):
                continue
            ipx = 1e-9 if not math.isfinite(px) else 1 / px
            pred = (1 + rho) / (rho / pg + ipx)
            lo = (1 + max(rho - 2 * se, 0)) / (max(rho - 2 * se, 0) / pg + ipx)
            hi = (1 + rho + 2 * se) / ((rho + 2 * se) / pg + ipx)
            rows.append((tag, int(t), k, rho, se, pg, px, x["P_x_unweighted"], pred, min(lo, hi), max(lo, hi), x["P_eff_in_pool"], x["P_eff_in_row"]))
print("run t read | rho2(se) P_G P_N P_xu | law [2se band in rho2] | measured pool, row | log2(pool/law)")
errs, inside = [], 0
for r in rows:
    e = math.log2(r[11] / r[8])
    errs.append(e)
    ok = r[9] * 0.999 <= r[11] <= r[10] * 1.001
    inside += ok
    print(f"{r[0]} {r[1]:2d} {r[2]} | {r[3]:8.2f}({r[4]:.2f}) {r[5]:6.1f} {r[6]:7.0f} {r[7]:5.0f} | {r[8]:7.1f} [{r[9]:.0f},{r[10]:.0f}] | {r[11]:7.1f} {r[12]:7.1f} | {e:+.2f} {'in' if ok else 'OUT'}")
errs = np.array(errs)
print(f"\ncells {len(errs)}; log2(measured pool / law): mean {errs.mean():+.3f} sd {errs.std():.3f} median {np.median(errs):+.3f}; |err|<0.25 oct: {(abs(errs)<.25).mean():.2f}; inside rho2 2-SE band: {inside}/{len(errs)}")
for name, sel in (("rho2>=10", [i for i, r in enumerate(rows) if r[3] >= 10]), ("rho2<10", [i for i, r in enumerate(rows) if r[3] < 10])):
    e = errs[sel]
    print(f"  {name}: n {len(e)} mean {e.mean():+.3f} sd {e.std():.3f}")
# noise-dominated ceiling and signal-dominated floor seen by the probe
tk = [r for r in rows if r[2] in ("wq", "wk", "wv")]
for t in sorted({r[1] for r in tk}):
    s = [r for r in tk if r[1] == t]
    print(f"t={t:2d} q/k/v: P_G median {np.median([r[5] for r in s]):.0f} [{min(r[5] for r in s):.0f},{max(r[5] for r in s):.0f}]  P_N median {np.median([r[6] for r in s]):.0f} [{min(r[6] for r in s):.0f},{max(r[6] for r in s):.0f}]  rho2 median {np.median([r[3] for r in s]):.1f} [{min(r[3] for r in s):.2f},{max(r[3] for r in s):.0f}]  P_in(pool) median {np.median([r[11] for r in s]):.0f} [{min(r[11] for r in s):.0f},{max(r[11] for r in s):.0f}]")
print("\nby width (q/k/v, all seeds): median [min,max]")
for w in ("w256", "w512", "w1024"):
    for t in (1, 8, 16):
        s = [r for r in tk if r[0].startswith(w + "_") and r[1] == t]
        if s:
            g = lambda i: f"{np.median([r[i] for r in s]):.0f} [{min(r[i] for r in s):.0f},{max(r[i] for r in s):.0f}]"
            n = int(w[1:])
            print(f"  {w} t={t:2d}: P_G {g(5)}  P_in(pool) {g(11)}  P_in(row) {g(12)}  sqrt(1+h/n) at median P_G {math.sqrt(1 + (math.pi/2*np.median([r[5] for r in s]) - 1)/n):.3f}, at median P_in(row) {math.sqrt(1 + (math.pi/2*np.median([r[12] for r in s]) - 1)/n):.3f}, at max P_in(row) {math.sqrt(1 + (math.pi/2*max(r[12] for r in s) - 1)/n):.3f}")
for k in ("wq", "wk", "wv", "w1"):
    for t in (0, 1, 2, 4, 8, 16, 32):
        s = [r for r in rows if r[2] == k and r[1] == t]
        if s:
            print(f"  {k} t={t:2d} (n runs {len(s)}): P_G median {np.median([r[5] for r in s]):.0f} [{min(r[5] for r in s):.0f},{max(r[5] for r in s):.0f}]  P_N median {np.median([r[6] for r in s]):.0f}  rho2 median {np.median([r[3] for r in s]):.1f}  P_in(row) median {np.median([r[12] for r in s]):.0f} [{min(r[12] for r in s):.0f},{max(r[12] for r in s):.0f}]")
