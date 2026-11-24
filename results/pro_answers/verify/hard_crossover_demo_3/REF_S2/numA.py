"""w for block-0 q/k/v (class Q0) at the CPU shape (width 64) from NUM's A.jsonl + round-2 shared curve C.jsonl."""
import json, numpy as np
SP = "<scratch>"
for key in ("ema_val_loss", "raw_val_loss"):
    C = {}
    for r in map(json.loads, open(f"{SP}/work2/NUM2/C/C.jsonl")):
        if r["width"] == 64: C[(r["seed"], r["log2_lr"])] = r[key]
    Q = {}
    for r in map(json.loads, open(f"{SP}/work3/NUM/A.jsonl")):
        if r["cls"] == "Q0": Q[(r["seed"], r["e"], r["a"])] = r[key]
    print(f"== {key}")
    # residual noise of each seed's 7-point shared curve about a quadratic and about a cubic
    for deg in (2, 3):
        res = []; dof = 0
        for s in (1, 2, 3):
            x = np.array(sorted(v for (ss, v) in C if ss == s)); y = np.array([C[(s, v)] for v in x])
            co = np.polyfit(x, y, deg); res += list(y - np.polyval(co, x)); dof = dof + len(x) - deg - 1 if s > 1 else len(x) - deg - 1
        print(f"   per-point residual sd about degree-{deg} fit: {np.sqrt(np.sum(np.square(res)) / dof):.4f} nats ({dof} dof)")
    seeds = [s for s in (1, 2, 3) if all((s, e, a) in Q for e in (0.5, -0.5) for a in (0.5, -0.5))]
    r_ = {s: Q[(s, .5, .5)] - Q[(s, .5, -.5)] - Q[(s, -.5, .5)] + Q[(s, -.5, -.5)] for s in seeds}   # 4ab = 1
    c_ = {s: (C[(s, -7.5)] + C[(s, -8.5)] - 2 * C[(s, -8.0)]) / 0.25 for s in (1, 2, 3)}
    print("   complete seeds", seeds, "| r per seed", {s: round(v, 4) for s, v in r_.items()}, "| c per seed", {s: round(v, 4) for s, v in c_.items()})
    rv = np.array(list(r_.values())); cv = np.array([c_[s] for s in seeds]); call = np.array(list(c_.values()))
    print(f"   mean r {rv.mean():+.4f} (SE {rv.std(ddof=1)/np.sqrt(len(rv)):.4f}); mean c (paired seeds) {cv.mean():.4f} (SE {cv.std(ddof=1)/np.sqrt(len(cv)):.4f}); c all 3 seeds {call.mean():.4f} (SE {call.std(ddof=1)/np.sqrt(3):.4f})")
    w = rv.mean() / cv.mean()
    # delta-method SE of the ratio of paired means (n=2: crude)
    cov = np.cov(rv, cv)
    sew = np.sqrt(cov[0, 0] / cv.mean() ** 2 + rv.mean() ** 2 * cov[1, 1] / cv.mean() ** 4 - 2 * rv.mean() * cov[0, 1] / cv.mean() ** 3) / np.sqrt(len(rv))
    print(f"   w_Q0 = mean r / mean c = {w:+.3f} (delta-method SE {sew:.3f}, n={len(rv)}); with c from all 3 seeds: {rv.mean()/call.mean():+.3f}; per-seed ratios {[round(a/b,3) for a,b in zip(rv,cv)]}")
