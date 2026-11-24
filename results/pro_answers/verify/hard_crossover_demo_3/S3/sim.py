"""Power of the candidate width-transfer tests under one explicit noise model (numpy, seeded, >= 2000 replications).

Units: lr in octaves, grid step h = 1/2, loss in units of kappa*h^2 (kappa = 1'H1 = 4 per octave^2: the registered
cubic law's scale).  r = sigma/(kappa h^2) is the per-run noise (iid over runs within a seed, after the seed offset),
nu the per-seed, per-width jitter of the optimum (octaves; the init realisation, not reduced by batch size).
Widths x = 0..3 doublings above the proxy.  Model M: L_k(l) = 1/2 (l - l*_k)' H (l - l*_k), l = per-class log2 lr,
l*_k = l*_0 - delta x_k - phi_k (delta: the engine's lr exponent too high by delta; phi: finite-size shift).
"""
import json, math, sys
import numpy as np
from scipy import stats

H = 0.5
KAPPA = 4.0
X = np.arange(4.0)
A = (X - X.mean()) / ((X - X.mean()) ** 2).sum()          # OLS slope weights (-.3, -.1, .1, .3)
TAU = H / (2 * 3)
LOOKS = (8, 16, 24, 40)
SHARE = (1 / 20, 3 / 20, 6 / 20, 10 / 20)
ALPHA = 0.05
REPS = 4000
OUT = open(sys.argv[1], "w") if len(sys.argv) > 1 else None


def emit(**row):
    if OUT:
        OUT.write(json.dumps(row) + "\n")
        OUT.flush()


def tcrit(n, alpha):
    return stats.t.isf(alpha, n - 1)


def base_runs(rng, reps, n, r, nu, mstar, offsets, centre):
    """Losses reps x seeds x widths x points on the grid centre + offsets; optimum mstar[k] + jitter."""
    xi = nu * rng.standard_normal((reps, n, len(mstar), 1))
    u = centre[:, None, None, None] + offsets - (np.asarray(mstar)[None, None, :, None] + xi)
    return 0.5 * KAPPA * u**2 + r * rng.standard_normal((reps, n, len(mstar), len(offsets)))


def vertices(y, offsets):
    """Seed-mean quadratic fit per width: (vertex offset from the grid centre: reps x widths, per-seed linearised
    scores: reps x seeds x widths)."""
    P = np.linalg.pinv(np.stack([np.ones_like(offsets), offsets, offsets**2], 1))     # 3 x J
    beta = y @ P.T                                                                    # reps, seeds, widths, 3
    b, a = beta[..., 1], beta[..., 2]
    bm, am = b.mean(1, keepdims=True), a.mean(1, keepdims=True)
    v = -bm / (2 * am)
    score = -(b - bm) / (2 * am) + bm * (a - am) / (2 * am**2)
    return v[:, 0], score, am[:, 0]


def tost(est, score, margin, alpha):
    n = score.shape[1]
    se = score.std(1, ddof=1) / math.sqrt(n)
    t = tcrit(n, alpha)
    return (est - t * se > -margin) & (est + t * se < margin), se


def gate(rng, reps, n, r, nu, mstar, offsets, alpha=ALPHA, quant=True):
    """The current gate, idealised: TOST of the OLS slope of the seed-mean vertices within +-TAU."""
    centre = rng.uniform(-H / 2, H / 2, reps) if quant else np.zeros(reps)
    v, score, _ = vertices(base_runs(rng, reps, n, r, nu, mstar, offsets, centre), offsets)
    passed, se = tost(v @ A, score @ A, TAU, alpha)
    return passed, (v + centre[:, None]) @ A, se


def gate_closed(n, r, nu, theta, s2, alpha=ALPHA, offsets=None):
    """Normal-theory pass probability: vertex sd per seed sqrt(r^2 h^4/(h^2 s2) + nu^2), slope se sqrt(sum A^2) x it.
    With ``offsets``: the refined form, adding the curvature estimate's noise (vertex v = -b/2a: dv = -db/2a - v da/a,
    v_k = theta x_k - q the optimum's offset from the grid centre) and averaging over the quantisation q ~ U(-h/2, h/2)."""
    t = tcrit(n, alpha)
    if offsets is None:
        se = math.sqrt((A**2).sum() * (r**2 * H**4 / (H**2 * s2) + nu**2) / n)
        return max(0.0, stats.norm.cdf((TAU - theta) / se - t) - stats.norm.cdf((-TAU - theta) / se + t)), se
    P = np.linalg.pinv(np.stack([np.ones_like(offsets), offsets, offsets**2], 1))
    vb, va, a = r**2 * (P[1] @ P[1]), r**2 * (P[2] @ P[2]), KAPPA / 2
    q = (np.arange(200) + 0.5) / 200 * H - H / 2
    v = theta * X[None, :] - q[:, None]
    se = np.sqrt((A**2 * (vb / (4 * a**2) + v**2 * va / a**2 + nu**2)).sum(1) / n)
    p = np.clip(stats.norm.cdf((TAU - theta) / se - t) - stats.norm.cdf((-TAU - theta) / se + t), 0, None)
    return float(p.mean()), float(se.mean())


O7, O3 = H * np.arange(-3, 4), H * np.arange(-1, 2)
S2 = {7: 28.0, 3: 2.0}


def table_gate(rng):
    print("\n## G0  current gate (idealised TOST of the OLS slope, level 0.05 a side, fixed n): P(pass) [closed form; refined closed form]")
    print("theta = true drift of the base-lr optimum (octaves/doubling) = -sum_c w_c delta_c + finite-size drift")
    thetas = (0.0, 0.02, 0.04, 0.0625, TAU, 0.10, 0.125, 0.25)
    for pts, off in ((7, O7), (3, O3)):
        for r, nu in ((0.03, 0.0), (0.1, 0.0), (0.3, 0.0), (0.6, 0.0), (0.3, 0.1)):
            for n in (8, 40):
                cells = []
                for th in thetas:
                    p, est, se = gate(rng, REPS, n, r, nu, -th * X, off)
                    c, sec = gate_closed(n, r, nu, -th, S2[pts])
                    c2, _ = gate_closed(n, r, nu, -th, S2[pts], offsets=off)
                    cells.append(f"{p.mean():.3f}[{c:.3f};{c2:.3f}]")
                    emit(test="G0", points=pts, r=r, nu=nu, n=n, theta=th, power=float(p.mean()), closed=c, closed_refined=c2,
                         se_sim=float(se.mean()), se_closed=sec, slope_sd=float(est.std()))
                print(f"{pts}-pt block r={r} nu={nu} n={n}: " + "  ".join(f"th={th:.3f}:{c}" for th, c in zip(thetas, cells)))


def table_planted(rng):
    print("\n## G1  planted exponent +-1/4 on a class of weight w: one-sided paired test that each planted arm's slope")
    print("differs from the engine's in the predicted direction (both, IUT, 0.05 each). P(both shown) [closed form]")
    d = 0.25
    for pts, off in ((7, O7), (3, O3)):
        for r in (0.03, 0.1, 0.3, 0.6):
            for n in (3, 8, 16, 40):
                cells = []
                for w in (0.05, 0.1, 0.2, 0.3, 0.5, 0.7, 1.0):
                    centre = rng.uniform(-H / 2, H / 2, REPS)
                    xi_free = 0.0     # the planted arms share init and data order with the engine: jitter cancels
                    v0, s0, _ = vertices(base_runs(rng, REPS, n, r, xi_free, 0 * X, off, centre), off)
                    ok = np.ones(REPS, bool)
                    for sign in (1, -1):
                        vp, sp_, _ = vertices(base_runs(rng, REPS, n, r, xi_free, -sign * w * d * X, off, centre), off)
                        diff, sc = sign * (v0 - vp) @ A, sign * (s0 - sp_) @ A
                        ok &= diff / (sc.std(1, ddof=1) / math.sqrt(n)) > tcrit(n, ALPHA)
                    se = math.sqrt(2 * (A**2).sum() * r**2 * H**2 / S2[pts] / n)
                    one = stats.norm.cdf(w * d / se - tcrit(n, ALPHA))
                    closed = max(0.0, 2 * one - 1) if one < 1 else 1.0     # Bonferroni lower bound on both
                    cells.append(f"{ok.mean():.3f}[>={closed:.3f}]")
                    emit(test="G1", points=pts, r=r, n=n, w=w, power=float(ok.mean()), closed_lower=closed)
                print(f"{pts}-pt r={r} n={n}: " + "  ".join(f"w={w}:{c}" for w, c in zip((0.05, 0.1, 0.2, 0.3, 0.5, 0.7, 1.0), cells)))


def scan(rng, reps, n, r, nu, kc, delta, a, o=0.0, phi=None):
    """Class scan: at each width the class's lr times 2^(+-a) and the centre, at the transferred base lr.
    Per seed: b = OLS slope over widths of g = (L+ - L-)/(2a); kbar = mean over widths of (L+ + L- - 2 L0)/a^2."""
    phi = np.zeros(4) if phi is None else phi
    cstar = o - delta * X - phi                                           # the class's optimal log2 multiplier
    xi = nu * rng.standard_normal((reps, n, 4))
    L = [0.5 * kc * (c - cstar - xi) ** 2 + r * rng.standard_normal((reps, n, 4)) for c in (-a, 0.0, a)]
    g = (L[2] - L[0]) / (2 * a)
    k2 = (L[2] + L[0] - 2 * L[1]) / a**2
    return g @ A, k2.mean(2)


def scan_tests(b, kbar, margin, alpha):
    n = b.shape[1]
    t = tcrit(n, alpha)

    def lo(v):
        return v.mean(1) - t * v.std(1, ddof=1) / math.sqrt(n)

    def hi(v):
        return v.mean(1) + t * v.std(1, ddof=1) / math.sqrt(n)

    t2 = tcrit(n, alpha / 2)
    trend = np.abs(b.mean(1)) / (b.std(1, ddof=1) / math.sqrt(n)) > t2     # two-sided: a width trend is shown
    equiv = (hi(b - margin * kbar) < 0) & (lo(b + margin * kbar) > 0)      # Fieller TOST: |delta| < margin shown
    return trend, equiv, b.mean(1) / kbar.mean(1)


def scan_closed(n, r, nu, kc, delta, a, margin, alpha):
    sb = math.sqrt((A**2).sum() * (r**2 / (2 * a**2) + kc**2 * nu**2))
    nc = kc * delta * math.sqrt(n) / sb
    trend = stats.nct.sf(tcrit(n, alpha / 2), n - 1, nc) + stats.nct.cdf(-tcrit(n, alpha / 2), n - 1, nc)
    if not math.isfinite(trend):
        trend = float(stats.norm.sf(tcrit(n, alpha / 2) - nc))
    su = math.sqrt(sb**2 + margin**2 * (6 * r**2 / a**4) / 4)            # sd of b -+ margin*kbar (b, kbar uncorrelated)
    t = tcrit(n, alpha)
    equiv = max(0.0, stats.norm.cdf(kc * (margin - delta) * math.sqrt(n) / su - t)
                - stats.norm.cdf(kc * (-margin - delta) * math.sqrt(n) / su + t))
    return trend, equiv, sb / kc / math.sqrt(n)


def table_scan(rng):
    print("\n## G2  class scan (class curvature kappa_c = w_c kappa under a diagonal H): delta_hat = slope(g)/kbar.")
    print("trend = two-sided t on slope(g) at 0.05; equiv = Fieller TOST |delta_c| < tau = 1/12 at 0.05 a side. sim[closed]")
    for a in (1.0, 0.5):
        for r, nu in ((0.03, 0.0), (0.1, 0.0), (0.3, 0.0), (0.6, 0.0), (0.3, 0.1)):
            for n in (3, 8, 16):
                for w in (0.02, 0.05, 0.1, 0.2, 0.5, 1.0):
                    kc = KAPPA * w
                    cells = []
                    for delta in (0.0, TAU, 0.25):
                        b, kbar = scan(rng, REPS, n, r, nu, kc, delta, a)
                        trend, equiv, est = scan_tests(b, kbar, TAU, ALPHA)
                        ct, ce, se = scan_closed(n, r, nu, kc, delta, a, TAU, ALPHA)
                        ok = kbar.mean(1) > 0
                        cells.append(f"d={delta:.3f}: trend {trend.mean():.3f}[{ct:.3f}] equiv {equiv.mean():.3f}[{ce:.3f}] "
                                     f"est {np.median(est):+.3f} sd {est[ok].std() if ok.mean() > .99 else float('nan'):.3f}[{se:.3f}]")
                        emit(test="G2", a=a, r=r, nu=nu, n=n, w=w, delta=delta, trend=float(trend.mean()), trend_closed=ct,
                             equiv=float(equiv.mean()), equiv_closed=ce, est_median=float(np.median(est)), se_closed=se)
                    print(f"a={a} r={r} nu={nu} n={n} w={w}: " + " | ".join(cells))


def table_regret(rng):
    print("\n## G3  regret at the transferred lr, one width, 7-point block, true offset u (octaves): R = kappa u^2/2,")
    print("in units of Delta = kappa h^2/8 (so R/Delta = (2u/h)^2). Estimators: grid = mean(L(m0)) - min_j mean(L_j);")
    print("par = b^2/(4a) of the seed-mean quadratic; parc = par - se(b)^2/(4a); xfit = half A picks, half B evaluates.")
    delta_unit = KAPPA * H**2 / 8
    for r in (0.03, 0.1, 0.3, 0.6):
        for n in (8, 16, 40):
            for u in (0.0, 0.125, 0.25, 0.5):
                y = base_runs(rng, REPS, n, r, 0.0, [u], O7, np.zeros(REPS))[:, :, 0, :]
                true = 0.5 * KAPPA * u**2 / delta_unit
                m = y.mean(1)
                grid = (m[:, 3] - m.min(1)) / delta_unit
                P = np.linalg.pinv(np.stack([np.ones(7), O7, O7**2], 1))
                beta = y @ P.T
                bm, am = beta[..., 1].mean(1), beta[..., 2].mean(1)
                par = bm**2 / (4 * am) / delta_unit
                parc = par - (beta[..., 1].var(1, ddof=1) / n) / (4 * am) / delta_unit
                half = n // 2
                pick = y[:, :half].mean(1).argmin(1)
                mb = y[:, half:].mean(1)
                xfit = (mb[:, 3] - mb[np.arange(REPS), pick]) / delta_unit
                closed_bias = (r**2 * H**4 / (n * H**2 * 28)) * KAPPA / 2 / delta_unit     # sigma^2/(2 kappa n sum u^2)... in units
                closed_bias = (r * KAPPA * H**2) ** 2 / (2 * KAPPA * n * H**2 * 28) / delta_unit
                row = {k: (float(v.mean()), float(v.std())) for k, v in (("grid", grid), ("par", par), ("parc", parc), ("xfit", xfit))}
                emit(test="G3", r=r, n=n, u=u, true=true, closed_par_bias=closed_bias, **{k: v for k, v in row.items()})
                print(f"r={r} n={n} u={u}: true {true:.3f} | " + " ".join(f"{k} {v[0]:+.4f}±{v[1]:.4f}" for k, v in row.items())
                      + f" | par bias closed {closed_bias:.5f}")
    print("\nG3 test: 'regret <= Delta at width k' == |m*_k - m*_0| <= h/2 [quadratic model]: TOST of the vertex difference.")
    print("P(pass) at the largest width against the offset u_3 = 3*theta; sim[closed]")
    for pts, off in ((7, O7), (3, O3)):
        for r in (0.03, 0.1, 0.3, 0.6):
            for n in (8, 40):
                cells = []
                for th in (0.0, 0.04, 0.0625, TAU, 0.125):
                    y = base_runs(rng, REPS, n, r, 0.0, -th * X, off, np.zeros(REPS))
                    v, score, _ = vertices(y, off)
                    passed, _ = tost(v[:, 3] - v[:, 0], score[:, :, 3] - score[:, :, 0], H / 2, ALPHA)
                    se = math.sqrt(2 * r**2 * H**2 / S2[pts] / n)
                    t = tcrit(n, ALPHA)
                    c = max(0.0, stats.norm.cdf((H / 2 - 3 * th) / se - t) - stats.norm.cdf((-H / 2 - 3 * th) / se + t))
                    cells.append(f"th={th:.3f}:{passed.mean():.3f}[{c:.3f}]")
                    emit(test="G3test", points=pts, r=r, n=n, theta=th, power=float(passed.mean()), closed=c)
                print(f"{pts}-pt r={r} n={n}: " + "  ".join(cells))


def table_decay():
    print("\n## G4  separating a constant drift theta from a decaying finite-size term A*2^-x (drift halving per doubling)")
    print("offsets u_k = c + theta x_k + A 2^-x_k + noise sd s per width: se(theta)/s, and the ratio to the slope-only fit")
    for name, x in (("x=0..3 (demo grid, if n > V there)", np.arange(4.0)), ("x=0..4", np.arange(5.0)), ("x=0..5", np.arange(6.0)),
                    ("x=0..7", np.arange(8.0)), ("x=-2..3 (64..2048)", np.arange(-2.0, 4)), ("x=-3..3 (32..2048)", np.arange(-3.0, 4))):
        full = np.stack([np.ones_like(x), x, 2.0**-x], 1)
        plain = full[:, :2]
        se_full = math.sqrt(np.linalg.inv(full.T @ full)[1, 1])
        se_plain = math.sqrt(np.linalg.inv(plain.T @ plain)[1, 1])
        bias = np.linalg.lstsq(plain, 2.0**-x, rcond=None)[0][1]            # plain slope's bias per unit A
        emit(test="G4", grid=name, se_full=se_full, se_plain=se_plain, bias_per_A=float(bias))
        print(f"{name}: se(theta) with the decay term {se_full:.3f} s, slope only {se_plain:.3f} s, inflation "
              f"{se_full / se_plain:.1f}x; a decaying term of amplitude A biases the plain slope by {bias:+.3f} A")


def table_looks(rng):
    print("\n## G5  the looks 8/16/24/40 at shares 1/3/6/10 twentieths of 0.05 (stop at the first pass): P(pass), mean seeds")
    print("P1 = offset TOST at every width k>0 (|m*_k - m*_0| < h/2, IUT); P2 = class-scan Fieller TOST |delta_c| < tau = 1/12, looks 8/16")
    for r in (0.1, 0.3, 0.6):
        for th in (0.0, 0.04, 0.0625, TAU, 0.10):
            y = base_runs(rng, REPS, 40, r, 0.0, -th * X, O3, np.zeros(REPS))
            done, seeds = np.zeros(REPS, bool), np.full(REPS, 40)
            for n, share in zip(LOOKS, SHARE):
                v, score, _ = vertices(y[:, :n], O3)
                ok = np.ones(REPS, bool)
                for k in (1, 2, 3):
                    ok &= tost(v[:, k] - v[:, 0], score[:, :, k] - score[:, :, 0], H / 2, ALPHA * share)[0]
                seeds = np.where(~done & ok, n, seeds)
                done |= ok
            emit(test="G5P1", r=r, theta=th, power=float(done.mean()), seeds=float(seeds.mean()))
            print(f"P1 3-pt r={r} theta={th:.3f}: pass {done.mean():.3f}, mean seeds {seeds.mean():.1f}")
    for r in (0.1, 0.3, 0.6):
        for w in (0.05, 0.1, 0.2, 0.5):
            for delta in (0.0, TAU, 0.25):
                b, kbar = scan(rng, REPS, 16, r, 0.0, KAPPA * w, delta, 1.0)
                e8 = scan_tests(b[:, :8], kbar[:, :8], TAU, ALPHA / 4)[1]
                tr16, e16, _ = scan_tests(b, kbar, TAU, ALPHA * 3 / 4)
                emit(test="G5P2", r=r, w=w, delta=delta, equiv=float((e8 | e16).mean()), trend16=float(tr16.mean()))
                print(f"P2 a=1 r={r} w={w} delta={delta:.3f}: equivalence shown {(e8 | e16).mean():.3f} (mean seeds "
                      f"{np.where(e8, 8, 16).mean():.1f}); trend shown at 16 seeds {tr16.mean():.3f}")


def table_cancel(rng):
    print("\n## G6  what each statistic reads when errors cancel or hide (n = 16, r = 0.1, 3-pt gate block, scan a = 1)")
    cases = {
        "rules right, no finite-size": dict(w=(0.3, 0.6, 0.1), d=(0, 0, 0), phi=(0, 0, 0)),
        "hidden +1/4, w_H = 0.6": dict(w=(0.3, 0.6, 0.1), d=(0, 0.25, 0), phi=(0, 0, 0)),
        "hidden +1/4, w_H = 0.2": dict(w=(0.7, 0.2, 0.1), d=(0, 0.25, 0), phi=(0, 0, 0)),
        "cancelling: emb -1/4 (w .3), hidden +1/8 (w .6)": dict(w=(0.3, 0.6, 0.1), d=(-0.25, 0.125, 0), phi=(0, 0, 0)),
        "rules right, finite-size shift of the emb class optimum +0.33/doubling (w .3)": dict(w=(0.3, 0.6, 0.1), d=(0, 0, 0), phi=(-0.33, 0, 0)),
        "head +1/4, w_O = 0.1": dict(w=(0.3, 0.6, 0.1), d=(0, 0, 0.25), phi=(0, 0, 0)),
    }
    n, r = 16, 0.1
    for name, c in cases.items():
        w, d, phi = (np.array(c[k], float) for k in ("w", "d", "phi"))
        theta = -(w * (d + phi)).sum()         # phi as a per-doubling shift of the class optimum, same sign convention
        gp, est, _ = gate(rng, REPS, n, r, 0.0, theta * X, O3)
        cells = []
        for i, cls in enumerate(("emb", "hidden", "head")):
            b, kbar = scan(rng, REPS, n, r, 0.0, KAPPA * w[i], d[i] + phi[i], 1.0)
            trend, equiv, e = scan_tests(b, kbar, TAU, ALPHA)
            cells.append(f"{cls}: est {np.median(e):+.3f} trend {trend.mean():.2f} equiv {equiv.mean():.2f}")
        emit(test="G6", case=name, theta=float(theta), gate=float(gp.mean()))
        print(f"{name}: base drift {theta:+.3f}, gate pass {gp.mean():.3f} | " + " | ".join(cells))


def table_identities(rng):
    print("\n## G7  exact identities of model M, checked on noise-free losses (random PSD H, 3 classes)")
    worst = dict(drift=0.0, cond=0.0, joint=0.0, planted=0.0)
    for _ in range(200):
        B = rng.standard_normal((3, 3))
        Hm = B @ B.T + 0.1 * np.eye(3)
        delta, o = rng.uniform(-0.5, 0.5, 3), rng.uniform(-1, 1, 3)
        one = np.ones(3)
        lstar = lambda x: o - delta * x
        loss = lambda l, x: 0.5 * (l - lstar(x)) @ Hm @ (l - lstar(x))
        mstar = lambda x: one @ Hm @ lstar(x) / (one @ Hm @ one)
        w = Hm @ one / (one @ Hm @ one)
        worst["drift"] = max(worst["drift"], abs((mstar(1.0) - mstar(0.0)) + w @ delta))
        m0, a = mstar(0.0), 1.0
        g = lambda x: np.array([(loss(m0 + a * e, x) - loss(m0 - a * e, x)) / (2 * a) for e in np.eye(3)])
        slope = np.array([g(x) for x in X]).T @ A
        worst["cond"] = max(worst["cond"], np.abs(slope / np.diag(Hm) - (Hm @ delta) / np.diag(Hm)).max())
        worst["joint"] = max(worst["joint"], np.abs(np.linalg.solve(Hm, slope) - delta).max())
        S, d, x = np.array([0.0, 1.0, 0.0]), 0.25, 3.0
        Dp, Dm = loss(m0 + d * x * S, x) - loss(m0 * one, x), loss(m0 - d * x * S, x) - loss(m0 * one, x)
        worst["planted"] = max(worst["planted"], abs(Dp + Dm - (d * x) ** 2 * Hm[1, 1]), abs(Dp - Dm - 2 * d * x * g(x)[1]))
    print("max abs error over 200 random (H, delta, o):", {k: float(f"{v:.2e}") for k, v in worst.items()})
    Hc = np.array([[1.0, -2.0], [-2.0, 5.0]])
    wc = Hc @ np.ones(2) / Hc.sum()
    print("counterexample to 'the base drift lies in [-max delta, -min delta]': H = [[1,-2],[-2,5]] (PSD, det 1), weights",
          wc.tolist(), "-> delta = (1/4, 0) drifts", float(-wc @ [0.25, 0]), "; delta = (0, 1/4) drifts", float(-wc @ [0, 0.25]))
    print("blind direction: delta = (3/4, 1/4) has base drift", float(-wc @ [0.75, 0.25]), "and full regret at x = 3:",
          float(0.5 * 9 * np.array([0.75, 0.25]) @ Hc @ np.array([0.75, 0.25])), "(kappa = 1'H1 =", float(Hc.sum()), ")")
    emit(test="G7", **worst)


def table_mdw():
    print("\n## G8  class scan: least class weight w_c with power 0.8 (two-sided trend at 0.05, delta = 1/4) and 0.9")
    print("(Fieller TOST |delta| < tau = 1/12 at delta = 0), closed forms; se(delta_hat) = sqrt(0.1) r h^2/(a w sqrt n)")
    for a in (0.5, 1.0, 2.0):
        for r in (0.03, 0.1, 0.3, 0.6):
            cells = []
            for n in (3, 8, 16, 24):
                ws = np.geomspace(1e-3, 1, 400)
                tr = [scan_closed(n, r, 0.0, KAPPA * w, 0.25, a, TAU, ALPHA)[0] for w in ws]
                eq = [scan_closed(n, r, 0.0, KAPPA * w, 0.0, a, TAU, ALPHA)[1] for w in ws]
                wt = next((w for w, p in zip(ws, tr) if p >= 0.8), float("nan"))
                we = next((w for w, p in zip(ws, eq) if p >= 0.9), float("nan"))
                cells.append(f"n={n}: {wt:.3f} / {we:.3f}")
                emit(test="G8", a=a, r=r, n=n, w_trend=wt, w_equiv=we)
            print(f"a={a} r={r}: " + "   ".join(cells))


if __name__ == "__main__":
    rng = np.random.default_rng(20261124)
    table_gate(rng)
    table_planted(rng)
    table_scan(rng)
    table_regret(rng)
    table_decay()
    table_looks(rng)
    table_cancel(rng)
    table_identities(rng)
    table_mdw()
