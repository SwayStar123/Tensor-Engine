"""F200-T32: numpy checks of four MoE routing premises (route margin, boundary avoidance, two-scale selection,
balanced exposure), each with a negative control. Run: python fleet/T32/check_routing_premises.py"""
import math

import numpy as np

RNG = np.random.default_rng(0)
FAILED = []


def check(name, ok, detail):
    print(f"{'PASS' if ok else 'FAIL'}  {name}: {detail}")
    if not ok:
        FAILED.append(name)


def cutoff_gap(scores, k):
    """s_(k) - s_(k+1) per row: the top-k selection margin."""
    part = np.partition(scores, scores.shape[1] - k - 1, axis=1)
    return part[:, scores.shape[1] - k:].min(axis=1) - part[:, :scores.shape[1] - k].max(axis=1)


def topk_sets(scores, k):
    return np.sort(np.argpartition(-scores, k - 1, axis=1)[:, :k], axis=1)


def gap_density_at_zero(n, k):
    """f_G(0) for n iid N(0,1) scores: n!/((k-1)!(n-k-1)!) * int F^(n-k-1) (1-F)^(k-1) f^2."""
    x = np.linspace(-10, 10, 400001)
    f = np.exp(-x * x / 2) / math.sqrt(2 * math.pi)
    F = np.array([0.5 * math.erfc(-t / math.sqrt(2)) for t in x[::100]])
    F = np.interp(x, x[::100], F)
    c = math.factorial(n) / (math.factorial(k - 1) * math.factorial(n - k - 1))
    return c * np.sum(F ** (n - k - 1) * (1 - F) ** (k - 1) * f * f) * (x[1] - x[0])


def slope(rs, ps):
    return np.polyfit(np.log(rs), np.log(ps), 1)[0]


# ---- T1 route margin: iid bounded-density scores give P(G <= r) = f_G(0) r + O(r^2) <= N r sup f (beta = 1) ----
def margin():
    for n, k in ((8, 2), (16, 4), (64, 8)):
        s = RNG.standard_normal((2_000_000, n))
        g = cutoff_gap(s, k)
        f0 = gap_density_at_zero(n, k)
        rs = np.array([0.005, 0.015, 0.05]) / f0             # the linear window is r << 1 / f_G(0)
        ps = np.array([(g <= r).mean() for r in rs])
        ratio = ps[0] / (f0 * rs[0])
        bound = n * rs / math.sqrt(2 * math.pi)
        check(f"T1 margin law N={n} k={k}", abs(slope(rs, ps) - 1) < 0.03 and abs(ratio - 1) < 0.03
              and (ps <= bound).all(),
              f"beta={slope(rs, ps):.3f}, P(G<=r)/(f_G(0) r)={ratio:.3f}, f_G(0)={f0:.3f} <= N sup f={bound[0]/rs[0]:.3f}")
    # flip under a perturbation of oscillation <= r needs G <= r
    s = RNG.standard_normal((1_000_000, 8))
    r = 0.02
    delta = RNG.uniform(-r / 2, r / 2, s.shape)
    flipped = (topk_sets(s, 2) != topk_sets(s + delta, 2)).any(axis=1)
    g = cutoff_gap(s, 2)
    check("T1 flip needs G <= osc", not (flipped & (g > r)).any() and flipped.mean() <= 8 * r / math.sqrt(2 * math.pi),
          f"P(flip)={flipped.mean():.4f} <= P(G<=r)={(g <= r).mean():.4f} <= N r sup f={8 * r / math.sqrt(2 * math.pi):.4f}")
    # negative control (two-model witness): same scores = W x graph, score law with density ~ |x|^(a-1), a = 1/4
    a = 0.25
    u = RNG.uniform(size=(2_000_000, 8))
    heavy = np.sign(RNG.uniform(-1, 1, u.shape)) * u ** (1 / a)
    gh = cutoff_gap(heavy, 2)
    rs2 = np.array([1e-5, 1e-4, 1e-3])
    beta = slope(rs2, np.array([(gh <= r).mean() for r in rs2]))
    check("T1 control: unbounded score density", beta < 0.7, f"beta={beta:.3f} (theory 2a = 0.5), not 1")


# ---- T2 balanced exposure: the convex load potential's minimiser has p_e = k/N; iid tokens give Binomial counts ----
def loads(scores, bias, k):
    sel = topk_sets(scores + bias, k)
    return np.bincount(sel.ravel(), minlength=scores.shape[1]) / scores.shape[0]


def exposure():
    n, k, d, p = 8, 2, 16, 40_000
    q = k / n
    w = RNG.standard_normal((n, d)) / math.sqrt(d)
    mu = 1.5 * RNG.standard_normal(d)                       # shared-mean token law

    def tokens(count):
        return mu + RNG.standard_normal((count, d))

    train, test = tokens(p) @ w.T, tokens(p) @ w.T
    noise = 5 * math.sqrt(q * (1 - q) / p)                  # 5 sigma of a held-out load
    raw = np.abs(loads(test, 0, k) - q).max()
    check("T2 control: no balancer, shared mean", raw > 10 * noise, f"max |load - k/N| = {raw:.3f} (O(1); noise {noise:.4f})")
    b = np.zeros(n)
    for _ in range(600):                                    # proportional rule = gradient descent on the potential
        b += 1.0 * (q - loads(train, b, k))
    err = np.abs(loads(test, b, k) - q).max()
    check("T2 proportional balancer (gain g=1)", err < 2 * noise, f"held-out max |load - k/N| = {err:.4f} < {2 * noise:.4f}")
    bs, trail = np.zeros(n), []
    for i in range(600):                                    # the shipped AuxFreeBias rule: constant sign step
        bs += 0.5 * np.sign(q - loads(train, bs, k))
        if i >= 500:
            trail.append(np.abs(loads(test, bs, k) - q).max())
    check("T2 control: constant sign step", min(trail) > 5 * noise,
          f"held-out max |load - k/N| over the last 100 steps in [{min(trail):.3f}, {max(trail):.3f}]: no convergence")
    # given the balanced selector, positions are iid: per-step count ~ Binomial(P, q), E[1/M] closed form
    P, steps = 64, 20_000
    sel = topk_sets(tokens(P * steps) @ w.T + b, k).reshape(steps, P, k)
    counts = (sel == 0).any(axis=2).sum(axis=1)
    q0 = counts.mean() / P
    var = counts.var() / (P * q0 * (1 - q0))
    first = (sel[:, 0, :] == 0).any(axis=1)
    m = 1 + (sel[:, 1:, :] == 0).any(axis=2).sum(axis=1)
    inv = (1 / m[first]).mean()
    closed = (1 - (1 - q0) ** P) / (P * q0)
    check("T2 Binomial count and E[1/M]", abs(var - 1) < 0.05 and abs(inv / closed - 1) < 0.02,
          f"Var/(Pq(1-q))={var:.3f}, E[1/M]={inv:.5f} vs closed form {closed:.5f}")
    # negative control: a sequence-level mean shared by a step's positions (selector specialises by sequence)
    seq = (mu + RNG.standard_normal((steps, 1, d)) + RNG.standard_normal((steps, P, d))).reshape(-1, d)
    c2 = (topk_sets(seq @ w.T + b, k).reshape(steps, P, k) == 0).any(axis=2).sum(axis=1)
    q2 = c2.mean() / P
    over = c2.var() / (P * q2 * (1 - q2))
    check("T2 control: sequence-correlated tokens", over > 3, f"Var/(Pq(1-q))={over:.1f}: overdispersed, not Binomial")


# ---- T3 boundary avoidance: distinct trained rows + a token density give margin > 0 a.s. ----
def boundary():
    n, k, d, tokens = 6, 2, 8, 200_000
    w = RNG.standard_normal((n, d)) / math.sqrt(d)
    v = RNG.standard_normal((n, d))
    lr, lam = 0.1, 5.0                                       # lr * lam = 0.5: off the resonance
    for _ in range(5):                                       # SGD + decoupled decay on 0.5 |sum_S p_e v_e - y|^2
        x = RNG.standard_normal((256, d))
        y = RNG.standard_normal((256, d))
        s = x @ w.T
        sel = topk_sets(s, k)
        z = np.take_along_axis(s, sel, 1)
        pr = np.exp(z - z.max(1, keepdims=True))
        pr /= pr.sum(1, keepdims=True)
        vs = v[sel]
        out = (pr[:, :, None] * vs).sum(1)
        gp = ((out - y)[:, None, :] * vs).sum(2)
        gz = pr * (gp - (pr * gp).sum(1, keepdims=True))
        grad = np.zeros_like(w)
        for j in range(k):
            np.add.at(grad, sel[:, j], gz[:, j, None] * x)
        w = (1 - lr * lam) * w - lr * grad / 256
    rows = min(np.abs(w[i] - w[j]).max() for i in range(n) for j in range(i))
    g = cutoff_gap(RNG.standard_normal((tokens, d)) @ w.T, k)
    check("T3 trained margin positive", rows > 0 and g.min() > 0,
          f"min row difference {rows:.3g}, min margin over {tokens} tokens {g.min():.3g}, ties {(g == 0).sum()}")
    # witness A: same graph (k = 1 normalised route: router gradient is 0), base constants on / off lr * lam = 1
    w0 = RNG.standard_normal((n, d)) / math.sqrt(d)
    x = RNG.standard_normal((tokens, d))
    off = cutoff_gap(x @ ((1 - 0.5) * w0).T, 1)
    on = cutoff_gap(x @ ((1 - 1.0) * w0).T, 1)
    check("T3 witness: lr*lambda = 1 collapses the scores", off.min() > 0 and (on == 0).all(),
          f"lr*lambda=0.5: min margin {off.min():.3g}; lr*lambda=1: tied at {(on == 0).mean():.0%} of tokens")
    # witness B: same graph and weights, token law with an atom (a zero padding embedding)
    xa = x * (RNG.uniform(size=(tokens, 1)) > 0.1)
    ga = cutoff_gap(xa @ w.T, k)
    check("T3 witness: token law with an atom", abs((ga == 0).mean() - 0.1) < 0.01,
          f"P(margin = 0) = {(ga == 0).mean():.3f} = the atom's mass 0.1")


# ---- T4 two-scale selection: s = a + delta (b + R) selects the lexicographic top-k w.p. >= 1 - m 2u sup f ----
def two_scale():
    trials, n, k = 1_000_000, 8, 3
    a = np.array([2.0, 1.0, 0, 0, 0, 0, 0, 0])              # two coarse winners, six never-selected tied at 0
    b = RNG.standard_normal((trials, n))                     # fine field: iid Gaussian init rows' readout
    lex = np.sort(np.stack([np.zeros(trials, int), np.ones(trials, int), 2 + b[:, 2:].argmax(1)], 1), axis=1)

    def miss(delta, u):
        s = a + delta * (b + RNG.uniform(-u, u, b.shape))
        return (topk_sets(s, k) != lex).any(axis=1).mean()

    us = np.array([0.003, 0.01, 0.03])
    rates = np.array([miss(1e-3, u) for u in us])
    bounds = 6 * 2 * us / math.sqrt(2 * math.pi)             # T1 with m = 6 tied members, r = 2u
    check("T4 lexicographic selection", (rates <= bounds).all() and abs(slope(us, rates) - 1) < 0.1,
          f"P(miss)={np.round(rates, 4)} <= {np.round(bounds, 4)}, slope in u {slope(us, rates):.2f}")
    no_sep, no_conv = miss(1.0, 0.003), miss(1e-3, 1.0)
    check("T4 control: no scale separation (delta = 1)", no_sep > 0.2, f"P(miss)={no_sep:.3f}")
    check("T4 control: remainder not vanishing (u = 1)", no_conv > 0.2, f"P(miss)={no_conv:.3f}")


margin()
exposure()
boundary()
two_scale()
print("ALL PASS" if not FAILED else f"FAILED: {FAILED}")
raise SystemExit(bool(FAILED))
