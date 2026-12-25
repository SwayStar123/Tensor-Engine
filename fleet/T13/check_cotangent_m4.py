"""F200-T13: numpy check of the cotangent fourth-moment calculus (REPORT.md), with negative controls.

State of a cotangent g with rows of n entries, s = ms(row): q = E s, kappa = E s^2 / q^2 (row kurtosis),
eps4 = E mean_j g_j^4 / q^2 (entry kurtosis; eps4 >= kappa by Jensen). Run: python fleet/T13/check_cotangent_m4.py
"""
import numpy as np

rng = np.random.default_rng(0)
FAILS = []


def state(g):
    s = (g ** 2).mean(-1)
    q = s.mean()
    return q, (s ** 2).mean() / q ** 2, (g ** 4).mean() / q ** 2


def check(name, got, want, rel):
    ok = abs(got - want) <= rel * abs(want)
    print(f"{'ok  ' if ok else 'FAIL'} {name}: measured {got:.5g}, predicted {want:.5g} (band {rel:.0%})")
    if not ok:
        FAILS.append(name)


def holds(name, cond, detail):
    print(f"{'ok  ' if cond else 'FAIL'} {name}: {detail}")
    if not cond:
        FAILS.append(name)


def hetero_rows(rows, m):
    """A cotangent with unequal row sizes (kappa > 1) and non-Gaussian entries."""
    scale = np.exp(0.4 * rng.standard_normal((rows, 1)))
    return scale * rng.uniform(-1, 1, (rows, m))


def linear_backward(g, n, draw):
    """g W per row, a fresh m x n weight per row (rows independent given g), entries of variance 1/m."""
    rows, m = g.shape
    out = np.empty((rows, n))
    for a in range(0, rows, 2000):
        w = draw((min(2000, rows - a), m, n)) / np.sqrt(m)
        out[a:a + w.shape[0]] = np.einsum("ri,rij->rj", g[a:a + w.shape[0]], w)
    return out


# 1. linear backward, weight independent of the cotangent
R, M, N = 200_000, 24, 12
g = hetero_rows(R, M)
q0, k0, e0 = state(g)
rho = ((g ** 4).sum(-1) * (g ** 2).sum(-1)).mean() / ((g ** 2).sum(-1) ** 3).mean()  # only an O(1/n) correction reads it
for label, draw, kw in (("gauss", lambda s: rng.standard_normal(s), 3.0),
                        ("rademacher", lambda s: rng.choice([-1.0, 1.0], s), 1.0)):
    q1, k1, e1 = state(linear_backward(g, N, draw))
    check(f"linear[{label}] q = sigma^2 m q", q1, q0, 0.01)
    if kw == 3.0:
        check(f"linear[{label}] kappa (1 + 2/n)", k1, k0 * (1 + 2 / N), 0.02)
        check(f"linear[{label}] eps4 = 3 kappa", e1, 3 * k0, 0.02)
    lo, hi = k0 * (1 + (2 + min(kw - 3, 0)) / N), k0 * (1 + (2 + max(kw - 3, 0)) / N)
    holds(f"linear[{label}] kappa in the k_w band", lo * 0.98 <= k1 <= hi * 1.02, f"{lo:.4f} <= {k1:.4f} <= {hi:.4f}")
    holds(f"linear[{label}] eps4 <= max(3, k_w) kappa", e1 <= max(3, kw) * k0 * 1.02, f"{e1:.4f} <= {max(3, kw) * k0:.4f}")

# 2. activation derivative, mask entries i.i.d. and independent of the cotangent
g = linear_backward(hetero_rows(R, M), N, lambda s: rng.standard_normal(s))
q0, k0, e0 = state(g)
for label, d, a2, kd in (("relu'", (rng.random(g.shape) < 0.5).astype(float), 0.5, 2.0),
                         ("tanh'", 1 - np.tanh(rng.standard_normal(g.shape)) ** 2, None, None)):
    if a2 is None:
        z = rng.standard_normal(4_000_000)
        a2 = ((1 - np.tanh(z) ** 2) ** 2).mean()
        kd = ((1 - np.tanh(z) ** 2) ** 4).mean() / a2 ** 2
    q1, k1, e1 = state(d * g)
    check(f"act[{label}] q = a2 q", q1, a2 * q0, 0.01)
    check(f"act[{label}] kappa + (k_d - 1) eps4 / n", k1, k0 + (kd - 1) * e0 / N, 0.02)
    check(f"act[{label}] eps4 = k_d eps4", e1, kd * e0, 0.03)

# 2b. a real ReLU MLP's backprop (weights shared by forward and backward): kappa = prod (1 + 5/n) per hidden layer
n, L, R2 = 32, 6, 120_000
x = rng.standard_normal((R2, n))
masks, ws = [], []
for _ in range(L):
    w = rng.standard_normal((R2, n, n)) * np.sqrt(2 / n)
    x = np.einsum("rij,rj->ri", w, x)
    masks.append(x > 0)
    x = x * masks[-1]
    ws.append(w)
gb = rng.standard_normal((R2, n))
kb0 = state(gb)[1]
for w, mask in zip(ws[::-1], masks[::-1]):
    gb = np.einsum("ri,rij->rj", gb * mask, w)
check("relu MLP backprop kappa = kappa_0 (1 + 5/n)^L", state(gb)[1], kb0 * (1 + 5 / n) ** L, 0.06)
del ws, masks

# 3. norm backward (u_perp + rho u_par) / D, D^2 = m + eps, rho = eps / (m + eps)
def norm_backward(u, x, eps):
    m = (x ** 2).mean(-1, keepdims=True)
    par = (u * x).sum(-1, keepdims=True) * x / (x ** 2).sum(-1, keepdims=True)
    return ((u - par) + eps / (m + eps) * par) / np.sqrt(m + eps), m[:, 0], ((u - par) ** 2).mean(-1)


n = 16
u, x = hetero_rows(400_000, n), rng.standard_normal((400_000, n))
qu, ku, _ = state(u)
gin, m, sperp = norm_backward(u, x, 0.0)
q1, k1, _ = state(gin)
check("norm[indep, eps=0] q = q_u (n-1)/(n-2)", q1, qu * (n - 1) / (n - 2), 0.02)
check("norm[indep, eps=0] kappa closed form", k1, ku * (n + 1) * n * (n - 2) / ((n + 2) * (n - 1) * (n - 4)), 0.05)
# dependent (u, m): the cotangent weights rows of small m; the two-sided bound needs no joint law
for eps in (0.0, 0.3, 3.0):
    ud = u / (0.2 + (x ** 2).mean(-1, keepdims=True))
    gin, m, sperp = norm_backward(ud, x, eps)
    su = (ud ** 2).mean(-1)
    q1 = (gin ** 2).mean()
    read = su.mean() / (m.mean() + eps)
    J = (((m.mean() + eps) / (m + eps)) ** 2).mean()
    upper = read * np.sqrt((su ** 2).mean() / su.mean() ** 2 * J)
    lower = sperp.mean() ** 2 / (sperp ** 2).mean() * sperp.mean() / (m.mean() + eps)
    holds(f"norm[dependent, eps={eps}] lower <= q <= upper", lower <= q1 <= upper,
          f"{lower / read:.3f} <= q/read = {q1 / read:.3f} <= {upper / read:.3f}")
# negative control: the premise's own counterexample m = N^a Z^2 (J unbounded): the read E|u|^2 / E m is not the order
ratios, Js = [], []
for width in (10, 100, 1000, 10000):
    z = rng.standard_normal(2_000_000)
    m, eps = width * z ** 2, 1.0
    ratios.append((1 / (m + eps)).mean() * (m.mean() + eps))
    Js.append((((m.mean() + eps) / (m + eps)) ** 2).mean())
holds("NEG norm[m = N Z^2]: q / read grows and J grows with it", ratios[-1] > 10 * ratios[0] and Js[-1] > 100 * Js[0],
      "q/read = " + ", ".join(f"{r:.1f}" for r in ratios) + "; J = " + ", ".join(f"{j:.0f}" for j in Js))

# 4. softmax backward dx = p (g - <p, g>): sure bounds from c'/K <= p <= c/K, here from logits in [-b, b]
B = 0.5
C, CP = np.exp(2 * B), np.exp(-2 * B)
for label, K, logits in (("spread", 8, "bounded"), ("spread", 64, "bounded"), ("spread", 512, "bounded"),
                         ("NEG saturated", 64, "sharp")):
    rows = 20_000
    z = rng.uniform(-B, B, (rows, K)) if logits == "bounded" else 12.0 * rng.standard_normal((rows, K))
    p = np.exp(z - z.max(-1, keepdims=True))
    p /= p.sum(-1, keepdims=True)
    g = hetero_rows(rows, K)
    dx = p * (g - (p * g).sum(-1, keepdims=True))
    pmax, pmin = p.max(-1), p.min(-1)
    gc = g - g.mean(-1, keepdims=True)
    sure = np.all((dx ** 2).sum(-1) <= 2 * pmax ** 2 * (1 + K * pmax) * (g ** 2).sum(-1) * (1 + 1e-9)) and \
        np.all((dx ** 2).sum(-1) >= pmin ** 2 * (gc ** 2).sum(-1) * (1 - 1e-9))
    holds(f"softmax[{label}, K={K}] sure row bounds", sure, "p_min^2 |g_c|^2 <= |dx|^2 <= 2 p_max^2 (1 + K p_max) |g|^2")
    share = (gc ** 2).mean() / (g ** 2).mean()
    gain = K ** 2 * (dx ** 2).mean() / (g ** 2).mean()
    k1, k0 = state(dx)[1], state(g)[1]
    if logits == "bounded":
        holds(f"softmax[{label}, K={K}] K^2 q / q_g in the K-free band", CP ** 2 * share <= gain <= 2 * C ** 2 * (1 + C),
              f"{CP ** 2 * share:.3f} <= {gain:.3f} <= {2 * C ** 2 * (1 + C):.1f}")
        bound = (2 * C ** 2 * (1 + C) / (CP ** 2 * share)) ** 2 * k0
        holds(f"softmax[{label}, K={K}] kappa <= K-free bound", k1 <= bound, f"{k1:.3f} <= {bound:.4g}")
    else:
        holds(f"softmax[{label}, K={K}] no weight bound (K p_min ~ 0, K p_max = K): kappa unbounded by kappa_g",
              K * pmin.min() < 1e-12 and k1 > 3 * k0, f"K p_min = {K * pmin.min():.1e}, kappa {k1:.2f} vs kappa_g {k0:.2f}")

# 5. residual add g' = g + beta * (g W), W fresh zero-mean
n = 16
g = hetero_rows(300_000, n)
k0 = state(g)[1]
for beta in (1.0, 0.25):
    g1 = g + beta * linear_backward(g, n, lambda s: rng.standard_normal(s))
    b2 = beta ** 2
    check(f"residual[beta={beta}] kappa (1 + (4 b^2 + 2 b^4) / (n (1 + b^2)^2))", state(g1)[1],
          k0 * (1 + (4 * b2 + 2 * b2 ** 2) / (n * (1 + b2) ** 2)), 0.02)
a, b = hetero_rows(100_000, n), hetero_rows(100_000, n)
for label, s2 in (("dependent b = a", a + a), ("generic", a + b)):
    Q = lambda t: (((t ** 2).mean(-1)) ** 2).mean()
    other = a if label.startswith("dep") else b
    holds(f"residual[{label}] Minkowski Q^(1/4)", Q(s2) ** 0.25 <= (Q(a) ** 0.25 + Q(other) ** 0.25) * (1 + 1e-9),
          f"{Q(s2):.4g} <= {(Q(a) ** 0.25 + Q(other) ** 0.25) ** 4:.4g}")
# depth: residual scaling L^-1/2 keeps kappa at ~exp(4/n); unscaled chain grows like (1 + 2/n)^L (NEGATIVE control)
n, R3 = 8, 400_000
for label, L, beta, skip in (("residual beta = L^-1/2", 16, 16 ** -0.5, 1.0), ("NEG plain chain", 4, 1.0, 0.0)):
    g = rng.standard_normal((R3, n))
    k0 = state(g)[1]
    for _ in range(L):
        g = skip * g + beta * linear_backward(g, n, lambda s: rng.standard_normal(s))
    b2 = beta ** 2
    per = 1 + (4 * b2 + 2 * b2 ** 2) / (n * (1 + b2) ** 2) if skip else 1 + 2 / n
    k1 = state(g)[1]
    check(f"depth[{label}, L={L}, n={n}] kappa", k1, k0 * per ** L, 0.12)
    holds(f"depth[{label}] {'bounded by exp(4/n)' if skip else 'grows per layer: (1 + 2/n)^L, unbounded in L/n'}",
          (k1 <= k0 * np.exp(4 / n) * 1.05) if skip else (k1 > 2 * k0), f"kappa/kappa_0 = {k1 / k0:.3f}")

# 6. training: the weight depends on the cotangent
n_in, n_out = 64, 64
w = rng.standard_normal((n_out, n_in)) / np.sqrt(n_in)
U, S, Vt = np.linalg.svd(w)
for p in (0.1, 0.01):
    rows = 20_000
    top = rng.random(rows) < p
    g = np.where(top[:, None], U[:, 0], U[:, -1]) * np.sqrt(n_out)   # every row has ms = 1: kappa_out = 1
    k1 = state(g @ w)[1]
    holds(f"NEG training[aligned cotangent, p={p}] kappa_out = 1 but kappa_in ~ 1/p", k1 > 0.5 / p,
          f"kappa_in = {k1:.1f}")
# what survives with no independence: sure operator bounds; a lower bound only for a strictly contracting backward
n_in, n_out = 256, 64
w0 = rng.standard_normal((n_out, n_in)) / np.sqrt(n_in)
g = hetero_rows(20_000, n_out)
upd = 0.2 * np.outer(g[:50].mean(0), rng.standard_normal(n_in)) / np.sqrt(n_in)   # an update built from the cotangent
upd *= 0.2 / np.linalg.norm(upd, 2)
sv = np.linalg.svd(w0 + upd, compute_uv=False)
s_in, s_out = ((g @ (w0 + upd)) ** 2).mean(-1), (g ** 2).mean(-1)
ratio = n_out / n_in
holds("training[fan_out/fan_in = 1/4] sure two-sided row bound", np.all(s_in <= sv[0] ** 2 * ratio * s_out * (1 + 1e-9))
      and np.all(s_in >= sv[-1] ** 2 * ratio * s_out * (1 - 1e-9)), f"s_min = {sv[-1]:.3f}, s_max = {sv[0]:.3f}")
k_out, k_in = (s_out ** 2).mean() / s_out.mean() ** 2, (s_in ** 2).mean() / s_in.mean() ** 2
holds("training kappa_in <= (s_max / s_min)^4 kappa_out", k_in <= (sv[0] / sv[-1]) ** 4 * k_out,
      f"{k_in:.3f} <= {(sv[0] / sv[-1]) ** 4 * k_out:.3f}")

print("\nFAILED: " + ", ".join(FAILS) if FAILS else "\nALL CHECKS PASSED")
raise SystemExit(bool(FAILS))
