"""F200-T27 check (todo O21(b)): the mHC mixing logits' gradient is the doubly centred cotangent, n^-3/2 at init.

numpy only. `sinkhorn` copies `tensor_engine.torch_ops.sinkhorn` (softmax + eps, 20 alternating normalisations).
Toy (per token, s streams of width d): a gated write (spread D_j = (c_j - mean c) b), the mixing M = N(Z) under test
plus a fresh write, a gated read feeding an RMS norm and a readout; cross entropy on random targets. The gates'
logits are fn(rms_norm(stream)) with fn's init spread d^-1/2, as the engine initialises them.

    python fleet/T27/check_mixing_gradient.py
"""
import numpy as np

S, TOKENS, VOCAB, ALPHA = 4, 64, 32, 1.0
WIDTHS, SEEDS = (128, 256, 512, 1024, 2048), 8


def sinkhorn(z, iters=20, eps=1e-6):
    x = np.exp(z - z.real.max(-1, keepdims=True))
    x = x / x.sum(-1, keepdims=True) + eps
    x = x / (x.sum(-2, keepdims=True) + eps)
    for _ in range(iters - 1):
        x = x / (x.sum(-1, keepdims=True) + eps)
        x = x / (x.sum(-2, keepdims=True) + eps)
    return x


def row_softmax(z):
    x = np.exp(z - z.real.max(-1, keepdims=True))
    return x / x.sum(-1, keepdims=True)


def jacobian(f, z):
    """dvec(f)/dvec(z) by complex step (exact to rounding)."""
    n = z.size
    J = np.empty((n, n))
    for i in range(n):
        dz = np.zeros(n, dtype=complex)
        dz[i] = 1e-30j
        J[:, i] = f(z + dz.reshape(z.shape)).imag.ravel() / 1e-30
    return J


def centre(n):
    return np.eye(n) - 1.0 / n


def rms(a):
    return float(np.sqrt(np.mean(np.square(a))))


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def toy(d, seed, spread_exponent=-0.5, s=S):
    """Returns the per-token mixing cotangent G (T, s, s) = <X1_j, g_k> and the pieces, and a loss closure of M."""
    r = np.random.default_rng(seed)
    gate_std = d ** (spread_exponent - 0.5) / np.sqrt(s)        # fn(h) entries ~ d^spread_exponent
    x = r.standard_normal((TOKENS, d))
    w1, w2, w3, w4 = (r.standard_normal((d, d)) / np.sqrt(d) for _ in range(4))
    fn_a, fn_c = (r.standard_normal((s, s * d)) * gate_std for _ in range(2))
    wu = r.standard_normal((VOCAB, d)) / d
    targets = r.integers(0, VOCAB, TOKENS)

    def norm(v):
        return v / np.sqrt(np.mean(v * v, -1, keepdims=True))
    h = norm(np.tile(x, (1, s)))
    c = 2 * sigmoid(ALPHA * h @ fn_a.T)                               # write gate (T, s)
    b = np.maximum(norm(x) @ w1.T, 0) @ w2.T                          # branch output (T, d)
    x1 = x[:, None, :] + c[:, :, None] * b[:, None, :]                # (T, s, d)
    b2 = np.maximum(norm(x1.mean(1)) @ w3.T, 0) @ w4.T

    def forward(m):
        x2 = np.einsum("jk,tjd->tkd", m, x1) + b2[:, None, :]
        h2 = norm(x2.reshape(TOKENS, -1))
        a = sigmoid(ALPHA * h2 @ fn_c.T)                              # read gate (T, s)
        y = np.einsum("tk,tkd->td", a, x2)
        logits = norm(y) @ wu.T
        logp = logits - np.log(np.exp(logits).sum(-1, keepdims=True))
        return x2, h2, a, y, logp

    def loss(m):
        return -forward(m)[4][np.arange(TOKENS), targets].mean()

    x2, h2, a, y, logp = forward(np.full((s, s), 1.0 / s))
    delta = np.exp(logp)
    delta[np.arange(TOKENS), targets] -= 1
    g_yhat = delta @ wu / TOKENS
    yr = np.sqrt(np.mean(y * y, -1, keepdims=True))
    yhat = y / yr
    g_y = (g_yhat - yhat * np.mean(yhat * g_yhat, -1, keepdims=True)) / yr
    g_u = ALPHA * a * (1 - a) * np.einsum("tkd,td->tk", x2, g_y)
    g_h = g_u @ fn_c
    xr = np.sqrt(np.mean(x2.reshape(TOKENS, -1) ** 2, -1, keepdims=True))
    g_x2 = a[:, :, None] * g_y[:, None, :] + ((g_h - h2 * np.mean(h2 * g_h, -1, keepdims=True)) / xr).reshape(x2.shape)
    G = np.einsum("tjd,tkd->tjk", x1, g_x2)
    return {"G": G, "x1": x1, "g": g_x2, "loss": loss}


def slope(values):
    """Mean over seeds of the log-log slope along WIDTHS, and its standard error."""
    v = np.log(np.asarray(values))                                   # (widths, seeds)
    slopes = np.polyfit(np.log(WIDTHS), v, 1)[0]
    return slopes.mean(), slopes.std(ddof=1) / np.sqrt(len(slopes))


def main():
    ok = True

    def check(name, cond, detail):
        nonlocal ok
        ok &= bool(cond)
        print(f"{'PASS' if cond else 'FAIL'}  {name}: {detail}")

    # 1. Jacobian: at uniform logits J = (1/s) P (x) P; anywhere it annihilates row- and column-constant cotangents.
    for s in (2, 4, 8):
        P = centre(s)
        J = jacobian(sinkhorn, np.zeros((s, s)))
        err = np.abs(J - np.kron(P, P) / s).max()
        check(f"J(0) = P(x)P/s, s={s}", err < 1e-5, f"max err {err:.1e} (eps = 1e-6)")
        rs = np.random.default_rng(s)
        G = rs.standard_normal((4000, s, s))
        got = rms((G.reshape(-1, s * s) @ J)) / rms(G)
        check(f"rms(J^T G)/rms(G) = (1-1/s)/s, s={s}", abs(got / ((1 - 1 / s) / s) - 1) < 0.03,
              f"{got:.4f} vs {(1 - 1 / s) / s:.4f}")
    r = np.random.default_rng(0)
    z = r.standard_normal((S, S))
    const = (r.standard_normal((S, 1)) + r.standard_normal((1, S))).ravel() + np.zeros(S * S)
    full = r.standard_normal(S * S)
    Jz, Jsoft = jacobian(sinkhorn, z), jacobian(row_softmax, z)
    kill = rms(const @ Jz) / rms(full @ Jz)
    check("random logits: Sinkhorn kills row+column constants", kill < 1e-4, f"relative {kill:.1e}")
    column_only = np.tile(r.standard_normal((1, S)), (S, 1)).ravel()          # G_jk = c_k: constant over sources j
    leak = rms(column_only @ Jsoft) / rms(full @ Jsoft)
    check("NEGATIVE CONTROL row softmax passes a source-constant cotangent", leak > 0.3, f"relative {leak:.2f}")

    # 2. the toy's manual backward against a finite difference of the loss through the executed Sinkhorn
    t = toy(48, 0)
    J0 = jacobian(sinkhorn, np.zeros((S, S)))
    grad = (t["G"].sum(0).ravel() @ J0).reshape(S, S)
    fd = np.empty((S, S))
    for j in range(S):
        for k in range(S):
            e = np.zeros((S, S))
            e[j, k] = 1e-4
            fd[j, k] = (t["loss"](sinkhorn(e).real) - t["loss"](sinkhorn(-e).real)) / 2e-4
    err = rms(grad - fd) / rms(fd)
    check("manual backward = finite difference", err < 1e-3, f"relative {err:.1e}")

    # 3. width slopes, each relative to the aligned (LLN) reading d rms(X) rms(g) the engine's width-flat row is
    Jsoft0 = jacobian(row_softmax, np.zeros((S, S)))
    P = centre(S)
    rows = {k: [] for k in ("sinkhorn", "predicted cc", "softmax", "raw", "flat-spread sinkhorn", "D/X", "dg/g")}
    for d in WIDTHS:
        per = {k: [] for k in rows}
        for seed in range(SEEDS):
            t = toy(d, seed)
            lln = d * rms(t["x1"]) * rms(t["g"])
            Gs = t["G"].sum(0)
            per["sinkhorn"].append(rms(Gs.ravel() @ J0) / lln)
            D, dg = t["x1"] - t["x1"].mean(1, keepdims=True), t["g"] - t["g"].mean(1, keepdims=True)
            per["predicted cc"].append(rms(np.einsum("tjd,tkd->jk", D, dg)) / S / lln)
            per["softmax"].append(rms(Gs.ravel() @ Jsoft0) / lln)
            per["raw"].append(rms(Gs) / lln)
            per["D/X"].append(rms(D) / rms(t["x1"]))
            per["dg/g"].append(rms(dg) / rms(t["g"]))
            f = toy(d, seed, spread_exponent=0.0)
            per["flat-spread sinkhorn"].append(rms(f["G"].sum(0).ravel() @ J0) / (d * rms(f["x1"]) * rms(f["g"])))
        for k in rows:
            rows[k].append(per[k])
    ratio = np.asarray(rows["sinkhorn"]) / np.asarray(rows["predicted cc"])
    check("Sinkhorn gradient = (1/s) sum_t <D_j, dg_k>", np.abs(ratio - 1).max() < 1e-3,
          f"max relative error {np.abs(ratio - 1).max():.1e}")
    predicted = {"D/X": -0.5, "dg/g": -0.5, "sinkhorn": -1.5, "softmax": -1.0, "raw": -0.5,
                 "flat-spread sinkhorn": -0.5}
    got = {}
    for k, want in predicted.items():
        m, se = slope(rows[k])
        got[k] = m
        tag = "" if k in ("D/X", "dg/g", "sinkhorn") else "NEGATIVE CONTROL "
        check(f"{tag}slope {k}", abs(m - want) < 0.15, f"{m:+.3f} ± {se:.3f} (derived {want:+.1f})")
    for k in ("softmax", "raw", "flat-spread sinkhorn"):
        check(f"NEGATIVE CONTROL {k} is not -3/2", got[k] - got["sinkhorn"] > 0.3, f"gap {got[k] - got['sinkhorn']:+.2f}")
    print("ALL PASS" if ok else "FAILED")
    raise SystemExit(0 if ok else 1)


if __name__ == "__main__":
    main()
