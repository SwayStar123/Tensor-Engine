"""F200-T23: summed backward products of fresh Gaussian weights, at init (derived) and in training (witness).

Claim (one pass, forward uses before transposed ones). K independent weights W_i (m x n, iid N(0, s^2)) each read the
same Q inputs X (n x Q); F = everything except the parts W_i Pi of the W_i, Pi the projector off span X. Every backward
input g_ib is F-measurable (it reads W_i only through W_i X), so given F the W_i Pi are independent Gaussians and
  sum_i W_i^T g_ib = P_X(...) [F-measurable]  +  N(0, s^2 Gram_g (x) Pi)   exactly.
Hence for any F-measurable linear read L of those vectors, E|L(sum)|^2 = |L(determined)|^2 + E|L(Gaussian)|^2:
the CLT parts never cancel, and are the independent-copy value with Pi in place of I (share 1 - Q/n when delocalised).
Negative controls: a weight tied across two branches (same and opposite heads), a backward input read out of order. Training: frozen-W0 heads learn the kernel of
[W_1^T .. W_K^T] once the data spans the input, so the sum cancels while each vector stays at CLT size.
"""
import numpy as np

S = 1.0          # weight std (the claim is homogeneous in it)
Z_MAX = 4.0      # |z| bound of every calibrated check


def projector_off(X):
    q, _ = np.linalg.qr(X)
    return np.eye(X.shape[0]) - q @ q.T


def backward_inputs(Ws, X, heads, targets):
    """g[i][:, b] of a K-branch tanh net with a loss coupling the batch; reads each W_i only through W_i X."""
    H = [W @ X for W in Ws]
    out = sum(v @ np.tanh(h) for v, h in zip(heads, H))
    r = (out - targets) * (1 + np.mean(out ** 2))
    return [v[:, None] * (1 - np.tanh(h) ** 2) * r for v, h in zip(heads, H)]


def draw(rng, n, m, Q, K):
    X = rng.normal(size=(n, Q))
    Ws = [S * rng.normal(size=(m, n)) for _ in range(K)]
    heads = [rng.normal(size=m) / np.sqrt(m) for _ in range(K)]
    return X, Ws, heads, rng.normal(size=Q)


def resampling_identity(rng, n=96, m=64, Q=5, K=3):
    """Redrawing every W_i off span X leaves every backward input unchanged (the measurability the claim rests on)."""
    X, Ws, heads, t = draw(rng, n, m, Q, K)
    Pi = projector_off(X)
    again = [W @ (np.eye(n) - Pi) + S * rng.normal(size=(m, n)) @ Pi for W in Ws]
    return max(np.abs(a - b).max() for a, b in zip(backward_inputs(Ws, X, heads, t),
                                                   backward_inputs(again, X, heads, t)))


def chi2_z(rng, mode, seeds=300, n=96, m=64, Q=5, K=3):
    """z of sum over seeds of |Pi sum_i W_i^T g_i0|^2 / (s^2 sum_i |g_i0|^2) against its null chi^2_{seeds (n - Q)},
    with the mean ratio to the full CLT size s^2 n sum |g|^2."""
    total, full = 0.0, []
    for _ in range(seeds):
        X, Ws, heads, t = draw(rng, n, m, Q, K)
        if mode in ("tied", "tied antisymmetric"):
            Ws[1] = Ws[0]
            heads[1] = heads[0] if mode == "tied" else -heads[0]
        gs = [g[:, 0] for g in backward_inputs(Ws, X, heads, t)]
        if mode == "out of order":
            gs = [W @ projector_off(X) @ rng.normal(size=n) for W in Ws]
        y = sum(W.T @ g for W, g in zip(Ws, gs))
        size = S ** 2 * sum(g @ g for g in gs)
        total += np.sum((projector_off(X) @ y) ** 2) / size
        full.append(y @ y / (n * size))
    dof = seeds * (n - Q)
    return (total - dof) / np.sqrt(2 * dof), float(np.mean(full))


def stored_gradient(rng, n, m, Q, K=3, resamples=400):
    """An upstream weight's stored gradient G_U = sum_b (tanh'(p_b) * y_b) z_b^T, y_b = sum_i W_i^T g_ib: its
    conditional mean square over redraws off span X against |L(determined)|^2 + the closed-form Gaussian part."""
    k = 24
    Zin = rng.normal(size=(k, Q))
    P = rng.normal(size=(n, k)) @ Zin / np.sqrt(k)
    X, D = np.tanh(P), 1 - np.tanh(P) ** 2
    _, Ws, heads, t = draw(rng, n, m, Q, K)
    Pi = projector_off(X)
    gs = backward_inputs(Ws, X, heads, t)
    gram = S ** 2 * sum(g.T @ g for g in gs) * (Zin.T @ Zin)

    def read(Y):
        return np.sum(((D * Y) @ Zin.T) ** 2)
    determined = read(sum((W @ (np.eye(n) - Pi)).T @ g for W, g in zip(Ws, gs)))
    gaussian = np.sum(gram * ((D * np.diag(Pi)[:, None]).T @ D))
    independent = np.sum(gram * (D.T @ D))
    draws = np.array([read(sum((W @ (np.eye(n) - Pi) + S * rng.normal(size=(m, n)) @ Pi).T @ g
                               for W, g in zip(Ws, gs))) for _ in range(resamples)])
    z = (draws.mean() - determined - gaussian) / (draws.std(ddof=1) / np.sqrt(resamples))
    return z, gaussian / independent, draws.mean() / independent


def trained_heads(rng, Q, n=64, m=32, K=3, steps=40000):
    """Gradient descent on the heads v of y = sum_i v_i^T W_i x to target 0, W_i frozen at init (m < n < K m).
    Returns (worst single-vector ratio, summed ratio) to CLT size at init and at the end."""
    X = rng.normal(size=(n, Q))
    M = np.hstack([S * rng.normal(size=(m, n)).T for _ in range(K)])
    v = rng.normal(size=K * m)
    A = M.T @ (X @ X.T) @ M

    def ratios(v):
        parts = [M[:, i * m:(i + 1) * m] @ v[i * m:(i + 1) * m] for i in range(K)]
        sizes = [S ** 2 * n * np.sum(v[i * m:(i + 1) * m] ** 2) for i in range(K)]
        return min(p @ p / s for p, s in zip(parts, sizes)), np.sum((M @ v) ** 2) / sum(sizes)
    start = ratios(v)
    eta = 1 / np.linalg.eigvalsh(A)[-1]
    for _ in range(steps):
        v = v - eta * (A @ v)
    return start, ratios(v)


def main():
    rng = np.random.default_rng(20261225)
    ok = True

    def line(passed, text):
        nonlocal ok
        ok &= bool(passed)
        print(("PASS  " if passed else "FAIL  ") + text)

    drift = resampling_identity(rng)
    line(drift < 1e-9, f"resampling off span X leaves every backward input unchanged (max drift {drift:.1e})")

    z, full = chi2_z(rng, "fresh")
    line(abs(z) < Z_MAX, f"init, fresh weights: Pi-part of the consumer sum is chi^2_(n-Q), z = {z:+.2f}; "
                         f"sum / CLT size = {full:.3f}")
    for mode, sign in (("tied", 1), ("tied antisymmetric", -1), ("out of order", 1)):
        z, full = chi2_z(rng, mode)
        line(sign * z > Z_MAX, f"negative control, {mode}: z = {z:+.1f} (rejected); sum / CLT size = {full:.3f}")

    for n, Q in ((64, 4), (256, 4), (1024, 4), (64, 48)):
        z, share, total = stored_gradient(rng, n, n // 2, Q)
        line(abs(z) < Z_MAX, f"stored gradient n={n} Q={Q}: E|G_U|^2 = determined + Gaussian, z = {z:+.2f}; Gaussian "
                             f"part / independent-copy value = {share:.3f} (1 - Q/n = {1 - Q / n:.3f}); "
                             f"total / independent-copy value = {total:.3f}")

    (single0, sum0), (single1, sum1) = trained_heads(rng, Q=256)
    line(sum0 > 0.5 and sum1 < 1e-6 and single1 > (1 - np.sqrt(0.5)) ** 2 / 2,
         f"training witness (data spans the input, Q=256 >= n=64): summed ratio {sum0:.3f} -> {sum1:.1e}, "
         f"worst single-vector ratio {single0:.3f} -> {single1:.3f}")
    (single0, sum0), (single1, sum1) = trained_heads(rng, Q=8)
    line(sum1 > 0.5, f"training control (Q=8 < n=64): summed ratio {sum0:.3f} -> {sum1:.3f}, "
                     f"worst single-vector ratio {single0:.3f} -> {single1:.3f}")
    print("ALL PASS" if ok else "SOME FAILED")
    raise SystemExit(0 if ok else 1)


if __name__ == "__main__":
    main()
