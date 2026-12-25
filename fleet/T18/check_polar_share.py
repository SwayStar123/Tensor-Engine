"""F200-T18: numerical check of the polar share law over row blocks of unequal gradient scale (numpy only).

G = [G_1; ...; G_k] (row blocks), G = U diag(s) V^T, t_k = s_k / |G|_F. A spectral step is Q = G f(G^T G) =
U diag(phi_k) V^T with phi = 1 (exact polar) or phi = p^K(t_k) (the shipped Newton-Schulz quintic). Law:

    |Q_i|_F^2 = sum_k phi_k^2 w_ik,   w_ik = |G_i v_k|^2 / s_k^2,   sum_i w_ik = 1.

Run: python fleet/T18/check_polar_share.py   (exit 0 iff every check holds and every negative control is rejected)
"""
import sys

import numpy as np

A, B, C = 3.4445, -4.7750, 2.0315      # tensor_engine.newton_schulz.NEWTON_SCHULZ
K = 5                                  # NEWTON_SCHULZ_STEPS
RESULTS = []


def quintic(t, steps=K):
    for _ in range(steps):
        t = A * t + B * t ** 3 + C * t ** 5
    return t


def newton_schulz(g, steps=K):
    """`tensor_engine.newton_schulz.orthogonalise` at eps = 0, executed in float64."""
    x = g / np.linalg.norm(g)
    transposed = x.shape[0] > x.shape[1]
    if transposed:
        x = x.T
    for _ in range(steps):
        s = x @ x.T
        x = A * x + (B * s + C * s @ s) @ x
    return x.T if transposed else x


def polar(g, rtol=1e-10):
    u, s, vt = np.linalg.svd(g, full_matrices=False)
    keep = s > rtol * s[0]
    return u[:, keep] @ vt[keep]


def shares(blocks, rtol=1e-10):
    """(w[i, k], t_k) over the nonzero singular directions of the stacked blocks."""
    g = np.vstack(blocks)
    _, s, vt = np.linalg.svd(g, full_matrices=False)
    keep = s > rtol * s[0]
    s, vt = s[keep], vt[keep]
    w = np.array([np.sum((b @ vt.T) ** 2, axis=0) / s ** 2 for b in blocks])
    return w, s / np.linalg.norm(g)


def split(q, blocks):
    edges = np.cumsum([0] + [b.shape[0] for b in blocks])
    return [q[a:b] for a, b in zip(edges[:-1], edges[1:])]


def energy(q, blocks):
    return np.array([np.sum(part ** 2) for part in split(q, blocks)])


def law(blocks, phi):
    w, t = shares(blocks)
    return w @ phi(t) ** 2


def record(name, ok, detail):
    RESULTS.append(ok)
    print(f"[{'PASS' if ok else 'FAIL'}] {name}: {detail}")


def gaussian(rng, rows, cols, rank=None):
    if rank is None:
        return rng.standard_normal((rows, cols))
    return rng.standard_normal((rows, rank)) @ rng.standard_normal((rank, cols)) / np.sqrt(rank)


def slope(xs, ys):
    return np.polyfit(np.log(xs), np.log(ys), 1)[0]


ONE = lambda t: np.ones_like(t)


def check_identity(rng):
    """The law is exact for any blocks (non-commuting, tall and wide), both orthogonalisers."""
    worst = 0.0
    for shape in [((48, 32), (48, 32), (48, 32)), ((8, 64), (16, 64), (4, 64)), ((40, 32), (8, 32))]:
        for scales in [(1, 1, 1), (1, 1e-1, 1e-2), (1, 1e-3, 1e-3)]:
            blocks = [c * gaussian(rng, *s) for c, s in zip(scales, shape)]
            g = np.vstack(blocks)
            for step, phi in ((polar, ONE), (newton_schulz, quintic)):
                got, want = energy(step(g), blocks), law(blocks, phi)
                worst = max(worst, np.max(np.abs(got - want) / want))
    record("C1 share identity |Q_i|^2 = sum phi_k^2 w_ik (polar, quintic)", worst < 1e-8, f"max rel err {worst:.2e}")


def check_tall(rng):
    """Tall, full column rank: sum_i Q_i^T Q_i = I, |Q_i|^2 = tr(A_i A^-1), sv(Q_2) = sqrt(mu / (1 + mu))."""
    n = 32
    g1, g2 = gaussian(rng, 48, n), 0.05 * gaussian(rng, 40, n)
    q1, q2 = split(polar(np.vstack([g1, g2])), [g1, g2])
    a1, a2 = g1.T @ g1, g2.T @ g2
    resolution = np.max(np.abs(q1.T @ q1 + q2.T @ q2 - np.eye(n)))
    trace = abs(np.sum(q2 ** 2) - np.trace(a2 @ np.linalg.inv(a1 + a2))) / np.sum(q2 ** 2)
    mu = np.sort(np.linalg.eigvals(np.linalg.solve(a1, a2)).real)[::-1]
    gsvd = np.max(np.abs(np.linalg.svd(q2, compute_uv=False) - np.sqrt(mu / (1 + mu))))
    record("C2 tall polar: shares resolve I, tr(A_i A^-1), CS/GSVD singular values",
           max(resolution, trace, gsvd) < 1e-9, f"resolution {resolution:.1e}, trace {trace:.1e}, gsvd {gsvd:.1e}")


def check_wide(rng):
    """Wide, full row rank: exact polar gives every block unit singular values at any scale ratio; the weak block's
    direction tends to polar(G_2 P_perp), P_perp off the heavier block's row space."""
    n, m1, m2 = 96, 24, 16
    g1, base = gaussian(rng, m1, n), gaussian(rng, m2, n)
    worst, limits = 0.0, []
    for rho in (1.0, 1e-1, 1e-2, 1e-3, 1e-4):
        g2 = rho * base
        q1, q2 = split(polar(np.vstack([g1, g2])), [g1, g2])
        worst = max(worst, np.max(np.abs(q1 @ q1.T - np.eye(m1))), np.max(np.abs(q2 @ q2.T - np.eye(m2))))
        _, _, vt = np.linalg.svd(g1, full_matrices=False)
        limits.append(np.linalg.norm(q2 - polar(g2 - g2 @ vt.T @ vt)) / np.sqrt(m2))
    decay = slope([1e-2, 1e-3, 1e-4], limits[2:])
    record("C3 wide polar: every block at unit singular values for rho in [1e-4, 1]", worst < 1e-9,
           f"max |Q_i Q_i^T - I| {worst:.1e}")
    record("C3b wide polar: Q_2 -> polar(G_2 P_perp)", limits[-1] < 1e-3 and decay > 0.9,
           f"distance {limits[-1]:.1e} at rho 1e-4, decay exponent {decay:.2f}")


def check_regimes(rng):
    """Starvation exponent theta in |Q_2|_F ~ rho^theta, by the heavier block's spectrum."""
    n, seeds = 128, 3
    rhos = np.array([10 ** -1.0, 10 ** -1.5, 10 ** -2.0, 10 ** -2.5, 10 ** -3.0])

    def curve(m1, rank, m2=n):
        out = np.zeros(len(rhos))
        for _ in range(seeds):
            g1, base = gaussian(rng, m1, n, rank), gaussian(rng, m2, n)
            out += [energy(polar(np.vstack([g1, r * base])), [g1, r * base])[1] for r in rhos]
        return out / seeds

    gapped = curve(4 * n, None)
    theta = slope(rhos, np.sqrt(gapped))
    wishart = rhos ** 2 * n * n / (4 * n - n - 1)       # rho^2 E tr(W_2) E tr(W_1^-1), W_1 Wishart(4n, n)
    ratio = np.max(np.abs(gapped[2:] / wishart[2:] - 1))
    record("C4a gapped heavier block (4n x n): |Q_2|_F ~ rho^1", abs(theta - 1) < 0.03, f"exponent {theta:.3f}")
    record("C4b its constant: |Q_2|^2 = rho^2 m_2 n / (m_1 - n - 1)", ratio < 0.05,
           f"max rel dev {ratio:.3f} for rho <= 1e-2")
    deficient = curve(4 * n, n // 2)
    floor = np.max(np.abs(deficient / (n - n // 2) - 1))
    record("C4c rank-deficient heavier block (rank n/2): |Q_2|^2 -> min(m_2, n - r_1), exponent 0", floor < 0.02,
           f"max rel dev from n - r_1 = {n - n // 2}: {floor:.4f}")
    capped = curve(4 * n, n // 2, m2=n // 4)
    cap = np.max(np.abs(capped / (n // 4) - 1))
    record("C4d ... capped by its own rows (m_2 = n/4 < n - r_1): |Q_2|^2 -> m_2", cap < 0.02,
           f"max rel dev from m_2 = {n // 4}: {cap:.4f}")
    # hard edge: a square iid heavier block has singular values down to 0; rho in (1/n, 1)
    n_edge = 512
    edge_rhos = np.array([0.3, 0.2, 0.1, 0.06, 0.03])
    edge = np.zeros(len(edge_rhos))
    for _ in range(seeds):
        g1, base = gaussian(rng, n_edge, n_edge), gaussian(rng, n_edge, n_edge)
        edge += [energy(polar(np.vstack([g1, r * base])), [g1, r * base])[1] for r in edge_rhos]
    theta = slope(edge_rhos, np.sqrt(edge / seeds))
    record("C4e hard-edge heavier block (square iid): |Q_2|_F ~ rho^(1/2), not rho", abs(theta - 0.5) < 0.1,
           f"exponent {theta:.3f}")


def check_effective_dimension(rng):
    """An isotropic weak block (A_2 = tau I): the heavier block keeps the ridge effective dimension of A_1 at tau."""
    n = 64
    g1 = gaussian(rng, n, n)
    orth = np.linalg.qr(rng.standard_normal((n, n)))[0]
    lam = np.linalg.eigvalsh(g1.T @ g1)
    worst = 0.0
    for tau in (1e-4, 1e-2, 1.0, 1e2):
        g2 = np.sqrt(tau) * orth
        got = energy(polar(np.vstack([g1, g2])), [g1, g2])
        want = np.array([np.sum(lam / (lam + tau)), np.sum(tau / (lam + tau))])
        worst = max(worst, np.max(np.abs(got - want) / want))
    record("C5 isotropic weak block: |Q_1|^2 = d_eff(A_1, tau), |Q_2|^2 = n - d_eff", worst < 1e-9,
           f"max rel err {worst:.1e}")


def check_quintic_vs_polar(rng):
    """Wide: exact polar keeps the weak block at its own step; the fixed-K quintic takes it through its linear branch
    where a^K t_k <= 0.05 (its singular values a^K t_k there; the heavier block's directions stay in the band)."""
    n, m1, m2 = 256, 32, 32
    g1, base = gaussian(rng, m1, n), gaussian(rng, m2, n)
    rhos = np.array([3e-4, 1e-4, 3e-5, 1e-5])
    got, linear, exact = [], [], []
    for rho in rhos:
        blocks = [g1, rho * base]
        g = np.vstack(blocks)
        w, t = shares(blocks)
        got.append(energy(newton_schulz(g), blocks)[1])
        low = A ** K * t <= 0.05
        assert low[w[1] > 0.5].all()        # the operating point: every direction the weak block owns is linear
        linear.append(w[1] @ np.where(low, A ** K * t, quintic(t)) ** 2)
        exact.append(energy(polar(g), blocks)[1])
    got, linear, exact = map(np.array, (got, linear, exact))
    theta = slope(rhos, np.sqrt(got))
    dev = np.max(np.abs(got / linear - 1))
    record("C6a wide quintic, a^K t_k <= 0.05 on the weak block's directions: phi_k = a^K t_k, |Q_2|_F ~ rho",
           dev < 0.02 and abs(theta - 1) < 0.02, f"max rel dev {dev:.4f}, exponent {theta:.3f}")
    record("C6b wide exact polar at the same rho: |Q_2|^2 = m_2", np.max(np.abs(exact / m2 - 1)) < 1e-6,
           f"max rel dev {np.max(np.abs(exact / m2 - 1)):.1e}")
    blocks = [g1, 0.5 * base]
    band = energy(newton_schulz(np.vstack(blocks)), blocks)[1] / m2
    record("C6c wide quintic, rho = 0.5 (in band): |Q_2|^2 / m_2 in p^K's band [0.68, 1.13]^2",
           0.68 ** 2 <= band <= 1.13 ** 2, f"{band:.3f}")
    # tall, hard edge: the directions exact polar hands the weak block sit in the quintic's linear branch
    square, weak = gaussian(rng, 512, 512), gaussian(rng, 512, 512)
    small = np.array([1e-2, 3e-3, 1e-3])
    hard = [energy(newton_schulz(np.vstack([square, r * weak])), [square, r * weak])[1] for r in small]
    theta = slope(small, np.sqrt(hard))
    record("C6d hard-edge heavier block under the quintic: |Q_2|_F ~ rho^1 (exact polar: rho^(1/2), C4e)",
           abs(theta - 1) < 0.03, f"exponent {theta:.3f}")


def check_unit_rms(rng):
    """The unit-RMS wrapper's scalar: |Q|_F^2 = sum phi_k^2, which is rank(G) under exact polar at any ratio."""
    n, m1, m2 = 96, 24, 16
    g1, base = gaussian(rng, m1, n), gaussian(rng, m2, n)
    worst_polar, worst_ns = 0.0, 0.0
    for rho in (1.0, 1e-2, 1e-4):
        g = np.vstack([g1, rho * base])
        _, t = shares([g1, rho * base])
        worst_polar = max(worst_polar, abs(np.sum(polar(g) ** 2) / (m1 + m2) - 1))
        worst_ns = max(worst_ns, abs(np.sum(newton_schulz(g) ** 2) / np.sum(quintic(t) ** 2) - 1))
    record("C7 unit-RMS scalar: |Q|^2 = rank (polar), sum p^K(t_k)^2 (quintic)", max(worst_polar, worst_ns) < 1e-8,
           f"polar {worst_polar:.1e}, quintic {worst_ns:.1e}")


def negative_controls(rng):
    n = 64
    g1, g2 = gaussian(rng, 4 * n, n), 1e-2 * gaussian(rng, n, n)
    blocks = [g1, g2]
    g = np.vstack(blocks)
    # N1: a step outside the calculus (own-row normalisation) must violate the identity
    own_rows = g / np.linalg.norm(g, axis=1, keepdims=True) * np.sqrt(n / g.shape[0])
    miss = np.max(np.abs(energy(own_rows, blocks) / law(blocks, ONE) - 1))
    record("N1 control: an own-row step violates the share identity", miss > 1.0, f"rel err {miss:.1f} (rejected)")
    # N2: the law with its blocks swapped must miss the executed polar step
    w, _ = shares(blocks)
    swapped = np.max(np.abs(energy(polar(g), blocks) / w[::-1].sum(axis=1) - 1))
    record("N2 control: the law with blocks swapped misses the executed step", swapped > 1.0,
           f"rel err {swapped:.1f} (rejected)")
    # N3: 'each block at its own step' must miss a starved block (tall, gapped)
    own = np.sum(polar(g2) ** 2) / energy(polar(g), blocks)[1]
    record("N3 control: 'own step' misses the starved block (tall, gapped, rho 1e-2)", own > 100,
           f"own / executed = {own:.0f} (rejected)")
    # N4: 'gradient ratio' must miss the spared block (wide)
    h1, h2 = gaussian(rng, 24, 96), 1e-2 * gaussian(rng, 16, 96)
    executed = energy(polar(np.vstack([h1, h2])), [h1, h2])
    ratio = np.sqrt(executed[1] / executed[0]) / (np.linalg.norm(h2) / np.linalg.norm(h1))
    record("N4 control: 'gradient ratio' misses the spared block (wide, rho 1e-2)", ratio > 50,
           f"executed / ratio law = {ratio:.0f} (rejected)")
    # N5: the hard-edge exponent is not the gapped one: the Wishart constant fails for a square heavier block
    s1, s2 = gaussian(rng, 512, 512), 3e-2 * gaussian(rng, 512, 512)
    edge = energy(polar(np.vstack([s1, s2])), [s1, s2])[1] / (3e-2 ** 2 * 512)
    record("N5 control: rho^2 scaling misses the hard-edge block", edge > 10,
           f"|Q_2|^2 / (rho^2 m_2) = {edge:.0f} (rho^1 law rejected)")


def main():
    rng = np.random.default_rng(20261225)
    for check in (check_identity, check_tall, check_wide, check_regimes, check_effective_dimension,
                  check_quintic_vs_polar, check_unit_rms, negative_controls):
        check(rng)
    print(f"{sum(RESULTS)}/{len(RESULTS)} passed")
    return 0 if all(RESULTS) else 1


if __name__ == "__main__":
    sys.exit(main())
