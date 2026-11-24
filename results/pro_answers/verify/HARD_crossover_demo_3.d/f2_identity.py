"""Focus 2 (numpy): the lr-optimum identity, the impossibility pair, the four-run estimator.

    python f2_identity.py

A  s*(delta) - s_0 = -w.delta + O(|delta|^2), w = H1/1'H1, on random non-quadratic F. Controls: the diagonal share
   H_gg/tr H and the gradient share as weights.
B  the answer's rate-additive pair (parameters as printed in its S2/modes.out, the object under test), by an own
   recursion: matched step-1 statistics, weights, and where the difference comes from.
C  the four-run estimator: its noise against r/(8ab) and its stencil bias on the pair.
"""
import numpy as np
from scipy.optimize import minimize_scalar

STEPS = 128


def schedule():
    """`experiments.release.train._schedule` at 128 steps (2% warmup, cosine to 10%)."""
    warm = max(1, round(STEPS * 0.02))
    t = np.arange(STEPS)
    cosine = 0.1 + 0.9 * (1 + np.cos(np.pi * (t + 1 - warm) / max(1, STEPS - warm))) / 2
    return np.where(t < warm, (t + 1) / warm, cosine)


SCHEDULE = schedule()


def shared_optimum(f, groups, low, high, shift=None):
    shift = np.zeros(groups) if shift is None else shift
    return minimize_scalar(lambda s: f(s + shift), bounds=(low, high), method="bounded", options={"xatol": 1e-12}).x


def hessian(f, at, step=1e-4):
    g = len(at)
    h = np.zeros((g, g))
    for i in range(g):
        for j in range(g):
            e, d = np.eye(g)[i] * step, np.eye(g)[j] * step
            h[i, j] = (f(at + e + d) - f(at + e - d) - f(at - e + d) + f(at - e - d)) / (4 * step * step)
    return h


def part_a():
    print("A  identity on random non-quadratic F (4 groups): max over 6 draws and 5 directions of |shift + w.delta| / eps^2")
    rng = np.random.default_rng(0)
    rows = {eps: [] for eps in (0.2, 0.1, 0.05, 0.025)}
    controls = {"diagonal share": [], "gradient share": [], "identity": []}
    for _ in range(6):
        root = rng.standard_normal((4, 4))
        quad, centre = root @ root.T + np.eye(4), rng.standard_normal(4)
        waves, phases, sizes = rng.standard_normal((5, 4)), rng.uniform(0, 6, 5), 0.3 * rng.standard_normal(5)

        def f(theta):
            d = theta - centre
            return 0.5 * d @ quad @ d + sizes @ np.cos(waves @ theta + phases) + 0.05 * (d**3).sum()

        guess = shared_optimum(f, 4, -6, 6)
        s0 = shared_optimum(f, 4, guess - 1, guess + 1)
        h = hessian(f, np.full(4, s0))
        grad = np.array([(f(np.full(4, s0) + e) - f(np.full(4, s0) - e)) / 2e-5 for e in 1e-5 * np.eye(4)])
        w = h.sum(1) / h.sum()
        for _ in range(5):
            direction = rng.standard_normal(4)
            direction /= np.linalg.norm(direction)
            for eps in rows:
                shift = shared_optimum(f, 4, s0 - 1, s0 + 1, eps * direction) - s0
                rows[eps].append(abs(shift + w @ (eps * direction)) / eps**2)
            shift = shared_optimum(f, 4, s0 - 1, s0 + 1, 0.025 * direction) - s0
            for name, weights in (("identity", w), ("diagonal share", np.diag(h) / np.trace(h)),
                                  ("gradient share", np.abs(grad) / np.abs(grad).sum())):
                controls[name].append(abs(shift + weights @ (0.025 * direction)) / 0.025)
    print("   " + ", ".join(f"eps {eps}: {max(v):.3f}" for eps, v in rows.items()) + "  (flat in eps: second order)")
    print("   relative miss at eps 0.025, median over the 30: "
          + ", ".join(f"{k} {np.median(v):.4f}" for k, v in controls.items()))
    h = np.array([[1.0, -2.0], [-2.0, 5.0]])
    print(f"   T2.3: H = [[1, -2], [-2, 5]], eigenvalues {np.round(np.linalg.eigvalsh(h), 3)}, w = {h.sum(1) / h.sum()}")


def mode_loss(rate, energy, noise):
    """Final 1/2 E e^2 per mode under SGD at base rate ``rate``: q <- q (1 - m)^2 + m^2 noise, m = schedule x rate."""
    q = np.array(energy, float) * np.ones_like(rate)
    for s in SCHEDULE:
        q = q * (1 - s * rate) ** 2 + (s * rate) ** 2 * noise
    return q / 2


PAIR = {"A": (np.array([[0.3477, 0, 0], [0.0298, 0.1291, 1.9235]]), np.array([4.2304, 0.1571, 1.51]),
              np.array([0.5, 0.5, 0.5])),
        "B": (np.array([[0.3477, 0, 0, 0], [0.0298, 0.3018, 0.6672, 1.9953]]),
              np.array([4.2304, 0.0348, 0.258, 1.3743]), np.array([0.5, 0.4113, 0.4113, 0.4113]))}


def pair_loss(key):
    lam, energy, noise = PAIR[key]
    return lambda theta: mode_loss(2.0 ** np.asarray(theta) @ lam, energy, noise).sum()


def part_b():
    print("B  the pair: group 0's step-1 statistics at a common lr, then weights at each network's own optimum")
    found = {}
    for key, (lam, energy, noise) in PAIR.items():
        gain = lam @ energy
        row = lam @ (lam.sum(0) * (energy + noise))
        f = pair_loss(key)
        s0 = shared_optimum(f, 2, -8, 0)
        at = np.full(2, s0)
        h = hessian(f, at, 1e-3)
        c = h.sum()
        shifts = {d: (shared_optimum(f, 2, s0 - 2, s0 + 2, np.array([d, 0.0])) - s0) / -d for d in (0.01, -0.1, 0.1, 0.5)}
        own = lambda s, lam=lam, energy=energy, noise=noise: mode_loss(
            np.array([2.0**s * lam[:, 0].sum()]), energy[:1], noise[:1])[0]
        local = lambda s, own=own: (own(s + 1e-3) - 2 * own(s) + own(s - 1e-3)) / 1e-6 * lam[0, 0] / lam[:, 0].sum()
        found[key] = dict(s0=s0, c=c, w=h.sum(1)[0] / c, row=h.sum(1)[0], local=local)
        print(f"   {key}: gain {gain[0]:.5f}, own curvature {(lam[0]**2 * (energy + noise)).sum():.5f}, own noise "
              f"{(lam[0]**2 * noise).sum():.5f}, gain share {gain[0] / gain.sum():.4f}, row share "
              f"{row[0] / row.sum():.4f}, L0 {energy.sum() / 2:.4f}")
        print(f"      s* {s0:+.4f}, c {c:.5f}, (H1)_0 {h.sum(1)[0]:.5f}, w_0 {h.sum(1)[0] / c:.4f}; direct shift per "
              "unit delta: " + ", ".join(f"{v:.4f} (delta {d:+g})" for d, v in shifts.items()))
    a, b = found["A"], found["B"]
    print(f"   where the gap is: group 0's own mode curvature (its share of the mode's rate times the mode's curvature, a "
          f"function of the shared lr alone, identical in A and B) at s*_A {a['local'](a['s0']):.5f} = (H1)_0 of A, at "
          f"s*_B {b['local'](b['s0']):.5f} = (H1)_0 of B; control at one common lr: {a['local'](-2.5):.5f} / "
          f"{b['local'](-2.5):.5f}")


def part_c():
    print("C  four-run estimator (H1)_g = [L++ - L+- - L-+ + L--]/(4ab), w = (H1)_g / c")
    print("   stencil bias on the pair (no noise): w_0 at a = b = 1/8, 1/4, 1/2, 1, with c exact [c by the same step's "
          "3-point stencil]")
    for key in PAIR:
        f = pair_loss(key)
        s0 = shared_optimum(f, 2, -8, 0)
        cells, exact = [], hessian(f, np.full(2, s0), 1e-3).sum()
        for step in (0.125, 0.25, 0.5, 1.0):
            at, e = np.full(2, s0), np.array([step, 0.0])
            mixed = (f(at + step + e) - f(at + step - e) - f(at - step + e) + f(at - step - e)) / (4 * step * step)
            c = (f(at + step) - 2 * f(at) + f(at - step)) / step**2
            cells.append(f"{mixed / exact:.3f} [{mixed / c:.3f}]")
        print(f"      {key}: " + ", ".join(cells))
    rng = np.random.default_rng(1)
    kappa, grid, w_true = 4.0, 0.5, 0.17
    h = kappa * np.array([[w_true * 0.6, w_true * 0.4], [w_true * 0.4, 1 - 1.4 * w_true]])
    for r in (0.1, 0.3):
        sigma = r * kappa * grid**2
        for a in (0.5,):
            corners = np.array([[1, 1], [1, -1], [-1, 1], [-1, -1]]) * a
            theta = corners[:, :1] * np.ones(2) + np.stack([corners[:, 1], 0 * corners[:, 1]], 1)
            clean = 0.5 * np.einsum("ki,ij,kj->k", theta, h, theta)
            draws = clean + sigma * rng.standard_normal((200000, 4))
            est = (draws @ np.array([1, -1, -1, 1])) / (4 * a * a) / kappa
            print(f"   quadratic, w = {w_true}, r = {r}, a = b = {a}: mean {est.mean():.4f}, per-seed sd {est.std():.4f} "
                  f"(r/(8ab) = {r / (8 * a * a):.4f}); seeds for 2 se <= 0.17: {int(np.ceil((2 * est.std() / 0.17) ** 2))}, "
                  f"for se <= 0.05: {int(np.ceil((est.std() / 0.05) ** 2))}")


if __name__ == "__main__":
    np.set_printoptions(linewidth=150)
    part_a()
    part_b()
    part_c()
