"""F200-T29: numpy check of the general readout-coherence rules of fleet/T29/REPORT.md (numpy only, ~10 s).

R1 pairing identity, R2 trace law, R3 generic constants, R4 attainment step; each with a negative control.
Run: python fleet/T29/check_readout_coherence.py
"""
import itertools

import numpy as np

ACTS = {
    "tanh": (np.tanh, lambda h: 1 - np.tanh(h) ** 2),
    "witness": (lambda h: 1 - np.logaddexp(0.0, -h), lambda h: 1 / (1 + np.exp(h))),     # 1 + logsigmoid
    "gelu_like": (lambda h: h / (1 + np.exp(-1.702 * h)),
                  lambda h: 1 / (1 + np.exp(-1.702 * h)) + 1.702 * h * np.exp(-1.702 * h) / (1 + np.exp(-1.702 * h)) ** 2),
}
# cotangents dl/df of losses on a (batch, outputs) array: bounded on bounded outputs
LOSSES = {
    "square": lambda f, y: f - y,
    "huber": lambda f, y: np.clip(f - y, -0.5, 0.5),
    "logistic": lambda f, y: -y / (1 + np.exp(y * f)),
    "softmax_ce": lambda f, y: np.exp(f) / np.exp(f).sum(1, keepdims=True) - (y == y.max(1, keepdims=True)),
}
TRANSFORMS = {      # update direction T(G); descent: <G, T(G)> > 0 whenever G != 0
    "sgd": lambda g: g,
    "sign": np.sign,
    "normalised": lambda g: g / np.sqrt((g ** 2).mean()),
    "adam_first_step": lambda g: g / (np.abs(g) + np.sqrt((g ** 2).mean())),
    "spectral": lambda g: (lambda u, s, vt: u @ vt)(*np.linalg.svd(g, full_matrices=False)),
}


def features(ws, inputs, phi):
    """Last hidden activations (batch, n) of a bias-free MLP with hidden matrices ``ws``, and every layer's (h, a)."""
    a, trace = inputs, []
    for w in ws:
        h = a @ w.T
        trace.append((h, a))
        a = phi(h)
    return a, trace


def upstream_gradients(ws, w_out, inputs, act, cotangent):
    """dL/dV for every hidden matrix V, the cotangent g = dl/df at init, and the features."""
    phi, dphi = ACTS[act]
    x, trace = features(ws, inputs, phi)
    g = cotangent(x @ w_out.T)
    back, grads = g @ w_out, []
    for (h, a), w in zip(reversed(trace), reversed(ws)):
        back = back * dphi(h)
        grads.append(back.T @ a)
        back = back @ w
    return grads[::-1], g, x


def r1_pairing(rng, planted=False):
    """g . W Dx[dV] = -sum_V eta_V <grad_V, T_V(grad_V)> exactly, at any init scale, loss, batch and descent transform."""
    errors = []
    for act, loss, transform, depth in itertools.product(ACTS, LOSSES, TRANSFORMS, (1, 2, 3)):
        n, d, p, batch = 24, 5, 3, 4
        scales = np.exp(rng.uniform(-2, 2, depth + 1))        # any init scale, the readout's included
        sizes = [(n, d)] + [(n, n)] * (depth - 1)
        ws = [s * rng.standard_normal(size) / np.sqrt(size[1]) for s, size in zip(scales, sizes)]
        w_out = scales[-1] * rng.standard_normal((p, n)) / np.sqrt(n)
        inputs = rng.standard_normal((batch, d))
        y = np.sign(rng.standard_normal((batch, p)))
        grads, g, _ = upstream_gradients(ws, w_out, inputs, act, lambda f: LOSSES[loss](f, y))
        etas = np.exp(rng.uniform(-1, 1, depth))
        steps = [-eta * TRANSFORMS[transform](grad) for eta, grad in zip(etas, grads)]
        dx = np.zeros_like(inputs)      # Dx[dV]: the features' directional derivative, forward mode
        a = inputs
        for w, step in zip(ws, steps):
            h = a @ w.T
            dx = ACTS[act][1](h) * (dx @ w.T + a @ step.T)
            a = ACTS[act][0](h)
        coherent = (g * (dx @ w_out.T)).sum()
        pairing = sum((grad * step).sum() for grad, step in zip(grads, steps))
        if planted:     # the fault: the pairing read with the gradient at the readout's CLT part only (a fresh W)
            fresh = scales[-1] * rng.standard_normal((p, n)) / np.sqrt(n)
            pairing = sum((grad * step).sum() for grad, step in
                          zip(upstream_gradients(ws, fresh, inputs, act, lambda f: g)[0], steps))
        assert planted or pairing < 0, (act, loss, transform, depth)
        errors.append(abs(coherent - pairing) / abs(pairing))
    return max(errors), min(errors)


def r2_trace_law(rng, n, dependent=False):
    """SGD, scalar readout, x = phi(W_h phi(w_in)): Z K Z^T = |J^T Z|^2 against tr K, in units of sqrt 2 |K|_F."""
    phi, dphi = ACTS["tanh"]
    w_in, w_h = rng.standard_normal(n), rng.standard_normal((n, n)) / np.sqrt(n)
    a1, d1 = phi(w_in), dphi(w_in)
    d2 = dphi(w_h @ a1)
    kernel = (d2[:, None] * ((a1 @ a1) * np.eye(n) + (w_h * d1 ** 2) @ w_h.T)) * d2     # K = J J^T over W_h and w_in
    z = rng.standard_normal(n)
    if dependent:       # negative control: a readout built from K (its top eigenvector), as a reused matrix could be
        z = np.sqrt(n) * np.linalg.eigh(kernel)[1][:, -1]
    return (z @ kernel @ z - np.trace(kernel)) / (np.sqrt(2) * np.linalg.norm(kernel)), np.linalg.norm(kernel) / np.trace(kernel)


def coefficient(act, c_hidden, n=2048, seed=0, c_in=5.0, init_in=0.3, init_out=1.0, cotangent=lambda f: f - 1,
                rotate=False):
    """(1/n) sum_j Z_out,j (phi(h') - phi(h))_j after one normalised-SGD step c n^mu G / rms(G) of the k = 2 MLP on
    x = 1 at the mu-P exponents (init: 0, -1/2, -1; step: 0, -1), the reading of tests/test_readout_coherence.py.
    ``rotate``: each step is replaced by an equal-norm direction orthogonal to its gradient (not a descent step)."""
    rng = np.random.default_rng(seed)
    phi = ACTS[act][0]
    z_in, z_h, z_out = rng.standard_normal((n, 1)), rng.standard_normal((n, n)), rng.standard_normal((1, n))
    ws, w_out = [init_in * z_in, z_h / np.sqrt(n)], init_out * z_out / n
    grads, _, before = upstream_gradients(ws, w_out, np.ones((1, 1)), act, cotangent)
    moved = []
    for w, grad, size in zip(ws, grads, (c_in, c_hidden / n)):
        direction = grad / np.sqrt((grad ** 2).mean())
        if rotate:
            other = rng.standard_normal(grad.shape)
            other -= (other * direction).sum() / (direction ** 2).sum() * direction
            direction = other / np.sqrt((other ** 2).mean())
        moved.append(w - size * direction)
    return float((z_out * (features(moved, np.ones((1, 1)), phi)[0] - before)).mean())


def onset(nonzero_init, cotangent_live=True, product=max, cap=50):
    """R4's recurrence on a chain a_l = phi(W_l a_(l-1)) (phi(0) = 0), readout last: the least fixed point of
    tau(a_l) = max(tau(a_(l-1)), tau(W_l)), tau(c_(l-1)) = max(tau(c_l), tau(W_l)), tau(W_l) = 0 if nonzero at init
    else 1 + max(tau(a_(l-1)), tau(c_l)); tau(q) = the number of steps after which q is nonzero (cap: never)."""
    depth = len(nonzero_init)
    current = [0] * depth
    for _ in range(cap + 1):
        a = [0]
        for l in range(depth):
            a.append(min(cap, product(a[-1], current[l])))
        c = [0 if cotangent_live else cap]
        for l in reversed(range(depth)):
            c.append(min(cap, product(c[-1], current[l])))
        c = c[::-1]         # c[l + 1]: the cotangent at layer l's output
        new = [0 if nonzero_init[l] else min(cap, 1 + product(a[l], c[l + 1])) for l in range(depth)]
        if new == current:
            break
        current = new
    return [None if t >= cap else t for t in current]


def simulated_onset(nonzero_init, transform, cotangent, steps=6, n=16, seed=0):
    """The number of steps after which each matrix of the chain is nonzero in an executed run (None: never)."""
    rng = np.random.default_rng(seed)
    sizes = [(n, 3)] + [(n, n)] * (len(nonzero_init) - 2) + [(1, n)]
    ws = [live * rng.standard_normal(size) / np.sqrt(size[1]) for live, size in zip(nonzero_init, sizes)]
    inputs = rng.standard_normal((2, 3))
    first = [0 if live else None for live in nonzero_init]
    for t in range(1, steps + 1):
        grads, g, x = upstream_gradients(ws[:-1], ws[-1], inputs, "tanh", cotangent)
        grads.append(g.T @ x)
        ws = [w - 0.1 * (TRANSFORMS[transform](grad) if np.any(grad) else grad) for w, grad in zip(ws, grads)]
        first = [t if seen is None and np.any(w) else seen for seen, w in zip(first, ws)]
    return first


def main():
    rng = np.random.default_rng(29)

    worst, _ = r1_pairing(rng)
    assert worst < 1e-10, worst
    _, control = r1_pairing(rng, planted=True)
    assert control > 0.1, control
    print(f"R1 pairing identity: {len(ACTS) * len(LOSSES) * len(TRANSFORMS) * 3} cases, worst relative error "
          f"{worst:.1e}, every pairing < 0; planted (CLT reading of W) off by at least {control:.2f} in every case: caught")

    for n in (256, 1024, 2048):
        zs = [r2_trace_law(np.random.default_rng(seed), n) for seed in range(6)]
        assert max(abs(z) for z, _ in zs) < 4, zs
        ratio = zs[0][1]
        dependent = r2_trace_law(np.random.default_rng(0), n, dependent=True)[0]
        assert dependent > 5, dependent     # the null: unit variance, |z| < 4
        print(f"R2 trace law n={n}: max |z| {max(abs(z) for z, _ in zs):.2f} over 6 seeds, |K|_F / tr K = {ratio:.3f}; "
              f"readout built from K: z = {dependent:.1f}: caught")

    grid = np.concatenate([np.linspace(0.05, 1, 6), np.linspace(1.5, 12, 22)])
    witness = np.array([coefficient("witness", c) for c in grid])
    tanh = np.array([coefficient("tanh", c) for c in grid])
    crossings = np.flatnonzero(np.diff(np.sign(witness)))
    assert witness[0] > 0 and tanh.min() > 0.05          # -sign l'(f0) = +1 near c = 0, the R1 sign
    assert len(crossings) == 1, crossings
    lo, hi = grid[crossings[0]], grid[crossings[0] + 1]
    for _ in range(30):     # the isolated zero: bisection
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if coefficient("witness", mid) > 0 else (lo, mid)
    print(f"R3 generic constants: witness coefficient > 0 on c_h <= {grid[crossings[0]]:.2f}, one isolated zero at "
          f"c_h = {lo:.3f} (findings 2026-10-31: 3.11), < 0 beyond; tanh > {tanh.min():.2f} on the whole grid")
    base = coefficient("tanh", 1.0)
    for init_out, name in itertools.product((0.01, 1.0, 100.0), ("huber", "logistic", "square")):
        y = np.ones((1, 1))
        value = coefficient("tanh", 1.0, init_out=init_out, cotangent=lambda f: LOSSES[name](f, y))
        assert abs(value - base) < 1e-9 * abs(base), (init_out, name, value, base)
    flipped = coefficient("tanh", 1.0, cotangent=lambda f: 1 - f)
    assert abs(flipped + base) < 0.5 * abs(base) and flipped < 0
    print(f"R3 scale-invariant step: coefficient {base:.4f} identical over readout init 0.01 / 1 / 100 and three "
          f"losses; flipped cotangent: {flipped:.4f}")
    small = [(coefficient("tanh", 0.05, seed=s, c_in=0.05), coefficient("tanh", 0.05, seed=s, c_in=0.05, rotate=True))
             for s in range(8)]
    assert all(a > 0 for a, _ in small)
    signs = {np.sign(b) for _, b in small}
    assert signs == {-1.0, 1.0} and max(abs(b) for _, b in small) < 0.2 * min(a for a, _ in small)
    print(f"R3 negative control (steps orthogonal to their gradients, 8 seeds): descent coefficients "
          f"{min(a for a, _ in small):.4f}..{max(a for a, _ in small):.4f} all > 0; rotated "
          f"{min(b for _, b in small):+.5f}..{max(b for _, b in small):+.5f}, both signs: no coherence")

    live = lambda f: f - 1.0
    cases = {"standard": (1, 1, 1), "zero readout": (1, 1, 0), "zero hidden before the readout": (1, 0, 1),
             "zero hidden and zero readout": (1, 0, 0), "two zero hidden": (1, 0, 0, 1), "zero first": (0, 1, 1)}
    for name, init in cases.items():
        predicted = onset(init)
        for transform in ("sgd", "sign"):
            assert simulated_onset(init, transform, live) == predicted, (name, transform, predicted)
        print(f"R4 onset {name}: tau = {predicted} (SGD and sign runs agree)")
    assert onset((1, 1, 0), cotangent_live=False) == [0, 0, None]
    assert simulated_onset((1, 1, 0), "sgd", lambda f: f) == [0, 0, None]        # l'(f0) = 0 at a zero readout: dead
    wrong = [name for name, init in cases.items() if onset(init, product=min) != simulated_onset(init, "sgd", live)]
    assert wrong, wrong
    print(f"R4 negative controls: l'(f0) = 0 at a zero readout never starts (rule and run); the recurrence with "
          f"products read as min mispredicts {len(wrong)} of {len(cases)} cases: caught")
    print("PASS")


if __name__ == "__main__":
    main()
