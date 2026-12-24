"""Pieces more than one case writes: JAX updates (jax imported lazily, the engine side has none) and engine text.

A case imports this relatively, which resolves in both interpreters.
"""
NS = (3.4445, -4.7750, 2.0315)      # tensor_engine.newton_schulz's quintic, five steps


def zeros(params):
    import jax.numpy as jnp

    return {k: jnp.zeros_like(x) for k, x in params.items()}


def mlp_mse(p, x, y, sigma, readout):
    """The 3-layer bias-free MLP's mean squared loss; `readout` names its last weight."""
    import jax.numpy as jnp

    h = sigma(x @ p["W0"].T)
    h = sigma(h @ p["W1"].T)
    return jnp.mean((h @ p[readout].T - y) ** 2)


def bias_corrected(m, v, t, b1, b2, eps):
    """Adam's direction at step `t` (from 0), eps outside the root."""
    import jax.numpy as jnp

    c1, c2 = 1 - b1 ** (t + 1), 1 - b2 ** (t + 1)
    return (m / c1) / (jnp.sqrt(v / c2) + eps)


def adam(g, m, v, t, eps, b1=0.9, b2=0.99):
    """One Adam step on a dict of leaves with literal betas: (direction, m, v)."""
    m = {k: b1 * m[k] + (1 - b1) * g[k] for k in g}
    v = {k: b2 * v[k] + (1 - b2) * g[k] ** 2 for k in g}
    return {k: bias_corrected(m[k], v[k], t, b1, b2, eps[k]) for k in g}, m, v


def heavy_ball(g, m, beta):
    """One undamped momentum step on a leaf: (direction, momentum)."""
    m = beta * m + g
    return m, m


def lion(g, m, r1, r2):
    """One Lion step on a leaf, rates r = 1 - beta: (direction, momentum); r1 reads the sign, r2 advances m."""
    import jax.numpy as jnp

    return jnp.sign(m + r1 * (g - m)), m + r2 * (g - m)


def decayed(new, p, lr, wd, form):
    """``new`` with weight decay of the old ``p``: "torch" (lr wd p) or "independent" (wd p)."""
    return new - (lr * wd if form == "torch" else wd) * p


def orthogonalise(g, eps):
    """Five quintic Newton-Schulz steps of g / (||g||_F + eps), on the smaller side, no shape factor."""
    import jax.numpy as jnp

    x = g / (jnp.sqrt(jnp.sum(g ** 2)) + eps)
    tall = x.shape[0] > x.shape[1]
    x = x.T if tall else x
    a, b, c = NS
    for _ in range(5):
        s = x @ x.T
        x = a * x + (b * s + c * s @ s) @ x
    return x.T if tall else x


def muon(g, m, mu, eps):
    """One Nesterov-Muon step on a leaf: (direction, momentum sum)."""
    m = mu * m + g
    return orthogonalise(g + mu * m, eps), m


def issues(derivation) -> str:
    return f"issues={derivation.issues} lazy={derivation.lazy()}"
