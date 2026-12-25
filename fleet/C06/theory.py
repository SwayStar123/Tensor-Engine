"""Frozen predictions of F200-C06 (written before any run): closed forms and a Gaussian grid quadrature only."""
import math

import numpy as np

NODES = np.linspace(-12, 12, 480001)    # a grid with a node at ReLU's kink
WEIGHTS = np.exp(-NODES ** 2 / 2)
WEIGHTS = WEIGHTS / WEIGHTS.sum()


def _silu(h):
    return h / (1 + np.exp(-h))


def _gelu(h):
    return h * 0.5 * (1 + np.vectorize(math.erf)(h / math.sqrt(2)))


ACTIVATIONS = {
    "relu": lambda h: np.maximum(h, 0),
    "gelu": _gelu,
    "silu": _silu,
    "tanh": np.tanh,
    "crelu": lambda h: np.maximum(h, 0) - 1 / math.sqrt(2 * math.pi),
}


def moments(name):
    """(khat, kappa1) of a unit-variance Gaussian pre-activation: khat = (E phi)^2 / E phi^2, kappa1 = (E phi')^2 / E phi^2
    (the slope of the normalised kernel in the input correlation at 0). SwiGLU silu(a) b: khat = 0, kappa1 = khat(silu)."""
    if name == "swiglu":
        return 0.0, moments("silu")[0]
    phi = ACTIVATIONS[name](NODES)
    mean, second = WEIGHTS @ phi, WEIGHTS @ phi ** 2
    slope = WEIGHTS @ (NODES * phi)     # E phi' = E h phi (Stein)
    return float(mean ** 2 / second), float(slope ** 2 / second)


def sign_fresh(k):
    """1/P_eff a sign step shows on a fresh use, white cotangents: (pi/2) k E erf(g sqrt(c/2))^2 = k asin k."""
    return k * math.asin(k)


def sign_batch(k, uses):
    """The in-batch value: the fresh one plus the self term (1 - k)^(3/2) (1 + 2k) / sqrt(1 + k) / uses."""
    return sign_fresh(k) + (1 - k) ** 1.5 * (1 + 2 * k) / math.sqrt(1 + k) / uses


def ratio_fresh(k):
    """The kernel ratio E[z^2 / w] / s on a fresh use, white cotangents: E k^2 g^2 / (k g^2 + 1 - k) <= k^2 (Jensen)."""
    return float(WEIGHTS @ (k * k * NODES ** 2 / (k * NODES ** 2 + 1 - k)))


def sign_shared(k):
    """The fresh sign value when every cotangent row is dominated by a mean shared over the uses (g -> inf): (pi/2) k."""
    return math.pi / 2 * k


if __name__ == "__main__":
    print(f"{'phi':7} {'khat':>7} {'kappa1':>7} {'1/khat^2':>9} {'P_sign':>7} {'P_ratio':>8} {'P_shared':>9}")
    for name in (*ACTIVATIONS, "swiglu"):
        k, kappa = moments(name)
        row = [1 / k ** 2, 1 / sign_fresh(k), 1 / ratio_fresh(k), 1 / sign_shared(k)] if k > 1e-9 else [math.inf] * 4
        print(f"{name:7} {k:7.4f} {kappa:7.4f} {row[0]:9.2f} {row[1]:7.2f} {row[2]:8.2f} {row[3]:9.2f}")
