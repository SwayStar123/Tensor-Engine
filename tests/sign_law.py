"""P300's finite-width law for a sign step's first move of a matrix's own output (`verify/P300.md` (8), on the
pro-answers branch): for U = sign(G) on a matrix of fan-in n, the RMS of U x over the in-batch inputs x is A with

    A² = n <s> (1 + (2/π)(n − 1)/P_eff),    1/P_eff = mean_i d_iᵀS²d_i / (T <s> d_iᵀS d_i),

S the inputs' Gram over their n coordinates (T in-batch rows, <s> its mean diagonal), d_i output i's cotangents.
Evaluated on each layer's init kernels, with no free constant. Its premise: Gaussian input coordinates, so it is only
approximate where an input is a product or a mixer's output (`FINITE_LAW`)."""
import math

import torch

from tensor_engine.validate import Check, fit

# How far a slope may sit from the law at the checks' sizes: its unmodelled terms (the Gaussian-coordinate premise;
# one draw's Jensen shift). Not derived: the diagnosis's runs put the gap at <= 0.008 on normed inputs and <= 0.03 on
# product and mixer inputs; the law's own model sits at -0.002 (`tests/test_sign_law.py`).
FINITE_LAW = 0.05


def kernels(x: torch.Tensor, grad: torch.Tensor) -> tuple[float, float]:
    """(<s>, 1/P_eff) of one use: inputs ``x`` (..., n), output cotangents ``grad`` (..., m). The sample Gram of n
    Gaussian coordinates adds 1/n to the plug-in 1/P_eff (E S² = (1 + 1/n) Σ² + (tr Σ / n) Σ): removed here."""
    X, D = x.reshape(-1, x.shape[-1]), grad.reshape(-1, grad.shape[-1])
    n = X.shape[1]
    S = X @ X.T / n
    s = float(S.diagonal().mean())
    SD = S @ D                                      # column i: S d_i
    w = (D * SD).sum(0)
    read = w > 0
    if not bool(read.any()):
        raise ValueError("no output has a cotangent the inputs' Gram reads: the law has no P_eff")
    plug_in = float(((SD[:, read] ** 2).sum(0) / w[read]).mean()) / (X.shape[0] * s)
    return s, max((plug_in - 1 / n) / (1 + 1 / n), 0.0)


def action(n: int, s: float, inv_p: float) -> float:
    """A: the RMS of sign(G) x over in-batch x."""
    return math.sqrt(n * s * (1 + 2 / math.pi * (n - 1) * inv_p))


def law_check(name: str, x, measured, law) -> Check:
    """The measured change's slope over log sizes ``x`` against the law's (``measured``, ``law``: sizes x seeds,
    paired by seed); the standard error is the paired differences'."""
    paired = fit(x, [[m / p for m, p in zip(ms, ps, strict=True)] for ms, ps in zip(measured, law, strict=True)], 1)
    predicted = fit(x, law, 1).slope
    return Check("delta", name, predicted, predicted + paired.slope, paired.se, len(measured[0]))
