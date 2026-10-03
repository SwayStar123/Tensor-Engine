"""O(1) constants of unit scaling, computed from the assumed input distribution (never fitted).

The exponent engine says how scales grow; unit scaling also needs the constants, e.g. the RMS of
silu(z) for a unit Gaussian z, so that every tensor can be made exactly unit at init. Assumptions,
stated so a mismatch can be traced: pre-activations are Gaussian; the two inputs of a product are
independent; attention scores at init are i.i.d. Gaussian across keys and values are independent
across positions (causal attention: query t averages over t + 1 keys; unmasked: over all of them).

Correlation across positions: tensors are summarised by (RMS, rho), rho = E<v_t, v_s> / E|v|^2 for
positions t != s (uncentred cosine). Nonlinearities with a non-zero mean create it, attention's
overlapping averages create it, sums mix it; see `act_corr` and `attend_out`.

u-muP fits its attention and gated-SiLU constants empirically; here they are integrals.
"""
from __future__ import annotations

import math
from functools import lru_cache

import numpy as np

from . import claims
from .activations import ACTIVATIONS as REGISTRY
from .activations import numpy_functions

_NODES, _WEIGHTS = np.polynomial.hermite_e.hermegauss(120)     # probabilists' Hermite: E over N(0, 1)
_WEIGHTS = _WEIGHTS / _WEIGHTS.sum()


ACTIVATIONS = numpy_functions()      # name -> numpy function (`activations.ACTIVATIONS`)


def gaussian_mean(f) -> float:
    """E[f(z)] for z ~ N(0, 1), by Gauss-Hermite quadrature."""
    return float(np.dot(_WEIGHTS, f(_NODES)))


def act_rms(fn: str, input_rms: float = 1.0) -> float:
    """RMS of fn(x) for x ~ N(0, input_rms^2). Exact for an activation that declares its second moment
    (`Activation.second_moment_claim`, e.g. relu: claims.ACT_RELU_FORWARD, E[relu(z)^2] = 1 / 2); the others by
    quadrature."""
    claim = REGISTRY[fn].second_moment_claim
    if claim is not None:
        return input_rms * math.sqrt(float(getattr(claims, claim).value("second_moment")))
    f = ACTIVATIONS[fn]
    return math.sqrt(gaussian_mean(lambda z: f(input_rms * z) ** 2))


@lru_cache(maxsize=None)
def _mean_sum_p2(keys: int, score_rms: float, samples: int = 20000) -> float:
    """E[sum_k p_k^2] for p = softmax of `keys` i.i.d. N(0, score_rms^2) scores: a fixed-seed numerical
    integral (Monte Carlo); exact for keys = 1."""
    if keys == 1:
        return 1.0
    rng = np.random.default_rng(0)
    s = rng.standard_normal((samples, keys)) * score_rms
    p = np.exp(s - s.max(axis=1, keepdims=True))
    p /= p.sum(axis=1, keepdims=True)
    return float((p ** 2).sum(axis=1).mean())


def attend_rms(seq_len: int, score_rms: float, value_rms: float = 1.0, mask: str = "causal") -> float:
    """RMS of attention's output for independent values (see `attend_out`)."""
    return attend_out(seq_len, score_rms, value_rms, 0.0, mask=mask)[0]


# 2-D expectations use a dense trapezoid grid: kinks (relu) defeat Gauss-Hermite in 2-D
_N2 = np.linspace(-8.0, 8.0, 801)
_W2 = np.exp(-_N2 ** 2 / 2)
_W2 = _W2 / _W2.sum()


def act_corr(fn: str, input_rms: float, rho: float) -> float:
    """Uncentred correlation E[f(x) f(y)] / E[f(x)^2] of fn at two positions whose Gaussian inputs
    (RMS input_rms) have correlation rho (2-D quadrature)."""
    f = ACTIVATIONS[fn]
    z1, z2 = np.meshgrid(_N2, _N2, indexing="ij")
    w = np.outer(_W2, _W2)
    x = input_rms * z1
    y = input_rms * (rho * z1 + math.sqrt(max(0.0, 1 - rho * rho)) * z2)
    return float((w * f(x) * f(y)).sum() / (w * f(x) ** 2).sum())


@lru_cache(maxsize=None)
def attend_moments(seq_len: int, score_rms: float, mask: str = "causal") -> tuple[np.ndarray, np.ndarray]:
    """(S_t, M_tt') for attention with i.i.d. scores, S_t = E[sum_k p_tk^2] and M_tt' = E[sum_k p_tk p_t'k]
    (different queries' scores are independent). ``mask="causal"``: query t sees itself and t earlier keys,
    so S_t is over t + 1 keys and M_tt' = 1 / (max(t, t') + 1) (they share min(t, t') + 1 keys, each
    weighted 1/(t+1) on average). ``mask="none"``: every query sees all seq_len keys, so S_t is over
    seq_len keys for every t and M_tt' = 1 / seq_len. Any other ``mask`` is a key restriction a primitive noted (a
    hashable object with ``moments(seq_len, score_rms)``, e.g. `primitives.keymask.Visibility`), which gives them."""
    if not isinstance(mask, str):
        return mask.moments(seq_len, score_rms)
    t = np.arange(seq_len)
    if mask == "none":
        S = np.full(seq_len, _mean_sum_p2(seq_len, score_rms))
        return S, np.full((seq_len, seq_len), 1.0 / seq_len)
    if mask != "causal":
        raise ValueError(f"unknown softmax mask {mask!r}")
    S = np.array([_mean_sum_p2(k + 1, score_rms) for k in range(seq_len)])
    return S, 1.0 / (np.maximum(t[:, None], t[None, :]) + 1)


def attend_out(seq_len: int, score_rms: float, value_rms: float, value_rho: float,
               mask: str = "causal") -> tuple[float, float]:
    """(RMS, rho) of attention's output (``mask``: see `attend_moments`) for values with RMS value_rms and
    cross-position correlation value_rho. Per query E|o_t|^2 = r^2 P_t, P_t = (1 - rho) S_t + rho; per pair
    E<o_t, o_t'> = r^2 [(1 - rho) M_tt' + rho]. RMS is over all positions; rho is the mean per-pair
    cosine (what a per-position norm downstream sees), not a ratio of averages: with a causal mask early
    queries average few keys and have much larger norms."""
    S, M = attend_moments(seq_len, round(score_rms, 3), mask)
    power = (1 - value_rho) * S + value_rho
    cross = (1 - value_rho) * M + value_rho
    cos = cross / np.sqrt(power[:, None] * power[None, :])
    n = len(S)
    rho = float((cos.sum() - np.trace(cos)) / (n * (n - 1))) if n > 1 else 1.0
    return value_rms * math.sqrt(float(power.mean())), rho
