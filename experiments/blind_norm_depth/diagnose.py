"""Blind check, normalisation and depth: root-cause attributions of the mismatches `report.py` lists, each a
closed-form or quadrature number next to the engine's.

python experiments/blind_norm_depth/diagnose.py"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
from scipy.special import gammaln
from scipy.stats import binom

sys.path.insert(0, str(Path(__file__).parent))

import engine                 # noqa: E402
import theory                 # noqa: E402
from cases import Case        # noqa: E402


def chi_mean(k: int) -> float:
    return math.sqrt(2) * math.exp(gammaln((k + 1) / 2) - gammaln(k / 2)) if k else 0.0


def gain_into_activation() -> None:
    """A gain read by a pointwise activation: G_j = Sum_u e_uj phi'(a_uj) a_uj. The engine multiplies the moments of
    the signal phi'(a) e and of the input a as if independent; they share the coordinate a_uj."""
    x, w = np.polynomial.hermite_e.hermegauss(120)
    w = w / w.sum()
    print("\n[1] a norm gain read by a pointwise activation (one use; per-coordinate moments, a ~ N(0, 1))")
    for name, d in (("tanh", lambda a: 1 - np.tanh(a) ** 2), ("relu", lambda a: (a > 0).astype(float))):
        joint2, split2 = (w * (d(x) * x) ** 2).sum(), (w * d(x) ** 2).sum() * (w * x ** 2).sum()
        joint1, split1 = (w * np.abs(d(x) * x)).sum(), (w * np.abs(d(x))).sum() * (w * np.abs(x)).sum()
        print(f"  {name}: E[(phi' a)^2] = {joint2:.4f} vs E[phi'^2] E[a^2] = {split2:.4f} (SGD gain x{split2 / joint2:.3f});"
              f" E|phi' a| = {joint1:.4f} vs E|phi'| E|a| = {split1:.4f} (Adam gain x{split1 / joint1:.3f})")


def cross_use_cotangents(batch: int = 4, classes: int = 4) -> None:
    """Adam: given the targets, two uses' backward signals are correlated through the shared readout,
    Cov = sigma^2 <l_u, l_u'>, zero only on average; E|G| is concave in the conditional variance."""
    rng = np.random.default_rng(0)
    draws = 1_000_000
    t = rng.integers(0, classes, (draws, batch))
    ell = (1 / classes - (t[:, :, None] == np.arange(classes))) / batch
    lam = ell @ ell.transpose(0, 2, 1)
    diag = np.einsum("duu->du", lam)
    print(f"\n[2] E|G_ij| with the uses' cotangents read as independent, over the law given the targets "
          f"(B = {batch}, V = {classes}, uniform softmax, distinct inputs)")
    for name, f in (("constant input (a bias)", np.ones_like), ("Gaussian input", lambda z: z), ("tanh input", np.tanh),
                    ("relu input", lambda z: np.maximum(z, 0))):
        x = f(rng.standard_normal((draws, batch)))
        full = np.sqrt(np.einsum("du,duv,dv->d", x, lam, x).clip(min=0)).mean()
        independent = np.sqrt((x * x * diag).sum(1)).mean()
        print(f"  {name}: independent / correct = {independent / full:.4f}")
    print(f"  a bias, B -> infinity: sqrt(V - 1) / chi_mean(V - 1) = "
          f"{math.sqrt(classes - 1) / chi_mean(classes - 1):.4f} (the effect does not vanish with the batch)")


def relu_zeros(batch: int = 4) -> None:
    """Adam's step has one unit entry per NONZERO gradient entry; a relu column (row) is exactly zero where the unit
    is off at every use."""
    pmf = binom.pmf(np.arange(batch + 1), batch, 0.5)
    exact = math.sqrt(2) * sum(p * chi_mean(m) for m, p in enumerate(pmf))
    shape = batch / 5.0             # the engine's Gamma match: unit-mean energies of variance kurt - 1 = 5
    matched = math.sqrt(5) * math.exp(gammaln(shape + 0.5) - gammaln(shape))
    print(f"\n[3] relu inputs at B = {batch} independent uses")
    print(f"  P(column identically zero) = 2^-B = {pmf[0]:.4f}: step norm sqrt(1 - 2^-B) = {math.sqrt(1 - pmf[0]):.4f} "
          "of the engine's (which counts every entry)")
    print(f"  E sqrt(Sum_u relu(z_u)^2) / rms: exact binomial mixture of chi means {exact:.4f}; "
          f"Gamma-matched (`gamma_root`) {matched:.4f} (x{matched / exact:.4f})")


def attributed(case: Case, n: int = 256, depth: int = 4, batch: int = 4) -> None:
    law = theory.constants(case, n, depth, batch=batch)
    independent = theory.constants(case, n, depth, batch=batch, independent_uses=True)
    shipped = engine.first_step(case, "adam", n, depth, batch)
    print(f"\n[4] {case.label}, n = {n}, L = {depth}, B = {batch}: Adam gain of layer 0")
    for key in sorted(k for k in law if k[0] == "gain" and k[1] == "adam" and k[3] == 0):
        name = key[2]
        print(f"  {name:7s} limit law {law[key]:.4f}   with independent uses {independent[key]:.4f}   "
              f"engine {shipped['gain', name, 0]:.4f}   engine / law {shipped['gain', name, 0] / law[key]:.3f}   "
              f"independent / law {independent[key] / law[key]:.3f}")


if __name__ == "__main__":
    gain_into_activation()
    cross_use_cotangents()
    relu_zeros()
    attributed(Case(gain=True, bias=True))
    attributed(Case(norm="layer", gain=True, bias=True, branch="two", act="relu", alpha="1/2"))
    attributed(Case(gain=True, bias=True), batch=1)
