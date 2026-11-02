"""The real-ratio VarDim limit certified by `cdc_master_real_ratios` against the TP calculator's GaussianMatrix.

The Lean witness program `VardimReal.tanhSpec` extended by a third instruction, A from class false (columns) to class
true (rows), at the irrational class ratio rho_false / rho_true = sqrt 2 (the Lean witness `tanhRatio`, rho = (sqrt 2, 1)):
  0: A tanh(1)            forward, Z_0 in class true;
  1: A^T tanh(1 + Z_0)    transposed, Z_1 in class false; its reverse history is instruction 0;
  2: A tanh(Z_1)          forward, Z_2 in class true; its reverse history is instruction 1, so gamma_A^-1 = 1 / rho_1
                          and Cov(H_1) = rho_1 E[X_1^2] feed its coefficient, and its hat is correlated with H_0
                          (same oriented class: Cov(H_0, H_2) = E[X_0 X_2]).
The test psi is sum_j tanh(u_j), l1-Lipschitz and sensitive to the variance of every hat, on both classes: class false
holds Z_1, class true holds Z_0 and Z_2.

`Recursion` transcribes `VardimReal.Spec.stage` / `Stage.step` / `Spec.realLimit` (RealRecursion.lean) for any small
program, with Gaussian expectations by Gauss-Hermite quadrature (correlated hats through an eigen-factor of their
covariance). The engine value is the particle mean of `GaussianMatrix`. `LimitModel` cannot express this program: a
graph reuses a weight transposed only in the backward pass, on cotangents, never on a forward tanh of its own output. So
only GaussianMatrix's ratio convention is tested: the engine builds it as `rho = base_out / base_in`
(`tp/program.py`, `GrownMatrix`) and only ever receives that ratio as a float, here the float of rho_true / rho_false =
1/sqrt 2; the claim's recursion is evaluated at exactly rho = (sqrt 2, 1).

Tolerances, fixed from theory before the comparison:
  * quadrature: the integrands are smooth and analytic in a strip (tanh has poles at +-i pi / 2), so the Gauss-Hermite
    error decays geometrically in the node count. NODES gives an error far below the bound; `test_quadrature_converged`
    checks it by comparing with fewer nodes.
  * claim vs a hand derivation (two or one dimensional integrals, no recursion machinery): 1e-9.
  * ratio discrimination: the claim's value on class false at rho = (1, 1) differs from its value at (sqrt 2, 1) by at
    least DISCRIMINATION engine tolerances, so the comparison can tell the ratio apart.
  * engine vs claim: the engine's statistics are smooth functions of particle means (Z-hat is conditionally Gaussian, Z-dot
    a regression slope), so by the delta method the class averages are asymptotically normal about the claim's value
    with variance (grad_T' Sigma_T grad_T + grad_F' Sigma_F grad_F) / N, Sigma the covariance of the per-coordinate
    summands of each class (quadrature) and grad the derivative of the limit statistic with respect to those means
    (autograd through the engine's formulas for the conditioning and the regression, see `_delta_variance`). Averaging S
    seeds divides the variance by S; each of the two class comparisons uses the two-sided normal quantile at
    FALSE_FAILURE_RATE / 2 (Bonferroni). The O(1/N) bias of the ratio estimators is below it by orders.
"""
import math
from dataclasses import dataclass
from statistics import NormalDist
from typing import Callable

import numpy as np
import pytest
import torch

from tensor_engine.gaussian_quadrature import normal_nodes
from tensor_engine.provenance import par_generic
from tensor_engine.tp.gaussian import GaussianMatrix

D = torch.float64
FALSE_FAILURE_RATE = 1e-6
NODES = 80
DISCRIMINATION = 5


@dataclass(frozen=True)
class Instruction:
    """sigma_k phi_k(0, .) of the history (columns of earlier rows of the input class) of a MatMul of `mat` (transposed iff `tr`)."""
    mat: int
    tr: bool
    sigma: float
    phi: Callable[[np.ndarray], np.ndarray]


@dataclass(frozen=True)
class Program:
    source: dict      # matrix -> class of its columns (inputs of the forward use)
    target: dict      # matrix -> class of its rows
    instructions: tuple

    def input_class(self, k):
        i = self.instructions[k]
        return (self.target if i.tr else self.source)[i.mat]

    def output_class(self, k):
        i = self.instructions[k]
        return (self.source if i.tr else self.target)[i.mat]


class Recursion:
    """The Z_VarDim recursion at class sizes rho (`VardimReal.Spec.stage`), expectations by quadrature."""

    def __init__(self, program: Program, rho: dict, nodes: int = NODES):
        self.p, self.rho = program, rho
        self.T = len(program.instructions)
        self.cov, self.coef = np.zeros((self.T, self.T)), np.zeros((self.T, self.T))
        self.z, self.w = normal_nodes(nodes)
        for k in range(self.T):
            self._step(k)

    def _aspect(self, k):
        return self.rho[self.p.output_class(k)] / self.rho[self.p.input_class(k)]

    def _hat_scale(self, k):
        i = self.p.instructions[k]
        return self.rho[self.p.input_class(k)] / self.rho[self.p.source[i.mat]]

    def _same_class(self, k, l):
        a, b = self.p.instructions[k], self.p.instructions[l]
        return a.mat == b.mat and a.tr == b.tr

    def _reverse(self, k, i):
        a, b = self.p.instructions[k], self.p.instructions[i]
        return i < k and a.mat == b.mat and a.tr != b.tr

    def _hats(self, k):
        """Quadrature points of the first k hats and their weights."""
        if k == 0:
            return np.zeros((1, 0)), np.ones(1)
        grid = np.stack(np.meshgrid(*([self.z] * k), indexing="ij"), -1).reshape(-1, k)
        weight = np.prod(np.stack(np.meshgrid(*([self.w] * k), indexing="ij"), -1).reshape(-1, k), axis=1)
        values, vectors = np.linalg.eigh(self.cov[:k, :k])
        return grid @ (vectors * np.sqrt(np.clip(values, 0, None))).T, weight

    def _input(self, z: np.ndarray, i: int) -> np.ndarray:
        """X_i from the rows Z_0.. (columns of z): the history of i's input class, zero elsewhere."""
        ins = self.p.instructions[i]
        history = np.stack([z[:, t] if self.p.output_class(t) == self.p.input_class(i) else np.zeros(len(z))
                            for t in range(i)], -1) if i else np.zeros((len(z), 0))
        return ins.sigma * ins.phi(history)

    def _row(self, h: np.ndarray, length: int) -> np.ndarray:
        z = np.zeros((len(h), length))
        for j in range(length):
            z[:, j] = h[:, j] + sum(self.coef[j, i] * self._input(z, i) for i in range(j))
        return z

    def _step(self, k):
        h, w = self._hats(k)
        z = self._row(h, k)
        x = [self._input(z, i) for i in range(k)]
        x_k = self._input(z, k)
        rev = [i for i in range(k) if self._reverse(k, i)]
        gram = np.array([[w @ (x[i] * x[j]) for j in rev] for i in rev]).reshape(len(rev), len(rev))
        b = np.array([w @ (h[:, i] * x_k) for i in rev])
        a = np.linalg.pinv(gram, rcond=1e-12) @ b / self._aspect(k) if rev else b
        self.coef[k, rev] = a
        for j in range(k + 1):
            if self._same_class(k, j):
                xj = x_k if j == k else x[j]
                self.cov[k, j] = self.cov[j, k] = self._hat_scale(k) * (w @ (x_k * xj))

    def limit(self, c, psi) -> float:
        """E psi(class-c row of the T instructions) over the hats."""
        h, w = self._hats(self.T)
        row = self._row(h, self.T)
        row[:, [k for k in range(self.T) if self.p.output_class(k) != c]] = 0
        return float(w @ psi(row))


RHO = {False: math.sqrt(2), True: 1.0}           # class ratios rho_c of the claim, exactly
RHO_A = RHO[True] / RHO[False]                   # GaussianMatrix rho = n_out / n_in, the float of 1 / sqrt 2
PROGRAM = Program(
    source={0: False}, target={0: True},
    instructions=(Instruction(0, False, 1.0, lambda u: np.tanh(1 + u.sum(-1))),
                  Instruction(0, True, 1.0, lambda u: np.tanh(1 + u.sum(-1))),
                  Instruction(0, False, 1.0, lambda u: np.tanh(u.sum(-1)))))


def _certified(nodes=NODES, rho=RHO):
    recursion = Recursion(PROGRAM, rho, nodes)
    return tuple(recursion.limit(c, lambda u: np.tanh(u).sum(-1)) for c in (False, True))


def _hand_derived():
    """E tanh(Z_1) and E tanh(Z_0) + E tanh(Z_2) from the recursion written out for this program."""
    nodes, weights = normal_nodes(NODES)
    t = math.tanh(1)
    h0 = t * nodes                                              # H_0 ~ N(0, tanh^2 1), X_0 = tanh 1
    x1 = np.tanh(1 + h0)
    m2 = float(weights @ x1 ** 2)
    var1 = RHO_A * m2                                           # Var H_1 = t_{A^T} E X_1^2
    kappa = RHO_A * float(weights @ (h0 * x1)) / t              # gamma_{A^T}^-1 E[H_0 X_1] / E[X_0^2] * X_0
    z1 = math.sqrt(var1) * nodes + kappa                        # Z_1 = H_1 + kappa
    x2 = np.tanh(z1)
    false = float(weights @ x2)
    cov02 = t * false                                           # Cov(H_0, H_2) = E[X_0 X_2]
    var2 = float(weights @ x2 ** 2)
    coef = float(weights @ (math.sqrt(var1) * nodes * x2)) / (RHO_A * m2) # gamma_A^-1 E[H_1 X_2] / E[X_1^2], gamma_A = RHO_A
    slope = cov02 / t ** 2                                      # H_2 = slope H_0 + residual
    resid = math.sqrt(var2 - slope ** 2 * t ** 2)
    true = 0.0
    for n_a, w_a in zip(nodes, weights):                        # H_0 = t n_a
        h = t * n_a
        z2 = slope * h + resid * nodes + coef * math.tanh(1 + h)
        true += w_a * float(weights @ np.tanh(z2)) + w_a * math.tanh(h)
    return false, true


def test_quadrature_converged():
    """The claim's value at NODES against 1.5 x as many nodes."""
    assert _certified() == pytest.approx(_certified(NODES * 3 // 2), abs=1e-9)


def test_recursion_matches_the_hand_derived_values():
    assert _certified() == pytest.approx(_hand_derived(), abs=1e-9)


def _engine_means(particles, seeds):
    """Per seed: mean tanh(Z_1) over class false, mean of tanh(Z_0) + tanh(Z_2) over class true."""
    out = []
    for seed in range(seeds):
        a = GaussianMatrix("A", particles, particles, RHO_A, torch.Generator().manual_seed(seed))
        z0, parity0 = a.apply(math.tanh(1) * torch.ones(particles, 1, dtype=D), {})
        z1, parity1 = a.apply_t(torch.tanh(1 + z0), par_generic(parity0))      # a smooth non-odd map: mixed parity
        z2, _ = a.apply(torch.tanh(z1), par_generic(parity1))
        out.append((torch.tanh(z1).mean().item(), (torch.tanh(z0) + torch.tanh(z2)).mean().item()))
    return np.array(out)


def _covariance(values, weights):
    """Covariance of the rows of `values` under the quadrature `weights`."""
    centred = values - values @ weights[:, None]
    return (centred * weights) @ centred.T


def _delta_variance(nodes: int = NODES):
    """N times the delta-method variance of the engine's two class averages.

    Engine (`GaussianMatrix`) on this program: Z_0 = t u exactly (u iid N(0,1) over class true); Z_1 = g + kappa with g
    iid N(0, rho M2) (M2 = mean X_1^2) and kappa = rho mean(u X_1) / mean(u^2), constant; Z_2 = u p + s xi + beta X_1
    with p = mean X_2, s^2 = mean X_2^2 - p^2 (Z-hat conditioned on the vector A applied before), beta the slope of the
    regression of X_2 on g with an intercept (Z-dot), X_2 = tanh Z_1. Each mean is perturbed by an offset `lam`; the
    gradient at 0 is the influence of that mean, its covariance (quadrature) the summands' covariance.
    """
    z, w = normal_nodes(nodes)
    wt = torch.tensor(np.outer(w, w).ravel(), dtype=D)
    u, xi2 = (torch.tensor(v.ravel(), dtype=D) for v in np.meshgrid(z, z, indexing="ij"))
    xi, wf = torch.tensor(z, dtype=D), torch.tensor(w, dtype=D)
    t = math.tanh(1)

    def summands(lt, lf):
        x1 = torch.tanh(1 + t * u)
        m2, su, q = (wt @ x1 ** 2) + lt[0], (wt @ (u * x1)) + lt[1], 1 + lt[2]
        g = torch.sqrt(RHO_A * m2) * xi
        z1 = g + RHO_A * su / q
        x2 = torch.tanh(z1)
        false = [x2, x2, x2 ** 2, x2 * g, g, g ** 2]                  # tanh(Z_1) and X_2 are both x2
        mf = [wf @ f + lf[i] for i, f in enumerate(false)]
        out_false, p, q2, mxg, mg, mg2 = mf
        beta = (mxg - p * mg) / (mg2 - mg ** 2)
        z2 = u * p + torch.sqrt(q2 - p ** 2) * xi2 + beta * x1
        true = torch.tanh(t * u) + torch.tanh(z2)
        return [x1 ** 2, u * x1, u ** 2, true], false, out_false, wt @ true + lt[3]

    lt, lf = torch.zeros(4, dtype=D, requires_grad=True), torch.zeros(6, dtype=D, requires_grad=True)
    true_s, false_s, out_false, out_true = summands(lt, lf)
    vt, vf = torch.stack(true_s).detach(), torch.stack(false_s).detach()
    variances = []
    for out in (out_false, out_true):
        gt, gf = (g.detach() for g in torch.autograd.grad(out, (lt, lf), retain_graph=True))
        variances.append(float(gt @ _covariance(vt, wt) @ gt + gf @ _covariance(vf, wf) @ gf))
    return np.array(variances)


PARTICLES, SEEDS = 40000, 8


def _tolerance():
    quantile = NormalDist().inv_cdf(1 - FALSE_FAILURE_RATE / 4)
    return quantile * np.sqrt(_delta_variance() / (PARTICLES * SEEDS))


def test_the_ratio_is_discriminated():
    gap = abs(_certified(rho={False: 1.0, True: 1.0})[0] - _certified()[0])
    assert gap >= DISCRIMINATION * _tolerance()[0], (gap, _tolerance())


def test_engine_gaussian_matrix_reproduces_the_certified_values():
    particles, seeds = PARTICLES, SEEDS
    tolerance = _tolerance()
    difference = np.abs(_engine_means(particles, seeds).mean(0) - np.array(_certified()))
    assert (difference <= tolerance).all(), (difference, tolerance)
