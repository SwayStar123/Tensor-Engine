"""The real-ratio VarDim limit certified by `cdc_master_real_ratios` against the TP calculator's GaussianMatrix.

The Lean witness program `VardimReal.tanhSpec` extended by a third instruction, A from class false (columns) to class
true (rows), at the irrational class ratio rho_false / rho_true = sqrt 2 (the Lean witness `tanhRatio`, rho = (sqrt 2, 1)):
  0: A tanh(1)            forward, Z_0 in class true;
  1: A^T tanh(1 + Z_0)    transposed, Z_1 in class false; its reverse history is instruction 0;
  2: A tanh(Z_1)          forward, Z_2 in class true; its reverse history is instruction 1, so gamma_A^-1 = 1 / rho_1
                          and Cov(H_1) = rho_1 E[X_1^2] feed its coefficient, and its hat is correlated with H_0
                          (same oriented class: Cov(H_0, H_2) = E[X_0 X_2]).
Three test psi (class false holds Z_1, class true holds Z_0 and Z_2; off-class columns of the row are zeroed):
  * tanh: sum_j tanh(u_j) over a class, l1-Lipschitz and sensitive to the variance of every hat (both classes);
  * energy: sum_j u_j^2 over a class, pseudo-Lipschitz of degree 1: the mean square of a coordinate, the second moment
    the TP calculator reads (a variance of a pre-activation and RMS rescaling), both classes;
  * cross: u_0 u_2 on class true, the Gram entry E[Z_0 Z_2] (`GaussianMatrix`'s E[x x']), covered by the Lean
    `netsor_master_vardim_real_cross`; class false has no such statistic.

The claim's evaluator (`claims/vardim_recursion.py`, `CDC_MASTER_REAL_RATIOS.evaluate`) transcribes
`VardimReal.Spec.stage` / `Stage.step` / `Spec.realLimit` (RealRecursion.lean) for any small program, by
Gauss-Hermite quadrature. The engine value is the particle mean of `GaussianMatrix`. `LimitModel` cannot express
this program: a graph reuses a weight transposed only in the backward pass, on cotangents, never on a forward tanh of
its own output. So only GaussianMatrix's ratio convention is tested: the engine builds it as `rho = base_out /
base_in` (`tp/program.py`, `GrownMatrix`; checked on rectangular graphs by
`test_claims_vardim.py::test_rectangular_graph_fanin_and_dimension_ratios`) and only ever receives that ratio as a
float, here the float of rho_true / rho_false = 1/sqrt 2; the claim's recursion is evaluated at exactly
rho = (sqrt 2, 1).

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
    seeds divides the variance by S; each of the N = 5 comparisons (tanh 2 classes, energy 2, cross 1) is two-sided at
    FALSE_FAILURE_RATE / N (Bonferroni; the other statistics only change the summand covariances and the gradient,
    both computed by the same code). The O(1/N_particles) bias of the ratio estimators is below it by orders.
  * ratio control: the claim's value at a wrong ratio, the commensurate (1, 1) and the inverted (1, sqrt 2), differs
    from its value at RHO by at least DISCRIMINATION engine tolerances on some compared class, so the engine comparison
    can reject a wrong ratio. Claim against claim, hence deterministic and outside the Bonferroni budget.
"""
import functools
import math
from typing import Callable, NamedTuple
from statistics import NormalDist

import numpy as np
import pytest
import torch

from tensor_engine.claims import CDC_MASTER_REAL_RATIOS
from tensor_engine.claims.vardim_recursion import Instruction, Program
from tensor_engine.gaussian_quadrature import normal_nodes
from tensor_engine.provenance import par_generic
from tensor_engine.tp.gaussian import GaussianMatrix

D = torch.float64
FALSE_FAILURE_RATE = 1e-6
NODES = 80
DISCRIMINATION = 5


class Statistic(NamedTuple):
    """psi on a row of the T = 3 instructions, and the same statistic on class false (z1) and class true (z0, z2).

    `false` / `true` take the array module (numpy or torch) first; `classes` are the compared classes.
    """
    psi: Callable
    false: Callable
    true: Callable
    classes: tuple


def _summed(name):
    return Statistic(lambda u: getattr(np, name)(u).sum(-1), lambda xp, z1: getattr(xp, name)(z1),
                     lambda xp, z0, z2: getattr(xp, name)(z0) + getattr(xp, name)(z2), (0, 1))


STATISTICS = {"tanh": _summed("tanh"), "energy": _summed("square"),
              "cross": Statistic(lambda u: u[..., 0] * u[..., 2], lambda xp, z1: 0 * z1,
                                 lambda xp, z0, z2: z0 * z2, (1,))}
COMPARISONS = sum(len(s.classes) for s in STATISTICS.values())


RHO = {False: math.sqrt(2), True: 1.0}           # class ratios rho_c of the claim, exactly
RHO_A = RHO[True] / RHO[False]                   # GaussianMatrix rho = n_out / n_in, the float of 1 / sqrt 2
PROGRAM = Program(
    source={0: False}, target={0: True},
    instructions=(Instruction(0, False, 1.0, lambda u: np.tanh(1 + u.sum(-1))),
                  Instruction(0, True, 1.0, lambda u: np.tanh(1 + u.sum(-1))),
                  Instruction(0, False, 1.0, lambda u: np.tanh(u.sum(-1)))))


def _certified(statistic="tanh", nodes=NODES, rho=RHO):
    psi = STATISTICS[statistic].psi
    return tuple(CDC_MASTER_REAL_RATIOS.evaluate(program=PROGRAM, rho=rho, c=c, psi=psi, nodes=nodes)
                 for c in (False, True))


def _hand_derived(stat):
    """The statistic's class false and class true values from the recursion written out for this program."""
    nodes, weights = normal_nodes(NODES)
    t = math.tanh(1)
    h0 = t * nodes                                              # H_0 ~ N(0, tanh^2 1), X_0 = tanh 1
    x1 = np.tanh(1 + h0)
    m2 = float(weights @ x1 ** 2)
    var1 = RHO_A * m2                                           # Var H_1 = t_{A^T} E X_1^2
    kappa = RHO_A * float(weights @ (h0 * x1)) / t              # gamma_{A^T}^-1 E[H_0 X_1] / E[X_0^2] * X_0
    z1 = math.sqrt(var1) * nodes + kappa                        # Z_1 = H_1 + kappa
    x2 = np.tanh(z1)
    mean2 = float(weights @ x2)
    cov02 = t * mean2                                           # Cov(H_0, H_2) = E[X_0 X_2]
    var2 = float(weights @ x2 ** 2)
    coef = float(weights @ (math.sqrt(var1) * nodes * x2)) / (RHO_A * m2)  # gamma_A^-1 E[H_1 X_2] / E[X_1^2]
    slope = cov02 / t ** 2                                      # H_2 = slope H_0 + residual
    resid = math.sqrt(var2 - slope ** 2 * t ** 2)
    true = 0.0
    false = float(weights @ stat.false(np, z1))
    for n_a, w_a in zip(nodes, weights):                        # H_0 = t n_a
        h = t * n_a
        z2 = slope * h + resid * nodes + coef * math.tanh(1 + h)
        true += w_a * float(weights @ stat.true(np, h, z2))
    return false, true


@pytest.mark.parametrize("statistic", STATISTICS)
def test_quadrature_converged(statistic):
    """The claim's value at NODES against 1.5 x as many nodes."""
    assert _certified(statistic) == pytest.approx(_certified(statistic, NODES * 3 // 2), abs=1e-9)


@pytest.mark.parametrize("statistic", STATISTICS)
def test_recursion_matches_the_hand_derived_values(statistic):
    assert _certified(statistic) == pytest.approx(_hand_derived(STATISTICS[statistic]), abs=1e-9)


@functools.cache
def _engine_means(statistic):
    """Per seed: the statistic's mean over class false and over class true."""
    stat = STATISTICS[statistic]
    out = []
    for seed in range(SEEDS):
        a = GaussianMatrix("A", PARTICLES, PARTICLES, RHO_A, torch.Generator().manual_seed(seed))
        z0, parity0 = a.apply(math.tanh(1) * torch.ones(PARTICLES, 1, dtype=D), {})
        z1, parity1 = a.apply_t(torch.tanh(1 + z0), par_generic(parity0))      # a smooth non-odd map: mixed parity
        z2, _ = a.apply(torch.tanh(z1), par_generic(parity1))
        out.append((stat.false(torch, z1).mean().item(), stat.true(torch, z0, z2).mean().item()))
    return np.array(out)


def _covariance(values, weights):
    """Covariance of the rows of `values` under the quadrature `weights`."""
    centred = values - values @ weights[:, None]
    return (centred * weights) @ centred.T


def _delta_variance(statistic, nodes: int = NODES):
    """N times the delta-method variance of the engine's two class averages.

    Engine (`GaussianMatrix`) on this program: Z_0 = t u exactly (u iid N(0,1) over class true); Z_1 = g + kappa with g
    iid N(0, rho M2) (M2 = mean X_1^2) and kappa = rho mean(u X_1) / mean(u^2), constant; Z_2 = u p + s xi + beta X_1
    with p = mean X_2, s^2 = mean X_2^2 - p^2 (Z-hat conditioned on the vector A applied before), beta the slope of the
    regression of X_2 on g with an intercept (Z-dot), X_2 = tanh Z_1. Each mean is perturbed by an offset `lam`; the
    gradient at 0 is the influence of that mean, its covariance (quadrature) the summands' covariance.
    """
    stat = STATISTICS[statistic]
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
        false = [stat.false(torch, z1), x2, x2 ** 2, x2 * g, g, g ** 2]    # statistic, then the means X_2 is built from
        mf = [wf @ v + lf[i] for i, v in enumerate(false)]
        out_false, p, q2, mxg, mg, mg2 = mf
        beta = (mxg - p * mg) / (mg2 - mg ** 2)
        z2 = u * p + torch.sqrt(q2 - p ** 2) * xi2 + beta * x1
        true = stat.true(torch, t * u, z2)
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


def _tolerance(statistic):
    quantile = NormalDist().inv_cdf(1 - FALSE_FAILURE_RATE / (2 * COMPARISONS))   # two-sided at FALSE_FAILURE_RATE / N
    return quantile * np.sqrt(_delta_variance(statistic) / (PARTICLES * SEEDS))[list(STATISTICS[statistic].classes)]


def _compared(statistic, values):
    return np.asarray(values)[list(STATISTICS[statistic].classes)]


@pytest.mark.parametrize("statistic", STATISTICS)
def test_engine_gaussian_matrix_reproduces_the_certified_values(statistic):
    difference = np.abs(_compared(statistic, _engine_means(statistic).mean(0) - np.array(_certified(statistic))))
    tolerance = _tolerance(statistic)
    assert (difference <= tolerance).all(), (difference, tolerance)


SQUARE, INVERTED = {False: 1.0, True: 1.0}, {False: 1.0, True: math.sqrt(2)}
# cross x square is left out: E[Z_0 Z_2] moves 7% between (sqrt 2, 1) and (1, 1), only 3.6 engine tolerances
# (< DISCRIMINATION); the cross statistic is discriminated against the inverted ratio only
DISCRIMINATED = [(s, w) for s in STATISTICS for w in (SQUARE, INVERTED) if (s, w) != ("cross", SQUARE)]


@pytest.mark.parametrize("statistic,wrong", DISCRIMINATED, ids=lambda v: v if isinstance(v, str) else None)
def test_the_wrong_ratio_is_discriminated(statistic, wrong):
    gap = np.abs(_compared(statistic, np.array(_certified(statistic, rho=wrong)) - np.array(_certified(statistic))))
    ratio = gap / _tolerance(statistic)
    assert ratio.max() >= DISCRIMINATION, (ratio, _certified(statistic), _certified(statistic, rho=wrong))
