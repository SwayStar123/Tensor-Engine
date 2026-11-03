"""The real-ratio VarDim limit certified by `cdc_master_real_ratios` against the TP calculator (`LimitModel`).

The Lean witness program `VardimReal.tanhSpec` extended by a third instruction, A from class false (columns) to class
true (rows), at the irrational class ratio rho_false / rho_true = sqrt 2 (the Lean witness `tanhRatio`,
rho = (sqrt 2, 1)):
  0: A tanh(1)            forward, Z_0 in class true;
  1: A^T tanh(1 + Z_0)    transposed, Z_1 in class false; its reverse history is instruction 0;
  2: A tanh(Z_1)          forward, Z_2 in class true; its reverse history is instruction 1, so gamma_A^-1 = 1 / rho_1
                          and Cov(H_1) = rho_1 E[X_1^2] feed its coefficient, and its hat is correlated with H_0
                          (same oriented class: Cov(H_0, H_2) = E[X_0 X_2]).
The test psi is sum_j tanh(u_j), l1-Lipschitz and sensitive to the variance of every hat, on both classes: class false
holds Z_1, class true holds Z_0 and Z_2.

The claim's evaluator (`claims/vardim_recursion.py`, `CDC_MASTER_REAL_RATIOS.evaluate`) transcribes
`VardimReal.Spec.stage` / `Stage.step` / `Spec.realLimit` (RealRecursion.lean) for any small program, by
Gauss-Hermite quadrature. The engine value is the particle mean of `LimitModel` on the engine graph of this program
(`_graph`: A reused transposed and then forward through `shared="A"`) with base sizes rho for the two classes, so the
ratio GaussianMatrix receives is the shipped shape-to-ratio code's (`GrownMatrix`: base_out / base_in, the float of
1/sqrt 2); the claim's recursion is evaluated at exactly rho. Both run at rho = (sqrt 2, 1) and at (1, 1).

Tolerances, fixed from theory before the comparison:
  * quadrature: the integrands are smooth and analytic in a strip (tanh has poles at +-i pi / 2), so the Gauss-Hermite
    error decays geometrically in the node count. NODES gives an error far below the bound; `test_quadrature_converged`
    checks it against 1.5 x as many nodes.
  * claim vs a hand derivation (two or one dimensional integrals, no recursion machinery): 1e-9.
  * ratio discrimination: the claim's value on class false at rho = (1, 1) differs from its value at (sqrt 2, 1) by at
    least DISCRIMINATION engine tolerances, and the engine matches the claim at each, so it tells the ratios apart.
  * engine vs claim: the engine's statistics are smooth functions of particle means (Z-hat is conditionally Gaussian, Z-dot
    a regression slope), so by the delta method the class averages are asymptotically normal about the claim's value
    with variance grad_T' Sigma_T grad_T / N_T + grad_F' Sigma_F grad_F / N_F, Sigma the covariance of the
    per-coordinate summands of each class (quadrature), N_c its particles and grad the derivative of the limit statistic
    with respect to those means (autograd through the engine's formulas for the conditioning and the regression, see
    `_delta_variance`). Averaging S seeds divides the variance by S; each of the four comparisons (two classes, two
    ratios) uses the two-sided normal quantile at FALSE_FAILURE_RATE / 4 (Bonferroni). The O(1/N) bias of the ratio
    estimators is below it by orders.
"""
import math
from statistics import NormalDist

import numpy as np
import pytest
import torch

from tensor_engine import Graph, SGD, derive_for, parameterize
from tensor_engine.claims import CDC_MASTER_REAL_RATIOS
from tensor_engine.claims.vardim_recursion import Instruction, Program
from tensor_engine.gaussian_quadrature import normal_nodes
from tensor_engine.tp.program import LimitModel

D = torch.float64
FALSE_FAILURE_RATE = 1e-6
NODES = 80
DISCRIMINATION = 5


RHO = {False: math.sqrt(2), True: 1.0}           # class ratios rho_c of the claim, exactly
RHO_A = RHO[True] / RHO[False]                   # A's rho = n_out / n_in, the float of 1 / sqrt 2
PROGRAM = Program(
    source={0: False}, target={0: True},
    instructions=(Instruction(0, False, 1.0, lambda u: np.tanh(1 + u.sum(-1))),
                  Instruction(0, True, 1.0, lambda u: np.tanh(1 + u.sum(-1))),
                  Instruction(0, False, 1.0, lambda u: np.tanh(u.sum(-1)))))


def _certified(nodes=NODES, rho=RHO):
    return tuple(CDC_MASTER_REAL_RATIOS.evaluate(program=PROGRAM, rho=rho, c=c, psi=lambda u: np.tanh(u).sum(-1),
                                                 nodes=nodes) for c in (False, True))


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


def _graph():
    """The program as an engine graph: classes false / true are the growing dims F / T, A: F -> T."""
    g = Graph()
    f, t, scalar = g.dim("F", width=1), g.dim("T", width=1), g.dim("scalar")
    x, one = (g.input(name, scalar, encoding="dense") for name in ("x", "one"))
    z0 = g.linear(g.expand(x, (f,), "x0"), t, "A")
    z1 = g.linear(g.act(g.add(z0, g.expand(one, (t,), "ones"), "z0+1"), "tanh", name="x1"), f, "At", shared="A")
    g.loss(g.linear(g.act(z1, "tanh", name="x2"), t, "A2", shared="A"))
    return g


EQUAL = {False: 1.0, True: 1.0}                  # the ratio the claim must be told apart from, run by the engine too


def _base(rho):
    return {"F": rho[False], "T": rho[True], "scalar": 1}


def _engine_means(rho, virtual, seeds):
    """Per seed, at base sizes rho: mean tanh(Z_1) over class false, mean of tanh(Z_0) + tanh(Z_2) over class true."""
    graph = _graph()
    derivation = derive_for(graph, SGD)
    rules = parameterize(derivation, SGD)
    inputs = {"x": torch.full((1, 1, 1), math.tanh(1), dtype=D), "one": torch.ones(1, 1, 1, dtype=D)}
    out = []
    for seed in range(seeds):
        model = LimitModel(graph, derivation, rules, SGD, _base(rho), virtual=virtual, sample=16, seed=seed)
        values = model.forward(torch.zeros(1, 1, dtype=torch.long), inputs=inputs)
        z0, z1, z2 = (values[(name, 0)].value.coef(0) for name in ("A", "At", "A2"))
        out.append((torch.tanh(z1).mean().item(), (torch.tanh(z0) + torch.tanh(z2)).mean().item()))
    assert model.params["A__0"].gauss.rho == pytest.approx(rho[True] / rho[False], rel=1e-15)  # from the base sizes
    return np.array(out)


def _covariance(values, weights):
    """Covariance of the rows of `values` under the quadrature `weights`."""
    centred = values - values @ weights[:, None]
    return (centred * weights) @ centred.T


def _delta_variance(rho_a: float, nodes: int = NODES):
    """Per class average of the engine: (grad_T' Sigma_T grad_T, grad_F' Sigma_F grad_F), to divide by N_T and N_F.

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
        g = torch.sqrt(rho_a * m2) * xi
        z1 = g + rho_a * su / q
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
        variances.append((float(gt @ _covariance(vt, wt) @ gt), float(gf @ _covariance(vf, wf) @ gf)))
    return np.array(variances)


VIRTUAL, SEEDS = 40000, 8       # particles per unit base size: class true has 40000, class false round(sqrt 2 x 40000)


def _tolerance(rho):
    """Two-sided, Bonferroni over the two classes at each of the two ratios."""
    quantile = NormalDist().inv_cdf(1 - FALSE_FAILURE_RATE / 8)
    particles = np.array([round(rho[True] * VIRTUAL), round(rho[False] * VIRTUAL)])
    return quantile * np.sqrt(_delta_variance(rho[True] / rho[False]) @ (1 / particles) / SEEDS)


def test_the_ratio_is_discriminated():
    gap = abs(_certified(rho=EQUAL)[0] - _certified()[0])
    tolerance = max(_tolerance(RHO)[0], _tolerance(EQUAL)[0])
    assert gap >= DISCRIMINATION * tolerance, (gap, tolerance)


@pytest.mark.parametrize("rho", [RHO, EQUAL], ids=["sqrt2", "equal"])
def test_engine_limit_model_reproduces_the_certified_values(rho):
    tolerance = _tolerance(rho)
    difference = np.abs(_engine_means(rho, VIRTUAL, SEEDS).mean(0) - np.array(_certified(rho=rho)))
    assert (difference <= tolerance).all(), (difference, tolerance)
