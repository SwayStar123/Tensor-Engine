"""The pseudo-Lipschitz real-ratio VarDim limit certified by `netsor_master_vardim_real_pl` against the TP calculator's
`LimitModel`, on the SwiGLU-type program of the Lean witness `VardimPL.swigluSpec` at rho = (sqrt 2, 1).

Class false is the model width, class true the hidden width, rho_false / rho_true = sqrt 2 (irrational). Matrices W, V
(false -> true) and the transposed reuse of W, with the product gate G(a, b) (not Lipschitz, pseudo-Lipschitz of
degree 1):
  0: W 1                    Z_0, class true                  (Lean h0)
  1: V 1                    Z_1, class true                  (Lean h1)
  2: W^T G(Z_0, Z_1)        Z_2, class false; reverse history instruction 0 (Lean h3)
  3: W G(Z_2)               Z_3, class true, G(Z_2) = act(Z_2) Z_2; reverse history instruction 2 (Lean h4)
The Lean program's down-projection h2 = U G(h0, h1) is dropped: no later instruction reads it (the last gate reads
h3 only), so the joint law of the others is unchanged, and the Gauss-Hermite grid of the claim's evaluator
(`claims/vardim_recursion.py`) has one dimension per instruction. Four gates: `swiglu` (G = SiLU(a) b, the Lean one),
`biased` (G = SiLU(a) (1 + b), a biased value branch), and `geglu` / `geglu_biased` (the same with the exact erf GELU,
Lean `VardimPL.gegluSpec`); the last gate act(Z_2) Z_2 uses the same activation (Lean `gluSpec act`).
The Lean gates are odd in b, so Z_2 is symmetric and the Z-dot coefficients of the
transposed reuse vanish; the biased gates break the symmetry and exercise them.

The engine is `LimitModel` on the engine graph of this program (`_graph`: W reused transposed and then forward
through `shared="W"`) with base sizes rho, so W's ratio comes from the shipped shape-to-ratio code (`GrownMatrix`:
base_out / base_in, the float of 1 / sqrt 2); the claim's recursion is evaluated at exactly rho.

The evaluator is the real-ratio recursion `real_ratio_limit`, of `netsor_master_vardim_real_pl`
(shared with `cdc_master_real_ratios`).

Tolerances, fixed from theory before the comparison, as in `test_claims_vardim_real.py`:
  * quadrature: the integrands are smooth and analytic in a strip, so the Gauss-Hermite error decays geometrically in
    the node count; `test_quadrature_converged` bounds it by QUADRATURE_ERROR and `_tolerance` asserts the engine
    tolerances are at least 100 times larger, so the quadrature does not enter the comparison.
  * engine vs claim: delta method (see `_delta_variance`) on the particle means, S seeds divide the variance by S, each
    of the N compared (variant, statistic, class) cells two-sided at FALSE_FAILURE_RATE / N (Bonferroni).
  * ratio control: the claim's value at the commensurate (1, 1) and the inverted (1, sqrt 2) ratios differs from its
    value at RHO by at least DISCRIMINATION engine tolerances on some compared class (claim against claim, hence
    deterministic and outside the Bonferroni budget).

Statistics (psi on the four rows, off-class rows zeroed): `gate` E G(Z_2) and `energy_false` E Z_2^2 on class false;
`energy_true` E Z_3^2, the class energy of the gated output, and `cross` E Z_0 Z_3 (the engine's E[x x'], the same
oriented class as W's first use) on class true.
"""
import math
from fractions import Fraction

import numpy as np
import pytest
import torch

from tensor_engine import Graph, Mono, Objective, SGD, derive_for, parameterize
from tensor_engine.claims import NETSOR_MASTER_VARDIM_REAL_PL
from tensor_engine.claims.vardim_recursion import Instruction, Program
from tensor_engine.gaussian_quadrature import normal_nodes
from tensor_engine.tp.program import LimitModel
from tests.cached import cache
from tests.vardim_stats import (D, DISCRIMINATION, INVERTED, PARTICLES, SEEDS, SQUARE, Statistic, bonferroni_quantile,
                                covariance)


NODES, DELTA_NODES = 24, 48
QUADRATURE_ERROR = 1e-6
RHO = {False: math.sqrt(2), True: 1.0}
BASE = {"F": RHO[False], "T": RHO[True], "scalar": 1}
RHO_W = RHO[True] / RHO[False]            # GaussianMatrix rho = n_out / n_in of W and V, the float of 1 / sqrt 2



def _softmax_minus_targets(y, targets):
    return torch.softmax(y, -1) - targets


# the program never trains: a supplied law with no declared norms reads its cotangent dense, the A ~ N(0, 1/n) the
# certified program has, with no premise (cross-entropy's sparse reading would put the readout tie at n^-1)
DENSE_LAW = Objective(_softmax_minus_targets, "sum", "mean", "mean")

def _silu(xp, x):
    return x / (1 + xp.exp(-x))


def _gelu(xp, x):
    """The exact erf GELU, x Phi(x) (Lean `Ops.gelu`), through torch's erf on both sides."""
    if xp is np:
        return x * 0.5 * (1 + torch.erf(torch.from_numpy(x) / math.sqrt(2)).numpy())
    return torch.nn.functional.gelu(x, approximate="none")


GATES = {"swiglu": (_silu, 0.0), "biased": (_silu, 1.0), "geglu": (_gelu, 0.0), "geglu_biased": (_gelu, 1.0)}


def _gate(gate, xp, a, b):
    """G(a, b) = act(a) (bias + b), the first gate."""
    act, bias = GATES[gate]
    return act(xp, a) * (bias + b)


def _glu(gate, xp, z):
    """act(z) z, the last gate: the activation of the gate, as `Spec` `gluSpec act` of the Lean witness."""
    return GATES[gate][0](xp, z) * z


def _program(gate):
    ones = lambda u: np.ones(len(u))
    return Program(source={0: False, 1: False}, target={0: True, 1: True},
                   instructions=(Instruction(0, False, 1.0, ones), Instruction(1, False, 1.0, ones),
                                 Instruction(0, True, 1.0, lambda u: _gate(gate, np, u[:, 0], u[:, 1])),
                                 Instruction(0, False, 1.0, lambda u: _glu(gate, np, u[:, 2]))))


def _zero(xp, z):
    return 0 * z


CLASSES = {"gate": (0,), "energy_false": (0,), "energy_true": (1,), "cross": (1,)}


def _statistics(gate):
    """The statistics of the gate's program (`gate` and the later rows depend on its activation)."""
    return {
        "gate": Statistic(lambda u: _glu(gate, np, u[..., 2]), lambda xp, z2: _glu(gate, xp, z2),
                          lambda xp, z0, z3: 0 * z0, CLASSES["gate"]),
        "energy_false": Statistic(lambda u: u[..., 2] ** 2, lambda xp, z2: z2 ** 2, lambda xp, z0, z3: 0 * z0,
                                  CLASSES["energy_false"]),
        "energy_true": Statistic(lambda u: u[..., 3] ** 2, _zero, lambda xp, z0, z3: z3 ** 2,
                                 CLASSES["energy_true"]),
        "cross": Statistic(lambda u: u[..., 0] * u[..., 3], _zero, lambda xp, z0, z3: z0 * z3, CLASSES["cross"]),
    }


STATISTICS = {gate: _statistics(gate) for gate in GATES}
CELLS = [(g, s) for g in GATES for s in CLASSES]
PARTICLES_BY_CLASS = np.array([round(RHO[True] * PARTICLES), round(RHO[False] * PARTICLES)])   # N_T, N_F
COMPARISONS = sum(len(CLASSES[s]) for _, s in CELLS)


def _certified(gate, statistic, nodes=NODES, rho=RHO):
    return _certified_at_ratios(gate, statistic, nodes, tuple(sorted(rho.items())))


@cache
def _certified_at_ratios(gate, statistic, nodes, ratios):
    psi = STATISTICS[gate][statistic].psi
    program = _program(gate)
    rho = dict(ratios)
    return np.array([NETSOR_MASTER_VARDIM_REAL_PL.evaluate(program=program, rho=rho, c=c, psi=psi, nodes=nodes)
                     for c in (False, True)])


@pytest.mark.parametrize("gate,statistic", CELLS)
def test_quadrature_converged(gate, statistic):
    """The claim's value at NODES against 1.25 x as many nodes."""
    assert _certified(gate, statistic) == pytest.approx(_certified(gate, statistic, NODES * 5 // 4),
                                                        abs=QUADRATURE_ERROR)


ACTS = {"swiglu": "silu", "biased": "silu", "geglu": "gelu", "geglu_biased": "gelu"}


def _graph(gate):
    """The gate's program as an engine graph: classes false / true are the growing dims F / T, W, V: F -> T."""
    g = Graph()
    f, t, scalar = g.dim("F", width=1), g.dim("T", width=1), g.dim("scalar")
    one = g.input("one", scalar, encoding="dense")
    ones_f = g.expand(one, (f,), "ones_f", new=())
    z0, z1 = g.linear(ones_f, t, "W"), g.linear(ones_f, t, "V")
    if GATES[gate][1]:
        z1 = g.add(z1, g.expand(one, (t,), "bias", new=()), "1+z1")
    z2 = g.linear(g.mul(g.act(z0, ACTS[gate], name="a0"), z1, "gate"), f, "Wt", shared="W")
    g.loss(g.linear(g.mul(g.act(z2, ACTS[gate], name="a2"), z2, "glu"), t, "W2", shared="W"), DENSE_LAW)
    return g


@cache
def _engine_means(gate):
    """Per statistic and seed, the (class false, class true) means of `LimitModel` at base sizes RHO."""
    graph = _graph(gate)
    derivation = derive_for(graph, SGD)
    rules = parameterize(derivation, SGD)
    assert rules["W"].init_std == Mono.of(width=Fraction(-1, 2)), rules
    inputs = {"one": torch.ones(1, 1, 1, dtype=D)}
    out = {name: [] for name in CLASSES}
    for seed in range(SEEDS):
        model = LimitModel(graph, derivation, rules, SGD, BASE, virtual=PARTICLES, sample=16, seed=seed)
        values = model.forward(torch.zeros(1, 1, dtype=torch.long), inputs=inputs)
        z0, z2, z3 = (values[(name, 0)].value.coef(0) for name in ("W", "Wt", "W2"))
        for name, stat in STATISTICS[gate].items():
            out[name].append((stat.false(torch, z2).mean().item(), stat.true(torch, z0, z3).mean().item()))
    assert model.params["W__0"].gauss.rho == pytest.approx(RHO_W, rel=1e-15)         # from the base sizes
    return {name: np.array(v).mean(0) for name, v in out.items()}


def _delta_variance(gate, statistic):
    """Per class average of `statistic`, (grad_T' Sigma_T grad_T, grad_F' Sigma_F grad_F) to divide by N_T and N_F.

    Engine (`LimitModel`'s GaussianMatrix for W, V) on this program: class true coordinates (u, v, xi) iid N(0, 1),
    Z_0 = u, Z_1 = v and
    g = G(u, v); class false Z_2 = h + kappa with h iid N(0, rho M2) (M2 = mean g^2) and
    kappa = rho mean(u g) / mean(u^2)
    (Z-dot on the unit leaf u of the first use of W), X_2 = act(Z_2) Z_2; Z_3 = u p + s xi + beta g with p = mean X_2,
    s^2 = mean X_2^2 - p^2 (Z-hat conditioned on the vector W applied before) and beta the slope of the regression of
    X_2 on h with an intercept (Z-dot). Each mean is perturbed by an offset; the gradient at 0 is the influence of that
    mean, its covariance (quadrature) the summands' covariance.
    """
    stat = STATISTICS[gate][statistic]
    z, w = normal_nodes(DELTA_NODES)
    wt = torch.tensor(np.einsum("i,j,k->ijk", w, w, w).ravel(), dtype=D)
    u, v, xi2 = (torch.tensor(a.ravel(), dtype=D) for a in np.meshgrid(z, z, z, indexing="ij"))
    xi, wf = torch.tensor(z, dtype=D), torch.tensor(w, dtype=D)
    g = _gate(gate, torch, u, v)

    def summands(lt, lf):
        m2, su, q = (wt @ g ** 2) + lt[0], (wt @ (u * g)) + lt[1], (wt @ u ** 2) + lt[2]
        h = torch.sqrt(RHO_W * m2) * xi
        z2 = h + RHO_W * su / q
        x2 = _glu(gate, torch, z2)
        false = [stat.false(torch, z2), x2, x2 ** 2, x2 * h, h, h ** 2]   # statistic, then the means X_2 is built from
        mf = [wf @ a + lf[i] for i, a in enumerate(false)]
        out_false, p, q2, mxh, mh, mh2 = mf
        beta = (mxh - p * mh) / (mh2 - mh ** 2)
        z3 = u * p + torch.sqrt(q2 - p ** 2) * xi2 + beta * g
        true = stat.true(torch, u, z3)
        return [g ** 2, u * g, u ** 2, true], false, out_false, wt @ true + lt[3]

    lt, lf = torch.zeros(4, dtype=D, requires_grad=True), torch.zeros(6, dtype=D, requires_grad=True)
    true_s, false_s, out_false, out_true = summands(lt, lf)
    cov_t = covariance(torch.stack(true_s).detach(), wt)
    cov_f = covariance(torch.stack(false_s).detach(), wf)
    variances = []
    for out in (out_false, out_true):
        gt, gf = (a.detach() for a in torch.autograd.grad(out, (lt, lf), retain_graph=True,
                                                 materialize_grads=True, allow_unused=True))
        variances.append((float(gt @ cov_t @ gt), float(gf @ cov_f @ gf)))
    return np.array(variances)


def _compared(statistic, values):
    return np.asarray(values)[list(CLASSES[statistic])]


@cache
def _tolerance(gate, statistic):
    variance = _delta_variance(gate, statistic) @ (1 / PARTICLES_BY_CLASS) / SEEDS
    tolerance = bonferroni_quantile(COMPARISONS) * np.sqrt(variance)[list(CLASSES[statistic])]
    assert (tolerance >= 100 * QUADRATURE_ERROR).all(), tolerance
    return tolerance


@pytest.mark.parametrize("gate,statistic", CELLS)
def test_engine_limit_model_reproduces_the_certified_values(gate, statistic):
    difference = np.abs(_compared(statistic, _engine_means(gate)[statistic] - _certified(gate, statistic)))
    tolerance = _tolerance(gate, statistic)
    assert (difference <= tolerance).all(), (difference, tolerance)


@pytest.mark.parametrize("gate", GATES)
@pytest.mark.parametrize("wrong", [SQUARE, INVERTED], ids=["square", "inverted"])
def test_the_wrong_ratio_is_discriminated(gate, wrong):
    """Every statistic of the gate, at the wrong ratio, leaves the engine's tolerance by DISCRIMINATION."""
    for statistic in CLASSES:
        gap = np.abs(_compared(statistic, _certified(gate, statistic, rho=wrong) - _certified(gate, statistic)))
        ratio = gap / _tolerance(gate, statistic)
        assert ratio.max() >= DISCRIMINATION, (statistic, ratio)
