"""Area Limits: the infinite-width (Gaussian-process) limit of an MLP at init, tensor_engine/claims/limits.py.

The claims validate the composition of the per-layer forward rule (`linear_init_forward`) through depth; no rule
computes from them. Tests:
  * the GP claim's exponent reading IS linear_init_forward's (same coefficients, shared object), and the engine's
    derived init scales for tensor_engine/model_zoo/models.py mlp graphs are the composed reading: GP init (sigma + factor =
    -fan_in/2) on every hidden layer, activations Θ(1) at every depth;
  * the claim's coefficients drive the engine's linear forward rule (monkeypatch of LINEAR_INIT_FORWARD);
  * numerics, float64 on CPU with the executed torch ops: the finite-width identity of `mlp_layer_concentration`
    (mean σ² ms(a), variance 2 (σ² ms(a))² / m), and the kernel recursion of `mlp_gaussian_process_limit`
    (q from 1-D Gauss-Hermite quadrature; the empirical mean square of layer l approaches q_l with error
    shrinking like n^-1/2 over widths 256..4096), and `netsor_master_theorem` on a program with a skip connection
    and a product of branches (pseudo-Lipschitz test functions of several G-vars).
"""
from fractions import Fraction
import math

import numpy as np
import torch

from tensor_engine import Mono, derive, rules, torch_ops
from tensor_engine.claims import (LINEAR_INIT_FORWARD, MLP_GAUSSIAN_PROCESS_LIMIT, MLP_LAYER_CONCENTRATION,
                                  NETSOR_MASTER_THEOREM)
from tensor_engine.model_zoo.models import mlp
from tensor_engine.primitives.linear import read_fans
from tensor_engine.solve import resolve_assumptions
from tests.patching import patch_claim
from tests.quadrature import gauss_avg

F = Fraction


def _with_terms(claim, terms):
    return claim.__class__(**{**claim.__dict__, "terms": terms})


# ----- exponent reading ------------------------------------------------------------------------------------

def test_gp_claim_reads_linear_init_forward():
    """One term, the per-layer coefficients of linear_init_forward (shared, not copied)."""
    assert MLP_GAUSSIAN_PROCESS_LIMIT.terms is LINEAR_INIT_FORWARD.terms
    assert MLP_LAYER_CONCENTRATION.terms == ()
    for name in ("sigma", "x", "factor"):
        assert MLP_GAUSSIAN_PROCESS_LIMIT.coef(0, name) == 1
    assert MLP_GAUSSIAN_PROCESS_LIMIT.coef(0, "fan_in") == F(1, 2)


def _composed(claim, sigma, fan_in, factor, x, depth):
    """The claim's exponent reading iterated over `depth` layers (what the Lean scaling statement iterates)."""
    for _ in range(depth):
        (x,) = claim.exponent(sigma=sigma, fan_in=fan_in, x=x, factor=factor)
    return x


def test_composed_reading_keeps_the_exponent_under_gp_init():
    """sigma + factor = -fan_in/2 (the 1/sqrt(fan_in) init of the limit theorem): the exponent is unchanged at
    every depth; any other init drifts linearly in depth."""
    n = Mono.of(width=1)
    x0 = Mono.of(width=F(1, 3))
    for sigma, factor in [(-(n / 2), Mono()), (Mono(), -(n / 2)), (-(n / 4), -(n / 4))]:
        for depth in range(6):
            assert _composed(MLP_GAUSSIAN_PROCESS_LIMIT, sigma, n, factor, x0, depth) == x0
    assert _composed(MLP_GAUSSIAN_PROCESS_LIMIT, -(n / 4), n, Mono(), x0, 3) == x0 + n * F(3, 4)


def _hidden_linears(g):
    return [op for op in g.ops if op.kind == "linear" and op.output.name != "W_out"]


def test_engine_init_scales_of_mlps_match_the_limit():
    """The engine's derived init (sigma, factor) of every non-readout linear of tensor_engine/model_zoo/models.py mlp graphs is the
    GP init of the theorem, the forward exponents are linear_init_forward's reading, and the activations are
    Θ(1) (width-independent) at every depth, as the limit q_l (an n-independent constant) says."""
    for depth in (1, 2, 3, 5, 8):
        for act in ("relu", "tanh", "silu"):
            for biases in (False, True):
                g = mlp(depth=depth, act=act, biases=biases)
                d = derive(g)
                assert d.issues == []
                for op in _hidden_linears(g):
                    fan_in, _ = read_fans(op)
                    sigma = d.params[op.param.name].sigma
                    factor = d.factors.get(op.output.name, Mono())
                    x = d.forward[op.inputs[0].name]
                    assert sigma + factor == -(fan_in / 2), (depth, act, op.output.name)
                    (reading,) = MLP_GAUSSIAN_PROCESS_LIMIT.exponent(sigma=sigma, fan_in=fan_in, x=x, factor=factor)
                    assert reading == d.forward[op.output.name] == x == Mono()
                for i in range(depth):
                    assert d.forward[f"h{i}"] == Mono()


class _Ctx:
    """Minimal evaluation context for calling the forward rule directly (as in tests/test_claims.py)."""
    assumptions = rules.Assumptions()
    channel = "shared"

    def factor(self, op):
        return Mono()

    def saturate(self, op, x, cap):
        return x.min(cap)

    def require_le(self, *args):
        pass

    def regime(self, *args):
        pass

    def emit(self, *args):
        pass


def test_claim_coefficients_drive_the_linear_forward_rule(monkeypatch):
    """The composed reading is the engine's: changing linear_init_forward's fan_in coefficient changes the
    rule's output for a hidden layer (the GP claim shares that object, so its Lean reading changes with it)."""
    graph = mlp(depth=2, biases=False)          # a zero-init bias's grown change reaches W_h1 through W_h1^T
    op = _hidden_linears(graph)[1]
    n = Mono.of(width=1)
    p = rules.ParamScales(-(n / 2), None)
    ctx = _Ctx()
    ctx.assumptions = resolve_assumptions(graph, rules.Assumptions())   # a fresh draw: `linear_init_forward` is read
    assert op.output.name in ctx.assumptions.independent_draws
    assert rules.forward(op, [Mono()], p, ctx) == [Mono()]
    patch_claim(monkeypatch, rules, "LINEAR_INIT_FORWARD",
                             _with_terms(LINEAR_INIT_FORWARD, ((("sigma", F(1)), ("fan_in", F(1)), ("x", F(1)),
                                                                ("factor", F(1))),)))
    assert rules.forward(op, [Mono()], p, ctx) == [n / 2]


# ----- numerics: the executed ops, float64 on CPU ----------------------------------------------------------

def test_layer_concentration_numeric():
    """mlp_layer_concentration: for fixed a, ms(h) of h = linear(sigma/sqrt(d)) W a with iid N(0, 1) W has mean
    sigma^2 ms(a) and E[(ms(h) - sigma^2 ms(a))^2] = 2 (sigma^2 ms(a))^2 / m."""
    gen = torch.Generator().manual_seed(0)
    m, d, sigma, samples = 4, 6, 1.3, 400_000
    a = torch.randn(d, generator=gen, dtype=torch.float64)
    w = torch.randn(samples, m, d, generator=gen, dtype=torch.float64)
    h = (w @ a) * (sigma / math.sqrt(d))
    # the batched product is the executed op, sample by sample
    for s in range(3):
        assert torch.allclose(torch_ops.linear(a, w[s], 1, 1, factor=sigma / math.sqrt(d)), h[s], rtol=0, atol=1e-14)
    v = sigma ** 2 * a.pow(2).mean().item()
    ms = h.pow(2).mean(-1)
    mean, second = ms.mean().item(), (ms - v).pow(2).mean().item()
    se = ms.std().item() / math.sqrt(samples)
    assert abs(mean - v) < 5 * se
    assert abs(second / (2 * v ** 2 / m) - 1) < 0.03


_NUMPY_ACT = {"relu": lambda z: np.maximum(z, 0.0), "tanh": np.tanh}


def _kernel(sigma, act, q0, depth):
    """Limits.kernel: q_0 = sigma^2 q0, q_(l+1) = sigma^2 E act(sqrt(q_l) Z)^2."""
    q = [sigma ** 2 * q0]
    for _ in range(depth - 1):
        q.append(sigma ** 2 * gauss_avg(lambda z: _NUMPY_ACT[act](z) ** 2, q[-1]))
    return q


def _simulate(cases, x, depth, width, gen):
    """Mean squares of the pre-activations of layers 1..depth of the MLP of Limits.pre (executed torch ops), for each
    act (with its sigma) on the same weight draws."""
    out, a, fan_in = {act: [] for act in cases}, {act: x for act in cases}, x.shape[-1]
    for _ in range(depth):
        w = torch.randn(width, fan_in, generator=gen, dtype=torch.float64)
        fan_in = width
        for act, sigma in cases.items():
            h = torch_ops.linear(a[act], w, 1, 1, factor=sigma / math.sqrt(w.shape[1]))
            out[act].append(h.pow(2).mean().item())
            a[act] = torch_ops.act(h, act)
    return out


def test_gp_kernel_recursion_numeric():
    """mlp_gaussian_process_limit: ms(h^l) -> q_l; the RMS error over seeds shrinks like n^-1/2."""
    depth, seeds, widths = 3, 12, (256, 1024, 4096)
    x = torch.randn(10, generator=torch.Generator().manual_seed(1), dtype=torch.float64)
    q0 = x.pow(2).mean().item()
    cases = {"relu": math.sqrt(2.0), "tanh": 1.5}
    errors = {act: [] for act in cases}
    for width in widths:
        gen = torch.Generator().manual_seed(width)
        runs = [_simulate(cases, x, depth, width, gen) for _ in range(seeds)]       # both acts on the same weights
        for act, sigma in cases.items():
            q = np.array(_kernel(sigma, act, q0, depth))
            sims = np.array([run[act] for run in runs])
            errors[act].append(np.sqrt(np.mean((sims - q) ** 2, axis=0)) / q)       # per layer
    for act, sigma in cases.items():
        q = _kernel(sigma, act, q0, depth)
        if act == "relu":   # E relu(sqrt(q) Z)^2 = q/2 exactly: the kernel is constant at sigma = sqrt 2
            assert np.allclose(q, q[0], rtol=1e-12)
        errs = np.array(errors[act])                  # (widths, layers), relative RMS error
        assert np.all(errs[-1] < 0.06), (act, errs)
        assert np.all(errs[-1] < errs[0] / 2), (act, errs)
        slope = np.polyfit(np.log(widths), np.log(errs.mean(axis=1)), 1)[0]
        assert -0.8 < slope < -0.3, (act, slope, errs)


def _program(width, gen):
    """A NETSOR program in which every matrix is used once (netsor_master_theorem), with a skip connection and
    a product of branches: g0 = W0 1 (sigma 1), g1 = W1 tanh(g0) (sigma 1.5), g2 = W2 (relu(g1) * g0) (sigma 1.2),
    each W iid N(0, 1), executed as torch_ops.linear with factor sigma / sqrt(n)."""
    def instr(x, sigma):
        w = torch.randn(width, width, generator=gen, dtype=torch.float64)
        return torch_ops.linear(x, w, 1, 1, factor=sigma / math.sqrt(width))
    g0 = instr(torch.ones(width, dtype=torch.float64), 1.0)
    g1 = instr(torch_ops.act(g0, "tanh"), 1.5)
    g2 = instr(torch_ops.act(g1, "relu") * g0, 1.2)
    return g0, g1, g2


def test_netsor_master_theorem_numeric():
    """Averages of pseudo-Lipschitz test functions of (g0, g1, g2) approach their expectation under INDEPENDENT
    Z0 ~ N(0, v0), Z1 ~ N(0, v1), Z2 ~ N(0, v2), v0 = 1, v1 = 1.5^2 E tanh(Z0)^2, v2 = 1.2^2 E relu(Z1)^2 E Z0^2 =
    1.2^2 v1 / 2; the error shrinks like n^-1/2."""
    assert NETSOR_MASTER_THEOREM.terms == ()
    v0 = 1.0
    v1 = 1.5 ** 2 * gauss_avg(lambda z: np.tanh(z) ** 2, v0)
    v2 = 1.2 ** 2 * (v1 / 2) * v0
    tests = [  # (test function, its limit)
        (lambda g0, g1, g2: (torch.relu(g2) ** 2 + g0 ** 2 * g1 ** 2).mean(), v2 / 2 + v0 * v1),
        (lambda g0, g1, g2: (torch.cos(g0) * g2 ** 2).mean(), math.exp(-v0 / 2) * v2),
        (lambda g0, g1, g2: (g1 * g2 + g0 * g1).mean(), 0.0),       # independence of the limits
    ]
    widths, seeds = (256, 1024, 4096), 12
    errors = []
    for width in widths:
        gen = torch.Generator().manual_seed(10 + width)
        sims = np.array([[f(*_program(width, gen)).item() for f, _ in tests] for _ in range(seeds)])
        targets = np.array([t for _, t in tests])
        errors.append(np.sqrt(np.mean((sims - targets) ** 2, axis=0)) / np.maximum(np.abs(targets), 1.0))
    errors = np.array(errors)                     # (widths, tests), RMS error relative to max(|limit|, 1)
    assert np.all(errors[-1] < 0.08), errors
    assert np.all(errors[-1] < errors[0] / 2), errors
    slope = np.polyfit(np.log(widths), np.log(errors.mean(axis=1)), 1)[0]
    assert -0.8 < slope < -0.3, (slope, errors)
