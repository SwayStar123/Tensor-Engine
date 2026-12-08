"""Area Composition (L3): the composed claims in tensor_engine/claims/composition.py against the engine.

The MLP claims have no rule of their own: the engine composes the per-op rules (linear -> relu -> linear) itself.
For them, criterion 2 is that the engine's DERIVED scales agree with the composed claim's exponent reading
(forward at init for every optimizer; the input gradient with gradient_scale="init", the setting whose
hypothesis the claim states). The Lean claims are about ONE two-layer net with a FIXED input x (and a fixed dy);
for the first layer pair of an mlp graph that is exactly the setting, while for the interior pairs of deeper
graphs (depth 2, 3) the pair's input is itself random (the previous layers' output). Round 3 proves that step:
`deep_mlp_init` (any depth, any widths) conditions on the earlier layers (W_{l+1} is independent of h_l, a
filtration argument) and gives the exact one-layer step, so the interior comparisons below are the proved forward
reading (the backward ones still rest on gradient independence). The residual depth bound is the gap that
rules.forward (residual) constrains: rules reads ``RESIDUAL_DEPTH_BOUND`` for it. The round-3 tests at the end
check the new claims by Monte Carlo (float64): the deep MLP's closed form (relu) and step / bound (tanh), the
MLP-branch stream's exact recursion (relu, eps = 0) and depth bound (tanh), and the attention-branch stream's
per-token recursion and |zeta|^2 <= n gamma^2.
"""
from dataclasses import replace

from tensor_engine.primitives.softmax import causal_softmax
from tensor_engine.primitives.attend import attend

from fractions import Fraction

import pytest

from tensor_engine import ADAM, MUON, SGD, Assumptions, Mono, derive_for, rules
from tensor_engine.claims import (ACT_BACKWARD_LOWER, ACT_RELU_FORWARD, LINEAR_BACKWARD_RANDOM, LINEAR_INIT_FORWARD,
                                  MLP_INIT_BACKWARD, MLP_INIT_FORWARD, RESIDUAL_DEPTH_BOUND, RESIDUAL_FORWARD,
                                  RESIDUAL_STREAM_FILTRATION, RMS_NORM_OUTPUT)
from tensor_engine.model_zoo.models import deep_transformer, mlp
from tests.patching import patch_claim

F = Fraction


def _with_terms(claim, terms):
    return replace(claim, terms=terms)


def _factor(d, op):
    fixed = op.attrs["factor"]
    return fixed if fixed is not None else d.factors[op.output.name]


def _layer_pairs(depth, optimizer, assumptions):
    g = mlp(depth, biases=False)
    d = derive_for(g, optimizer, assumptions)
    linears = [op for op in g.ops if op.kind == "linear"]
    acts = {op.inputs[0].name: op for op in g.ops if op.kind == "act"}
    pairs = list(zip(linears, linears[1:]))
    for l1, l2 in pairs:     # the claims are about linear -> relu -> linear
        assert acts[l1.output.name].attrs["fn"] == "relu" and acts[l1.output.name].output is l2.inputs[0]
    return d, pairs


# ----- composition of the per-op readings ------------------------------------------------------------------

def test_mlp_claims_compose_the_per_op_claims():
    """The composed readings are the per-op readings chained (each layer's coefficients, relu passes [x])."""
    assert ACT_RELU_FORWARD.coef(0, "x") == 1
    for name in ("sigma", "x", "factor"):
        assert LINEAR_INIT_FORWARD.coef(0, name) == 1
    assert MLP_INIT_FORWARD.coef(0, "fan_in") == LINEAR_INIT_FORWARD.coef(0, "fan_in")
    assert MLP_INIT_FORWARD.coef(0, "fan_mid") == LINEAR_INIT_FORWARD.coef(0, "fan_in")
    for name in ("sigma1", "sigma2", "x", "factor1", "factor2"):
        assert MLP_INIT_FORWARD.coef(0, name) == 1
    assert MLP_INIT_BACKWARD.coef(0, "fan_mid") == LINEAR_BACKWARD_RANDOM.coef(0, "fan_out")
    assert MLP_INIT_BACKWARD.coef(0, "fan_out") == LINEAR_BACKWARD_RANDOM.coef(0, "fan_out")
    for name in ("sigma1", "sigma2", "g", "factor1", "factor2"):
        assert MLP_INIT_BACKWARD.coef(0, name) == 1
    # the relu constant is the elementwise claim's (E[relu(z)^2] = v/2), not a literal of its own
    assert MLP_INIT_FORWARD.value("relu_second_moment") == ACT_RELU_FORWARD.value("second_moment")
    assert MLP_INIT_BACKWARD.value("active_fraction") == ACT_BACKWARD_LOWER.value("relu_moment")


@pytest.mark.parametrize("depth", [1, 2, 3])
@pytest.mark.parametrize("optimizer", [SGD, ADAM, MUON], ids=["sgd", "adam", "muon"])
@pytest.mark.parametrize("assumptions", [Assumptions(), Assumptions(gradient_scale="init")], ids=["train", "init"])
def test_engine_forward_scales_equal_composed_claim(depth, optimizer, assumptions):
    """The engine's derived forward exponent of the second layer's output equals the composed claim's reading
    with the engine's own sigmas, fans, factors and input scale (linear_init_forward -> relu -> linear)."""
    d, pairs = _layer_pairs(depth, optimizer, assumptions)
    for l1, l2 in pairs:
        (fan_in, _), (fan_mid, _) = read_fans(l1), read_fans(l2)
        (claim,) = MLP_INIT_FORWARD.exponent(
            sigma2=d.params[l2.param.name].sigma, fan_mid=fan_mid, sigma1=d.params[l1.param.name].sigma,
            fan_in=fan_in, x=d.forward[l1.inputs[0].name], factor1=_factor(d, l1), factor2=_factor(d, l2))
        assert d.forward[l2.output.name] == claim, l2.output.name


@pytest.mark.parametrize("depth", [1, 2, 3])
@pytest.mark.parametrize("optimizer", [SGD, ADAM, MUON], ids=["sgd", "adam", "muon"])
def test_engine_init_gradients_equal_composed_claim(depth, optimizer):
    """With gradient_scale="init" (the claim's hypothesis: dy independent of the weights), the engine's derived
    gradient at the first layer's input equals the composed backward reading
    (linear_backward_random -> relu backward -> linear_backward_random)."""
    d, pairs = _layer_pairs(depth, optimizer, Assumptions(gradient_scale="init"))
    for l1, l2 in pairs:
        (_, fan_mid), (_, fan_out) = read_fans(l1), read_fans(l2)
        (claim,) = MLP_INIT_BACKWARD.exponent(
            sigma1=d.params[l1.param.name].sigma, fan_mid=fan_mid, sigma2=d.params[l2.param.name].sigma,
            fan_out=fan_out, g=d.grad[l2.output.name], factor1=_factor(d, l1), factor2=_factor(d, l2))
        assert d.grad[l1.inputs[0].name] == claim, l1.inputs[0].name


def test_training_gradients_are_at_least_the_init_reading():
    """In training (gradient_scale="training") the engine adds the grown (aligned) part, so the gradient can only
    be larger than the init reading; at the network input of a 1-hidden-layer MLP it is (the init hypothesis,
    dy independent of the weights, is exactly what training breaks)."""
    d, ((l1, l2),) = _layer_pairs(1, ADAM, Assumptions())
    (_, fan_mid), (_, fan_out) = read_fans(l1), read_fans(l2)
    (claim,) = MLP_INIT_BACKWARD.exponent(
        sigma1=d.params[l1.param.name].sigma, fan_mid=fan_mid, sigma2=d.params[l2.param.name].sigma,
        fan_out=fan_out, g=d.grad[l2.output.name], factor1=_factor(d, l1), factor2=_factor(d, l2))
    got = d.grad[l1.inputs[0].name]
    assert claim.le(got) and claim != got


# ----- residual stack over depth ----------------------------------------------------------------------------

def _residual_ops():
    ops = [op for op in deep_transformer().ops if op.kind == "residual" and not op.attrs.get("normalized")]
    assert ops
    return ops


X, B = Mono.of(width=F(1, 3)), Mono.of(width=F(-1, 2), depth=F(1, 4))
K = Mono.of(depth=F(-1, 2), width=F(1, 5))


def test_depth_bound_gap_is_the_rules_constraint():
    """The claim's gap (factor + depth/2 + branch - stream) is what rules.forward (residual) requires <= 0:
    RESIDUAL_FORWARD's added term minus its kept term."""
    for op in _residual_ops():
        depth = op.attrs["depth"]
        kept, added = RESIDUAL_FORWARD.exponent(stream=X, factor=K, depth=depth, branch=B)
        (gap,) = RESIDUAL_DEPTH_BOUND.exponent(stream=X, factor=K, depth=depth, branch=B)
        assert gap == added - kept


@pytest.mark.parametrize("alpha", [F(0), F(1, 4), F(1, 2), F(3, 4), F(1)])
def test_depth_bound_holds_iff_alpha_at_least_half(alpha):
    """With branch and stream O(1) and factor L^-alpha, the gap is (1/2 - alpha) depth: <= 0 iff alpha >= 1/2,
    the claim's bounded / unbounded dichotomy."""
    depth = Mono.of(depth=1)
    (gap,) = RESIDUAL_DEPTH_BOUND.exponent(stream=Mono(), factor=depth * (-alpha), depth=depth, branch=Mono())
    assert gap == depth * (F(1, 2) - alpha)
    assert gap.le(Mono()) == (alpha >= F(1, 2))


class _RecordingCtx:
    """Evaluation context for calling rules.forward directly; records the require_le constraints."""
    assumptions = rules.Assumptions()
    channel = "shared"

    def __init__(self):
        self.constraints = []

    def factor(self, op):
        return K

    def saturate(self, op, x, cap):
        return x.min(cap)

    def require_le(self, expr, bound, why):
        self.constraints.append(expr)

    def regime(self, *args):
        pass

    def emit(self, *args):
        pass


def test_rule_constraint_equals_claim_gap():
    for op in _residual_ops():
        ctx = _RecordingCtx()
        assert rules.forward(op, [X, B], None, ctx) == [X]
        (gap,) = RESIDUAL_DEPTH_BOUND.exponent(stream=X, factor=K, depth=op.attrs["depth"], branch=B)
        assert ctx.constraints == [gap]


def test_depth_bound_claim_drives_the_residual_constraint(monkeypatch):
    """Changing the claim's depth coefficient (1/2 -> 1, i.e. coherent instead of CLT branches) changes the
    constraint rules.forward (residual) imposes."""
    op = _residual_ops()[0]
    depth = op.attrs["depth"]
    patch_claim(monkeypatch, rules, "RESIDUAL_DEPTH_BOUND", _with_terms(
        RESIDUAL_DEPTH_BOUND, ((("factor", F(1)), ("depth", F(1)), ("branch", F(1)), ("stream", F(-1))),)))
    ctx = _RecordingCtx()
    rules.forward(op, [X, B], None, ctx)
    assert ctx.constraints == [K + depth + B - X]


def test_filtration_bound_reading_composes_norm_linear_residual():
    """The filtration claim's bound reading is RESIDUAL_FORWARD with the branch read by LINEAR_INIT_FORWARD
    acting on the norm's output (RMS_NORM_OUTPUT: [gain])."""
    sigma, fan_in, gain, k = Mono.of(width=F(-1, 2)), Mono.of(width=1), Mono.of(width=F(1, 7)), Mono.of(width=F(1, 3))
    depth, stream = Mono.of(depth=1), Mono.of(width=F(1, 5))
    (norm_out,) = RMS_NORM_OUTPUT.exponent(gain=gain)
    (branch,) = LINEAR_INIT_FORWARD.exponent(sigma=sigma, fan_in=fan_in, x=norm_out, factor=k)
    composed = RESIDUAL_FORWARD.exponent(stream=stream, factor=K, depth=depth, branch=branch)
    claim = RESIDUAL_STREAM_FILTRATION.exponent(stream=stream, factor=K, depth=depth, k=k, sigma=sigma,
                                                fan_in=fan_in, gain=gain)
    assert claim == composed


# ----- round 3: deep MLP, MLP-branch and attention-branch residual streams at init (Monte Carlo, float64) -----

import math  # noqa: E402

import torch  # noqa: E402

from tensor_engine import torch_ops
from tensor_engine.claims import DEEP_MLP_INIT, RESIDUAL_ATTENTION_STREAM, RESIDUAL_MLP_STREAM  # noqa: E402
from tensor_engine.primitives.linear import read_fans

DT = torch.float64


def _blin(W, x, k):
    """The executed linear map with one weight draw per sample: W (S, out, in), x (S, ..., in)."""
    return torch.einsum("soi,s...i->s...o", W, x) * k


def test_batched_linear_is_the_executed_linear():
    g = torch.Generator().manual_seed(10)
    W, x = torch.randn(3, 4, 5, generator=g, dtype=DT), torch.randn(3, 2, 5, generator=g, dtype=DT)
    for s in range(3):
        assert torch.allclose(_blin(W, x, 0.7)[s], torch_ops.linear(x[s], W[s], 1, 1, factor=0.7), atol=1e-14)


def _close(sample, claim, sigmas=5.0):
    """|mean(sample) - claim| within `sigmas` standard errors (plus rounding, for a deterministic sample)."""
    se = sample.std() / math.sqrt(sample.numel())
    return abs(sample.mean().item() - claim) < sigmas * se.item() + 1e-12 * (1 + abs(claim))


def test_deep_mlp_relu_closed_form():
    """`deep_mlp_init` (flip class, relu: c = 1): E[h_{l,i}^2] = k_0^2 s_0^2 |x|^2 prod_t k^2 s^2 n_{t+1} / 2 at every
    layer of a 4-layer net with different widths, and the conditioning step E[h_{l+1}^2] = k^2 s^2 sum_j E relu^2."""
    assert DEEP_MLP_INIT.terms == ()
    g = torch.Generator().manual_seed(11)
    widths, ks, ss, draws = [4, 7, 5, 6, 3], [0.9, 1.1, 0.7, 1.3], [0.8, 1.2, 0.6, 0.9], 200_000
    x = torch.tensor([0.5, -1.0, 2.0, 0.3], dtype=DT)
    h = _blin(torch.randn(draws, widths[1], widths[0], generator=g, dtype=DT) * ss[0], x.expand(draws, -1), ks[0])
    closed = ks[0] ** 2 * ss[0] ** 2 * (x * x).sum().item()
    for i in range(widths[1]):
        assert _close(h[:, i] ** 2, closed)
    for l in range(1, len(ks)):
        a = torch_ops.act(h, "relu")
        assert _close(a ** 2 - 0.5 * h ** 2, 0.0)                     # E act(h)^2 = (c/2) E h^2, c = 1
        W = torch.randn(draws, widths[l + 1], widths[l], generator=g, dtype=DT) * ss[l]
        h = _blin(W, a, ks[l])
        closed *= ks[l] ** 2 * ss[l] ** 2 * widths[l] * 0.5
        for i in range(widths[l + 1]):
            assert _close(h[:, i] ** 2, closed)


def test_deep_mlp_tanh_step_and_bound():
    """For tanh (C = 1, not in the flip class): the exact step E[h_{l+1,i}^2] = k^2 s^2 sum_j E tanh(h_{l,j})^2 and
    the bound E[h_{l,i}^2] <= k_0^2 s_0^2 |x|^2 prod k^2 s^2 n C."""
    g = torch.Generator().manual_seed(12)
    widths, ks, ss, draws = [3, 6, 5, 4], [1.0, 0.8, 1.2], [1.1, 0.9, 0.7], 200_000
    x = torch.tensor([1.5, -0.5, 1.0], dtype=DT)
    h = _blin(torch.randn(draws, widths[1], widths[0], generator=g, dtype=DT) * ss[0], x.expand(draws, -1), ks[0])
    bound = ks[0] ** 2 * ss[0] ** 2 * (x * x).sum().item()
    for l in range(1, len(ks)):
        a = torch_ops.act(h, "tanh")
        W = torch.randn(draws, widths[l + 1], widths[l], generator=g, dtype=DT) * ss[l]
        h_next = _blin(W, a, ks[l])
        step = ks[l] ** 2 * ss[l] ** 2 * (a ** 2).sum(1)
        for i in range(widths[l + 1]):
            assert _close(h_next[:, i] ** 2 - step, 0.0)
        bound *= ks[l] ** 2 * ss[l] ** 2 * widths[l] * 1.0
        assert (h_next ** 2).mean(0).max().item() <= bound
        h = h_next


def _mlp_stream(draws, n, m, L, a, k1, k2, s1, s2, gamma, x0, fn, g):
    x = x0.expand(draws, -1).clone()
    out = [x]
    for _ in range(L):
        z = torch_ops.norm(x, (-1,), gain=torch.full((n,), gamma, dtype=DT), eps=0.0)
        U = torch.randn(draws, m, n, generator=g, dtype=DT) * s1
        V = torch.randn(draws, n, m, generator=g, dtype=DT) * s2
        f = _blin(V, torch_ops.act(_blin(U, z, k1), fn), k2)
        x = torch_ops.residual(x, f, a)
        out.append(x)
    return out


def test_residual_mlp_stream_exact_relu():
    """`residual_mlp_stream` (vi): relu, eps = 0, E[ms(x_L)] = ms(x0) + L a^2 k2^2 s2^2 m (1/2) k1^2 s1^2 n gamma^2,
    and (ii) the branch is uncorrelated with the stream."""
    assert RESIDUAL_MLP_STREAM.terms == ()
    g = torch.Generator().manual_seed(13)
    n, m, L, a, k1, k2, s1, s2, gamma, draws = 6, 5, 3, 0.6, 0.9, 1.1, 0.7, 0.8, 1.3, 200_000
    x0 = torch.tensor([1.0, -0.5, 0.3, 2.0, -1.2, 0.4], dtype=DT)
    xs = _mlp_stream(draws, n, m, L, a, k1, k2, s1, s2, gamma, x0, "relu", g)
    inc = a ** 2 * k2 ** 2 * s2 ** 2 * m * 0.5 * k1 ** 2 * s1 ** 2 * n * gamma ** 2
    ms0 = (x0 * x0).mean().item()
    for l, x in enumerate(xs):
        assert _close((x * x).mean(1), ms0 + l * inc)
    for l in range(L):
        assert _close(((xs[l + 1] - xs[l]) / a * xs[l]).sum(1), 0.0)


def test_residual_mlp_stream_bound_tanh_and_depth():
    """(v): tanh (C = 1), eps > 0: E[ms(x_L)] <= ms(x0) + L a^2 k2^2 s2^2 m C k1^2 s1^2 n gamma^2; with a = L^-1/2 the
    bound is the same for every depth L."""
    g = torch.Generator().manual_seed(14)
    n, m, k1, k2, s1, s2, gamma, draws = 5, 4, 1.0, 1.0, 0.9, 0.8, 1.0, 50_000
    x0 = torch.tensor([0.5, -1.0, 1.5, 0.2, -0.3], dtype=DT)
    ms0 = (x0 * x0).mean().item()
    K = k2 ** 2 * s2 ** 2 * m * 1.0 * k1 ** 2 * s1 ** 2 * n * gamma ** 2
    for L in [1, 4, 16]:
        a = L ** -0.5
        x = x0.expand(draws, -1).clone()
        for _ in range(L):
            z = torch_ops.norm(x, (-1,), gain=torch.full((n,), gamma, dtype=DT), eps=1e-3)
            U = torch.randn(draws, m, n, generator=g, dtype=DT) * s1
            V = torch.randn(draws, n, m, generator=g, dtype=DT) * s2
            x = torch_ops.residual(x, _blin(V, torch_ops.act(_blin(U, z, k1), "tanh"), k2), a)
        assert (x * x).mean().item() <= ms0 + K


def test_residual_attention_stream_recursion():
    """`residual_attention_stream` (iii)-(iv): per token, E[ms(x_{l+1,t})] - E[ms(x_{l,t})] = a^2 ko^2 sO^2 d kv^2 sV^2
    E|zeta_t|^2 with zeta = attend(P, z), and |zeta_t|^2 <= n gamma^2 for every draw (any scores)."""
    assert RESIDUAL_ATTENTION_STREAM.terms == ()
    g = torch.Generator().manual_seed(15)
    T, n, dq, d, L, draws = 4, 6, 3, 5, 2, 200_000
    a, kq, kk, kv, ko, f, sV, sO, gamma = 0.7, 1.0, 1.0, 0.9, 1.1, 1.5, 0.8, 0.6, 1.2
    x = torch.randn(T, n, generator=g, dtype=DT).expand(draws, -1, -1).clone()
    for _ in range(L):
        z = torch_ops.norm(x, (-1,), gain=torch.full((n,), gamma, dtype=DT), eps=0.0)
        WQ, WK = (torch.randn(draws, dq, n, generator=g, dtype=DT) for _ in range(2))
        WV = torch.randn(draws, d, n, generator=g, dtype=DT) * sV
        WO = torch.randn(draws, n, d, generator=g, dtype=DT) * sO
        P = causal_softmax(torch_ops.contract(_blin(WQ, z, kq), _blin(WK, z, kk), 1, factor=f))
        zeta = attend(P, z)
        assert ((zeta * zeta).sum(-1) <= n * gamma ** 2 * (1 + 1e-12)).all()
        x_new = torch_ops.residual(x, _blin(WO, attend(P, _blin(WV, z, kv)), ko), a)
        for t in range(T):
            diff = (x_new[:, t] ** 2).mean(-1) - (x[:, t] ** 2).mean(-1) \
                - a ** 2 * ko ** 2 * sO ** 2 * d * kv ** 2 * sV ** 2 * (zeta[:, t] ** 2).sum(-1)
            assert _close(diff, 0.0)
        x = x_new
