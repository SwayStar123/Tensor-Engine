"""Area Composition (L3): the composed claims in tensor_engine/claims/composition.py against the engine.

The MLP claims have no rule of their own: the engine composes the per-op rules (linear -> relu -> linear) itself.
For them, criterion 2 is that the engine's DERIVED scales agree with the composed claim's exponent reading
(forward at init for every optimizer; the input gradient with gradient_scale="init", the setting whose
hypothesis the claim states). The Lean claims are about ONE two-layer net with a FIXED input x (and a fixed dy);
for the first layer pair of an mlp graph that is exactly the setting, while for the interior pairs of deeper
graphs (depth 2, 3) the pair's input is itself random (the previous layers' output), and applying the claim
there relies on conditioning on the earlier layers (independent of this pair's weights), which is not proved
in Lean: those comparisons check the engine's composition rule, not a proved statement. The residual depth bound
is the gap that rules.forward (residual) constrains: rules reads ``RESIDUAL_DEPTH_BOUND`` for it.
"""
from fractions import Fraction

import pytest

from tensor_engine import ADAM, MUON, SGD, Assumptions, Mono, derive_for, rules
from tensor_engine.claims import (ACT_RELU_FORWARD, LINEAR_BACKWARD_RANDOM, LINEAR_INIT_FORWARD, MLP_INIT_BACKWARD,
                                  MLP_INIT_FORWARD, RESIDUAL_DEPTH_BOUND, RESIDUAL_FORWARD,
                                  RESIDUAL_STREAM_FILTRATION, RMS_NORM_OUTPUT)
from tensor_engine.graph import Graph
from tests.models import deep_transformer, mlp

F = Fraction


def _with_terms(claim, terms):
    return claim.__class__(**{**claim.__dict__, "terms": terms})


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
    assert MLP_INIT_BACKWARD.value("active_fraction") == F(1, 2)


@pytest.mark.parametrize("depth", [1, 2, 3])
@pytest.mark.parametrize("optimizer", [SGD, ADAM, MUON], ids=["sgd", "adam", "muon"])
@pytest.mark.parametrize("assumptions", [Assumptions(), Assumptions(gradient_scale="init")], ids=["train", "init"])
def test_engine_forward_scales_equal_composed_claim(depth, optimizer, assumptions):
    """The engine's derived forward exponent of the second layer's output equals the composed claim's reading
    with the engine's own sigmas, fans, factors and input scale (linear_init_forward -> relu -> linear)."""
    d, pairs = _layer_pairs(depth, optimizer, assumptions)
    for l1, l2 in pairs:
        (fan_in, _), (fan_mid, _) = Graph.fans(l1), Graph.fans(l2)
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
        (_, fan_mid), (_, fan_out) = Graph.fans(l1), Graph.fans(l2)
        (claim,) = MLP_INIT_BACKWARD.exponent(
            sigma1=d.params[l1.param.name].sigma, fan_mid=fan_mid, sigma2=d.params[l2.param.name].sigma,
            fan_out=fan_out, g=d.grad[l2.output.name], factor1=_factor(d, l1), factor2=_factor(d, l2))
        assert d.grad[l1.inputs[0].name] == claim, l1.inputs[0].name


def test_training_gradients_are_at_least_the_init_reading():
    """In training (gradient_scale="training") the engine adds the grown (aligned) part, so the gradient can only
    be larger than the init reading; at the network input of a 1-hidden-layer MLP it is (the init hypothesis,
    dy independent of the weights, is exactly what training breaks)."""
    d, ((l1, l2),) = _layer_pairs(1, ADAM, Assumptions())
    (_, fan_mid), (_, fan_out) = Graph.fans(l1), Graph.fans(l2)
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

    def exact(self, op, x):
        return x

    def require_le(self, expr, bound, why):
        self.constraints.append(expr)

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
    monkeypatch.setattr(rules, "RESIDUAL_DEPTH_BOUND", _with_terms(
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
