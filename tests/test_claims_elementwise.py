"""Area Elementwise: the engine's act / bias / add / gain / scale / mul / residual / lerp / offset / concat / expand rules
compute from the claims in tensor_engine/claims/elementwise.py.

Per claim: (a) the claim's exponent equals what the current rule computes; (b) changing the claim's coefficient changes
the rule's output (tests marked ``needs rule integration`` fail until the rule is routed through the claim: the rule must
read ``rules.<CLAIM_NAME>``; see the integration snippets in the worker report). Further tests record findings
(sigmoid's O(1) output; the second-order terms of the gain / lerp deltas; concat's size weighting) and sanity-check a few claims numerically.
"""
import math
import re
from dataclasses import replace
from fractions import Fraction

import pytest
import torch

from tensor_engine import Graph, Mono, claims, rules
from tensor_engine.activations import ACTIVATIONS, DECAY_FLOAT32_GAP, DECAY_LOG_FLOOR, resolve
from tensor_engine.assumptions import BroadcastMean
from tensor_engine.exponents import mono_max
from tensor_engine.claims import (ACT_BACKWARD, ACT_BACKWARD_ADJOINT, ACT_BOUNDED_FORWARD, ACT_HARDSIGMOID_FORWARD, ACT_LIPSCHITZ,
                                  ACT_RELU_CHANGE, ACT_RELU_FORWARD, ACT_SIGMOID_FORWARD, ADD_BACKWARD, ADD_BOUND, ADD_FORWARD,
                                  ADD_ORTHOGONAL_PARTS,
                                  BROADCAST_BACKWARD_ADJOINT, BROADCAST_BACKWARD_SUM, CONCAT_FORWARD, EXPAND_FORWARD,
                                  GAIN_BACKWARD, GAIN_DELTA, GAIN_FORWARD, GAIN_PARAM_GRADIENT, LERP_BACKWARD,
                                  LERP_DELTA, LERP_FORWARD, MUL_BACKWARD, MUL_BACKWARD_ADJOINT, MUL_DELTA, MUL_FORWARD,
                                  NORMALIZED_RESIDUAL_BACKWARD, NORMALIZED_RESIDUAL_FORWARD,
                                  RESHAPE_BACKWARD_SCATTER, RESHAPE_FORWARD, SELECT_BACKWARD_SCATTER, SELECT_FORWARD,
                                  RESIDUAL_BACKWARD, RESIDUAL_FORWARD, RESIDUAL_UNCORRELATED_WRITES,
                                  SUM_OF_MEAN_PLUS_NOISE)
from tensor_engine.primitives.act import Act
from tensor_engine.rulelang import Claim, walk
from tests.lean_runner import FORMAL, executed_activations
from tests.patching import patch_claim
from tests.rule_quantities import l2_shift as _l2_shift
from tensor_engine.model_zoo.models import attention_block, deep_transformer, hdit_graph, mlp, transformer

F = Fraction
ONE = Mono()
X, Y = Mono.of(width=F(1, 3)), Mono.of(width=F(-1, 4), depth=F(1, 5))
DX, DY = Mono.of(width=F(-1, 2), depth=F(1, 7)), Mono.of(width=F(1, 5))
G = Mono.of(width=F(-1, 2), depth=F(1, 5))
SIGMA, MU = Mono.of(width=F(-1, 4)), Mono.of(width=F(-1, 3), depth=F(-1, 6))
TRAINING, INIT = rules.Assumptions(), rules.Assumptions(gradient_scale="init")


def _copies(op):
    """The dims a vector parameter of ``op`` is shared across, read off the graph (not the rule's `COPIES`)."""
    return op.output.size - op.param.fan_out


def broadcast_mean(a, op, exponent=ONE):
    return replace(a, broadcast_means=((op.output.name, BroadcastMean(exponent, "test statistic")),))


def _with_terms(claim, terms):
    return replace(claim, terms=terms)


def _scaled(claim, term, name, coef):
    """The claim with the coefficient of ``name`` in term ``term`` set to ``coef``."""
    terms = [dict(t) for t in claim.terms]
    terms[term][name] = F(coef)
    return _with_terms(claim, tuple(tuple(t.items()) for t in terms))


class _Ctx:
    """Minimal evaluation context for calling a forward/delta rule directly (records the constraints)."""
    assumptions = TRAINING
    channel = "shared"

    def __init__(self, factor=ONE):
        self._factor = factor
        self.required = []

    def factor(self, op):
        return self._factor

    def saturate(self, op, x, cap):
        return x.min(cap)

    def require_le(self, expr, bound, why):
        self.required.append((expr, bound))

    def regime(self, *args):
        pass

    def emit(self, *args):
        pass


def _op(graph, kind, **attrs):
    return next(op for op in graph.ops if op.kind == kind and all(op.attrs.get(k) == v for k, v in attrs.items()))


def _structural_graph():
    """concat of two width-sized parts, a grouped-query style expand, and a (heads, head_dim) tensor with
    shared (broadcast) gain and bias."""
    g = Graph()
    d_in, n = g.dim("in"), g.dim("hidden", width=1)
    kv, grp = g.dim("kv"), g.dim("grp", width=1)
    heads, hd = g.dim("heads", width=1), g.dim("head_dim")
    x = g.input("x", d_in)
    cat = g.concat([g.linear(x, n, "W1"), g.linear(x, n, "W2")], (g.dim("cat", width=1),), "cat")
    big = g.expand(g.linear(x, kv, "Wk"), (kv, grp), "rep", new=(1,))
    a = g.linear(x, (heads, hd), "Wa")
    shared_gain = g.gain(a, "shared_gain", (hd,))
    shared_bias = g.bias(a, "shared_bias", dims=(hd,), zero_init=False)
    g.loss(g.linear(cat, d_in, "Wout"))
    return g, (cat, big, shared_gain, shared_bias)


GRAPH, (CAT, BIG, SHARED_GAIN, SHARED_BIAS) = _structural_graph()
CONCAT_OP, EXPAND_OP = CAT.producer, BIG.producer
GAIN_OP, BIAS_OP = SHARED_GAIN.producer, SHARED_BIAS.producer
HDIT = hdit_graph()
LERP_OP, OFFSET_OP = _op(HDIT, "lerp"), _op(HDIT, "offset")
MUL_OP = _op(transformer(glu=True), "mul")
ADD_OP = _op(transformer(), "add")
SCALE_OP = _op(attention_block("scaled"), "scale")
RESIDUAL_OP = _op(deep_transformer(), "residual")
NORMALIZED_OP = _op(deep_transformer(stream="normalized"), "residual", normalized=True)
LOGIT_GAIN_OP = _op(deep_transformer(logit_scale=True), "gain")
MLP_BIAS = _op(mlp(), "bias")
RESHAPE_OP = _op(transformer(), "reshape")


def _act(fn):
    return _op(mlp(act=fn), "act", fn=fn)


# ----- the readings the claims carry ------------------------------------------------------------------------------

def test_elementwise_claims_exponent_readings():
    assert ACT_RELU_FORWARD.terms == ((("x", F(1)),),) and ACT_RELU_FORWARD.value("second_moment") == F(1, 2)
    assert ACT_BOUNDED_FORWARD.terms == ((("x", F(1)),),) and ACT_SIGMOID_FORWARD.terms == ((),)
    assert ACT_LIPSCHITZ.terms == ((("dx", F(1)),),) and ACT_BACKWARD.terms == ((("g", F(1)),),)
    assert ACT_BACKWARD_ADJOINT.terms == () and MUL_BACKWARD_ADJOINT.terms == () and BROADCAST_BACKWARD_ADJOINT.terms == ()
    assert MUL_FORWARD.terms == ((("a", F(1)), ("b", F(1))),)
    assert MUL_BACKWARD.terms == ((("g", F(1)), ("other", F(1))),)
    assert [dict(t) for t in MUL_DELTA.terms] == [{"da": 1, "b": 1}, {"a": 1, "db": 1}, {"da": 1, "db": 1}]
    assert ADD_FORWARD.terms == ADD_BOUND.terms == ((("a", F(1)),), (("b", F(1)),))
    assert ADD_BACKWARD.terms == ((("g", F(1)),),)
    assert GAIN_FORWARD.terms == ((("sigma", F(1)), ("x", F(1))),)
    assert GAIN_BACKWARD.terms == ((("g", F(1)), ("sigma", F(1))),)
    assert [dict(t) for t in GAIN_DELTA.terms] == [{"sigma": 1, "dx": 1}, {"mu": 1, "x": 1}, {"grown": 1, "dx": 1}]
    assert [dict(t) for t in RESIDUAL_FORWARD.terms] == [{"stream": 1}, {"factor": 1, "depth": F(1, 2), "branch": 1}]
    assert RESIDUAL_BACKWARD.terms == ((("g", F(1)), ("factor", F(1))),)
    assert NORMALIZED_RESIDUAL_FORWARD.terms == ((),)
    assert NORMALIZED_RESIDUAL_BACKWARD.terms == RESIDUAL_BACKWARD.terms
    assert [dict(t) for t in LERP_FORWARD.terms] == [{"a": 1}, {"sigma": 1, "b": 1}, {"sigma": 1, "a": 1}]
    assert LERP_BACKWARD.terms == ((("g", F(1)), ("sigma", F(1))),)
    assert [dict(t) for t in LERP_DELTA.terms] == [{"da": 1}, {"sigma": 1, "db": 1}, {"sigma": 1, "da": 1},
                                                   {"mu": 1, "a": 1}, {"mu": 1, "b": 1},
                                                   {"grown": 1, "db": 1}, {"grown": 1, "da": 1}]
    half = F(1, 2)
    assert [dict(t) for t in CONCAT_FORWARD.terms] == [{"a": 1, "size_a": half, "total": -half},
                                                       {"b": 1, "size_b": half, "total": -half}]
    assert EXPAND_FORWARD.terms == ((("x", F(1)),),)
    assert RESHAPE_FORWARD.terms == ((("x", F(1)),),)
    assert RESHAPE_BACKWARD_SCATTER.terms == (
        (("g", F(1)), ("output_size", F(1, 2)), ("input_size", F(-1, 2))),)
    # the sums over copies carry the same coefficients as the generic sum (claims.SUM_OF_MEAN_PLUS_NOISE)
    assert BROADCAST_BACKWARD_SUM.coef(0, "copies") == SUM_OF_MEAN_PLUS_NOISE.coef(0, "size")
    assert BROADCAST_BACKWARD_SUM.coef(1, "copies") == SUM_OF_MEAN_PLUS_NOISE.coef(1, "size")
    assert RESIDUAL_FORWARD.coef(1, "depth") == SUM_OF_MEAN_PLUS_NOISE.coef(1, "size") == rules.init_gain(Mono.of(depth=1)).coef("depth") \
        if hasattr(Mono, "coef") else True


# ----- (a) the claim's exponent equals the current rule: forward ---------------------------------------------------

def test_claim_exponent_equals_rule_forward_act():
    for fn in ("relu", "tanh", "gelu", "silu", "identity"):
        op = _act(fn)
        x = Mono.of(width=F(-1, 3))
        (got,) = rules.forward(op, [x], None, _Ctx())
        claim = {"relu": ACT_RELU_FORWARD}.get(fn, ACT_BOUNDED_FORWARD)
        if fn == "identity":
            assert got == x
        else:
            assert [got] == claim.exponent(x=x)
    (got,) = rules.forward(_act("sigmoid"), [Mono.of(width=F(-1, 3))], None, _Ctx())
    assert [got] == ACT_SIGMOID_FORWARD.exponent()  # O(1) whatever the input's scale (the fixed sigmoid finding)


def test_claim_exponent_equals_rule_forward_sums_and_products():
    for sigma in (SIGMA, None):
        p = rules.ParamScales(sigma, MU, Mono.of(width=F(1, 2)))
        assert rules.forward(MLP_BIAS, [X], p, _Ctx()) == ADD_FORWARD.exponent(a=X, b=sigma if sigma is not None else p.grown)
    assert rules.forward(ADD_OP, [X, Y], None, _Ctx()) == ADD_FORWARD.exponent(a=X, b=Y)
    assert rules.forward(OFFSET_OP, [X], None, _Ctx()) == ADD_FORWARD.exponent(a=X, b=ONE)
    assert rules.forward(MUL_OP, [X, Y], None, _Ctx()) == MUL_FORWARD.exponent(a=X, b=Y)
    p = rules.ParamScales(SIGMA, MU)
    assert rules.forward(LOGIT_GAIN_OP, [X], p, _Ctx()) == GAIN_FORWARD.exponent(sigma=SIGMA, x=X)
    assert rules.forward(SCALE_OP, [X], None, _Ctx(factor=DY)) == GAIN_FORWARD.exponent(sigma=DY, x=X)
    assert rules.forward(LERP_OP, [X, Y], p, _Ctx()) == LERP_FORWARD.exponent(a=X, b=Y, sigma=SIGMA)


def test_claim_exponent_equals_rule_forward_structural():
    parts = [X, Y]
    total = CONCAT_OP.output.size
    assert rules.forward(CONCAT_OP, parts, None, _Ctx()) == [
        CONCAT_FORWARD.exponent(a=x, size_a=t.size, total=total, b=x, size_b=t.size)[0]
        for x, t in zip(parts, CONCAT_OP.inputs)]
    assert rules.forward(EXPAND_OP, [X], None, _Ctx()) == EXPAND_FORWARD.exponent(x=X)
    assert rules.forward(RESHAPE_OP, [X], None, _Ctx()) == RESHAPE_FORWARD.exponent(x=X)


def test_claim_exponent_equals_rule_forward_residual():
    ctx = _Ctx(factor=Mono.of(depth=F(-1, 2)))
    stream, branch = Mono.of(width=F(1, 4)), Mono.of(width=F(-1, 4))
    out = rules.forward(RESIDUAL_OP, [stream, branch], None, ctx)
    kept, added = RESIDUAL_FORWARD.exponent(stream=stream, factor=ctx.factor(RESIDUAL_OP), depth=RESIDUAL_OP.attrs["depth"],
                                            branch=branch)
    assert out == [kept]
    ((constraint, bound),) = ctx.required
    assert constraint == added - kept and bound == ONE
    assert rules.forward(NORMALIZED_OP, [stream, branch], rules.ParamScales(SIGMA, MU), _Ctx()) == \
        NORMALIZED_RESIDUAL_FORWARD.exponent()


# ----- (a) delta ----------------------------------------------------------------------------------------------------

def test_claim_exponent_equals_rule_delta():
    ctx = _Ctx()
    p = rules.ParamScales(SIGMA, MU, Mono.of(width=F(1, 2)))
    for dx, mu in ((DX, MU), (DX, None), (None, MU), (None, None)):
        q = rules.ParamScales(SIGMA, mu)
        present = [t for t in (ADD_BOUND.exponent(a=dx, b=ONE)[0] if dx is not None else None, mu) if t is not None]
        assert rules.delta(MLP_BIAS, [X], [dx], q, ctx) == present
    for dx in (DX, None):
        got = rules.delta(_act("relu"), [X], [dx], None, ctx)
        assert got == ([] if dx is None else ACT_RELU_CHANGE.exponent(dx=dx))
        assert rules.delta(OFFSET_OP, [X], [dx], None, ctx) == got
    assert rules.delta(ADD_OP, [X, Y], [DX, DY], None, ctx) == ADD_BOUND.exponent(a=DX, b=DY)
    assert rules.delta(ADD_OP, [X, Y], [DX, None], None, ctx) == [DX]
    grown = MU * 2          # distinct from mu, to see which one each term reads
    for dx, mu in ((DX, MU), (None, MU), (DX, None)):
        got = rules.delta(LOGIT_GAIN_OP, [X], [dx], rules.ParamScales(SIGMA, mu, grown), ctx)
        want = [SIGMA + dx if dx is not None else None, mu + X if mu is not None else None,
                grown + dx if dx is not None else None]
        assert got == [t for t in want if t is not None]
    q = rules.ParamScales(SIGMA, MU, grown)
    got = rules.delta(LERP_OP, [X, Y], [DX, DY], q, ctx)
    assert got == LERP_DELTA.exponent(da=DX, db=DY, sigma=SIGMA, mu=MU, a=X, b=Y, grown=grown)
    assert rules.delta(LERP_OP, [X, Y], [DX, None], q, ctx) == [DX, SIGMA + DX, MU + X, MU + Y, grown + DX]
    # a frozen channel (no live update): only the input changes, through the init and grown parts of the weight
    frozen = rules.ParamScales(SIGMA, None, grown)
    assert rules.delta(LERP_OP, [X, Y], [DX, DY], frozen, ctx) == [DX, SIGMA + DY, SIGMA + DX, grown + DY, grown + DX]
    # the product delta (mul): the three terms of the claim
    assert rules.delta(MUL_OP, [X, Y], [DX, DY], None, ctx) == MUL_DELTA.exponent(da=DX, b=Y, a=X, db=DY)
    assert rules.delta(MUL_OP, [X, Y], [DX, None], None, ctx) == [DX + Y]
    assert rules.delta(SCALE_OP, [X], [DX], None, _Ctx(factor=DY)) == [DX + DY]
    assert rules.delta(EXPAND_OP, [X], [DX], None, ctx) == [DX]
    assert rules.delta(RESHAPE_OP, [X], [DX], None, ctx) == RESHAPE_FORWARD.exponent(x=DX)
    assert rules.delta(RESHAPE_OP, [X], [None], None, ctx) == []
    assert rules.delta(CONCAT_OP, [X, Y], [DX, DY], None, ctx) == [DX, DY]


# ----- (a) backward and parameter gradients ----------------------------------------------------------------------------

def test_claim_exponent_equals_rule_backward():
    A = TRAINING
    assert rules.backward(MLP_BIAS, [X], G, None, None, A) == ADD_BACKWARD.exponent(g=G)
    assert rules.backward(OFFSET_OP, [X], G, None, None, A) == ADD_BACKWARD.exponent(g=G)
    assert rules.backward(ADD_OP, [X, Y], G, None, None, A) == ADD_BACKWARD.exponent(g=G) * 2
    for fn in ("relu", "tanh", "gelu", "silu", "sigmoid"):
        assert rules.backward(_act(fn), [X], G, None, None, A) == ACT_BACKWARD.exponent(g=G)
    assert rules.backward(MUL_OP, [X, Y], G, None, None, A) == [*MUL_BACKWARD.exponent(g=G, other=Y),
                                                               *MUL_BACKWARD.exponent(g=G, other=X)]
    p = rules.ParamScales(SIGMA, MU)
    assert rules.backward(LOGIT_GAIN_OP, [X], G, p, None, A) == GAIN_BACKWARD.exponent(g=G, sigma=SIGMA)
    assert rules.backward(SCALE_OP, [X], G, None, DY, A) == GAIN_BACKWARD.exponent(g=G, sigma=DY)
    assert rules.backward(LERP_OP, [X, Y], G, p, None, A) == [G, *LERP_BACKWARD.exponent(g=G, sigma=SIGMA)]
    assert rules.backward(RESIDUAL_OP, [X, Y], G, None, DY, A) == [*ADD_BACKWARD.exponent(g=G),
                                                                   *RESIDUAL_BACKWARD.exponent(g=G, factor=DY)]
    # the normalised residual: the factor is the fixed factor times the learned step
    assert rules.backward(NORMALIZED_OP, [X, Y], G, p, DY, A) == [
        *ADD_BACKWARD.exponent(g=G), *NORMALIZED_RESIDUAL_BACKWARD.exponent(g=G, factor=DY + SIGMA)]
    assert rules.backward(CONCAT_OP, [X, Y], G, None, None, A) == [G, G]
    assert rules.backward(RESHAPE_OP, [X], G, None, None, A) == RESHAPE_BACKWARD_SCATTER.exponent(
        g=G, output_size=RESHAPE_OP.output.size, input_size=RESHAPE_OP.inputs[0].size)
    copies = EXPAND_OP.output.size - EXPAND_OP.inputs[0].size
    for assumptions, index in ((TRAINING, 0), (INIT, 1)):
        (got,) = rules.backward(EXPAND_OP, [X], G, None, None, assumptions)
        assert got == BROADCAST_BACKWARD_SUM.exponent(copies=copies, mean=G, noise=G)[index]


def test_claim_exponent_equals_rule_param_activation():
    for assumptions in (TRAINING, INIT):
        copies = _copies(BIAS_OP)
        assert copies != ONE and copies == Mono.of(width=1)
        assert rules.param_activation(BIAS_OP, [X], broadcast_mean(assumptions, BIAS_OP, ONE)) == copies
        assert rules.param_activation(BIAS_OP, [X], broadcast_mean(
            assumptions, BIAS_OP, Mono.of(width=-1))) == copies / 2
        zero = replace(assumptions, broadcast_means=((BIAS_OP.output.name, BroadcastMean(None)),))
        assert rules.param_activation(BIAS_OP, [X], zero) == copies / 2
        copies = _copies(GAIN_OP)
        gain = GAIN_PARAM_GRADIENT.exponent(copies=copies, x=X, mean=ONE, noise=ONE)
        assert rules.param_activation(GAIN_OP, [X], broadcast_mean(assumptions, GAIN_OP)) == gain[0].max(gain[1])
        for op in (LERP_OP, NORMALIZED_OP):
            expected = GAIN_PARAM_GRADIENT.exponent(copies=_copies(op), x=X.max(Y), mean=ONE, noise=ONE)[0]
            assert rules.param_activation(op, [X, Y], broadcast_mean(assumptions, op)) == expected
    # a norm's gain: the normalised input's entry scale (1 for an RMSNorm)
    norm = next(op for op in deep_transformer().ops if op.kind == "norm" and op.param is not None
                and _copies(op) != ONE)
    assert rules.param_activation(norm, [X], broadcast_mean(TRAINING, norm)) == GAIN_PARAM_GRADIENT.exponent(
        copies=_copies(norm), x=_l2_shift(norm), mean=ONE, noise=ONE)[0]


# ----- (b) the rule computes from the claim (fail until the rule reads rules.<CLAIM>) --------------------------------------

# needs rule integration
def test_act_relu_forward_claim_drives_the_rule(monkeypatch):
    patch_claim(monkeypatch, rules, "ACT_RELU_FORWARD", _scaled(ACT_RELU_FORWARD, 0, "x", 2))
    assert rules.forward(_act("relu"), [X], None, _Ctx()) == [X * 2]


# needs rule integration
def test_act_bounded_forward_claim_drives_the_rule(monkeypatch):
    patch_claim(monkeypatch, rules, "ACT_BOUNDED_FORWARD", _scaled(ACT_BOUNDED_FORWARD, 0, "x", 2))
    assert rules.forward(_act("tanh"), [Mono.of(width=F(-1, 3))], None, _Ctx()) == [Mono.of(width=F(-2, 3))]


@pytest.mark.parametrize("claim, prefix, field, backward", [(ACT_LIPSCHITZ, "lipschitz", "lipschitz_claim", False),
                                                            (ACT_BACKWARD, "backward", "backward_claim", True)])
def test_shared_act_claims_bound_every_activation_routed_to_them(claim, prefix, field, backward):
    """Each registry activation that reads a shared act claim (its own claim unset) has a constant there, at least its
    declared sup |phi'|, and the conjunct carrying it states the activation's executed op (forward for the delta,
    backward map for the gradient), as the differential test runs it under that name (`executed_activations`)."""
    constants = dict(claim.constants)
    executed = executed_activations(backward)
    conjuncts = claim.lean_identity.split("∧\n")
    routed = [name for name, act in ACTIVATIONS.items() if getattr(act, field) is None]
    for name in routed:
        assert float(constants[f"{prefix}_{name}"]) >= ACTIVATIONS[name].lipschitz, name
        (conjunct,) = [c for c in conjuncts if f"{{k_{prefix}_{name}}}" in c]
        assert executed[name] in conjunct, (name, executed[name], conjunct)
    assert set(constants) == {f"{prefix}_{name}" for name in routed}


def act_arms(direction: str) -> list[tuple[str | None, tuple[str, ...]]]:
    """(a claim it cites, None: none; its activations) per claim of each arm of the generated act rule's
    ``direction``, read through the arm's `If`s (an on-range activation's sub-Gaussian arm cites its sub-Gaussian
    claim, `act._by_fn`)."""
    case = getattr(Act().rule_set, direction)
    case = case[0] if isinstance(case, tuple) else case.then
    out = []
    for fns, body in case.cases:
        names = sorted({node.name for node in walk(body) if isinstance(node, Claim)})
        assert len(names) <= 1 or {fn for fn in fns if ACTIVATIONS[fn].on_range is None} == set(), (direction, fns)
        out += [(name, fns) for name in names] or [(None, fns)]
    return out


def _act_routes() -> list[tuple[str, str, tuple[str, ...]]]:
    """(direction, claim, activations) for every claim the generated act rule reads."""
    return [(direction, claim, fns) for direction in ("forward", "delta", "backward")
            for claim, fns in act_arms(direction) if claim is not None]


def _states(identity: str, term: str) -> bool:
    """`identity` applies the op heading ``term`` (`Ops.relu (x i)` -> `Ops.relu`, not `Ops.relu6`)."""
    return re.search(rf"(?<![\w.]){re.escape(term.split()[0])}(?![\w.])", identity) is not None


@pytest.mark.parametrize("direction, claim, fns", _act_routes())
def test_act_claims_state_every_activation_routed_to_them(direction, claim, fns):
    """A claim the act rule reads states each activation routed to it as executed: the forward op for a forward or
    delta claim, the backward map for a gradient claim, as the differential test runs it (`executed_activations`)."""
    executed = executed_activations(backward=direction == "backward")
    identity = getattr(claims, claim).lean_identity
    assert [fn for fn in fns if fn not in executed or not _states(identity, executed[fn])] == []


def test_bounded_decay_lean_constants_are_the_registry_ones():
    """Ops/Gates.lean's `boundedDecay` and `boundedDecayVjp` (exp and its chain rule) use the registry's log floor and
    float32 gap."""
    text = (FORMAL / "TensorEngine" / "Ops" / "Gates.lean").read_text(encoding="utf-8")
    for name in ("boundedDecay", "boundedDecayVjp"):
        body = text.split(f"\ndef {name} ", 1)[1].split("\n\n", 1)[0]
        assert {-float(k) for k in re.findall(r"-Scalar\.ofNat (\d+)", body)} == {DECAY_LOG_FLOOR}
        assert [1 / int(k) for k in re.findall(r"1 - 1 / Scalar\.ofNat (\d+)", body)] == [DECAY_FLOAT32_GAP]


# needs rule integration
def test_act_lipschitz_claim_drives_the_rule(monkeypatch):
    patch_claim(monkeypatch, rules, "ACT_LIPSCHITZ", _scaled(ACT_LIPSCHITZ, 0, "dx", 2))
    assert rules.delta(_act("abs"), [X], [DX], None, _Ctx()) == [DX * 2]


# needs rule integration
def test_act_backward_claim_drives_the_rule(monkeypatch):
    patch_claim(monkeypatch, rules, "ACT_BACKWARD", _scaled(ACT_BACKWARD, 0, "g", 2))
    assert rules.backward(_act("relu"), [X], G, None, None, TRAINING) == [G * 2]


def _decided(field, *ops):
    """A context whose `Assumptions` field ``field`` names ``ops`` (the uses `measurable` decides)."""
    ctx = _Ctx()
    ctx.assumptions = replace(TRAINING, **{field: tuple(op.output.name for op in ops)})
    return ctx


# needs rule integration
@pytest.mark.parametrize("name,decided", [("ADD_FORWARD", True), ("ADD_ORTHOGONAL_PARTS", False)])
def test_add_forward_claim_drives_the_rule(monkeypatch, name, decided):
    """A sum reads `add_forward` where its parts are decided orthogonal (`Assumptions.orthogonal_sums`), else
    `add_orthogonal_parts`."""
    patch_claim(monkeypatch, rules, name, _scaled(getattr(claims, name), 1, "b", 2))
    ctx = _decided("orthogonal_sums", *((ADD_OP, OFFSET_OP, MLP_BIAS) if decided else ()))
    assert rules.forward(ADD_OP, [X, Y], None, ctx) == [X, Y * 2]
    assert rules.forward(OFFSET_OP, [X], None, ctx) == [X, ONE]
    p = rules.ParamScales(SIGMA, MU)
    assert rules.forward(MLP_BIAS, [X], p, ctx) == [X, SIGMA * 2]


# needs rule integration
def test_add_bound_claim_drives_the_rule(monkeypatch):
    patch_claim(monkeypatch, rules, "ADD_BOUND", _scaled(ADD_BOUND, 0, "a", 2))
    assert rules.delta(ADD_OP, [X, Y], [DX, DY], None, _Ctx()) == [DX * 2, DY]


# needs rule integration
def test_add_backward_claim_drives_the_rule(monkeypatch):
    patch_claim(monkeypatch, rules, "ADD_BACKWARD", _scaled(ADD_BACKWARD, 0, "g", 2))
    assert rules.backward(ADD_OP, [X, Y], G, None, None, TRAINING) == [G * 2, G * 2]
    assert rules.backward(MLP_BIAS, [X], G, None, None, TRAINING) == [G * 2]


# needs rule integration
def test_mul_forward_claim_drives_the_rule(monkeypatch):
    patch_claim(monkeypatch, rules, "MUL_FORWARD", _scaled(MUL_FORWARD, 0, "a", 2))
    assert rules.forward(MUL_OP, [X, Y], None, _Ctx()) == [X * 2 + Y]


# needs rule integration
def test_mul_backward_claim_drives_the_rule(monkeypatch):
    patch_claim(monkeypatch, rules, "MUL_BACKWARD", _scaled(MUL_BACKWARD, 0, "other", 2))
    assert rules.backward(MUL_OP, [X, Y], G, None, None, TRAINING) == [G + Y * 2, G + X * 2]


# needs rule integration
def test_mul_delta_claim_drives_the_rule(monkeypatch):
    patch_claim(monkeypatch, rules, "MUL_DELTA", _scaled(MUL_DELTA, 0, "b", 2))
    assert rules.delta(MUL_OP, [X, Y], [DX, DY], None, _Ctx()) == [DX + Y * 2, X + DY, DX + DY]


# needs rule integration
def test_gain_forward_claim_drives_the_rule(monkeypatch):
    patch_claim(monkeypatch, rules, "GAIN_FORWARD", _scaled(GAIN_FORWARD, 0, "sigma", 2))
    p = rules.ParamScales(SIGMA, MU)
    assert rules.forward(LOGIT_GAIN_OP, [X], p, _Ctx()) == [SIGMA * 2 + X]
    assert rules.forward(SCALE_OP, [X], None, _Ctx(factor=DY)) == [DY * 2 + X]       # scale: same identity


# needs rule integration
def test_gain_backward_claim_drives_the_rule(monkeypatch):
    patch_claim(monkeypatch, rules, "GAIN_BACKWARD", _scaled(GAIN_BACKWARD, 0, "sigma", 2))
    assert rules.backward(LOGIT_GAIN_OP, [X], G, rules.ParamScales(SIGMA, MU), None, TRAINING) == [G + SIGMA * 2]
    assert rules.backward(SCALE_OP, [X], G, None, DY, TRAINING) == [G + DY * 2]


# needs rule integration
def test_gain_delta_claim_drives_the_rule(monkeypatch):
    patch_claim(monkeypatch, rules, "GAIN_DELTA", _scaled(GAIN_DELTA, 1, "x", 2))
    p = rules.ParamScales(SIGMA, MU, MU)
    assert rules.delta(LOGIT_GAIN_OP, [X], [DX], p, _Ctx()) == [SIGMA + DX, MU + X * 2, MU + DX]
    patch_claim(monkeypatch, rules, "GAIN_DELTA", _scaled(GAIN_DELTA, 2, "dx", 2))
    assert rules.delta(LOGIT_GAIN_OP, [X], [DX], p, _Ctx())[2] == MU + DX * 2


# needs rule integration
def test_broadcast_backward_sum_claim_drives_the_rule(monkeypatch):
    changed = _scaled(BROADCAST_BACKWARD_SUM, 1, "copies", 2)
    patch_claim(monkeypatch, rules, "BROADCAST_BACKWARD_SUM", changed)
    copies = _copies(BIAS_OP)
    assert rules.param_activation(BIAS_OP, [X], broadcast_mean(TRAINING, BIAS_OP)) == \
        changed.exponent(copies=copies, mean=ONE, noise=ONE)[1]
    big = EXPAND_OP.output.size - EXPAND_OP.inputs[0].size
    assert rules.backward(EXPAND_OP, [X], G, None, None, TRAINING) == [G + big]


# needs rule integration
def test_gain_param_gradient_claim_drives_the_rule(monkeypatch):
    changed = _scaled(GAIN_PARAM_GRADIENT, 1, "copies", 2)
    patch_claim(monkeypatch, rules, "GAIN_PARAM_GRADIENT", changed)
    assert rules.param_activation(GAIN_OP, [X], broadcast_mean(TRAINING, GAIN_OP)) == changed.exponent(
        copies=_copies(GAIN_OP), x=X, mean=ONE, noise=ONE)[1]


# needs rule integration
@pytest.mark.parametrize("name,decided", [("RESIDUAL_FORWARD", True), ("RESIDUAL_UNCORRELATED_WRITES", False)])
def test_residual_forward_claim_drives_the_rule(monkeypatch, name, decided):
    """The kept stream term comes from claims.RESIDUAL_FORWARD where the writes are decided uncorrelated
    (`Assumptions.uncorrelated_writes`), else RESIDUAL_UNCORRELATED_WRITES; the depth constraint reads
    claims.RESIDUAL_DEPTH_BOUND (round 2; its drive test is in tests/test_claims_composition.py)."""
    patch_claim(monkeypatch, rules, name, _scaled(getattr(claims, name), 0, "stream", 2))
    stream, branch = Mono.of(width=F(1, 4)), Mono.of(width=F(-1, 4))
    ctx = _decided("uncorrelated_writes", *((RESIDUAL_OP,) if decided else ()))
    assert rules.forward(RESIDUAL_OP, [stream, branch], None, ctx) == [stream * 2]


# needs rule integration
def test_residual_backward_claim_drives_the_rule(monkeypatch):
    patch_claim(monkeypatch, rules, "RESIDUAL_BACKWARD", _scaled(RESIDUAL_BACKWARD, 0, "factor", 2))
    assert rules.backward(RESIDUAL_OP, [X, Y], G, None, DY, TRAINING) == [G, G + DY * 2]


# needs rule integration
def test_normalized_residual_backward_claim_drives_the_rule(monkeypatch):
    patch_claim(monkeypatch, rules, "NORMALIZED_RESIDUAL_BACKWARD", _scaled(NORMALIZED_RESIDUAL_BACKWARD, 0, "factor", 2))
    p = rules.ParamScales(SIGMA, MU)
    assert rules.backward(NORMALIZED_OP, [X, Y], G, p, DY, TRAINING) == [G, G + (DY + SIGMA) * 2]


# needs rule integration
def test_normalized_residual_forward_claim_drives_the_rule(monkeypatch):
    patch_claim(monkeypatch, rules, "NORMALIZED_RESIDUAL_FORWARD", _with_terms(NORMALIZED_RESIDUAL_FORWARD, ()))
    assert rules.forward(NORMALIZED_OP, [X, Y], rules.ParamScales(SIGMA, MU), _Ctx()) == []


# needs rule integration
def test_lerp_claims_drive_the_rule(monkeypatch):
    p = rules.ParamScales(SIGMA, MU, MU)
    patch_claim(monkeypatch, rules, "LERP_FORWARD", _scaled(LERP_FORWARD, 1, "sigma", 2))
    assert rules.forward(LERP_OP, [X, Y], p, _Ctx()) == [X, SIGMA * 2 + Y, SIGMA + X]
    patch_claim(monkeypatch, rules, "LERP_BACKWARD", _scaled(LERP_BACKWARD, 0, "sigma", 2))
    assert rules.backward(LERP_OP, [X, Y], G, p, None, TRAINING) == [G, G + SIGMA * 2]
    patch_claim(monkeypatch, rules, "LERP_DELTA", _scaled(LERP_DELTA, 3, "mu", 2))
    got = rules.delta(LERP_OP, [X, Y], [DX, DY], p, _Ctx())
    assert got[3] == MU * 2 + X
    patch_claim(monkeypatch, rules, "LERP_DELTA", _scaled(LERP_DELTA, 5, "db", 2))
    assert rules.delta(LERP_OP, [X, Y], [DX, DY], p, _Ctx())[5] == MU + DY * 2


# needs rule integration
def test_structural_claims_drive_the_rule(monkeypatch):
    patch_claim(monkeypatch, rules, "CONCAT_FORWARD", _scaled(CONCAT_FORWARD, 0, "a", 2))
    assert rules.forward(CONCAT_OP, [X, Y], None, _Ctx()) == [X * 2, Y * 2]
    assert rules.delta(CONCAT_OP, [X, Y], [DX, None], None, _Ctx()) == [DX * 2]
    patch_claim(monkeypatch, rules, "CONCAT_FORWARD", _scaled(CONCAT_FORWARD, 0, "size_a", 1))
    # every part goes through the claim's first (per-part) term
    assert rules.forward(CONCAT_OP, [X, Y], None, _Ctx()) == [X + CONCAT_OP.inputs[0].size / 2, Y + CONCAT_OP.inputs[1].size / 2]
    # concat backward: a slice of g (claims.SELECT_FORWARD)
    patch_claim(monkeypatch, rules, "SELECT_FORWARD", _scaled(SELECT_FORWARD, 0, "x", 2))
    assert rules.backward(CONCAT_OP, [X, X], G, None, None, INIT) == [G * 2, G * 2]
    patch_claim(monkeypatch, rules, "SELECT_FORWARD", SELECT_FORWARD)
    patch_claim(monkeypatch, rules, "EXPAND_FORWARD", _scaled(EXPAND_FORWARD, 0, "x", 2))
    assert rules.forward(EXPAND_OP, [X], None, _Ctx()) == [X * 2]
    patch_claim(monkeypatch, rules, "RESHAPE_FORWARD", _scaled(RESHAPE_FORWARD, 0, "x", 2))
    assert rules.forward(RESHAPE_OP, [X], None, _Ctx()) == [X * 2]
    assert rules.delta(RESHAPE_OP, [X], [DX], None, _Ctx()) == [DX * 2]
    patch_claim(monkeypatch, rules, "RESHAPE_BACKWARD_SCATTER",
                _scaled(RESHAPE_BACKWARD_SCATTER, 0, "g", 2))
    assert rules.backward(RESHAPE_OP, [X], G, None, None, TRAINING) == [G * 2]
    patch_claim(monkeypatch, rules, "SELECT_BACKWARD_SCATTER",
                _scaled(SELECT_BACKWARD_SCATTER, 0, "output_size", 1))
    graph = Graph()
    source = graph.input("source", graph.dim("source_width", width=1))
    selection = graph.slice(source, (graph.dim("selected"),), "selected").producer
    patch_claim(monkeypatch, rules, "SELECT_FORWARD", _scaled(SELECT_FORWARD, 0, "x", 2))
    assert rules.forward(selection, [X], None, _Ctx()) == [X * 2]
    assert rules.backward(selection, [X], G, None, None, TRAINING) == [
        G + selection.output.size - selection.inputs[0].size / 2]


def test_reshape_refuses_an_order_that_is_not_a_permutation():
    graph = Graph()
    x = graph.input("x", graph.dim("a"))
    graph.reshape(x, x.dims, "kept", order=(0,))
    with pytest.raises(ValueError, match="order \\(0, 0\\) is not a permutation"):
        graph.reshape(x, x.dims, "doubled", order=(0, 0))


@pytest.mark.parametrize("selector, repeats", [
    (None, True), (0, False), (slice(0, 2), False), ([0, 2], False), ([-1, -3], False), ([True, False, True], False),
    ([0, 0, 2], True), ([2, -1], True), ([[0, 1]], True)])
def test_a_selection_repeats_entries_unless_its_index_map_is_injective(selector, repeats):
    """`reshape.repeats_entries`: an unrecorded map, a repeated index, or indices of mixed signs (which can name one
    position twice) may repeat; a range, an integer, a mask and distinct indices of one sign cannot."""
    from tensor_engine.primitives.reshape import repeats_entries
    graph = Graph()
    x = graph.input("x", graph.dim("in"))
    index = None if selector is None else (1, selector)
    assert repeats_entries(graph.slice(x, x.dims, "selected", position_index=index).producer) is repeats
    assert not repeats_entries(graph.slice(x, x.dims, "range", {0: (Fraction(0), Fraction(1, 2))}).producer)
    assert not repeats_entries(graph.reshape(x, x.dims, "regroup").producer)


def test_reshape_backward_rejects_an_output_that_outgrows_its_input():
    graph = Graph()
    source = graph.input("source", graph.dim("source_width"))
    grown = graph.slice(source, (graph.dim("grown_width", width=1),), "grown").producer
    with pytest.raises(ValueError, match="injective selection"):
        rules.backward(grown, [X], G, None, None, TRAINING)


# needs rule integration
def test_act_relu_constant_is_exact():
    """constants.act_rms('relu') is claims.ACT_RELU_FORWARD's exact sqrt(1/2) (it is Gauss-Hermite quadrature
    today, equal to ~1e-16: relu^2 = z^2 on z > 0 integrates exactly against the symmetric nodes)."""
    from tensor_engine import constants
    assert constants.act_rms("relu") == math.sqrt(0.5)
    assert constants.act_rms("relu", 3.0) == 3.0 * math.sqrt(0.5)


def test_act_constants_satisfy_the_provable_brackets():
    """claims.ACT_GAUSSIAN_MOMENTS (proved in Lean) brackets the quadrature constants of constants.py (v = input_rms^2 = 1):
    E[tanh^2] <= min(v, 1), E[silu^2] <= v, E[sigmoid^2] = 1/4 + E[tanh(z/2)^2] / 4 in [1/4, 1]."""
    from tensor_engine import constants
    for rms in (0.5, 1.0, 2.0):
        v = rms ** 2
        assert constants.act_rms("tanh", rms) ** 2 <= min(v, 1.0)
        assert constants.act_rms("silu", rms) ** 2 <= v
        sigmoid_ms = constants.act_rms("sigmoid", rms) ** 2
        assert 0.25 <= sigmoid_ms <= 1.0
        assert sigmoid_ms == pytest.approx(0.25 + constants.act_rms("tanh", rms / 2) ** 2 / 4, abs=1e-12)


def test_act_relu_constant_agrees_with_quadrature():
    from tensor_engine import constants
    assert abs(constants.act_rms("relu") - math.sqrt(float(ACT_RELU_FORWARD.value("second_moment")))) < 1e-14


# ----- findings ---------------------------------------------------------------------------------------------------------

def test_sigmoid_forward_rule_matches_claim():
    """Engine finding (fixed): sigmoid(z) -> 1/2 as z -> 0, so a sigmoid's output is O(1) (claims.ACT_SIGMOID_FORWARD)."""
    x = Mono.of(width=F(-1, 3))
    assert rules.forward(_act("sigmoid"), [x], None, _Ctx()) == ACT_SIGMOID_FORWARD.exponent()


def test_hardsigmoid_forward_rule_matches_claim():
    x = Mono.of(width=F(-1, 3))
    assert rules.forward(_act("hardsigmoid"), [x], None, _Ctx()) == ACT_HARDSIGMOID_FORWARD.exponent()


def test_hardsigmoid_output_stays_nonzero_as_input_shrinks():
    """Independent execution check: this calls torch, not the claim used by the exponent rule."""
    gen = torch.Generator().manual_seed(19)
    z = torch.randn(20000, generator=gen, dtype=torch.float64)
    rms = [torch.nn.functional.hardsigmoid(scale * z).square().mean().sqrt().item()
           for scale in (1.0, 0.1, 0.01, 0.001)]
    assert rms[-1] == pytest.approx(0.5, abs=1e-4)
    assert min(rms) > 0.49


@pytest.mark.parametrize("scale", [0.01, 1.0, 3.0, 30.0])
def test_hardsigmoid_second_moment_on_symmetric_laws(scale):
    """claims.ACT_HARDSIGMOID_FORWARD on non-Gaussian symmetric laws (two points +-a, uniform on [-a, a], a Laplace
    sample with its mirror image): 1/4 <= E hardsigmoid(z)^2 <= 1, executed by torch."""
    gen = torch.Generator().manual_seed(23)
    tail = -scale * torch.rand(50000, generator=gen, dtype=torch.float64).log()
    for z in (torch.tensor([-scale, scale], dtype=torch.float64),
              torch.linspace(-scale, scale, 100001, dtype=torch.float64), torch.cat([tail, -tail])):
        moment = torch.nn.functional.hardsigmoid(z).square().mean().item()
        assert 0.25 - 1e-12 <= moment <= 1.0


def test_sigmoid_output_is_order_one_numerically():
    """The finding above, measured: the RMS of sigmoid(s z) stays ~1/2 as the input scale s shrinks, while relu / tanh /
    silu shrink with s."""
    gen = torch.Generator().manual_seed(0)
    z = torch.randn(200000, generator=gen, dtype=torch.float64)
    rms = {fn: [(torch_fn(s * z).pow(2).mean().sqrt() / s if fn != "sigmoid" else torch_fn(s * z).pow(2).mean().sqrt()).item()
                for s in (1.0, 0.1, 0.01)]
           for fn, torch_fn in (("sigmoid", torch.sigmoid), ("tanh", torch.tanh), ("silu", torch.nn.functional.silu))}
    assert all(0.49 < r < 0.56 for r in rms["sigmoid"])            # does not shrink with s
    assert rms["tanh"][-1] == pytest.approx(1.0, abs=0.01) and rms["silu"][-1] == pytest.approx(0.5, abs=0.01)


def test_gain_and_lerp_delta_keep_second_order_terms():
    """Engine finding (fixed in round 2): the gain / lerp delta rules dropped the second-order change terms (dx dw;
    dw db, dw da), which the product change (claims.MUL_DELTA: mul, contract, attend) keeps. A gain of scale N^0 on an
    input of scale N^-1/2 that changes by N^0, updated by a step of scale N^1/2 (mu > sigma), changes its output by dx
    dw ~ N^1/2, above both first-order terms (sigma + dx = 0, mu + x = 0): the old rule allowed that step (it set the nGPT logit
    scale's lr to n^1/2 in `deep_transformer(logit_scale=True)`, pre-norm or normalized stream; now 1)."""
    sigma, mu, dx, x = Mono(), Mono.of(width=F(1, 2)), Mono(), Mono.of(width=F(-1, 2))
    p = rules.ParamScales(sigma, mu, mu)          # the engine's convention: grown = mu
    terms = rules.delta(LOGIT_GAIN_OP, [x], [dx], p, _Ctx())
    assert terms == [sigma + dx, mu + x, mu + dx] and mono_max(terms) == mu + dx
    assert len(rules.delta(LERP_OP, [X, Y], [DX, DY], p, _Ctx())) == 7
    # measured: (x + dx)(w + dw) - x w with those sizes grows like N^1/2 (the second-order term)
    gen = torch.Generator().manual_seed(7)
    slopes = []
    for N in (256, 4096):
        xs = torch.randn(N, generator=gen, dtype=torch.float64) * N ** -0.5
        dxs, w = torch.randn(N, generator=gen, dtype=torch.float64), torch.ones(N, dtype=torch.float64)
        dw = torch.randn(N, generator=gen, dtype=torch.float64) * N ** 0.5
        slopes.append(((xs + dxs) * (w + dw) - xs * w).pow(2).mean().sqrt().item())
    assert math.log(slopes[1] / slopes[0]) / math.log(16) == pytest.approx(0.5, abs=0.05)


def test_logit_scale_step_is_order_one():
    """The finding above in the derivation: the learned logit scale's step is now O(1) (was n^1/2) for every
    optimizer, with a pre-norm or a normalized (nGPT) stream."""
    from tensor_engine import derive_for
    from tensor_engine.calculus import ADAM, MUON, SGD
    for stream in ("prenorm", "normalized"):
        kwargs = {"stream": stream} if stream == "normalized" else {}
        for opt in (ADAM, SGD, MUON):
            d = derive_for(deep_transformer(logit_scale=True, **kwargs), opt)
            assert d.params["logit_scale"].mu == Mono(), (stream, opt.name)


def test_concat_backward_in_training_follows_the_forward_shares():
    """In training a downstream grown weight adds a part of g proportional to cat(xs): slice i gets g + x_i - x_cat
    when that exceeds g. Parts at the same entry scale give g (no change for the engine's graphs); a size-1 part at
    scale N next to a size-N part at scale 1 (cat ~ N^1/2) gets g + 1/2."""
    g = Graph()
    wide, one, cat = g.dim("wide", width=1), g.dim("one"), g.dim("cat", width=1)
    x = g.input("x", g.dim("in"))
    op = g.concat([g.linear(x, wide, "Wa"), g.linear(x, one, "Wb")], (cat,), "cat").producer
    big = Mono.of(width=1)
    assert rules.backward(op, [Mono(), big], G, None, None, TRAINING) == [G, G + Mono.of(width=F(1, 2))]
    assert rules.backward(op, [Mono(), big], G, None, None, INIT) == [G, G]
    assert rules.backward(CONCAT_OP, [X, X], G, None, None, TRAINING) == [G, G]


def test_concat_rule_is_size_weighted():
    """Engine finding (fixed in round 2): ms(cat(a, b)) = (m ms(a) + n ms(b)) / (m + n) (claims.CONCAT_FORWARD), so the
    scale of a concatenation is the max of the parts' only for comparable sizes. A part of fixed size 1 at scale N next
    to a part of size N at scale 1 gives RMS ~ N^(1/2) (its energy N^2 is spread over N entries); the old rule (the max
    over the parts) said N^1, the size-weighted rule says N^(1/2), as measured."""
    g = Graph()
    wide, one, cat = g.dim("wide", width=1), g.dim("one"), g.dim("cat", width=1)
    x = g.input("x", g.dim("in"))
    op = g.concat([g.linear(x, wide, "Wa"), g.linear(x, one, "Wb")], (cat,), "cat").producer
    scale = Mono.of(width=1)
    assert mono_max(rules.forward(op, [Mono(), scale], None, _Ctx())) == Mono.of(width=F(1, 2))
    assert rules.delta(op, [Mono(), scale], [None, scale], None, _Ctx()) == [Mono.of(width=F(1, 2))]
    gen = torch.Generator().manual_seed(5)
    rms = []
    for N in (256, 16384):
        parts = [torch.randn(N, 64, generator=gen, dtype=torch.float64), torch.randn(1, 64, generator=gen, dtype=torch.float64) * N]
        rms.append(torch.cat(parts).pow(2).mean().sqrt().item())
    assert math.log(rms[1] / rms[0]) / math.log(64) == pytest.approx(0.5, abs=0.05)   # measured slope: N^(1/2)


def test_concat_without_a_dominant_part_is_refused_by_the_builder_and_read_only_for_a_present_part():
    """Parts growing along different axes have no single leading part (their sum is an envelope): the builder refuses,
    and so does the rule on an op made without it, but only when a part contributes."""
    g = Graph()
    wide, deep, cat = g.dim("wide", width=1), g.dim("deep", depth=1), g.dim("cat", width=1, depth=1)
    x = g.input("x", g.dim("in"))
    parts = (g.linear(x, wide, "Wa"), g.linear(x, deep, "Wb"))
    with pytest.raises(ValueError, match="no part dominates the size"):
        g.concat(list(parts), (cat,), "cat")
    op = g._op("concat", parts, (cat,), "cat", along="features", axis=cat).producer
    with pytest.raises(ValueError, match="no part dominates the size"):
        rules.forward(op, [Mono(), Mono()], None, _Ctx())
    with pytest.raises(ValueError, match="no part dominates the size"):
        rules.delta(op, [Mono(), Mono()], [Mono(), None], None, _Ctx())
    assert rules.delta(op, [Mono(), Mono()], [None, None], None, _Ctx()) == []


# ----- numeric sanity of a few claims (statements are proved in Lean; this guards against vacuous readings) -----------------

def test_relu_second_moment_half():
    gen = torch.Generator().manual_seed(1)
    z = torch.randn(1000000, generator=gen, dtype=torch.float64) * 3.0
    assert (torch.relu(z).pow(2).mean() / z.pow(2).mean()).item() == pytest.approx(0.5, abs=0.01)


def test_mul_second_moment_product_of_second_moments():
    gen = torch.Generator().manual_seed(2)
    a = torch.randn(1000000, generator=gen, dtype=torch.float64) * 2.0 + 0.7       # not mean zero: independence only
    b = torch.randn(1000000, generator=gen, dtype=torch.float64) * 0.5
    assert ((a * b).pow(2).mean() / (a.pow(2).mean() * b.pow(2).mean())).item() == pytest.approx(1.0, abs=0.02)


def test_residual_stack_second_moment():
    """E[(x0 + a sum_l b_l)^2] = x0^2 + L a^2 s^2 for independent mean-zero branches."""
    gen = torch.Generator().manual_seed(3)
    L, a, s, x0 = 64, 0.25, 0.8, 1.0
    b = torch.randn(20000, L, generator=gen, dtype=torch.float64) * s
    out = x0 + a * b.sum(1)
    assert out.pow(2).mean().item() == pytest.approx(x0 ** 2 + L * a * a * s * s, rel=0.03)


def test_normalized_residual_unit_rms():
    from tensor_engine import torch_ops
    gen = torch.Generator().manual_seed(4)
    x, br = torch.randn(5, 7, 128, generator=gen, dtype=torch.float64), torch.randn(5, 7, 128, generator=gen, dtype=torch.float64) * 30
    step = torch.rand(128, generator=gen, dtype=torch.float64) * 0.5
    out = torch_ops.normalized_residual(x, br, step, 0.7)
    assert out.pow(2).mean(-1).sub(1).abs().max().item() < 1e-9


# ----- the sum identities need only pairwise uncorrelated terms (Lean: hypothesis E[xi_c xi_c'] = 0, c != c') -------
# The family xi_c = S_c Z (independent random signs S_c, ONE shared Gaussian Z) is mean zero and pairwise
# uncorrelated, E[S_c S_c' Z^2] = 0, but dependent (xi_c^2 = Z^2 for every c). The weakened claims cover it; the
# old iIndepFun / IndepFun statements did not (they are kept as the `*_identity_of_indep` corollaries).

from tensor_engine import torch_ops  # noqa: E402  (the executed ops the claims are about)

def test_relu_change_floor_holds_on_symmetric_pairs_and_fails_on_the_inactive_half():
    """ACT_RELU_CHANGE through `torch_ops.act`: Delta(x, d) - Delta(-x, -d) = d exactly; on jointly sign-symmetric pairs
    E Delta^2 >= floor E d^2, with equality at x = -d / 2 (the floor is sharp); on entries active before and after the
    step Delta = d; a change on the inactive half (x, x + d < 0, not symmetric) is removed, ratio 0 < floor."""
    floor = float(ACT_RELU_CHANGE.value("relu_pairing_floor"))
    gen = torch.Generator().manual_seed(0)
    z, w = (torch.randn(200000, generator=gen, dtype=torch.float64) for _ in range(2))
    sign = torch.randint(0, 2, z.shape, generator=gen).to(torch.float64) * 2 - 1

    def delta(x, d):
        return torch_ops.act(x + d, "relu") - torch_ops.act(x, "relu")

    def ratio(x, d):
        return float(delta(x, d).pow(2).mean() / d.pow(2).mean())

    assert torch.allclose(delta(z, w) - delta(-z, -w), w, rtol=0, atol=1e-15)
    for x0, d0 in ((z, w), (-z.abs(), -0.5 * z.abs()), (-0.5 * w, w)):
        assert ratio(sign * x0, sign * d0) >= floor - 0.01          # (x, d) =d (-x, -d): random joint sign
    assert ratio(-0.5 * w, w) == pytest.approx(floor, abs=1e-12)
    active = z.abs() + 0.1 * w.abs()
    assert torch.equal(delta(active, 0.1 * w), active + 0.1 * w - active)
    assert ratio(-z.abs(), -w.abs()) == 0.0


@pytest.mark.parametrize("fn", ["tanh", "sigmoid"])
def test_saturating_change_floor_holds_in_range_and_collapses_when_saturated(fn):
    """ACT_SATURATING_CHANGE through `torch_ops.act`: c(R)^2 ms(d_R) <= ms(Delta) (R = 1, 3) with margin to spare; with
    the input pushed into saturation (x = s + |z|) ms(Delta) / ms(d) collapses, the case `ACT_CHANGE_IN_RANGE` excludes."""
    gen = torch.Generator().manual_seed(0)
    z, d = (torch.randn(200000, generator=gen, dtype=torch.float64) for _ in range(2))

    def derivative(y):
        t = torch.tanh(y) if fn == "tanh" else torch.sigmoid(y)
        return 1 - t * t if fn == "tanh" else t * (1 - t)

    def ms_delta(x):
        return float((torch_ops.act(x + d, fn) - torch_ops.act(x, fn)).pow(2).mean())

    for R in (1.0, 3.0):
        inside = ((z.abs() <= R) & ((z + d).abs() <= R)).to(z.dtype)
        floor = float(derivative(torch.tensor(R, dtype=torch.float64))) ** 2 * float((d * inside).pow(2).mean())
        assert floor <= ms_delta(z) <= (1 if fn == "tanh" else 0.25) ** 2 * float(d.pow(2).mean())
        assert floor <= 0.9 * ms_delta(z)
    ratios = [ms_delta(s + z.abs()) / float(d.pow(2).mean()) for s in (5.0, 10.0, 20.0)]
    assert ratios[0] < 0.1 * ms_delta(z) / float(d.pow(2).mean())
    assert ratios == sorted(ratios, reverse=True) and ratios[-1] < 1e-6


def _uncorrelated_dependent(samples, K, seed, s=1.0):
    gen = torch.Generator().manual_seed(seed)
    z = torch.randn(samples, 1, generator=gen, dtype=torch.float64)
    signs = torch.randint(0, 2, (samples, K), generator=gen).to(torch.float64) * 2 - 1
    xi = signs * z * s
    # the family is dependent (equal squares) yet uncorrelated (the hypothesis of the weakened claims)
    assert torch.equal(xi[:, 0].pow(2), xi[:, 1].pow(2))
    assert abs((xi[:, 0] * xi[:, 1]).mean().item()) < 0.02 * s * s
    return xi


def test_weakened_claims_state_the_uncorrelated_hypothesis():
    for claim in (BROADCAST_BACKWARD_SUM, GAIN_PARAM_GRADIENT, RESIDUAL_FORWARD):
        assert "iIndepFun" not in claim.lean_identity and "≠" in claim.lean_identity
    for claim in (ADD_FORWARD, LERP_FORWARD):
        assert "IndepFun" not in claim.lean_identity and "X ω * Y ω = 0" in claim.lean_identity
    for claim in (MUL_FORWARD, MUL_BACKWARD):               # needs X^2, Y^2 uncorrelated: independence kept
        assert "IndepFun" in claim.lean_identity
    from tensor_engine.claims.elementwise import EXTRA_THEOREMS
    for name in ("add_forward", "lerp_forward", "broadcast_backward_sum", "gain_param_gradient", "residual_forward"):
        assert f"{name}_identity_of_indep" in EXTRA_THEOREMS
    for claim in (BROADCAST_BACKWARD_SUM, GAIN_PARAM_GRADIENT, RESIDUAL_FORWARD):   # per-term second moments
        assert "s ^ 2" not in claim.lean_identity and "∑" in claim.lean_identity
        assert f"{claim.name}_identity_equal_moments" in EXTRA_THEOREMS


def test_broadcast_backward_sum_uncorrelated_dependent_copies():
    """E[(sum_c (m + xi_c))^2] = K^2 m^2 + K s^2 via torch autograd of torch_ops.bias (the bias's gradient)."""
    samples, K, m, s = 400000, 8, 0.3, 1.5
    xi = _uncorrelated_dependent(samples, K, seed=11, s=s)
    x = torch.zeros(samples, K, 1, dtype=torch.float64)
    b = torch.zeros(samples, 1, 1, dtype=torch.float64, requires_grad=True)    # one bias per sample, K rows
    torch_ops.bias(x, b).backward((m + xi).unsqueeze(-1))
    assert b.grad.pow(2).mean().item() == pytest.approx(K * K * m * m + K * s * s, rel=0.02)


def test_gain_param_gradient_uncorrelated_dependent_copies():
    """E[(sum_c x_c (m + xi_c))^2] = (sum x)^2 m^2 + (sum x^2) s^2 via torch autograd of torch_ops.gain."""
    samples, K, m, s = 400000, 8, 0.4, 1.2
    xi = _uncorrelated_dependent(samples, K, seed=12, s=s)
    xc = torch.linspace(0.2, 1.6, K, dtype=torch.float64)
    x = xc.view(1, K, 1).expand(samples, K, 1)
    w = torch.ones(samples, 1, 1, dtype=torch.float64, requires_grad=True)
    torch_ops.gain(x, w).backward((m + xi).unsqueeze(-1))
    expected = xc.sum().item() ** 2 * m * m + xc.pow(2).sum().item() * s * s
    assert w.grad.pow(2).mean().item() == pytest.approx(expected, rel=0.02)


def test_residual_stack_uncorrelated_dependent_branches():
    """E[(x0 + a sum_l b_l)^2] = x0^2 + L a^2 s^2 through torch_ops.residual L times, dependent branches."""
    samples, L, a, s, x0 = 400000, 16, 0.25, 0.8, 1.0
    b = _uncorrelated_dependent(samples, L, seed=13, s=s)
    h = torch.full((samples,), x0, dtype=torch.float64)
    for layer in range(L):
        h = torch_ops.residual(h, b[:, layer], a)
    assert h.pow(2).mean().item() == pytest.approx(x0 ** 2 + L * a * a * s * s, rel=0.02)


def test_add_and_lerp_uncorrelated_dependent_parts():
    """E[(X + Y)^2] = E[X^2] + E[Y^2] and E[lerp(X, Y, w)^2] = (1 - w)^2 E[X^2] + w^2 E[Y^2] for E[XY] = 0."""
    xi = _uncorrelated_dependent(400000, 2, seed=14)
    X, Y = xi[:, 0] * 1.3, xi[:, 1] * 0.6 + 0.5          # Y not even mean zero: only E[XY] = 0 is used
    ex2, ey2 = X.pow(2).mean().item(), Y.pow(2).mean().item()
    assert torch_ops.bias(X, Y).pow(2).mean().item() == pytest.approx(ex2 + ey2, rel=0.02)
    w = 0.3
    assert torch.lerp(X, Y, w).pow(2).mean().item() == pytest.approx((1 - w) ** 2 * ex2 + w * w * ey2, rel=0.02)


def test_mul_needs_more_than_uncorrelated():
    """The product identity E[(XY)^2] = E[X^2] E[Y^2] FAILS for the uncorrelated dependent pair (it is 3x):
    why mul_forward / mul_backward keep independence."""
    xi = _uncorrelated_dependent(400000, 2, seed=15)
    X, Y = xi[:, 0], xi[:, 1]
    ratio = (X * Y).pow(2).mean().item() / (X.pow(2).mean().item() * Y.pow(2).mean().item())
    assert ratio == pytest.approx(3.0, rel=0.05)


@pytest.mark.parametrize("prenorm", [True, False])
def test_residual_stack_of_mlp_blocks(prenorm):
    """The key case of `residual_forward`: branches b_l = W2 relu(W1 rmsnorm(h_l)) computed from the stream
    (torch_ops.linear / act / norm / residual), fresh Gaussian weights per network. The branches are pairwise
    uncorrelated (E[W2] = 0, W2 independent of the past) and E[h_L^2] = x0^2 + a^2 sum_l E[b_l^2], the per-term
    form. With pre-norm every E[b_l^2] = E[relu(z)^2] = 1/2 exactly, so E[h_L^2] = x0^2 + a^2 L / 2; without a
    norm the branch moments grow with the stream (unequal s_l^2: only the per-term form holds)."""
    nets, d, d_ff, L, a = 1500, 32, 64, 8, 0.5
    gen = torch.Generator().manual_seed(21)
    x0 = torch.randint(0, 2, (d,), generator=gen).to(torch.float64) * 2 - 1        # fixed start, x0_i^2 = 1
    outs, branches = [], []
    for _ in range(nets):
        h, bs = x0.clone(), []
        for _ in range(L):
            w1 = torch.randn(d_ff, d, generator=gen, dtype=torch.float64) / math.sqrt(d)
            w2 = torch.randn(d, d_ff, generator=gen, dtype=torch.float64) / math.sqrt(d_ff)
            u = torch_ops.norm(h, (-1,)) if prenorm else h
            b = torch_ops.linear(torch_ops.act(torch_ops.linear(u, w1, 1, 1), "relu"), w2, 1, 1)
            bs.append(b)
            h = torch_ops.residual(h, b, a)
        outs.append(h)
        branches.append(torch.stack(bs))
    out, b = torch.stack(outs), torch.stack(branches)                     # (nets, d), (nets, L, d)
    moments = b.pow(2).mean((0, 2))                                       # E[b_l^2] per block
    cross = torch.einsum("nld,nmd->lm", b, b) / (nets * d)
    off = cross - torch.diag(torch.diagonal(cross))
    assert off.abs().max().item() < 0.05 * moments.max().item()        # pairwise uncorrelated
    assert out.pow(2).mean().item() == pytest.approx(1.0 + a * a * moments.sum().item(), rel=0.03)
    if prenorm:
        assert moments.sub(0.5).abs().max().item() < 0.03                 # equal moments: E[relu(z)^2] = 1/2
        assert out.pow(2).mean().item() == pytest.approx(1.0 + a * a * L / 2, rel=0.03)
    else:
        assert moments[-1].item() > 1.3 * moments[0].item()              # unequal: grow with depth


def test_gelu_claims_numerically():
    """act_gelu_exact and the gelu conjuncts of act_bounded_forward / act_backward / act_lipschitz /
    act_gaussian_moments on the executed torch code (torch_ops.act(x, 'gelu') = F.gelu, exact erf; float64):
    gelu = x Phi(x); torch autograd = Phi + x phi in [-1/4, 5/4] with gelu'(-x) = 1 - gelu'(x); |gelu z| <= |z|,
    |z| Phi(-|z|) <= |gelu z|; Lipschitz 5/4; E gelu(z)^2 <= v."""
    from tensor_engine import constants
    x = torch.linspace(-10.0, 10.0, 20001, dtype=torch.float64).requires_grad_(True)
    y = torch_ops.act(x, "gelu")
    (d,) = torch.autograd.grad(y.sum(), x)
    x, y = x.detach(), y.detach()
    normal = torch.distributions.Normal(torch.tensor(0.0, dtype=torch.float64), torch.tensor(1.0, dtype=torch.float64))
    cdf, pdf = normal.cdf(x), normal.log_prob(x).exp()
    assert torch.allclose(y, x * cdf, atol=1e-14)
    assert torch.allclose(d, cdf + x * pdf, atol=1e-14)
    assert d.min().item() >= -0.25 and d.max().item() <= 1.25
    assert torch.allclose(d.flip(0), 1.0 - d, atol=1e-14)                      # the grid is symmetric
    assert bool((y.abs() <= x.abs() + 1e-15).all())
    assert bool((x.abs() * normal.cdf(-x.abs()) <= y.abs() + 1e-15).all())
    gen = torch.Generator().manual_seed(31)
    a, b = torch.randn(10000, generator=gen, dtype=torch.float64) * 3, torch.randn(10000, generator=gen,
                                                                                    dtype=torch.float64) * 3
    lip = (torch_ops.act(a, "gelu") - torch_ops.act(b, "gelu")).abs() / (a - b).abs()
    assert lip.max().item() <= 1.25
    for v in (0.01, 1.0, 9.0):
        assert constants.act_rms("gelu", math.sqrt(v)) ** 2 <= v


@pytest.mark.parametrize("n", [2, 16])
def test_disjoint_recorded_scale_masks_keep_multiplier_bounds_stated(n):
    """Constant-RMS multipliers can erase a nonzero Gaussian vector and its input gradient exactly."""
    from types import SimpleNamespace

    from tensor_engine import claim_readers, derive
    from tensor_engine.assumptions import MULTIPLIER_SCALE_BOUNDS
    from tensor_engine.claims.core import claims_used
    from tensor_engine.primitives import of
    from tools import formalization_map as fm

    graph = Graph()
    width = graph.dim("width", base_size=n, width=1)
    source = graph.input("x", width, encoding="dense")
    first = graph.scale(source, Mono(), "first")
    second = graph.scale(first, Mono(), "second")
    masks = ([1, 0] * (n // 2), [0, 1] * (n // 2))
    for tensor, mask in zip((first, second), masks):
        tensor.producer.attrs["table_value"] = mask
        assert torch.tensor(mask, dtype=torch.float64).square().mean().item() == 0.5
    graph.loss(second)

    gen = torch.Generator().manual_seed(210)
    x = torch.randn(4, 1, n, generator=gen, dtype=torch.float64, requires_grad=True)
    ctx = SimpleNamespace(factor=lambda op: 1.0)
    intermediate = of(first.producer).run(first.producer, [x], None, ctx)
    output = of(second.producer).run(second.producer, [intermediate], None, ctx)
    assert intermediate.square().mean().item() > 0
    assert output.count_nonzero().item() == 0
    (gradient,) = torch.autograd.grad(output.sum(), x)
    assert gradient.count_nonzero().item() == 0

    with claims_used() as used:
        forward = rules.forward(second.producer, [Mono()], None, _Ctx())
        backward = rules.backward(second.producer, [Mono()], Mono(), None, Mono(), INIT)
    assert all(claim in used for claim in (GAIN_FORWARD, GAIN_BACKWARD))
    assert forward == backward == [Mono()]  # an exponent reading, conditional on bounds that these masks violate
    assert MULTIPLIER_SCALE_BOUNDS in derive(graph).stated
    for tensor in (first, second):
        assert MULTIPLIER_SCALE_BOUNDS in of(tensor.producer).stated(tensor.producer, INIT)
    for claim in (GAIN_FORWARD, GAIN_BACKWARD):
        assert MULTIPLIER_SCALE_BOUNDS.name in fm.conditions(claim)
        assert fm.claim_category(claim, "Elementwise", claim_readers.readers()[claim.name],
                                 total=frozenset()) == fm.CONDITIONAL

    # Nonzero constant-magnitude multipliers preserve the mean square, including when their signs vary.
    for tensor, mask in zip((first, second), ([1, -1] * (n // 2), [-1, 1] * (n // 2))):
        tensor.producer.attrs["table_value"] = mask
    kept = of(first.producer).run(first.producer, [x], None, ctx)
    kept = of(second.producer).run(second.producer, [kept], None, ctx)
    assert torch.equal(kept.square(), x.square())
    (gradient,) = torch.autograd.grad(kept.sum(), x)
    assert torch.equal(gradient.square(), torch.ones_like(x))


def test_product_change_moments_is_stated_by_every_product():
    from tensor_engine import derive
    from tensor_engine.assumptions import PRODUCT_CHANGE_MOMENTS

    def stated(product):
        g = Graph()
        d = g.dim("d", width=1)
        a, b = (g.linear(g.input(n, d, encoding="dense"), d, f"W_{n}") for n in "xy")
        out = {"mul": lambda: g.mul(a, b, "prod"), "contract": lambda: g.contract(a, b, over=d, name="dot"),
               "gain": lambda: g.gain(a, "scaled", (d,)), "lerp": lambda: g.lerp(a, b, "mixed", "w_mix", (d,)),
               "add": lambda: g.add(a, b, "sum")}[product]()
        g.loss(out if product == "contract" else g.linear(out, g.dim("out"), "head"))
        return PRODUCT_CHANGE_MOMENTS in derive(g).stated

    assert stated("mul")
    assert stated("contract")       # summed: Cauchy-Schwarz per sample, but the operands share the batch axis
    assert stated("gain")           # x dw (claims.GAIN_DELTA)
    assert stated("lerp")           # w db, dw (b - a) (claims.LERP_DELTA)
    assert not stated("add")        # no product


def test_exp_subgaussian_claims_hold_on_gaussian_samples():
    """act_exp_subgaussian_*: x ~ N(mu, v), not centred, has E e^(lx) = e^(l mu + l^2 v / 2) <= e^(l^2 w / 2) at
    l = +-2, +-4 for the proxy w = v + |mu|. The forward mean square e^(2 mu + 2v) lies in [e^(2 E x), e^(2w)] with
    E x >= -w; a Gaussian change (kurtosis 3, k = sqrt 3; x + d at proxy w + s^2) moves the output by at most
    4 k e^(4 w') E d^2 and at least E d^2 / (2 k e^(4 w')); an independent gradient's mean square is
    E g^2 e^(2 mu + 2v), at least e^(2 E x) E g^2."""
    gen = torch.Generator().manual_seed(0)
    mu, v, s, n = -0.3, 0.5, 0.1, 400_000
    x, d, g = (torch.randn(n, generator=gen, dtype=torch.float64) * c for c in (v ** 0.5, s, 1.0))
    x = x + mu
    w, w_change, k = v + abs(mu), v + abs(mu) + s * s, 3 ** 0.5
    mean = x.mean().item()
    assert mean >= -w
    forward = torch_ops.act(x, "exp").pow(2).mean().item()
    assert forward == pytest.approx(math.exp(2 * mu + 2 * v), rel=0.02)
    assert math.exp(2 * mean) <= forward <= math.exp(2 * w)
    change = (torch_ops.act(x + d, "exp") - torch_ops.act(x, "exp")).pow(2).mean().item()
    change_in = d.pow(2).mean().item()
    assert change_in <= 2 * k * math.exp(4 * w_change) * change
    assert change <= 4 * k * math.exp(4 * w_change) * change_in
    backward = (g * torch_ops.act(x, "exp")).pow(2).mean().item()
    assert backward == pytest.approx(g.pow(2).mean().item() * math.exp(2 * mu + 2 * v), rel=0.03)
    assert backward >= math.exp(2 * mean) * g.pow(2).mean().item()


@pytest.mark.parametrize("fn", ["sigmoid", "softplus", "sqrt_softplus"])
def test_the_forward_claims_rms_conjunct_covers_every_input_the_rule_reads(fn):
    """The act rule reads these claims' exponent 0 at any input it requires O(1) in RMS (`rules._bounded`, not an entry
    range); the claims' Markov conjunct bounds that class from ms(x) <= M alone. Executed on inputs of mean square M with
    one entry carrying almost all of it (R = sqrt(n M), so the range conjunct's floor log(1 + e^-R) or 1 / (1 + e^R)
    vanishes with n) and on half the entries at -sqrt(2M) (the Markov extreme): the output's mean square stays above the
    RMS conjunct's floor at every n."""
    ctx = _Ctx()
    rules.forward(_act(fn), [Mono.of(width=F(1, 4))], None, ctx)
    assert ctx.required == [(Mono.of(width=F(1, 4)), ONE)]         # a growing input is refused, not read
    phi = resolve(ACTIVATIONS[fn].torch)                            # the executed function
    for m in (0.25, 1.0, 4.0):
        s = math.sqrt(2 * m + 1)
        # the Markov conjuncts of claims.ACT_SIGMOID_FORWARD / ACT_SOFTPLUS_FORWARD (their last `lean_identity` lines)
        floor = {"sigmoid": (1 / (1 + math.exp(s))) ** 2 / 2, "softplus": math.log1p(math.exp(-s)) ** 2 / 2,
                 "sqrt_softplus": math.log1p(math.exp(-s)) / 2}[fn]
        for n in (16, 1024, 65536):
            spike = torch.full((n,), -1e-3, dtype=torch.float64)
            spike[0] = -math.sqrt(n * m - (n - 1) * 1e-6)
            half = torch.zeros(n, dtype=torch.float64)
            half[: n // 2] = -math.sqrt(2 * m)
            for x in (spike, half):
                assert float((x ** 2).mean()) <= m * (1 + 1e-12)
                assert float((phi(x) ** 2).mean()) >= floor


# ----- sums and streams: the credited claims where `measurable` decides their premises -------------------------------

def _sum_graph(kind: str) -> tuple[Graph, str]:
    """x -> a sum named "s" (`measurable.orthogonal_sum` decides the first two kinds, not the rest)."""
    from tensor_engine.exponents import Mono as M
    g = Graph()
    x, w = g.input("x", g.dim("din", width=1), encoding="dense"), g.dim("w", width=1)
    if kind == "add(W1 x, W2 x)":
        s = g.add(g.linear(x, w, "W1"), g.linear(x, w, "W2"), name="s")
    elif kind == "offset(W x, 1)":
        s = g.offset(g.linear(x, w, "W"), "s", value=1.0)
    elif kind == "bias(W x, b)":
        s = g.bias(g.linear(x, w, "W"), "s", zero_init=False)
    elif kind == "add(W x, W (-x))":        # one weight on x and on -x: the parts cancel
        s = g.add(g.linear(x, w, "W"), g.linear(g.scale(x, M(), "neg", base_factor=-1.0), w, "W'", shared="W"),
                  name="s")
    elif kind == "offset(relu(W x), 1)":    # relu's mean
        s = g.offset(g.act(g.linear(x, w, "W"), "relu", name="act"), "s", value=1.0)
    else:                                   # a zero-init bias, read at its grown size
        s = g.bias(g.linear(x, w, "W"), "s")
    g.loss(g.linear(s, g.dim("out"), "W_out"))
    return g, s.name


SUM_KINDS = {"add(W1 x, W2 x)": True, "offset(W x, 1)": True, "bias(W x, b)": True, "add(W x, W (-x))": False,
             "offset(relu(W x), 1)": False, "bias(W x, 0)": False}


@pytest.mark.parametrize("kind,decided", SUM_KINDS.items())
def test_a_sum_reads_add_forward_exactly_where_its_parts_are_decided_orthogonal(kind, decided):
    """`add_forward` where a certified flip makes the parts' product odd (its premise decided), else
    `add_orthogonal_parts` with `orthogonal summands` stated; the decision is the graph's (a supplied tuple is
    recomputed)."""
    from tensor_engine import measurable
    from tensor_engine.assumptions import ORTHOGONAL_SUMMANDS
    from tensor_engine.claims.core import claims_used
    from tensor_engine.solve import resolve_assumptions
    g, name = _sum_graph(kind)
    op = g.tensors[name].producer
    a = resolve_assumptions(g, rules.Assumptions())
    assert (name in a.orthogonal_sums) is decided
    for supplied in ((), (name,)):
        assert resolve_assumptions(g, rules.Assumptions(orthogonal_sums=supplied)).orthogonal_sums == a.orthogonal_sums
    assert (ORTHOGONAL_SUMMANDS in measurable.stated(op, measurable.analyse(g), a)) is not decided
    ctx = _Ctx()
    ctx.assumptions = a
    p = None if op.param is None else rules.ParamScales(SIGMA, None, Mono.of(width=F(1, 2)))
    with claims_used() as used:
        rules.forward(op, [X] * len(op.inputs), p, ctx)
    assert (ADD_FORWARD in used, ADD_ORTHOGONAL_PARTS in used) == (decided, not decided)


def _sum_ratio(kind: str, n: int = 256, seeds: range = range(8)) -> float:
    """The executed ms(x + y) over ms(x) + ms(y) (`add_forward`'s reading; y = 1 for an offset, the bias for a
    bias), pooled over seeds. A zero-init bias is read after one SGD step on inputs equal across the batch, the loss
    ms(s) / 2, at lr 1 / (batch multiplier^2): the bias learns -x."""
    from tensor_engine.calculus import SGD
    from tensor_engine.parameterization import parameterize
    from tensor_engine.solve import derive_for
    from tensor_engine.torch_model import GraphModel, Shape
    g, name = _sum_graph(kind)
    d = derive_for(g, SGD)
    op = g.tensors[name].producer
    num = den = 0.0
    for seed in seeds:
        torch.manual_seed(seed)
        m = GraphModel(g, d, parameterize(d, SGD), Shape({"din": n, "w": n, "out": 4}, {"width": 1.0}, {})).double()
        xs = torch.randn(8, 1, n, dtype=torch.float64)
        if kind == "bias(W x, 0)":
            xs = xs[:1].expand(8, 1, n).clone()
            _, rec = m(None, inputs={"x": xs}, record=True, retain_grad=True)
            (rec[name][0].pow(2).sum() / 2).backward()
            bias = m.params[m._key(op, 0)]
            with torch.no_grad():
                bias -= bias.grad / (8 * m.use_multiplier(op) ** 2)
        with torch.no_grad():
            _, rec = m(None, inputs={"x": xs}, record=True)
        parts = [rec[t.name][0] for t in op.inputs]
        second = (rec[name][0] - parts[0]).pow(2).mean() if len(parts) == 1 else parts[1].pow(2).mean()
        num += rec[name][0].pow(2).mean().item()
        den += parts[0].pow(2).mean().item() + second.item()
    return num / den


@pytest.mark.parametrize("kind,decided", SUM_KINDS.items())
def test_executed_sums_meet_add_forward_where_decided_and_break_it_just_outside(kind, decided):
    """Executed through `GraphModel`: where the engine decides the parts orthogonal the sum's mean square is the sum of
    the parts' (ratio 1); just outside the guard it is not: x + (-x) cancels (0), relu's mean adds 2 E relu (1.53),
    a zero-init bias trained against a shared x cancels it (0), and the engine states `orthogonal summands` there."""
    ratio = _sum_ratio(kind)
    if decided:
        assert abs(ratio - 1) < 0.1, ratio
    else:
        assert abs(ratio - 1) > 0.3, ratio


def test_a_sum_with_masked_logits_is_not_decided_orthogonal():
    """Masked (-inf) logits are not in L^2: a sum reading them is not decided even where its parts' product is odd
    (here under the second scores' weights); the same sum of the unmasked scores is."""
    from tensor_engine import measurable
    g = Graph()
    d, heads, hd = g.dim("d", width=1), g.dim("heads", width=1), g.dim("head_dim")
    h = g.linear(g.input("x", g.dim("in"), encoding="dense"), d, "W_in")
    scores = [g.contract(g.linear(h, (heads, hd), f"W_q{i}"), g.linear(h, (heads, hd), f"W_k{i}"), over=hd,
                         name=f"scores{i}") for i in (1, 2)]
    masked = g.add(g.keymask(scores[0], "window", "window", count=4), scores[1], "masked")
    plain = g.add(scores[0], scores[1], "plain")
    for t in (masked, plain):
        g.loss(g.reshape(g.attend(g.softmax(t, f"p_{t.name}", mask="none"), g.linear(h, (heads, hd), f"W_v{t.name}"),
                                  f"a_{t.name}"), (d,), f"m_{t.name}"))
    assert measurable.decided_uses(g, measurable.orthogonal_sum) == ("plain",)


def _stream_graph(write: str) -> Graph:
    """A stream x0 = W_in x written L times at L^-1 by ``write`` of an input c: each block's own projection W_c c
    (decided), the same projection tied across depth, relu of each block's own projection (a mean kept over depth),
    c's norm (the same vector in every block), or each block's own zero-init projection (read at its grown size)."""
    g = Graph()
    d = g.dim("d", width=1)
    h = g.stream(g.linear(g.input("x", g.dim("in"), encoding="dense"), d, "W_in"), "stream", depth=Mono.of(depth=1))
    if write == "free":
        w = g.norm(g.input("c", d, encoding="dense"), "c_norm", gain=False)
    else:
        w = g.linear(g.input("c", g.dim("cond"), encoding="dense"), d, "W_c", zero_init=write == "zero")
        if write == "relu":
            w = g.act(w, "relu", name="act")
    h = g.residual(h, w, "res_c", scale=Mono.of(depth=-1))
    g.loss(g.linear(g.norm(h, "ln_f"), g.dim("out"), "W_out"))
    if write == "tied":
        g.tie_depth("W_c")
    return g


STREAM_WRITES = {"per block": True, "tied": False, "relu": False, "free": False, "zero": False}


@pytest.mark.parametrize("write,decided", STREAM_WRITES.items())
def test_a_residual_reads_residual_forward_exactly_where_its_writes_are_decided_uncorrelated(write, decided):
    """`residual_forward` where each write is odd under a per-block draw its stream is invariant under, else
    `residual_uncorrelated_writes` with `stream writes uncorrelated` stated."""
    from tensor_engine import derive_for, measurable
    from tensor_engine.assumptions import STREAM_WRITES_UNCORRELATED
    from tensor_engine.calculus import ADAM
    from tensor_engine.claims.core import claims_used
    g = _stream_graph(write)
    op = g.tensors["res_c"].producer
    d = derive_for(g, ADAM)
    ctx = _Ctx(factor=Mono.of(depth=-1))
    ctx.assumptions = d.assumptions
    with claims_used() as used:
        rules.forward(op, [X, Mono.of(width=F(-1, 2))], None, ctx)
    assert ("res_c" in d.assumptions.uncorrelated_writes) is decided
    assert (STREAM_WRITES_UNCORRELATED in measurable.stated(op, measurable.analyse(g), d.assumptions)) is not decided
    assert (STREAM_WRITES_UNCORRELATED.name in {s.name for s in d.stated}) is not decided
    assert (RESIDUAL_FORWARD in used, RESIDUAL_UNCORRELATED_WRITES in used) == (decided, not decided)


def _stream_moments(write: str, depth: int = 16, seeds: range = range(4)) -> tuple[float, float]:
    """`residual_forward`'s two orthogonalities, executed: ms(sum_l w_l) over sum_l ms(w_l) (the writes add their
    second moments: 1) and the correlation of the start x0 with sum_l w_l (0), the writes read off consecutive stream
    records, pooled over seeds. A zero-init write is read after one SGD step (lr 0.1) on a fixed random loss of the
    logits: the size it grows to."""
    from tensor_engine import parameterize
    from tensor_engine.calculus import ADAM
    from tensor_engine.solve import derive_for
    from tensor_engine.torch_model import AxisRatios, GraphModel, Shape
    from tensor_engine.validate import _inputs
    g = _stream_graph(write)
    d = derive_for(g, ADAM)
    shape = Shape({"in": 8, "d": 256, "cond": 8, "out": 4}, AxisRatios({"depth": depth}), {"stream": 1})
    summed = separate = cross = start = 0.0
    for seed in seeds:
        torch.manual_seed(seed)
        model = GraphModel(g, d, parameterize(d, ADAM), shape).double()
        inputs = {k: v.double() for k, v in _inputs(g, shape, 4, 2).items()}
        if write == "zero":
            logits = model(None, inputs=inputs)[0][0]
            (logits * torch.randn_like(logits)).sum().backward()
            with torch.no_grad():
                for param in model.parameters():
                    if param.grad is not None:
                        param -= 0.1 * param.grad
        with torch.no_grad():
            _, rec = model(None, record=True, inputs=inputs)
        stream = [rec["W_in"][0], *rec["res_c"]]
        writes = stream[-1] - stream[0]
        summed += writes.pow(2).mean().item()
        separate += sum((b - a).pow(2).mean().item() for a, b in zip(stream, stream[1:]))
        cross += (stream[0] * writes).mean().item()
        start += stream[0].pow(2).mean().item()
    return summed / separate, cross / math.sqrt(start * summed)


@pytest.mark.parametrize("write,decided", STREAM_WRITES.items())
def test_executed_streams_meet_residual_forward_where_decided_and_break_it_just_outside(write, decided):
    """Executed through `GraphModel` at L = 16: decided per-block writes add their second moments (ratio 1) and are
    uncorrelated with the start; a write tied across depth or the same in every block adds coherently (ratio L), relu's
    mean kept over depth adds ~1 + 0.32 (L - 1), zero-init writes grown by one step share its gradient (~L); the
    engine states `stream writes uncorrelated` there."""
    ratio, correlation = _stream_moments(write)
    if decided:
        assert abs(ratio - 1) < 0.1 and abs(correlation) < 0.05, (ratio, correlation)
    else:
        assert ratio > 3, ratio


@pytest.mark.parametrize("read_final", [True, False])
def test_a_stream_start_read_after_its_block_is_its_final_stream(read_final):
    """Executed, a read of the stream start after its block is the stream after the last layer (`GraphModel._walk`), so
    add(start, last write) is correlated: measured E(X+Y)^2 / (EX^2 + EY^2) well above 1 at L = 2. `measurable` reads
    it so (`Facts.reads`): the sum is not decided and `orthogonal summands` is stated; the in-block residual is. Also
    where no loss reads the block's output (`Graph.reaching` keeps the updates of a stream whose start is read)."""
    from tensor_engine import derive_for, parameterize
    from tensor_engine.calculus import ADAM
    from tensor_engine.torch_model import AxisRatios, GraphModel, Shape
    from tensor_engine.validate import _inputs
    g = Graph()
    d = g.dim("d", width=1)
    s = g.stream(g.linear(g.input("x", g.dim("in"), encoding="dense"), d, "W_in"), "stream", depth=Mono.of(depth=1))
    b = g.linear(g.norm(s, "n1", gain=False), d, "W")
    h = g.residual(s, b, "res", scale=Mono.of(depth=-1))
    late = g.add(s, b, "late")
    read = g.add(g.norm(late, "ln_a", gain=False), g.norm(h, "ln_h", gain=False), "both") if read_final else late
    g.loss(g.linear(read, g.dim("out"), "W_out"))
    der = derive_for(g, ADAM)
    assert "late" not in der.assumptions.orthogonal_sums and "res" in der.assumptions.uncorrelated_writes
    assert "orthogonal summands" in {st.name for st in der.stated}
    shape = Shape({"in": 8, "d": 256, "out": 4}, AxisRatios({}), {"stream": 2})
    num = den = 0.0
    for seed in range(4):
        torch.manual_seed(seed)
        m = GraphModel(g, der, parameterize(der, ADAM), shape).double()
        m.tape = []
        with torch.no_grad():
            m(None, inputs={k: v.double() for k, v in _inputs(g, shape, 8, 4).items()})
        (xs, out), = [(xs, out) for op, _, xs, out in m.tape if op.output.name == "late"]
        num += out.pow(2).mean().item()
        den += xs[0].pow(2).mean().item() + xs[1].pow(2).mean().item()
    assert num / den > 1.3, num / den


def _late_contract(read_start: bool) -> Graph:
    """A stream s, its write b = W norm(s) and update h; after the block, contract(s or h, b) feeds an attention."""
    g = Graph()
    d = g.dim("d", width=1)
    s = g.stream(g.linear(g.input("x", g.dim("in"), encoding="dense"), d, "W_in"), "A", depth=Mono.of(depth=1))
    b = g.linear(g.norm(s, "n1", gain=False), d, "W")
    h = g.residual(s, b, "res", scale=Mono.of(depth=-1))
    scores = g.contract(s if read_start else h, b, over=d, name="sb", scale=None)
    o = g.attend(g.softmax(scores, "p"), g.linear(g.norm(h, "nh", gain=False), d, "Wv"), "att")
    g.loss(g.linear(g.add(g.norm(h, "nh2", gain=False), o, "o"), g.dim("out"), "W_out"))
    return g


def test_a_contraction_of_a_stream_start_read_after_its_block_is_its_final_streams():
    """contract(s, b) after the block executes as contract(h, b), coherent (the last write b is a part of the final
    stream): measured E(s.b)^2 / (n Es^2 Eb^2) grows ~n. Provenance and measurable read the executed graph
    (`Graph.executed`), so both reads derive the same coherence, exponents and decisions."""
    from tensor_engine import derive_for, parameterize, provenance
    from tensor_engine.calculus import ADAM
    from tensor_engine.torch_model import AxisRatios, GraphModel, Shape
    from tensor_engine.validate import _inputs
    late, final = (_late_contract(read) for read in (True, False))
    coherent = [[c.coherent for c in provenance.init_provenance(g).contractions if c.op == "sb"] for g in (late, final)]
    assert coherent == [[True], [True]]
    d_late, d_final = derive_for(late, ADAM), derive_for(final, ADAM)
    assert d_late.forward["sb"] == d_final.forward["sb"] == Mono()
    assert sorted(x.name for x in d_late.decided) == sorted(x.name for x in d_final.decided)
    ratios = []
    for width in (64, 256):
        shape = Shape({"in": 8, "d": width, "out": 8}, AxisRatios({}), {"A": 2})
        num = 0.0
        for seed in range(4):
            torch.manual_seed(seed)
            m = GraphModel(late, d_late, parameterize(d_late, ADAM), shape).double()
            m.tape = []
            with torch.no_grad():
                m(None, inputs={k: v.double() for k, v in _inputs(late, shape, 8, 4).items()})
            (xs,) = [xs for op, _, xs, out in m.tape if op.output.name == "sb"]
            num += ((xs[0] * xs[1]).sum(-1).pow(2).mean() / (width * xs[0].pow(2).mean() * xs[1].pow(2).mean())).item()
        ratios.append(num / 4)
    assert ratios[0] > 5 and ratios[1] > 3 * ratios[0], ratios      # coherent: ~n (CLT would read 1)


def _late_add(read_start: bool) -> Graph:
    """A stream s, its write b and update h; after the block, add(s or h, b) feeds the loss."""
    g = Graph()
    d = g.dim("d", width=1)
    s = g.stream(g.linear(g.input("x", g.dim("in"), encoding="dense"), d, "W_in"), "stream", depth=Mono.of(depth=1))
    b = g.linear(g.norm(s, "n1", gain=False), d, "W")
    h = g.residual(s, b, "res", scale=Mono.of(depth=-1))
    g.loss(g.linear(g.add(s if read_start else h, b, "late"), g.dim("out"), "W_out"))
    return g


def test_evaluate_reads_a_late_stream_start_as_the_final_stream():
    """`solve.evaluate` on the user's graph analyses `Graph.executed` as `derive_for` does: add(s, b) after the block
    states what add(h, b) states (`orthogonal summands`, the operands' correlation), nothing decided for it."""
    from tensor_engine import derive_for
    from tensor_engine.calculus import ADAM
    from tensor_engine.solve import ParamScales, evaluate
    stated = []
    for read_start in (True, False):
        g = _late_add(read_start)
        d = derive_for(g, ADAM)
        e = evaluate(g, {n: ParamScales(r.sigma, r.mu) for n, r in d.params.items()}, rules.Assumptions(),
                     d.evaluated_factors)
        assert "late" not in e.assumptions.orthogonal_sums
        stated.append((sorted({x.name for x in d.stated}), sorted({x.name for x in e.stated})))
    assert stated[0] == stated[1] and "orthogonal summands" in stated[0][1]


def _two_updates(drawn: bool) -> Graph:
    """A block with two updates: res1 writes W_a norm(s), res2 writes norm(h) (``drawn``: W_b norm(h))."""
    g = Graph()
    d = g.dim("d", width=1)
    s = g.stream(g.linear(g.input("x", g.dim("in"), encoding="dense"), d, "W_in"), "A", depth=Mono.of(depth=1))
    h = g.residual(s, g.linear(g.norm(s, "n1", gain=False), d, "W_a"), "res1", scale=Mono.of(depth=-1))
    write = g.norm(h, "n2", gain=False)
    h2 = g.residual(h, g.linear(write, d, "W_b") if drawn else write, "res2", scale=Mono.of(depth=-1))
    g.loss(g.linear(g.norm(h2, "nf", gain=False), g.dim("out"), "W_out"))
    return g


@pytest.mark.parametrize("drawn", [False, True])
def test_a_streams_writes_are_decided_uncorrelated_together(drawn):
    """res1's write is odd in its own draw W_a, but res2's (norm(h), no draw of its own) is not, and it correlates
    with res1's: executed, sum_{l,m} E[b_l c_m] / sum_l E[b_l^2] is far from 0. So neither is decided
    (`measurable.uncorrelated_write` decides a stream whole); the control with W_b decides both and measures ~0."""
    from tensor_engine import derive_for, parameterize
    from tensor_engine.calculus import ADAM
    from tensor_engine.torch_model import AxisRatios, GraphModel, Shape
    from tensor_engine.validate import _inputs
    g = _two_updates(drawn)
    der = derive_for(g, ADAM)
    assert set(der.assumptions.uncorrelated_writes) == ({"res1", "res2"} if drawn else set())
    shape = Shape({"in": 8, "d": 256, "out": 4}, AxisRatios({}), {"A": 8})
    cross = own = 0.0
    for seed in range(16):
        torch.manual_seed(seed)
        m = GraphModel(g, der, parameterize(der, ADAM), shape).double()
        m.tape = []
        with torch.no_grad():
            m(None, inputs={k: v.double() for k, v in _inputs(g, shape, 8, 4).items()})
        writes = {name: [out - xs[0] for op, _, xs, out in m.tape if op.output.name == name] for name in ("res1", "res2")}
        b, c = sum(writes["res1"]), sum(writes["res2"])
        cross += (b * c).mean().item()
        own += sum(w.pow(2).mean().item() for w in writes["res1"])
    assert (abs(cross / own) < 0.1) if drawn else (cross / own > 0.25), cross / own


def test_a_stream_nothing_updates_reads_its_start():
    """A stream with no residual on it has no block: its coefficient reading is its start's, citing no write claim
    beyond the vacuous `residual_forward`."""
    from tensor_engine import ADAM, MultiplierFree, derive_for
    from tensor_engine.claims import coefficient_certificates as cc
    from tensor_engine.parameterization import parameterize
    g = Graph()
    d = g.dim("d", width=1)
    h = g.stream(g.linear(g.input("x", g.dim("in")), d, "W_in"), "stream", depth=Mono.of(depth=1))
    g.loss(g.linear(g.norm(h, "n", gain=False), g.dim("out"), "W_out"))
    der = derive_for(g, ADAM)
    reading = cc.forward_readings(cc.Config(g, der, parameterize(der, ADAM, MultiplierFree())))["stream"]
    assert reading.cites[-1] == "residual_forward"

