"""Area Elementwise: the engine's act / bias / add / gain / scale / mul / residual / lerp / offset / concat / expand rules
compute from the claims in tensor_engine/claims/elementwise.py.

Per claim: (a) the claim's exponent equals what the current rule computes; (b) changing the claim's coefficient changes
the rule's output (tests marked ``needs rule integration`` fail until the rule is routed through the claim: the rule must
read ``rules.<CLAIM_NAME>``; see the integration snippets in the worker report). Further tests record findings
(sigmoid's O(1) output; the second-order terms the gain / lerp delta rules omit) and sanity-check a few claims numerically.
"""
import math
from dataclasses import replace
from fractions import Fraction

import pytest
import torch

from tensor_engine import Graph, Mono, rules
from tensor_engine.claims import (ACT_BACKWARD, ACT_BACKWARD_ADJOINT, ACT_BOUNDED_FORWARD, ACT_LIPSCHITZ,
                                  ACT_RELU_FORWARD, ACT_SIGMOID_FORWARD, ADD_BACKWARD, ADD_BOUND, ADD_FORWARD,
                                  BROADCAST_BACKWARD_ADJOINT, BROADCAST_BACKWARD_SUM, CONCAT_FORWARD, EXPAND_FORWARD,
                                  GAIN_BACKWARD, GAIN_DELTA, GAIN_FORWARD, GAIN_PARAM_GRADIENT, LERP_BACKWARD,
                                  LERP_DELTA, LERP_FORWARD, MUL_BACKWARD, MUL_BACKWARD_ADJOINT, MUL_DELTA, MUL_FORWARD,
                                  NORMALIZED_RESIDUAL_BACKWARD, NORMALIZED_RESIDUAL_FORWARD, RESHAPE_FORWARD,
                                  RESIDUAL_BACKWARD, RESIDUAL_FORWARD,
                                  SUM_OF_MEAN_PLUS_NOISE)
from tests.models import attention_block, deep_transformer, hdit_graph, mlp, transformer

F = Fraction
ONE = Mono()
X, Y = Mono.of(width=F(1, 3)), Mono.of(width=F(-1, 4), depth=F(1, 5))
DX, DY = Mono.of(width=F(-1, 2), depth=F(1, 7)), Mono.of(width=F(1, 5))
G = Mono.of(width=F(-1, 2), depth=F(1, 5))
SIGMA, MU = Mono.of(width=F(-1, 4)), Mono.of(width=F(-1, 3), depth=F(-1, 6))
TRAINING, INIT = rules.Assumptions(), rules.Assumptions(gradient_scale="init")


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

    def exact(self, op, x):
        return x

    def require_le(self, expr, bound, why):
        self.required.append((expr, bound))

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
    big = g.expand(g.linear(x, kv, "Wk"), (kv, grp), "rep")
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
    assert [dict(t) for t in GAIN_DELTA.terms] == [{"sigma": 1, "dx": 1}, {"mu": 1, "x": 1}]
    assert [dict(t) for t in RESIDUAL_FORWARD.terms] == [{"stream": 1}, {"factor": 1, "depth": F(1, 2), "branch": 1}]
    assert RESIDUAL_BACKWARD.terms == ((("g", F(1)), ("factor", F(1))),)
    assert NORMALIZED_RESIDUAL_FORWARD.terms == ((),)
    assert NORMALIZED_RESIDUAL_BACKWARD.terms == RESIDUAL_BACKWARD.terms
    assert [dict(t) for t in LERP_FORWARD.terms] == [{"a": 1}, {"sigma": 1, "b": 1}, {"sigma": 1, "a": 1}]
    assert LERP_BACKWARD.terms == ((("g", F(1)), ("sigma", F(1))),)
    assert [dict(t) for t in LERP_DELTA.terms] == [{"da": 1}, {"sigma": 1, "db": 1}, {"sigma": 1, "da": 1},
                                                   {"mu": 1, "a": 1}, {"mu": 1, "b": 1}]
    assert CONCAT_FORWARD.terms == ((("a", F(1)),), (("b", F(1)),)) and EXPAND_FORWARD.terms == ((("x", F(1)),),)
    assert RESHAPE_FORWARD.terms == ((("x", F(1)),),)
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
    assert got == Mono.of(width=F(-1, 3))          # the rule today: [x] (see the sigmoid finding below)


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
    assert rules.forward(CONCAT_OP, parts, None, _Ctx()) == [CONCAT_FORWARD.exponent(a=x, b=x)[0] for x in parts]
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
        assert got == ([] if dx is None else ACT_LIPSCHITZ.exponent(dx=dx))
        assert rules.delta(OFFSET_OP, [X], [dx], None, ctx) == got
    assert rules.delta(ADD_OP, [X, Y], [DX, DY], None, ctx) == ADD_BOUND.exponent(a=DX, b=DY)
    assert rules.delta(ADD_OP, [X, Y], [DX, None], None, ctx) == [DX]
    for dx, mu in ((DX, MU), (None, MU), (DX, None)):
        got = rules.delta(LOGIT_GAIN_OP, [X], [dx], rules.ParamScales(SIGMA, mu), ctx)
        want = [t for t, ok in ((SIGMA + dx if dx is not None else None, True), (mu + X if mu is not None else None, True)) if t is not None]
        assert got == want
    q = rules.ParamScales(SIGMA, MU)
    got = rules.delta(LERP_OP, [X, Y], [DX, DY], q, ctx)
    assert got == LERP_DELTA.exponent(da=DX, db=DY, sigma=SIGMA, mu=MU, a=X, b=Y)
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
    assert rules.backward(RESHAPE_OP, [X], G, None, None, A) == RESHAPE_FORWARD.exponent(x=G)
    copies = EXPAND_OP.output.size - EXPAND_OP.inputs[0].size
    for assumptions, index in ((TRAINING, 0), (INIT, 1)):
        (got,) = rules.backward(EXPAND_OP, [X], G, None, None, assumptions)
        assert got == BROADCAST_BACKWARD_SUM.exponent(copies=copies, mean=G, noise=G)[index]


def test_claim_exponent_equals_rule_param_activation():
    for assumptions, index in ((TRAINING, 0), (INIT, 1)):
        copies = rules._broadcast(BIAS_OP)
        assert copies != ONE and copies == Mono.of(width=1)
        assert rules.param_activation(BIAS_OP, [X], assumptions) == \
            BROADCAST_BACKWARD_SUM.exponent(copies=copies, mean=ONE, noise=ONE)[index]
        copies = rules._broadcast(GAIN_OP)
        assert rules.param_activation(GAIN_OP, [X], assumptions) == \
            GAIN_PARAM_GRADIENT.exponent(copies=copies, x=X, mean=ONE, noise=ONE)[index]
        assert rules.param_activation(LERP_OP, [X, Y], assumptions) == GAIN_PARAM_GRADIENT.exponent(
            copies=rules._broadcast(LERP_OP), x=X.max(Y), mean=ONE, noise=ONE)[index]
        assert rules.param_activation(NORMALIZED_OP, [X, Y], assumptions) == GAIN_PARAM_GRADIENT.exponent(
            copies=rules._broadcast(NORMALIZED_OP), x=X.max(Y), mean=ONE, noise=ONE)[index]
    # a norm's gain: the normalised input's entry scale (1 for an RMSNorm)
    norm = next(op for op in deep_transformer().ops if op.kind == "norm" and op.param is not None
                and rules._broadcast(op) != ONE)
    assert rules.param_activation(norm, [X], TRAINING) == GAIN_PARAM_GRADIENT.exponent(
        copies=rules._broadcast(norm), x=rules._l2_shift(norm), mean=ONE, noise=ONE)[0]


# ----- (b) the rule computes from the claim (fail until the rule reads rules.<CLAIM>) --------------------------------------

# needs rule integration
def test_act_relu_forward_claim_drives_the_rule(monkeypatch):
    monkeypatch.setattr(rules, "ACT_RELU_FORWARD", _scaled(ACT_RELU_FORWARD, 0, "x", 2), raising=False)
    assert rules.forward(_act("relu"), [X], None, _Ctx()) == [X * 2]


# needs rule integration
def test_act_bounded_forward_claim_drives_the_rule(monkeypatch):
    monkeypatch.setattr(rules, "ACT_BOUNDED_FORWARD", _scaled(ACT_BOUNDED_FORWARD, 0, "x", 2), raising=False)
    assert rules.forward(_act("tanh"), [Mono.of(width=F(-1, 3))], None, _Ctx()) == [Mono.of(width=F(-2, 3))]


# needs rule integration
def test_act_lipschitz_claim_drives_the_rule(monkeypatch):
    monkeypatch.setattr(rules, "ACT_LIPSCHITZ", _scaled(ACT_LIPSCHITZ, 0, "dx", 2), raising=False)
    assert rules.delta(_act("relu"), [X], [DX], None, _Ctx()) == [DX * 2]


# needs rule integration
def test_act_backward_claim_drives_the_rule(monkeypatch):
    monkeypatch.setattr(rules, "ACT_BACKWARD", _scaled(ACT_BACKWARD, 0, "g", 2), raising=False)
    assert rules.backward(_act("relu"), [X], G, None, None, TRAINING) == [G * 2]


# needs rule integration
def test_add_forward_claim_drives_the_rule(monkeypatch):
    monkeypatch.setattr(rules, "ADD_FORWARD", _scaled(ADD_FORWARD, 1, "b", 2), raising=False)
    assert rules.forward(ADD_OP, [X, Y], None, _Ctx()) == [X, Y * 2]
    assert rules.forward(OFFSET_OP, [X], None, _Ctx()) == [X, ONE]
    p = rules.ParamScales(SIGMA, MU)
    assert rules.forward(MLP_BIAS, [X], p, _Ctx()) == [X, SIGMA * 2]


# needs rule integration
def test_add_bound_claim_drives_the_rule(monkeypatch):
    monkeypatch.setattr(rules, "ADD_BOUND", _scaled(ADD_BOUND, 0, "a", 2), raising=False)
    assert rules.delta(ADD_OP, [X, Y], [DX, DY], None, _Ctx()) == [DX * 2, DY]


# needs rule integration
def test_add_backward_claim_drives_the_rule(monkeypatch):
    monkeypatch.setattr(rules, "ADD_BACKWARD", _scaled(ADD_BACKWARD, 0, "g", 2), raising=False)
    assert rules.backward(ADD_OP, [X, Y], G, None, None, TRAINING) == [G * 2, G * 2]
    assert rules.backward(MLP_BIAS, [X], G, None, None, TRAINING) == [G * 2]


# needs rule integration
def test_mul_forward_claim_drives_the_rule(monkeypatch):
    monkeypatch.setattr(rules, "MUL_FORWARD", _scaled(MUL_FORWARD, 0, "a", 2), raising=False)
    assert rules.forward(MUL_OP, [X, Y], None, _Ctx()) == [X * 2 + Y]


# needs rule integration
def test_mul_backward_claim_drives_the_rule(monkeypatch):
    monkeypatch.setattr(rules, "MUL_BACKWARD", _scaled(MUL_BACKWARD, 0, "other", 2), raising=False)
    assert rules.backward(MUL_OP, [X, Y], G, None, None, TRAINING) == [G + Y * 2, G + X * 2]


# needs rule integration
def test_mul_delta_claim_drives_the_rule(monkeypatch):
    monkeypatch.setattr(rules, "MUL_DELTA", _scaled(MUL_DELTA, 0, "b", 2), raising=False)
    assert rules.delta(MUL_OP, [X, Y], [DX, DY], None, _Ctx()) == [DX + Y * 2, X + DY, DX + DY]


# needs rule integration
def test_gain_forward_claim_drives_the_rule(monkeypatch):
    monkeypatch.setattr(rules, "GAIN_FORWARD", _scaled(GAIN_FORWARD, 0, "sigma", 2), raising=False)
    p = rules.ParamScales(SIGMA, MU)
    assert rules.forward(LOGIT_GAIN_OP, [X], p, _Ctx()) == [SIGMA * 2 + X]
    assert rules.forward(SCALE_OP, [X], None, _Ctx(factor=DY)) == [DY * 2 + X]       # scale: same identity


# needs rule integration
def test_gain_backward_claim_drives_the_rule(monkeypatch):
    monkeypatch.setattr(rules, "GAIN_BACKWARD", _scaled(GAIN_BACKWARD, 0, "sigma", 2), raising=False)
    assert rules.backward(LOGIT_GAIN_OP, [X], G, rules.ParamScales(SIGMA, MU), None, TRAINING) == [G + SIGMA * 2]
    assert rules.backward(SCALE_OP, [X], G, None, DY, TRAINING) == [G + DY * 2]


# needs rule integration
def test_gain_delta_claim_drives_the_rule(monkeypatch):
    monkeypatch.setattr(rules, "GAIN_DELTA", _scaled(GAIN_DELTA, 1, "x", 2), raising=False)
    assert rules.delta(LOGIT_GAIN_OP, [X], [DX], rules.ParamScales(SIGMA, MU), _Ctx()) == [SIGMA + DX, MU + X * 2]


# needs rule integration
def test_broadcast_backward_sum_claim_drives_the_rule(monkeypatch):
    monkeypatch.setattr(rules, "BROADCAST_BACKWARD_SUM", _scaled(BROADCAST_BACKWARD_SUM, 0, "copies", 2), raising=False)
    copies = rules._broadcast(BIAS_OP)
    assert rules.param_activation(BIAS_OP, [X], TRAINING) == copies * 2
    big = EXPAND_OP.output.size - EXPAND_OP.inputs[0].size
    assert rules.backward(EXPAND_OP, [X], G, None, None, TRAINING) == [G + big * 2]


# needs rule integration
def test_gain_param_gradient_claim_drives_the_rule(monkeypatch):
    monkeypatch.setattr(rules, "GAIN_PARAM_GRADIENT", _scaled(GAIN_PARAM_GRADIENT, 0, "copies", 2), raising=False)
    assert rules.param_activation(GAIN_OP, [X], TRAINING) == X + rules._broadcast(GAIN_OP) * 2


# needs rule integration
def test_residual_forward_claim_drives_the_rule(monkeypatch):
    monkeypatch.setattr(rules, "RESIDUAL_FORWARD", _scaled(RESIDUAL_FORWARD, 1, "depth", 1), raising=False)
    ctx = _Ctx()
    stream, branch = Mono.of(width=F(1, 4)), Mono.of(width=F(-1, 4))
    rules.forward(RESIDUAL_OP, [stream, branch], None, ctx)
    ((constraint, _),) = ctx.required
    assert constraint == RESIDUAL_OP.attrs["depth"] + branch - stream      # depth coefficient 1, not 1/2


# needs rule integration
def test_residual_backward_claim_drives_the_rule(monkeypatch):
    monkeypatch.setattr(rules, "RESIDUAL_BACKWARD", _scaled(RESIDUAL_BACKWARD, 0, "factor", 2), raising=False)
    assert rules.backward(RESIDUAL_OP, [X, Y], G, None, DY, TRAINING) == [G, G + DY * 2]


# needs rule integration
def test_normalized_residual_backward_claim_drives_the_rule(monkeypatch):
    monkeypatch.setattr(rules, "NORMALIZED_RESIDUAL_BACKWARD", _scaled(NORMALIZED_RESIDUAL_BACKWARD, 0, "factor", 2),
                        raising=False)
    p = rules.ParamScales(SIGMA, MU)
    assert rules.backward(NORMALIZED_OP, [X, Y], G, p, DY, TRAINING) == [G, G + (DY + SIGMA) * 2]


# needs rule integration
def test_normalized_residual_forward_claim_drives_the_rule(monkeypatch):
    monkeypatch.setattr(rules, "NORMALIZED_RESIDUAL_FORWARD", _with_terms(NORMALIZED_RESIDUAL_FORWARD, ()), raising=False)
    assert rules.forward(NORMALIZED_OP, [X, Y], rules.ParamScales(SIGMA, MU), _Ctx()) == []


# needs rule integration
def test_lerp_claims_drive_the_rule(monkeypatch):
    p = rules.ParamScales(SIGMA, MU)
    monkeypatch.setattr(rules, "LERP_FORWARD", _scaled(LERP_FORWARD, 1, "sigma", 2), raising=False)
    assert rules.forward(LERP_OP, [X, Y], p, _Ctx()) == [X, SIGMA * 2 + Y, SIGMA + X]
    monkeypatch.setattr(rules, "LERP_BACKWARD", _scaled(LERP_BACKWARD, 0, "sigma", 2), raising=False)
    assert rules.backward(LERP_OP, [X, Y], G, p, None, TRAINING) == [G, G + SIGMA * 2]
    monkeypatch.setattr(rules, "LERP_DELTA", _scaled(LERP_DELTA, 3, "mu", 2), raising=False)
    got = rules.delta(LERP_OP, [X, Y], [DX, DY], p, _Ctx())
    assert got[3] == MU * 2 + X


# needs rule integration
def test_structural_claims_drive_the_rule(monkeypatch):
    monkeypatch.setattr(rules, "CONCAT_FORWARD", _scaled(CONCAT_FORWARD, 0, "a", 2), raising=False)
    assert rules.forward(CONCAT_OP, [X, Y], None, _Ctx()) == [X * 2, Y * 2]
    monkeypatch.setattr(rules, "EXPAND_FORWARD", _scaled(EXPAND_FORWARD, 0, "x", 2), raising=False)
    assert rules.forward(EXPAND_OP, [X], None, _Ctx()) == [X * 2]
    monkeypatch.setattr(rules, "RESHAPE_FORWARD", _scaled(RESHAPE_FORWARD, 0, "x", 2), raising=False)
    assert rules.forward(RESHAPE_OP, [X], None, _Ctx()) == [X * 2]
    assert rules.delta(RESHAPE_OP, [X], [DX], None, _Ctx()) == [DX * 2]
    assert rules.backward(RESHAPE_OP, [X], G, None, None, TRAINING) == [G * 2]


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

@pytest.mark.xfail(strict=True, reason="engine finding: sigmoid(z) -> 1/2 as z -> 0, so a sigmoid's output is O(1) "
                   "(claims.ACT_SIGMOID_FORWARD), not the input's scale; rules.forward returns [x]")
def test_sigmoid_forward_rule_matches_claim():
    x = Mono.of(width=F(-1, 3))
    assert rules.forward(_act("sigmoid"), [x], None, _Ctx()) == ACT_SIGMOID_FORWARD.exponent()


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


def test_gain_and_lerp_delta_omit_second_order_terms():
    """The rules for gain / lerp drop the second-order change terms (dx dw; dw db, dw da), which `_product_delta` (mul,
    contract, attend) keeps. `gain_delta` / `lerp_delta` state the exact identity and which terms the rule has: a gain
    of scale N^-1 updated by a step of scale N^0 (mu > sigma) changes by dx + mu = dx at second order, above both of the
    rule's terms (sigma + dx, mu + x) when x is small."""
    sigma, mu, dx, x = (Mono.of(width=-1),) + (Mono(),) + (Mono(),) + (Mono.of(width=-1),)
    p = rules.ParamScales(sigma, mu)
    terms = rules.delta(LOGIT_GAIN_OP, [x], [dx], p, _Ctx())
    assert len(terms) == 2
    omitted = dx + mu
    assert not omitted.le(terms[0]) and not omitted.le(terms[1])
    assert len(rules.delta(LERP_OP, [X, Y], [DX, DY], p, _Ctx())) == 5


def test_concat_rule_overestimates_parts_of_unequal_size():
    """claims.CONCAT_FORWARD: ms(cat(a, b)) = (m ms(a) + n ms(b)) / (m + n), so the scale of a concatenation is the max of
    the parts' only for comparable sizes. A part of fixed size 1 at scale N next to a part of size N at scale 1 gives
    RMS ~ N^(1/2) (its energy N^2 is spread over N entries), while the rule's max over the parts says N^1."""
    g = Graph()
    wide, one, cat = g.dim("wide", width=1), g.dim("one"), g.dim("cat", width=1)
    x = g.input("x", g.dim("in"))
    op = g.concat([g.linear(x, wide, "Wa"), g.linear(x, one, "Wb")], (cat,), "cat").producer
    scale = Mono.of(width=1)
    (first, second) = rules.forward(op, [Mono(), scale], None, _Ctx())
    assert first == Mono() and second == scale                       # the rule: max = N^1
    N = 4096
    gen = torch.Generator().manual_seed(5)
    out = torch.cat([torch.randn(N, generator=gen, dtype=torch.float64), torch.randn(1, generator=gen, dtype=torch.float64) * N])
    exponent = math.log(out.pow(2).mean().sqrt().item()) / math.log(N)
    assert exponent == pytest.approx(0.5, abs=0.1)                   # the measured scale: N^(1/2)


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
