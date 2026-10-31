"""Minimum width (`tensor_engine.min_width`): the width the proved bound `mlp_init_rate` certifies, per parameter.

The number is the least n with M(n) <= delta n (q (1 - F^-2))², M from the claim's evaluator (the expressions its Lean
states); the class matcher is the claim's hypotheses, so everything else is `Undetermined` with the op that breaks them.
"""
import dataclasses
import math
from fractions import Fraction

import numpy as np
import pytest

from tensor_engine import ADAM, SGD, derive_for, min_width, parameterize
from tensor_engine.claims import elementwise, rates
from tensor_engine.claims.elementwise import ACT_LIPSCHITZ
from tensor_engine.claims.rates import MLP_INIT_RATE, RateConstants
from tensor_engine.exponents import Envelope, Mono
from tensor_engine.graph import Graph
from tensor_engine.model_zoo.models import mlp, transformer
from tensor_engine.sde import Undetermined
from tensor_engine.torch_model import GraphModel, Shape

from .patching import patch_claim
from .quadrature import gauss_avg

_NUMPY = {"relu": lambda z: np.maximum(z, 0.0), "tanh": np.tanh, "sigmoid": lambda z: 1 / (1 + np.exp(-z))}
SETTINGS = ((2.0, 0.25), (1.5, 0.1), (1.1, 0.05))


def model_of(graph, optimizer=SGD, width=64, init_law="gaussian", base_std=None, **base):
    d = derive_for(graph, optimizer)
    shape = Shape({"in": 8, "hidden": width, "out": 4, **base}, {"width": 1.0}, {})
    return GraphModel(graph, d, parameterize(d, optimizer), shape, base_std=base_std, init_law=init_law).double()


def dense_mlp(depth, act="tanh"):
    """The zoo mlp with a dense input and no biases."""
    g = Graph()
    d_in, n, d_out = g.dim("in"), g.dim("hidden", width=1), g.dim("out")
    h = g.input("x", d_in, encoding="dense")
    for i in range(depth):
        h = g.act(g.linear(h, n, f"W{i}"), act, name=f"h{i}")
    g.loss(g.linear(h, d_out, "W_out"))
    return g


def lean_constants(model, name, act, q, ms_x=None):
    """The claim's M(n) at the layer ending in parameter `name`, from the model's weights and the claim's constants."""
    chain = [op for op in model.graph.ops if op.param is not None and op.kind == "linear"]
    last = chain.index(next(op for op in chain if op.param.name == name))
    sigma = [model.weight_std(op) * model.ctx.factor(op) * math.sqrt(model.ctx.numel(op.param.in_dims))
             for op in chain]
    lipschitz = float(ACT_LIPSCHITZ.value(act))
    phi0 = abs(float(_NUMPY[act](np.array(0.0))))

    def bound(n):
        return MLP_INIT_RATE.evaluate(sigma=sigma[min(last, 1)], lipschitz=lipschitz, phi0=phi0,
                                      kernel=q[:last + 1], width=n).ms[last]
    return bound


def reachable(bound, q, n, factor, delta):
    return bound(n) <= delta * n * (q * (1 - factor ** -2)) ** 2


@pytest.mark.parametrize("act", ["relu", "tanh", "sigmoid"])
@pytest.mark.parametrize("factor, delta", SETTINGS)
def test_width_is_the_least_the_claim_certifies(act, factor, delta):
    """Depth 3 (sigmoid has phi(0) != 0): the width satisfies the claim's inequality, every larger width does too, and
    the width below does not (the search is exact on a decreasing bound)."""
    model = model_of(mlp(depth=3, act=act))
    rms = model.predicted_rms(1)
    result = min_width.min_widths(model, factor, delta)
    for name in ("W_in", "W_h1", "W_h2"):
        cert = result[name]["init"]
        q = [rms[p][0] ** 2 for p in ("W_in", "W_h1", "W_h2")]
        bound = lean_constants(model, name, act, q)
        level = q[("W_in", "W_h1", "W_h2").index(name)]
        n = cert.width
        assert reachable(bound, level, n, factor, delta), (name, n)
        assert all(reachable(bound, level, m, factor, delta) for m in (n + 1, 2 * n, 10 * n)), (name, n)
        if n > 1:
            assert not reachable(bound, level, n - 1, factor, delta), (name, n)
        assert (cert.tensor, cert.dim, cert.claim) == (name, "hidden", "mlp_init_rate")


def test_width_reads_its_claim(monkeypatch):
    """Scaling the evaluator by k moves the first layer's width to the formula's (q cancels there: M = 4 k q²), and
    a changed Lipschitz constant of the activation changes the deeper widths: nothing is copied from the claims."""
    model = model_of(mlp(depth=2, act="tanh"))
    factor, delta, k = 2.0, 0.25, 100.0
    before = min_width.min_widths(model, factor, delta)
    assert before["W_in"]["init"].width == math.ceil(4 / (delta * (1 - factor ** -2) ** 2))

    def scaled(constants, **inputs):
        base = rates._rate_constants(constants, **inputs)
        return RateConstants(base.post, [k * m for m in base.ms])
    patch_claim(monkeypatch, rates, "MLP_INIT_RATE", dataclasses.replace(MLP_INIT_RATE, evaluator=scaled))
    after = min_width.min_widths(model, factor, delta)
    assert after["W_in"]["init"].width == math.ceil(4 * k / (delta * (1 - factor ** -2) ** 2))
    assert after["W_h1"]["init"].width > before["W_h1"]["init"].width
    monkeypatch.undo()

    constants = tuple((fn, Fraction(2) if fn == "tanh" else v) for fn, v in ACT_LIPSCHITZ.constants)
    patch_claim(monkeypatch, elementwise, "ACT_LIPSCHITZ", dataclasses.replace(ACT_LIPSCHITZ, constants=constants))
    steeper = min_width.min_widths(model, factor, delta)
    assert steeper["W_h1"]["init"].width > before["W_h1"]["init"].width
    assert steeper["W_in"]["init"].width == before["W_in"]["init"].width


def kernel(sigma, act, q0, depth):
    """Limits.kernel: q_0 = sigma² ms(x), q_(l+1) = sigma² E act(sqrt(q_l) Z)²."""
    q = [q0]
    for _ in range(depth - 1):
        q.append(sigma ** 2 * gauss_avg(lambda z: _NUMPY[act](z) ** 2, q[-1]))
    return q


@pytest.mark.parametrize("act, rel", [("relu", 1e-12), ("tanh", 1e-6), ("sigmoid", 1e-6)])
def test_scale_is_the_engine_prediction(act, rel):
    """The certified limit is `predicted_rms`, which is the claim's `Limits.kernel` recursion: for a one-hot input, and
    for stated dense inputs (one mean square, and two positions of different mean squares)."""
    one_hot = model_of(mlp(depth=3, act=act, biases=False))
    result = min_width.min_widths(one_hot, 2.0, 0.25)
    rms = one_hot.predicted_rms(1)
    op = {op.param.name: op for op in one_hot.graph.ops if op.param is not None}
    sigma = one_hot.weight_std(op["W_h1"]) * math.sqrt(one_hot.ctx.numel(op["W_h1"].param.in_dims))
    q = kernel(sigma, act, one_hot.weight_std(op["W_in"]) ** 2, 3)
    for k, name in enumerate(("W_in", "W_h1", "W_h2")):
        scale = result[name]["init"].scale
        assert math.isclose(scale, rms[name][0], rel_tol=1e-12)
        assert math.isclose(scale, math.sqrt(q[k]), rel_tol=rel), (name, scale, math.sqrt(q[k]))

    dense = model_of(dense_mlp(3, act))
    sig = {p.param.name: dense.weight_std(p) * math.sqrt(dense.ctx.numel(p.param.in_dims))
           for p in dense.graph.ops if p.param is not None}
    for stated in ([0.5], [0.5, 0.5], [0.5, 2.0]):
        result = min_width.min_widths(dense, 2.0, 0.25, inputs={"x": stated})
        mix = [kernel(sig["W1"], act, sig["W0"] ** 2 * ms, 3) for ms in stated]
        for k, name in enumerate(("W0", "W1", "W2")):
            expected = math.sqrt(sum(m[k] for m in mix) / len(mix))
            assert math.isclose(result[name]["init"].scale, expected, rel_tol=rel), (stated, name)
    single = dense.predicted_rms(1, inputs={"x": 0.5})
    result = min_width.min_widths(dense, 2.0, 0.25, inputs={"x": [0.5]})
    assert math.isclose(result["W2"]["init"].scale, single["W2"][0], rel_tol=1e-12)


def test_outside_the_class_is_undetermined_with_its_reason():
    """The zoo transformer, Adam: every parameter has the keys its Rule has (plus init); embed is certified, every
    other init names the op that breaks the class, and the training coefficients name their missing theorem."""
    graph = transformer(2)
    model = model_of(graph, ADAM, width=32, vocab=50, heads=2, head_dim=16, d_ff=32, d_model=32)
    result = min_width.min_widths(model, 2.0, 0.25)
    assert set(result) == set(graph.params)
    coefficients = {f.name for rule in model.rules.values() for f in dataclasses.fields(rule)
                    if isinstance(getattr(rule, f.name), (Mono, Envelope, Undetermined))} - {"multiplier", "init_std"}
    assert coefficients == set(min_width.OPTIMIZER_FIELDS)
    for name, certificates in result.items():
        rule = model.rules[name]
        assert set(certificates) == {"init"} | {f for f in coefficients if getattr(rule, f) is not None}, name
        assert "mlp_training_step_rate" in certificates["lr"].reason
        for field in set(certificates) - {"init", "lr"}:
            assert field in certificates[field].reason and isinstance(certificates[field], Undetermined)
    assert isinstance(result["embed"]["init"], min_width.MinWidth)
    assert result["embed"]["init"].tensor == "embed"
    breaks = {"ln_attn0": "ln_attn0", "W_q0": "ln_attn0", "W_k1": "ln_attn1", "W_o0": "merge0", "W_up1": "ln_mlp1",
              "W_down0": "ln_mlp0", "unembed": "ln_f", "ln_f": "ln_f"}
    for name, op in breaks.items():
        assert isinstance(result[name]["init"], Undetermined) and f"'{op}'" in result[name]["init"].reason, name

    chain = model_of(mlp(depth=2, act="relu"))
    out = min_width.min_widths(chain, 2.0, 0.25)["W_out"]["init"]
    assert isinstance(out, Undetermined) and "no dim growing with width" in out.reason


def test_outside_the_class_for_each_hypothesis():
    """An orthogonal init law, a random bias, a hidden base_std override, an unstated dense input, a tied weight and a
    nonlinearity with no proved Lipschitz constant each leave the class, with their own reason."""
    orthogonal = min_width.min_widths(model_of(mlp(depth=2), init_law="orthogonal"), 2.0, 0.25)
    assert "orthogonal" in orthogonal["W_h1"]["init"].reason and "orthogonal" in orthogonal["W_in"]["init"].reason

    biased = min_width.min_widths(model_of(mlp(depth=2, zero_bias=False)), 2.0, 0.25)
    assert "randomly initialised" in biased["W_h1"]["init"].reason
    assert "randomly initialised" in biased["b_in"]["init"].reason

    override = min_width.min_widths(model_of(mlp(depth=3), base_std={"W_h1": 0.2}), 2.0, 0.25)
    assert isinstance(override["W_in"]["init"], min_width.MinWidth)
    assert isinstance(override["W_h1"]["init"], min_width.MinWidth)            # the one sigma after the first layer
    assert "different sigma" in override["W_h2"]["init"].reason
    first = min_width.min_widths(model_of(mlp(depth=3), base_std={"W_in": 0.2}), 2.0, 0.25)
    assert isinstance(first["W_h2"]["init"], min_width.MinWidth)               # the first layer's sigma is absorbed

    model = model_of(dense_mlp(2))
    assert "state the mean square" in min_width.min_widths(model, 2.0, 0.25)["W1"]["init"].reason
    assert isinstance(min_width.min_widths(model, 2.0, 0.25, {"x": [1.0]})["W1"]["init"], min_width.MinWidth)

    g = Graph()
    d, v = g.dim("d_model", width=1), g.dim("vocab")
    h = g.linear(g.input("tokens", v), d, "embed")
    g.loss(g.linear(g.act(h, "sin", name="a"), v, "head", shared="embed"))
    tied = min_width.min_widths(model_of(g, d_model=16, vocab=8), 2.0, 0.25)
    assert "2 ops" in tied["embed"]["init"].reason
    g = Graph()
    d, v = g.dim("d_model", width=1), g.dim("vocab")
    h = g.linear(g.input("tokens", v), d, "embed")
    g.loss(g.linear(g.act(h, "sin", name="a"), d, "W"))
    assert "states no Lipschitz constant for 'sin'" in min_width.min_widths(
        model_of(g, d_model=16, vocab=8), 2.0, 0.25)["W"]["init"].reason


def test_hidden_scale_growing_with_width_is_undetermined():
    """sigma scaling with n is outside the claim, which holds it fixed: a rule whose init exponent is off by n^(1/2)."""
    model = model_of(mlp(depth=2))
    rule = model.rules["W_h1"]
    model.rules["W_h1"] = dataclasses.replace(rule, init_std=rule.init_std + Mono.of(width=Fraction(1, 2)))
    reason = min_width.min_widths(model, 2.0, 0.25)["W_h1"]["init"].reason
    assert "'W_h1'" in reason and "sigma scales like width^1/2" in reason
    model.rules["W_h1"] = dataclasses.replace(rule, init_std=Envelope(((rule.init_std, Mono.of(width=-1)),)))
    assert "sigma scales like width^" in min_width.min_widths(model, 2.0, 0.25)["W_h1"]["init"].reason


def test_zero_and_degenerate_are_exact():
    """A zero-init bias or matrix and a vanishing limit scale are exact at width 1; phi(0) != 0 revives later layers."""
    result = min_width.min_widths(model_of(mlp(depth=2)), 2.0, 0.25)
    for name in ("b_in", "b_h1", "b_out"):
        cert = result[name]["init"]
        assert (cert.width, cert.scale, cert.claim) == (1, 0.0, "exact: zero init")

    g2 = Graph()
    d_in, n, d_out = g2.dim("in"), g2.dim("hidden", width=1), g2.dim("out")
    g2.loss(g2.linear(g2.act(g2.linear(g2.input("x", d_in), n, "W_in"), "relu", name="h"), d_out, "W_out",
                      zero_init=True))
    assert min_width.min_widths(model_of(g2), 2.0, 0.25)["W_out"]["init"].width == 1

    model = model_of(dense_mlp(3, "tanh"))
    zero = min_width.min_widths(model, 2.0, 0.25, inputs={"x": [0.0, 0.0]})
    assert [zero[w]["init"].width for w in ("W0", "W1", "W2")] == [1, 1, 1]
    assert zero["W0"]["init"].scale == 0.0
    model = model_of(dense_mlp(3, "sigmoid"))
    zero = min_width.min_widths(model, 2.0, 0.25, inputs={"x": [0.0, 0.0]})
    assert zero["W0"]["init"].width == 1 and zero["W1"]["init"].width > 1 and zero["W1"]["init"].scale > 0


def test_approximations_name_the_unformalized_steps():
    """Chebyshev and Minkowski are always named; quadrature for q only where phi has no closed form; stated inputs."""
    relu = min_width.min_widths(model_of(mlp(depth=2, act="relu")), 2.0, 0.25)["W_h1"]["init"]
    assert relu.approximations[:2] == (min_width.CHEBYSHEV, min_width.MINKOWSKI)
    assert not any("quadrature" in a or "stated" in a for a in relu.approximations)
    tanh = min_width.min_widths(model_of(dense_mlp(2, "tanh")), 2.0, 0.25, {"x": [1.0]})["W1"]["init"]
    assert any("Gauss-Legendre" in a and "tanh" in a for a in tanh.approximations)
    assert any("stated" in a and "'x'" in a for a in tanh.approximations)


def test_module_widths_use_the_traces_base_init():
    """`min_widths_module` on a traced torch MLP: the chain is certified from the trace's recorded base std."""
    import torch
    from torch import nn

    from tensor_engine import trace

    class MLP(nn.Module):
        def __init__(self, width):
            super().__init__()
            self.fc1, self.fc2 = nn.Linear(8, width, bias=False), nn.Linear(width, width, bias=False)
            self.head = nn.Linear(width, 2, bias=False)

        def forward(self, x):
            return self.head(torch.tanh(self.fc2(torch.tanh(self.fc1(x)))))

    traced = trace(MLP, lambda m: (torch.randn(2, 8),), widths=(4, 8), layouts={"x": "BF"})
    d = derive_for(traced.graph, SGD)
    result = min_width.min_widths_module(traced, {"width": 16}, 2.0, 0.25, parameterize(d, SGD), d, {"x": [1.0]})
    first, second = result["fc1.weight"]["init"], result["fc2.weight"]["init"]
    base = traced.base_init
    assert math.isclose(first.scale ** 2, (base["fc1.weight"][1] * math.sqrt(8)) ** 2 * 1.0, rel_tol=1e-9)
    assert second.width > first.width > 1
    assert "no dim growing with width" in result["head.weight"]["init"].reason


def test_arguments_are_checked():
    model = model_of(dense_mlp(1))
    for factor, delta in ((1.0, 0.1), (0.5, 0.1), (2.0, 0.0), (2.0, 1.0)):
        with pytest.raises(ValueError):
            min_width.min_widths(model, factor, delta, {"x": [1.0]})
    for bad in ({"x": []}, {"x": [-1.0]}, {"x": [float("nan")]}, {"y": [1.0]}):
        with pytest.raises(ValueError):
            min_width.min_widths(model, 2.0, 0.1, bad)
    with pytest.raises(ValueError, match="only a dense input"):
        model_of(mlp(depth=1)).predicted_rms(1, inputs={"x": 1.0})
