"""A declared loss reduction denominator (`Graph.loss`, `trace(loss_denominator=)`) sets the backward seed."""
import pytest
import torch
from torch import nn

from tensor_engine import SGD, EngineOptimizer, Graph, Mono, derive_for, parameterize, trace, validate
from tensor_engine.assumptions import LOSS_ENTRY_GRADIENT, UNIT_LOSS_GRADIENT
from tensor_engine.errors import FirstStepRefused, LimitRefusal
from tensor_engine.step_constants import step_constants
from tensor_engine.tp.kappa import _readout
from tensor_engine.torch_model import AxisRatios, GraphModel, Shape

BASE, TARGET = 4, 64


class _Regressor(nn.Module):
    """Returns ``width`` features per example: the loss input grows with width."""

    def __init__(self, width):
        super().__init__()
        self.fc1 = nn.Linear(8, width, bias=False)
        self.fc2 = nn.Linear(width, width, bias=False)

    def forward(self, x):
        return self.fc2(torch.tanh(self.fc1(x)))


def _example(model):
    return (torch.randn(2, 8),)


def _derived(denominator):
    traced = trace(_Regressor, _example, widths=(BASE, 2 * BASE), layouts={"x": "BF"}, loss_denominator=denominator)
    derivation = derive_for(traced.graph, SGD)
    return traced, derivation, parameterize(derivation, SGD)


def _stepped(traced, derivation, rules, state, loss, x, y):
    """The parameters after one SGD step of ``loss`` from ``state`` at width TARGET, and the step's lr per group."""
    model, scale = _Regressor(TARGET).double(), {"width": TARGET}
    model.load_state_dict(state)
    traced.apply_multipliers(model, rules, scale, factors=derivation.factors)
    groups = traced.param_groups(model, rules, scale, base_lr=0.1, base_eps=1e-8,
                                  base_betas=(0.9, 0.99), optimizer=SGD)
    optimizer = EngineOptimizer(groups)
    loss(model(x), y).backward()
    optimizer.step()
    return {name: p.detach().clone() for name, p in model.named_parameters()}, [group["lr"] for group in groups]


def test_mean_and_fixed_count_reductions_transfer_to_the_same_update():
    """Trainer A means squared errors over the n features; trainer B sums them over the fixed count n0. Equal at n0,
    B's gradient is n / n0 times A's, so the same update needs B's lr n0 / n times A's (exact chain rule)."""
    mean = _derived(Mono.of(width=1))
    fixed = _derived(None)
    assert LOSS_ENTRY_GRADIENT in mean[1].stated and UNIT_LOSS_GRADIENT not in mean[1].stated
    assert UNIT_LOSS_GRADIENT in fixed[1].stated and LOSS_ENTRY_GRADIENT not in fixed[1].stated
    for name, rule in mean[2].items():
        other = fixed[2][name]
        assert (rule.init_std, rule.multiplier) == (other.init_std, other.multiplier), name
        assert rule.lr - other.lr == Mono.of(width=1), name        # agree at n0, n / n0 apart at n
    torch.manual_seed(0)
    state = {k: v.double() for k, v in _Regressor(TARGET).state_dict().items()}
    x, y = torch.randn(16, 8, dtype=torch.float64), torch.randn(16, TARGET, dtype=torch.float64)
    after_mean, lr_mean = _stepped(*mean, state, lambda out, y: (out - y).square().mean(), x, y)
    after_fixed, lr_fixed = _stepped(*fixed, state, lambda out, y: (out - y).square().sum(-1).mean() / BASE, x, y)
    assert [a / b for a, b in zip(lr_fixed, lr_mean)] == pytest.approx([BASE / TARGET] * len(lr_mean), rel=1e-12)
    for name, value in after_mean.items():
        assert not torch.equal(value, state[name]), name
        torch.testing.assert_close(after_fixed[name], value, rtol=1e-12, atol=0)


def test_module_conformance_measures_the_declared_reduction():
    """`validate`'s module loss divides by the declared denominator at each build: the derived gradients' n^-1 is
    measured, not the undeclared reading's n^0."""
    traced, derivation, rules = _derived(Mono.of(width=1))
    checks = validate.module_conformance(_Regressor, _example, traced, derivation, rules, SGD, ratios=(1, 4, 16),
                                         seeds=16, gradient_scale="init")["width"]
    grads = {c.name: c.engine for c in checks if c.quantity == "grad"}
    assert grads == pytest.approx({"fc1.weight": -1, "tanh": -1, "fc2.weight": -1}), grads
    assert not validate.misses(checks, validate.SMALL_SIZES)


def _hand_built(denominator):
    graph = Graph()
    d_in, width, d_out = graph.dim("in"), graph.dim("hidden", width=1), graph.dim("out")
    hidden = graph.act(graph.linear(graph.input("x", d_in), width, "W_in"), "tanh")
    graph.loss(graph.linear(hidden, d_out, "W_out"), denominator)
    return graph


def test_graph_conformance_measures_the_declared_reduction():
    """`validate.measure`'s mean loss divides by the declared denominator at each ratio: every gradient is the
    undeclared one's over n, derived and measured."""
    undeclared, declared = (validate.conformance(_hand_built(denominator), SGD, "width", ratios=(1, 4, 16),
                                                 base={"in": 8, "hidden": 8, "out": 4}, seeds=16)
                            for denominator in (None, Mono.of(width=1)))
    grads = [{c.name: c.engine for c in checks if c.quantity == "grad"} for checks in (undeclared, declared)]
    assert grads[1] == pytest.approx({name: e - 1 for name, e in grads[0].items()}), grads
    assert not validate.misses(undeclared, validate.SMALL_SIZES) and not validate.misses(declared, validate.SMALL_SIZES)


def test_a_growing_denominator_is_refused_where_a_unit_seed_is_read():
    """The first-step law and the TP limit readout read cross-entropy's unit seed; the mean loss needs the run's ratios for a growing one."""
    graph = _hand_built(Mono.of(width=1))
    derivation = derive_for(graph, SGD)
    model = GraphModel(graph, derivation, parameterize(derivation, SGD), Shape({"in": 8, "hidden": 8, "out": 4},
                                                                              AxisRatios({}), {}))
    with pytest.raises(FirstStepRefused, match="growing declared reduction denominator"):
        step_constants(model, SGD, betas=(0.9, 0.99))
    with pytest.raises(LimitRefusal, match="no growing reduction denominator"):
        _readout(graph)
    logits, _ = model(None, inputs={"x": torch.randn(2, 1, 8)})
    with pytest.raises(ValueError, match="pass the run's axis ratios"):
        validate.mean_loss(graph, logits, None, 2)
