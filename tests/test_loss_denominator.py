"""The loss boundary (`Graph.loss`): a traced objective's reductions are its own ops; an external objective's reduction
("sum" or "mean" over the boundary's feature entries) is declared, and its count's inverse seeds the backward."""
import numpy as np
import pytest
import torch
from torch import nn

from tensor_engine import SGD, EngineOptimizer, Graph, Mono, derive_for, parameterize, trace, validate
from tensor_engine.assumptions import UNIT_LOSS_GRADIENT
from tensor_engine.errors import FrontendError
from tensor_engine.step_constants import step_constants
from tensor_engine.torch_model import AxisRatios, GraphModel, Shape
from tensor_engine.tp.finite import finite_trace
from tensor_engine.tp.program import LimitModel

BASE, TARGET = 4, 64
BASE_SIZES = {"in": 8, "hidden": 8}


class _Regressor(nn.Module):
    """Returns ``width`` features per example, the input of an external objective."""
    layouts = {"x": "BF"}

    def __init__(self, width):
        super().__init__()
        self.fc1 = nn.Linear(8, width, bias=False)
        self.fc2 = nn.Linear(width, width, bias=False)

    def forward(self, x):
        return self.fc2(torch.tanh(self.fc1(x)))

    @staticmethod
    def example(model):
        return (torch.randn(2, 8),)


class _MeanSquaredError(_Regressor):
    """The regressor's squared error, its mean over the features traced."""
    layouts = {"x": "BF", "y": "BF"}

    def forward(self, x, y):
        return (super().forward(x) - y).square().mean(-1)

    @staticmethod
    def example(model):
        return torch.randn(2, 8), torch.randn(2, model.fc2.out_features)


def _derived(module, reduction=None):
    traced = trace(module, module.example, widths=(BASE, 2 * BASE), layouts=module.layouts, loss_reduction=reduction)
    derivation = derive_for(traced.graph, SGD)
    return traced, derivation, parameterize(derivation, SGD)


def _stepped(module, traced, derivation, rules, state, loss, x, y):
    """The parameters after one float64 SGD step of ``loss`` from ``state`` at width TARGET, and the step's lr per
    group."""
    model, scale = module(TARGET).double(), {"width": TARGET}
    model.load_state_dict(state)
    traced.apply_multipliers(model, rules, scale, factors=derivation.factors)
    groups = traced.param_groups(model, rules, scale, base_lr=0.1, base_eps=1e-8, base_betas=(0.9, 0.99),
                                 optimizer=SGD)
    optimizer = EngineOptimizer(groups)
    loss(model, x, y).backward()
    optimizer.step()
    return {name: p.detach().clone() for name, p in model.named_parameters()}, [group["lr"] for group in groups]


def test_traced_and_declared_reductions_transfer_to_the_same_update():
    """Trainer A means squared errors over the n features, traced or outside the module (declared "mean"); trainer B
    sums them and divides by the fixed n0 outside (declared "sum"). A's gradient is n0 / n times B's, so the engine
    gives A an lr n / n0 times B's (B's is n0 / n times A's) and one step moves both alike (exact chain rule)."""
    traced_mean, declared_mean, declared_sum = (_derived(_MeanSquaredError), _derived(_Regressor, "mean"),
                                                _derived(_Regressor, "sum"))
    assert not traced_mean[0].graph.loss_inputs[0].dims and UNIT_LOSS_GRADIENT not in traced_mean[1].stated
    assert UNIT_LOSS_GRADIENT in declared_mean[1].stated and UNIT_LOSS_GRADIENT in declared_sum[1].stated
    for name, rule in traced_mean[2].items():
        mean, total = declared_mean[2][name], declared_sum[2][name]
        assert (rule.init_std, rule.multiplier, rule.lr) == (mean.init_std, mean.multiplier, mean.lr), name
        assert (rule.init_std, rule.multiplier) == (total.init_std, total.multiplier), name
        assert rule.lr - total.lr == Mono.of(width=1), name
    torch.manual_seed(0)
    state = {k: v.double() for k, v in _Regressor(TARGET).state_dict().items()}
    x, y = torch.randn(16, 8, dtype=torch.float64), torch.randn(16, TARGET, dtype=torch.float64)
    after_traced, lr_traced = _stepped(_MeanSquaredError, *traced_mean, state, lambda m, x, y: m(x, y).mean(), x, y)
    after_mean, lr_mean = _stepped(_Regressor, *declared_mean, state,
                                   lambda m, x, y: (m(x) - y).square().mean(), x, y)
    after_sum, lr_sum = _stepped(_Regressor, *declared_sum, state,
                                 lambda m, x, y: (m(x) - y).square().sum(-1).mean() / BASE, x, y)
    assert lr_traced == lr_mean
    assert [b / a for a, b in zip(lr_traced, lr_sum)] == pytest.approx([BASE / TARGET] * len(lr_sum), rel=1e-12)
    for name, value in after_traced.items():
        assert not torch.equal(value, state[name]), name
        for other in (after_mean, after_sum):
            torch.testing.assert_close(other[name], value, rtol=1e-12, atol=0)


def test_an_ambiguous_or_duplicated_reduction_is_refused():
    """Undeclared over a growing dim, an external objective's reduction could move a coefficient by its count; on a
    traced objective nothing is left to reduce."""
    with pytest.raises(FrontendError, match="declare how its external objective reduces them"):
        _derived(_Regressor)
    with pytest.raises(FrontendError, match="no feature entries left to reduce"):
        _derived(_MeanSquaredError, "mean")
    graph = Graph()
    with pytest.raises(ValueError, match="is not 'sum' or 'mean'"):
        graph.loss(graph.input("x", graph.dim("in")), "median")


def _hand_built(reduction, out=None):
    """x -> tanh(W_in x) -> W_out, the loss boundary ``out``-sized (default: the growing hidden dim)."""
    graph = Graph()
    d_in, width = graph.dim("in"), graph.dim("hidden", width=1)
    hidden = graph.act(graph.linear(graph.input("x", d_in, encoding="dense"), width, "W_in"), "tanh")
    graph.loss(graph.linear(hidden, width if out is None else graph.dim(out), "W_out"), reduction)
    return graph


def test_a_fixed_boundary_needs_no_declaration():
    """Over fixed entries every reduction is a fixed count: the same rules declared or not, and nothing stated."""
    rules = [parameterize(d, SGD) for d in (derive_for(_hand_built(r, "out"), SGD) for r in (None, "sum", "mean"))]
    assert rules[0] == rules[1] == rules[2]
    assert not any(UNIT_LOSS_GRADIENT in rule.assumes for rule in rules[0].values())


def test_an_independent_objective_seeds_only_its_own_parameters():
    """W_aux reaches only an auxiliary objective over its own growing dim: its declared mean moves W_aux's lr by n and
    leaves the main loss's parameters as they are."""
    def built(reduction):
        graph = Graph()
        d_in, width = graph.dim("in"), graph.dim("hidden", width=1)
        x = graph.input("x", d_in, encoding="dense")
        graph.loss(graph.linear(graph.act(graph.linear(x, width, "W_in"), "tanh"), graph.dim("out"), "W_out"))
        graph.loss(graph.linear(x, width, "W_aux"), reduction)
        return parameterize(derive_for(graph, SGD), SGD)
    mean, total = built("mean"), built("sum")
    assert mean["W_aux"].lr - total["W_aux"].lr == Mono.of(width=1)
    assert (mean["W_in"], mean["W_out"]) == (total["W_in"], total["W_out"])
    assert UNIT_LOSS_GRADIENT in mean["W_aux"].assumes and UNIT_LOSS_GRADIENT not in mean["W_out"].assumes


def test_the_count_follows_the_boundary_through_graph_maps():
    """`Graph.along` remaps the boundary's dims, and so its count; its axes are the graph's."""
    graph = _hand_built("mean")
    (t,) = graph.loss_inputs
    assert graph.loss_denominator(t) == Mono.of(width=1) and "width" in graph.scaling_axes
    along = graph.along({"width": 2})
    assert along.loss_denominator(along.loss_inputs[0]) == Mono.of(t=2)


def _models(ratio):
    """GraphModels of the declared mean and sum boundaries at width ratio ``ratio``: the same forward."""
    out = {}
    for reduction in ("mean", "sum"):
        graph = _hand_built(reduction)
        derivation = derive_for(graph, SGD)
        torch.manual_seed(0)
        out[reduction] = GraphModel(graph, derivation, parameterize(derivation, SGD),
                                    Shape(BASE_SIZES, AxisRatios({"width": ratio}), {}))
    return out


def test_finite_execution_divides_by_the_count_at_the_shape():
    """`mean_loss`, the recorded backward (`measure_signals_batched`) and the TP finite trace divide the mean
    boundary's loss by its count n / n0 = 4."""
    models = _models(4.0)
    torch.manual_seed(0)
    x = torch.randn(2, 1, 8)
    logits = {r: model(None, inputs={"x": x})[0] for r, model in models.items()}
    targets = torch.randint(0, 32, (2, 1))
    losses = {r: validate.mean_loss(m.graph, logits[r], targets, 2, m.shape.ratios) for r, m in models.items()}
    torch.testing.assert_close(losses["mean"], losses["sum"] / 4)
    with pytest.raises(ValueError, match="pass the run's axis ratios"):
        validate.mean_loss(models["mean"].graph, logits["mean"], targets, 2)
    signals = {r: validate.measure_signals_batched(m.graph, SGD, BASE_SIZES, {"width": 4.0}, batch=2, seq=1,
                                                   seeds=[0, 1])
               for r, m in models.items()}
    assert signals["sum"].keys() == signals["mean"].keys() and any(map(len, signals["sum"].values()))
    for name, layers in signals["sum"].items():
        for mean, total in zip(signals["mean"][name], layers, strict=True):
            np.testing.assert_allclose(mean, total / 4, rtol=1e-9, atol=0, err_msg=name)
    traces = {r: finite_trace(m.graph, m.derivation, m.rules, SGD, BASE_SIZES, {"width": 4.0}, torch.zeros(2, 1).long(),
                              targets, 1, inputs={"x": x}) for r, m in models.items()}
    assert traces["sum"]["grads"][0]
    for key, total in traces["sum"]["grads"][0].items():
        torch.testing.assert_close(traces["mean"]["grads"][0][key], total / 4)


def test_first_step_constants_derive_the_count():
    """At n / n0 = 4 the mean's loss gradient has mean square 4^-2 times the sum's and, under each one's lr, gain and
    curvature 4^-1 times: the same greedy base lr (the transfer)."""
    constants = {r: step_constants(m, SGD, betas=(0.9, 0.99), batch=4) for r, m in _models(4.0).items()}
    spaces = {r: c.function_space() for r, c in constants.items()}
    assert constants["mean"].loss_gradient_ms == pytest.approx(constants["sum"].loss_gradient_ms / 16, rel=1e-12)
    for key in ("gain", "curvature"):
        assert spaces["mean"][key] == pytest.approx(spaces["sum"][key] / 4, rel=1e-12), key
    assert spaces["mean"]["greedy"] == pytest.approx(spaces["sum"]["greedy"], rel=1e-12)


def test_the_limit_backward_is_seeded_over_the_count():
    """`LimitModel.train`'s first gradients under the mean are the sum's times r^-1, order by order."""
    grads = {}
    for reduction in ("mean", "sum"):
        graph = _hand_built(reduction)
        derivation = derive_for(graph, SGD)
        limit = LimitModel(graph, derivation, parameterize(derivation, SGD), SGD, BASE_SIZES, virtual=16)
        grads[reduction] = limit.train(torch.zeros(2, 1).long(), torch.zeros(2, 1).long(), 1,
                                       inputs={"x": torch.randn(2, 1, 8, generator=torch.Generator().manual_seed(0),
                                                                dtype=torch.float64)}).grads[0]
    assert grads["sum"].keys() == grads["mean"].keys() and grads["sum"]
    for key, total in grads["sum"].items():
        mean = grads["mean"][key]
        assert set(mean.terms) == {e - 1 for e in total.terms}, key
        for e, term in total.terms.items():
            torch.testing.assert_close(mean.terms[e - 1].coef, term.coef)


def test_module_conformance_measures_the_declared_reduction():
    """`validate`'s module loss divides the boundary by its count at each build: the derived gradients' n^-1 is
    measured, not the sum's n^0."""
    traced, derivation, rules = _derived(_Regressor, "mean")
    checks = validate.module_conformance(_Regressor, _Regressor.example, traced, derivation, rules,
                                         SGD, ratios=(1, 4, 16), seeds=16, gradient_scale="init")["width"]
    grads = {c.name: c.engine for c in checks if c.quantity == "grad"}
    assert grads == pytest.approx({"fc1.weight": -1, "tanh": -1, "fc2.weight": -1}), grads
    assert not validate.misses(checks, validate.SMALL_SIZES)
