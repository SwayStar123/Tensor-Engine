"""Dropout: execution, derivation invariance, the engine's noise-to-signal exponents, and their numerical conformance.

The mask's mean passes (so no rule of the network changes: the derived parameterization is the same with or without
dropout) and its fresh-per-step noise is tracked by `Derivation.noise` / `noise_ratio`. The measured noise-to-signal
slopes (`validate.measure_noise`, through the shipped path: derive_for -> parameterize -> GraphModel -> param_groups ->
EngineOptimizer) are compared with them at several widths and depths; `experiments/dropout_noise.py` is the wider run.
"""
from fractions import Fraction

import numpy as np
import pytest
import torch

from experiments.dropout_noise import bigram_task, build, measure, mlp_task, slope, train
from tensor_engine import Assumptions, Graph, Mono
from tensor_engine.calculus import ADAM, SGD
from tensor_engine.parameterize import parameterize
from tensor_engine.solve import derive_for
from tensor_engine.torch_model import GraphModel, Shape
from tensor_engine.torch_ops import dropout as dropout_op
from tensor_engine.validate import measure_noise, measure_noise_layers

from .models import dropout_mlp, dropout_stack

HALF = Fraction(1, 2)


# ----- execution ----------------------------------------------------------------------------------------------------
def single_dropout(p: float, per: str = "coordinate"):
    """input -> dropout -> loss: the model's output is the dropout of its (dense) input."""
    g = Graph()
    x = g.input("x", g.dim("in"), encoding="dense")
    g.loss(g.dropout(x, p, name="drop", per=per))
    d = derive_for(g, ADAM)
    return GraphModel(g, d, parameterize(d, ADAM), Shape({"in": 7}, {}, {}))


def test_eval_is_identity_and_training_is_inverted_dropout():
    p, x = 0.3, torch.randn(4000, 3, 7)
    model = single_dropout(p)
    model.eval()
    assert torch.equal(model(None, inputs={"x": x})[0][0], x)
    model.train()
    ys = torch.stack([model(None, inputs={"x": x})[0][0] for _ in range(8)])
    keep = (ys != 0).double().mean().item()
    assert keep == pytest.approx(1 - p, abs=0.01)
    scale = ys[ys != 0] / x.expand_as(ys)[ys != 0]
    assert torch.allclose(scale, torch.full_like(scale, 1 / (1 - p)), rtol=1e-5)       # kept entries are x / (1 - p)
    # the mean passes and the second moment grows by 1 / (1 - p), entry by entry in expectation
    assert ys.mean().item() == pytest.approx(x.mean().item(), abs=0.02)
    assert ys.pow(2).mean().item() == pytest.approx(x.pow(2).mean().item() / (1 - p), rel=0.02)


def test_zero_rate_is_identity_in_training():
    x = torch.randn(5, 3, 7)
    assert torch.equal(dropout_op(x, 0.0), x)
    model = single_dropout(0.0)
    model.train()
    assert torch.equal(model(None, inputs={"x": x})[0][0], x)


def test_per_example_mask_is_shared_over_positions_and_features():
    p, ones = 0.5, torch.ones(64, 5, 7)
    model = single_dropout(p, per="example")
    model.train()
    y = model(None, inputs={"x": ones})[0][0]
    assert torch.equal(y, y[:, :1, :1].expand_as(y))                  # constant within an example
    assert set(y[:, 0, 0].tolist()) == {0.0, 1 / (1 - p)}             # a mix of kept and dropped examples
    coordinate = single_dropout(p)
    coordinate.train()
    z = coordinate(None, inputs={"x": ones})[0][0]
    assert not torch.equal(z, z[:, :1, :1].expand_as(z))


# ----- derivation invariance ------------------------------------------------------------------------------------------
CASES = [(dropout_mlp, {}, ()), (dropout_stack, {"alpha": HALF}, ("depth",)), (dropout_stack, {"alpha": Fraction(1)}, ("depth",))]


@pytest.mark.parametrize("opt", [ADAM, SGD], ids=lambda o: o.name)
@pytest.mark.parametrize("per", ["coordinate", "example"])
@pytest.mark.parametrize("build_graph,kwargs,independent", CASES, ids=["mlp", "stack-half", "stack-one"])
def test_dropout_changes_no_parameterization(build_graph, kwargs, independent, per, opt):
    """The mask has mean one, so every parameter's (sigma, mu), every derived factor and the rendered rules are those of
    the graph without the dropout ops, and the dropout adds no issue."""
    with_ = derive_for(build_graph(per=per, **kwargs), opt, init_independent_of=independent)
    without = derive_for(build_graph(dropout=False, **kwargs), opt, init_independent_of=independent)
    assert with_.issues == [] and without.issues == []
    assert with_.factors == without.factors
    for name, r in without.params.items():
        assert (with_.params[name].sigma, with_.params[name].mu) == (r.sigma, r.mu), name
    rules_with, rules_without = parameterize(with_, opt), parameterize(without, opt)
    assert rules_with == rules_without
    for name, forward in without.forward.items():
        assert with_.forward[name] == forward and with_.delta[name] == without.delta[name], name


# ----- the engine's noise exponents -------------------------------------------------------------------------------------
def ratios(d, axis):
    return {name: v.get(axis) for name, v in d.noise_ratio().items()}


def test_mlp_noise_ratio_exponents():
    """muP readout: the logits' mask noise is a CLT sum over the width, the signal an LLN sum: n^-1/2; hidden tensors:
    width-independent. Per-example masks keep the logits' ratio. An SP-style init (every matrix at 1 / sqrt(fan_in)) keeps
    it only in the lazy regime the pure order derives for it (every layer's change is below its init scale, the logits'
    signal a CLT sum too); the default non-laziness desideratum raises the learning rates until the layers learn, the
    readout's update is aligned again and the ratio is n^-1/2, as for muP. Pinning only the readout to n^-1/2 does not: the
    engine then lowers W_h1's init so the logits stay at n^-1/2 at init, and the ratio stays n^-1/2."""
    coordinate = ratios(derive_for(dropout_mlp(per="coordinate"), ADAM), "width")
    assert coordinate == {"drop0": 0, "W_h1": 0, "h1": 0, "drop1": 0, "W_out": -HALF}
    assert ratios(derive_for(dropout_mlp(per="example"), ADAM), "width")["W_out"] == 0
    sp_init = {"W_out": Mono.of(width=-HALF), "W_h1": Mono.of(width=-HALF)}
    pure = derive_for(dropout_mlp(), ADAM, Assumptions(desiderata=()), init=sp_init)
    assert ratios(pure, "width")["W_out"] == 0 and set(pure.lazy()) >= {"W_in", "h1"}      # the lazy (kernel) regime
    sp = derive_for(dropout_mlp(), ADAM, init=sp_init)       # non-lazy by default: the readout's update is aligned
    assert sp.lazy() == {} and ratios(sp, "width")["W_out"] == -HALF
    readout_only = derive_for(dropout_mlp(), ADAM, init={"W_out": Mono.of(width=-HALF)})
    assert ratios(readout_only, "width")["W_out"] == -HALF


@pytest.mark.parametrize("per", ["coordinate", "example"])
def test_stack_noise_ratio_exponents(per):
    """The stream's noise ratio is L^(1/2 - alpha): flat at alpha = 1/2, L^-1/2 at alpha = 1; the block's own dropout
    keeps its hidden tensors' ratio Theta(1)."""
    for alpha, stream in ((HALF, 0), (Fraction(1), -HALF)):
        d = derive_for(dropout_stack(alpha, per=per), ADAM, init_independent_of=("depth",))
        got = ratios(d, "depth")
        assert d.issues == []
        assert got["res"] == got["ln_f"] == got["stream"] == stream
        assert got["drop"] == 0


@pytest.mark.parametrize("graph", [dropout_mlp(ratio=None), dropout_stack(Fraction(1), ratio=None)], ids=["mlp", "stack"])
def test_free_ratio_is_a_constant_rate(graph):
    d = derive_for(graph, ADAM, init_independent_of=("depth",))
    assert d.issues == []
    assert d.factors and all(f == Mono() for f in d.factors.values())


# ----- numerical conformance --------------------------------------------------------------------------------------------
TOL = 0.2


def fitted(xs, runs):
    """Mean over seeds of the log-log slope of noise / signal vs ``xs`` (runs: seed -> [(noise, signal) per x])."""
    return float(np.mean([slope(xs, [n / s for n, s in run]) for run in runs]))


def test_null_has_no_noise():
    _, model = build(dropout_mlp(p=0.0), {"in": 32, "hidden": 64, "out": 10}, {"width": 1.0})
    _, probe = mlp_task(8, 0)
    for noise, signal in measure_noise(model, probe).values():
        assert noise == 0 and signal > 0


def test_measure_noise_matches_its_definition():
    """The helper's noise of a bare dropout layer is its rate: sqrt(p / (1 - p)) times the input's RMS."""
    p = 0.2
    model = single_dropout(p)
    x = torch.randn(512, 4, 7)
    ((noise, signal),) = measure_noise_layers(model, {"x": x}, ["drop"], pairs=8)["drop"]
    assert signal == pytest.approx(x.pow(2).mean().sqrt().item(), rel=1e-5)
    assert noise / signal == pytest.approx((p / (1 - p)) ** 0.5, rel=0.05)
    assert model.training                                              # the flag is restored


@pytest.mark.parametrize("per", ["coordinate", "example"])
def test_mlp_width_noise_conformance(per):
    """Measured noise / signal slope vs width, at init and after a few Adam steps through the shipped path, against
    the engine's `Derivation.noise_ratio` (noise minus the trained scale). At init that is the measured quantity only
    where the trained scale is the init scale: the logits' trained scale is their change, which init does not have
    (per-example noise is proportional to the signal, so at init the logits' ratio is Theta(1) whatever the width)."""
    widths, names = (64, 128, 256, 512), ["W_h1", "h1", "drop1", "W_out"]
    graph = dropout_mlp(p=0.2, per=per)
    d, _ = build(graph, {"in": 32, "hidden": 64, "out": 10}, {"width": 1.0})
    engine = {phase: {n: float(d.noise_ratio()[n].get("width")) for n in names} for phase in ("init", "trained")}
    at_init = [n for n in names if d.trained(n) == d.forward[n]]
    assert at_init == ["W_h1", "h1", "drop1"]
    runs = {"init": [], "trained": []}
    for seed in range(2):
        per_w = {"init": [], "trained": []}
        for w in widths:
            _, model = build(graph, {"in": 32, "hidden": 64, "out": 10}, {"width": w / 64}, seed=seed)
            batches, probe = mlp_task(64, seed)
            per_w["init"].append(measure(model, probe, names, 4))
            train(model, batches, 30)
            per_w["trained"].append(measure(model, probe, names, 4))
        for phase in runs:
            runs[phase].append(per_w[phase])
    for phase in runs:
        for n in (at_init if phase == "init" else names):
            got = fitted(widths, [[(m[n][0], m[n][1]) for m in run] for run in runs[phase]])
            assert abs(got - engine[phase][n]) < TOL, (per, phase, n, engine[phase][n], got)


@pytest.mark.parametrize("alpha", [HALF, Fraction(1)], ids=["alpha-half", "alpha-one"])
def test_stack_depth_noise_conformance(alpha):
    """The final stream's noise / signal slope vs depth: L^(1/2 - alpha) (engine), at init and after a few steps."""
    depths, base = (2, 4, 8, 16), {"vocab": 64, "d": 64, "ff": 256}
    graph = dropout_stack(alpha, p=0.2)
    d, _ = build(graph, base, {"depth": 1.0, "width": 1.0}, {"stream": 2}, independent=("depth",))
    expected = float(d.noise_ratio()["res"].get("depth"))
    assert expected == float(HALF - alpha)
    runs = {"init": [], "trained": []}
    for seed in range(2):
        per_l = {"init": [], "trained": []}
        for L in depths:
            _, model = build(graph, base, {"depth": L / 2, "width": 1.0}, {"stream": 2}, independent=("depth",),
                             seed=seed)
            batches, probe = bigram_task(16, 8, seed, probe=128)
            per_l["init"].append(measure(model, probe, ["res"], 4)["res"][2:])      # the last layer: the final stream
            train(model, batches, 10)
            per_l["trained"].append(measure(model, probe, ["res"], 4)["res"][2:])
        for phase in runs:
            runs[phase].append(per_l[phase])
    for phase in runs:
        got = fitted(depths, runs[phase])
        assert abs(got - expected) < TOL, (alpha, phase, expected, got)


def test_backward_includes_the_ratio_term_for_a_growing_ratio():
    """The input gradient of a dropout is m g / q: the max of g and g + ratio (claims.DROPOUT_FORWARD with g for x).
    A growing ratio must reach the input's gradient exponent (the rule once returned both terms as if they were two
    inputs' gradients and `solve._backward` read only the first: width^-3/4 here instead of width^-1/2)."""
    ratio = Mono.of(width=Fraction(1, 4))
    d = derive_for(dropout_mlp(ratio=ratio), ADAM)
    assert d.grad["h1"] == d.grad["drop1"] + ratio == Mono.of(width=-HALF)
    assert d.grad["h0"] == d.grad["drop0"] + ratio
    # a shrinking ratio changes nothing: the max is g itself
    shrinking = derive_for(dropout_mlp(ratio=Mono.of(width=-Fraction(1, 4))), ADAM)
    assert shrinking.grad["h1"] == shrinking.grad["drop1"]

# ----- the non-laziness desideratum, measured: an SP-style init, with and without it ------------------------------------

def _relative_feature_change(assumptions, seed: int, width: int, steps: int = 30) -> dict[str, float]:
    """RMS change of the hidden activations over ``steps`` Adam steps (eval mode, the same probe inputs), relative to
    their size at init, for the SP-style init the dropout MLP tests pin (every matrix at 1 / sqrt(fan_in))."""
    from tensor_engine.parameterize import parameterize
    from tensor_engine.torch_model import GraphModel, Shape
    graph = dropout_mlp(p=0.2)
    d = derive_for(graph, ADAM, assumptions, init={"W_out": Mono.of(width=-HALF), "W_h1": Mono.of(width=-HALF)})
    torch.manual_seed(seed)
    model = GraphModel(graph, d, parameterize(d, ADAM), Shape({"in": 32, "hidden": 64, "out": 10}, {"width": width / 64}, {}))
    batches, probe = mlp_task(64, seed)
    model.eval()
    with torch.no_grad():
        _, before = model(None, record=True, inputs=probe)
    before = {n: before[n][0].detach().clone() for n in ("h0", "h1")}
    train(model, batches, steps)
    model.eval()
    with torch.no_grad():
        _, after = model(None, record=True, inputs=probe)
    return {n: float((after[n][0] - before[n]).pow(2).mean().sqrt() / before[n].pow(2).mean().sqrt()) for n in before}


@pytest.mark.slow
def test_sp_init_is_lazy_under_the_pure_order_and_learns_under_the_desiderata():
    """Coordinate check along the width (CPU, 3 seeds, 30 Adam steps, widths 64-256): with an SP-style init the pure
    order's learning rates leave the hidden layers lazy, the relative feature change falling like width^-1/2 (the
    kernel regime `Derivation.lazy` reports); the default non-laziness desideratum raises them until the features
    move by a constant fraction (width^0). Measured slopes: pure -0.45 +- 0.02 and default +0.07 +- 0.05 at widths
    64-512 (the exponents the derivations state: -1/2 and 0)."""
    widths = (64, 128, 256)
    slopes = {}
    for label, assumptions in (("pure", Assumptions(desiderata=())), ("default", Assumptions())):
        per_seed = []
        for seed in range(3):
            runs = [_relative_feature_change(assumptions, seed, w) for w in widths]
            per_seed.append({n: slope(widths, [r[n] for r in runs]) for n in ("h0", "h1")})
        slopes[label] = {n: float(np.mean([s[n] for s in per_seed])) for n in ("h0", "h1")}
    assert all(-0.65 < v < -0.3 for v in slopes["pure"].values()), slopes
    assert all(-0.2 < v < 0.25 for v in slopes["default"].values()), slopes
