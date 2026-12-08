"""Dropout: execution, derivation invariance, the engine's noise-to-signal exponents, and their numerical conformance.

The mask's mean passes (so no coefficient of the network changes: the derived parameterization is the same with or
without dropout, each rule resting on the mask's premises where the engine's reads place them) and its fresh-per-step
noise is tracked by `Derivation.noise` / `noise_ratio`. The measured noise-to-signal
slopes (`validate.measure_noise`, through the shipped path: derive_for -> parameterize -> GraphModel -> param_groups ->
EngineOptimizer) are compared with them at several widths and depths; `experiments/dropout_noise.py` is the wider run.
"""
import functools
from dataclasses import replace
import importlib
import math
from fractions import Fraction

import numpy as np
import pytest
import torch

from experiments.dropout_noise import bigram_task, build, derive, measure, mlp_task, slope, train
from tensor_engine import Assumptions, Graph, Mono, Propagation, measurable
from tensor_engine.assumptions import UNBUILT_CHANGE_INDEPENDENCE
from tensor_engine.calculus import ADAM, SGD
from tensor_engine.parameterization import parameterize
from tensor_engine.solve import derive_for
from tensor_engine.torch_model import GraphModel, Shape
from tensor_engine.torch_optim import DEFAULT_BETAS
from tensor_engine.torch_ops import dropout as dropout_op
from tensor_engine.validate import measure_noise, measure_noise_layers

from tensor_engine.model_zoo.models import dropout_mlp, dropout_stack
from tests import bands
from tests.cached import copied
from tests.known_misses import listed
from tests.slope_null import FINDING, SETS, Mean, expected_miss, misses

pytestmark = pytest.mark.usefixtures("one_thread")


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
    tests = 3       # the kept share, the mean and the second moment
    keep = (ys != 0).double().mean().item()
    assert keep == pytest.approx(1 - p, abs=bands.proportion(ys.numel(), 1 - p, tests))
    scale = ys[ys != 0] / x.expand_as(ys)[ys != 0]
    assert torch.allclose(scale, torch.full_like(scale, 1 / (1 - p)), rtol=1e-5)       # kept entries are x / (1 - p)
    # the mean passes and the second moment grows by 1 / (1 - p), entry by entry in expectation; each draw of
    # x m / (1 - p) (m ~ Bernoulli(1 - p)) has variance x^2 p / (1 - p), its square x^4 p / (1 - p)^3
    assert ys.mean().item() == pytest.approx(
        x.mean().item(), abs=bands.gaussian_mean(ys.numel(), (x.pow(2).mean() * p / (1 - p)).sqrt().item(), tests))
    kurtosis = (x.pow(4).mean() / x.pow(2).mean() ** 2).item()
    assert ys.pow(2).mean().item() == pytest.approx(
        x.pow(2).mean().item() / (1 - p), rel=bands.second_moment_rel(ys.numel(), 1 + kurtosis * p / (1 - p), tests))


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


@copied
def without_dropout(case, opt):
    """`CASES[case]` without the dropout ops: its derivation and rules, a fresh copy per call."""
    build_graph, kwargs, independent = CASES[case]
    derived = derive_for(build_graph(dropout=False, **kwargs), opt, init_independent_of=independent)
    return derived, parameterize(derived, opt)


def test_the_shared_derivation_equals_a_fresh_one_and_follows_every_argument():
    build_graph, kwargs, independent = CASES[1]
    fresh = derive_for(build_graph(dropout=False, **kwargs), ADAM, init_independent_of=independent)
    hit, rules = without_dropout(1, ADAM)
    observed = lambda d: repr((d.params, d.factors, d.forward, d.delta))  # noqa: E731
    assert observed(hit) == observed(fresh) and repr(rules) == repr(parameterize(fresh, ADAM))
    assert observed(without_dropout(2, ADAM)[0]) != observed(hit) and repr(without_dropout(1, SGD)[1]) != repr(rules)


@pytest.mark.parametrize("opt", [ADAM, SGD], ids=lambda o: o.name)
@pytest.mark.parametrize("per", ["coordinate", "example"])
@pytest.mark.parametrize("case", range(len(CASES)), ids=["mlp", "stack-half", "stack-one"])
def test_dropout_changes_no_coefficient_and_adds_only_its_premises(case, per, opt):
    """The mask has mean one, so every parameter's (sigma, mu), every derived factor and the rendered rules are those of
    the graph without the dropout ops, and the dropout adds no issue. Their statements but these: each rule also rests
    on the masks' own premises its rows read (`assert_only_mask_premises_added`), and a dropout output is a tensor of
    its own, non-lazy through the same attained change as its input, so 'attained change not cancelled' lists those
    found non-lazy so (`Derivation.uncancelled_non_lazy`) too, on the parameters nearest them."""
    build_graph, kwargs, independent = CASES[case]
    graph = build_graph(per=per, **kwargs)
    with_ = derive_for(graph, opt, init_independent_of=independent)
    without, rules_without = without_dropout(case, opt)
    assert with_.unresolved == [] and without.unresolved == []
    assert with_.factors == without.factors
    for name, r in without.params.items():
        assert (with_.params[name].sigma, with_.params[name].mu) == (r.sigma, r.mu), name
    masks = {op.output.name for op in graph.ops if op.kind == "dropout"}
    assert set(with_.uncancelled_non_lazy()) - set(without.uncancelled_non_lazy()) <= masks
    assert_only_mask_premises_added(with_, parameterize(with_, opt), rules_without, ("attained change not cancelled",))
    for name, forward in without.forward.items():
        assert with_.forward[name] == forward and with_.delta[name] == without.delta[name], name


def assert_only_mask_premises_added(with_, rules_with, rules_without, also=()):
    """Every rule is its rule without the dropout ops but for its ``assumes``, which add exactly the dropout ops' own
    premises (`measurable.stated`) the engine's read analysis places on its parameter (`Derivation.param_stated`), and
    any of the ``also`` statements; some rule reads them."""
    facts = measurable.analyse(with_.graph)
    own = {s.name for op in with_.graph.ops if op.kind == "dropout"
           for s in measurable.stated(op, facts, with_.assumptions)}
    placed = {name: {s.name for s in found} & own for name, found in with_.param_stated.items()}
    assert rules_with.keys() == rules_without.keys() and own and any(placed.values())
    for name, rule in rules_with.items():
        before = rules_without[name]
        assert replace(rule, assumes=()) == replace(before, assumes=()), name
        names, previous = {s.name for s in rule.assumes}, {s.name for s in before.assumes}
        assert previous <= names and names - previous - set(also) == placed.get(name, set()), name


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
        assert d.unresolved == []
        assert got["res"] == got["ln_f"] == got["stream"] == stream
        assert got["drop"] == 0


@pytest.mark.parametrize("graph", [dropout_mlp(ratio=None), dropout_stack(Fraction(1), ratio=None)], ids=["mlp", "stack"])
def test_free_ratio_is_a_constant_rate(graph):
    d = derive_for(graph, ADAM, init_independent_of=("depth",))
    assert d.unresolved == []
    assert d.factors and all(f == Mono() for f in d.factors.values())


# ----- numerical conformance --------------------------------------------------------------------------------------------
GATED_SEEDS = 4     # seeds of a run gated by `slope_null.misses`, which fails an underpowered check
MLP_SEEDS = 16      # the MLP's: at 4 its slopes' spread is too heavy-tailed to tell an offset from the band's edge
# recorded offsets (regression tripwires on held-out seeds) and band-edge slopes: `tests/known_misses.py`
MLP_OFFSETS, MLP_EDGE = listed("dropout mlp coordinate offsets"), listed("dropout mlp coordinate edge")
STACK_HALF, STACK_ONE = listed("dropout stack alpha-half offsets"), listed("dropout stack alpha-one offsets")


def fitted(xs, runs) -> Mean:
    """The log-log slope of noise / signal vs ``xs`` over seed sets (runs: seed set -> [(noise, signal) per x])."""
    return Mean.of([slope(xs, [n / s for n, s in run]) for run in runs])


def test_null_has_no_noise():
    graph = dropout_mlp(p=0.0)
    model = build(graph, *derive(graph), {"in": 32, "hidden": 64, "out": 10}, {"width": 1.0})
    _, probe = mlp_task(8, 0)
    for noise, signal in measure_noise(model, probe).values():
        assert noise == 0 and signal > 0


def test_measure_noise_matches_its_definition():
    """The helper's noise of a bare dropout layer is its rate: sqrt(p / (1 - p)) times the input's RMS."""
    p = 0.2
    model = single_dropout(p)
    x, pairs = torch.randn(512, 4, 7), 8
    ((noise, signal),) = measure_noise_layers(model, {"x": x}, ["drop"], pairs=pairs)["drop"]
    assert signal == pytest.approx(x.pow(2).mean().sqrt().item(), rel=1e-5)
    # noise^2 / signal^2 averages x^2 w / n over n = pairs x entries draws, w = (m - m')^2 / (2 (1 - p)^2) (mean
    # p / (1 - p), nonzero with probability q = 2 p (1 - p)); the ratio is its square root, half its relative band
    q, kurtosis = 2 * p * (1 - p), (x.pow(4).mean() / x.pow(2).mean() ** 2).item()
    rel = bands.second_moment_rel(pairs * x.numel(), 1 + kurtosis * (1 - q) / q) / 2
    assert noise / signal == pytest.approx((p / (1 - p)) ** 0.5, rel=rel)
    assert model.training                                              # the flag is restored


MLP_NAMES = ["W_h1", "h1", "drop1", "W_out"]


@functools.cache
def mlp_noise(per, seeds) -> tuple[dict, dict]:
    """{(phase, name): fitted slope over ``seeds``} of the MLP's noise / signal vs width 64-512, at init and after 30
    Adam steps through the shipped path, and the engine's exponents (`Derivation.noise_ratio`; at init only where the
    trained scale is the init scale)."""
    widths = (64, 128, 256, 512)
    graph = dropout_mlp(p=0.2, per=per)
    d, rules = derive(graph)
    at_init = [n for n in MLP_NAMES if d.trained(n) == d.forward[n]]
    assert at_init == ["W_h1", "h1", "drop1"]
    runs = {"init": [], "trained": []}
    for seed in seeds:
        per_w = {"init": [], "trained": []}
        for w in widths:
            model = build(graph, d, rules, {"in": 32, "hidden": 64, "out": 10}, {"width": w / 64}, seed=seed)
            batches, probe = mlp_task(64, seed)
            per_w["init"].append(measure(model, probe, MLP_NAMES, 4))
            train(model, batches, 30)
            per_w["trained"].append(measure(model, probe, MLP_NAMES, 4))
        for phase in runs:
            runs[phase].append(per_w[phase])
    keys = [(phase, n) for phase in runs for n in (at_init if phase == "init" else MLP_NAMES)]
    measured = {(phase, n): fitted(widths, [[(m[n][0], m[n][1]) for m in run] for run in runs[phase]])
                for phase, n in keys}
    return measured, {(phase, n): float(d.noise_ratio()[n].get("width")) for phase, n in keys}


@pytest.mark.parametrize("per, offsets, edge", [("coordinate", MLP_OFFSETS, MLP_EDGE), ("example", {}, {})],
                         ids=["coordinate", "example"])
def test_mlp_width_noise_conformance(per, offsets, edge):
    """Measured noise / signal slope vs width, at init and after a few Adam steps through the shipped path, against
    the engine's `Derivation.noise_ratio` (noise minus the trained scale). At init that is the measured quantity only
    where the trained scale is the init scale: the logits' trained scale is their change, which init does not have
    (per-example noise is proportional to the signal, so at init the logits' ratio is Theta(1) whatever the width).
    Slopes off it beyond the band are gated at their recorded offsets; the band-edge ones apart."""
    measured, engine = mlp_noise(per, range(MLP_SEEDS))
    measured = {key: mean for key, mean in measured.items() if key not in edge}
    assert not misses(measured, engine, offsets), per


@pytest.mark.parametrize("key", sorted(MLP_EDGE), ids=str)
def test_mlp_width_noise_at_the_band_edge(key):
    """A band-edge slope (per-coordinate masks): a strict expected miss of its recorded offset (`expected_miss`)."""
    measured, engine = mlp_noise("coordinate", range(MLP_SEEDS))
    missed = misses({key: measured[key]}, {key: engine[key]}, {key: MLP_EDGE[key]})
    expected_miss(missed, f"offset at the band's edge ({FINDING})")


def stack_noise(alpha, seeds) -> tuple[dict, float]:
    """{phase: fitted slope over ``seeds``} of the final stream's noise / signal vs depth 2-16, at init and after 10
    steps, and the engine's exponent L^(1/2 - alpha)."""
    depths, base = (2, 4, 8, 16), {"vocab": 64, "d": 64, "ff": 256}
    graph = dropout_stack(alpha, p=0.2)
    d, rules = derive(graph, independent=("depth",))
    expected = float(d.noise_ratio()["res"].get("depth"))
    assert expected == float(HALF - alpha)
    runs = {"init": [], "trained": []}
    for seed in seeds:
        per_l = {"init": [], "trained": []}
        for L in depths:
            model = build(graph, d, rules, base, {"depth": L / 2, "width": 1.0}, {"stream": 2}, seed=seed)
            batches, probe = bigram_task(16, 8, seed, probe=128)
            per_l["init"].append(measure(model, probe, ["res"], 4)["res"][2:])      # the last layer: the final stream
            train(model, batches, 10)
            per_l["trained"].append(measure(model, probe, ["res"], 4)["res"][2:])
        for phase in runs:
            runs[phase].append(per_l[phase])
    return {phase: fitted(depths, runs[phase]) for phase in runs}, expected


@pytest.mark.slow
@pytest.mark.parametrize("alpha, offsets", [(HALF, STACK_HALF), (Fraction(1), STACK_ONE)],
                         ids=["alpha-half", "alpha-one"])
def test_stack_depth_noise_conformance(alpha, offsets):
    """The final stream's noise / signal slope vs depth: L^(1/2 - alpha) (engine), at init and after a few steps, at
    the recorded offsets (tripwires measured on held-out seeds, `FINDING`). Slow: a reduced fast variant
    (2-3 seeds) is underpowered for the gate."""
    measured, expected = stack_noise(alpha, range(GATED_SEEDS))
    assert not misses(measured, dict.fromkeys(measured, expected), offsets), alpha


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

def _sp_derivation(assumptions):
    """The SP-style init the dropout MLP tests pin (every matrix at 1 / sqrt(fan_in)) under ``assumptions``."""
    return derive_for(dropout_mlp(p=0.2), ADAM, assumptions,
                      init={"W_out": Mono.of(width=-HALF), "W_h1": Mono.of(width=-HALF)})


def _relative_feature_change(d, seed: int, width: int, steps: int = 30) -> dict[str, float]:
    """RMS change of the hidden activations over ``steps`` Adam steps (eval mode, the same probe inputs), relative to
    their size at init, under the derivation ``d``."""
    from tensor_engine.parameterization import parameterize
    from tensor_engine.torch_model import GraphModel, Shape
    torch.manual_seed(seed)
    model = GraphModel(d.graph, d, parameterize(d, ADAM),
                       Shape({"in": 32, "hidden": 64, "out": 10}, {"width": width / 64}, {}))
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
    """Coordinate check along the width (CPU, 30 Adam steps, widths 64-256): with an SP-style init the pure order's
    learning rates leave the hidden layers lazy (the kernel regime `Derivation.lazy` reports); the default non-laziness
    desideratum raises them until the features move by a constant fraction. Each relative feature change follows its
    derivation's exponent (delta - forward) and rejects the other derivation's."""
    widths, names = (64, 128, 256), ("h0", "h1")
    derivations = {label: _sp_derivation(a) for label, a in (("pure", Assumptions(desiderata=())),
                                                              ("default", Assumptions()))}
    engine = {label: {n: float((d.delta[n] - d.forward[n]).get("width")) for n in names}
              for label, d in derivations.items()}
    measured = {}
    for label, d in derivations.items():
        runs = [[_relative_feature_change(d, seed, w) for w in widths] for seed in range(GATED_SEEDS)]
        (other,) = set(engine) - {label}
        for n in names:
            measured[label, n] = Mean.of([slope(widths, [r[n] for r in run]) for run in runs])
            assert measured[label, n].rejects(engine[other][n], at=engine[label][n]), (label, n, measured, engine)
    assert not misses(measured, {(label, n): engine[label][n] for label in engine for n in names})


# ----- the frontend traces dropout --------------------------------------------------------------------------------------
import torch.nn as nn
import torch.nn.functional as F

from tensor_engine.errors import DerivationError, FrontendError
from tensor_engine.frontend import trace
from tensor_engine.primitives.dropout import drop_path


class _Mlp(nn.Module):
    def __init__(self, width, p=0.1, train=True, functional=None):
        super().__init__()
        self.embed, self.up, self.down = nn.Embedding(32, width), nn.Linear(width, width, bias=False), nn.Linear(width, 32)
        self.drop, self.functional = nn.Dropout(p), functional
        self.train(train)

    def forward(self, idx):
        h = self.drop(F.gelu(self.up(self.embed(idx))))
        if self.functional is not None:
            h = F.dropout(h, self.functional, training=self.training)
        return self.down(h)


def _trace_mlp(**kwargs):
    return trace(lambda w: _Mlp(w, **kwargs), lambda m: (torch.randint(0, 32, (2, 8)),), (16, 32), {"idx": "BT"})


def _dropouts(t):
    return [(op.output.name, op.attrs["p"], op.attrs["per"]) for op in t.graph.ops if op.kind == "dropout"]


def test_nn_dropout_and_f_dropout_trace_as_dropout_ops():
    t = _trace_mlp(p=0.1, functional=0.25)
    assert _dropouts(t) == [("drop", 0.1, "coordinate"), ("dropout", 0.25, "coordinate")]
    d = derive_for(t.graph, ADAM)
    assert d.unresolved == [] and set(d.noise_ratio()) >= {"drop", "dropout"}        # traced graphs report noise


def test_dropout_in_eval_mode_or_at_rate_zero_is_the_identity():
    assert _dropouts(_trace_mlp(p=0.1, train=False)) == []
    assert _dropouts(_trace_mlp(p=0.0)) == []
    t = _trace_mlp(p=0.1, train=False, functional=0.0)          # F.dropout(training=False): also nothing
    assert _dropouts(t) == []


def test_a_rate_that_scales_with_width_gives_the_ratio_an_exponent():
    """p differs between the builds: the noise ratio sqrt(p / (1 - p)) follows as a power of the width."""
    def rate(width):
        ratio = (0.2 / 0.8) ** 0.5 * (width / 16) ** -0.5          # the ratio shrinks like width^-1/2
        return ratio ** 2 / (1 + ratio ** 2)

    t = trace(lambda w: _Mlp(w, p=rate(w)), lambda m: (torch.randint(0, 32, (2, 8)),), (16, 32), {"idx": "BT"})
    (op,) = [op for op in t.graph.ops if op.kind == "dropout"]
    assert op.attrs["factor"] == Mono.of(width=-HALF) and op.attrs["p"] == pytest.approx(0.2)


class _Stack(nn.Module):
    def __init__(self, width, depth, make):
        super().__init__()
        self.embed, self.out = nn.Embedding(32, width), nn.Linear(width, 32, bias=False)
        self.blocks = nn.ModuleList([_Branch(width, make()) for _ in range(depth)])

    def forward(self, idx):
        h = self.embed(idx)
        for block in self.blocks:
            h = block(h)
        return self.out(h)


class _Branch(nn.Module):
    def __init__(self, width, drop):
        super().__init__()
        self.ln, self.up, self.down, self.drop = nn.LayerNorm(width), nn.Linear(width, 2 * width, bias=False), \
            nn.Linear(2 * width, width, bias=False), drop

    def forward(self, x):
        return x + self.drop(self.down(F.gelu(self.up(self.ln(x)))))


class _EngineDropPath(nn.Module):
    def forward(self, x):
        return drop_path(x, 0.1, self.training)


def _trace_stack(make):
    return trace(lambda width, depth: _Stack(width, depth, make), lambda m: (torch.randint(0, 32, (2, 8)),), None,
                 {"idx": "BT"}, axes={"width": (16, 32), "depth": (1, 2)})


def _branch_dropout(t):
    (op,) = [op for op in t.graph.ops if op.kind == "dropout"]
    (res,) = [o for o in t.graph.ops if o.kind == "residual"]
    assert res.inputs[1] is op.output                         # the branch is dropped before it joins the stream
    return op


@pytest.mark.parametrize("name", ["engine", pytest.param("timm", marks=pytest.mark.corpus),
                                  pytest.param("torchvision", marks=pytest.mark.corpus),
                                  pytest.param("torchvision_class", marks=pytest.mark.corpus)])
def test_drop_path_traces_as_per_example_dropout_on_the_branch(name):
    """Stochastic depth: the engine's `drop_path`, timm's `DropPath` / `drop_path`, torchvision's
    `StochasticDepth` / `stochastic_depth` (mode "row"): a per-example mask on the residual branch, so the stream's
    noise ratio is the depth rule's (`test_stack_noise_ratio_exponents`)."""
    if name == "engine":
        make = _EngineDropPath
    elif name == "timm":
        make = lambda: importlib.import_module("timm.layers").DropPath(0.1)      # noqa: E731
    else:
        make = lambda: importlib.import_module("torchvision.ops").StochasticDepth(0.1, "row")      # noqa: E731
    t = _trace_stack(make)
    op = _branch_dropout(t)
    assert (op.attrs["p"], op.attrs["per"]) == (pytest.approx(0.1), "example")
    d = derive_for(t.graph, ADAM)
    assert d.unresolved == [] and d.noise_ratio()[op.output.name].get("depth") == 0


@pytest.mark.corpus
@pytest.mark.parametrize("library", ["timm", "torchvision"])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_the_executed_drop_path_draws_its_masks_as_the_libraries_do(library, dtype):
    """The graph check replays a module's stochastic depth from the same seed, so the executor draws the same masks."""
    x = torch.randn(64, 3, 5, dtype=dtype)
    torch.manual_seed(0)
    if library == "timm":
        expected = importlib.import_module("timm.layers").drop_path(x, 0.3, True)
    else:
        expected = importlib.import_module("torchvision.ops").stochastic_depth(x, 0.3, "row", True)
    torch.manual_seed(0)
    assert torch.equal(dropout_op(x, 0.3, per_example=True), expected)


@pytest.mark.corpus
def test_drop_path_that_is_not_per_example_inverted_dropout_is_refused():
    tv = importlib.import_module("torchvision.ops")
    with pytest.raises(FrontendError, match="mode 'batch'"):
        _trace_stack(lambda: tv.StochasticDepth(0.1, "batch"))
    timm = importlib.import_module("timm.layers")
    with pytest.raises(FrontendError, match="scale_by_keep"):
        _trace_stack(lambda: timm.DropPath(0.1, scale_by_keep=False))


def test_a_hand_written_mask_names_the_supported_dropouts():
    class Hand(nn.Module):
        def forward(self, x):
            shape = (x.shape[0],) + (1,) * (x.ndim - 1)
            return x * torch.rand(shape, dtype=x.dtype).floor()
    with pytest.raises(FrontendError, match="a dropout mask traces as nn.Dropout, F.dropout"):
        _trace_stack(Hand)


def test_traced_dropout_changes_no_coefficient_and_adds_only_its_premises():
    """As for a built graph (`test_dropout_changes_no_coefficient_and_adds_only_its_premises`): a traced dropout leaves
    every coefficient alone, its rules adding only the masks' premises their rows read."""
    with_ = _trace_mlp(p=0.2)
    without = _trace_mlp(p=0.0)
    a, b = (derive_for(t.graph, ADAM) for t in (with_, without))
    assert_only_mask_premises_added(a, parameterize(a, ADAM), parameterize(b, ADAM))


# ----- the mask on the attention probabilities: its sequence-length rule ----------------------------------------------------
# Row t of the attention output is sum_k m_k p_k v_k / q (m_k the keep mask of the probability p_k, independent over
# keys). Its mean over masks is the unmasked output sum_k p_k v_k (the signal); its fluctuation is a sum of independent
# terms, so its variance is rho^2 sum_k p_k^2 |v_k|^2 (rho^2 = (1 - q) / q, the mask's noise ratio squared). What scales is
# sum_k p_k^2 with K keys: K * K^-2 = 1/K for spread weights (every p_k ~ 1/K: the engine's SPREAD_ATTENTION) and ~ 1 for
# sharp ones (a few keys carry the weight). With values common to the keys (what training builds) the signal is |v|,
# so noise / signal = rho K^-1/2 (spread) or rho (sharp): the engine's noise exponent for the output, seq^-1/2 against a
# trained scale of 1, composed from `DROPOUT_NOISE` (relative size rho on p), the attend's incoherent sum over keys
# (sqrt K) and the weights' scale (1/K).

PROBS_DRAWS = 64
PROBS_SEEDS = 4     # independent sets of rows pooled by the noise check


def probs_noise(T: int, score_scale: float, p: float = 0.2, rows: int = 256, draws: int = PROBS_DRAWS, seed: int = 0):
    """(measured noise RMS, predicted rho sqrt(mean sum p^2), signal RMS, per-row noise variance minus its rho^2 sum p^2,
    per-row mean of the draws minus 1) of the output of dropout(softmax(s)) @ v for values common to the T keys
    (|v| = 1) and i.i.d. Gaussian scores of std ``score_scale``, rows of T keys each: the rows are independent."""
    gen = torch.Generator().manual_seed(seed)
    probs = torch.softmax(torch.randn(rows, T, generator=gen, dtype=torch.double) * score_scale, -1)
    v = torch.ones(T, dtype=torch.double)
    outs = []
    for _ in range(draws):
        keep = (torch.rand(probs.shape, generator=gen, dtype=torch.double) >= p).double() / (1 - p)
        outs.append((keep * probs) @ v)
    outs = torch.stack(outs)                                   # (draws, rows)
    variance = outs.var(0, unbiased=True)
    rho = (p / (1 - p)) ** 0.5
    exact = rho ** 2 * probs.pow(2).sum(-1)
    return (variance.mean().sqrt().item(), exact.mean().sqrt().item(), outs.mean(0).pow(2).mean().sqrt().item(),
            (variance - exact).numpy(), (outs.mean(0) - 1).numpy())


@pytest.mark.parametrize("score_scale", [0.5, 30.0], ids=["spread", "sharp"])
def test_attention_probability_noise_is_rho_sqrt_sum_of_squared_weights(score_scale):
    tests = 6       # noise and signal at each key count
    for T in (16, 64, 256):
        runs = [probs_noise(T, score_scale, seed=seed) for seed in range(PROBS_SEEDS)]
        noise, predicted, signal = (math.sqrt(np.mean([run[i] ** 2 for run in runs])) for i in range(3))
        variance_error, mean_error = (np.concatenate([run[i] for run in runs]) for i in (3, 4))
        # RMS of the rows' unbiased variances: half the relative band of their mean about the exact variance
        assert noise == pytest.approx(predicted, rel=bands.mean(variance_error, tests) / (2 * predicted ** 2))
        # (the mean of the draws) the mask's mean passes: sum_k p_k v_k = |v|; the RMS of the rows' means adds the
        # variance of a mean of PROBS_DRAWS draws, half of it on the RMS
        assert signal == pytest.approx(1 + predicted ** 2 / (2 * PROBS_DRAWS), abs=bands.mean(mean_error, tests))


def _probs_noise_slopes(score_scale: float, seed: int, lengths=(16, 64, 256, 1024)) -> tuple[float, float]:
    """(measured, predicted) slope of noise / signal vs the number of keys: the predicted one from rho sqrt(sum p^2)."""
    draws = [probs_noise(T, score_scale, seed=seed) for T in lengths]
    return tuple(slope(lengths, [d[i] / d[2] for d in draws]) for i in (0, 1))


def _formula_limit_slope(score_scale: float, seed: int, lengths=(4096, 16384, 65536)) -> float:
    """The slope of rho sqrt(mean sum p^2) at key counts where sum p^2's 1 / K terms are negligible: the formula's
    limit exponent (rho is a constant)."""
    ys = []
    for T in lengths:
        probs = torch.softmax(torch.randn(64, T, generator=torch.Generator().manual_seed(seed), dtype=torch.double)
                              * score_scale, -1)
        ys.append(probs.pow(2).sum(-1).mean().sqrt().item())
    return slope(lengths, ys)


def test_attention_probability_noise_ratio_scales_as_the_inverse_square_root_of_the_keys_when_spread():
    """The measured slope follows rho sqrt(sum p^2) for spread and sharp scores (paired per seed). Spread: that
    formula's limit exponent is the engine's noise ratio exponent along the sequence (its spread-attention reading).
    Sharp (O(1) keys carry the weight, no averaging): the engine's exponent is rejected."""
    from tensor_engine.model_zoo.models import dropout_attention
    engine = float(ratios(derive_for(dropout_attention(), ADAM), "seq")["attn"])
    pairs = {scale: [_probs_noise_slopes(scale, seed) for seed in range(SETS)] for scale in (0.5, 30.0)}
    for scale, slopes in pairs.items():
        assert Mean.of([m - f for m, f in slopes]).conforms(0), (scale, slopes)
    limit = Mean.of([_formula_limit_slope(0.5, seed) for seed in range(SETS)])
    assert limit.conforms(engine), (limit, engine)
    sharp, formula = (Mean.of(s) for s in zip(*pairs[30.0]))
    assert sharp.rejects(engine, at=formula.value), (sharp, engine, formula)


def test_engine_derives_the_attention_probability_rule_from_the_primitive_rules():
    """No rule of its own: DROPOUT_NOISE on the probabilities (relative size rho: noise = p's scale, seq^-1), the attend's
    independent sum over the keys (x seq^1/2) and the trained output scale 1: noise ratio seq^-1/2 at the attention
    output and everything downstream; a per-example mask on the probabilities too (its noise is the signal's)."""
    from tensor_engine.model_zoo.models import dropout_attention
    d = derive_for(dropout_attention(), ADAM)
    # dropped weights are no softmax rows (`Primitive.overlap_carry`): no overlap derived, the coherent read reported
    (issue,) = d.issues
    assert issue.startswith("attn: attend reads probs_drop and W_v across its growing count through 'tokens' only")
    assert d.noise["probs_drop"] == Mono.of(seq=-1) and d.noise["attn"] == Mono.of(seq=-HALF)
    got = ratios(d, "seq")
    assert got["probs_drop"] == 0 and got["attn"] == got["res"] == -HALF
    assert derive_for(dropout_attention(dropout=False), ADAM).noise == {}
    assert {"spread attention"} <= {s.name for s in d.stated}          # the assumption the rule rests on is reported


def test_attention_probability_noise_conformance_along_the_sequence():
    """Through the shipped path (derive_for -> parameterize -> GraphModel): the output's noise / signal vs the number of
    keys at init, where the engine's noise and forward exponents are both seq^-1/2 at independent positions (ratio 0).
    A listed miss (`tests/known_misses.py`) is a strict expected miss (`expected_miss`)."""
    from tensor_engine.model_zoo.models import dropout_attention
    g = dropout_attention(p=0.2)
    d = derive_for(g, ADAM)
    rules = parameterize(d, ADAM)
    base, lengths, runs = {"vocab": 32, "d_model": 64, "heads": 4, "head_dim": 16}, (16, 32, 64, 128), []
    for seed in range(GATED_SEEDS):
        run = []
        for T in lengths:
            torch.manual_seed(seed)
            model = GraphModel(g, d, rules, Shape(base, {"width": 1.0, "seq": T / 16}, {}))
            tokens = F.one_hot(torch.randint(0, 32, (16, T)), 32).float()
            run.append(measure_noise(model, {"tokens": tokens}, ["attn"], pairs=4)["attn"])
        runs.append(run)
    expected = float(d.noise["attn"].get("seq") - d.forward["attn"].get("seq"))
    missed = misses({"attn": fitted(lengths, runs)}, {"attn": expected})
    if "attn" in listed("dropout attention seq"):
        expected_miss(missed, "nearby positions' values are correlated (`tests/known_misses.py`)")
    assert not missed


@pytest.mark.parametrize("unit", [False, True])
def test_attention_probability_dropout_prediction_is_explicitly_unsupported(unit):
    from tensor_engine import UnitInit
    from tensor_engine.step_constants import step_constants
    from tensor_engine.model_zoo.models import dropout_attention

    graph = dropout_attention()
    d = derive_for(graph, ADAM)
    rules = parameterize(d, ADAM, UnitInit())
    shape = Shape({"vocab": 8, "d_model": 8, "heads": 2, "head_dim": 4}, {"width": 1, "seq": 1}, {})
    with pytest.raises(DerivationError, match="dropout on attention probabilities"):
        model = GraphModel(graph, d, rules, shape, unit=unit, seq_len=4)
        step_constants(model, ADAM, seq_len=4, betas=DEFAULT_BETAS)


@pytest.mark.parametrize("graph, assumptions", [
    (dropout_mlp(), Assumptions()), (dropout_stack(1, per="example"), Assumptions()),
    (dropout_mlp(dropout=False), Assumptions(propagation=Propagation(default=None)))],
    ids=("coordinate noise", "example noise", "declared unbuilt"))
def test_a_read_through_an_init_weight_of_an_unbuilt_change_states_its_independence(graph, assumptions):
    """W's init on a change nothing built through W^T (`rules.propagation_gain`, share None: a noise channel's, or a
    declared one) reads `linear_init_forward`'s CLT gain, resting on the change's independence of W."""
    assert UNBUILT_CHANGE_INDEPENDENCE in derive_for(graph, ADAM, assumptions).stated


def test_a_derivation_with_every_change_built_does_not_state_unbuilt_independence():
    """The premise is stated only where such a read runs: without dropout every change is built (the derived shares)."""
    assert UNBUILT_CHANGE_INDEPENDENCE not in derive_for(dropout_mlp(dropout=False), ADAM).stated
