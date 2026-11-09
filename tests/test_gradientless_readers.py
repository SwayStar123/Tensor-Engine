"""Every public reader of a derivation on graphs where some parameters get no loss gradient (`onset.gradientless`):
such a parameter keeps a frozen `ParamResult` (its init, no step, no gradient), so each reader runs and returns what it
returns on the same graph with those parameters frozen explicitly, under every optimizer (one stepping the cut
parameters by SGD and the rest by Adam included)."""
import json
from fractions import Fraction

import pytest
import torch
import torch.nn as nn

from tensor_engine import (ADAM, MUON, SGD, Assignment, DerivationError, Exposure, Graph, Mono, MultiplierFree,
                           TrainingScale, codegen, damping, derive_for, export_rules, lint, parameterize, validate)
from tensor_engine.bounds import bounds
from tensor_engine.claims.coefficient_certificates import certify_derivation
from tensor_engine.formats import BF16
from tensor_engine.frontend import trace
from tensor_engine.model_zoo.models import readout_into_stack
from tensor_engine.precision.accumulation import accumulation_errors
from tensor_engine.torch_bridge import param_groups
from tensor_engine.torch_model import GraphModel, Shape
from tensor_engine.tp.compare import compare

from tests.test_frozen import detached_branch, hourglass_with_cut


def _dense(g: Graph, d, name: str = "W_e"):
    return g.linear(g.input("x", g.dim("in"), encoding="dense"), d, name)


def detached_weight(g: Graph):
    """W_d's use is detached: its input W_e still gets the gradient through it."""
    d = g.dim("d", width=1)
    y = g.linear(_dense(g, d), d, "W_d")
    y.producer.attrs["parameter_detached"] = True
    g.loss(g.linear(g.act(y, "relu", name="act"), g.dim("out"), "W_out"))
    return ("W_d",)


def detached_bias(g: Graph):
    d = g.dim("d", width=1)
    y = g.bias(_dense(g, d), "b_cut", zero_init=False)
    y.producer.attrs["parameter_detached"] = True
    g.loss(g.linear(g.act(y, "relu", name="act"), g.dim("out"), "W_out"))
    return ("b_cut",)


def one_hot_bias(g: Graph):
    """A random bias nothing reads, on a one-hot embedding."""
    d = g.dim("d", width=1)
    h = g.linear(g.input("tok", g.dim("vocab")), d, "W_emb")
    g.bias(h, "b_dead", zero_init=False)
    g.loss(g.linear(g.act(h, "tanh", name="act"), g.dim("out"), "W_out"))
    return ("b_dead",)


def per_copy_bias(g: Graph):
    """A random per-copy bias nothing reads, on an expand's copies."""
    n, d = g.dim("n"), g.dim("d", width=1)
    copies = g.expand(_dense(g, d), (n, d), "copies", new=(0,))
    g.bias(copies, "dead", dims=(n, d), zero_init=False)
    g.loss(g.linear(g.feature_reduce(g.act(copies, "tanh", name="act"), n, d, "mean", "mean", (2,), False),
                    g.dim("out"), "W_out"))
    return ("dead",)


def pooled(g: Graph):
    """A pool with a random positional bias behind a stop_gradient."""
    d = g.dim("d", width=1)
    x = g.input("x", g.dim("in"), encoding="dense")
    p = g.pool(g.linear(x, d, "W_v"), g.linear(x, d, "W_z"), g.dim("block"), "pooled", zero_init=False)
    g.loss(g.linear(g.stop_gradient(p, "sg"), g.dim("out"), "W_out"))
    return ("W_v", "W_z", "pooled_bias")


def detached_normalised_residual(g: Graph):
    """A whole normalised residual (its step size `step` included) behind a stop_gradient."""
    d, f = g.dim("d_model", width=1), g.dim("d_ff", width=1)
    h = g.stream(g.norm(_dense(g, d), "en", gain=False), "stream", depth=Mono.of(depth=1))
    b = g.norm(g.linear(g.act(g.linear(h, f, "W_a"), "relu", name="act"), d, "W_b"), "bn", gain=False, eps=1e-6)
    r = g.stop_gradient(g.residual(h, b, "res", normalized="step"), "sg")
    g.loss(g.linear(r, g.dim("out"), "W_out"))
    return ("W_e", "W_a", "W_b", "step")


def detached_shared_exposures(g: Graph):
    """A weight shared by a dense use and a routed one (different data exposures), both behind a stop_gradient."""
    width = g.dim("width", width=1)
    x = g.input("x", g.dim("in"), encoding="dense")
    dense = g.stop_gradient(g.linear(x, width, "W"), "sg")
    routed = g.linear(x, width, "W_routed", shared="W")
    routed.producer.attrs.update(support_over=g.dim("experts", experts=1), support=Mono(),
                                 exposure_scale=Mono.of(experts=-1), exposure_constant=Fraction(1, 2))
    both = g.add(dense, g.stop_gradient(routed, "sg_routed"), "both")
    g.loss(g.linear(both, g.dim("out"), "W_out"))
    return ("W",)


def readout_stack_with_unused(frozen: bool) -> Graph:
    """`readout_into_stack` (its stream read at its start's change unless a trained step grows with the gradient) plus
    a weight nothing reads."""
    g = readout_into_stack(final_norm=True)
    g.linear(g.tensors["x"], g.dims["a"], "W_unused")
    if frozen:
        g.freeze("W_unused")
    return g


def built(build, frozen: bool) -> tuple[Graph, tuple[str, ...]]:
    g = Graph()
    cut = build(g)
    if frozen:
        g.freeze(*cut)
    return g, cut


CASES = {
    "detached_weight": lambda frozen: built(detached_weight, frozen),
    "detached_bias": lambda frozen: built(detached_bias, frozen),
    "one_hot_bias": lambda frozen: built(one_hot_bias, frozen),
    "per_copy_bias": lambda frozen: built(per_copy_bias, frozen),
    "normalised_branch": lambda frozen: (detached_branch("norm_step", ("W_a", "W_b") if frozen else ()),
                                           ("W_a", "W_b")),
    "detached_normalised_residual": lambda frozen: built(detached_normalised_residual, frozen),
    "hourglass_cut": lambda frozen: (hourglass_with_cut(frozen), ("W_cut",)),
    "pooled": lambda frozen: built(pooled, frozen),
    "detached_shared_exposures": lambda frozen: built(detached_shared_exposures, frozen),
    "readout_stack_unused": lambda frozen: (readout_stack_with_unused(frozen), ("W_unused",)),
}


OPTIMIZERS = ("sgd", "adam", "muon", "sgd_cut")


def optimizer(name: str, cut: tuple[str, ...]):
    """The named optimizer; "sgd_cut": the cut parameters stepped by SGD, the rest by Adam."""
    if name == "sgd_cut":
        return Assignment([(lambda p, _: p.name in cut, SGD, None), (lambda p, _: True, ADAM, None)], "sgd_cut")
    return {"sgd": SGD, "adam": ADAM, "muon": MUON}[name]


# the init-scale evaluation of `readout_into_stack`'s stream read at its start's change (Adam-like steps elsewhere)
UNSETTLED = ("residual stream gradients change by {'mid': max(1, L^-1 inner^(-1/2) outer^(1/2))} per sweep (twice in a "
             "row): stopped unconverged at {'mid': max(L^-3 inner^-3 outer^2, inner^(-3/2) outer^(1/2), inner^-1)}")
# readers that refuse a graph outside their reach, frozen or not: (case, reader) -> (under which optimizers, refusal)
REFUSED = {("detached_weight", "tp"): (OPTIMIZERS, "NotImplementedError: detached use of grown parameter 'W_d'"),
           ("detached_normalised_residual", "certificates"):
               (OPTIMIZERS, "ValueError: the engine's solution is infeasible for its own LP (unbounded)"),
           ("readout_stack_unused", "damping"): (("adam", "muon", "sgd_cut"), "Unsettled: an evaluation did not "
                                                 "settle; no reading is taken off it: " + UNSETTLED),
           ("readout_stack_unused", "tp"): (("adam", "muon", "sgd_cut"), "InvalidState: invalid training state: "
                                            + UNSETTLED)}


def _refusal(read):
    """``read()``, or the message of its refusal."""
    try:
        return read()
    except (ValueError, NotImplementedError, DerivationError) as refused:
        return f"{type(refused).__name__}: {refused}"


def _readings(g: Graph, cut: tuple[str, ...], opt) -> dict:
    """Every public reader's output on ``g`` (its derivation's parameters, by value) under ``opt``."""
    d = derive_for(g, opt)          # runs the capture-law propagation
    rules = parameterize(d, opt)
    sizes = {name: 2 if name == "block" else 8 for name in g.dims}
    ratios = dict.fromkeys(g.scaling_axes, 1.0)
    depths = {op.output.name: 2 for op in g.ops if op.kind == "stream"}
    torch.manual_seed(0)
    model = GraphModel(g, d, rules, Shape(sizes, ratios, depths))
    inputs = {t.name: torch.randn(4, 2, *(sizes[x.name] for x in t.dims), generator=torch.Generator().manual_seed(0))
              for t in g.tensors.values() if t.encoding == "dense"}

    def certificates():
        _, targets, certificate = certify_derivation(lambda: derive_for(g, opt), opt, MultiplierFree())
        return [(t.target, t.certified, t.reason) for t in targets], certificate.coefs

    def tp():
        return [str(row) for row in compare(g, d, rules, opt, sizes, torch.zeros(4, 2, dtype=torch.long),
                                            torch.ones(4, 2, dtype=torch.long), virtual=64, sample=256,
                                            inputs=inputs or None, base_depth=depths, ratios={"depth": 1.0})]

    def damped():
        found = damping(d, opt)
        return found.retained, found.training, found.steps, found.change

    def groups():
        return [{key: value for key, value in group.items() if key != "params"} for group in param_groups(
            model.params, rules, ratios, 1e-3, 1e-8, base_betas=(0.9, 0.99), optimizer=opt, graph=g,
            engine_name=lambda key: key.rsplit("__", 1)[0])]

    def conformance():
        checks = validate.conformance(g, opt, min(g.scaling_axes), base=sizes, base_depth=depths, seeds=1,
                                      batch=2, seq=2)
        return [repr(check) for check in checks]        # by repr: one seed's standard error is nan

    def schedules():
        return parameterize(d, opt, training=TrainingScale.weak_force())
    return {
        "params": {name: (r.sigma, r.mu, r.grad, r.grad_init) for name, r in d.params.items()},
        "assumptions": d.assumptions,
        "cut": {name: (d.params[name].sigma == d.scales[name].sigma, d.params[name].mu, d.params[name].grad,
                       rules[name].init_std == d.scales[name].sigma, rules[name].lr) for name in cut},
        "rules": rules,
        "schedules": _refusal(schedules),
        "init": {key: p.detach().flatten().tolist() for key, p in model.params.items()},
        "groups": _refusal(groups),
        "bounds": [bounds(d, d, axis, first) for axis in sorted(g.scaling_axes) for first in (True, False)],
        "accumulation": accumulation_errors(d, BF16, "nearest"),
        "damping": _refusal(damped),
        "certificates": _refusal(certificates),
        "tp": _refusal(tp),
        "conformance": _refusal(conformance),
        "lint": lint(g, opt, derivation=d),
        "export": json.dumps(export_rules(d, rules, optimizer=opt, base_sizes=dict.fromkeys(g.scaling_axes, 32)),
                             sort_keys=True),
    }


@pytest.mark.parametrize("name", OPTIMIZERS)
@pytest.mark.parametrize("case", CASES)
def test_every_reader_sees_a_gradientless_parameter_as_frozen(case, name):
    graph, cut = CASES[case](False)
    opt = optimizer(name, cut)
    found, frozen = _readings(graph, cut, opt), _readings(*CASES[case](True), opt)
    assert set(found["params"]) == set(graph.params)
    assert found["cut"] == dict.fromkeys(cut, (True, None, None, True, None))
    assert found == frozen
    assert {reader: why for reader, why in found.items() if isinstance(why, str) and reader != "export"} == {
        reader: why for (refused, reader), (under, why) in REFUSED.items() if refused == case and name in under}


def test_a_gradientless_parameters_optimizer_selects_no_assumption():
    """SGD on a parameter no gradient reaches takes no step, so it does not stop the stream being read at its start's
    change: the derivation is Adam's on the rest."""
    graph, cut = CASES["readout_stack_unused"](False)
    d, adam = derive_for(graph, optimizer("sgd_cut", cut)), derive_for(readout_into_stack(final_norm=True), ADAM)
    assert d.assumptions.grown_starts == adam.assumptions.grown_starts == ("mid",)
    assert {name: r.mu for name, r in d.params.items() if name not in cut} == {
        name: r.mu for name, r in adam.params.items()}


def test_a_gradientless_shared_weights_uses_read_no_exposure():
    """A shared weight with differently exposed uses, none reached by a gradient, takes no step: its rule reads no
    data exposure, under batch and duration scaling too."""
    graph, _ = CASES["detached_shared_exposures"](False)
    d = derive_for(graph, ADAM)
    for training in (None, TrainingScale.weak_force()):
        rule = parameterize(d, ADAM, training=training)["W"]
        assert (rule.lr, rule.exposure) == (None, Exposure())


# user-path readers that refuse the module, detached or frozen: optimizer -> {reader: refusal}
MODULE_REFUSED = {"muon": {"generated": "ValueError: codegen supports only plain per-group lr/eps/weight_decay "
                                        "optimizers, but ['fc1.weight', 'fc2.weight'] are updated by an engine "
                                        "transform or sphere: use EngineOptimizer"}}


class SideBranch(nn.Module):
    """An MLP plus a linear side branch whose output is detached: no gradient reaches ``side`` (no biases: one fuses
    with its weight's matmul, which module conformance cannot observe)."""

    def __init__(self, width: int, frozen: bool = False):
        super().__init__()
        self.fc1, self.fc2 = nn.Linear(8, width, bias=False), nn.Linear(width, 4, bias=False)
        self.side = nn.Linear(8, 4, bias=False)
        self.side.requires_grad_(not frozen)

    def forward(self, x):
        return self.fc2(torch.relu(self.fc1(x))) + self.side(x).detach()


def _module_readings(frozen: bool, opt) -> dict:
    """The user path's readers of a traced module: its rules, the generated init and groups, the traced module's own
    init and groups, and module conformance."""
    build = lambda width: SideBranch(width, frozen)
    example = lambda model: (torch.randn(2, 8),)
    traced = trace(build, example, (16, 32), {"x": "BF"})
    d = derive_for(traced.graph, opt)
    rules = parameterize(d, opt)
    torch.manual_seed(0)
    model = build(32)

    def generated():
        found = codegen.generate(traced, model, rules, {"width": 32}, 1e-3, 1e-8, base_betas=(0.9, 0.99),
                                 numeric_scales=d.numeric_scales)
        return found.init, found.groups

    def initialised():
        traced.init_(model, rules, {"width": 32})
        return {name: p.detach().flatten().tolist() for name, p in model.named_parameters()}

    def conformance():
        checks = validate.module_conformance(build, example, traced, d, rules, opt, seeds=1)
        return {axis: [repr(check) for check in found] for axis, found in checks.items()}
    return {
        "rules": rules,
        "generated": _refusal(generated),
        "init": initialised(),
        "groups": [{key: value for key, value in group.items() if key != "params"} for group in
                   traced.param_groups(model, rules, {"width": 32}, 1e-3, 1e-8, base_betas=(0.9, 0.99))],
        "conformance": _refusal(conformance),
    }


@pytest.mark.parametrize("name", OPTIMIZERS)
def test_the_user_path_sees_a_detached_module_as_frozen(name):
    """A torch module whose side branch is detached reads, on every user-path reader, as the same module with that
    branch's parameters set requires_grad=False."""
    opt = optimizer(name, ("side.weight",))
    found = _module_readings(False, opt)
    assert found["rules"]["side.weight"].lr is None
    assert [group["name"] for group in found["groups"]] == ["fc1.weight", "fc2.weight"]
    assert found == _module_readings(True, opt)
    assert {reader: why for reader, why in found.items() if isinstance(why, str)} == MODULE_REFUSED.get(name, {})
