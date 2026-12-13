"""Codegen (`tensor_engine.codegen`): the generated standalone file reproduces `Traced.init_`, `Traced.set_multipliers`
and `Traced.param_groups` exactly, without importing the engine."""
import copy
import inspect
import subprocess
import sys
import itertools
import json
import re
from dataclasses import replace
import pytest
import torch
import torch.nn.functional as F
from torch import nn

from tensor_engine.objectives import CROSS_ENTROPY
from tensor_engine import (ADAM, ADEMAMIX, MARS, Envelope, derive_for, export_rules, load_rules, parameterize,
                           provenance)
from tensor_engine.assumptions import MAXIMALITY_UNCHECKED, Checked, Verdict
from tensor_engine.calculus import Assignment, LION, MUON, SGD, Sphere
from tests.beta_domains import domain_betas
from tensor_engine.errors import DerivationError
from tensor_engine.exponents import Var
from tensor_engine.geometry import HYPERP
from tensor_engine.parameterization import MultiplierFree, UnitInit, coefficient_premises, factor_branches
from tensor_engine.codegen import generate
from tensor_engine.torch_optim import EngineOptimizer
from tensor_engine.errors import FrontendError, OpenBranchConstants, UnsupportedMeasurementError
from tensor_engine.init_law import plan_stated, stated
from tensor_engine.frontend import _MULTIPLIERS, multiplier, original_parameter_name, trace
from tensor_engine.solve import QUALIFYING_KINDS

pytestmark = pytest.mark.usefixtures("isolated_markers")

from tensor_engine.model_zoo.torch_models import GPT, MLP
from tests.cached import cache
from tests.test_frontend import GroupedCNN

TOKENS = lambda m: (torch.randint(0, 64, (2, 16)),)  # noqa: E731


def test_zero_override_keeps_the_same_init_in_readings_and_executed_setup(monkeypatch):
    from tensor_engine import derive
    from tensor_engine.graph import CALLABLE_DECLARATIONS
    from tensor_engine.linting import lint
    from tensor_engine.objectives import Objective
    from tensor_engine.primitives.base import declared_base, sign_symmetric_draw
    from tensor_engine.torch_model import GraphModel, Shape, param_groups
    from tensor_engine.validate import at_measurement
    from tests.test_copy_sum import COPY_BASE, _span_prefix

    class Readout(nn.Module):
        def __init__(self, width, zero=False):
            super().__init__()
            self.readout = nn.Linear(width, 2, bias=False)
            if zero:
                nn.init.zeros_(self.readout.weight)

        def forward(self, x):
            return self.readout(x)

    def example(model):
        return (torch.ones(2, model.readout.in_features),)

    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(0)
        traced = trace(Readout, example, (8, 16), {"x": "BF"}, objective=CROSS_ENTROPY)
        declared = trace(lambda w: Readout(w, zero=True), example, (8, 16), {"x": "BF"}, objective=CROSS_ENTROPY)
    # Refresh must not rewrite a caller's declarations, including on graphs with a span-cap cache.
    spanned = _span_prefix(True)
    uncapped = spanned.declarations()
    first_span = derive_for(spanned, ADAM)
    assert first_span.graph.tensors["W"].producer.attrs["span_rank"]
    assert first_span.graph.tensors["U"] is spanned.tensors["U"]
    assert first_span.graph.params == spanned.params
    assert first_span.graph.init_use(spanned.params["W"]) is first_span.graph.tensors["W"].producer
    changed = spanned.with_zero_init(("W",))
    assert changed.params["W"] is not spanned.params["W"] and changed.params["W"].zero_init
    assert changed.tensors["W"].producer.param is changed.params["W"]
    assert changed.tensors["U"] is spanned.tensors["U"] and changed.dims["d"] is spanned.dims["d"]
    assert changed.params["W_out"] is spanned.params["W_out"]
    assert changed.loss_inputs[0].producer.inputs[0].producer.inputs[0] is changed.tensors["W"]
    derive_for(spanned, SGD)
    derive(spanned)
    assert spanned.declarations() == uncapped
    span_shape = Shape({**COPY_BASE, "r": 4}, {"width": 1.0}, {})
    GraphModel(spanned, first_span, parameterize(first_span, ADAM), span_shape)
    lint(spanned, ADAM, derivation=first_span)

    original = traced.graph.declarations()
    first = derive_for(traced.graph, ADAM)
    first_rules = parameterize(first, ADAM)
    derive_for(traced.graph, SGD)
    derive(traced.graph)
    assert traced.graph.declarations() == original
    GraphModel(traced.graph, first, first_rules, Shape(traced.base_sizes, {"width": 1.0}, {}))
    lint(traced, ADAM, derivation=first)
    generate(traced, Readout(8), first_rules, {"width": 8}, 0.01, 1e-8, derivation=first,
             reference=traced.bases, base_betas=(0.9, 0.99), premises=coefficient_premises(first), optimizer=ADAM)

    class Annotation:
        pass

    cyclic = copy.deepcopy(traced.graph)
    annotation = Annotation()
    annotation.original = annotation
    cyclic.ops[0].attrs["annotation"] = annotation
    cyclic.ops[0].attrs["recursive"] = recursive = {"list": []}
    recursive["list"].append(recursive)
    recursive["list"].append(recursive["list"])
    assert cyclic.declarations() == copy.deepcopy(cyclic).declarations()

    optimizer = Assignment([(lambda p, _: p.zero_init, SGD, None), (lambda *_: True, ADAM, None)],
                           "SGD for zero starts")
    name = "readout.weight"
    drawn = parameterize(derive_for(traced.graph, optimizer), optimizer)
    d = derive_for(traced.graph, optimizer, init={name: "zero"})
    zero = derive_for(declared.graph, optimizer)
    rules = parameterize(d, optimizer)
    assert rules == parameterize(zero, optimizer)
    assert CALLABLE_DECLARATIONS not in d.stated
    assert not traced.graph.params[name].zero_init
    assert parameterize(derive_for(traced.graph, optimizer), optimizer) == drawn
    for result in (d, zero):
        y = result.graph.loss_inputs[0]
        assert not sign_symmetric_draw(y.producer)
        base = declared_base(y, result.graph)
        assert base is None or base.value == 0

    scale = {"width": 8}
    kwargs = dict(reference=traced.bases, base_betas=(0.9, 0.99), optimizer=optimizer)
    engine = traced.engine_model(scale, rules, d)
    with pytest.raises(ValueError, match="disagree on zero init"):
        GraphModel(copy.deepcopy(traced.graph), d, rules, engine.shape)
    with pytest.raises(ValueError, match="rules disagree on zero init"):
        GraphModel(d.source, d, drawn, engine.shape)
    x = torch.ones(2, 1, 8, dtype=torch.float64)
    (actual,), _ = engine(None, inputs={traced.graph.ops[0].inputs[0].name: x})
    assert torch.count_nonzero(actual) == 0

    model = Readout(8)
    (group,) = traced.param_groups(model, rules, scale, 0.01, stock=True, **kwargs)
    assert group["stock"] == rules[name].stock == "SGD"
    generated = generate(traced, model, rules, scale, 0.01, derivation=d, init_law="uniform",
                         premises=coefficient_premises(d), **kwargs)
    assert generated.stock == group["stock"]
    assert generated.stated[:1] == stated("uniform", d.source)
    assert generated.stated[:1] != stated("uniform", traced.graph)[:1]
    generated.load()["init_"](model)
    assert torch.equal(model(x.squeeze(1).to(model.readout.weight.dtype)), actual.squeeze(1).to(model.readout.weight.dtype))
    with monkeypatch.context() as edited:
        edited.setattr(d.source.params[name], "pretrained", True)
        with pytest.raises(ValueError, match="declarations have changed"):
            generate(traced, model, rules, scale, 0.01, derivation=d, premises=coefficient_premises(d), **kwargs)
        with pytest.raises(ValueError, match="declarations have changed"):
            lint(traced, optimizer, derivation=d)

    base = engine.shape.base
    batch_one, batch_four = (at_measurement(traced.graph, base, {}, batch=b, seq=1) for b in (1, 4))
    by_uses = Assignment([(lambda _, geometry: geometry.base_uses == 4, SGD, None),
                          (lambda *_: True, ADAM, None)], "SGD for four base uses")
    measured = derive_for(batch_four, by_uses)
    measured_rules = parameterize(measured, by_uses)
    assert measured_rules[name].stock == "SGD"
    measured_model = GraphModel(batch_four, measured, measured_rules, engine.shape)
    group_options = dict(optimizer=by_uses, stock=True, base_betas=(0.9, 0.99))
    assert param_groups(measured_model, 0.01, **group_options)[0]["stock"] == "SGD"
    with pytest.raises(ValueError, match="another graph"):
        GraphModel(batch_one, measured, measured_rules, engine.shape)
    with monkeypatch.context() as edited:
        edited.setitem(measured.graph.base_uses, name, batch_one.base_uses[name])
        with pytest.raises(ValueError, match="declarations have changed"):
            param_groups(measured_model, 0.01, **group_options)
    batch_four.base_uses[name] = batch_one.base_uses[name]
    with pytest.raises(ValueError, match="declarations have changed"):
        GraphModel(batch_four, measured, measured_rules, engine.shape)
    with pytest.raises(ValueError, match="declarations have changed"):
        param_groups(measured_model, 0.01, **group_options)

    full = copy.deepcopy(traced.graph)
    x_name = full.ops[0].inputs[0].name
    dead = full.linear(full.tensors[x_name], full.loss_inputs[0].dims, "dead")
    with_dead = derive_for(full, optimizer, init={name: "zero"})
    dead_rules = parameterize(with_dead, optimizer)
    assert sign_symmetric_draw(dead.producer) and dead.name in with_dead.unreached
    with pytest.raises(ValueError, match="no derived init for unreached"):
        GraphModel(with_dead.source, with_dead, dead_rules, engine.shape)
    live = GraphModel(with_dead.graph, with_dead, dead_rules, engine.shape).double()
    _, recording = live(None, record=True, inputs={x_name: x})
    assert dead.name not in recording and "dead__0" not in live.params

    class Cotangent:
        def __call__(self, y, targets):
            return torch.ones_like(y)

        def __reduce__(self):
            raise TypeError("this objective callable cannot be serialized")

    law = Cotangent()
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(0)
        opaque_trace = trace(Readout, example, (8, 16), {"x": "BF"}, objective=Objective(law, "sum", "mean", "mean"))
    opaque = derive_for(opaque_trace.graph, optimizer, init={name: "zero"})
    (loss,) = opaque.source.loss_inputs
    assert opaque.source.objectives[loss].law is law
    assert CALLABLE_DECLARATIONS in opaque.stated
    opaque_rules = parameterize(opaque, optimizer)
    premises = coefficient_premises(opaque)
    assert CALLABLE_DECLARATIONS in opaque_rules[name].assumes
    opaque_model = GraphModel(opaque.graph, opaque, opaque_rules, engine.shape)
    assert CALLABLE_DECLARATIONS in opaque_model.stated
    opaque_code = generate(opaque_trace, Readout(8), opaque_rules, scale, 0.01,
                           derivation=opaque, premises=premises, **kwargs)
    assert CALLABLE_DECLARATIONS in opaque_code.stated
    assert opaque_code.load()["DECLARATION_PREMISES"] == {CALLABLE_DECLARATIONS.name: CALLABLE_DECLARATIONS.statement}
    finding, = (f for f in lint(opaque_trace, optimizer, derivation=opaque) if f.kind == "premise")
    assert CALLABLE_DECLARATIONS in finding.assumes
    objective = opaque.source.objectives[loss]
    opaque.source.objectives[loss] = replace(objective)
    opaque.require_graph(opaque.source)
    for edited in (replace(objective, law=Cotangent()), replace(objective, batch="sum")):
        opaque.source.objectives[loss] = edited
        with pytest.raises(ValueError, match="declarations have changed"):
            opaque.require_graph(opaque.source)


class MarkerGPT(GPT):
    def forward(self, idx):
        return multiplier(super().forward(idx), "logits")


def _states_after(init, model, seed):
    torch.manual_seed(seed)
    init(model)
    return {k: v.clone() for k, v in model.state_dict().items()}


def _check(traced, build, rules, width, base_lr, base_eps, depths=None, factors=None, base_weight_decay=None,
           init_law="gaussian", *, premises, derivation=None):
    model = build()
    depths = depths or {}
    code = generate(traced, model, rules, {"width": width, **depths}, base_lr, base_eps, factors=factors,
                    branches=derivation and factor_branches(derivation), derivation=derivation,
                    base_weight_decay=base_weight_decay, premises=premises,
                    init_law=init_law, base_betas=(0.9, 0.99), reference=traced.bases)
    law = stated(init_law, traced.graph) + plan_stated(code.init)
    assert code.stated[:len(law)] == law        # then the rules' (`Traced.init_`, below)
    imports = [line for line in code.source().splitlines() if line.startswith(("import ", "from "))]
    assert imports == ["import torch"]
    generated = code.load()
    if derivation is not None:
        traced.set_multipliers(derivation.factors, {"width": width, **depths}, factor_branches(derivation))
    traced.apply_multipliers(model, rules, {"width": width, **depths}, factors,
                             branches=derivation and factor_branches(derivation), derivation=derivation)

    # init: the same tensors, bit for bit (same RNG calls in the same order)
    told = []
    engine = _states_after(lambda m: told.extend(traced.init_(m, rules, {"width": width, **depths}, init_law)),
                           model, 0)
    factored = tuple(s for s in dict.fromkeys(s for name in (*code.multipliers, *code.factors) for s in premises[name])
                     if s not in told)
    assert code.stated == tuple(told) + factored        # what init_ returns, then the rendered factors' premises
    generated["set_multipliers"]({})        # the markers' values, which the generated init_ requires written
    ours = _states_after(generated["init_"], model, 0)
    assert engine.keys() == ours.keys()
    for k in engine:
        assert torch.equal(engine[k], ours[k]), k

    # param groups: the same groups, same order, same parameters, same scalars
    expected = traced.param_groups(model, rules, {"width": width, **depths}, base_lr, base_eps,
                                   base_weight_decay=base_weight_decay, base_betas=(0.9, 0.99),
                                   reference=traced.bases, stock=True)
    got = generated["param_groups"](model)
    assert [g["name"] for g in got] == [g["name"] for g in expected]
    for e, g in zip(expected, got):
        assert g["params"][0] is e["params"][0]
        for key in e:
            if key != "params":
                assert g[key] == e[key], (e["name"], key)
        if base_weight_decay is not None:
            wd = rules[traced.engine_name(g["name"])].weight_decay
            expected = 0.0 if wd is None else base_weight_decay * wd.value(
                traced.ratios({"width": width, **depths})
            )
            assert g["weight_decay"] == expected
    torch.optim.AdamW(got)          # usable as is

    # multipliers: the values Traced.set_multipliers would set
    if traced.multiplier_names:
        _MULTIPLIERS.clear()
        traced.set_multipliers(factors, {"width": width, **depths}, factor_branches(derivation))
        engine_values = dict(_MULTIPLIERS)
        _MULTIPLIERS.clear()
        generated["set_multipliers"]()
        assert dict(_MULTIPLIERS) == engine_values
        store = {}
        generated["set_multipliers"](store)
        assert store == engine_values
        _MULTIPLIERS.clear()
    return code


@cache
def _mlp_trace():
    return trace(MLP, lambda m: (torch.randn(4, 32),), widths=(32, 64), layouts={"x": "BF"})


@cache
def _mlp_setup(optimizer=ADAM):
    traced = _mlp_trace()
    d = derive_for(traced.graph, optimizer)
    return traced, d, parameterize(d, optimizer)


def test_readme_mlp():
    traced, d, rules = _mlp_setup()
    code = _check(traced, lambda: MLP(1024), rules, 1024, base_lr=3e-3, base_eps=1e-8,
                  premises=coefficient_premises(d))
    assert code.load()["QUALIFIED_BY"] == {}       # jointly checked: no premise
    kinds = {s.name for s in traced.init_(MLP(1024), rules, {"width": 1024})} | {s.name for s in code.stated}
    assert not kinds & set(QUALIFYING_KINDS)


def test_unchecked_joint_optimality_qualifies_the_generated_coefficients(monkeypatch):
    """Any `Derivation.joint_optimality_unchecked` note's parameters keep their premises in the generated file, next
    to the coefficients they qualify."""
    import tensor_engine.solve as solver
    original = solver._held_stated

    def noted(graph, d):
        d.joint_optimality_unchecked.append(Verdict(Checked.KEPT, None, "every sigma / mu / alpha over (width): "
                                                                        "injected"))
        return original(graph, d)

    monkeypatch.setattr(solver, "_held_stated", noted)
    traced = trace(MLP, lambda m: (torch.randn(4, 32),), widths=(32, 64), layouts={"x": "BF"})
    d = derive_for(traced.graph, ADAM)
    rules = parameterize(d, ADAM)
    code = _check(traced, lambda: MLP(1024), rules, 1024, base_lr=3e-3, base_eps=1e-8,
                  premises=coefficient_premises(d))
    kept = code.load()["QUALIFIED_BY"]
    assert sorted(kept) == sorted(name for name, _ in MLP(1024).named_parameters())
    assert all(len(premises) == 1 and premises[0].startswith("per-axis product kept (at ") and "injected" in premises[0]
               for premises in kept.values())
    assert f"premises qualifying its coefficients above\n# ({MAXIMALITY_UNCHECKED})" in code.source()
    # and what a user calling init_ (or reading Generated.stated) is told the coefficients rest on
    premises = [s for s in traced.init_(MLP(1024), rules, {"width": 1024}) if s.name in QUALIFYING_KINDS]
    assert len(premises) == len(set(premises)) == len(rules)      # one per parameter, each once
    assert set(premises) == {s for r in rules.values() for s in r.qualified_by}
    assert all("injected" in s.line for s in premises)
    assert [s for s in code.stated if s.name in QUALIFYING_KINDS] == premises


@cache
def _tied_gpt_setup():
    traced = trace(lambda w: GPT(w, tied=True), TOKENS, (32, 64), {"idx": "BT"}, free={"lm_head": ("width",)})
    d = derive_for(traced.graph, ADAM)
    return traced, d, parameterize(d, ADAM)


@pytest.mark.parametrize("init_law", ["gaussian", "uniform", "orthogonal"])
def test_small_gpt_with_tied_head_multiplier(init_law):
    traced, d, rules = _tied_gpt_setup()
    code = _check(traced, lambda: GPT(256, tied=True), rules, 256, base_lr=1e-2, base_eps=1e-8,
                  factors=d.factors, derivation=d, init_law=init_law, premises=coefficient_premises(d))
    assert code.factors == {"lm_head": d.factors["lm_head"].value(traced.ratios({"width": 256}))} == {"lm_head": 32 / 256}
    model, idx = GPT(256, tied=True), torch.randint(0, 64, (2, 16))
    plain = model(idx)
    handles = code.load()["apply_multipliers"](model)
    assert torch.allclose(model(idx), plain * 32 / 256)
    for h in handles:
        h.remove()


@pytest.mark.parametrize("frontend", ["sdpa", "mha"])
@pytest.mark.parametrize("mask_dtype", [torch.bool, torch.float32])
def test_generated_setup_sliding_attention_changed_extent_values_and_gradients(frontend, mask_dtype):
    def mask_value(allowed, true_means_visible):
        if mask_dtype == torch.bool:
            return allowed if true_means_visible else ~allowed
        return torch.zeros_like(allowed, dtype=mask_dtype).masked_fill(~allowed, float("-inf"))

    class SDPA(nn.Module):
        def __init__(self, width, query, key, window):
            super().__init__()
            self.width, self.query, self.key = width, query, key
            self.q_proj = nn.Linear(width, width)
            self.k_proj = nn.Linear(width, width)
            self.v_proj = nn.Linear(width, width)
            q = torch.arange(query)[:, None]
            k = torch.arange(key)[None, :]
            self.register_buffer("mask", mask_value((k <= q) & (q - k < window), True))

        def forward(self, query, memory):
            return F.scaled_dot_product_attention(self.q_proj(query), self.k_proj(memory), self.v_proj(memory),
                                                  attn_mask=self.mask)

    class MHA(nn.Module):
        def __init__(self, width, query, key, window):
            super().__init__()
            self.width, self.query, self.key = width, query, key
            self.attn = nn.MultiheadAttention(width, 2, batch_first=True)
            q = torch.arange(query)[:, None]
            k = torch.arange(key)[None, :]
            self.register_buffer("mask", mask_value((k <= q) & (q - k < window), False))

        def forward(self, query, memory):
            return self.attn(query, memory, memory, attn_mask=self.mask, need_weights=False)[0]

    model_type = SDPA if frontend == "sdpa" else MHA
    build = lambda width, length, window: model_type(width, 3 * length, 4 * length, window)  # noqa: E731
    example = lambda width, query, key: (torch.randn(2, query, width), torch.randn(2, key, width))  # noqa: E731
    traced = trace(build, lambda m: example(m.width, m.query, m.key), widths=None,
                   axes={"width": (8, 16), "length": (4, 8), "window": (2, 4)},   # window < queries at every build
                   layouts={"query": "BTF", "memory": "BTF"}, objective=CROSS_ENTROPY)
    d = derive_for(traced.graph, ADAM)
    rules = parameterize(d, ADAM)
    target = {"width": 16, "length": 8, "window": 4}
    eager = build(**target)
    generated = build(**target)
    torch.manual_seed(123)
    traced.apply_multipliers(eager, rules, target)
    traced.init_(eager, rules, target)
    torch.manual_seed(123)
    runtime = generate(traced, generated, rules, target, 1e-3, 1e-8,
                       premises=coefficient_premises(d), base_betas=(0.9, 0.99),
                       reference=traced.bases).load()
    runtime["apply_multipliers"](generated)
    runtime["init_"](generated)

    eager_inputs = tuple(value.requires_grad_() for value in example(16, 24, 32))
    generated_inputs = tuple(value.detach().clone().requires_grad_() for value in eager_inputs)
    eager_output = eager(*eager_inputs)
    generated_output = generated(*generated_inputs)
    torch.testing.assert_close(generated_output, eager_output)
    eager_grads = torch.autograd.grad(eager_output.square().sum(), eager_inputs + tuple(eager.parameters()))
    generated_grads = torch.autograd.grad(generated_output.square().sum(),
                                          generated_inputs + tuple(generated.parameters()))
    for actual, expected in zip(generated_grads, eager_grads):
        torch.testing.assert_close(actual, expected)


def test_marker_multiplier_uses_public_frontend_setter():
    traced = trace(lambda w: MarkerGPT(w, tied=True), TOKENS, (32, 64), {"idx": "BT"})
    d = derive_for(traced.graph, ADAM)
    rules = parameterize(d, ADAM)
    code = _check(traced, lambda: MarkerGPT(128, tied=True), rules, 128, 1e-2, 1e-8,
                  factors=d.factors, derivation=d, premises=coefficient_premises(d))
    assert code.multipliers["logits"] == d.factors["logits"].value(traced.ratios({"width": 128}))


@pytest.mark.parametrize(
    "build,example,layouts,width,seq_len",
    [(MLP, lambda m: (torch.randn(3, 32),), {"x": "BF"}, 128, 1),
     (lambda w: GPT(w, n_layer=1), TOKENS, {"idx": "BT"}, 64, 16)],
)
@pytest.mark.parametrize("gauge", [MultiplierFree(), UnitInit()], ids=lambda g: g.name)
def test_gauges_have_the_same_forward_and_first_update_in_frontend_and_codegen(build, example, layouts, width,
                                                                               seq_len, gauge):
    """Gauge multipliers are executable, including all parameter uses, rather than merely reported in Rule (a unit
    gauge's with its base gains and op constants)."""
    traced = trace(build, example, (32, 64), layouts)
    derivation = derive_for(traced.graph, ADAM)
    rules = parameterize(derivation, ADAM, gauge=gauge)
    unit = {"derivation": derivation, "seq_len": seq_len} if gauge.unit else {}
    inputs = example(build(width))

    def prepared(generated):
        model = build(width)
        torch.manual_seed(123)
        if generated:
            runtime = generate(traced, model, rules, {"width": width}, 2e-3, 1e-8,
                               premises=coefficient_premises(derivation), base_betas=(0.9, 0.99), **unit,
                               reference=traced.bases).load()
            runtime["apply_multipliers"](model)
            runtime["init_"](model)
            groups = runtime["param_groups"](model)
        else:
            traced.apply_multipliers(model, rules, {"width": width}, **unit)
            traced.init_(model, rules, {"width": width})
            groups = traced.param_groups(model, rules, {"width": width}, 2e-3, 1e-8, base_betas=(0.9, 0.99),
                                         reference=traced.bases, stock=True)
        return model, torch.optim.Adam(groups)

    models = [prepared(False), prepared(True)]
    before = [model(*inputs) for model, _ in models]
    assert torch.equal(before[1], before[0])
    for model, optimizer in models:
        optimizer.zero_grad()
        model(*inputs).square().mean().backward()
        optimizer.step()
    after = [model(*inputs) for model, _ in models]
    assert torch.equal(after[1], after[0]) and not torch.equal(after[0], before[0])


def test_small_gpt_with_depth_and_weight_decay():
    traced = trace(lambda width, depth: GPT(width, n_layer=depth), TOKENS, None, {"idx": "BT"},
                   axes={"width": (32, 64), "depth": (1, 2)})
    d = derive_for(traced.graph, ADAM)
    _check(traced, lambda: GPT(128, n_layer=3), parameterize(d, ADAM), 128, base_lr=1e-2, base_eps=1e-8,
           depths={"depth": 3}, base_weight_decay=0.1, premises=coefficient_premises(d))


def test_generated_file_runs_without_the_engine(tmp_path):
    traced, d, rules = _mlp_setup()
    code = generate(traced, MLP(128), rules, {"width": 128}, base_lr=3e-3, base_eps=1e-8,
                    premises=coefficient_premises(d), base_betas=(0.9, 0.99), reference=traced.bases)
    path = code.write(tmp_path / "rules_mlp.py")
    # the engine is made unimportable (None in sys.modules raises ImportError), so any engine import fails
    script = (f"import sys; sys.path.insert(0, {str(tmp_path)!r}); sys.modules['tensor_engine'] = None\n"
              "import torch, rules_mlp\n"
              "model = torch.nn.Sequential(torch.nn.Linear(32, 128), torch.nn.ReLU(), torch.nn.Linear(128, 128))\n"
              "rules_mlp.set_multipliers()          # a marker-free model sets nothing and needs no engine\n"
              "rules_mlp.set_multipliers({})\n"
              "print(len(rules_mlp.GROUPS))")
    out = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, cwd=tmp_path)
    assert out.returncode == 0, out.stderr
    assert out.stdout.split() == [str(len(code.groups))]
    assert path.read_text(encoding="utf-8") == code.source()


def test_plain_optimizers_are_accepted():
    """An update a torch.optim class executes is emitted with that class (`Rule.stock`)."""
    for optimizer, stock in ((ADAM, "AdamW"), (SGD, "SGD")):
        traced, d, rules = _mlp_setup(optimizer)
        code = generate(traced, MLP(128), rules, {"width": 128}, 3e-3, 1e-8,
                        premises=coefficient_premises(d), base_betas=(0.9, 0.99), reference=traced.bases)
        assert code.groups and code.stock == stock and all(group["stock"] == stock for group in code.groups)
        assert type(code.load()["optimizer"](MLP(128))) is getattr(torch.optim, stock)


def test_generated_groups_render_the_given_base_betas():
    """The betas of every generated group are the caller's base betas scaled by the rules, not a built-in pair."""
    traced, d, rules = _mlp_setup()
    scale = {"width": 128}
    default = generate(traced, MLP(128), rules, scale, 3e-3, 1e-8,
                       premises=coefficient_premises(d), base_betas=(0.9, 0.99),
                       reference=traced.bases)
    other = generate(traced, MLP(128), rules, scale, 3e-3, 1e-8,
                     premises=coefficient_premises(d), base_betas=(0.8, 0.7), reference=traced.bases)
    assert [g["betas"] for g in other.groups] == [
        g["betas"] for g in traced.param_groups(MLP(128), rules, scale, 3e-3, 1e-8, base_betas=(0.8, 0.7),
                                                reference=traced.bases, stock=True)]
    assert [g["betas"] for g in other.groups] != [g["betas"] for g in default.groups]


def test_stock_groups_refuse_betas_outside_the_rules_update_domain():
    """A stock group checks its rendered betas against the claims its class's transform reads."""
    traced, _, rules = _mlp_setup()
    with pytest.raises(DerivationError, match="adam_direction_bound"):
        traced.param_groups(MLP(128), rules, {"width": 128}, 3e-3, 1e-8, base_betas=(0.9, 0.5),
                            reference=traced.bases, stock=True)


def test_generated_groups_state_no_decay_and_require_eps():
    """Without ``base_weight_decay`` the generated groups say weight_decay 0 (AdamW's own default would be 0.01); an
    Adam rule's eps has no optimizer default to fall back on."""
    traced, d, rules = _mlp_setup()
    code = generate(traced, MLP(128), rules, {"width": 128}, 3e-3, 1e-8,
                    premises=coefficient_premises(d), base_betas=(0.9, 0.99), reference=traced.bases)
    assert code.groups and all(group["weight_decay"] == 0.0 for group in code.groups)
    model = MLP(128)
    adamw = torch.optim.AdamW(code.load()["param_groups"](model))
    assert all(group["weight_decay"] == 0.0 for group in adamw.param_groups)
    with pytest.raises(ValueError, match="rule scales eps.*pass base_eps"):
        generate(traced, MLP(128), rules, {"width": 128}, 3e-3,
                 premises=coefficient_premises(d), base_betas=(0.9, 0.99), reference=traced.bases)


@pytest.mark.parametrize("optimizer", [MUON, Sphere(ADAM), Sphere(MUON, edge=ADAM, exclude_input=True), HYPERP,
                                       ADEMAMIX, MARS, LION], ids=lambda o: o.name)
def test_codegen_refuses_what_it_cannot_express(optimizer):
    """Rules of a sphere, a matrix transform, an entrywise transform with settings of its own (AdEMAMix's slow EMA,
    MARS's correction: `Transform.plain_step`) or one torch has no class for (Lion) are refused (`Rule.stock`), not
    emitted as AdamW-style groups."""
    traced = _mlp_trace()
    d = derive_for(traced.graph, optimizer)
    rules = parameterize(d, optimizer)
    betas = domain_betas(ADEMAMIX.transform) if optimizer is ADEMAMIX else (0.9, 0.99)
    with pytest.raises(UnsupportedMeasurementError, match="no torch.optim class executes"):
        generate(traced, MLP(128), rules, {"width": 128}, 3e-3, 1e-8,
                 premises=coefficient_premises(d), base_betas=betas, reference=traced.bases)


@pytest.mark.parametrize("generated", [False, True])
def test_init_and_groups_refuse_before_apply_multipliers_and_apply_runs_only_once(generated):
    traced = trace(MLP, lambda m: (torch.randn(2, 32),), (32, 64), {"x": "BF"})
    d = derive_for(traced.graph, ADAM)
    rules = parameterize(d, ADAM, gauge=UnitInit())
    for order in itertools.permutations(("init", "groups", "apply")):
        model = MLP(128)
        runtime = generate(traced, model, rules, {"width": 128}, 1e-3, 1e-8,
                           premises=coefficient_premises(d), base_betas=(0.9, 0.99), derivation=d, seq_len=1,
                           reference=traced.bases).load() if generated else None
        operations = ({"init": lambda: runtime["init_"](model),
                       "groups": lambda: runtime["param_groups"](model),
                       "apply": lambda: runtime["apply_multipliers"](model)} if generated else
                      {"init": lambda: traced.init_(model, rules, {"width": 128}),
                       "groups": lambda: traced.param_groups(model, rules, {"width": 128}, 1e-3, 1e-8,
                                                             base_betas=(0.9, 0.99), reference=traced.bases,
                                                             stock=True),
                       "apply": lambda: traced.apply_multipliers(model, rules, {"width": 128}, derivation=d,
                                                                 seq_len=1)})
        if order[0] != "apply":     # both refuse a model whose multipliers are not applied
            with pytest.raises(ValueError, match="call apply_multipliers first"):
                operations[order[0]]()
            continue
        for operation in order:
            operations[operation]()
        with pytest.raises(ValueError, match="apply multipliers only once"):
            operations["apply"]()


class FrozenHidden(torch.nn.Module):
    def __init__(self, width):
        super().__init__()
        self.a = torch.nn.Linear(8, width)
        self.b = torch.nn.Linear(width, width)
        self.c = torch.nn.Linear(width, 8)
        self.b.weight.requires_grad_(False)
        self.b.bias.requires_grad_(False)

    def forward(self, x):
        return self.c(torch.relu(self.b(torch.relu(self.a(x)))))


@pytest.mark.parametrize("generated", [False, True])
def test_pretrained_checkpoint_rejects_a_nonunit_multiplier(generated):
    traced = trace(FrozenHidden, lambda m: (torch.randn(2, 8),), (16, 32), {"x": "BF"}, pretrained=True)
    d = derive_for(traced.graph, ADAM)
    rules = parameterize(d, ADAM, gauge=UnitInit())
    model = FrozenHidden(64)
    with pytest.raises(FrontendError, match="pretrained checkpoint parameters require a unit multiplier"):
        if generated:
            generate(traced, model, rules, {"width": 64}, 1e-3, 1e-8,
                     premises=coefficient_premises(d), base_betas=(0.9, 0.99), derivation=d,
                     seq_len=1, reference=traced.bases)
        else:
            traced.apply_multipliers(model, rules, {"width": 64}, derivation=d, seq_len=1)


class FrozenZeroBias(torch.nn.Module):
    def __init__(self, width):
        super().__init__()
        self.a = torch.nn.Linear(8, width)
        self.b = torch.nn.Linear(width, 8)
        torch.nn.init.zeros_(self.a.bias)
        self.a.bias.requires_grad_(False)

    def forward(self, x):
        return self.b(torch.relu(self.a(x)))


def test_frozen_zero_bias_left_out_of_the_graph_gets_no_generated_multiplier():
    traced = trace(FrozenZeroBias, lambda m: (torch.randn(2, 8),), (16, 32), {"x": "BF"})
    assert "a.bias" not in traced.graph.params
    derivation = derive_for(traced.graph, ADAM)
    rules = parameterize(derivation, ADAM, gauge=UnitInit())
    code = generate(traced, FrozenZeroBias(64), rules, {"width": 64}, 1e-3, 1e-8,
                    premises=coefficient_premises(derivation),
                    base_betas=(0.9, 0.99), derivation=derivation, seq_len=1,
                    reference=traced.bases)
    expected = traced.parameter_multipliers(FrozenZeroBias(64), rules, traced.ratios({"width": 64}), derivation, 1)
    assert expected and "a.bias" not in expected and code.parameter_multipliers == expected


class TiedHidden(torch.nn.Module):
    def __init__(self, width):
        super().__init__()
        self.a = torch.nn.Linear(width, width, bias=False)
        self.b = torch.nn.Linear(width, width, bias=False)
        self.b.weight = self.a.weight

    def forward(self, x):
        return self.b(torch.relu(self.a(x)))


def test_tied_parameter_uses_share_one_original_and_one_multiplier_each():
    traced = trace(TiedHidden, lambda m: (torch.randn(2, m.a.in_features),), (32, 64), {"x": "BF"},
                   objective=CROSS_ENTROPY)
    d = derive_for(traced.graph, ADAM)
    rules = parameterize(d, ADAM, gauge=UnitInit())
    model = TiedHidden(128)
    expected = traced.parameter_multipliers(model, rules, traced.ratios({"width": 128}), d, 1)
    traced.apply_multipliers(model, rules, {"width": 128}, derivation=d, seq_len=1)
    embedding = model.a.parametrizations.weight
    head = model.b.parametrizations.weight
    assert len(embedding) == len(head) == 1
    assert embedding.original is head.original
    # each use its own: b's carries the relu's unit constant, which a's use does not read
    assert (embedding[0].value, head[0].value) == (expected["a.weight"], expected["b.weight"])
    assert embedding[0].value != head[0].value


def test_codegen_accepts_an_already_parametrized_model_and_uses_original_names():
    traced = trace(MLP, lambda m: (torch.randn(2, 32),), (32, 64), {"x": "BF"})
    d = derive_for(traced.graph, ADAM)
    rules = parameterize(d, ADAM, gauge=UnitInit())
    model = MLP(128)
    traced.apply_multipliers(model, rules, {"width": 128}, derivation=d, seq_len=1)
    generated = generate(traced, model, rules, {"width": 128}, 1e-3, 1e-8,
                         premises=coefficient_premises(d), base_betas=(0.9, 0.99), derivation=d,
                         seq_len=1, reference=traced.bases)
    names = {name for name, *_ in generated.init} | {g["name"] for g in generated.groups}
    assert names and all("parametrizations" not in name for name in names)
    runtime = generated.load()
    runtime["param_groups"](model)
    runtime["init_"](model)
    expected = {original_parameter_name(name): parameter for name, parameter in model.named_parameters()}
    assert runtime["parameters"](model) == expected


class MappedGain(torch.nn.Module):
    def __init__(self, width, init=1.0):
        super().__init__()
        self.fc = torch.nn.Linear(8, width)
        self.head = torch.nn.Linear(width, 4)
        self.g = torch.nn.Parameter(torch.full((width,), float(init)))

    def forward(self, x):
        return self.head(torch.relu(self.fc(x)) * torch.exp(self.g))


def mapped_setup():
    traced = trace(MappedGain, lambda m: (torch.ones(2, 8),), (16, 32), {"x": "BF"})
    derivation = derive_for(traced.graph, ADAM)
    return traced, derivation, parameterize(derivation, ADAM)


@pytest.mark.parametrize("generated, bad_kind", [(False, "constant_map"), (False, "pretrained"),
                                              (True, "already_registered")])
def test_bad_late_parameter_leaves_setup_atomic(generated, bad_kind):
    from dataclasses import replace
    from tensor_engine import Mono

    class LateGain(MappedGain):
        def __init__(self, width):
            super().__init__(width)
            gain = self.g
            del self.g
            self.gain = torch.nn.Module()
            self.gain.register_parameter("g", gain)

        def forward(self, x):
            return self.head(torch.relu(self.fc(x)) * torch.exp(self.gain.g))

    traced = trace(LateGain, lambda m: (torch.ones(2, 8),), (16, 32), {"x": "BF"})
    d = derive_for(traced.graph, ADAM)
    rules = parameterize(d, ADAM)
    if bad_kind == "pretrained":
        traced.graph.params["gain.g"] = replace(traced.graph.params["gain.g"], pretrained=True)
    rules["fc.weight"] = replace(rules["fc.weight"], multiplier=Mono.of(width=-1))
    if not generated:
        rules["gain.g"] = replace(rules["gain.g"], multiplier=Mono.of(width=-1))
    model = LateGain(64)
    assert list(dict(model.named_parameters()))[-1] == "gain.g"
    assert rules["fc.weight"].multiplier.value(traced.ratios({"width": 64})) != 1
    if generated:
        runtime = generate(traced, model, rules, {"width": 64}, 1e-3, 1e-8,
                           premises=coefficient_premises(d), base_betas=(0.9, 0.99), reference=traced.bases).load()
        runtime["PARAMETER_MULTIPLIERS"]["gain.g"] = 2.0
        torch.nn.utils.parametrize.register_parametrization(model.gain, "g", torch.nn.Identity())
        before = dict(model.named_parameters())
        with pytest.raises(ValueError, match="already registered"):
            runtime["apply_multipliers"](model)
        assert dict(model.named_parameters()).keys() == before.keys()
        assert all(not torch.nn.utils.parametrize.is_parametrized(m)
                   for m in model.modules() if m is not model.gain)
    else:
        with pytest.raises(FrontendError, match="unit multiplier"):
            traced.apply_multipliers(model, rules, {"width": 64})
        assert all(not torch.nn.utils.parametrize.is_parametrized(m) for m in model.modules())


@pytest.mark.parametrize("generated", [False, True])
def test_unknown_factor_leaves_setup_atomic(generated):
    from tensor_engine import Mono

    traced, derivation, rules = mapped_setup()
    model = MappedGain(64)
    if generated:
        runtime = generate(traced, model, rules, {"width": 64}, 1e-3, 1e-8,
                           premises=coefficient_premises(derivation), base_betas=(0.9, 0.99),
                           reference=traced.bases).load()
        runtime["FACTORS"]["missing"] = 2.0
        apply = lambda: runtime["apply_multipliers"](model)
    else:
        apply = lambda: traced.apply_multipliers(model, rules, {"width": 64}, factors={"missing": Mono()})
    with pytest.raises((ValueError, KeyError), match="missing"):
        apply()
    assert all(not torch.nn.utils.parametrize.is_parametrized(m) for m in model.modules())


def test_constant_map_assumption_and_initialization_survive_randomized_model():
    traced, derivation, rules = mapped_setup()
    assert "regular map of a constant parameter" in [s.name for s in derivation.stated]
    model = MappedGain(64)
    with torch.no_grad():
        model.g.normal_()
    assert ("g", "const", 1.0) in traced.init_plan(model, rules, {"width": 64})
    code = generate(traced, model, rules, {"width": 64}, 1e-3, 1e-8, premises=coefficient_premises(derivation),
                    base_betas=(0.9, 0.99), reference=traced.bases)
    assert ("g", "const", 1.0) in code.init
    code.load()["init_"](model)
    assert torch.equal(model.g, torch.ones_like(model.g))


@pytest.mark.parametrize("init,message", [("width", "constant initial value changes with a scaling axis"),
                                         (float("nan"), "non-finite initial values"),
                                         (float("inf"), "non-finite initial values")])
def test_invalid_mapped_initialization_is_rejected(init, message):
    with pytest.raises(FrontendError, match=message):
        trace(lambda width: MappedGain(width, 1.0 / width if init == "width" else init), lambda m: (torch.ones(2, 8),),
              (16, 32), {"x": "BF"})


def test_random_mapped_initialization_is_a_bounded_parameter_map():
    """exp of a randomly initialised gain (O(1) entries, exp and exp' finite and nonzero at each) is represented by the
    parameter under the stated bounded-map assumption, its init held at O(1) like a constant one's."""
    def build(width):
        model = MappedGain(width)
        with torch.no_grad():
            model.g.normal_()
        return model

    traced = trace(build, lambda m: (torch.ones(2, 8),), (16, 32), {"x": "BF"})
    assert traced.graph.fixed_inits == {"g"}
    assert [s.name for s in traced.graph.stated if "regular map" in s.name] == ["regular map of a bounded parameter",
                                                                                "regular map in training"]


class CosGain(MappedGain):
    def forward(self, x):
        return self.head(torch.relu(self.fc(x)) * torch.cos(self.g))


def test_a_map_with_a_zero_derivative_at_a_traced_entry_is_refused():
    """cos at entries 1, 0, 8: cos'(0) = 0 exactly (a forward difference reads it as nonzero), so the map is not a
    regular reparameterisation of the parameter there; at entries 1, 2, 8 it is."""
    def build(entries):
        def make(width):
            model = CosGain(width)
            with torch.no_grad():
                model.g.copy_(torch.tensor(entries).repeat(width)[:width])
            return model
        return trace(make, lambda m: (torch.ones(2, 8),), (16, 32), {"x": "BF"})
    with pytest.raises(FrontendError, match="requires finite, nonzero f and f' at its initial values"):
        build([1.0, 0.0, 8.0])
    assert "regular map in training" in [s.name for s in build([1.0, 2.0, 8.0]).graph.stated]


class SigmoidGain(MappedGain):
    def forward(self, x):
        return self.head(torch.relu(self.fc(x)) * torch.sigmoid(self.g))


def test_a_map_whose_executed_derivative_vanishes_is_refused():
    """A float32 sigmoid at entries 1, 17, 2: its executed derivative at 17 is exactly 0 (float64's is 4e-8), so the
    map is refused; at entries 1, 2, 8 it is not."""
    def build(entries):
        def make(width):
            model = SigmoidGain(width)
            with torch.no_grad():
                model.g.copy_(torch.tensor(entries).repeat(width)[:width])
            return model
        return trace(make, lambda m: (torch.ones(2, 8),), (16, 32), {"x": "BF"})
    with pytest.raises(FrontendError, match=re.escape("nonzero f and f' at its initial values (in torch.float32)")):
        build([1.0, 17.0, 2.0])
    assert "regular map in training" in [s.name for s in build([1.0, 2.0, 8.0]).graph.stated]


class SmallExpGain(MappedGain):
    def forward(self, x):
        return self.head(torch.relu(self.fc(x)) * (1e-4 * torch.exp(self.g)))


def test_a_small_scale_map_is_regular_relative_to_its_value():
    """f = 1e-4 exp(w): f' = f, bounded away from zero relative to |f| (an absolute floor would refuse it)."""
    def make(width):
        model = SmallExpGain(width)
        with torch.no_grad():
            model.g.copy_(torch.tensor([1.0, 2.0, 8.0]).repeat(width)[:width])
        return model
    traced = trace(make, lambda m: (torch.ones(2, 8),), (16, 32), {"x": "BF"})
    assert traced.graph.fixed_inits == {"g"}


class _DeadMarker(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.fc = nn.Linear(8, width, bias=False)
        self.out = nn.Linear(width, 3, bias=False)
        self.aux = nn.Linear(8, width, bias=False)

    def forward(self, x):
        multiplier(self.aux(x), "dead_marker")
        return multiplier(self.out(self.fc(x)), "live_marker")


class _Kinds(nn.Module):
    """One coefficient owner of each kind: stepped (out.weight), frozen (fc.weight), not stepped (gate.weight: its one
    use is detached), a marker's factor (live_marker) and a free module on a tied weight (lm_head reads wte.weight)."""
    def __init__(self, width):
        super().__init__()
        self.wte = nn.Embedding(64, width)
        self.fc, self.gate, self.out = (nn.Linear(width, width, bias=False) for _ in range(3))
        self.lm_head = nn.Linear(width, 64, bias=False)
        self.fc.requires_grad_(False)
        self.lm_head.weight = self.wte.weight

    def forward(self, idx):
        h = self.wte(idx)
        return self.lm_head(h + multiplier(self.out(torch.relu(self.fc(h))), "live_marker") + self.gate(h).detach())


_KIND_OWNERS = {"stepped": ("out.weight",), "frozen": ("fc.weight",), "unstepped": ("gate.weight",),
                "factor": ("live_marker",), "tied module": ("lm_head", "wte.weight")}
_HELD = "a crossed fan's init, held (injected)"
# (origin, kind) -> (the injected verdict's kind, its rule (None: every rule, else owned as `solve._rule_owners`
# derives), its reason, the owners it qualifies); a factor has no init, so no held init names one
_PREMISE_CASES = {
    **{("individual note", kind): (Checked.KEPT, Var(rule, owners[0]), f"{rule}[{owners[0]}]: injected", owners)
       for kind, owners in _KIND_OWNERS.items() for rule in ["alpha" if kind in ("factor", "tied module") else "sigma"]},
    **{("group note", kind): (Checked.KEPT, None, "every sigma / mu / alpha over (width): injected",
                              sum(_KIND_OWNERS.values(), ())) for kind in _KIND_OWNERS},
    **{("held init", kind): (Checked.HELD, Var("sigma", owners[-1]), f"sigma[{owners[-1]}]: {_HELD}", owners[-1:])
       for kind, owners in _KIND_OWNERS.items() if kind != "factor"},
}


@pytest.mark.parametrize("origin,kind", _PREMISE_CASES, ids=[" / ".join(case) for case in _PREMISE_CASES])
def test_every_premise_reaches_every_coefficient_s_consumers(monkeypatch, origin, kind):
    """A premise on a coefficient (`coefficient_premises`), whatever its origin, reaches its owner's `Rule`, the JSON
    (exported and loaded), QUALIFIED_BY and `Generated.stated`; no other owner gets it."""
    import tensor_engine.solve as solver
    checked, rule, reason, owners = _PREMISE_CASES[origin, kind]
    original = solver._held_stated

    def noted(graph, d):
        d.joint_optimality_unchecked.append(
            Verdict(checked, None if rule is None else solver._rule_owners(d.graph, rule), reason))
        return original(graph, d)

    monkeypatch.setattr(solver, "_held_stated", noted)
    traced = trace(_Kinds, lambda m: (torch.randint(0, 64, (2, 8)),), (32, 64), {"idx": "BT"},
                   free={"lm_head": ("width",)})
    d = derive_for(traced.graph, ADAM)
    rules, premises = parameterize(d, ADAM), coefficient_premises(d)
    assert {name: rules[name].status.value for name in rules} == {
        "wte.weight": "stepped", "out.weight": "stepped", "fc.weight": "frozen", "gate.weight": "unstepped"}
    assert set(d.factors) == {"live_marker", "lm_head"} and set(premises) == set(rules) | set(d.factors)
    injected = {name: [s for s in kept if "injected" in s.line] for name, kept in premises.items()}
    assert {name for name, kept in injected.items() if kept} == set(owners)
    data = json.loads(json.dumps(export_rules(d, rules, optimizer=ADAM, base_sizes=traced.bases)))
    loaded = load_rules(data)
    assert loaded.rules == rules and loaded.premises == premises and loaded.factors == d.factors
    code = generate(traced, _Kinds(64), rules, {"width": 64}, 1e-3, 1e-8, factors=d.factors, branches=factor_branches(d), derivation=d,
                    premises=premises, base_betas=(0.9, 0.99), reference=traced.bases)
    kept = code.load()["QUALIFIED_BY"]
    for name in premises:           # every owner, those the note qualifies and the others
        noted = name in owners
        stored = data["parameters"][name] if name in rules else data["factors"][name]
        assert any("injected" in " ".join(item["reasons"]) for item in stored["premises"]) == noted, name
        assert any("injected" in premise for premise in kept.get(name, ())) == noted, name
        if name in rules:
            assert any("injected" in s.line for s in rules[name].qualified_by) == noted, name
            entries = stored["entries"]
            assert (entries["init_std"]["status"] == entries["multiplier"]["status"] == "qualified") == noted
    noted = {injected[owner][0] for owner in owners}
    assert {s for s in code.stated if "injected" in s.line} == noted
    assert all(premise in rules[owner].assumes for owner in owners if owner in rules for premise in injected[owner])
    # init_ renders the parameters' coefficients only (a factor is applied by `apply_multipliers`)
    model = _Kinds(64)
    traced.set_multipliers(d.factors, {"width": 64}, factor_branches(d))
    traced.apply_multipliers(model, rules, {"width": 64}, d.factors, branches=factor_branches(d))
    told = traced.init_(model, rules, {"width": 64})
    assert {s for s in told if "injected" in s.line} == {injected[owner][0] for owner in owners if owner in rules}
    with pytest.raises(ValueError, match=r"have no premises"):
        generate(traced, _Kinds(64), rules, {"width": 64}, 1e-3, 1e-8, factors=d.factors, branches=factor_branches(d), derivation=d,
                 premises={name: kept for name, kept in premises.items() if name not in owners},
                 base_betas=(0.9, 0.99), reference=traced.bases)


class _TwoHeads(nn.Module):
    """Two heads reading a marked hidden state, the side one through a stop-gradient."""
    def __init__(self, width):
        super().__init__()
        self.w_in = nn.Linear(8, width, bias=False)
        self.w_h, self.main = nn.Linear(width, width, bias=False), nn.Linear(width, 3, bias=False)
        self.side = nn.Linear(width, 3, bias=False)

    def forward(self, x):
        h = multiplier(torch.relu(self.w_h(torch.relu(self.w_in(x)))), "mid")
        return self.main(h) + self.side(h.detach())


def test_a_pinned_built_share_qualifies_the_rules_upstream_of_its_use(monkeypatch):
    """The main head's built-part evaluation outgrowing the scale cap (forced): its share is pinned at the bound and
    stated a premise of the coefficients resting on it, its weight's and those of every parameter and multiplier
    upstream of its input, in the rules, the JSON and the generated file; the side head's are not qualified."""
    traced = trace(_TwoHeads, lambda m: (torch.randn(4, 8),), widths=(32, 64), layouts={"x": "BF"})
    use = next(op.output.name for op in traced.graph.ops if op.param is not None and op.param.name == "main.weight")
    real = provenance.built_parts
    monkeypatch.setattr(provenance, "built_parts", lambda d: [
        replace(p, built=p.change, capped="forced") if p.use == use and p.change is not None else p for p in real(d)])
    d = derive_for(traced.graph, ADAM)
    assert d.issues == [] and d.capped_shares == {use: "forced"}
    pin = provenance.capped_share(d.graph, use, "forced")
    assert pin in d.joint_optimality_unchecked
    owners = {"w_in.weight", "w_h.weight", "main.weight", "mid"}
    assert set(pin.owners) == owners and set(d.factors) == {"mid"}
    rules, premises = parameterize(d, ADAM), coefficient_premises(d)
    assert {name for name, kept in premises.items() if any(pin.reason in s.line for s in kept)} == owners
    data = json.loads(json.dumps(export_rules(d, rules, optimizer=ADAM, base_sizes=traced.bases)))
    assert {name: data["parameters"][name]["entries"]["lr"]["status"] for name in rules} == {
        name: "qualified" if name in owners else "exponent" for name in rules}
    assert load_rules(data).premises == premises
    code = generate(traced, _TwoHeads(64), rules, {"width": 64}, 1e-3, 1e-8, factors=d.factors, branches=factor_branches(d), derivation=d,
                    premises=premises, base_betas=(0.9, 0.99), reference=traced.bases)
    assert {name for name, kept in code.load()["QUALIFIED_BY"].items() if any(pin.reason in k for k in kept)} == owners
    assert any(pin.reason in s.line for s in code.stated)


class _Grams(nn.Module):
    """Two inputs' Gram scores, a^-1 and b^-1, under one marker: its factor is the envelope min(a, b)."""
    def __init__(self, a, b):
        super().__init__()
        self.a, self.b = a, b
        self.v = nn.Linear(8, 8, bias=False)

    def forward(self, xa, xb, x):
        scores = xa @ xa.transpose(-1, -2) / self.a ** 2 + xb @ xb.transpose(-1, -2) / self.b ** 2
        return torch.softmax(multiplier(scores, "mix"), -1) @ self.v(x)


def test_an_envelope_factor_round_trips_through_export_load_and_codegen():
    """A factor need not be a monomial: min(a, b) is exported, loaded and rendered where both branches move alike,
    refused where they move apart (`exponents.moved`)."""
    traced = trace(_Grams, lambda m: (torch.randn(2, 4, m.a), torch.randn(2, 4, m.b), torch.randn(2, 4, 8)), None,
                   {"xa": "BTF", "xb": "BTF", "x": "BTF"}, axes={"a": (16, 32), "b": (16, 32)})
    d = derive_for(traced.graph, ADAM)
    assert isinstance(d.factors["mix"], Envelope) and str(d.factors["mix"]) == "min(a, b)"
    rules = parameterize(d, ADAM)
    loaded = load_rules(json.loads(json.dumps(export_rules(d, rules, optimizer=ADAM, base_sizes=traced.bases))))
    assert loaded.factors == d.factors and loaded.rules == rules and loaded.premises == coefficient_premises(d)
    common = dict(factors=loaded.factors, premises=loaded.premises, base_betas=(0.9, 0.99), reference=traced.bases,
                  branches=factor_branches(d), derivation=d)
    code = generate(traced, _Grams(64, 64), loaded.rules, {"a": 64, "b": 64}, 1e-3, 1e-8, **common)
    assert code.multipliers == code.load()["MULTIPLIERS"] == {"mix": 64 / 16}
    with pytest.raises(OpenBranchConstants, match=r"mix = min\(a, b\)"):
        generate(traced, _Grams(64, 32), loaded.rules, {"a": 64, "b": 32}, 1e-3, 1e-8, **common)


def test_a_multiplier_marker_in_a_dead_branch_needs_no_factor():
    """The derivation's factors cover the ops a loss reaches: generation and application skip the dead marker."""
    traced = trace(_DeadMarker, lambda m: (torch.randn(2, 8),), (16, 32), {"x": "BF"})
    d = derive_for(traced.graph, ADAM)
    assert set(d.factors) == {"live_marker"} and "dead_marker" in traced.multiplier_names
    rules, model, scale = parameterize(d, ADAM), _DeadMarker(64), {"width": 64}
    code = generate(traced, model, rules, scale, 1e-3, 1e-8, factors=d.factors, branches=factor_branches(d), derivation=d,
                    premises=coefficient_premises(d),
                    base_betas=(0.9, 0.99), reference=traced.bases)
    assert set(code.multipliers) == {"live_marker"}
    traced.set_multipliers(d.factors, scale, factor_branches(d))
    traced.apply_multipliers(model, rules, scale, d.factors, branches=factor_branches(d), derivation=d)


def _moved(optimizer, model, steps=6):
    """Each parameter's change over ``steps`` of ``optimizer`` on fixed-seed gradients whose entries spread from 1e-10
    to 1e-2, across the groups' eps 1e-8 (so its damping acts)."""
    start = {name: p.detach().clone() for name, p in model.named_parameters()}
    draws = torch.Generator().manual_seed(1)
    for _ in range(steps):
        for p in model.parameters():
            spread = 10 ** (8 * torch.rand(p.shape, generator=draws, dtype=p.dtype) - 10)
            p.grad = spread * torch.randn(p.shape, generator=draws, dtype=p.dtype)
        optimizer.step()
    return {name: p.detach() - start[name] for name, p in model.named_parameters()}


@pytest.mark.parametrize("groups, multiplier", [(2, 2), ("depthwise", 1), ("depthwise", 2)])
def test_grouped_convolution_generates_the_engine_step(groups, multiplier):
    """A stack of member matrices (`member_shape` in the engine's group, which a torch.optim class does not read): the
    generated `optimizer` is torch.optim.AdamW on groups holding only its own options (and records it ignores), and
    its steps move a float64 model as `EngineOptimizer` on the engine's groups moves a copy."""
    traced = trace(lambda width: GroupedCNN(width, groups, multiplier),
                   lambda m: (torch.randn(1, m.conv.in_channels, 8, 8),), (8, 16), {"x": "BCHW"},
                   objective=CROSS_ENTROPY)
    d = derive_for(traced.graph, ADAM)
    rules, scale = parameterize(d, ADAM), {"width": 16}
    model = GroupedCNN(16, groups, multiplier).double()
    common = dict(base_weight_decay=0.1, optimizer=ADAM, base_betas=(0.9, 0.99), reference=traced.bases)
    code = generate(traced, model, rules, scale, 3e-3, 1e-8, premises=coefficient_premises(d), **common)
    runtime = code.load()
    assert code.stock == runtime["STOCK_OPTIMIZER"] == "AdamW"
    options = inspect.signature(torch.optim.AdamW).parameters.keys()
    assert all(group.keys() - {"params", "name", "stock", "verification", "gradient_coupled_l2"} <= options
               for group in runtime["param_groups"](model))
    engine = copy.deepcopy(model)
    generated = runtime["optimizer"](model)
    assert type(generated) is torch.optim.AdamW
    executed = EngineOptimizer(traced.param_groups(engine, rules, scale, 3e-3, 1e-8, **common))
    ours, theirs = _moved(generated, model), _moved(executed, engine)
    for name, change in theirs.items():
        assert change.abs().min() > 0, name
        # one step formula in float64: the changes differ by rounding alone (<= 6e-12 relative in these cases)
        torch.testing.assert_close(ours[name], change, rtol=1e-9, atol=0, msg=name)
