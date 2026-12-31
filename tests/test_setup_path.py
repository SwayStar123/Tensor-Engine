"""Regressions of the setup path's review (Traced, check_forward, torch_bridge, codegen): each failed on the code before
its fix."""
import copy
import functools
import itertools
import json
from dataclasses import replace
from fractions import Fraction

import pytest
import torch
from torch import nn

from tensor_engine import ADAM, CROSS_ENTROPY, EngineOptimizer, Mono, derive_for, parameterize, trace
from tensor_engine.calculus import LION, SGD, STOCK_UPDATES
from tensor_engine.codegen import generate
from tensor_engine.errors import FrontendError, UnsupportedMeasurementError
from tensor_engine.parameterization import (MultiplierFree, PastCrossover, UnitInit, coefficient_premises,
                                            factor_branches)
from tensor_engine.setup_runtime import applied
from tests.setup_cases import CASES, rules_case, derived_case, traced_case

BETAS = (0.9, 0.99)


def _generated(name, rules, d, scale, **kwargs):
    unit = {"derivation": d, "seq_len": 1} if next(iter(rules.values())).unit else {}
    return generate(traced_case(name), CASES[name][0](scale), rules, scale, 1e-3, 1e-8, factors=d.factors,
                    branches=factor_branches(d), premises=coefficient_premises(d), base_betas=BETAS,
                    reference=traced_case(name).bases, **unit, **kwargs)


class Base(nn.Module):
    GAIN = 1.0

    def __init__(self, width):
        super().__init__()
        self.inp, self.head = nn.Linear(8, width), nn.Linear(width, 8)

    def forward(self, x):
        return self.head(torch.relu(self.inp(x))) * type(self).GAIN


class Sub(Base):
    """Overrides its base's gain and forward: the subclass's own entries are what its forward reads."""
    GAIN = 1.0

    def forward(self, x):
        return self.head(torch.relu(self.inp(x))) * type(self).GAIN


@pytest.mark.parametrize("change", ["gain", "forward"])
def test_a_subclass_override_changed_after_a_passing_setup_step_is_checked_again(monkeypatch, change):
    """Bug 1: the method digest walked the MRO subclass-first, so the base's entries overwrote the subclass's: a
    changed `Sub.GAIN` or `Sub.forward` kept the digest and hit the cached check."""
    traced = trace(Sub, lambda _: (torch.randn(2, 8),), (16, 32), {"x": "BF"})
    d = derive_for(traced.graph, ADAM)
    rules = parameterize(d, ADAM)
    model, scale = Sub(64), {"width": 64}
    traced.init_(model, rules, scale)
    if change == "gain":
        monkeypatch.setattr(Sub, "GAIN", 0.5)
    else:
        monkeypatch.setattr(Sub, "forward", lambda self, x: self.head(torch.relu(self.inp(x))) * 2)
    with pytest.raises(FrontendError, match=r"mul: the target reads (0\.5|2\.0), where the trace predicts 1 "):
        traced.param_groups(model, rules, scale, 1e-3, 1e-8, base_betas=BETAS, reference=traced.bases, stock=True)


@pytest.mark.parametrize("generated", [False, True])
def test_a_second_apply_multipliers_is_refused_without_parameter_multipliers(generated):
    """Bug 2: under MultiplierFree no parameter is parametrized, so the once-only guard never fired and a second call
    stacked the free module's factor (out k^2)."""
    rules, d = rules_case("free"), derived_case("free")
    scale = CASES["free"][3]
    model = CASES["free"][0](scale)
    idx = CASES["free"][1](model)[0]
    plain = model(idx)
    engine = lambda: traced_case("free").apply_multipliers(model, rules, scale, d.factors,  # noqa: E731
                                                           branches=factor_branches(d))
    apply = _generated("free", rules, d, scale).load()["apply_multipliers"] if generated else lambda _: engine()
    apply(model)
    assert not model._forward_hooks         # the `Applied` marker is an attribute, not a hook
    for again in (apply, lambda _: engine()):     # by either runtime: the generated file's classes are its own
        with pytest.raises(ValueError, match="apply multipliers only once"):
            again(model)
    factor = d.factors["lm_head"].value(traced_case("free").ratios(scale))
    torch.testing.assert_close(model(idx), plain * factor)


def test_a_parent_weight_tied_to_a_child_keeps_its_name_and_init_draws_in_every_order():
    """Bug 3: after `apply_multipliers` parametrized the parent's ``weight``, `named_parameters` yielded the child's
    ``b.weight`` and dropped ``weight``: the generated init_ and param_groups raised KeyError, Traced named the group
    and drew the init in another order. The orders applying first agree; the others are refused."""
    name, scale = "tied", CASES["tied"][3]
    d = derived_case(name)
    rules = parameterize(d, ADAM, gauge=UnitInit())
    traced, build = traced_case(name), CASES[name][0]
    runtime = _generated(name, rules, d, scale).load()
    outcomes = []
    for order in itertools.permutations(("init", "apply", "groups")):
        engine = {"init": lambda m: traced.init_(m, rules, scale),
                  "apply": lambda m: traced.apply_multipliers(m, rules, scale, derivation=d, seq_len=1),
                  "groups": lambda m: traced.param_groups(m, rules, scale, 1e-3, 1e-8, base_betas=BETAS,
                                                          reference=traced.bases, stock=True)}
        generated = {"init": runtime["init_"], "apply": runtime["apply_multipliers"],
                     "groups": runtime["param_groups"]}
        for steps in (engine, generated):
            model = build(scale)
            torch.manual_seed(0)
            if order[0] != "apply":     # init_ and param_groups refuse a model without its multipliers applied
                with pytest.raises(ValueError, match="call apply_multipliers first"):
                    steps[order[0]](model)
                continue
            groups = [steps[step](model) for step in order][order.index("groups")]
            outcomes.append(([g["name"] for g in groups], [p.detach().clone() for p in model.parameters()]))
    assert all(names == ["weight"] for names, _ in outcomes)
    assert all(torch.equal(a, b) for _, values in outcomes for a, b in zip(values, outcomes[0][1]))


def _setup_steps(name, rules, d, model, scale, traced):
    return {"init_": lambda: traced.init_(model, rules, scale),
            "param_groups": lambda: traced.param_groups(model, rules, scale, 1e-3, 1e-8, base_betas=BETAS,
                                                        reference=traced.bases, stock=True),
            "apply": lambda: traced.apply_multipliers(model, rules, scale, d.factors, branches=factor_branches(d),
                                                      derivation=d, seq_len=1)}


@pytest.mark.parametrize("name, gauge, category", [
    ("mlp", UnitInit(), "unit-gauge multipliers"), ("free", MultiplierFree(), r"factors \['lm_head'\]"),
    ("marker", MultiplierFree(), r"markers \['logits'\]"), ("held", MultiplierFree(), "numeric constants")],
    ids=["multipliers", "factors", "markers", "writes"])
def test_init_and_param_groups_refuse_a_model_whose_multipliers_were_not_applied(name, gauge, category):
    """Without `apply_multipliers` the derived multipliers, free factors, marker values and numeric writes were silently
    dropped: both refuse, leaving the model as it was, and run on it once applied (init_ names a parametrized model's
    tensors by their original names)."""
    scale = {"width": 32, "depth": 3} if name == "held" else CASES[name][3]
    d = derived_case(name)
    rules, traced = parameterize(d, ADAM, gauge=gauge), traced_case(name)
    model = CASES[name][0](scale)
    steps = _setup_steps(name, rules, d, model, scale, traced)
    before = {key: value.clone() for key, value in model.state_dict().items()}
    for step in ("init_", "param_groups"):
        with pytest.raises(ValueError, match=f"the plan has {category}.*call apply_multipliers first"):
            steps[step]()
    assert all(torch.equal(model.state_dict()[key], value) for key, value in before.items())
    steps["apply"]()
    steps["init_"]()
    assert steps["param_groups"]()


def test_the_generated_runtime_refuses_init_groups_and_optimizer_before_apply_multipliers():
    """The generated module guards its own entries as `Traced` does: a unit-gauge MLP has multipliers to apply, so
    `init_`, `param_groups` and `optimizer` refuse a model that has none applied, leaving it as it was, and run after."""
    name, scale = "mlp", CASES["mlp"][3]
    d = derived_case(name)
    rules = parameterize(d, ADAM, gauge=UnitInit())
    runtime = _generated(name, rules, d, scale).load()
    model = CASES[name][0](scale)
    before = {key: value.clone() for key, value in model.state_dict().items()}
    for step in ("init_", "param_groups", "optimizer"):
        with pytest.raises(ValueError, match="call apply_multipliers first"):
            runtime[step](model)
    assert all(torch.equal(model.state_dict()[key], value) for key, value in before.items())
    runtime["apply_multipliers"](model)
    runtime["init_"](model)
    assert runtime["param_groups"](model)
    assert runtime["optimizer"](model)


def test_init_and_param_groups_need_no_apply_where_the_plan_has_nothing_to_apply():
    """Under MultiplierFree an MLP has no multiplier, factor or numeric write: nothing is dropped."""
    name, scale = "mlp", CASES["mlp"][3]
    d = derived_case(name)
    model = CASES[name][0](scale)
    steps = _setup_steps(name, parameterize(d, ADAM), d, model, scale, traced_case(name))
    steps["init_"]()
    assert steps["param_groups"]()


def _two_steps(model, optimizer, x):
    for _ in range(2):
        optimizer.zero_grad()
        model(x).square().mean().backward()
        optimizer.step()
    return [p.detach().clone() for p in model.parameters()]


@pytest.mark.parametrize("optimizer, stock", [(SGD, torch.optim.SGD), (ADAM, torch.optim.AdamW)])
def test_stock_groups_carry_their_class_s_own_settings(optimizer, stock):
    """Bug 4: SGD's groups carried ``betas``, which torch.optim.SGD ignores, so it dropped the engine's heavy-ball
    momentum. Two steps (one hides momentum) of the stock class equal EngineOptimizer's, weight decay included where
    the class decouples it."""
    name, scale = "mlp", CASES["mlp"][3]
    d = derived_case(name, optimizer)
    rules = parameterize(d, optimizer)
    traced = traced_case(name)
    decay = 0.1 if stock is torch.optim.AdamW else None
    x = torch.randn(4, 32)
    results = []
    for engine in (True, False):
        model = CASES[name][0](scale)
        torch.manual_seed(0)
        traced.init_(model, rules, scale)
        groups = traced.param_groups(model, rules, scale, 1e-2, 1e-8, optimizer, decay, base_betas=BETAS,
                                     reference=traced.bases, stock=not engine)
        results.append((groups, _two_steps(model, EngineOptimizer(groups) if engine else stock(groups), x)))
    for a, b in zip(results[0][1], results[1][1]):
        torch.testing.assert_close(a, b, rtol=1e-6, atol=1e-7)
    assert all(g["stock"] == stock.__name__ for g in results[1][0])


def test_stock_sgd_with_decoupled_weight_decay_is_refused():
    """torch.optim.SGD adds decay to the gradient before momentum; the engine derived decoupled decay."""
    d = derived_case("mlp", SGD)
    rules = parameterize(d, SGD)
    traced, scale = traced_case("mlp"), CASES["mlp"][3]
    with pytest.raises(UnsupportedMeasurementError, match="adds weight decay to the gradient before its momentum"):
        traced.param_groups(CASES["mlp"][0](scale), rules, scale, 1e-2, None, SGD, 0.1, base_betas=BETAS,
                            reference=traced.bases, stock=True)


def test_a_moved_numeric_constant_held_in_a_block_setting_is_written_into_every_block():
    """Bug 5: setup never applied `numeric_scales` (Sinkhorn's eps ∝ 1/L): the forward kept 1e-6 at every depth. Held
    in a block setting, ``apply_multipliers`` writes 1e-6 / 3 into each of the 3 blocks and the later steps' forward
    checks see the traced value; inlined as a literal, every step refuses, naming the remedy."""
    deep = {"width": 32, "depth": 3}
    rules, d, traced = rules_case("held"), derived_case("held"), traced_case("held")
    model = CASES["held"][0](deep)
    traced.apply_multipliers(model, rules, deep, d.factors, branches=factor_branches(d))
    traced.init_(model, rules, deep)
    traced.param_groups(model, rules, deep, 1e-3, 1e-8, base_betas=BETAS, reference=traced.bases, stock=True)
    assert [block.eps for block in model.blocks] == [pytest.approx(1e-6 / 3, rel=1e-12)] * 3
    rules, d, traced = rules_case("numeric"), derived_case("numeric"), traced_case("numeric")
    model = CASES["numeric"][0](deep)
    for step in (lambda: traced.init_(model, rules, deep),
                 lambda: traced.apply_multipliers(model, rules, deep, d.factors, branches=factor_branches(d)),
                 lambda: traced.param_groups(model, rules, deep, 1e-3, 1e-8, base_betas=BETAS,
                                             reference=traced.bases, stock=True)):
        with pytest.raises(FrontendError, match="hold it in a float attribute of the module making the call"):
            step()


def test_setup_steps_keep_the_forward_state_and_reuse_the_check(monkeypatch):
    """`_forward_state` is invariant across apply_multipliers and init_, so the standard path checks the forward once
    (it encoded setup's own parametrizations, a guaranteed miss)."""
    name, scale = "mlp", CASES["mlp"][3]
    d = derived_case(name)
    rules = parameterize(d, ADAM, gauge=UnitInit())      # parameter multipliers: parametrizations registered
    traced, model = traced_case(name), CASES[name][0](scale)
    traced.apply_multipliers(model, rules, scale, derivation=d, seq_len=1)
    checks = []
    monkeypatch.setattr(type(traced), "_check_folds", lambda self, *args: checks.append(args))
    traced.init_(model, rules, scale)
    assert any(hasattr(module, "parametrizations") for module in model.modules())
    traced.param_groups(model, rules, scale, 1e-3, 1e-8, base_betas=BETAS, reference=traced.bases, stock=True)
    assert checks == []


def test_a_crossover_read_at_ratios_omitting_its_axis_is_refused():
    """A reference that omits an axis the crossover moves on was read as ratio 1."""
    crossover = PastCrossover(("lr",), "t", "width", "past", 4.0, "eps-free", Fraction(0),
                              (("width", Fraction(1)), ("depth", Fraction(1))))
    assert crossover.excludes({"width": 8, "depth": 1})
    with pytest.raises(ValueError, match=r"omit axes \['depth'\] its crossover moves on"):
        crossover.excludes({"width": 8})


class Normed(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.inp, self.norm, self.head = nn.Linear(8, width), nn.LayerNorm(width), nn.Linear(width, 8)

    def forward(self, x):
        return self.head(self.norm(torch.relu(self.inp(x))))


def test_a_setting_inherited_from_the_class_at_the_target_is_read_and_checked(monkeypatch):
    """read_log read only instance attributes: a setting the base build holds on the instance and the target inherits
    from its class raised a raw KeyError; now it is read and held to its law."""
    traced = trace(Normed, lambda _: (torch.randn(4, 8),), (16, 32), {"x": "BF"})
    rules = parameterize(derive_for(traced.graph, ADAM), ADAM)
    model = Normed(64)
    monkeypatch.setattr(nn.LayerNorm, "eps", 1e-2, raising=False)     # what the target's norm inherits
    del model.norm.eps
    with pytest.raises(FrontendError, match=r"norm\.eps: the target reads 0\.01, where the trace predicts 1e-05 "):
        traced.init_(model, rules, {"width": 64})


def test_the_plan_s_dataclass_defaults_import_on_python_3_11():
    """3.11 rejects an unhashable dataclass default (a `mappingproxy` is hashable only from 3.12): the plan's mappings
    default through factories."""
    import dataclasses
    from types import MappingProxyType

    from tensor_engine.setup_plan import Groups, Multipliers, SetupPlan
    for kind in (Groups, Multipliers, SetupPlan):
        for f in dataclasses.fields(kind):
            assert not isinstance(f.default, (MappingProxyType, dict, list, set)), (kind.__name__, f.name)


class _Aliased(nn.Module):
    """One linear module reachable as ``a`` and ``b``."""

    def __init__(self):
        super().__init__()
        self.a = nn.Linear(2, 2, bias=False)
        self.b = self.a

    def forward(self, x):
        return self.a(x)


def test_a_module_reachable_by_two_paths_is_multiplied_once_and_conflicts_are_refused():
    """Equal entries for ``a.weight`` and ``b.weight`` are one physical attribute: one parametrization (k, not k^2);
    unequal ones are refused before any change."""
    from tensor_engine.setup_runtime import apply_multipliers
    model, x = _Aliased(), torch.randn(3, 2)
    plain = model(x)
    shapes = {"a.weight": (2, 2), "b.weight": (2, 2)}
    apply_multipliers(model, shapes, {"a.weight": 2.0, "b.weight": 2.0}, (), {})
    torch.testing.assert_close(model(x), plain * 2)
    with pytest.raises(ValueError, match="one attribute with multipliers 2.0 and 3.0"):
        apply_multipliers(_Aliased(), shapes, {"a.weight": 2.0, "b.weight": 3.0}, (), {})


class _Holed(nn.Module):
    """A module whose first registered parameter is None."""

    def __init__(self):
        super().__init__()
        self.register_parameter("a", None)
        self.w = nn.Parameter(torch.ones(2))
        self.z = nn.Parameter(torch.ones(2))


def test_a_parametrized_parameter_keeps_its_place_after_a_none_parameter():
    from tensor_engine.setup_runtime import apply_multipliers, parameters
    model = _Holed()
    before = list(parameters(model))
    apply_multipliers(model, {"w": (2,), "z": (2,)}, {"w": 2.0}, (), {})
    assert list(parameters(model)) == before == ["w", "z"]


def _exported(optimizer=ADAM):
    from tensor_engine import export_rules
    d = derived_case("mlp", optimizer)
    return export_rules(d, parameterize(d, optimizer), optimizer=optimizer, base_sizes=traced_case("mlp").bases)


SGD_EXECUTES = " or ".join(STOCK_UPDATES["SGD"])      # SGD's transforms: momentum-free SGD reads its own


@pytest.mark.parametrize("optimizer, stock, match", [
    (ADAM, "Adam", "unsupported torch.optim class 'Adam'"),
    (ADAM, "SGD", rf"SGD executes the {SGD_EXECUTES} update on no manifold, where the rule's is \('adam', False\)"),
    (LION, "SGD", rf"SGD executes the {SGD_EXECUTES} update on no manifold, where the rule's is \('lion', False\)")],
    ids=["adam-as-Adam", "adam-as-SGD", "lion-as-SGD"])
def test_a_loaded_rule_naming_another_stock_class_is_refused(optimizer, stock, match):
    """A loaded rule edited to name a class that does not execute its update is refused at load, not dispatched:
    torch.optim.Adam (which couples decay), or SGD for an AdamW rule or for a Lion one (an lr, no eps, no coupled L2:
    only the update's transform, in the file, tells them apart)."""
    from tensor_engine import load_rules
    data = _exported(optimizer)
    name = next(n for n, p in data["parameters"].items() if p["update"] is not None)
    data["parameters"][name]["stock"] = stock
    with pytest.raises(ValueError, match=match):
        load_rules(data)


@pytest.mark.parametrize("optimizer", [ADAM, SGD, LION], ids=["adamw", "sgd", "lion"])
def test_a_loaded_rule_keeps_its_update_identity_through_export_and_load_again(optimizer):
    """Export, load, export, load: the loaded rules keep each update's identity (`Rule.update_identity`), so the second
    file is the first and loads again (an AdamW rule re-exported without it would be refused at load)."""
    from tensor_engine import export_rules, load_rules
    first = json.loads(json.dumps(_exported(optimizer)))
    loaded = load_rules(first).rules
    second = json.loads(json.dumps(export_rules(derived_case("mlp", optimizer), loaded, optimizer=optimizer,
                                                base_sizes=traced_case("mlp").bases)))
    assert second["parameters"] == first["parameters"]
    assert all(p["update"] is not None for p in first["parameters"].values() if p["status"] == "stepped")
    assert {name: rule.update_identity for name, rule in load_rules(second).rules.items()} == {
        name: rule.update_identity for name, rule in loaded.items()}


def test_a_loaded_rule_relabelled_to_another_stock_class_is_refused_at_render():
    """A loaded Lion rule edited in memory to name SGD (no descriptor passed) is refused where its groups are rendered:
    its update identity is Lion's, so SGD groups with Lion-derived coefficients are never emitted; a rule with neither
    an identity nor a descriptor is refused rather than trusted."""
    from tensor_engine import load_rules
    from tensor_engine.torch_bridge import param_groups
    traced, scale = traced_case("mlp"), CASES["mlp"][3]
    loaded = load_rules(json.loads(json.dumps(_exported(LION)))).rules

    def groups(rules):
        return param_groups(dict(CASES["mlp"][0](scale).named_parameters()), rules, traced.ratios(scale), 1e-2, None,
                            base_betas=(0.9, 0.99), engine_name=traced.engine_name, stock=True, graph=traced.graph)
    with pytest.raises(ValueError, match=rf"names torch.optim.SGD, which executes the {SGD_EXECUTES} update on no "
                                         r"manifold, where its update is \('lion', False\)"):
        groups({name: replace(rule, stock="SGD") for name, rule in loaded.items()})
    sgd = load_rules(json.loads(json.dumps(_exported(SGD)))).rules
    assert groups(sgd)
    with pytest.raises(ValueError, match="with no update identity or descriptor to check it against"):
        groups({name: replace(rule, update_identity=None) for name, rule in sgd.items()})


def test_the_trace_form_compares_trace_constants_by_bytes_and_parameters_by_layout():
    """A write is checked against the whole re-traced forward and what it reads (`frontend.trace_form`,
    `frontend.graph_reads`): a trace constant (a lifted tensor) by its bytes, NaN equal to itself; a parameter, which no
    setting reaches, by its layout only."""
    import torch.fx as fx

    from tensor_engine.frontend import fetched, graph_reads, trace_form

    def form(constant, weight):
        root = nn.Module()
        root.c, root.w = constant, nn.Parameter(weight)
        graph = fx.Graph()
        x = graph.placeholder("x")
        graph.output(graph.call_function(torch.mul, (graph.call_function(torch.mul, (x, graph.get_attr("c"))),
                                                     graph.get_attr("w"))))
        gm = fx.GraphModule(root, graph)
        return trace_form(gm), graph_reads(root, fetched([gm]))
    base = form(torch.tensor([1.0, float("nan")]), torch.ones(2))
    assert form(torch.tensor([1.0, float("nan")]), torch.full((2,), 3.0)) == base
    assert form(torch.tensor([2.0, float("nan")]), torch.ones(2)) != base
    assert form(torch.tensor([1.0, float("nan")]), torch.ones(3)) != base


@pytest.mark.parametrize("block", ["held", "twice"])
def test_a_block_invoked_twice_is_written_once_per_module_with_every_invocation_moved(block):
    """A block object called at two places of the stack: FX names its second invocation ``blocks.0@1``, a block of its
    own, so its Sinkhorn calls keep their ordinals and are targeted; the write is resolved by the physical module
    (``blocks.0``, once), and every invocation reads the moved value (the check `numeric_writes` ends with). Dynamo
    keeps no Sinkhorn call (only `multiplier` is in its graph), so its trace holds no numeric constant to write."""
    from tensor_engine.frontend import _numeric_sites, _symbolic_trace, node_block
    from tests.plants.setup import _Twice, _twice
    from tests.setup_cases import HeldBlock, MHC
    _, example, kwargs, _ = CASES["held"]
    block_class = {"held": HeldBlock, "twice": _Twice}[block]
    traced = _twice(_Twice)[0] if block == "twice" else trace(
        lambda **s: MHC(s["width"], s["depth"], block=HeldBlock), example, None, kwargs["layouts"], axes=kwargs["axes"])
    model = MHC(32, 3, block=block_class)
    model.blocks[2] = model.blocks[0]
    ops = [op.output.name for op in traced.graph.ops if op.kind == "sinkhorn"]
    assert traced.numeric_writes(model, {(op, "eps"): 1e-7 for op in ops}) == (
        ("blocks.0", "eps", 1e-6, 1e-7), ("blocks.1", "eps", 1e-6, 1e-7))
    block_of = functools.partial(node_block, outside=traced.stack_outside)
    paths = [list(node.meta["nn_module_stack"])[-1] for _, node, _, _ in _numeric_sites(
        _symbolic_trace(model, example(model)), block_of)]
    assert paths == [path for path in ("blocks.0", "blocks.1", "blocks.0@1") for _ in ops]
    assert _numeric_sites(_symbolic_trace(model, example(model), use_export=True), block_of) == []


class _LiftedShift(nn.Module):
    """Adds a plain tensor attribute built from its float setting ``shift``: Dynamo lifts it to a graph constant."""

    def __init__(self, shift):
        super().__init__()
        self.lin = nn.Linear(4, 4)
        self.shift = torch.full((4,), shift)

    def forward(self, x):
        return self.lin(x) + self.shift


def test_the_trace_form_compares_the_bytes_of_a_constant_dynamo_lifts():
    """`_fx_trace` registers each Dynamo graph constant as a buffer of the traced module: its reads (`graph_reads`)
    compare its bytes, so a moved setting reaching the forward through it changes them."""
    from tensor_engine.frontend import EXPORT_CONSTANT, _symbolic_trace, fetched, graph_reads, trace_form

    def form(shift):
        model = _LiftedShift(shift)
        gm = _symbolic_trace(model, (torch.randn(2, 4),), use_export=True)
        assert any(n.op == "get_attr" and n.target.startswith(EXPORT_CONSTANT) for n in gm.graph.nodes)
        return trace_form(gm), graph_reads(model, fetched([gm]))
    assert form(1e-6) == form(1e-6)
    assert form(1e-6) != form(2e-6)


def test_a_loaded_crossover_on_an_axis_its_moment_does_not_move_on_is_refused_by_name():
    """A crossover edited to an axis absent from its orders is refused at load, not a KeyError when a build reads it."""
    import json

    from tensor_engine import export_rules, load_rules
    from tests.test_norm_eps_dominance import _scaled_mlp
    d = derive_for(_scaled_mlp(Mono.of(width=-1), 1e-1), ADAM)
    data = json.loads(json.dumps(export_rules(d, parameterize(d, ADAM), optimizer=ADAM, base_sizes={"width": 32})))
    (crossover,) = data["parameters"]["W_out"]["past_crossover"]
    crossover["axis"] = "batch"
    with pytest.raises(ValueError, match="its crossover's axis 'batch' is no axis its moment moves on"):
        load_rules(data)


def test_the_stock_class_follows_the_descriptor_and_a_target_is_named():
    """With a descriptor, each group's class is the descriptor's (`calculus.stock_class`), which the rule's must be;
    without a descriptor or ``stock``, no target is named."""
    from dataclasses import replace
    traced, scale = traced_case("mlp"), CASES["mlp"][3]
    rules = rules_case("mlp")
    name = next(iter(rules))
    edited = {**rules, name: replace(rules[name], stock="SGD")}
    with pytest.raises(ValueError, match="names torch.optim.SGD where the descriptor executes torch.optim.AdamW"):
        traced.param_groups(CASES["mlp"][0](scale), edited, scale, 1e-3, 1e-8, ADAM, base_betas=BETAS,
                            reference=traced.bases, stock=True)
    with pytest.raises(ValueError, match="names torch.optim.SGD where its update executes torch.optim.AdamW"):
        traced.param_groups(CASES["mlp"][0](scale), edited, scale, 1e-3, 1e-8, base_betas=BETAS,
                            reference=traced.bases, stock=True)
    with pytest.raises(ValueError, match="name the target"):
        traced.param_groups(CASES["mlp"][0](scale), rules, scale, 1e-3, 1e-8, base_betas=BETAS,
                            reference=traced.bases)


def test_a_forward_law_other_than_the_derived_one_is_refused_even_where_the_derived_one_does_not_move():
    """At depth 1 the derivation's L^-1 leaves eps at its traced value, but a forward computing eps ∝ 1/width moves
    it at width 32: compared at the target, exactly, and refused; one setting written apart, a write moving a constant
    setup does not write, and a constant the trace read no law for, are refused too."""
    from tests.plants.setup import _Shared, _law, _written
    with pytest.raises(FrontendError, match=r"the forward computes it as n\^-1 of the scale"):
        _law("widthwise", 1)
    with pytest.raises(FrontendError, match="the trace read no law for it"):
        _law("derived", 3, lawless=True)
    with pytest.raises(FrontendError, match="off their values"):
        _written(2e-7)
    with pytest.raises(FrontendError, match="changes the forward beyond the numeric constants it moves"):
        _written(None, _Shared)
    _law("derived", 3)


def test_a_numeric_write_changes_nothing_in_the_forward_but_the_moved_constants():
    """Setup writes a block's ``eps`` setting only when the re-traced forward is the built one but for the Sinkhorn eps
    it moves: refused where the setting is also an RMS norm's eps or a shift, or where the forward branches on it at
    the written value; written where a second setting at its value is the one the probe moves (a gate), once per block
    where blocks share a module."""
    from tests.plants.setup import _Branching, _Gated, _Normed, _Shifted, _Twice, _twice, _written
    for block in (_Normed, _Shifted, _Branching):
        with pytest.raises(FrontendError, match="changes the forward beyond the numeric constants it moves"):
            _written(None, block)
    traced, model = _twice(_Gated)
    ops = [op.output.name for op in traced.graph.ops if op.kind == "sinkhorn"]
    assert traced.numeric_writes(model, {(op, "eps"): 1e-7 for op in ops}) == tuple(
        (f"blocks.{k}", "eps", 1e-6, 1e-7) for k in range(3))        # its gate, which the probe moves, is skipped
    traced, model = _twice(_Twice)
    shared = copy.deepcopy(model)
    shared.blocks[2] = shared.blocks[0]
    ops = [op.output.name for op in traced.graph.ops if op.kind == "sinkhorn"]
    assert traced.numeric_writes(shared, {(ops[0], "eps"): 1e-7, (ops[1], "eps"): 1e-7}) == (
        ("blocks.0", "eps", 1e-6, 1e-7), ("blocks.1", "eps", 1e-6, 1e-7))


V = 32


class _TiedLM(nn.Module):
    """A tied decoder with its default bias (the PyTorch word-language-model tying); ``nested``: the head inside a
    ModuleDict, so its FX node name (``dec_head``) is not its module path; ``twice``: the head called twice."""

    def __init__(self, width, nested=False, twice=False):
        super().__init__()
        self.twice = twice
        self.embed, self.fc = nn.Embedding(V, width), nn.Linear(width, width)
        head = nn.Linear(width, V, bias=not nested)
        self.dec = nn.ModuleDict({"head": head}) if nested else None
        self.lm_head = None if nested else head
        head.weight = self.embed.weight

    def forward(self, idx):
        head, h = self.dec["head"] if self.dec is not None else self.lm_head, self.embed(idx)
        return head(torch.tanh(self.fc(h))) + (head(h) if self.twice else 0)


@functools.cache
def _tied_lm(nested, twice=False):
    traced = trace(lambda width: _TiedLM(width, nested, twice), lambda m: (torch.randint(0, V, (4, 6)),), (32, 64),
                   {"idx": "BT"}, free={"dec.head" if nested else "lm_head": ("width",)}, objective=CROSS_ENTROPY)
    d = derive_for(traced.graph, ADAM)
    return traced, d, parameterize(d, ADAM)


@pytest.mark.parametrize("generated", [False, True])
def test_a_free_factor_multiplies_the_tied_use_and_not_the_bias_after_it(generated):
    """Audit 2026-12-30 #3: the free factor ran as a hook on the module's output, f (W h + b), where the graph has
    f W h + b: the bias's function-space step was f times its derived one. It is the tied use's parametrization."""
    traced, d, rules = _tied_lm(False)
    model, scale = _TiedLM(256), {"width": 256}
    if generated:
        generate(traced, model, rules, scale, 1e-3, 1e-8, factors=d.factors, branches=factor_branches(d),
                 premises=coefficient_premises(d), base_betas=BETAS, reference=traced.bases).load()[
            "apply_multipliers"](model)
    else:
        traced.apply_multipliers(model, rules, scale, d.factors, branches=factor_branches(d))
    factor = d.factors["lm_head"].value(traced.ratios(scale))
    assert factor == 32 / 256 and rules["lm_head.bias"].multiplier == Mono()
    h = torch.randn(3, 256)
    with torch.no_grad():
        model.lm_head.bias.fill_(1.0)
        torch.testing.assert_close(model.lm_head(h), factor * h @ model.embed.weight.T + 1.0)


def test_a_free_module_called_twice_executes_its_factor_once():
    """Each call of a tied head has its free scale; the one parameter multiplier executes the factor once, not their
    product (review 2026-12-30)."""
    traced, d, rules = _tied_lm(False, twice=True)
    model, scale = _TiedLM(256, twice=True), {"width": 256}
    traced.apply_multipliers(model, rules, scale, d.factors, branches=factor_branches(d))
    factors = {factor.value(traced.ratios(scale)) for factor in d.factors.values()}
    assert len(d.factors) == 2 and factors == {32 / 256}
    assert applied(model).parameter_multipliers["lm_head.weight"] == 32 / 256


def test_a_nested_free_module_is_set_up_by_its_module_path():
    """Audit 2026-12-30 #3b: the factor is keyed by the FX node name (``dec_head``), which named no module, so setup
    refused it. It is executed on the tied use the trace recorded for it."""
    traced, d, rules = _tied_lm(True)
    assert set(d.factors) == {"dec_head"}
    model, scale = _TiedLM(256, nested=True), {"width": 256}
    idx = torch.randint(0, V, (4, 6))
    plain = model(idx)
    traced.apply_multipliers(model, rules, scale, d.factors, branches=factor_branches(d))
    torch.testing.assert_close(model(idx), plain * d.factors["dec_head"].value(traced.ratios(scale)))


def test_init_and_param_groups_refuse_a_model_set_up_with_another_plan():
    """Audit 2026-12-30 #4: only whether some setup ran was checked, so rules whose multipliers differ from the applied
    ones initialised and grouped the model (effective init m_a sigma_b, step m_a^k lr_b). Both steps compare the
    applied values with what their own rules make of the applied inputs, as the generated file does with its own."""
    name, scale = "mlp", CASES["mlp"][3]
    traced, d, rules = traced_case(name), derived_case(name), rules_case(name)
    shifted = {key: replace(rule, multiplier=rule.multiplier + Mono.of(width=-1)) if key == "fc1.weight" else rule
               for key, rule in rules.items()}
    model = CASES[name][0](scale)
    traced.apply_multipliers(model, rules, scale)
    steps = _setup_steps(name, shifted, d, model, scale, traced)
    for step in ("init_", "param_groups"):
        with pytest.raises(ValueError, match="applied parameter multipliers are not this plan's"):
            steps[step]()
    runtime = _generated(name, shifted, d, scale).load()
    with pytest.raises(ValueError, match="applied parameter multipliers are not this plan's"):
        runtime["init_"](model)
    _setup_steps(name, rules, d, model, scale, traced)["init_"]()
    _generated(name, rules, d, scale).load()["init_"](model)      # the same values, applied by Traced


def test_a_generated_file_refuses_a_model_built_at_another_scale():
    """Audit 2026-12-30 #5: the generated file bound to parameter names only, so a width-256 model trained with the
    width-128 file's stds, multipliers, lrs and eps. Every step compares the stored shapes it was rendered for."""
    name = "mlp"
    d, rules = derived_case(name), rules_case(name)
    runtime = _generated(name, rules, d, CASES[name][3]).load()
    model = CASES[name][0]({"width": 256})
    for step in ("apply_multipliers", "init_", "param_groups", "optimizer"):
        with pytest.raises(ValueError, match="are not the plan's .names and shapes."):
            runtime[step](model)
    runtime["apply_multipliers"](CASES[name][0](CASES[name][3]))
