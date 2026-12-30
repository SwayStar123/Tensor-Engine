"""The optimizer contract held through execution: a derived group's momentum, an experiment's handoff from derived
rules to the executed step, an audited table's, and a resumed state (`torch_optim.EngineOptimizer`,
`torch_bridge.param_groups`)."""
import dataclasses
import io
from unittest import mock

import pytest
import torch

from experiments import calculus_transfer
from tensor_engine import ADAM, LION, MUON, SGD, Assumptions, Sphere, calculus, derive_for, parameterize
from tensor_engine import trace, validate
from tensor_engine.objectives import CROSS_ENTROPY
from tensor_engine.stock_reading import read_optimizer
from tensor_engine.errors import UnsupportedMeasurementError
from tensor_engine.calculus import Chain, with_settings
from tensor_engine.contract import UndeclaredContract, update_contract
from tensor_engine.model_zoo import models as M
from tensor_engine.param_geometry import param_geometry
from tensor_engine.solve import evaluate
from tensor_engine.torch_model import GraphModel, Shape, loss_fn, param_groups
from tensor_engine.torch_optim import EngineOptimizer, layout_item

SHAPE = Shape({"in": 8, "hidden": 16, "out": 4}, {"width": 1.0}, {})


def _derived(optimizer, seed=0, base_weight_decay=None):
    """A tiny mlp derived for ``optimizer``: (model, its rules, its param groups)."""
    graph = M.mlp()
    d = derive_for(graph, optimizer)
    rules = parameterize(d, optimizer)
    torch.manual_seed(seed)
    model = GraphModel(graph, d, rules, SHAPE)
    return model, rules, param_groups(model, 1e-2, 1e-8, optimizer=optimizer,
                                      base_weight_decay=base_weight_decay, base_betas=(0.9, 0.99))


def _order_free(rule) -> dict:
    """``rule``'s fields, its premises and verification as sets (an evaluation states them in its own order)."""
    def unordered(value):
        return frozenset(value) if isinstance(value, tuple) else value
    fields = {f.name: getattr(rule, f.name) for f in dataclasses.fields(rule)}
    fields["assumes"], fields["qualified_by"] = frozenset(rule.assumes), frozenset(rule.qualified_by)
    fields["verification"] = {part: {f.name: unordered(getattr(v, f.name)) for f in dataclasses.fields(v)}
                              for part, v in rule.verification.items()}
    return fields


@pytest.mark.parametrize("optimizer, init, other, refused", [
    (ADAM, {}, LION, "derived for adam, whose transform: .* is lion's transform"),
    (SGD, {"W_h1": "zero"}, ADAM, "its eps are sized for sgd, not adam")],
    ids=["adam", "sgd, a zero init"])
def test_an_audited_table_renders_and_executes_as_derived(optimizer, init, other, refused):
    """`solve.evaluate` given an optimizer finishes the table as derive_for finishes its own: the derived table, audited
    from plain assumptions (a zeroed weight given no init scale: its zero set), records the same contract and renders
    the same rules, premises and verification, and the same param groups; rendered for another optimizer, refused."""
    graph = M.mlp(zero_bias=False)
    d = derive_for(graph, optimizer, init=init)
    audited = evaluate(graph, d.scales, Assumptions(), dict(d.factors), optimizer=optimizer)
    assert audited.contract == d.contract
    derived, own = parameterize(d, optimizer), parameterize(audited, optimizer)
    assert {name: _order_free(r) for name, r in own.items()} == {name: _order_free(r) for name, r in derived.items()}

    def groups(derivation, rules):
        torch.manual_seed(0)
        return [{k: v for k, v in g.items() if k != "params"} for g in param_groups(
            GraphModel(graph, derivation, rules, SHAPE), 1e-2, 1e-8, optimizer=optimizer, base_betas=(0.9, 0.99))]
    assert groups(audited, own) == groups(d, derived)
    with pytest.raises(ValueError, match=refused):
        parameterize(audited, other)


def _train(model, optimizer, steps, seed):
    generator = torch.Generator().manual_seed(seed)
    for _ in range(steps):
        tokens = torch.randint(0, 8, (4, 3), generator=generator)
        optimizer.zero_grad()
        loss_fn(model(tokens)[0], tokens % 4).backward()
        optimizer.step()


def test_param_groups_carry_their_rules_contract():
    _, rules, groups = _derived(MUON)
    assert groups and all(g["contract"] == rules[g["name"].rsplit("__", 1)[0]].contract.update + (layout_item(g),)
                          for g in groups)


def test_a_momentum_that_changes_a_derived_transform_is_refused():
    """Muon's rules were derived for its momentum 0.95: running 0.5 (the optimizer's or a group's) is refused, naming
    the derivation to run instead; its own momentum is allowed and changes nothing."""
    with pytest.raises(ValueError, match=r"momentum=0\.5.*optimizer.with_settings\(momentum=\.\.\.\)"):
        EngineOptimizer(_derived(MUON)[2], momentum=0.5)
    with pytest.raises(ValueError, match="its rules were derived for transform: .*momentum=0.95"):
        EngineOptimizer([{**g, "momentum": 0.5} for g in _derived(MUON)[2]])
    groups = _derived(MUON)[2]
    kept = EngineOptimizer(groups, momentum=MUON.transform.momentum)
    assert [g["transform"] for g in kept.param_groups] == [g["transform"] for g in groups]


@pytest.mark.parametrize("edit", [
    lambda g: {**g, "transform": with_settings(g["transform"], momentum=0.5)},
    lambda g: {**{k: v for k, v in g.items() if k not in ("transform", "direction")}, "direction": "adam"}],
    ids=["transform replaced", "direction named"])
def test_a_derived_group_running_another_transform_is_refused(edit):
    """Muon-derived matrix groups whose transform is replaced, or named by direction in its place, execute another
    update than their contract's: refused, naming the executed transform."""
    groups = [edit(g) if g["params"][0].dim() > 1 else g for g in _derived(MUON)[2]]
    with pytest.raises(ValueError, match="executes transform: .*its rules were derived for transform: .*Orthogonal"):
        EngineOptimizer(groups)


@pytest.mark.parametrize("sphere", [False, True], ids=["derived on a sphere", "derived off it"])
def test_a_derived_group_on_another_manifold_is_refused(sphere):
    """A group whose sphere key is flipped executes another constraint than its contract's manifold: refused; the
    unflipped groups run."""
    optimizer = Sphere(MUON) if sphere else MUON
    groups = _derived(optimizer)[2]
    EngineOptimizer(groups)
    with pytest.raises(ValueError, match="executes manifold: .*its rules were derived for manifold: "):
        EngineOptimizer([{**g, "sphere": not g["sphere"], "step": "raw"} for g in groups])


@pytest.mark.parametrize("edit", [{"side": "out"}, {"out_ndim": 0}, {"group_ndim": 1}, {"transposed": True}],
                         ids=["side", "out_ndim", "group_ndim", "transposed"])
def test_a_derived_group_stored_otherwise_is_refused(edit):
    """The stored layout (which dims are rows, members, the stream side, a transpose) changes the matrix Muon
    orthogonalises or the vectors a sphere normalises: a group whose layout differs from the recorded one is refused."""
    groups = _derived(MUON)[2]
    EngineOptimizer(groups)
    with pytest.raises(ValueError, match="executes layout: .*its rules were derived for layout: "):
        EngineOptimizer([{**g, **edit} if g["params"][0].dim() > 1 else g for g in groups])


def test_a_derived_group_coupling_its_decay_otherwise_is_refused():
    """Adam's rules decay decoupled: a group with a decay whose gradient_coupled_l2 is flipped adds lambda W to the
    gradient instead, another step than the contract's coupled l2: refused."""
    groups = _derived(ADAM, base_weight_decay=0.1)[2]
    EngineOptimizer(groups)
    assert all(g["weight_decay"] > 0 and not g["gradient_coupled_l2"] for g in groups)
    with pytest.raises(ValueError, match="executes coupled l2: 'True', its rules were derived for coupled l2: 'False'"):
        EngineOptimizer([{**g, "gradient_coupled_l2": True} for g in groups])


@pytest.fixture
def user_transforms():
    """Muon's transform subclassed outside the engine: keyed "mine@1", keyed "mine@2" and unkeyed (registered for
    this test only)."""
    orthogonal = type(MUON.transform)
    with mock.patch.object(calculus, "_TRANSFORMS", list(calculus._TRANSFORMS)):
        yield {name: dataclasses.dataclass(frozen=True)(type(name, (orthogonal,), body)) for name, body in (
            ("Mine", {"contract_key": "mine@1"}), ("Other", {"contract_key": "mine@2"}), ("Bare", {}))}


def test_a_user_transform_runs_only_under_its_recorded_key(user_transforms):
    """Rules derived for a keyed user transform run it; a transform of another key is refused naming both keys, and
    an unkeyed one is refused as undeclared (`contract.UndeclaredContract`), not executed unchecked."""
    groups = _derived(Chain(user_transforms["Mine"](), "mine"))[2]
    EngineOptimizer(groups)
    with pytest.raises(ValueError, match="executes transform: .*mine@2.*its rules were derived for transform: .*mine@1"):
        EngineOptimizer([{**g, "transform": user_transforms["Other"]()} for g in groups])
    with pytest.raises(UndeclaredContract, match="cannot record a .*Bare"):
        EngineOptimizer([{**g, "transform": user_transforms["Bare"]()} for g in groups])


@pytest.mark.parametrize("edit, refusal", [({"sphere": True, "step": "raw"}, "executes manifold: "),
                                           ({"eps": None}, "carries no eps"), ({"eps": -1e-8}, "not ≥ 0"),
                                           ({"eps": float("nan")}, "not ≥ 0"),
                                           ({"gradient_coupled_l2": True}, "executes coupled l2: 'True'")],
                         ids=["manifold", "eps", "negative eps", "nan eps", "coupled l2"])
def test_a_refused_added_group_is_not_added(edit, refusal):
    """A group refused by add_param_group leaves the optimizer as it was: its parameter in no group, unmoved by
    step()."""
    model, _, groups = _derived(ADAM, base_weight_decay=0.1)
    added = next(g for g in groups if g["params"][0].dim() > 1)
    optimizer = EngineOptimizer([g for g in groups if g is not added])
    before = [dict(g) for g in optimizer.param_groups]
    with pytest.raises(ValueError, match=refusal):
        optimizer.add_param_group({**added, **edit})
    assert optimizer.param_groups == before
    weight = added["params"][0].detach().clone()
    _train(model, optimizer, 1, 0)
    assert torch.equal(added["params"][0], weight) and added["params"][0] not in optimizer.state


def test_a_refused_stiefel_group_leaves_its_parameter_unprojected():
    """A stiefel group refused after its projection is computed (another of its parameters is zero) is not added and
    projects none of its parameters."""
    gaussian, zero = torch.nn.Parameter(torch.randn(4, 6)), torch.nn.Parameter(torch.zeros(4, 6))
    kept = gaussian.detach().clone()
    optimizer = EngineOptimizer([{"optimizer": MUON, "params": [torch.nn.Parameter(torch.randn(3))], "lr": 0.01,
                                  "betas": (0.9, 0.99), "eps": 1e-8, "transform": ADAM.transform}])
    with pytest.raises(UnsupportedMeasurementError, match="stiefel needs a nonzero init"):
        optimizer.add_param_group({"optimizer": MUON, "params": [gaussian, zero], "transform": MUON.transform,
                                   "betas": (0.9, 0.99), "eps": 1e-8, "lr": 0.01, "sphere": True, "constraint": "stiefel"})
    assert len(optimizer.param_groups) == 1 and torch.equal(gaussian, kept)


def test_a_constraint_with_no_torch_execution_is_refused():
    """Rules derived for a constraint the executor cannot run (one outside the engine) are refused as such."""
    groups = _derived(Sphere(MUON))[2]
    foreign = [{**g, "contract": tuple("manifold: 'user.Mine()'" if i.startswith("manifold: ") else i
                                       for i in g["contract"])} for g in groups]
    with pytest.raises(UnsupportedMeasurementError, match="a constraint with no torch execution"):
        EngineOptimizer(foreign)


def test_a_momentum_derived_for_runs_and_one_a_transform_lacks_is_allowed():
    """Derived with ``with_settings(momentum=0.5)``, the groups run momentum 0.5; Adam has no momentum field, so a
    momentum leaves its transform as derived."""
    slow = MUON.with_settings(momentum=0.5)
    _, _, groups = _derived(slow)
    matrices = [g["transform"] for g in EngineOptimizer(groups).param_groups if g["params"][0].dim() > 1]
    assert matrices and all(t == with_settings(MUON.transform, momentum=0.5) for t in matrices)
    _, _, groups = _derived(ADAM)
    adam = EngineOptimizer(groups, momentum=0.5)
    assert [g["transform"] for g in adam.param_groups] == [g["transform"] for g in groups]


def test_a_hand_built_group_still_takes_a_momentum():
    """No contract, no derived coefficients: the momentum is the group's own setting."""
    group = {"optimizer": MUON, "params": [torch.nn.Parameter(torch.randn(4, 6))], "transform": MUON.transform,
             "betas": (0.9, 0.99), "lr": 0.01, "eps": 1e-8}
    assert EngineOptimizer([group], momentum=0.5).param_groups[0]["transform"] == with_settings(MUON.transform,
                                                                                                momentum=0.5)


def test_a_state_saved_under_another_contract_is_refused():
    """Saved under Adam-derived groups, loaded into SGD-derived groups of the same parameters: refused, the
    destination unchanged."""
    adam_model, _, adam_groups = _derived(ADAM)
    adam = EngineOptimizer(adam_groups)
    _train(adam_model, adam, 2, 0)
    _, _, sgd_groups = _derived(SGD)
    sgd = EngineOptimizer(sgd_groups)
    before = [dict(g) for g in sgd.param_groups]
    with pytest.raises(ValueError, match="resumes only groups of its own optimizer contract"):
        sgd.load_state_dict(adam.state_dict())
    assert sgd.param_groups == before and not sgd.state


@pytest.mark.parametrize("saved_by_hand", [True, False], ids=["hand-built saved", "derived saved"])
def test_a_state_with_a_contract_on_one_side_only_is_refused(saved_by_hand):
    _, _, groups = _derived(ADAM)
    hand = EngineOptimizer([{key: value for key, value in g.items() if key != "contract"} for g in groups])
    derived = EngineOptimizer(groups)
    source, destination = (hand, derived) if saved_by_hand else (derived, hand)
    with pytest.raises(ValueError, match="carries no contract"):
        destination.load_state_dict(source.state_dict())


@pytest.mark.parametrize("optimizer, edit", [
    (Sphere(MUON), {"sphere": False, "step": "raw"}), (MUON, {"side": "out"}), (MUON, {"transposed": True}),
    (MUON, {"out_ndim": 0}), (ADAM, {"gradient_coupled_l2": True})],
    ids=["sphere", "side", "transposed", "out_ndim", "coupled l2"])
def test_a_saved_state_tampered_under_its_contract_is_refused(optimizer, edit):
    """A saved matrix group whose layout, constraint or coupling is edited, its contract kept, would execute another
    step than its contract's once loaded: refused, the optimizer unchanged and stepping as an untouched twin."""
    model, _, groups = _derived(optimizer, base_weight_decay=None if optimizer is not ADAM else 0.1)
    live = EngineOptimizer(groups)
    twin_model, _, twin_groups = _derived(optimizer, base_weight_decay=None if optimizer is not ADAM else 0.1)
    twin = EngineOptimizer(twin_groups)
    for m, o in ((model, live), (twin_model, twin)):
        _train(m, o, 2, 0)
    state = live.state_dict()
    tampered = [i for i, g in enumerate(live.param_groups) if g["params"][0].dim() > 1]
    for i in tampered:
        state["param_groups"][i].update(edit)
    before, moments = [dict(g) for g in live.param_groups], live.state_dict()["state"]
    with pytest.raises(ValueError, match="executes .*its rules were derived for "):
        live.load_state_dict(state)
    assert live.param_groups == before
    assert all(torch.equal(v, moments[k][n]) for k, s in live.state_dict()["state"].items() for n, v in s.items()
               if isinstance(v, torch.Tensor))
    for m, o in ((model, live), (twin_model, twin)):
        _train(m, o, 1, 1)
    for k, p in model.params.items():
        assert torch.equal(p, twin_model.params[k]), k


def test_a_state_saved_under_the_same_contract_resumes_exactly():
    """Four steps uninterrupted == two, save (torch.save, weights_only load), a fresh model and optimizer, two more."""
    whole_model, _, groups = _derived(ADAM)
    whole = EngineOptimizer(groups)
    _train(whole_model, whole, 2, 0)
    _train(whole_model, whole, 2, 1)
    first_model, _, groups = _derived(ADAM)
    first = EngineOptimizer(groups)
    _train(first_model, first, 2, 0)
    buffer = io.BytesIO()
    torch.save({"params": {k: p.detach() for k, p in first_model.params.items()}, "opt": first.state_dict()}, buffer)
    saved = torch.load(io.BytesIO(buffer.getvalue()), weights_only=True)
    resumed_model, _, groups = _derived(ADAM, seed=1)
    with torch.no_grad():
        for k, p in resumed_model.params.items():
            p.copy_(saved["params"][k])
    resumed = EngineOptimizer(groups)
    resumed.load_state_dict(saved["opt"])
    _train(resumed_model, resumed, 2, 1)
    for k, p in whole_model.params.items():
        assert torch.equal(p, resumed_model.params[k]), k


def _executed_contracts(model, groups):
    geometry = param_geometry(model.graph)
    return [update_contract(g["optimizer"], model.graph.params[g["name"].rsplit("__", 1)[0]],
                            geometry[g["name"].rsplit("__", 1)[0]]).update + (layout_item(g),) for g in groups]


def test_calculus_transfer_derives_for_the_descriptor_it_runs():
    """The experiment's groups are param_groups' of the descriptor it runs (`configured`): each carries the contract
    of the update it executes."""
    model, groups = calculus_transfer.build("shampoo", 0.25, 1e-3, 0, precondition_every=5, device="cpu")
    executed = calculus_transfer.configured("shampoo", 5)
    assert all(g["optimizer"] == executed for g in groups)
    assert [g["contract"] for g in groups] == _executed_contracts(model, groups)
    assert all(g["transform"] == executed.transform_for(model.graph.params[g["name"].rsplit("__", 1)[0]],
                                                        param_geometry(model.graph)[g["name"].rsplit("__", 1)[0]])
               for g in groups)


def _l2_training():
    from fractions import Fraction
    from tensor_engine import Mono, TrainingScale
    return TrainingScale(Mono.of(tokens="-1/2"), axis_ranges=(("batch", 2, 8), ("tokens", 4096, 16384)),
                         mean_noise_ratio=1, duration_exponent=Fraction(-1, 2))


@pytest.mark.parametrize("resume", [False, True], ids=["admit", "resume"])
@pytest.mark.parametrize("stock_class, decay, name, edit", [
    (torch.optim.AdamW, 0., "g", {"weight_decay": .1}), (torch.optim.AdamW, .1, "g", {"weight_decay": 0.}),
    (torch.optim.AdamW, 0., "v.weight", {"lr": 0.}), (torch.optim.Adam, .1, "g", {"weight_decay": 0.})],
    ids=["add-decay", "drop-decay", "zero-lr", "drop-coupled"])
def test_motion_contract_survives_group_edits(stock_class, decay, name, edit, resume):
    """The gain's first gradient is zero: only decay can move it. The readout must step in either case."""
    from tests.test_onset_motion import Delayed

    torch.manual_seed(4)
    x = torch.randn(2, 3)

    def build(w):
        return Delayed(w, activate=bool(decay))

    model = build(4)
    coupled = stock_class is torch.optim.Adam
    traced = trace(build, lambda m: (x,), (4, 8), {"x": "BF"}, objective=CROSS_ENTROPY,
                   scale_bases={"batch": 2, "tokens": 4096} if coupled else None)
    stock = stock_class([{"params": [model.g], "weight_decay": decay},
                         {"params": [model.z.weight, model.v.weight], "weight_decay": 0.}], lr=.1)
    reading = read_optimizer(stock, traced, model)
    desc = reading.optimizer
    d = derive_for(traced.graph, desc)
    rules = parameterize(d, desc, training=_l2_training() if coupled else None)
    traced.apply_multipliers(model, rules, traced.bases)
    groups = traced.param_groups(model, rules, traced.bases, optimizer=desc, reference=traced.bases, **reading.bases)
    indices = {traced.engine_name(g["name"]): i for i, g in enumerate(groups)}
    gain, readout = (groups[indices[n]]["params"][0] for n in ("g", "v.weight"))
    if coupled:
        from tensor_engine.nondegeneracy import onset_of
        assert groups[indices["g"]]["gradient_coupled_l2"] and onset_of(d).moved["g"] == 1
    live = EngineOptimizer(groups)
    live.load_state_dict(live.state_dict())
    feature, v = model.feature(x), readout.detach().clone()
    torch.nn.functional.cross_entropy(model(x), torch.tensor([1, 1])).backward()
    assert not gain.grad.any() and readout.grad.any()
    live.step()
    assert not torch.equal(readout, v)
    assert torch.equal(feature, model.feature(x)) is not bool(decay)

    index = indices[name]
    if resume:
        state = live.state_dict()
        state["param_groups"][index].update(edit)
        before = [dict(g) for g in live.param_groups]
        with pytest.raises(ValueError, match="onset requires"):
            live.load_state_dict(state)
        assert live.param_groups == before
    else:
        with pytest.raises(ValueError, match="onset requires"):
            EngineOptimizer([{**g, **edit} if i == index else g for i, g in enumerate(groups)])


@pytest.mark.parametrize("decay", [0., .1])
def test_module_conformance_respects_stock_decay(decay, monkeypatch):
    class MLP(torch.nn.Module):
        def __init__(self, width):
            super().__init__()
            self.a = torch.nn.Linear(8, width, bias=False)
            self.b = torch.nn.Linear(width, 2, bias=False)

        def forward(self, x):
            return self.b(torch.tanh(self.a(x)))

    def example(model):
        return (torch.randn(4, 8),)

    traced = trace(MLP, example, (4, 8), {"x": "BF"}, objective=CROSS_ENTROPY)
    model = MLP(4)
    stock = torch.optim.AdamW(model.parameters(), weight_decay=decay)
    desc = read_optimizer(stock, traced, model).optimizer
    d = derive_for(traced.graph, desc)
    rules = parameterize(d, desc)
    step, executed = EngineOptimizer.step, set()

    def record(opt):
        for g in opt.param_groups:
            name = traced.engine_name(g["name"])
            assert g["contract"][:-1] == rules[name].contract.update
            assert bool(g["weight_decay"]) == bool(decay)
            executed.add(name)
        return step(opt)

    monkeypatch.setattr(EngineOptimizer, "step", record)
    result = validate.module_conformance(MLP, example, traced, d, rules, desc, ratios=(1, 2, 4), seeds=1)
    assert isinstance(result, validate.ModuleConformance) and executed == set(rules)
    measured = validate.measured(result["width"])
    for name in executed:
        assert ("update", name) in measured and ("decay", name) not in measured
        assert "contract" in result.unchecked["width"]["decay", name]


def _coupled_groups(declared, **rule_edits):
    from tensor_engine.torch_bridge import param_groups as render

    desc = Chain(ADAM.transform, gradient_coupled_l2=True, coupled_decay=declared)
    graph = M.mlp(biases=False)
    rule = parameterize(derive_for(graph, desc), desc, training=_l2_training())["W_h1"]
    return render({"W_h1": torch.nn.Parameter(torch.ones(4, 4))}, {"W_h1": dataclasses.replace(rule, **rule_edits)},
                  {"width": 1, "batch": 1, "tokens": 1}, .1, 1e-8, optimizer=desc, graph=graph,
                  base_betas=(.9, .99), base_weight_decay=declared)


def test_coupled_motion_requires_effective_decay_even_with_the_declared_base():
    """Dropping the coefficient keeps the contract and the declared base lambda but renders no decay."""
    assert _coupled_groups(.1)[0]["weight_decay"] > 0
    with pytest.raises(ValueError, match="onset requires"):
        _coupled_groups(.1, weight_decay=None)


@pytest.mark.parametrize("declared", [None, 0, -0.0])
def test_coupling_without_positive_lambda_does_not_require_motion(declared):
    live = EngineOptimizer(_coupled_groups(declared))
    live.load_state_dict(live.state_dict())
    assert live.param_groups[0]["weight_decay"] == 0


def test_module_conformance_probes_only_the_class_with_unconstrained_decay(monkeypatch):
    from tensor_engine.param_geometry import both_fans_grow, fixed_fan_in, fixed_fan_out

    class Mixed(torch.nn.Module):
        def __init__(self, width):
            super().__init__()
            self.up = torch.nn.Linear(8, width, bias=False)
            self.hidden = torch.nn.Linear(width, width, bias=False)
            self.down = torch.nn.Linear(width, 2, bias=False)

        def forward(self, x):
            return self.down(torch.tanh(self.hidden(torch.tanh(self.up(x)))))

    def example(model):
        return (torch.randn(4, 8),)

    desc = calculus.Assignment([(fixed_fan_in, Chain(ADAM.transform, decoupled_decay=True), None),
                                (both_fans_grow, ADAM, None),
                                (fixed_fan_out, Chain(ADAM.transform, decoupled_decay=False), None)], "mixed")
    traced = trace(Mixed, example, (4, 8), {"x": "BF"}, objective=CROSS_ENTROPY)
    d = derive_for(traced.graph, desc)
    rules = parameterize(d, desc)
    step, executed = EngineOptimizer.step, {}

    def record(opt):
        for g in opt.param_groups:
            name = traced.engine_name(g["name"])
            assert g["contract"][:-1] == rules[name].contract.update
            executed.setdefault(name, set()).add(bool(g["weight_decay"]))
        return step(opt)

    monkeypatch.setattr(EngineOptimizer, "step", record)
    result = validate.module_conformance(Mixed, example, traced, d, rules, desc, ratios=(1, 2, 4), seeds=1)
    assert executed == {"up.weight": {True}, "hidden.weight": {False, True}, "down.weight": {False}}
    assert {n for q, n in validate.measured(result["width"]) if q == "decay"} == {"hidden.weight"}
    for name in ("up.weight", "down.weight"):
        assert "contract" in result.unchecked["width"]["decay", name]
