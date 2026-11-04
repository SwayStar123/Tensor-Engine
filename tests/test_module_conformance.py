"""Conformance of rules on ordinary frontend modules, rather than GraphModel."""
from dataclasses import replace
from functools import partial
from types import MethodType, SimpleNamespace

import pytest
import torch
import torch.nn.functional as F
from torch import nn

from tensor_engine import ADAM, Mono, derive, parameterize
from tensor_engine.errors import FrontendError
from tensor_engine.frontend import Traced, _Builder, _MULTIPLIERS, multiplier, trace
from tensor_engine.graph import Graph
from tensor_engine.torch_optim import EngineOptimizer
from tensor_engine.validate import (BASE_EPS, HeldSelection, ModuleConformance, UnsupportedMeasurementError, _change,
                                    _ModuleRecorder, _module_measure, _rms, expected_quantities, measured,
                                    module_conformance)
from tensor_engine.model_zoo.torch_models import GPT
from tensor_engine.primitives.keymask import keymask, objective


class BiaslessMLP(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.up = nn.Linear(16, width, bias=False)
        self.down = nn.Linear(width, 8, bias=False)

    def forward(self, x):
        return self.down(torch.relu(self.up(x)))


class DropoutMLP(BiaslessMLP):
    def __init__(self, width):
        super().__init__(width)
        self.dropout = nn.Dropout(0.5)

    def forward(self, x):
        return self.down(self.dropout(torch.relu(self.up(x))))


EXAMPLE = lambda model: (torch.randn(8, 16),)  # noqa: E731


def _case():
    traced = trace(BiaslessMLP, EXAMPLE, (16, 32), {"x": "BF"})
    derivation = derive(traced.graph)
    return traced, derivation, parameterize(derivation, ADAM)


GPT_EXAMPLE = lambda model: (torch.randint(0, 64, (2, 8)),)  # noqa: E731


def _gpt_case():
    def build(width, depth):
        model = GPT(width, n_layer=depth, block_size=8)
        for module in model.modules():
            if getattr(module, "bias", None) is not None:
                module.register_parameter("bias", None)
        return model

    traced = trace(build, GPT_EXAMPLE, None, {"idx": "BT"}, axes={"width": (16, 32), "depth": (1, 2)})
    derivation = derive(traced.graph)
    return build, traced, derivation, parameterize(derivation, ADAM)


def _recording_betas(monkeypatch) -> list:
    """The betas of every group the measurement's optimizers execute."""
    import tensor_engine.validate as validate
    seen = []

    class Recording(EngineOptimizer):
        def __init__(self, groups, **options):
            groups = list(groups)
            seen.extend(tuple(group["betas"]) for group in groups)
            super().__init__(groups, **options)
    monkeypatch.setattr(validate, "EngineOptimizer", Recording)
    return seen


def test_module_conformance_steps_at_the_given_betas(monkeypatch):
    """The executed steps take the caller's betas (two steps: an Adam step after the first reads them)."""
    seen = _recording_betas(monkeypatch)
    traced, derivation, rules = _case()
    module_conformance(BiaslessMLP, EXAMPLE, traced, derivation, rules, ADAM, seeds=1, steps=2, base_betas=(0.5, 0.75))
    assert seen and set(seen) == {(0.5, 0.75)}


def test_graph_measurement_steps_at_the_given_betas(monkeypatch):
    """`measure` steps the graph at the caller's betas."""
    from tensor_engine.model_zoo.models import mlp
    from tensor_engine.validate import measure
    seen = _recording_betas(monkeypatch)
    measure(mlp(depth=1), ADAM, "width", (1, 2), {"in": 8, "hidden": 16, "out": 4}, {}, seq=2, batch=2, seeds=1,
            step=2, base_betas=(0.5, 0.75))
    assert seen and set(seen) == {(0.5, 0.75)}


@pytest.mark.slow
def test_user_module_conformance_small_frontend_model():
    traced, derivation, rules = _case()
    checks = module_conformance(BiaslessMLP, EXAMPLE, traced, derivation, rules, ADAM, seeds=8)
    assert checks["width"]
    assert expected_quantities(traced.graph) <= measured(checks["width"])
    assert not [str(check) for check in checks["width"] if check.exceeds(0.4)]


class AffineMLP(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.up, self.norm, self.down = nn.Linear(16, width), nn.LayerNorm(width), nn.Linear(width, 8)

    def forward(self, x):
        return self.down(self.norm(self.up(x)))


def test_module_lowering_internals_are_listed_unobservable():
    """A module lowered to several ops (a biased Linear, an affine LayerNorm) is observed at its output only: the
    intermediates fail explicitly, or are listed with ``allow_unobservable``, and everything else is measured."""
    traced = trace(AffineMLP, EXAMPLE, (16, 32), {"x": "BF"})
    derivation = derive(traced.graph)
    rules = parameterize(derivation, ADAM)
    with pytest.raises(UnsupportedMeasurementError, match="up.weight"):
        module_conformance(AffineMLP, EXAMPLE, traced, derivation, rules, ADAM, seeds=1)
    result = module_conformance(AffineMLP, EXAMPLE, traced, derivation, rules, ADAM, seeds=1, allow_unobservable=True)
    hidden = {(u.quantity, u.name) for u in result.unobservable}
    assert hidden == {(q, name) for q in ("forward", "grad", "delta") for name in ("up.weight", "norm.weight",
                                                                                  "down.weight")}
    assert {u.reason for u in result.unobservable if u.name == "up.weight"} == {"internal to the lowering of up"}
    assert expected_quantities(traced.graph) - hidden <= measured(result["width"])


@pytest.mark.slow
def test_user_module_conformance_reports_unobservable_attention_intermediates():
    build, traced, derivation, rules = _gpt_case()
    with pytest.raises(UnsupportedMeasurementError, match="scaled_dot_product_attention_(scores|probs)"):
        module_conformance(build, GPT_EXAMPLE, traced, derivation, rules, ADAM,
                           ratios=(4, 8, 16), seeds=1)


@pytest.mark.slow
def test_user_module_conformance_lists_unobservable_attention_intermediates_when_allowed():
    build, traced, derivation, rules = _gpt_case()
    result = module_conformance(build, GPT_EXAMPLE, traced, derivation, rules, ADAM,
                                ratios=(4, 8, 16), seeds=1, allow_unobservable=True)
    prefix = "scaled_dot_product_attention_"
    listed = {(u.quantity, u.name) for u in result.unobservable}
    assert listed == {(quantity, prefix + part) for quantity in ("forward", "grad", "delta")
                      for part in ("scores", "probs")}
    assert {u.op for u in result.unobservable} == {"contract", "softmax"}      # SDPA's scores and probabilities only
    assert all(u.axis in result and u.reason for u in result.unobservable)
    assert not measured(result["width"]) & listed


class AuxiliaryObjective(nn.Module):
    """A readout `aux` trained only by an `objective`-marked output, as a top-k indexer is."""

    def __init__(self, width):
        super().__init__()
        self.up = nn.Linear(16, width, bias=False)
        self.aux = nn.Linear(width, 8, bias=False)
        self.down = nn.Linear(width, 8, bias=False)

    def forward(self, x):
        h = torch.relu(self.up(x))
        objective(self.aux(h.detach()))
        return self.down(h)


def test_module_conformance_trains_objective_marked_outputs():
    traced = trace(AuxiliaryObjective, EXAMPLE, (16, 32), {"x": "BF"})
    derivation = derive(traced.graph)
    checks = module_conformance(AuxiliaryObjective, EXAMPLE, traced, derivation, parameterize(derivation, ADAM), ADAM,
                                seeds=1)["width"]
    assert expected_quantities(traced.graph) <= measured(checks)
    assert {c.name for c in checks if c.quantity == "param"} >= {"aux.weight"}


class SharedHeadsAttention(nn.Module):
    """SDPA with one key / value head shared by every query head: layout steps and a broadcast around the kernel."""

    def __init__(self, width):
        super().__init__()
        self.heads = width // 8
        self.q = nn.Linear(16, width, bias=False)
        self.k = nn.Linear(16, 8, bias=False)
        self.v = nn.Linear(16, 8, bias=False)
        self.out = nn.Linear(width, 8, bias=False)

    def forward(self, x):
        B, T, _ = x.shape
        q = self.q(x).view(B, T, self.heads, 8).transpose(1, 2)
        y = F.scaled_dot_product_attention(q, self.k(x)[:, None], self.v(x)[:, None], is_causal=True, enable_gqa=True)
        return self.out(y.transpose(1, 2).reshape(B, T, -1))


SDPA_EXAMPLE = lambda model: (torch.randn(2, 6, 16),)  # noqa: E731
SDPA = "scaled_dot_product_attention_"


def test_layout_steps_of_a_fused_attention_are_measured_and_only_its_internals_and_copy_gradients_are_unobservable():
    traced = trace(SharedHeadsAttention, SDPA_EXAMPLE, (16, 32), {"x": "BTF"})
    derivation = derive(traced.graph)
    result = module_conformance(SharedHeadsAttention, SDPA_EXAMPLE, traced, derivation, parameterize(derivation, ADAM),
                                ADAM, seeds=1, allow_unobservable=True)
    listed = {(u.quantity, u.name) for u in result.unobservable}
    assert listed == {(q, SDPA + part) for q in ("forward", "grad", "delta") for part in ("scores", "probs")} | {
        ("grad", SDPA + "key_shared"), ("grad", SDPA + "value_shared")}
    assert {u.op for u in result.unobservable} == {"contract", "softmax", "expand"}
    checks = measured(result["width"])
    for name in ("key", "value"):
        for step in ("singletons", "canonical"):
            assert {(q, f"{SDPA}{name}_{step}") for q in ("forward", "grad", "delta")} <= checks
        assert {("forward", f"{SDPA}{name}_shared"), ("delta", f"{SDPA}{name}_shared")} <= checks


class SharedKeyTwice(SharedHeadsAttention):
    """The shared key is read by two attention calls: its node's gradient sums two consumers."""

    def forward(self, x):
        B, T, _ = x.shape
        q = self.q(x).view(B, T, self.heads, 8).transpose(1, 2)
        k = self.k(x)[:, None]
        y = F.scaled_dot_product_attention(q, k, self.v(x)[:, None], is_causal=True, enable_gqa=True)
        y = y + F.scaled_dot_product_attention(q, k, k, is_causal=True, enable_gqa=True)
        return self.out(y.transpose(1, 2).reshape(B, T, -1))


class SharedKeyAlsoOutput(SharedHeadsAttention):
    """The shared key is also a loss input: an engine-invisible second use of its node."""

    def forward(self, x):
        B, T, _ = x.shape
        q = self.q(x).view(B, T, self.heads, 8).transpose(1, 2)
        k = self.k(x)[:, None]
        y = F.scaled_dot_product_attention(q, k, self.v(x)[:, None], is_causal=True, enable_gqa=True)
        return self.out(y.transpose(1, 2).reshape(B, T, -1)), k


def _projection_values(cls, name):
    """The measured values at three widths, and the output of projection ``name`` at each width's three passes."""
    captured = []

    def build(width):
        model = cls(width)

        def keep(module, inputs, output):
            if output.requires_grad:
                output.retain_grad()
            captured.append(output)
        getattr(model, name).register_forward_hook(keep)
        return model

    traced = trace(cls, SDPA_EXAMPLE, (16, 32), {"x": "BTF"})
    derivation = derive(traced.graph)
    values = _module_measure(build, SDPA_EXAMPLE, traced, derivation, parameterize(derivation, ADAM), ADAM, "width",
                             (1, 2, 4), base_lr=1e-3, base_eps=BASE_EPS, base_betas=(0.9, 0.99), seeds=1, steps=1,
                             device="cpu")
    return traced, values, [captured[i:i + 3] for i in range(0, len(captured), 3)]    # per width: probe, step, after


def test_aliased_layout_steps_measure_the_values_of_the_tensor_they_hold():
    traced, values, passes = _projection_values(SharedHeadsAttention, "k")
    exact = {"singletons": ("forward", "grad", "delta"), "canonical": ("forward", "grad", "delta"),
             "shared": ("forward", "delta")}
    uses = SDPA_EXAMPLE(None)[0][..., 0].numel()   # the probe steps the mean loss; its gradient is reported x B T
    for (probe, _, after), measured_values in zip(passes, values.values()):
        expected = {"forward": _rms([probe]), "grad": uses * _rms([probe.grad], [probe]),
                    "delta": _rms([after - probe.detach()])}
        assert {key for key in measured_values if "_key_" in key[1]} == {
            (quantity, f"{SDPA}key_{step}") for step, quantities in exact.items() for quantity in quantities}
        for (quantity, name), value in measured_values.items():
            if "_key_" in name:
                assert value == pytest.approx(expected[quantity], rel=1e-5)


class ShiftedActivation(nn.Module):
    """The cosine is computed as a shifted copy of its input: `up + pi/2` is a layout step with an offset."""

    def __init__(self, width):
        super().__init__()
        self.up = nn.Linear(16, width, bias=False)
        self.down = nn.Linear(width, 8, bias=False)

    def forward(self, x):
        return self.down(torch.cos(self.up(x)))


def test_an_offset_step_is_measured_through_its_node_by_change_and_gradient_but_not_by_value():
    traced = trace(ShiftedActivation, EXAMPLE, (16, 32), {"x": "BF"})
    shifted = "cos_shift"
    assert traced.layout_nodes == {shifted: "up"}
    assert {key for key in traced.unobservable if key[1] == shifted} == {("forward", shifted)}
    derivation = derive(traced.graph)
    values = _module_measure(ShiftedActivation, EXAMPLE, traced, derivation, parameterize(derivation, ADAM), ADAM,
                             "width", (1, 2, 4), base_lr=1e-3, base_eps=BASE_EPS, base_betas=(0.9, 0.99), seeds=1,
                             steps=1, device="cpu")
    held = next(name for name, node in traced.tensor_nodes.items() if node == "up")
    for measured_values in values.values():
        assert ("forward", shifted) not in measured_values
        for quantity in ("grad", "delta"):
            assert measured_values[quantity, shifted] == pytest.approx(measured_values[quantity, held], rel=1e-5)


class SharedKeyWithShapeReads(SharedHeadsAttention):
    """Reads of the key's shape and a detached copy are not consumers of its gradient."""

    def forward(self, x):
        B, T, _ = x.shape
        q = self.q(x).view(B, T, self.heads, 8).transpose(1, 2)
        k = self.k(x)[:, None]
        k.size(-1)
        k.detach()
        y = F.scaled_dot_product_attention(q, k, self.v(x)[:, None], is_causal=True, enable_gqa=True)
        return self.out(y.transpose(1, 2).reshape(B, T, -1))


def test_only_gradient_carrying_users_make_a_node_gradient_shared():
    traced, values, _ = _projection_values(SharedKeyWithShapeReads, "k")
    assert ("grad", SDPA + "key_canonical") not in traced.unobservable
    assert all(("grad", SDPA + "key_canonical") in measured_values for measured_values in values.values())


@pytest.mark.parametrize("cls", [SharedKeyTwice, SharedKeyAlsoOutput])
def test_a_layout_tensor_of_a_node_with_two_consumers_has_no_measured_gradient(cls):
    traced, values, passes = _projection_values(cls, "k")
    for name in (SDPA + "key_singletons", SDPA + "key_canonical", SDPA + "key_shared"):
        assert ("grad", name) in traced.unobservable
        for (probe, _, _), measured_values in zip(passes, values.values()):
            assert ("grad", name) not in measured_values
            assert measured_values["forward", name] == pytest.approx(_rms([probe]), rel=1e-5)
    assert ("grad", SDPA + "value_canonical") not in traced.unobservable


def test_a_layout_step_aliases_its_node_only_for_the_quantities_it_keeps_exactly():
    g = Graph()
    f, half, copies = g.dim("f"), g.dim("half"), g.dim("copies")
    x = g.input("x", (f,))
    reshaped = g.reshape(x, (f,), "reshaped")
    cut = g.slice(x, (half,), "cut", select={"f": (0, 0.5)})
    scaled = g.scale(x, Mono.of(width="-1/2"), "scaled")
    shifted = g.offset(x, "shifted", value=0.7)
    repeated = g.expand(x, (copies, f), "repeated")
    builder = SimpleNamespace(traced=SimpleNamespace(tensor_nodes={"x": "node_x"}, layout_nodes={}, unobservable={}))
    builder.hide = partial(_Builder.hide, builder)
    for op in g.ops:
        _Builder.alias_layout(builder, op)
    hidden = {name: {q for q in ("forward", "grad", "delta") if (q, name) in builder.traced.unobservable}
              for name in builder.traced.layout_nodes}
    assert hidden == {reshaped.name: set(), shifted.name: {"forward"}, repeated.name: {"grad"}}
    assert all(node == "node_x" for node in builder.traced.layout_nodes.values())
    assert cut.name not in builder.traced.layout_nodes and scaled.name not in builder.traced.layout_nodes


def test_an_unmapped_measurable_quantity_still_raises_when_unobservable_is_allowed():
    traced, derivation, rules = _case()
    hidden = next(op.output.name for op in traced.graph.ops if op.kind == "linear" and op.param.name == "up.weight")
    unmapped = replace(traced, tensor_nodes={k: v for k, v in traced.tensor_nodes.items() if k != hidden})
    assert hidden not in unmapped.unobservable
    with pytest.raises(UnsupportedMeasurementError, match=hidden):
        module_conformance(BiaslessMLP, EXAMPLE, unmapped, derivation, rules, ADAM, seeds=1, allow_unobservable=True)


def test_module_conformance_result_starts_without_unobservable_quantities():
    assert ModuleConformance().unobservable == []


class TopKAttention(nn.Module):
    """Attention over the top-2 keys of a selector that its own objective trains (the selection moves on a step)."""

    def __init__(self, width):
        super().__init__()
        self.q = nn.Linear(16, width, bias=False)
        self.k = nn.Linear(16, width, bias=False)
        self.v = nn.Linear(16, width, bias=False)
        self.index_q = nn.Linear(16, 8, bias=False)
        self.index_k = nn.Linear(16, 8, bias=False)
        self.out = nn.Linear(width, 8, bias=False)

    def forward(self, x):
        scores = self.q(x) @ self.k(x).transpose(-1, -2) * 0.1
        index = objective(self.index_q(x.detach()) @ self.index_k(x.detach()).transpose(-1, -2))
        scores = keymask(scores, "topk", count=2, selector=index)
        return self.out(F.softmax(scores, dim=-1) @ self.v(x))


def test_module_conformance_holds_each_top_k_selection_fixed_through_the_measured_step(monkeypatch):
    example = lambda model: (torch.randn(2, 6, 16),)  # noqa: E731
    traced = trace(TopKAttention, example, (16, 32), {"x": "BTF"})
    derivation = derive(traced.graph)
    draws = []
    mask = HeldSelection.mask

    def spy(self, draw):
        used = mask(self, draw)
        draws.append((used, draw()))                                # (the selection used, the one drawn afresh)
        return used

    monkeypatch.setattr(HeldSelection, "mask", spy)
    module_conformance(TopKAttention, example, traced, derivation, parameterize(derivation, ADAM), ADAM, seeds=1)
    assert len(draws) == 3 * 3                                      # probe, step, after for each of three ratios
    moved = False
    for probe, step, after in (draws[i:i + 3] for i in range(0, len(draws), 3)):
        assert (step[0] == probe[0]).all() and (after[0] == probe[0]).all()
        moved |= bool((step[1] != probe[0]).any() or (after[1] != probe[0]).any())
    assert moved, "no selection moved: the test would not tell holding from redrawing"


def test_the_module_loss_is_the_mean_over_batch_and_positions_with_pairwise_scores_counting_queries():
    traced = trace(TopKAttention, SDPA_EXAMPLE, (16, 32), {"x": "BTF"})
    model = TopKAttention(16)
    recorder = _ModuleRecorder(model, traced.stacks)
    out = recorder.run(*SDPA_EXAMPLE(model))
    roles_at = {recorder.positions[node]: roles for node, roles in traced.loss_roles.items()}
    (index,) = recorder.objectives
    assert traced.loss_roles[index] == ("batch", "pos", "key")
    assert recorder.rows(roles_at) == (2, 6)
    scores = recorder.values[index]
    total = out.sum() + scores[~torch.isneginf(scores)].sum()
    assert recorder.loss(roles_at).item() == pytest.approx(total.item() / 12, rel=1e-6)


class FlatScores(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.q = nn.Linear(16, width, bias=False)
        self.k = nn.Linear(16, width, bias=False)

    def forward(self, x):
        return (self.q(x) @ self.k(x).transpose(-1, -2)).flatten(1)


def test_scores_with_keys_flattened_into_the_queries_have_no_loss_roles():
    """The merged axis is (query, key) pairs: neither the queries a pairwise loss averages over nor plain positions."""
    traced = trace(FlatScores, SDPA_EXAMPLE, (16, 32), {"x": "BTF"})
    assert traced.loss_roles == {}
    recorder = _ModuleRecorder(FlatScores(16), traced.stacks)
    recorder.run(*SDPA_EXAMPLE(None))
    with pytest.raises(ValueError, match="no traced axis roles"):
        recorder.rows({})


def _topk(selector):
    return keymask(torch.zeros(1, 3), "topk", count=1, selector=selector)


UP, DOWN = torch.tensor([[0.0, 1.0, 2.0]]), torch.tensor([[2.0, 1.0, 0.0]])


def test_held_selection_replays_the_first_draw_and_checks_every_pass_count():
    with HeldSelection() as held:
        drawn = _topk(UP)
        held.rewind()
        assert torch.equal(_topk(DOWN), drawn)
        held.rewind()
        with pytest.raises(RuntimeError, match="more top-k keymask calls"):
            _topk(DOWN)
            _topk(DOWN)
        held.rewind()
        assert torch.equal(_topk(DOWN), drawn)                      # the last pass is closed by leaving the block
    assert not torch.equal(_topk(DOWN), drawn)


def test_held_selection_rejects_a_final_pass_with_a_different_call_count():
    with pytest.raises(RuntimeError, match="made 0 top-k keymask calls"):
        with HeldSelection() as held:
            _topk(UP)
            held.rewind()
    with pytest.raises(RuntimeError, match="more top-k keymask calls"):
        with HeldSelection() as held:
            _topk(UP)
            held.rewind()
            _topk(UP)
            _topk(DOWN)


def test_nested_held_selections_restore_the_outer_hold():
    with HeldSelection() as outer:
        drawn = _topk(UP)
        outer.rewind()
        with HeldSelection():
            assert not torch.equal(_topk(DOWN), drawn)              # the inner hold draws for itself
        assert torch.equal(_topk(DOWN), drawn)                      # the outer hold is back
    assert not torch.equal(_topk(DOWN), drawn)


def test_masked_scores_do_not_move_and_do_not_make_the_change_nan():
    before = torch.tensor([[1.0, -torch.inf, 2.0], [-torch.inf, -torch.inf, 3.0]])
    after = before + torch.tensor([[0.5, 0.0, -0.5], [0.0, 0.0, 1.0]])
    assert _rms([_change(after, before)]) == pytest.approx(((0.25 + 0.25 + 1.0) / 3) ** 0.5)


@pytest.mark.slow
def test_user_module_conformance_never_hides_missing_checks_behind_wrong_rules():
    build, traced, derivation, wrong = _gpt_case()
    wrong = {name: replace(rule, multiplier=rule.multiplier + Mono.of(depth=-0.5))
             if name.endswith("proj.weight") else rule for name, rule in wrong.items()}
    with pytest.raises(UnsupportedMeasurementError, match="module measurement missing"):
        module_conformance(build, GPT_EXAMPLE, traced, derivation, wrong, ADAM,
                           ratios=(4, 8, 16), seeds=1)


@pytest.mark.parametrize("seeds", [0, -1, 1.5, True])
def test_user_module_conformance_requires_positive_integer_seeds(seeds):
    traced, derivation, rules = _case()
    with pytest.raises(ValueError, match="positive integer seed"):
        module_conformance(BiaslessMLP, EXAMPLE, traced, derivation, rules, ADAM, seeds=seeds)


def test_user_module_conformance_rejects_fractional_dimensions():
    traced, derivation, rules = _case()
    with pytest.raises(ValueError, match="fractional dimensions"):
        module_conformance(BiaslessMLP, EXAMPLE, traced, derivation, rules, ADAM,
                           ratios=(1, 1.1, 2))


def test_coord_check_cli_smoke(monkeypatch, capsys):
    import experiments.coord_check_frontend as cli

    monkeypatch.setitem(cli.PROBES, "mlp", type("Spec", (), {
        "build": staticmethod(BiaslessMLP), "example": staticmethod(EXAMPLE), "layouts": {"x": "BF"}})())
    monkeypatch.setattr("sys.argv", ["coord_check_frontend", "--arch", "mlp",
                                    "--widths", "7,29,56", "--seeds", "1", "--device", "cpu"])
    cli.main()
    output = capsys.readouterr().out
    assert "PASS: all 0 checks" not in output
    assert "PASS: all " in output


def test_user_module_conformance_sets_and_restores_marker_factors():
    class MarkedMLP(BiaslessMLP):
        def forward(self, x):
            return multiplier(super().forward(x), "branch")

    traced = trace(MarkedMLP, EXAMPLE, (16, 32), {"x": "BF"})
    derivation = derive(traced.graph)
    changed = replace(derivation, factors={"branch": Mono.of(width=1)})
    _MULTIPLIERS["branch"] = 17
    checks = module_conformance(MarkedMLP, EXAMPLE, traced, changed,
                                parameterize(derivation, ADAM), ADAM, seeds=1)
    assert any(check.exceeds(0.4) for check in checks["width"])
    assert _MULTIPLIERS["branch"] == 17
    _MULTIPLIERS.clear()


def test_set_multipliers_ignores_axes_used_only_by_free_module_factors():
    traced = Traced(Graph(), {"width": 4, "batch": 2}, multiplier_names=["mark"])
    _MULTIPLIERS.clear()
    traced.set_multipliers(
        {"mark": Mono.of(width=1), "unrelated_free": Mono.of(batch=1)},
        {"width": 8},
    )
    assert _MULTIPLIERS["mark"] == 2.0
    _MULTIPLIERS.clear()


@pytest.mark.slow
def test_user_module_conformance_detects_wrong_initialization():
    traced, derivation, rules = _case()
    wrong = dict(rules)
    wrong["up.weight"] = replace(wrong["up.weight"], init_std=wrong["up.weight"].init_std + Mono.of(width=1))
    checks = module_conformance(BiaslessMLP, EXAMPLE, traced, derivation, wrong, ADAM, seeds=8)
    assert any(check.exceeds(0.4) for check in checks["width"])


@pytest.mark.slow
def test_user_module_conformance_detects_wrong_width_update_exponent():
    traced, derivation, wrong = _case()
    wrong = {name: replace(rule, lr=rule.lr + Mono.of(width=1))
             if name == "up.weight" else rule for name, rule in wrong.items()}
    checks = module_conformance(BiaslessMLP, EXAMPLE, traced, derivation, wrong, ADAM,
                                ratios=(4, 8, 16), seeds=8)
    assert any(check.quantity == "delta" and check.exceeds(0.4) for check in checks["width"])


@pytest.mark.slow
def test_user_module_conformance_multiple_steps_and_explicit_cpu():
    traced, derivation, rules = _case()
    checks = module_conformance(BiaslessMLP, EXAMPLE, traced, derivation, rules, ADAM,
                                seeds=3, steps=2, device="cpu")
    assert checks["width"] and not [c for c in checks["width"] if c.exceeds(0.4)]


def test_keyword_width_build_convention_is_preserved():
    def build(*, width):
        return BiaslessMLP(width)

    traced = trace(build, EXAMPLE, None, {"x": "BF"}, axes={"width": (16, 32)})
    derivation = derive(traced.graph)
    checks = module_conformance(build, EXAMPLE, traced, derivation, parameterize(derivation, ADAM), ADAM,
                                seeds=1, device="cpu")
    assert checks["width"]


def test_keyword_module_conformance_keeps_non_build_scale_axes_fixed():
    built = []

    def build(*, width):
        built.append(width)
        return BiaslessMLP(width)

    traced = trace(build, EXAMPLE, None, {"x": "BF"}, axes={"width": (16, 32)},
                   scale_bases={"batch": 8, "tokens": 1024})
    seen_scales = []
    original_ratios = traced.ratios

    def record_ratios(self, scale, required=None):
        seen_scales.append(dict(scale))
        return original_ratios(scale, required)

    traced.ratios = MethodType(record_ratios, traced)
    derivation = derive(traced.graph)
    checks = module_conformance(build, EXAMPLE, traced, derivation,
                                parameterize(derivation, ADAM), ADAM, seeds=1)

    assert checks["width"]
    assert set(built) == {16, 32, 64}
    assert seen_scales
    assert all(scale["batch"] == 8 and scale["tokens"] == 1024 for scale in seen_scales)
    assert {scale["width"] for scale in seen_scales} == {16, 32, 64}


def test_user_module_conformance_handles_dropout_with_eval_probes():
    traced = trace(DropoutMLP, EXAMPLE, (16, 32), {"x": "BF"})
    derivation = derive(traced.graph)
    checks = module_conformance(DropoutMLP, EXAMPLE, traced, derivation,
                                parameterize(derivation, ADAM), ADAM, seeds=3, steps=2)
    assert checks["width"] and not [c for c in checks["width"] if c.exceeds(0.4)]


@pytest.mark.parametrize("groups", [2, "depthwise"])
def test_user_module_conformance_covers_grouped_convolution(groups):
    class GroupedConv(nn.Module):
        def __init__(self, width):
            super().__init__()
            count = width if groups == "depthwise" else groups
            self.conv = nn.Conv2d(width, width, 3, padding=1, groups=count, bias=False)

        def forward(self, x):
            return self.conv(x)

    example = lambda model: (torch.randn(2, model.conv.in_channels, 4, 4),)  # noqa: E731
    traced = trace(GroupedConv, example, (8, 16), {"x": "BCHW"})
    derivation = derive(traced.graph)
    checks = module_conformance(GroupedConv, example, traced, derivation,
                                parameterize(derivation, ADAM), ADAM, seeds=3)
    assert expected_quantities(traced.graph) <= measured(checks["width"])
    assert not [check for check in checks["width"] if check.exceeds(0.4)]


class ReluBlock(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.proj = nn.Linear(width, width, bias=False)

    def forward(self, x):
        return x + torch.relu(self.proj(x))


class ReluStack(nn.Module):
    def __init__(self, width, depth):
        super().__init__()
        self.blocks = nn.ModuleList(ReluBlock(width) for _ in range(depth))

    def forward(self, x):
        for block in self.blocks:
            x = block(x)
        return torch.relu(x)


class ExtraReluBlock(ReluBlock):
    def forward(self, x):
        return torch.relu(super().forward(x))


class UnequalReluStack(nn.Module):
    def __init__(self, width, depth):
        super().__init__()
        self.blocks = nn.ModuleList([ExtraReluBlock(width)] + [ReluBlock(width) for _ in range(depth - 1)])

    def forward(self, x):
        for block in self.blocks:
            x = block(x)
        return x


def test_user_module_conformance_rejects_unequal_stack_blocks():
    example = lambda model: (torch.randn(2, 4, model.blocks[0].proj.in_features),)  # noqa: E731
    with pytest.raises(FrontendError, match="added blocks do not execute the same operations as the base block"):
        trace(UnequalReluStack, example, None, {"x": "BTF"},
              axes={"width": (8, 16), "depth": (1, 2)})


@pytest.mark.slow
def test_user_module_conformance_measures_depth_stream_and_detects_wrong_multiplier():
    example = lambda model: (torch.randn(2, 4, model.blocks[0].proj.in_features),)  # noqa: E731
    traced = trace(ReluStack, example, None, {"x": "BTF"}, axes={"width": (8, 16), "depth": (1, 2)})
    derivation = derive(traced.graph)
    rules = parameterize(derivation, ADAM)
    checks = module_conformance(ReluStack, example, traced, derivation, rules, ADAM,
                                ratios=(4, 8, 16), seeds=8)
    assert expected_quantities(traced.graph) <= measured(checks["depth"])
    assert not [check for check in checks["depth"] if check.exceeds(0.4)]
    wrong = {name: replace(rule, multiplier=rule.multiplier + Mono.of(depth=-0.5))
             if name.endswith("proj.weight") else rule for name, rule in rules.items()}
    wrong_checks = module_conformance(ReluStack, example, traced, derivation, wrong, ADAM,
                                      ratios=(4, 8, 16), seeds=8)
    assert any(check.quantity == "delta" and check.exceeds(0.4) for check in wrong_checks["depth"])


def test_engine_optimizer_matches_torch_adam_on_frontend_groups():
    traced, derivation, rules = _case()
    models = [BiaslessMLP(32), BiaslessMLP(32)]
    torch.manual_seed(0)
    traced.init_(models[0], rules, {"width": 32})
    models[1].load_state_dict(models[0].state_dict())
    for model in models:
        traced.apply_multipliers(model, rules, {"width": 32}, factors=derivation.factors)
    x = torch.randn(8, 16)
    for model in models:
        model(x).sum().backward()
    groups = [traced.param_groups(model, rules, {"width": 32}, 1e-3, 1e-4, optimizer=ADAM,
                                  base_betas=(0.9, 0.99)) for model in models]
    EngineOptimizer(groups[0]).step()
    torch.optim.Adam(groups[1]).step()
    for left, right in zip(models[0].parameters(), models[1].parameters()):
        torch.testing.assert_close(left, right)


def test_user_module_conformance_executes_rounded_integer_widths():
    traced = trace(BiaslessMLP, EXAMPLE, (7, 14), {"x": "BF"})
    derivation = derive(traced.graph)
    built = []

    def build(width):
        built.append(width)
        return BiaslessMLP(width)

    module_conformance(build, EXAMPLE, traced, derivation, parameterize(derivation, ADAM), ADAM,
                       ratios=(1, 61 / 7, 16), seeds=1)
    assert sorted(set(built)) == [7, 61, 112]
