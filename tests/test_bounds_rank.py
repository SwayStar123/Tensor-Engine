"""Rank-one bounds come from update gain declarations, independently of named assumptions."""
from fractions import Fraction

import numpy as np
import pytest

from tensor_engine import ADAM, derive_for
from tensor_engine.bounds import LOWER, UPPER, bounds, rank_one_lifts
from tensor_engine.calculus import SHAMPOO2, MUON, Chain, Grafted, Identity, Orthogonal, Sphere
from tensor_engine.exponents import ONE, Mono
from tensor_engine.graph import Graph
from tensor_engine.model_zoo.models import mlp
from tensor_engine.primitives import of
from tensor_engine.rules import update_gains
from tensor_engine.update_norms import ADAMUON, PostSecondMoment, UnitRMS
from tensor_engine.validate import at_measurement
from tests.tp_models import dense_tanh_mlp


def _one_use(graph):
    """``graph`` with one use per step declared on each matrix use (a first step at batch = sequence = 1) and its fans'
    base sizes not, so a declared rank "full" stays full (with every count declared a full-rank premise is read at
    them, `calculus.declared_rank`: rank one already, no lift)."""
    graph.base_uses = {op.output.name: 1 for op in graph.ops if op.param is not None and of(op).applies_matrix}
    return graph


def _gain(d, name):
    r = d.params[name]
    entry = r.mu - d.row_steps[0].lr(r, ONE)
    return entry.get("width") + max(g.get("width") for g in update_gains(
        r.geometry.read_fan_in, r.geometry.fan_out, dict(d.assumptions.structures)[name],
        positions=d.graph.positions, rank=dict(d.assumptions.update_ranks).get(name)))


@pytest.mark.parametrize("graph, optimizer", [
    (mlp(biases=False), SHAMPOO2), (mlp(biases=False), ADAMUON),
    # a normalised sphere sizes the step by its radius, a raw one by the transform's entry
    (mlp(biases=False), Sphere(SHAMPOO2)), (mlp(biases=False), Sphere(MUON)),
    (mlp(biases=False), Sphere(SHAMPOO2, step="raw")),
    # the rank-one control is polar (`Orthogonal.at_rank`)
    (dense_tanh_mlp(), Chain(Orthogonal(branch="linear")))], ids=lambda x: getattr(x, "name", ""))
def test_first_one_use_lift_is_the_control_rules_gain_difference(graph, optimizer):
    graph = _one_use(graph)
    resolved = derive_for(graph, optimizer)
    one = derive_for(graph, optimizer.with_settings(moving=True, rank="one"))
    expected = _gain(one, "W_h1") - _gain(resolved, "W_h1")
    assert expected != 0
    assert rank_one_lifts(resolved, "width", optimizer)["W_h1"] == expected
    found = bounds(resolved, resolved, "width", optimizer)
    assert found["delta", "h1"].side == (LOWER if expected > 0 else UPPER)
    assert ("delta", "h1") not in bounds(resolved, resolved, "width", None)


def test_adams_one_use_sign_gain_has_no_lift():
    d = derive_for(_one_use(mlp(biases=False)), ADAM)
    assert dict(d.assumptions.structures)["W_h1"] == ADAM.transform.structure
    assert _gain(d, "W_h1") == max(g.get("width") for g in update_gains(
        d.params["W_h1"].geometry.read_fan_in, d.params["W_h1"].geometry.fan_out,
        ADAM.transform.structure, positions=ONE, rank=ONE))
    assert rank_one_lifts(d, "width", ADAM) == {}
    assert bounds(d, d, "width", ADAM) == bounds(d, d, "width", None)


@pytest.mark.parametrize("optimizer", [MUON, Chain(Orthogonal(orthogonaliser="exact_polar"))])
def test_polar_entry_scale_cancels_the_rank_action_gain(optimizer):
    graph = _one_use(mlp(biases=False))
    resolved = derive_for(graph, optimizer)
    one = derive_for(graph, optimizer.with_settings(moving=True, rank="one"))
    assert _gain(one, "W_h1") == _gain(resolved, "W_h1")
    assert rank_one_lifts(resolved, "width", optimizer) == {}


def _diagonal_action(optimizer, r, n: int, uses: int) -> float:
    """Own-input action of a sphere-normalised first step on equal coordinate singular directions."""
    import torch
    from tensor_engine.torch_optim import EngineOptimizer, update_config
    weight = torch.nn.Parameter(torch.eye(n, dtype=torch.float64))
    x = torch.eye(n, dtype=torch.float64)[:uses]
    support = x.T @ x
    weight.grad = support
    step = EngineOptimizer([{**update_config(optimizer, r.param, r.geometry), "params": [weight], "lr": 1.0,
                             "betas": (0.9, 0.95), "eps": 1e-8}])
    group = step.param_groups[0]
    raw = group["transform"].execute(weight.grad, {}, 1, group["betas"], group["eps"], weight=weight)
    # Verify the transform's scalar-support premise before bounding just the normalisation's rounding.
    assert torch.isfinite(raw).all() and raw[0, 0] > 0
    assert torch.equal(raw, raw[0, 0] * support)
    assert raw.norm() > 1e-12   # the sphere normalisation's denominator floor is inactive
    u = step._direction(group, {"t": 1, "radius": step._norms(weight.detach(), group["per"], group["side"])},
                        weight.grad, weight)
    assert torch.isfinite(u).all() and u[0, 0] > 0
    assert torch.equal(u, u[0, 0] * support)
    return float(u[0, 0])


@pytest.mark.parametrize("optimizer", [Sphere(SHAMPOO2), Sphere(MUON)], ids=lambda o: o.name)
def test_normalised_sphere_lift_matches_the_executed_action_ratio(optimizer):
    """For k coordinate directions G=P_k, both tested transforms return c P_k. At radius sqrt(n), the normalised step
    acts by sqrt(n/k) on its own inputs, so the one/full action ratio is exactly sqrt(n), without sampling error.
    Once scalar support is checked exactly, only the float64 norms and scalar arithmetic contribute rounding."""
    d = derive_for(_one_use(mlp(biases=False)), optimizer)
    r = d.params["W_h1"]
    widths = (32, 128)
    ratios = [_diagonal_action(optimizer, r, n, 1) / _diagonal_action(optimizer, r, n, n) for n in widths]
    ratio = ratios[1] / ratios[0]
    lift = rank_one_lifts(d, "width", optimizer)["W_h1"]
    expected = (widths[1] / widths[0]) ** float(lift)
    # Four directions, each with two norms (<= 2n^2+1 operations per norm), plus normalisation and ratios.
    # A conservative total gives the standard relative rounding bound gamma_m = m*u/(1-m*u).
    operations = 16 * sum(n * n for n in widths) + 64
    unit_roundoff = np.finfo(np.float64).eps / 2
    error = operations * unit_roundoff / (1 - operations * unit_roundoff)
    assert abs(ratio / expected - 1) <= error
    for wrong_lift in (lift - Fraction(1, 2), lift + Fraction(1, 2)):
        wrong = (widths[1] / widths[0]) ** float(wrong_lift)
        assert abs(ratio / wrong - 1) > error


def test_a_users_rank_one_linear_muon_is_refused():
    """Only the rank-one control moves the branch (`moving`); a user's setting keeps the constructor's refusal."""
    with pytest.raises(ValueError, match="only the polar branch applies"):
        Chain(Orthogonal(branch="linear")).with_settings(rank="one")
    assert Chain(Orthogonal(branch="linear")).with_settings(moving=True, rank="one").transform.branch == "polar"


POLAR_MOMENT = PostSecondMoment(Orthogonal(orthogonaliser="exact_polar"))


def _post_moment_rms(n: int, eps: float) -> float:
    """RMS of the executed post-moment's first step on a rank-one n x n gradient at ``eps``."""
    import torch
    gen = torch.Generator().manual_seed(0)
    g = torch.outer(*(torch.randn(n, generator=gen, dtype=torch.float64) for _ in range(2)))
    return POLAR_MOMENT.execute(g, {}, 1, (0.9, 0.95), eps).square().mean().sqrt().item()


def test_a_rank_one_step_past_its_executed_damping_is_refused():
    """The resolved eps tracks sqrt(V) at full rank (n^-1/2); at rank one the polar entries and sqrt(V) are n^-1, so the
    executed eps dominates: the step's entries fall as n^-1/2 (executed below) where the rank-one control, at its own
    eps, keeps them O(1) with an unchanged gain declaration. No gain reading gives that lift: refused."""
    optimizer = Chain(Grafted(POLAR_MOMENT, Identity(memory_class="fixed")))
    d = derive_for(_one_use(mlp(biases=False)), optimizer)
    r = d.params["W_h1"]
    executed, at_one = optimizer.eps(r, ONE), optimizer.with_settings(moving=True, rank="one").eps(r, ONE)
    widths = (64, 256)
    slope = np.log(_post_moment_rms(widths[1], widths[1] ** float(executed.get("width")))
                   / _post_moment_rms(widths[0], widths[0] ** float(executed.get("width")))) / np.log(4)
    assert abs(slope - float(at_one.get("width") - executed.get("width"))) < 0.05
    with pytest.raises(ValueError, match="damping regime"):
        rank_one_lifts(d, "width", optimizer)
    with pytest.raises(ValueError, match="damping regime"):
        bounds(d, d, "width", optimizer)


def test_a_renormalised_step_keeps_its_lift_past_its_inner_damping():
    """AdaMuon's inner post-moment is past its damping at rank one too, but the step is renormalised to its RMS (degree
    0 in every damped quantity, `grades.Expression.powers_of`): its lift stands."""
    d = derive_for(_one_use(mlp(biases=False)), ADAMUON)
    r = d.params["W_h1"]
    assert ADAMUON.eps(r, ONE).get("width") > ADAMUON.with_settings(moving=True, rank="one").eps(r, ONE).get("width")
    output, damping = ADAMUON.records_for(r.param, r.geometry)
    assert all(output.powers_of(q) == {0} for q in damping)
    assert rank_one_lifts(d, "width", ADAMUON)["W_h1"] != 0


POLAR_RMS = Chain(UnitRMS(Orthogonal(orthogonaliser="exact_polar"), by="actual"))


@pytest.mark.parametrize("width", [16, 64])
def test_coupled_l2_removes_the_grafts_rank_one_premise(width):
    """An executed coupled decay supplies every polar direction; the graft divides by the full-rank norm."""
    import torch
    from tensor_engine.torch_optim import EngineOptimizer, update_config

    transform = Grafted(Identity(), Orthogonal(memory_class="slow", orthogonaliser="exact_polar"))
    optimizer = Chain(transform, gradient_coupled_l2=True)
    d = derive_for(_one_use(mlp(biases=False)), optimizer)
    r = d.params["W_h1"]
    x = torch.eye(width, dtype=torch.float64)[0]
    data_gradient = torch.outer(x, x)
    assert torch.linalg.matrix_rank(data_gradient).item() == 1
    for decay in (0.0, 0.25):
        weight = torch.nn.Parameter(torch.eye(width, dtype=torch.float64))
        weight.grad = data_gradient.clone()
        gradient = data_gradient + decay * weight.detach()
        assert torch.linalg.matrix_rank(gradient).item() == (1 if decay == 0 else width)
        before = weight.detach().clone()
        opt = EngineOptimizer([{**update_config(optimizer, r.param, r.geometry), "params": [weight], "lr": 1.0,
                                "betas": (0.0, 0.5), "eps": 0.0, "weight_decay": decay,
                                "gradient_coupled_l2": optimizer.gradient_coupled_l2_for(r.param, r.geometry)}])
        opt.step()
        update = before - weight.detach()
        divisor = torch.linalg.vector_norm(gradient) / torch.linalg.vector_norm(update @ x)
        assert divisor.item() == pytest.approx(1.0 if decay == 0 else width ** 0.5, rel=1e-12)
    uncoupled = Chain(transform)
    assert rank_one_lifts(derive_for(d.graph, uncoupled), "width", uncoupled)["W_h1"] == Fraction(1, 2)
    with pytest.raises(ValueError, match="coupled-l2-rank"):
        rank_one_lifts(d, "width", optimizer)
    with pytest.raises(ValueError, match="coupled-l2-rank"):
        bounds(d, d, "width", optimizer)


@pytest.mark.parametrize("batch, seq", [(1, 1), (1024, 1), (1, 64)])
def test_measure_validates_executed_uses_of_a_supplied_derivation(batch, seq):
    from tensor_engine.validate import measure

    d = derive_for(_copied(None), POLAR_RMS)
    base = {name: dim.base_size for name, dim in d.graph.dims.items()}
    assert rank_one_lifts(d, "width", POLAR_RMS)["W"] > 0
    if batch * seq == 1:
        _, _, _, executed = measure(d.graph, POLAR_RMS, "width", (1, 2), base, {}, batch=batch, seq=seq,
                                     seeds=1, derivation=d)
        assert executed.first_step is POLAR_RMS
    else:
        with pytest.raises(ValueError, match=f"rank-one-use-count: executed {batch * seq} outer-product terms"):
            measure(d.graph, POLAR_RMS, "width", (1, 2), base, {}, batch=batch, seq=seq, seeds=1, derivation=d)
    assert d.params["W"].geometry.base_uses == 1


@pytest.mark.parametrize("batch", [1, 64])
def test_module_measure_validates_each_parameters_executed_uses(batch):
    import torch
    from tensor_engine import parameterize, trace
    from tensor_engine.validate import _module_measure

    class Net(torch.nn.Module):
        def __init__(self, width):
            super().__init__()
            self.a = torch.nn.Linear(width, width, bias=False)
            self.b = torch.nn.Linear(width, width, bias=False)
            self.out = torch.nn.Linear(width, 4, bias=False)

        def forward(self, x):
            return self.out(torch.tanh(self.b(torch.tanh(self.a(x)))))

    traced = trace(Net, lambda m: (torch.randn(1, 1, m.a.in_features),), (16, 32), {"x": "BTF"})
    d = derive_for(traced.graph, POLAR_RMS)
    assert rank_one_lifts(d, "width", POLAR_RMS)
    rules = parameterize(d, POLAR_RMS)

    def run():
        return _module_measure(Net, lambda m: (torch.randn(batch, 1, m.a.in_features),), traced, d, rules,
                               POLAR_RMS, "width", (1, 2), base_lr=1e-3, base_eps=1e-8,
                               base_betas=(0.9, 0.95), seeds=1, steps=1, device="cpu", stack_sizes={})

    if batch == 1:
        _, executed = run()
        assert executed.first_step is POLAR_RMS
    else:
        with pytest.raises(ValueError, match=f"rank-one-use-count: executed {batch} outer-product terms"):
            run()


def _copied(copies):
    """x (copies, n) through one matrix over n: each copy is a further use of W per position (``copies`` None: x is
    (n,), one use)."""
    g = Graph()
    n = g.dim("n", width=1, base_size=64)
    dims = (n,) if copies is None else (copies(g), n)
    h = g.act(g.linear(g.input("x", dims, encoding="dense"), n, "W", over=(n,)), "tanh", "h")
    g.loss(g.linear(h, g.dim("out", base_size=8), "head"))
    return at_measurement(g, {name: d.base_size for name, d in g.dims.items()}, {}, batch=1, seq=1)


@pytest.mark.parametrize("copies", [lambda g: g.dim("copies", width=1, base_size=64),
                                    lambda g: g.dim("copies", base_size=16)], ids=["growing", "fixed"])
def test_broadcast_copies_make_a_first_gradient_full_rank(copies):
    """At batch = sequence = 1, W's gradient sums one outer product per copy (rank up to the copies): its uses per step
    (`ParamGeometry.base_uses`) decide the one-use premise, so no rank-one lift; a single copy keeps it."""
    single = derive_for(_copied(None), POLAR_RMS)
    lifted = rank_one_lifts(single, "width", POLAR_RMS)
    assert lifted["W"] != 0
    assert bounds(single, single, "width", POLAR_RMS)["delta", "h"].side == (LOWER if lifted["W"] > 0 else UPPER)
    d = derive_for(_copied(copies), POLAR_RMS)
    assert d.params["W"].geometry.base_uses > 1
    assert rank_one_lifts(d, "width", POLAR_RMS) == {}
    assert ("delta", "h") not in bounds(d, d, "width", POLAR_RMS)


def test_an_unknown_use_count_refuses_a_lift():
    """Without the measured counts a first gradient's rank is not decided: a nonzero lift is refused, not assumed."""
    d = derive_for(mlp(biases=False), ADAMUON)
    assert d.params["W_h1"].geometry.base_uses is None
    with pytest.raises(ValueError, match="uses per step at the measured counts are unknown"):
        rank_one_lifts(d, "width", ADAMUON)


def _tied_block(depths):
    """stream -> A -> W -> tanh -> B -> residual, W shared by every layer (`Graph.tie_depth`), at batch = sequence = 1
    with ``depths`` blocks recorded per stream."""
    g = Graph()
    n = g.dim("n", width=1, base_size=32)
    h = g.stream(g.input("x", n, encoding="dense"), "stream", depth=Mono.of(depth=1))
    h = g.residual(h, g.linear(g.act(g.linear(g.linear(h, n, "A"), n, "W"), "tanh", "t"), n, "B"), "res")
    g.loss(g.linear(h, g.dim("out", base_size=8), "head"))
    g.tie_depth("W")
    return at_measurement(g, {name: d.base_size for name, d in g.dims.items()}, depths, batch=1, seq=1)


def test_a_depth_tied_parameter_runs_once_per_layer():
    """The executor runs a tied W in each of L layers, so its first gradient sums L outer products (executed rank L):
    no rank-one lift. Independent per-layer A, B keep theirs; with the blocks unrecorded W's lift is refused."""
    import torch
    from tensor_engine.parameterization import parameterize
    from tensor_engine.torch_model import GraphModel, Shape
    layers = 4
    d = derive_for(_tied_block({"stream": layers}), POLAR_RMS)
    torch.manual_seed(0)
    model = GraphModel(d.graph, d, parameterize(d, POLAR_RMS),
                       Shape({"n": 32, "out": 8}, {"width": 1.0, "depth": 1.0}, {"stream": layers})).double()
    (out,), _ = model(None, inputs={"x": torch.randn(1, 1, 32, dtype=torch.float64)})
    out.square().sum().backward()
    assert {k: int(torch.linalg.matrix_rank(p.grad)) for k, p in model.params.items() if k[0] in "AW"} == {
        **{f"A__{layer}": 1 for layer in range(layers)}, "W__0": layers}
    assert set(rank_one_lifts(d, "width", POLAR_RMS)) == {"A", "B"}
    with pytest.raises(ValueError, match="W: its executed uses per step at the measured counts are unknown"):
        rank_one_lifts(derive_for(_tied_block({}), POLAR_RMS), "width", POLAR_RMS)


@pytest.mark.parametrize("layers", [1, 4])
def test_measure_validates_executed_tied_layers_of_a_supplied_derivation(layers):
    from tensor_engine.validate import measure

    d = derive_for(_tied_block({"stream": 1}), POLAR_RMS)
    base = {name: dim.base_size for name, dim in d.graph.dims.items()}
    assert rank_one_lifts(d, "width", POLAR_RMS)["W"] > 0
    if layers == 1:
        _, _, _, executed = measure(d.graph, POLAR_RMS, "width", (1, 2), base, {"stream": layers},
                                     batch=1, seq=1, seeds=1, derivation=d)
        assert executed.first_step is POLAR_RMS
    else:
        with pytest.raises(ValueError, match=f"W: rank-one-use-count: executed {layers} outer-product terms"):
            measure(d.graph, POLAR_RMS, "width", (1, 2), base, {"stream": layers},
                    batch=1, seq=1, seeds=1, derivation=d)


@pytest.mark.parametrize("layers", [1, 4])
def test_depth_tied_executions_on_a_joint_axis_do_not_get_a_rank_one_bound(layers):
    """Even one layer at the base becomes several on the joint width/depth ray. A representative use count of one
    cannot certify a rank-one gradient of the shared W on that ray."""
    g = _tied_block({"stream": layers})
    g.freeze("A", "B", "head")
    joint = g.along({"width": Fraction(1), "depth": Fraction(1)})
    d = derive_for(joint, POLAR_RMS)
    assert d.params["W"].geometry.base_uses == 1
    assert rank_one_lifts(d, "t", POLAR_RMS) == {}
    assert bounds(d, d, "t", POLAR_RMS) == bounds(d, d, "t", None)

    # At one fixed layer the same parameter really has one use, so the guard still admits its lift.
    if layers == 1:
        fixed_depth = derive_for(g.along({"width": Fraction(1)}), POLAR_RMS)
        assert rank_one_lifts(fixed_depth, "t", POLAR_RMS)["W"] > 0


def test_overlapping_stream_blocks_refuse_a_lift_on_a_joint_width_depth_ray():
    """The outer walk repeats W even with one recorded inner layer: its gradient rank grows with outer depth."""
    import torch
    from tensor_engine.parameterization import parameterize
    from tensor_engine.roles import blocks
    from tensor_engine.torch_model import GraphModel, Shape

    g = Graph()
    n = g.dim("n", width=1, base_size=32)
    outer = g.stream(g.input("x", n, encoding="dense"), "outer", depth=Mono.of(outer_depth=1))
    inner = g.stream(outer, "inner", depth=Mono.of(inner_depth=1))
    h = g.act(g.linear(inner, n, "W"), "tanh", "h")
    h = g.residual(outer, g.residual(inner, h, "inner_res"), "outer_res")
    g.loss(g.linear(h, g.dim("out", base_size=8), "head"))
    g.tie_depth("W")
    g.freeze("head")
    depths = {"outer": 1, "inner": 1}
    g = at_measurement(g, {name: dim.base_size for name, dim in g.dims.items()}, depths, batch=1, seq=1)
    d = derive_for(g.along({"width": Fraction(1), "outer_depth": Fraction(1)}), POLAR_RMS)
    use = next(op for op in d.graph.ops if op.param is not None and op.param.name == "W")
    assert [name for name, block in blocks(d.graph).items() if use in block.ops] == ["outer", "inner"]
    assert d.params["W"].geometry.base_uses == 1

    for ratio in (1, 2, 4):
        torch.manual_seed(0)
        model = GraphModel(d.graph, d, parameterize(d, POLAR_RMS),
                           Shape({"n": 32, "out": 8}, {"t": ratio}, depths)).double()
        (out,), recorded = model(None, inputs={"x": torch.randn(1, 1, 32 * ratio, dtype=torch.float64)},
                                record=True)
        out.square().sum().backward()
        assert len(recorded[use.output.name]) == ratio
        assert torch.linalg.matrix_rank(model.params["W__0"].grad).item() == ratio

    for read in (lambda: rank_one_lifts(d, "t", POLAR_RMS), lambda: bounds(d, d, "t", POLAR_RMS)):
        with pytest.raises(ValueError, match="W: overlapping-stream-blocks"):
            read()
