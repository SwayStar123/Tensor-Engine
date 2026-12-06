"""Rank-one bounds come from update gain declarations, independently of named assumptions."""
from tensor_engine.objectives import CROSS_ENTROPY
from dataclasses import dataclass
from fractions import Fraction

import numpy as np
import pytest

from tensor_engine import ADAM, derive_for
from tensor_engine.assumptions import ExactRank, Stated
from tensor_engine.errors import DerivationError, UnsupportedMeasurementError
from tensor_engine.bound_types import quantity_types
from tensor_engine.bounds import LOWER, UPPER, bounds, rank_one_lifts
from tensor_engine.calculus import (FULL_RANK_GRADIENT, LION, MUON, SGD, SHAMPOO, SHAMPOO2, SOAP, Chain, Grafted,
                                    Identity, Momentum, Orthogonal, SecondMoment, Sphere)
from tensor_engine.exponents import ONE, Mono, mono_min
from tensor_engine.graph import Graph
from tensor_engine.model_zoo.models import mlp
from tensor_engine.param_geometry import param_geometry
from tensor_engine.primitives import of
from tensor_engine.rules import update_gains
from tensor_engine.update_norms import ADAMUON, PostSecondMoment, SignOrthogonal, UnitRMS
from tensor_engine.validate import at_measurement
from tests.slope_null import fresh
from tests.tp_models import dense_tanh_mlp


def _one_use(graph):
    """``graph`` with one use per step declared on each matrix use (a first step at batch = sequence = 1) and its fans'
    base sizes not, so a declared rank "full" stays full (with every count declared a full-rank premise is read at
    them, `calculus.declared_rank`: rank one already, no lift)."""
    graph.base_uses = {op.output.name: 1 for op in graph.ops if op.param is not None and of(op).applies_matrix(op)}
    return graph


def _expected(d, key, lift):
    """``key``'s (side, lift) in `bounds` along width from its bound type and a rank-one ``lift`` on it (None: none):
    an UPPER type keeps its side, the lift moving the rule it bounds (`bounds._merged`); else the lift's side; None
    where neither bounds it."""
    typed = any(t.upper("width") for t in quantity_types(d, ("delta",)).get(key, ()))
    if typed:
        return UPPER, lift
    return None if lift is None else (LOWER if lift > 0 else UPPER, lift)


def _found(d, key, optimizer):
    bound = bounds(d, d, "width", optimizer).get(key)
    return None if bound is None else (bound.side, bound.lift)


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
    assert _found(resolved, ("delta", "h1"), optimizer) == _expected(resolved, ("delta", "h1"), expected)
    assert _found(resolved, ("delta", "h1"), None) == _expected(resolved, ("delta", "h1"), None)


def test_tangent_steps_refuse_transform_rank_one_certificates(monkeypatch):
    """Linear/polar metadata changes the old lift by 1/2, but neither branch executes on a tangent step: it runs the
    spectral ball's exact LMO, U V^T. The polar branch's rules read that (`Transform.rules_read_lmo`; its lift is 0,
    the entry scale cancelling the action gain); the linear branch's do not, so its one-use step is refused."""
    import torch
    from tensor_engine.calculus import TANGENT_STEP
    from tensor_engine.torch_optim import EngineOptimizer, update_config

    def unexecuted(*args, **kwargs):
        raise AssertionError("a tangent step must not execute its descriptor's transform")

    monkeypatch.setattr(Orthogonal, "execute", unexecuted)
    steps = []
    for branch in ("linear", "polar"):
        optimizer = Sphere(Chain(Orthogonal(branch=branch)), step="tangent")
        graph = _one_use(dense_tanh_mlp())
        graph.freeze(*(name for name in graph.params if name != "W_h1"))
        d = derive_for(graph, optimizer)
        r = d.params["W_h1"]
        assert TANGENT_STEP in optimizer.assumptions_for(r.param, r.geometry)
        weight = torch.nn.Parameter(torch.eye(16, dtype=torch.float64))
        gradient = torch.zeros_like(weight)
        gradient[0, 1] = 1      # one outer product, already tangent to the Frobenius sphere at I
        assert torch.linalg.matrix_rank(gradient).item() == 1
        weight.grad = gradient
        opt = EngineOptimizer([{"optimizer": optimizer, **update_config(optimizer, r.param, r.geometry), "params": [weight],
                                "lr": 0.125, "betas": (0.9, 0.95), "eps": None}])
        opt.step()
        assert opt.state[weight]["tangent_gap"] <= opt.param_groups[0]["tangent_gap"]
        assert not torch.equal(weight, torch.eye(16, dtype=torch.float64))
        steps.append(weight.detach().clone())
        if branch == "polar":
            assert rank_one_lifts(d, "width", optimizer) == {}
            assert bounds(d, d, "width", optimizer) == bounds(d, d, "width", None)
            continue
        for read in (lambda: rank_one_lifts(d, "width", optimizer), lambda: bounds(d, d, "width", optimizer)):
            with pytest.raises(UnsupportedMeasurementError, match="tangent constrained step has no transform-derived first-step"):
                read()
    assert torch.equal(*steps)


@pytest.mark.parametrize("branch, batch, full_rank_rules, refused", [
    ("linear", 1, True, True), ("linear", 4, True, True), ("linear", 4, False, False), ("polar", 1, True, False)])
def test_a_tangent_step_is_refused_only_where_it_needs_an_underived_lift(branch, batch, full_rank_rules, refused):
    """A supplied derivation declaring one use per step with rules read at full rank (`_one_use`: no fans' base sizes)
    needs a lift: a linear-branch Muon's is not derived for the LMO a tangent step executes, so it is refused (the
    negative control), at batch 4 too: the lift is read at the derivation's counts, as `conformance` reads them, never
    at the run's (a rank-4 step lifts the full-rank rules as a rank-one step does). Polar Muon's rules read that LMO
    (lift 0): measured. Derived at the run's counts (batch 4: four outer products, rank read there) nothing lifts."""
    from tensor_engine.calculus import Assignment, Manifold
    from tensor_engine.param_geometry import is_matrix, is_vector
    from tensor_engine.validate import measure

    muon = Chain(Orthogonal(branch=branch))
    optimizer = Assignment([(is_vector, ADAM, None), (is_matrix, muon, Manifold(step="tangent"))], "tangent muon")
    graph = dense_tanh_mlp()
    d = derive_for(_one_use(dense_tanh_mlp()), optimizer) if full_rank_rules else None
    base = {"in": 64, "hidden": 64, "out": 64}
    run = lambda: measure(graph, optimizer, "width", (1, 2), base, {}, batch=batch, seq=1, seeds=1,  # noqa: E731
                          derivation=d)
    if refused:
        with pytest.raises(UnsupportedMeasurementError, match="tangent constrained step has no transform-derived first-step"):
            run()
    else:
        assert run()[3].first_step is optimizer


def test_an_undeclared_constraint_refuses_transform_rank_one_certificates():
    from tensor_engine.calculus import Assignment, Constraint, SpectralBall

    for constraint in (Constraint(), SpectralBall()):
        optimizer = Assignment([(lambda param, geometry: True, MUON, constraint)], "undeclared constraint")
        d = derive_for(_one_use(mlp(biases=False)), optimizer)
        with pytest.raises(UnsupportedMeasurementError, match="constrained step has no transform-derived first-step"):
            rank_one_lifts(d, "width", optimizer)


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


def test_an_entrywise_post_moment_is_refused_at_a_fixed_measured_count():
    """Declared at the measurement (512 fixed uses above the fans' 64), the rank is the fixed count in the limit, below
    the full rank an entrywise post-moment needs: refused, not measured below its 8x crossover."""
    measured = at_measurement(dense_tanh_mlp(), {"in": 64, "hidden": 64, "out": 64}, {}, batch=512, seq=1)
    with pytest.raises(DerivationError, match="entrywise division of a flat update below full rank"):
        derive_for(measured, Chain(PostSecondMoment(Orthogonal(), block="entry")), init_independent_of=("depth",))


@pytest.fixture(scope="module")
def full_rank_post_moment():
    optimizer = Chain(PostSecondMoment(Orthogonal(), block="entry"))
    # With one fixed fan per matrix, 512 fixed uses suffice for full rank at every width.
    graph = Graph()
    d_in, n, d_out = graph.dim("in"), graph.dim("hidden", width=1), graph.dim("out")
    h = graph.act(graph.linear(graph.input("x", d_in, encoding="dense"), n, "W_in"), "tanh", name="h")
    graph.loss(graph.linear(h, d_out, "W_out"), CROSS_ENTROPY)
    base = {"in": 64, "hidden": 64, "out": 64}
    batch = 512
    measured = at_measurement(graph, base, {}, batch=batch, seq=1)
    d = derive_for(measured, optimizer, init_independent_of=("depth",))
    return graph, optimizer, base, batch, d


@pytest.mark.parametrize("path", ["measure", "conformance"])
def test_full_rank_post_moment_needs_no_rank_one_control(path, full_rank_post_moment):
    from tensor_engine.validate import conformance, expected_quantities, measure, measured

    graph, optimizer, base, batch, d = full_rank_post_moment
    assert all(r.geometry.base_uses == batch for r in d.params.values())
    assert all(optimizer.transform_for(r.param, r.geometry).inner.rank == "full" for r in d.params.values())
    assert rank_one_lifts(d, "width", optimizer) == {}
    assert bounds(d, d, "width", optimizer) == bounds(d, d, "width", None)
    options = dict(batch=batch, seq=1, seeds=2, derivation=d)
    if path == "measure":
        _, _, data, executed = measure(graph, optimizer, "width", (1, 2, 4), base, {}, **options)
        assert executed.first_step is optimizer
        for values in data.values():
            assert {key for key in values if key[0] != "damped"} == expected_quantities(graph, first_step=True)
            assert all(np.isfinite(samples).all() for samples in values.values())
    else:
        checks = conformance(graph, optimizer, "width", (1, 2, 4), base, {}, **options)
        assert measured(checks) == expected_quantities(graph, first_step=True)
        assert all(np.isfinite(c.measured) for c in checks)


@pytest.mark.parametrize("nested", [False, True])
@pytest.mark.parametrize("used", [False, True], ids=["unmatched", "many-use"])
def test_rank_one_controls_leave_ineligible_assignment_branches_alone(nested, used):
    from tensor_engine.calculus import Assignment

    graph = _one_use(dense_tanh_mlp())
    if used:
        first = next(op for op in graph.ops if op.param is not None)
        graph.base_uses[first.output.name] = 1024
    unsupported_control = Chain(PostSecondMoment(Orthogonal(), block="entry"))
    optimizer = Assignment([(lambda p, g: g.base_uses > 1, unsupported_control, None),
                            (lambda p, g: True, SHAMPOO2, None)], "use-count assignment")
    if nested:
        optimizer = Assignment([(lambda p, g: True, optimizer, None)], "nested assignment")
    d = derive_for(graph, optimizer)
    expected = rank_one_lifts(derive_for(graph, SHAMPOO2), "width", SHAMPOO2)
    assert expected["W_h1"] != 0
    assert rank_one_lifts(d, "width", optimizer) == expected
    assert unsupported_control.transform.inner.cap is None


def test_a_vector_control_leaves_the_unused_matrix_transform_alone():
    optimizer = Chain(PostSecondMoment(Orthogonal(), block="entry"))
    d = derive_for(_one_use(dense_tanh_mlp(hidden_bias=True)), optimizer)
    r = d.params["b_h1"]
    control = optimizer.with_settings_for(r.param, r.geometry, moving=True, rank="one")
    assert control.transform is optimizer.transform
    assert control.structure_for(r.param, r.geometry) == optimizer.structure_for(r.param, r.geometry)
    assert control.lr(r, ONE) == optimizer.lr(r, ONE)


@pytest.mark.parametrize("optimizer", [ADAM, MUON])
def test_unknown_uses_need_no_count_without_a_lift(optimizer):
    """Adam's and Muon's readings are the same at rank one: an unknown count leaves nothing to refuse (ADAMUON's lift
    is refused, `test_an_unknown_use_count_refuses_a_lift`)."""
    d = derive_for(dense_tanh_mlp(), optimizer)
    assert all(r.geometry.base_uses is None for r in d.params.values())
    assert rank_one_lifts(d, "width", optimizer) == {}


def test_a_primitive_must_declare_its_outer_product_certificate(monkeypatch):
    from tensor_engine.primitives.base import Primitive

    graph = _one_use(dense_tanh_mlp())
    d = derive_for(graph, ADAMUON)
    op = next(op for op in graph.ops if op.param is not None)
    assert rank_one_lifts(d, "width", ADAMUON)["W_h1"] != 0
    monkeypatch.setattr(type(of(op)), "gradient_outer_product", Primitive.gradient_outer_product)
    with pytest.raises(UnsupportedMeasurementError, match="no primitive-declared single outer-product certificate"):
        rank_one_lifts(d, "width", ADAMUON)


def test_an_undeclared_linear_layout_has_no_outer_product_certificate():
    graph = _one_use(dense_tanh_mlp())
    d = derive_for(graph, ADAMUON)
    op = next(op for op in d.graph.ops if op.param is not None and op.param.name == "W_h1")   # the lifted one
    assert of(op).gradient_outer_product(op)
    op.attrs["unproved_layout"] = True
    assert not of(op).gradient_outer_product(op)
    with pytest.raises(UnsupportedMeasurementError, match="no primitive-declared single outer-product certificate"):
        rank_one_lifts(d, "width", ADAMUON)


def _diagonal_action(optimizer, r, n: int, uses: int) -> float:
    """Own-input action of a sphere-normalised first step on equal coordinate singular directions."""
    import torch
    from tensor_engine.torch_optim import EngineOptimizer, update_config
    weight = torch.nn.Parameter(torch.eye(n, dtype=torch.float64))
    x = torch.eye(n, dtype=torch.float64)[:uses]
    support = x.T @ x
    weight.grad = support
    step = EngineOptimizer([{"optimizer": optimizer, **update_config(optimizer, r.param, r.geometry), "params": [weight], "lr": 1.0,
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


@pytest.mark.parametrize("optimizer", [SHAMPOO2, Sphere(SHAMPOO2, step="raw")], ids=lambda o: o.name)
def test_raw_shampoo_lift_matches_a_diagonal_executed_action(optimizer):
    """G=s P_k has equal nonzero singular values and Q=s/(s^2+eps) P_k. At equal entry RMS g, s_1=ng and
    s_n=sqrt(n)g. With eps=kappa*s_n^2 the one/full action ratio is n^-1/2 (1+kappa)/(1+kappa/n).
    Removing this exact finite-damping factor tests the declared lift, including the raw sphere's entry scale."""
    import torch
    from tensor_engine.torch_optim import EngineOptimizer, update_config

    d = derive_for(_one_use(mlp(biases=False)), optimizer)
    r = d.params["W_h1"]
    lift = rank_one_lifts(d, "width", optimizer)["W_h1"]
    kappa = 2 ** -12
    widths, corrected = (16, 64), []
    for n in widths:
        g = n ** float(r.grad.get("width"))
        eps = kappa * n * g * g
        actions = []
        for uses in (1, n):
            support = torch.diag(torch.cat((torch.ones(uses), torch.zeros(n - uses)))).double()
            singular = n * g / uses ** 0.5
            x = n ** 0.5 * torch.eye(n, dtype=torch.float64)[:uses]
            delta = singular / n ** 0.5 * torch.eye(n, dtype=torch.float64)[:uses]
            gradient = delta.T @ x
            assert torch.equal(gradient, singular * support)
            assert torch.linalg.matrix_rank(gradient).item() == uses
            weight = torch.nn.Parameter(torch.eye(n, dtype=torch.float64))
            opt = EngineOptimizer([{"optimizer": optimizer, **update_config(optimizer, r.param, r.geometry), "params": [weight],
                                    "lr": 1.0, "betas": (0.5, 0.5), "eps": eps}])
            group = opt.param_groups[0]
            state = {"t": 1, "radius": opt._norms(weight.detach(), group["per"], group["side"])}
            u = opt._direction(group, state, gradient, weight)
            assert torch.isfinite(u).all() and u[0, 0] > 0
            assert torch.equal(u, u[0, 0] * support)
            expected = singular / (singular * singular + eps)
            # Diagonal Grams/eigenvectors are exact here. Bound the products, roots, divisions and ratios by gamma_m.
            operations = 16 * n * n + 64
            unit_roundoff = np.finfo(np.float64).eps / 2
            error = operations * unit_roundoff / (1 - operations * unit_roundoff)
            assert abs(u[0, 0].item() / expected - 1) <= error
            actions.append(u[0, 0].item())
        corrected.append(actions[0] / actions[1] * (1 + kappa / n) / (1 + kappa))

        # n independent terms are outside the one-use guard; the executed full-rank control gets no exemption.
        many = _one_use(mlp(biases=False))
        many.base_uses = {name: n for name in many.base_uses}
        full = derive_for(many, optimizer)
        assert rank_one_lifts(full, "width", optimizer) == {}
        assert _found(full, ("delta", "h1"), optimizer) == _expected(full, ("delta", "h1"), None)
    ratio = corrected[1] / corrected[0]
    expected = (widths[1] / widths[0]) ** float(lift)
    operations = 16 * sum(n * n for n in widths) + 128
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


def test_a_rank_one_step_past_its_executed_damping_is_refused():
    """The resolved eps tracks sqrt(V) at full rank (n^-1/2); at rank one the polar entries and sqrt(V) are n^-1, so the
    executed eps dominates. No gain reading gives that lift: refused. A coordinate projector separately checks the
    executor's exact finite-eps response, 1/(sqrt(1-beta)+eps), without estimating a Gaussian slope."""
    import torch

    optimizer = Chain(Grafted(POLAR_MOMENT, Identity(memory_class="fixed")))
    d = derive_for(_one_use(mlp(biases=False)), optimizer)
    r = d.params["W_h1"]
    executed, at_one = optimizer.eps(r, ONE), optimizer.with_settings(moving=True, rank="one").eps(r, ONE)
    assert executed.get("width") > at_one.get("width")
    for n in (64, 256):
        g = torch.zeros(n, n, dtype=torch.float64)
        g[0, 0] = 1
        # The diagonal SVD gives this projector exactly; no spectral sampling error is admitted.
        assert torch.equal(POLAR_MOMENT.inner.execute(g, {}, 1, (0.5, 0.5), 0.0), g)
        measured = []
        for reading in (executed, at_one):
            eps = n ** float(reading.get("width"))
            u = POLAR_MOMENT.execute(g, {}, 1, (0.5, 0.5), eps)
            assert torch.equal(u, u[0, 0] * g)
            expected = 1 / ((1 - POLAR_MOMENT.beta) ** 0.5 + eps)
            # EMA multiplication, sqrt, addition, division, and the comparison: <= 8 rounded operations.
            unit_roundoff = np.finfo(np.float64).eps / 2
            error = 8 * unit_roundoff / (1 - 8 * unit_roundoff)
            assert abs(u[0, 0].item() / expected - 1) <= error
            measured.append(u[0, 0].item())
        assert measured[0] < measured[1]
    with pytest.raises(UnsupportedMeasurementError, match="damping regime"):
        rank_one_lifts(d, "width", optimizer)
    with pytest.raises(UnsupportedMeasurementError, match="damping regime"):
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


@dataclass(frozen=True)
class _StatedFullSign(SignOrthogonal):
    """Fixture: Sign-Muon with "full" stated, never read off declared counts (`calculus.declared_rank` reads every
    shipped flat rule's, AdaMuon's included, so none keeps a one-use lift there): the lift machinery's subject."""
    contract_key = "stated_full_sign@1"

    @property
    def assumes(self):
        return tuple(STATED_FULL if s is FULL_RANK_GRADIENT else s for s in super().assumes)


STATED_FULL = Stated("stated full rank", "Fixture: a full rank stated, never read off counts.", gradient_rank=True,
                     counted_rank=True)


# a transform whose first-step lift survives every declared count: AdaMuon's composite over that fixture
LIFTED = Chain(UnitRMS(PostSecondMoment(_StatedFullSign(form=Momentum.HEAVY_BALL), SecondMoment.ENTRY, beta=None),
                       0.2, by="actual"), "adamuon_stated_full")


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
        opt = EngineOptimizer([{"optimizer": optimizer, **update_config(optimizer, r.param, r.geometry), "params": [weight], "lr": 1.0,
                                "betas": (0.0, 0.5), "eps": 0.0, "weight_decay": decay,
                                "gradient_coupled_l2": optimizer.gradient_coupled_l2_for(r.param, r.geometry)}])
        opt.step()
        update = before - weight.detach()
        divisor = torch.linalg.vector_norm(gradient) / torch.linalg.vector_norm(update @ x)
        assert divisor.item() == pytest.approx(1.0 if decay == 0 else width ** 0.5, rel=1e-12)
    uncoupled = Chain(transform)
    assert rank_one_lifts(derive_for(d.graph, uncoupled), "width", uncoupled)["W_h1"] == Fraction(1, 2)
    with pytest.raises(UnsupportedMeasurementError, match="coupled-l2-rank"):
        rank_one_lifts(d, "width", optimizer)
    with pytest.raises(UnsupportedMeasurementError, match="coupled-l2-rank"):
        bounds(d, d, "width", optimizer)


@pytest.mark.parametrize("batch, seq", [(1, 1), (1024, 1), (1, 64)])
def test_measure_validates_executed_uses_of_a_supplied_derivation(batch, seq):
    from tensor_engine.validate import measure

    d = derive_for(_copied(None), LIFTED)
    base = {name: dim.base_size for name, dim in d.graph.dims.items()}
    assert rank_one_lifts(d, "width", LIFTED)["W"] > 0
    if batch * seq == 1:
        _, _, _, executed = measure(d.graph, LIFTED, "width", (1, 2), base, {}, batch=batch, seq=seq,
                                     seeds=1, derivation=d)
        assert executed.first_step is LIFTED
    else:
        with pytest.raises(ValueError, match=f"use-count: executed {batch * seq} outer-product terms"):
            measure(d.graph, LIFTED, "width", (1, 2), base, {}, batch=batch, seq=seq, seeds=1, derivation=d)
    assert d.params["W"].geometry.base_uses == 1


@pytest.mark.parametrize("batch", [1, 4])
def test_measure_validates_the_counts_a_polar_rank_is_read_from(batch):
    """A polar step reading its rank off the declared counts gets no lift (it is already read at rank one), but its
    rule still rests on the count: a supplied derivation declaring one use is checked against the executed batch."""
    from tensor_engine.validate import counted_uses, measure

    d = derive_for(_copied(None), AUTO_MUON)
    assert rank_one_lifts(d, "width", AUTO_MUON) == {}
    assert "W" in counted_uses(d, AUTO_MUON, {}, first=False)[0]
    base = {name: dim.base_size for name, dim in d.graph.dims.items()}
    run = lambda: measure(d.graph, AUTO_MUON, "width", (1, 2), base, {}, batch=batch, seq=1,  # noqa: E731
                          seeds=1, derivation=d)
    if batch == 1:
        run()
    else:
        with pytest.raises(ValueError, match=f"W: use-count: executed {batch} outer-product terms per step; the "
                                             "derivation declares 1"):
            run()


def test_measure_validates_the_counts_a_first_step_rank_is_read_from():
    """Default (full-rank) polar Muon reads no count in its rules, but its first step's rank is read off the declared
    counts (`Optimizer.first_step_reads_counts`): its first-step rows rest on them, so an MLP derived at 8 rows per step
    and executed at 64 is refused, not compared against the 8-row prediction; below the fans alone (`_rank_caps`)."""
    from tensor_engine.validate import counted_uses, measure

    base = {"in": 16, "hidden": 16, "out": 16}
    d = derive_for(at_measurement(mlp(), base, {}, batch=8, seq=1), MUON, init_independent_of=("depth",))
    assert "W_h1" not in counted_uses(d, MUON, {}, first=False)[0]
    assert "W_h1" in counted_uses(d, MUON, {}, first=True)[0]
    with pytest.raises(ValueError, match="use-count: executed 64 outer-product terms per step; the derivation "
                                         "declares 8"):
        measure(d.graph, MUON, "width", (1, 2), base, {}, batch=64, seq=1, seeds=1, derivation=d)
    measure(d.graph, MUON, "width", (1, 2), base, {}, batch=8, seq=1, seeds=1, derivation=d)
    # declared 32 and executed 64 both reach the fans (16, 32 along width): one rank, so it runs
    d = derive_for(at_measurement(mlp(), base, {}, batch=32, seq=1), MUON, init_independent_of=("depth",))
    measure(d.graph, MUON, "width", (1, 2), base, {}, batch=64, seq=1, seeds=1, derivation=d)


@pytest.mark.parametrize("steps", [1, 2])
@pytest.mark.parametrize("batch", [1, 64])
def test_module_measure_validates_each_parameters_executed_uses(batch, steps):
    """At one use the first step's rank-one lift holds and its use count is checked; at two steps the cumulative change
    is no first step, but the class probes still read step 1 at those counts, so their own change keeps its first
    step's rank gain (`_first_gain`) and the count it rests on is checked."""
    import torch
    from tensor_engine import parameterize, trace
    from tensor_engine.validate import _first_gain, _module_measure

    class Net(torch.nn.Module):
        def __init__(self, width):
            super().__init__()
            self.a = torch.nn.Linear(width, width, bias=False)
            self.b = torch.nn.Linear(width, width, bias=False)
            self.out = torch.nn.Linear(width, 4, bias=False)

        def forward(self, x):
            return self.out(torch.tanh(self.b(torch.tanh(self.a(x)))))

    traced = trace(Net, lambda m: (torch.randn(1, 1, m.a.in_features),), (16, 32), {"x": "BTF"})
    d = derive_for(traced.graph, LIFTED)
    assert rank_one_lifts(d, "width", LIFTED)
    rules = parameterize(d, LIFTED)

    def run():
        return _module_measure(Net, lambda m: (torch.randn(batch, 1, m.a.in_features),), traced, d, rules,
                               LIFTED, "width", (1, 2), base_lr=1e-3, base_eps=1e-8,
                               base_betas=(0.9, 0.95), seeds=1, steps=steps, device="cpu", stack_sizes={})

    if batch == 1:
        _, executed, *_ = run()
        assert executed.probed_first is LIFTED and (executed.first_step is LIFTED) == (steps == 1)
        name = next(iter(rank_one_lifts(d, "width", LIFTED)))
        assert _first_gain(d, name, executed.probed_first, "width") != Mono(), name
    else:
        with pytest.raises(ValueError, match=f"use-count: executed {batch} outer-product terms"):
            run()


@pytest.mark.parametrize("traced_rows, executed_rows, fails", [(8, 64, True), (32, 64, False)])
def test_module_measure_validates_the_counts_a_first_step_rank_is_read_from(traced_rows, executed_rows, fails):
    """The module path verifies default Muon's first-step counts as `measure` does: traced at 8 rows, executed at 64,
    refused (b.weight's fans reach 32); traced at 32, executed at 64 with every fan at most 32 (widths 8 to 32), one
    rank, so it runs."""
    import torch
    from tensor_engine import parameterize, trace
    from tensor_engine.validate import _module_measure

    class Net(torch.nn.Module):
        def __init__(self, width):
            super().__init__()
            self.a, self.b = torch.nn.Linear(8, width, bias=False), torch.nn.Linear(width, width, bias=False)
            self.out = torch.nn.Linear(width, 4, bias=False)

        def forward(self, x):
            return self.out(torch.tanh(self.b(torch.tanh(self.a(x)))))

    traced = trace(Net, lambda m: (torch.randn(traced_rows, 8),), (8, 16), {"x": "BF"})
    d = derive_for(traced.graph, MUON)

    def run():
        return _module_measure(Net, lambda m: (torch.randn(executed_rows, 8),), traced, d, parameterize(d, MUON), MUON,
                               "width", (1, 2, 4), base_lr=1e-3, base_eps=1e-8, base_betas=(0.9, 0.95), seeds=1,
                               steps=1, device="cpu", stack_sizes={})

    if fails:
        with pytest.raises(ValueError, match=f"use-count: executed {executed_rows} outer-product terms per step; the "
                                             f"derivation declares {traced_rows}"):
            run()
    else:
        run()


@pytest.mark.parametrize("optimizer", [SGD, ADAM, LION, MUON, SHAMPOO, SOAP], ids=lambda o: o.name)
def test_every_first_step_reading_of_the_counts_is_verified(optimizer):
    """Each first-step consumer of the declared counts (the step's entry, `step_entry` with ``first``; the update's
    gain, `validate._first_gain`) reads them only where `counted_uses` verifies them (`first_step_reads_counts`)."""
    from tensor_engine import validate

    d = derive_for(at_measurement(mlp(), {"in": 16, "hidden": 16, "out": 16}, {}, batch=8, seq=1), optimizer,
                   init_independent_of=("depth",))
    counted = validate.counted_uses(d, optimizer, {}, first=True)[0]
    for name, r in d.params.items():
        if r.mu is None or not r.param.is_matrix:
            continue
        reads = (optimizer.first_step_reads_counts(r.param, r.geometry)
                 or validate._first_gain(d, name, optimizer, "width") != Mono())
        assert not reads or name in counted, name


def _copied(copies):
    """x (copies, n) through one matrix over n: each copy is a further use of W per position (``copies`` None: x is
    (n,), one use)."""
    g = Graph()
    n = g.dim("n", width=1, base_size=64)
    dims = (n,) if copies is None else (copies(g), n)
    h = g.act(g.linear(g.input("x", dims, encoding="dense"), n, "W", over=(n,)), "tanh", "h")
    g.loss(g.linear(h, g.dim("out", base_size=8), "head"), CROSS_ENTROPY)
    return at_measurement(g, {name: d.base_size for name, d in g.dims.items()}, {}, batch=1, seq=1)


@pytest.mark.parametrize("copies", [lambda g: g.dim("copies", width=1, base_size=64),
                                    lambda g: g.dim("copies", base_size=16)], ids=["growing", "fixed"])
def test_broadcast_copies_make_a_first_gradient_full_rank(copies):
    """At batch = sequence = 1, W's gradient sums one outer product per copy (rank up to the copies): its uses per step
    (`ParamGeometry.base_uses`) decide the one-use premise, so no rank-one lift; a single copy keeps it."""
    import torch
    from tensor_engine.parameterization import parameterize
    from tensor_engine.torch_model import GraphModel, Shape

    single = derive_for(_copied(None), LIFTED)
    lifted = rank_one_lifts(single, "width", LIFTED)
    assert lifted["W"] != 0
    assert _found(single, ("delta", "h"), LIFTED) == _expected(single, ("delta", "h"), lifted["W"])
    d = derive_for(_copied(copies), LIFTED)
    for derivation in (single, d):
        torch.manual_seed(0)
        graph = derivation.graph
        sizes = {name: dim.base_size for name, dim in graph.dims.items()}
        model = GraphModel(graph, derivation, parameterize(derivation, LIFTED),
                           Shape(sizes, {"width": 1.0}, {})).double()
        x = torch.randn(1, 1, *(dim.base_size for dim in graph.tensors["x"].dims), dtype=torch.float64)
        (out,), _ = model(None, inputs={"x": x})
        out.square().sum().backward()
        assert torch.linalg.matrix_rank(model.params["W__0"].grad).item() == min(
            sizes["n"], derivation.params["W"].geometry.base_uses)
    assert d.params["W"].geometry.base_uses > 1
    assert rank_one_lifts(d, "width", LIFTED) == {}
    assert _found(d, ("delta", "h"), LIFTED) == _expected(d, ("delta", "h"), None)


def _shared_dense_inputs(detached, separate_activations=False):
    g = Graph()
    n = g.dim("n", width=1, base_size=32)
    a = g.linear(g.input("x", n, encoding="dense"), n, "W")
    b = g.linear(g.input("z", n, encoding="dense"), n, "other", shared="W")
    b.producer.attrs["parameter_detached"] = detached
    if separate_activations:
        a, b = g.act(a, "tanh", "a"), g.act(b, "tanh", "b")
    h = g.act(g.add(a, b, "sum"), "tanh", "h")
    g.loss(g.linear(h, g.dim("out", base_size=8), "head"), CROSS_ENTROPY)
    g.freeze("head")
    return at_measurement(g, {name: dim.base_size for name, dim in g.dims.items()}, {}, batch=1, seq=1)


@pytest.mark.parametrize("detached", [True, False], ids=["detached", "two-contributors"])
def test_only_gradient_contributing_applications_count_towards_rank(detached):
    """A detached read changes the forward and its input gradient, but adds no term to the stored W gradient.
    The control activates each independent application separately, giving two independent backward factors."""
    import torch
    from tensor_engine.parameterization import parameterize
    from tensor_engine.torch_model import GraphModel, Shape
    from tensor_engine.validate import _verify_use_counts, measure

    g = _shared_dense_inputs(detached, separate_activations=not detached)
    d = derive_for(g, LIFTED)
    g = d.graph
    lifted = rank_one_lifts(d, "width", LIFTED)
    geometry = d.params["W"].geometry
    assert (geometry.uses, geometry.base_uses) == (ONE, 1 if detached else 2)
    torch.manual_seed(0)
    model = GraphModel(g, d, parameterize(d, LIFTED), Shape({"n": 32, "out": 8}, {"width": 1}, {})).double()
    inputs = {name: torch.randn(1, 1, 32, dtype=torch.float64) for name in ("x", "z")}
    (out,), rec = model(None, inputs=inputs, record=True)
    out.square().sum().backward()
    assert torch.linalg.matrix_rank(model.params["W__0"].grad).item() == (1 if detached else 2)
    if detached:
        assert lifted == {"W": Fraction(1, 2)}
        single = _copied(None)
        single.freeze("head")
        assert lifted == rank_one_lifts(derive_for(single, LIFTED), "width", LIFTED)
        assert _found(d, ("delta", "h"), LIFTED) == _expected(d, ("delta", "h"), Fraction(1, 2))
        _verify_use_counts(g, {"W": 1}, lambda t: [inputs[t.name]] if t.producer is None else rec[t.name],
                           lambda dim: dim.base_size, first=True)
        base = {name: dim.base_size for name, dim in g.dims.items()}
        _, _, _, executed = measure(g, LIFTED, "width", (1, 2), base, {}, batch=1, seq=1,
                                     seeds=1, derivation=d)
        assert executed.first_step is LIFTED
    else:
        assert lifted == {}
        assert _found(d, ("delta", "h"), LIFTED) == _expected(d, ("delta", "h"), None)
        with pytest.raises(ValueError, match="use-count: executed 2 outer-product terms"):
            _verify_use_counts(g, {"W": 1}, lambda t: [inputs[t.name]] if t.producer is None else rec[t.name],
                               lambda dim: dim.base_size, first=True)


def test_an_unknown_use_count_refuses_a_lift():
    """Without the measured counts a first gradient's rank is not decided: a nonzero lift is refused, not assumed."""
    d = derive_for(mlp(biases=False), ADAMUON)
    assert d.params["W_h1"].geometry.base_uses is None
    with pytest.raises(UnsupportedMeasurementError, match="uses per step at the measured counts are unknown"):
        rank_one_lifts(d, "width", ADAMUON)


def _tied_block(depths):
    """stream -> A -> W -> tanh -> B -> residual, W shared by every layer (`Graph.tie_depth`), at batch = sequence = 1
    with ``depths`` blocks recorded per stream."""
    g = Graph()
    n = g.dim("n", width=1, base_size=32)
    h = g.stream(g.input("x", n, encoding="dense"), "stream", depth=Mono.of(depth=1))
    h = g.residual(h, g.linear(g.act(g.linear(g.linear(h, n, "A"), n, "W"), "tanh", "t"), n, "B"), "res")
    g.loss(g.linear(h, g.dim("out", base_size=8), "head"), CROSS_ENTROPY)
    g.tie_depth("W")
    return at_measurement(g, {name: d.base_size for name, d in g.dims.items()}, depths, batch=1, seq=1)


def test_a_depth_tied_parameter_runs_once_per_layer():
    """The executor runs a tied W in each of L layers, so its first gradient sums L outer products (executed rank L):
    no rank-one lift. Independent per-layer A, B keep theirs; with the blocks unrecorded W's lift is refused."""
    import torch
    from tensor_engine.parameterization import parameterize
    from tensor_engine.torch_model import GraphModel, Shape
    layers = 4
    d = derive_for(_tied_block({"stream": layers}), LIFTED)
    torch.manual_seed(0)
    model = GraphModel(d.graph, d, parameterize(d, LIFTED),
                       Shape({"n": 32, "out": 8}, {"width": 1.0, "depth": 1.0}, {"stream": layers})).double()
    (out,), _ = model(None, inputs={"x": torch.randn(1, 1, 32, dtype=torch.float64)})
    out.square().sum().backward()
    assert {k: int(torch.linalg.matrix_rank(p.grad)) for k, p in model.params.items() if k[0] in "AW"} == {
        **{f"A__{layer}": 1 for layer in range(layers)}, "W__0": layers}
    assert set(rank_one_lifts(d, "width", LIFTED)) == {"A", "B"}
    with pytest.raises(UnsupportedMeasurementError, match="W: its executed uses per step at the measured counts are unknown"):
        rank_one_lifts(derive_for(_tied_block({}), LIFTED), "width", LIFTED)


@pytest.mark.parametrize("layers", [1, 4])
def test_measure_validates_executed_tied_layers_of_a_supplied_derivation(layers):
    from tensor_engine.validate import measure

    d = derive_for(_tied_block({"stream": 1}), LIFTED)
    base = {name: dim.base_size for name, dim in d.graph.dims.items()}
    assert rank_one_lifts(d, "width", LIFTED)["W"] > 0
    if layers == 1:
        _, _, _, executed = measure(d.graph, LIFTED, "width", (1, 2), base, {"stream": layers},
                                     batch=1, seq=1, seeds=1, derivation=d)
        assert executed.first_step is LIFTED
    else:
        with pytest.raises(ValueError, match=f"W: use-count: executed {layers} outer-product terms"):
            measure(d.graph, LIFTED, "width", (1, 2), base, {"stream": layers},
                    batch=1, seq=1, seeds=1, derivation=d)


@pytest.mark.parametrize("layers", [1, 4])
def test_depth_tied_executions_on_a_joint_axis_do_not_get_a_rank_one_bound(layers):
    """Even one layer at the base becomes several on the joint width/depth ray: the shared W's use count grows there
    with its layers, so no rank-one gradient is certified on that ray."""
    g = _tied_block({"stream": layers})
    g.freeze("A", "B", "head")
    joint = g.along({"width": Fraction(1), "depth": Fraction(1)})
    d = derive_for(joint, LIFTED)
    assert d.params["W"].geometry.base_uses == layers        # one per executed layer (`ParamGeometry.uses`)
    assert rank_one_lifts(d, "t", LIFTED) == {}
    assert bounds(d, d, "t", LIFTED) == bounds(d, d, "t", None)

    # At one fixed layer the same parameter really has one use, so the guard still admits its lift.
    if layers == 1:
        fixed_depth = derive_for(g.along({"width": Fraction(1)}), LIFTED)
        assert rank_one_lifts(fixed_depth, "t", LIFTED)["W"] > 0


def _looped(layers: int, tokens: int, width: int) -> Graph:
    """A looped block: one W shared by every layer (`Graph.tie_depth`) of a residual stream, ``tokens`` positions per
    step, measured counts declared (`at_measurement`)."""
    g = Graph()
    n = g.dim("n", width=1, base_size=width)
    h = g.stream(g.input("x", n, encoding="dense"), "stream", depth=Mono.of(depth=1))
    h = g.residual(h, g.linear(g.act(g.linear(h, n, "W"), "tanh", "t"), n, "B"), "res")
    g.loss(g.linear(h, g.dim("out", base_size=8), "head"), CROSS_ENTROPY)
    g.tie_depth("W")
    return at_measurement(g, {name: dim.base_size for name, dim in g.dims.items()}, {"stream": layers}, batch=1,
                          seq=tokens)


AUTO_MUON = MUON.with_settings(rank="auto")     # Muon reading its rank off the declared counts (`calculus.read_rank`)


def test_a_tied_parameter_counts_every_layer_it_runs_in():
    """A looped transformer (24 tied layers, 512 tokens per step, width 1024): the shared W's gradient sums L T outer
    products, so its rank is min(L T, n) on every ray, 1024 (the fan) at the base. Along width the fixed L T is the
    limit's, past where the fan meets it at 24 x 512 / 1024 = 12x; below that the full-rank regime the executed step
    shows. Counting one layer (T = 512, below the fan) reads no crossover, so the full-rank regime at these widths goes
    unreported, and on the joint ray its rank would not grow. Muon's and Shampoo's entries are those of a declared cap
    L (counted rank min(L, n)) on undeclared counts."""
    from dataclasses import replace
    from tensor_engine.calculus import read_rank

    g = _looped(24, 512, 1024)
    geometry = param_geometry(g)["W"]
    assert (geometry.uses, geometry.base_uses) == (Mono.of(depth=1), 24 * 512)
    n, layers = Mono.of(width=1), Mono.of(depth=1)
    reading = read_rank(geometry, AUTO_MUON.transform)
    assert (reading.rank, reading.base) == (ExactRank(mono_min((layers, n))), 1024)
    assert [(c.axis, c.holds, c.ratio, [t.input for t in c.counts]) for c in reading.crossings] == [
        ("width", "above", 24 * 512 / 1024, ["fan_in", "uses"])]
    one_layer = replace(geometry, uses=ONE, base_uses=512)
    assert read_rank(one_layer, AUTO_MUON.transform).crossings == ()
    w = g.params["W"]
    for optimizer in (AUTO_MUON, SHAMPOO2):
        def read(at, opt=optimizer):
            return opt.transform_for(w, at).entry(ONE, at.read_fan_in, at.fan_out)
        counted, single = read(geometry), read(one_layer)
        assert counted == read(replace(geometry, base_uses=None), optimizer.with_settings(rank=layers))
        assert counted.get("width") == single.get("width") and counted.get("depth") == single.get("depth")
        assert counted.at({"width": Fraction(1), "depth": Fraction(1)}) != single.at({"width": Fraction(1),
                                                                                     "depth": Fraction(1)})


@pytest.mark.parametrize("layers, tokens, width", [(2, 32, 64), (2, 4, 64)],
                         ids=["layers-meet-the-base-width", "layers-below-widths"])
def test_a_tied_parameters_measured_change_matches_its_limit_rank(layers, tokens, width):
    """Executed through `measure` (W trained alone, 1-4x the base width 64). L T = 64 meets it, L T = 8 is below it:
    both read the fixed rank the layers' count makes in the limit (entry n^-1 along width), measured at or past its
    crossover, and the measured change of W's output matches the engine's exponent. Negative control: W stepped with
    the full-rank lr (entry n^-1/2: the lr n^1/2 smaller) moves that change's slope by -1/2, and the check fails."""
    from dataclasses import replace
    from tensor_engine.validate import compare, measure

    g = _looped(layers, tokens, width)
    g.freeze("B", "head")
    d = derive_for(g, AUTO_MUON)
    r = d.params["W"]

    def entry_at(geometry):
        return AUTO_MUON.transform_for(r.param, geometry).entry(ONE, geometry.read_fan_in, geometry.fan_out)
    assert entry_at(r.geometry).get("width") == -1
    full = MUON.transform.entry(ONE, r.geometry.read_fan_in, r.geometry.fan_out)
    ratios, base = (1, 2, 4), {name: dim.base_size for name, dim in d.graph.dims.items()}
    assert all(c.crossover <= min(ratios) for c in d.crossovers_along("width", step=1).get(("delta", "W"), ())
               if c.claim == "rank reading" and c.tensor == "W")

    def delta_error(edit=None, seed_set=0) -> float:
        _, rules, data, executed = measure(d.graph, AUTO_MUON, "width", ratios, base, {"stream": layers}, batch=1,
                                           seq=tokens, seeds=2, seed_offset=2 * seed_set, derivation=d,
                                           edit_rules=edit)
        rows = {ratio: {("delta", "W"): row[("delta", "W")]} for ratio, row in data.items()}
        (check,) = compare(d.graph, d, "width", ratios, rows, rules, executed=replace(executed, optimizer=None))
        return check.error

    assert fresh(lambda k: delta_error(seed_set=k), 0.0, None).conforms(0.0)         # the slope's seed-set band
    shift = (entry_at(r.geometry) - full).get("width")       # the full-rank reading's lr over the derived one

    def full_rank_lr(rules):
        rules["W"] = replace(rules["W"], lr=rules["W"].lr + Mono.of(width=shift))
        return rules
    assert shift == Fraction(-1, 2)
    assert abs(delta_error(full_rank_lr)) > 0.35


def _conditioned(layers: int, tokens: int) -> Graph:
    """A looped block whose tied W reads the stream, beside a tied projection P of an input computed before the stream
    (a conditioning vector, an encoder's output) and a tied lookup K of the graph's ids, both inside the block."""
    g = Graph()
    n, vocab = g.dim("n", width=1, base_size=64), g.dim("vocab", base_size=32)
    x, c, ids = g.input("x", n, encoding="dense"), g.input("c", n, encoding="dense"), g.input("ids", vocab)
    h = g.stream(x, "stream", depth=Mono.of(depth=1))
    mixed = g.add(g.add(g.linear(h, n, "W"), g.linear(c, n, "P"), "wp"), g.linear(ids, n, "K"), "mixed")
    h = g.residual(h, g.act(mixed, "tanh", "t"), "res")
    g.loss(g.linear(h, g.dim("out", base_size=8), "head"), CROSS_ENTROPY)
    g.tie_depth("W", "P", "K")
    return at_measurement(g, {name: dim.base_size for name, dim in g.dims.items()}, {"stream": layers}, batch=1,
                          seq=tokens)


def test_a_tied_use_counts_layers_only_where_its_input_changes_between_them():
    """Sum_l delta_l x_l^T has L B T terms where x_l is each layer's stream (W), but B T where every layer reads the same
    x: a projection of an input computed before the stream (P, a cross-attention K / V of an encoder's output, a
    looped DiT's adaLN projection) or a lookup of the graph's ids (K, whose rows read are then one layer's too). The
    executed check (`measure`) counts the same, and at B T = 1 P keeps its first-step lift."""
    from tensor_engine.validate import measure

    layers, tokens = 8, 16
    geometry = param_geometry(_conditioned(layers, tokens))
    assert {name: geometry[name].base_uses for name in ("W", "P", "K")} == {
        "W": layers * tokens, "P": tokens, "K": tokens}
    assert (geometry["W"].uses, geometry["P"].uses) == (Mono.of(depth=1), ONE)
    assert geometry["K"].base_read_fan_in == min(32, tokens)
    d = derive_for(_conditioned(layers, tokens), AUTO_MUON)
    base = {name: dim.base_size for name, dim in d.graph.dims.items()}
    measure(d.graph, AUTO_MUON, "width", (1, 2), base, {"stream": layers}, batch=1, seq=tokens, seeds=1,
            derivation=d)
    single = derive_for(_conditioned(layers, 1), LIFTED)
    assert "P" in rank_one_lifts(single, "width", LIFTED) and "W" not in rank_one_lifts(single, "width", LIFTED)


def _fed(feed, zero_writes: bool = False, layers: int = 4, tokens: int = 8) -> Graph:
    """A looped block (W tied, reading the stream) whose tied projection P reads ``feed(g, c)``: a block op on an
    input c computed before the stream. ``zero_writes``: the block's write starts at zero (a zero-init readout)."""
    g = Graph()
    n = g.dim("n", width=1, base_size=64)
    x, c = g.input("x", n, encoding="dense"), g.input("c", n, encoding="dense")
    h = g.stream(x, "stream", depth=Mono.of(depth=1))
    mixed = g.add(g.linear(h, n, "W"), g.linear(feed(g, c), n, "P"), "mixed")
    h = g.residual(h, g.linear(g.act(mixed, "tanh", "t"), n, "B", zero_init=zero_writes), "res")
    g.loss(g.linear(h, g.dim("out", base_size=8), "head"), CROSS_ENTROPY)
    g.tie_depth("W", "P", *(name for name in g.params if name.startswith("tied_")))
    return at_measurement(g, {name: dim.base_size for name, dim in g.dims.items()}, {"stream": layers}, batch=1,
                          seq=tokens)


def _buffered(g, c):
    out = g.offset(c, "o", value=1.0)
    out.producer.attrs["buffer"] = "o_buffer"       # a per-layer buffer (`GraphModel.fixed_buffer`)
    return out


FEEDS = {   # (P's input from c, whether it may differ between layers, executable here, equal at step one)
    "tied norm": (lambda g, c: g.norm(c, "tied_norm"), False, True, True),
    "untied ones gain": (lambda g, c: g.gain(c, "gain", dims=c.dims), True, True, True),
    "tied shortconv": (lambda g, c: g.shortconv(c, g.dim("taps", base_size=3), "tied_conv"), False, True, True),
    "untied random matrix": (lambda g, c: g.linear(c, c.dims[-1], "U"), True, True, False),
    "dropout": (lambda g, c: g.dropout(c, 0.1, "drop"), True, True, False),
    "per-layer buffer": (_buffered, True, False, False),
}


def _measured(g, layers: int, tokens: int, step: int = 1):
    from tensor_engine.validate import measure

    d = derive_for(g, AUTO_MUON)
    return measure(d.graph, AUTO_MUON, "width", (1, 2), {name: dim.base_size for name, dim in d.graph.dims.items()},
                   {"stream": layers}, batch=1, seq=tokens, seeds=1, derivation=d, step=step)


@pytest.mark.parametrize("feed", list(FEEDS))
def test_a_tied_use_reads_what_may_differ_between_layers(feed):
    """P may meet a different input at each layer, at any step, exactly where what feeds it may (`roles.layer_varying`):
    an untied parameter (even ones-initialised: its copies' updates differ), a fresh dropout mask, a per-layer buffer;
    not a tied map, nor a cross-position one without per-layer state. `measure` counts the distinct inputs P's
    executions recorded and agrees; the untied ones gain's copies coincide at step one, which the count does not read
    (refused there), and differ from step two (L T executed). The per-layer buffer's values come from a traced module:
    structural only."""
    from tensor_engine.validate import UnsupportedMeasurementError

    build, varies, executable, equal_at_init = FEEDS[feed]
    layers, tokens = 4, 8
    g = _fed(build, layers=layers, tokens=tokens)
    assert param_geometry(g)["P"].base_uses == (layers * tokens if varies else tokens)
    if not executable:
        return
    if varies and equal_at_init:
        with pytest.raises(UnsupportedMeasurementError, match="P: use-count: fewer executed outer-product terms at "
                           "the first step"):
            _measured(g, layers, tokens)
        _measured(g, layers, tokens, step=2)
    else:
        _measured(g, layers, tokens)


def test_a_stream_with_zero_writes_counts_every_layer_from_step_two():
    """All of the block's writes start at zero, so at step one every layer reads the stream's start (T executed terms
    for the tied W, refused: a coincidence of init the count does not read); from step two the writes are not zero and
    W's gradient has L T terms, as `measure` counts on the recorded stream (start, then each block output). The
    non-zero twin executes L T at step one."""
    from tensor_engine.validate import UnsupportedMeasurementError

    layers, tokens = 4, 8
    zero, twin = (_fed(lambda g, c: c, zero_writes=z, layers=layers, tokens=tokens) for z in (True, False))
    assert param_geometry(zero)["W"].base_uses == param_geometry(twin)["W"].base_uses == layers * tokens
    with pytest.raises(UnsupportedMeasurementError, match="W: use-count: fewer executed outer-product terms at the "
                       "first step"):
        _measured(zero, layers, tokens)
    _measured(zero, layers, tokens, step=2)
    _measured(twin, layers, tokens)


@pytest.mark.parametrize("feed, zero_writes, wrong", [("untied ones gain", False, "P"),
                                                     ("untied random matrix", True, "W"),
                                                     ("untied random matrix", False, "W")])
def test_a_wrong_declared_count_fails_at_step_one(feed, zero_writes, wrong, monkeypatch):
    """The first-step refusal covers only a shortfall the init coincidence explains exactly (`roles.init_coincident`):
    a declared count one term too large still fails there, on a coincident use (the ones gain's P, W under zero
    writes) or not."""
    from tensor_engine import validate

    layers, tokens = 4, 8
    declared = validate._expected_uses
    monkeypatch.setattr(validate, "_expected_uses", lambda counted, ratios: {
        name: count + (name == wrong) for name, count in declared(counted, ratios).items()})
    message = f"{wrong}: use-count: executed .* the derivation declares {layers * tokens + 1}"
    with pytest.raises(ValueError, match=message):
        _measured(_fed(FEEDS[feed][0], zero_writes=zero_writes, layers=layers, tokens=tokens), layers, tokens)


def test_the_init_coincidence_is_read_from_structure():
    """Zero writes summed into the stream, a ones gain's untied copies: their uses' inputs coincide across layers at
    init (`roles.init_coincident`); a random untied copy, dropout or a stream with a nonzero write do not."""
    from tensor_engine.roles import init_coincident

    for feed, (build, *_) in FEEDS.items():
        for zero_writes in (True, False):
            g = _fed(build, zero_writes=zero_writes)
            ids = {op.param.name: id(op) for op in g.ops if op.param is not None}
            coincident = init_coincident(g, "stream")
            assert (ids["P"] in coincident) == (feed == "untied ones gain"), (feed, zero_writes)
            assert (ids["W"] in coincident) == zero_writes, (feed, zero_writes)


def _zero_write_stream(kind: str) -> Graph:
    """A tied W reading a looped stream whose only write (B) starts at zero: summed (``residual``), mixed with the
    stream by learned weights (``hyper``) or interpolated toward it (``ngpt``)."""
    g = Graph()
    n = g.dim("n", width=1, base_size=64)
    x = g.input("x", n, encoding="dense")
    if kind == "hyper":
        copies = g.dim("copies", base_size=2)
        h = g.stream(g.expand(x, (copies, n), "spread", new=(0,)), "stream", depth=Mono.of(depth=1))
        mixing = g.sinkhorn(g.bias(g.linear(x, (copies, copies), "W_res"), "S_res", zero_init=True), copies, copies,
                            "mixing")
        write = g.act(g.linear(x, (copies,), "W_post"), "sigmoid", name="write")
        h = g.hyper_residual(h, mixing, write, g.linear(g.act(g.linear(h, n, "W"), "tanh", "t"), n, "B",
                                                         zero_init=True), "res")
        h = g.mix(g.act(g.linear(x, (copies,), "W_pre"), "sigmoid", name="pre"), h, copies, "collapse")
    else:
        h = g.stream(x, "stream", depth=Mono.of(depth=1))
        branch = g.linear(g.act(g.linear(h, n, "W"), "tanh", "t"), n, "B", zero_init=True)
        h = g.residual(h, branch, "res", normalized="alpha" if kind == "ngpt" else None)
    g.loss(g.linear(h, g.dim("out", base_size=8), "head"))
    g.tie_depth("W")
    return at_measurement(g, {name: dim.base_size for name, dim in g.dims.items()}, {"stream": 4}, batch=1, seq=8)


@pytest.mark.parametrize("kind", ["residual", "hyper", "ngpt"])
def test_only_a_summed_zero_write_keeps_the_stream_coincident(kind):
    """Zero writes leave the stream the same in every layer at init only where the update adds them to it; a
    hyper-residual's learned mixing and nGPT's interpolation move the stream with zero writes too."""
    from tensor_engine.roles import init_coincident, layer_varying

    g = _zero_write_stream(kind)
    w = next(op for op in g.ops if op.param is not None and op.param.name == "W")
    assert id(w) in layer_varying(g, "stream")
    assert (id(w) in init_coincident(g, "stream")) == (kind == "residual")


def _mixed_uses(layers: int, tokens: int) -> Graph:
    """One tied W read on the stream under zero writes (coincident at init) and, as a second use, on an untied random
    projection of c (not coincident)."""
    g = Graph()
    n = g.dim("n", width=1, base_size=64)
    x, c = g.input("x", n, encoding="dense"), g.input("c", n, encoding="dense")
    h = g.stream(x, "stream", depth=Mono.of(depth=1))
    mixed = g.add(g.linear(h, n, "W"), g.linear(g.linear(c, n, "U"), n, "W_c", shared="W"), "mixed")
    h = g.residual(h, g.linear(g.act(mixed, "tanh", "t"), n, "B", zero_init=True), "res")
    g.loss(g.linear(h, g.dim("out", base_size=8), "head"), CROSS_ENTROPY)
    g.tie_depth("W")
    return at_measurement(g, {name: dim.base_size for name, dim in g.dims.items()}, {"stream": layers}, batch=1,
                          seq=tokens)


def test_a_parameters_coincident_and_varying_uses_explain_its_shortfall_together(monkeypatch):
    """W's two uses declare 2 L T; at step one the stream use executes T (coincident) and the other L T, so
    (L + 1) T: refused as explained; a declaration one too large raises; from step two 2 L T executes (2 L T = 48
    below the width 64, so the rank reads it)."""
    from tensor_engine import validate
    from tensor_engine.roles import init_coincident
    from tensor_engine.validate import UnsupportedMeasurementError

    layers, tokens = 4, 6
    g = _mixed_uses(layers, tokens)
    coincident = init_coincident(g, "stream")
    assert [id(op) in coincident for op in g.ops if op.param is not None and op.param.name == "W"] == [True, False]
    assert param_geometry(g)["W"].base_uses == 2 * layers * tokens
    with pytest.raises(UnsupportedMeasurementError, match="W: use-count: fewer executed outer-product terms"):
        _measured(g, layers, tokens)
    _measured(g, layers, tokens, step=2)
    declared = validate._expected_uses
    monkeypatch.setattr(validate, "_expected_uses", lambda counted, ratios: {
        name: count + (name == "W") for name, count in declared(counted, ratios).items()})
    with pytest.raises(ValueError, match=f"W: use-count: executed {(layers + 1) * tokens} outer-product terms"):
        _measured(g, layers, tokens)


def test_a_tied_use_reads_every_layers_distinct_inputs():
    """A looped position-wise block on one-hot ids (V = 64, width 256, 8 layers, 512 positions): each layer's stream
    takes at most V values, but the tied W meets L V = 512 > n distinct inputs over the layers, so its rank is the fan
    at the base, and L V the limit's along width past 512 / 256 = 2x (one layer's V would be below the fan, with no
    crossover)."""
    from tensor_engine.calculus import read_rank

    g = Graph()
    n, vocab = g.dim("n", width=1, base_size=256), g.dim("vocab", base_size=64)
    h = g.stream(g.linear(g.input("ids", vocab), n, "E"), "stream", depth=Mono.of(depth=1))
    h = g.residual(h, g.act(g.linear(h, n, "W"), "tanh", "t"), "res")
    g.loss(g.linear(h, g.dim("out", base_size=8), "head"))
    g.tie_depth("W")
    geometry = param_geometry(at_measurement(g, {name: dim.base_size for name, dim in g.dims.items()},
                                             {"stream": 8}, batch=1, seq=512))["W"]
    assert geometry.input_set == (Mono.of(depth=1), 8 * 64)
    reading = read_rank(geometry, AUTO_MUON.transform)
    assert (reading.rank, reading.base) == (ExactRank(mono_min((Mono.of(depth=1), Mono.of(width=1)))), 256)
    assert [(c.axis, c.holds, c.ratio, c.counts[1].input) for c in reading.crossings] == [
        ("width", "above", 8 * 64 / 256, "input_set")]


def test_a_routed_members_count_is_not_verified_from_one_step():
    """A routed expert's rank rests on its routing share of the step's uses (`param_geometry.use_terms`), which no one
    executed step reproduces: `counted_uses` returns it apart with why, and `measure` refuses."""
    from tensor_engine.errors import UnsupportedMeasurementError
    from tensor_engine.primitives.route import moe_block
    from tensor_engine.validate import counted_uses, measure

    g = moe_block()
    base = {name: dim.base_size or 16 for name, dim in g.dims.items()}
    d = derive_for(at_measurement(g, base, {}, batch=2, seq=8), AUTO_MUON)
    assert d.params["W_up"].geometry.routed != (None,)
    counted, unverified, _ = counted_uses(d, AUTO_MUON, {}, first=False)
    assert "W_up" in unverified and "W_up" not in counted
    with pytest.raises(UnsupportedMeasurementError, match="W_up: use-count: a routed member"):
        measure(d.graph, AUTO_MUON, "width", (1, 2), base, {}, batch=2, seq=8, seeds=1, derivation=d)


def test_a_routed_members_first_step_count_leaves_its_rows_undetermined():
    """Default Muon's rules read no count, only its first step's rank does (`counted_uses`' third value): a routed
    member's first-step rows are unread with why (`Executed.unread`), the measurement runs."""
    from tensor_engine.primitives.route import moe_block
    from tensor_engine.validate import counted_uses, measure

    g = moe_block()
    base = {name: dim.base_size or 16 for name, dim in g.dims.items()}
    d = derive_for(at_measurement(g, base, {}, batch=2, seq=8), MUON)
    _, unverified, capped = counted_uses(d, MUON, {}, first=True)
    assert "W_up" in unverified and "W_up" in capped
    executed = measure(d.graph, MUON, "width", (1, 2), base, {}, batch=2, seq=8, seeds=1, derivation=d)[3]
    assert "routing share" in executed.unread["own", "W_up"]


def _overlapping_streams():
    g = Graph()
    n = g.dim("n", width=1, base_size=32)
    outer = g.stream(g.input("x", n, encoding="dense"), "outer", depth=Mono.of(outer_depth=1))
    inner = g.stream(outer, "inner", depth=Mono.of(inner_depth=1))
    h = g.act(g.linear(inner, n, "W"), "tanh", "h")
    h = g.residual(outer, g.residual(inner, h, "inner_res"), "outer_res")
    g.loss(g.linear(h, g.dim("out", base_size=8), "head"), CROSS_ENTROPY)
    g.tie_depth("W")
    g.freeze("head")
    depths = {"outer": 1, "inner": 1}
    return at_measurement(g, {name: dim.base_size for name, dim in g.dims.items()}, depths, batch=1, seq=1)


@pytest.mark.parametrize("optimizer", [ADAM, MUON], ids=lambda o: o.name)
def test_overlapping_stream_blocks_refuse_only_a_lift(optimizer):
    """An undecided count is refused only where the readings show a lift: Adam's and Muon's actions do not change at
    rank one, so their first step is measured (the LIFTED lift below is refused)."""
    from tensor_engine.validate import measure

    g = _overlapping_streams().along({"width": Fraction(1), "outer_depth": Fraction(1)})
    d = derive_for(g, optimizer)
    base = {name: dim.base_size for name, dim in g.dims.items()}
    assert rank_one_lifts(d, "t", optimizer) == {}
    assert bounds(d, d, "t", optimizer) == bounds(d, d, "t", None)
    _, _, data, executed = measure(g, optimizer, "t", (1, 2), base, {"outer": 1, "inner": 1}, batch=1, seq=1,
                                   seeds=1, derivation=d)
    assert executed.first_step is optimizer and set(data) == {1, 2}


def test_overlapping_stream_blocks_refuse_a_lift_on_a_joint_width_depth_ray():
    """The outer walk repeats W even with one recorded inner layer: its gradient rank grows with outer depth."""
    import torch
    from tensor_engine.parameterization import parameterize
    from tensor_engine.roles import blocks
    from tensor_engine.torch_model import GraphModel, Shape

    g = _overlapping_streams()
    depths = {"outer": 1, "inner": 1}
    d = derive_for(g.along({"width": Fraction(1), "outer_depth": Fraction(1)}), LIFTED)
    use = next(op for op in d.graph.ops if op.param is not None and op.param.name == "W")
    assert [name for name, block in blocks(d.graph).items() if use in block.ops] == ["outer", "inner"]
    assert d.params["W"].geometry.base_uses is None          # nested blocks: the walk's repeats are not counted

    for ratio in (1, 2, 4):
        torch.manual_seed(0)
        model = GraphModel(d.graph, d, parameterize(d, LIFTED),
                           Shape({"n": 32, "out": 8}, {"t": ratio}, depths)).double()
        (out,), recorded = model(None, inputs={"x": torch.randn(1, 1, 32 * ratio, dtype=torch.float64)},
                                record=True)
        out.square().sum().backward()
        assert len(recorded[use.output.name]) == ratio
        assert torch.linalg.matrix_rank(model.params["W__0"].grad).item() == ratio

    for read in (lambda: rank_one_lifts(d, "t", LIFTED), lambda: bounds(d, d, "t", LIFTED)):
        with pytest.raises(UnsupportedMeasurementError, match="W: overlapping-stream-blocks"):
            read()


def test_a_sign_reading_lifts_at_its_declared_positions_and_refuses_them_growing():
    """Balanced reads a sum over positions ("sign") at more terms and the aligned outer product at one (`Balanced`):
    at one use its declared P_eff (1) dilutes neither, so the lift is the gains' difference, here none; declared
    growing along the axis, beyond the one use's terms, it is a misdeclaration and refused."""
    from tensor_engine.update_norms import Balanced
    opt = Chain(Balanced(rank="auto"))
    graph = at_measurement(mlp(2), {"in": 32, "hidden": 32, "out": 32}, {}, batch=1, seq=1)
    d = derive_for(graph, opt, init_independent_of=("depth",))
    r = d.params["W_in"]
    one = opt.with_settings_for(r.param, r.geometry, moving=True, rank="one").first_step_probe()
    assert {o.structure_for(r.param, r.geometry) for o in (one, opt)} >= {"sign"}
    assert rank_one_lifts(d, "width", opt) == {}
    for op in d.graph.ops:
        if op.param is not None and op.param.name == "W_in":
            op.attrs["positions"] = Mono.of(width=1)
    with pytest.raises(UnsupportedMeasurementError, match="W_in: its sign reading's declared P_eff"):
        rank_one_lifts(d, "width", opt)


def test_a_reduced_query_over_the_sequence_has_no_sequence_base_uses():
    """A fixed sequence reduced to one query (keepdim) attending over the sequence: its count's exponent is the
    sequence's (both fixed), its executed length is not; the matrix after the attend gets batch x 1 base uses (its one
    executed query), not batch x seq, the one reading the sequence the latter."""
    from tensor_engine import Graph
    from tensor_engine.validate import at_measurement
    g = Graph()
    head = g.dim("head")
    x = g.linear(g.input("x", head, encoding="dense"), head, "W_x")
    query = g.position_reduce(g.input("q", head, encoding="dense"), "query",
                              keepdim=True)
    probs = g.softmax(g.contract(query, x, over=head, name="scores"), "probs", mask="none")
    g.loss(g.linear(g.attend(probs, x, "read"), head, "W_o"))
    measured = at_measurement(g, {"head": 4}, {}, batch=2, seq=8)
    assert measured.base_uses.get("W_x") == 2 * 8
    assert measured.base_uses.get("W_o") == 2
