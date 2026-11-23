import copy
import dataclasses
import functools
import itertools
import math
import sys

import numpy as np
import pytest
import torch
from scipy import integrate

from experiments import normalized_stream_constants as constants
from experiments.normalized_stream_common import block_values, forward, stream_states
from experiments.normalized_stream_constants import (
    SKIPPED,
    _chi2_cells,
    _gordon,
    _product_operator,
    _skipped_bound,
    branch_derivative_moments,
    drift_terms,
    embedding_probability,
    init_suffix_bound,
    operator_constant,
    operator_variance,
    per_block_bounds,
    sphere_mean,
    stream_eps_bounds,
    stream_eps_scan,
    stream_eps_tail,
    suffix_scan,
    truncated_moments,
    widened,
    width_factor,
)
from experiments.normalized_stream_depth import build_case
from experiments.normalized_stream_transport import (
    FRAME_COLUMNS,
    SAMPLE_COLUMNS,
    _flat_block,
    _interval_insertion,
    _minimal_rotation,
    _patterns,
    _residual_factor,
    _tangent,
    _trained_paths,
    _transport_statistics,
    algebraic_change,
    block_tangent_jacobians,
    coherent_control,
    coupled_insertion_change,
    flip_coupling,
    frame_samples,
    frame_scalars,
    full_insertions,
    init_measurement,
    init_statistics,
    insertion_norms,
    insertion_nulls,
    main,
    mean_map_scale,
    measure_model,
    moving_frame_maps,
    null_maps,
    operator_deviations,
    per_block_measurement,
    pre_normalisation,
    redraw_init,
    relu_flips,
    rotation_coupled,
    rotation_drift,
    run_case,
    run_insertion_case,
    run_series_case,
    second_order_case,
    second_order_coefficients,
    sign_cross_ratio,
    sphere_tangents,
    suffix_measurement,
    suffix_norms,
    state_rotations,
    stream_eps,
    stream_eps_statistics,
    transported_perturbations,
)
from tensor_engine import torch_ops
from tensor_engine.activations import ACTIVATIONS, resolve
from tensor_engine.model_zoo.models import deep_transformer, prenorm_mlp_stack
from tensor_engine.torch_optim import EngineOptimizer
from tests.normalized_stream_shared import shared_derivation  # noqa: F401

pytestmark = pytest.mark.usefixtures("shared_derivation")


@pytest.fixture(scope="module")
def shipped_moments():
    """``branch_derivative_moments`` at the shipped branch eps 1e-12, once per (width, lower) in this module."""
    return functools.cache(lambda width, lower=False: branch_derivative_moments(width, 1e-12, lower=lower))


def test_transport_measurement_measures_the_init_and_the_interpolated_adam_path():
    """Rows are ``measure_model`` at init, then at t = 0, 1/2, 1 between consecutive Adam iterates (the first step's
    recomputed here by hand); consecutive segments share their endpoint."""
    rows = run_case(4, 2, 0, 0.05)

    assert [(step, t) for step, t, *_ in rows] == [
        (0, 0.0),
        (1, 0.0), (1, 0.5), (1, 1.0),
        (2, 0.0), (2, 0.5), (2, 1.0),
    ]
    initial_model, model, _, _ = _trained_point(4, 2, 0, 0.05)
    midpoint = copy.deepcopy(initial_model)
    with torch.no_grad():
        for name, value in midpoint.params.items():
            value.copy_((initial_model.params[name] + model.params[name]) / 2)
    x = torch.ones(1, 1, 1, dtype=torch.float64)
    for row, point in ((rows[0], initial_model), (rows[2], midpoint), (rows[3], model)):
        assert row[2:] == pytest.approx(dataclasses.astuple(measure_model(point, x)), rel=1e-10)
    assert rows[1][2:] == pytest.approx(rows[0][2:], rel=1e-12)
    assert rows[4][2:] == pytest.approx(rows[3][2:], rel=1e-12)
    for _, _, transport, median, full_maximum, growth, branch_rms, pre_rms in rows:
        assert transport > 0
        assert 0 < median <= full_maximum <= transport
        assert torch.isfinite(torch.tensor(growth))
        assert branch_rms > 0
        assert pre_rms > 0


def test_transport_measurement_detects_a_large_step_multiplier():
    model, x, _, _ = build_case(4, 1, 0, "alpha_half", 0.05)
    baseline = measure_model(model, x).maximum
    changed = copy.deepcopy(model)
    changed.params["step__0"].data.fill_(8.0)

    assert measure_model(changed, x).maximum > 2 * baseline


def test_cached_block_jacobian_matches_shipped_block_jvp():
    model, x, _, _ = build_case(5, 2, 3, "alpha_half", 0.05)
    _, recorded = forward(model, x, record=True)
    states = stream_states(recorded)
    raw = torch.arange(5, dtype=x.dtype).reshape_as(states[0])
    vector = _tangent(states[0]) @ raw.reshape(-1)

    _, jvp = torch.func.jvp(_flat_block(model, 0, states[0].shape),
                            (states[0].reshape(-1),), (vector.reshape(-1),))
    expected = _tangent(states[1]) @ jvp.reshape(-1)

    assert torch.allclose(block_tangent_jacobians(model, states)[0] @ raw.reshape(-1), expected,
                          rtol=1e-12, atol=1e-12)


def test_suffix_composition_matches_autograd_jacobian_of_the_multi_block_forward():
    model, x, _, _ = build_case(8, 4, 1, "alpha_half", 0.05)
    _, recorded = forward(model, x, record=True)
    states = stream_states(recorded)
    flat = [state.reshape(-1) for state in states]

    def tangent(h):
        return torch.eye(h.numel(), dtype=h.dtype) - torch.outer(h, h) / h.square().sum()

    def norm(start, stop):
        def chain(h):
            value = h.reshape(states[0].shape)
            for layer in range(start, stop):
                value = block_values(model, layer, value)["res"]
            return value.reshape(-1)

        jacobian = torch.autograd.functional.jacobian(chain, flat[start])
        return float(torch.linalg.matrix_norm(tangent(flat[stop]) @ jacobian @ tangent(flat[start]), ord=2))

    depth = len(states) - 1
    expected_all = {(start, stop): norm(start, stop)
                    for start in range(depth) for stop in range(start + 1, depth + 1)}
    full = torch.tensor([expected_all[start, depth] for start in range(depth)], dtype=torch.float64)
    maximum, median, full_maximum, _ = _transport_statistics(block_tangent_jacobians(model, states))

    assert maximum == pytest.approx(max(expected_all.values()), rel=1e-9)
    assert full_maximum == pytest.approx(float(full.max()), rel=1e-9)
    assert median == pytest.approx(float(full.median()), rel=1e-9)


def test_suffix_norms_are_the_full_interval_norms_of_every_start():
    model, x, _, _ = build_case(8, 5, 2, "alpha_half", 0.05)
    _, recorded = forward(model, x, record=True)
    jacobians = block_tangent_jacobians(model, stream_states(recorded))
    norms = suffix_norms(jacobians)
    explicit = []
    for start in range(len(jacobians)):
        product = torch.eye(jacobians[0].shape[0], dtype=torch.float64)
        for jacobian in jacobians[start:]:
            product = jacobian @ product
        explicit.append(float(torch.linalg.matrix_norm(product.detach(), ord=2)))

    assert norms == pytest.approx(explicit, rel=1e-12)
    assert max(norms) == pytest.approx(_transport_statistics(jacobians)[2], rel=1e-12)


def test_suffix_measurement_reports_shipped_and_null_endpoint_and_suffix_max():
    (width, depth, seed, endpoint, max_suffix, null_endpoint, null_max), = suffix_measurement([6], [3], 1)
    model, x, _, _ = build_case(6, 3, 0, "alpha_half")
    _, recorded = forward(model, x, record=True)
    shipped = suffix_norms(block_tangent_jacobians(model, stream_states(recorded)))
    null = suffix_norms(null_maps(6, 3, 0, "ginibre"))

    assert (width, depth, seed) == (6, 3, 0)
    assert (endpoint, max_suffix) == pytest.approx((shipped[0], max(shipped)), rel=1e-12)
    assert (null_endpoint, null_max) == pytest.approx((null[0], max(null)), rel=1e-12)


def test_pre_normalisation_sum_renormalises_to_the_recorded_block_output():
    model, x, _, _ = build_case(6, 4, 2, "alpha_half", 0.05)
    _, recorded = forward(model, x, record=True)
    states = stream_states(recorded)

    for layer, (state, output) in enumerate(zip(states[:-1], states[1:], strict=True)):
        pre = pre_normalisation(model, layer, state)
        assert torch.allclose(torch_ops.norm(pre, (-1,)), output, rtol=1e-12, atol=1e-12)


def _product(maps, size):
    return functools.reduce(lambda result, matrix: matrix @ result, maps, torch.eye(size, dtype=torch.float64))


def _norm(matrix):
    return float(torch.linalg.matrix_norm(matrix, ord=2))


def test_insertion_norms_match_explicit_enumeration_of_ordered_insertions():
    depth, size = 5, 3
    generator = torch.Generator().manual_seed(0)
    base = [torch.eye(size, dtype=torch.float64) + 0.3 * torch.randn(size, size, generator=generator,
                                                                      dtype=torch.float64) for _ in range(depth)]
    perturbations = [0.2 * torch.randn(size, size, generator=generator, dtype=torch.float64) for _ in range(depth)]

    def degree(start, stop, r):
        return sum((_product([perturbations[j] if j in chosen else base[j] for j in range(start, stop + 1)], size)
                    for chosen in itertools.combinations(range(start, stop + 1), r)),
                   torch.zeros(size, size, dtype=torch.float64))

    intervals = [(start, stop) for start in range(depth) for stop in range(start, depth)]
    expected = [{interval: _norm(degree(*interval, r)) for interval in intervals} for r in (1, 2, 3)]
    maxima, full = insertion_norms(base, perturbations, order=3)

    assert maxima == pytest.approx([max(norms.values()) for norms in expected], rel=1e-12)
    assert full == pytest.approx([norms[0, depth - 1] for norms in expected], rel=1e-12)


def _trained_point(width, depth, seed, base_lr):
    model, x, groups, _ = build_case(width, depth, seed, "alpha_half", base_lr)
    initial_model = copy.deepcopy(model)
    _, recorded = forward(model, x, record=True)
    initial_states = [state.detach() for state in stream_states(recorded)]
    optimizer = EngineOptimizer(groups)
    objective, _ = forward(model, x)
    objective.backward()
    optimizer.step()
    _, recorded = forward(model, x, record=True)
    return initial_model, model, initial_states, [state.detach() for state in stream_states(recorded)]


def test_transported_perturbations_preserve_every_trained_product_norm():
    initial_model, model, initial_states, trained_states = _trained_point(6, 3, 0, 0.5)
    initial = [matrix.detach() for matrix in block_tangent_jacobians(initial_model, initial_states)]
    trained = [matrix.detach() for matrix in block_tangent_jacobians(model, trained_states)]
    rotations = state_rotations(initial_states, trained_states)
    perturbations = transported_perturbations(initial, trained, rotations)
    u, v = (state.reshape(-1) / state.norm() for state in (initial_states[0], trained_states[0]))

    assert torch.allclose(rotations[0] @ u, v, atol=1e-12)
    assert torch.allclose(rotations[0].T @ rotations[0], torch.eye(u.numel(), dtype=u.dtype), atol=1e-12)
    assert max(float((a - b).abs().max()) for a, b in zip(initial_states, trained_states)) > 1e-3
    for start in range(3):
        for stop in range(start, 3):
            moved = _product(trained[start:stop + 1], 6)
            carried = _product([a + e for a, e in zip(initial[start:stop + 1], perturbations[start:stop + 1])], 6)
            assert _norm(carried) == pytest.approx(_norm(moved), rel=1e-10)


def test_insertion_nulls_and_coherent_control_keep_block_norms_and_tangent_spaces():
    model, x, _, _ = build_case(6, 8, 1, "alpha_half", 0.05)
    _, recorded = forward(model, x, record=True)
    states = [state.detach() for state in stream_states(recorded)]
    generator = torch.Generator().manual_seed(0)
    perturbations = [0.01 * (layer + 1) * matrix.detach()
                     for layer, matrix in enumerate(block_tangent_jacobians(model, states))]
    nulls = insertion_nulls(perturbations, states, generator)
    norms = [_norm(matrix) for matrix in perturbations]
    controls = {**nulls, "coherent": coherent_control(perturbations, states)}

    assert [_norm(matrix) for matrix in controls["sign"]] == pytest.approx(norms, rel=1e-12)
    assert [_norm(matrix) for matrix in controls["coherent"]] == pytest.approx(norms, rel=1e-12)
    assert sorted(_norm(matrix) for matrix in controls["permuted"]) == pytest.approx(sorted(norms), rel=1e-12)
    assert [_norm(matrix) for matrix in controls["permuted"]] != pytest.approx(norms, rel=1e-3)
    assert any(torch.allclose(signed, -matrix) for signed, matrix in zip(controls["sign"], perturbations))
    assert any(torch.allclose(signed, matrix) for signed, matrix in zip(controls["sign"], perturbations))
    for maps in controls.values():
        for layer, matrix in enumerate(maps):
            assert float((matrix @ states[layer].reshape(-1)).abs().max()) < 1e-12
            assert float((states[layer + 1].reshape(-1) @ matrix).abs().max()) < 1e-12


def test_relu_flips_count_a_hand_built_single_unit_flip():
    model, x, _, _ = build_case(8, 3, 2, "alpha_half", 0.5)
    _, recorded = forward(model, x, record=True)
    states = [state.detach() for state in stream_states(recorded)]
    flipped = copy.deepcopy(model)
    with torch.no_grad():
        flipped.params["W_a__1"][3].neg_()

    assert relu_flips(model, model, states, states) == 0
    assert relu_flips(model, flipped, states, states) == 1


def test_rotation_drift_is_a_tangent_map_linear_in_a_small_lr():
    def drift(base_lr):
        _, _, initial_states, trained_states = _trained_point(6, 4, 3, base_lr)
        return initial_states, rotation_drift(state_rotations(initial_states, trained_states), initial_states)

    states, small = drift(1e-4)
    _, smaller = drift(1e-5)
    for layer, matrix in enumerate(small):
        assert float((matrix @ states[layer].reshape(-1)).abs().max()) < 1e-12
        assert float((states[layer + 1].reshape(-1) @ matrix).abs().max()) < 1e-12
    ratios = [_norm(a) / _norm(b) for a, b in zip(small, smaller)]
    assert ratios == pytest.approx([10.0] * len(ratios), rel=0.05)


def test_full_insertions_sum_to_the_degree_one_full_interval_term_and_split_its_square():
    depth, size = 6, 3
    generator = torch.Generator().manual_seed(1)
    base = [torch.eye(size, dtype=torch.float64) + 0.3 * torch.randn(size, size, generator=generator,
                                                                      dtype=torch.float64) for _ in range(depth)]
    perturbations = [0.2 * torch.randn(size, size, generator=generator, dtype=torch.float64) for _ in range(depth)]
    terms = full_insertions(base, perturbations)
    signs = torch.tensor([1.0, -1.0, -1.0, 1.0, 1.0, -1.0], dtype=torch.float64)
    signed = full_insertions(base, [sign * matrix for sign, matrix in zip(signs, perturbations, strict=True)])
    _, full = insertion_norms(base, perturbations, order=1)
    pairs = sum(float((terms[j] * terms[k]).sum()) * float(signs[j] * signs[k])
                for j in range(depth) for k in range(depth) if j != k)

    for layer in range(depth):
        expected = _product([*base[:layer], perturbations[layer], *base[layer + 1:]], size)
        assert torch.allclose(terms[layer], expected, rtol=1e-12, atol=1e-14)
    assert _norm(terms.sum(0)) == pytest.approx(full[0], rel=1e-12)
    assert sign_cross_ratio(terms, signs) == pytest.approx(pairs / float(terms.square().sum()), rel=1e-12)
    assert sign_cross_ratio(terms, signs) == pytest.approx(
        float(signed.sum(0).square().sum() / signed.square().sum()) - 1, rel=1e-12)


def test_rotation_coupled_is_an_involution_that_rotates_the_later_init_path():
    width, depth, block = 6, 5, 2
    model, x, _, _ = build_case(width, depth, 0, "alpha_half", 0.05)
    coupled = copy.deepcopy(model)
    rotation_coupled(coupled, x, block)

    def path(network):
        (loss,), recorded = network(None, inputs={"x": x}, record=True, retain_grad=True)
        states = stream_states(recorded)
        cotangents = torch.autograd.grad(-loss.squeeze(), states[block + 1:])
        return float(loss), [state.detach() for state in states], [u.reshape(-1) for u in cotangents]

    loss, states, cotangents = path(model)
    coupled_loss, coupled_states, coupled_cotangents = path(coupled)
    rotation = _minimal_rotation(states[block + 1].reshape(-1), coupled_states[block + 1].reshape(-1))

    assert coupled_loss == pytest.approx(loss, rel=1e-12, abs=1e-14)
    for cotangent, coupled_cotangent in zip(cotangents, coupled_cotangents, strict=True):
        assert torch.allclose(coupled_cotangent, rotation @ cotangent, rtol=1e-10, atol=1e-12)

    assert float((states[block + 1] - coupled_states[block + 1]).norm()) > 0.1
    for layer, (state, coupled_state) in enumerate(zip(states, coupled_states, strict=True)):
        expected = state.reshape(-1) if layer <= block else rotation @ state.reshape(-1)
        assert torch.allclose(coupled_state.reshape(-1), expected, rtol=1e-12, atol=1e-12)
    assert all(torch.equal(left, right) for left, right in zip(
        _patterns(model, states)[block + 1:], _patterns(coupled, coupled_states)[block + 1:], strict=True))
    for layer, (jacobian, coupled_jacobian) in enumerate(zip(
            block_tangent_jacobians(model, states), block_tangent_jacobians(coupled, coupled_states), strict=True)):
        if layer != block:
            expected = jacobian if layer < block else rotation @ jacobian @ rotation.T
            assert torch.allclose(coupled_jacobian, expected, rtol=1e-10, atol=1e-12)
    rotation_coupled(coupled, x, block)
    for name, value in model.params.items():
        assert torch.allclose(coupled.params[name], value, rtol=1e-12, atol=1e-12), name


def test_algebraic_change_is_exact_for_a_conjugated_coupled_copy():
    depth, size, block = 6, 3, 2
    generator = torch.Generator().manual_seed(2)

    def matrix(scale):
        return scale * torch.randn(size, size, generator=generator, dtype=torch.float64)

    base = [torch.eye(size, dtype=torch.float64) + matrix(0.3) for _ in range(depth)]
    perturbations = [matrix(0.2) for _ in range(depth)]
    rotation, _ = torch.linalg.qr(matrix(1.0))
    coupled_map = base[block] + matrix(0.3)
    coupled_base = [*base[:block], rotation @ coupled_map, *(rotation @ a @ rotation.T for a in base[block + 1:])]
    coupled_perturbations = [*perturbations[:block], rotation @ matrix(0.2),
                             *(rotation @ e @ rotation.T for e in perturbations[block + 1:])]
    terms = full_insertions(base, perturbations)
    coupled = rotation.T @ full_insertions(coupled_base, coupled_perturbations)
    rest = torch.arange(depth) != block
    prefix, before = _interval_insertion(base, perturbations, 0, block)
    suffix, after = _interval_insertion(base, perturbations, block + 1, depth)

    assert torch.allclose(terms[block + 1:].sum(0), after @ base[block] @ prefix, rtol=1e-12, atol=1e-13)
    assert torch.allclose(terms[:block].sum(0), suffix @ base[block] @ before, rtol=1e-12, atol=1e-13)
    assert torch.allclose((coupled[rest] - terms[rest]).sum(0),
                          algebraic_change(base, perturbations, coupled_map, block), rtol=1e-10, atol=1e-12)


def test_coupled_insertion_change_matches_an_independent_recomputation():
    width, depth, block = 8, 6, 3
    (rotated, plain), = coupled_insertion_change(width, depth, 0, 0.5, block)
    plus = next(_trained_paths(width, depth, 0, 0.5, 1))
    coupled = next(_trained_paths(width, depth, 0, 0.5, 1, block))
    rotation = _minimal_rotation(plus.initial_states[block + 1].reshape(-1),
                                 coupled.initial_states[block + 1].reshape(-1))
    terms = full_insertions(plus.initial, plus.perturbations)
    pulled = rotation.T @ full_insertions(coupled.initial, coupled.perturbations)
    total = float(terms.sum(0).norm())
    change = sum(pulled[k] - terms[k] for k in range(depth) if k != block)
    algebraic = algebraic_change(plus.initial, plus.perturbations, rotation.T @ coupled.initial[block], block)

    assert rotated[1] == pytest.approx(float(terms[block].norm()), rel=1e-12)
    assert rotated[2] == pytest.approx(float((terms[block] + pulled[block]).norm() / terms[block].norm()), rel=1e-12)
    assert rotated[3] == pytest.approx(total, rel=1e-12)
    assert rotated[4] == pytest.approx(float(change.norm()) / total, rel=1e-12)
    assert rotated[5] == pytest.approx(float(algebraic.norm()) / total, rel=1e-12)
    assert rotated[6] == pytest.approx(float((change - algebraic).norm()) / total, rel=1e-12)
    assert (rotated[:2], rotated[3]) == (plain[:2], plain[3])  # the same uncoupled path: step, ||X_j||, ||S||
    assert math.isnan(plain[5]) and math.isnan(plain[6])
    assert rotated[9] > 0 and plain[9] > 0  # flip sets do change at lr .5


def _record_activations(monkeypatch, probe):
    """Make the probe's optimizer steps first record which activation the forward applies to its pre-activations."""
    activations = []
    step = probe.train_step

    def recording(model, x, optimizer, **kwargs):
        _, recorded = forward(model, x, record=True)
        pre, act = recorded["W_a"][0], recorded["act"][0]
        activations.append("gelu" if torch.allclose(act, torch.nn.functional.gelu(pre))
                           else "relu" if torch.equal(act, torch.relu(pre)) else "other")
        return step(model, x, optimizer, **kwargs)

    monkeypatch.setattr(probe, "train_step", recording)
    return activations


def test_coupled_insertion_change_controls_scale_adam_and_restore_relu(monkeypatch):
    import experiments.normalized_stream_transport as probe

    shipped = ACTIVATIONS["relu"]
    sample = torch.tensor([-1.0, 1.0])
    seen = []
    activations = _record_activations(monkeypatch, probe)

    def recording(groups, **kwargs):
        seen.append(({group["name"]: (group["lr"], group["eps"]) for group in groups},
                     resolve(ACTIVATIONS["relu"].torch)))
        return EngineOptimizer(groups, **kwargs)

    monkeypatch.setattr(probe, "EngineOptimizer", recording)
    _, _, groups, _ = build_case(6, 4, 0, "alpha_half", 0.05)
    for linear_adam, gelu in ((True, False), (False, True)):
        seen.clear()
        activations.clear()
        (rotated, plain), = coupled_insertion_change(6, 4, 0, 0.05, 2, linear_adam=linear_adam, gelu=gelu)
        assert len(seen) == 3  # uncoupled, rotated, plain
        assert activations == ["gelu" if gelu else "relu"] * 3
        assert math.isnan(rotated[-1]) == math.isnan(plain[-1]) == gelu   # no ReLU flip sets without the kink
        for scaled, activation in seen:
            expected = torch.nn.functional.gelu(sample) if gelu else resolve(shipped.torch)(sample)
            assert torch.equal(activation(sample), expected)
            for name, (lr, eps) in scaled.items():
                group = next(group for group in groups if group["name"] == name)
                factor = (probe.LINEAR_LR_FACTOR, probe.LINEAR_EPS_FACTOR) if linear_adam else (1.0, 1.0)
                assert lr == pytest.approx(group["lr"] * factor[0], rel=1e-12)
                assert eps == pytest.approx(group["eps"] * factor[1], rel=1e-12)
        assert ACTIVATIONS["relu"] is shipped


def test_second_order_case_matches_the_insertion_probe_on_the_shipped_path():
    second, = second_order_case(4, 3, 0, 0.05, steps=1, draws=4)
    trained = next(row for row in run_insertion_case(4, 3, 0, 0.05, steps=1, order=1, draws=1)
                   if row[1] == "trained")
    path = next(_trained_paths(4, 3, 0, 0.05, 1))
    terms = full_insertions(path.initial, path.perturbations)
    generator = torch.Generator().manual_seed(0)
    nulls = [sign_cross_ratio(terms, torch.randint(0, 2, (3,), generator=generator) * 2.0 - 1) for _ in range(4)]

    assert second[1] == pytest.approx(trained[4], rel=1e-12)
    assert second[4] == pytest.approx(sign_cross_ratio(terms), rel=1e-12)
    assert second[5] == pytest.approx(sum(nulls) / 4, rel=1e-12, abs=1e-15)
    assert second[7:] == pytest.approx((trained[5], *trained[8:]), rel=1e-12)
    assert second[3] > 0 and second[6] > 0


def test_run_insertion_case_rows_are_each_variants_insertion_norms_and_the_path_diagnostics():
    """Every variant in order; the deterministic ones recomputed from the path: B1/B2 (max, full), sum ||E_j||, max and
    mean ||E_j|| sqrt(L), ReLU flips per block and the mean stream displacement RMS."""
    width, depth = 4, 3
    rows = run_insertion_case(width, depth, 0, 0.05, steps=1, draws=2)

    assert [(step, name, draw) for step, name, draw, *_ in rows] == [
        (1, "trained", 0), (1, "own", 0), (1, "rotation", 0), (1, "coherent", 0),
        (1, "sign", 0), (1, "permuted", 0), (1, "sign", 1), (1, "permuted", 1)]
    path = next(_trained_paths(width, depth, 0, 0.05, 1))
    flips = relu_flips(path.initial_model, path.model, path.initial_states, path.trained_states) / depth
    displacement = sum(float((new - old).square().mean().sqrt())
                       for old, new in zip(path.initial_states, path.trained_states, strict=True)) / (depth + 1)
    own = [matrix.detach() - base for matrix, base in
           zip(block_tangent_jacobians(path.model, path.initial_states), path.initial, strict=True)]
    variants = {"trained": path.perturbations, "own": own,
                "rotation": rotation_drift(path.rotations, path.initial_states),
                "coherent": coherent_control(path.perturbations, path.initial_states)}
    # strict=False: only the first four rows are deterministic; the sign and permuted nulls are random draws.
    for (_, name, _, *values), maps in zip(rows, variants.values(), strict=False):
        maxima, full = insertion_norms(path.initial, maps, 2)
        norms = [_norm(matrix) for matrix in maps]
        assert values == pytest.approx([*maxima, *full, sum(norms), max(norms) * depth ** 0.5,
                                        sum(norms) / depth * depth ** 0.5, flips, displacement], rel=1e-10), name
    for _, _, _, *values in rows:
        assert all(math.isfinite(value) and value >= 0 for value in values)
    assert rows[0][3] > 0


def test_series_case_matches_insertion_case_and_bounds_a_short_product_exactly():
    rows = run_series_case(4, 3, 0, 0.05, steps=2, order=3)
    trained = [row for row in run_insertion_case(4, 3, 0, 0.05, steps=2, order=2, draws=0) if row[1] == "trained"]

    products = [row[2] for row in run_case(4, 3, 0, 0.05) if row[1] == 1.0]

    for (_, base, product, *degrees), (_, _, _, b1, b2, *_), expected in zip(rows, trained, products, strict=True):
        assert product == pytest.approx(expected)
        assert degrees[:2] == pytest.approx([b1, b2])
        assert product <= base + sum(degrees) * (1 + 1e-9)


def test_init_block_tangent_maps_are_rotation_equivariant():
    """The moving-frame theorem's premise: rotating every weight by an orthogonal Q (proper or improper) rotates
    states and tangent maps by Q."""
    model, x, _, _ = build_case(6, 3, 4, "alpha_half", 0.05)
    _, recorded = forward(model, x, record=True)
    states = stream_states(recorded)
    rotation, _ = torch.linalg.qr(torch.randn(6, 6, generator=torch.Generator().manual_seed(0), dtype=x.dtype))
    improper = rotation @ torch.diag(torch.tensor([-1.0, 1, 1, 1, 1, 1], dtype=x.dtype))
    assert float(torch.linalg.det(rotation) * torch.linalg.det(improper)) < 0

    for u in (rotation, improper):
        rotated = copy.deepcopy(model)
        with torch.no_grad():
            for name, value in rotated.params.items():
                if name.startswith(("W_e", "W_b")):
                    value.copy_(u @ value)
                elif name.startswith("W_a"):
                    value.copy_(value @ u.T)
        _, rotated_recorded = forward(rotated, x, record=True)
        rotated_states = stream_states(rotated_recorded)

        for state, rotated_state in zip(states, rotated_states, strict=True):
            assert torch.allclose(rotated_state.reshape(-1), u @ state.reshape(-1), rtol=1e-12, atol=1e-12)
        for jacobian, rotated_jacobian in zip(block_tangent_jacobians(model, states),
                                              block_tangent_jacobians(rotated, rotated_states), strict=True):
            assert torch.allclose(rotated_jacobian, u @ jacobian @ u.T, rtol=1e-10, atol=1e-12)


def test_minimal_rotation_is_the_plane_rotation_between_two_directions():
    generator = torch.Generator().manual_seed(1)
    left, right, other = torch.randn(3, 5, generator=generator, dtype=torch.float64)
    rotation = _minimal_rotation(left, right)
    plane = torch.stack([left, right]).T
    complement = other - plane @ torch.linalg.lstsq(plane, other).solution

    assert torch.allclose(rotation.T @ rotation, torch.eye(5, dtype=torch.float64), atol=1e-12)
    assert torch.allclose(rotation @ (left / left.norm()), right / right.norm(), atol=1e-12)
    assert torch.allclose(rotation @ complement, complement, atol=1e-12)
    with pytest.raises(ValueError, match="antipodal"):
        _minimal_rotation(left, -2 * left)


def test_minimal_rotation_is_orthogonally_equivariant_and_maps_the_state():
    """The Lean frame model's hypotheses on R (`stream_transport_moving_frame`): R(Uh, Uh') = U R(h, h') U^T for
    every orthogonal U (reflections included), and R(h, h') h = h' when |h| = |h'|."""
    generator = torch.Generator().manual_seed(2)
    left, right = torch.randn(2, 5, generator=generator, dtype=torch.float64)
    right = right * left.norm() / right.norm()
    orthogonal, _ = torch.linalg.qr(torch.randn(5, 5, generator=generator, dtype=torch.float64))
    reflection = torch.eye(5, dtype=torch.float64) - 2 * torch.outer(left, left) / left.square().sum()

    for u in (orthogonal, reflection):
        assert torch.allclose(_minimal_rotation(u @ left, u @ right), u @ _minimal_rotation(left, right) @ u.T,
                              atol=1e-12)
    assert torch.allclose(_minimal_rotation(left, right) @ left, right, atol=1e-12)


def _init_maps(model, x):
    _, recorded = forward(model, x, record=True)
    states = stream_states(recorded)
    jacobians = block_tangent_jacobians(model, states)
    return jacobians, moving_frame_maps(jacobians, states)


def test_moving_frame_maps_carry_every_suffix_norm_and_define_the_mean_map():
    model, x, _, _ = build_case(8, 4, 1, "alpha_half", 0.05)
    jacobians, frame_maps = _init_maps(model, x)
    maximum, endpoint, _, mean_map, _, variance = init_statistics(model, x)

    for start in range(4):
        product, frame_product = torch.eye(8, dtype=x.dtype), torch.eye(7, dtype=x.dtype)
        for stop in range(start, 4):
            product = jacobians[stop].detach() @ product
            frame_product = frame_maps[stop] @ frame_product
            assert float(torch.linalg.matrix_norm(frame_product, ord=2)) == pytest.approx(
                float(torch.linalg.matrix_norm(product, ord=2)), rel=1e-10)
        if start == 0:
            full = product
    assert endpoint == pytest.approx(float(torch.linalg.matrix_norm(full, ord=2)), rel=1e-12)
    assert maximum == pytest.approx(_transport_statistics(jacobians)[0], rel=1e-12)
    assert mean_map == pytest.approx(math.prod(float(torch.trace(a)) / 7 for a in frame_maps), rel=1e-12)
    scale = mean_map_scale(4 ** -0.5)
    assert variance == pytest.approx(sum(_norm(a - scale * torch.eye(7, dtype=x.dtype)) ** 2 for a in frame_maps)
                                     / scale ** 2, rel=1e-12)


def test_shipped_moving_frame_map_has_a_scalar_mean():
    """Schur: E Ã = lambda I. Weights are redrawn from the shipped init law; each block gives one Ã sample."""
    width, depth = 4, 16
    model, x, _, _ = build_case(width, depth, 0, "alpha_half", 0.05)
    samples = []
    for draw in range(40):
        torch.manual_seed(draw)
        with torch.no_grad():
            for name, value in model.params.items():
                if name.startswith(("W_a", "W_b")):
                    value.normal_(0.0, width ** -0.5)
        samples.extend(_init_maps(model, x)[1])
    samples = torch.stack(samples)
    mean = samples.mean(0)
    standard_error = samples.std(0) / samples.shape[0] ** 0.5
    diagonal = torch.diagonal(mean)
    off_diagonal = ~torch.eye(width - 1, dtype=torch.bool)
    diagonal_spread = diagonal - diagonal.mean()

    assert bool((mean[off_diagonal].abs() < 5 * standard_error[off_diagonal]).all())
    assert bool((diagonal_spread.abs() < 5 * torch.diagonal(standard_error)).all())
    assert float(diagonal.mean()) > 0.9


def test_ginibre_null_has_the_stated_mean_and_covariance():
    width, depth = 5, 4
    c = depth ** -0.5
    maps = torch.stack([block for seed in range(400) for block in null_maps(width, depth, seed, "ginibre")])
    radius = (1 - 2 * c + 2 * c * c) ** 0.5
    centred = (maps - mean_map_scale(c) * torch.eye(width - 1, dtype=maps.dtype)) * radius / c
    off_diagonal = ~torch.eye(width - 1, dtype=torch.bool)
    count = maps.shape[0]

    assert float(centred.mean(0).abs().max()) < 5 * (2 / width / count) ** 0.5
    assert float(centred[:, off_diagonal].var(0).sub(1 / width).abs().max()) < 5 * 2 ** 0.5 / width / count ** 0.5
    assert float(torch.diagonal(centred, dim1=1, dim2=2).var(0).sub(2 / width).abs().max()) < (
        5 * 2 ** 0.5 * 2 / width / count ** 0.5)


def test_stream_eps_tangent_map_factorises_through_the_eps_free_block():
    """Stream eps > 0: the shipped tangent map at h = r d is (r'/r) times the eps-free block's at d, with step
    gamma = c a / ((1 - c a) r + c a) and the branch read at r d."""
    model, x, _, _ = build_case(8, 16, 0, "alpha_half")
    c = _residual_factor(model)
    shipped = torch_ops.normalized_residual
    with stream_eps(0.05):
        _, recorded = forward(model, x, record=True)
        states = stream_states(recorded)
        jacobians = block_tangent_jacobians(model, states)
        for layer, (jacobian, left, right) in enumerate(zip(jacobians, states[:-1], states[1:], strict=True)):
            h, following = left.reshape(-1).detach(), right.reshape(-1).detach()
            r, r_next = float(h.square().mean().sqrt()), float(following.square().mean().sqrt())
            step = model.params[f"step__{layer}"].detach()
            assert bool((step == step[(0,) * step.dim()]).all())
            ca = c * float(step[(0,) * step.dim()])
            gamma = ca / ((1 - ca) * r + ca)

            def block(d, r=r, layer=layer, gamma=gamma, shape=left.shape):
                branch = block_values(model, layer, (r * d).reshape(shape))["branch_norm"].reshape(-1)
                z = d + gamma * (branch - d)
                return z * torch.rsqrt(z.square().mean())

            direction = h / r
            assert r_next < 1 - 1e-3
            assert torch.allclose(block(direction), following / r_next, rtol=1e-12, atol=1e-12)
            expected = (r_next / r * _tangent(block(direction)) @ torch.func.jacfwd(block)(direction)
                        @ _tangent(direction))
            assert torch.allclose(jacobian, expected, rtol=1e-12, atol=1e-12)
    assert torch_ops.normalized_residual is shipped


def test_stream_eps_radius_is_set_by_the_pre_normalisation_mean_square():
    """r_(j+1)^2 = m_j / (m_j + eps), with E m_j = 1 - 2c + 2c^2 + O(eps) (E <h, b> = 0 by the W_b flip)."""
    eps = 1e-4
    model, x, _, _ = build_case(64, 256, 0, "alpha_half")
    c = _residual_factor(model)
    with stream_eps(eps):
        _, recorded = forward(model, x, record=True)
        states = [state.detach() for state in stream_states(recorded)]
        squares = torch.stack([pre_normalisation(model, layer, state).detach().square().mean()
                               for layer, state in enumerate(states[:-1])])
    radii = torch.stack([state.square().mean().sqrt() for state in states[1:]])

    assert torch.allclose(1 - radii, 1 - (squares / (squares + eps)).sqrt(), rtol=1e-12, atol=1e-15)
    # 4 SE is below c^2, so (1 - c)^2 would fail.
    assert abs(float(squares.mean()) - (1 - 2 * c + 2 * c * c)) < 4 * float(squares.std()) / len(squares) ** 0.5 < c * c


def test_stream_eps_statistics_radius_defect_is_within_its_bound():
    defect, bound, maximum, endpoint = stream_eps_statistics(6, 16, 1, 1e-2)
    exact, zero_bound, exact_maximum, _ = stream_eps_statistics(6, 16, 1, 0.0)

    assert 0 < defect <= bound
    assert exact < 1e-14 and zero_bound == 0
    assert 0 < endpoint <= maximum
    assert abs(maximum - exact_maximum) <= 10 * 1e-2 * exact_maximum
    assert maximum != exact_maximum


def test_flip_coupling_input_coupling_is_exactly_zero_without_training():
    # block 2's input is computed before W_b^2, so at init (zero steps) the two copies agree exactly
    _, suffix_frob, _, cotangent, coupling, displacement, difference, _, insertion, flip_set = flip_coupling(
        6, 4, 0, 0.05, 2, steps=0)
    assert coupling == 0.0 and displacement == 0.0
    assert suffix_frob > 0 and cotangent > 0
    assert math.isnan(difference) and math.isnan(insertion) and math.isnan(flip_set)


def test_flip_coupling_control_scales_eps_and_lr_and_restores_relu(monkeypatch):
    import experiments.normalized_stream_transport as probe

    shipped = ACTIVATIONS["relu"]
    sample = torch.tensor([-1.0, 1.0])
    seen = []

    def recording(groups, **kwargs):
        seen.append({group["name"]: (group["lr"], group["eps"]) for group in groups})
        assert torch.equal(torch_ops.act(sample, "relu"), torch.nn.functional.gelu(sample))
        return EngineOptimizer(groups, **kwargs)

    monkeypatch.setattr(probe, "EngineOptimizer", recording)
    activations = _record_activations(monkeypatch, probe)
    values = flip_coupling(6, 4, 0, 0.05, 2, control=True)
    _, _, groups, _ = build_case(6, 4, 0, "alpha_half", 0.05)

    assert activations == ["gelu"] * 4      # two copies, two steps
    assert all(math.isnan(value) == (index in (2, 9)) for index, value in enumerate(values))   # no ReLU flips
    assert ACTIVATIONS["relu"] is shipped
    assert len(seen) == 2
    for name, (lr, eps) in seen[0].items():
        group = next(group for group in groups if group["name"] == name)
        assert lr == pytest.approx(group["lr"] * probe.LINEAR_LR_FACTOR, rel=1e-12)
        assert eps == pytest.approx(group["eps"] * probe.LINEAR_EPS_FACTOR, rel=1e-12)
    with pytest.raises(AttributeError, match="W_b__7"):
        flip_coupling(6, 4, 0, 0.05, 7, control=True)
    assert ACTIVATIONS["relu"] is shipped


def test_flip_coupling_reports_flips_and_trained_coupling_at_an_interior_block():
    *_, flips, cotangent, coupling, displacement, difference, fraction, insertion, flip_set = flip_coupling(
        16, 8, 0, 0.05, 4)
    assert flips > 0
    assert cotangent > 0 and coupling > 0 and displacement > 0
    assert difference > 0 and 0 < fraction < 1
    assert insertion > 0 and flip_set > 0


def test_flip_coupling_suffix_change_matches_an_autograd_jacobian_of_the_suffix():
    width, depth, block = 4, 4, 1             # a two-block suffix
    suffix_op, suffix_frob, *_ = flip_coupling(width, depth, 1, 0.05, block, steps=0)
    suffixes, trajectories = [], []
    built, x, _, _ = build_case(width, depth, 1, "alpha_half", 0.05)
    for sign in (1.0, -1.0):
        model = copy.deepcopy(built)
        with torch.no_grad():
            model.params[f"W_b__{block}"].mul_(sign)
        _, recorded = forward(model, x, record=True)
        states = [state.detach().reshape(-1) for state in stream_states(recorded)]

        def chain(h, model=model, shape=recorded["res"][0].shape):
            value = h.reshape(shape)
            for layer in range(block + 1, depth):
                value = block_values(model, layer, value)["res"]
            return value.reshape(-1)

        jacobian = torch.autograd.functional.jacobian(chain, states[block + 1])
        suffixes.append(_tangent(states[depth]) @ jacobian @ _tangent(states[block + 1]))
        trajectories.append(states)
    start = _minimal_rotation(trajectories[0][block + 1], trajectories[1][block + 1])
    end = _minimal_rotation(trajectories[0][depth], trajectories[1][depth])
    change = end.T @ suffixes[1] @ start - suffixes[0]

    assert suffix_op == pytest.approx(_norm(change), rel=1e-9)
    assert suffix_frob == pytest.approx(float(change.norm()) / width ** 0.5, rel=1e-9)
    assert suffix_op > 1e-3


def _closed_forms(values, cp, width):
    """Item 3.1: |Ãe|^2 = (|e + c'g|^2 - c'^2 zeta^2/(n N'))/N' and
    <Re, Ae> = N'^-1/2 (1 + c'a + (C-1) p (p + c' g_d) - S p c' t), with N' = 1 + 2c' rho + c'^2 beta2,
    zeta = sigma + tau + c' nu, C = (1 + c' rho) N'^-1/2, S = c' q N'^-1/2, q^2 = beta2 - rho^2, p = <d, e>,
    g_d = <d, g>, t = <h, g>/sqrt(n)."""
    a, rho, beta2, sigma, tau, nu, g2 = (values[key] for key in FRAME_COLUMNS[2:])
    normal = 1 + 2 * cp * rho + cp ** 2 * beta2
    zeta = sigma + tau + cp * nu
    q = (beta2 - rho ** 2).sqrt()
    p, along, t = sigma / (width ** 0.5 * q), (nu - rho * tau) / (width ** 0.5 * q), tau / width ** 0.5
    cosine, sine = (1 + cp * rho) / normal.sqrt(), cp * q / normal.sqrt()
    square = (1 + 2 * cp * a + cp ** 2 * g2 - cp ** 2 * zeta ** 2 / (width * normal)) / normal
    mean = (1 + cp * a + (cosine - 1) * p * (p + cp * along) - sine * p * cp * t) / normal.sqrt()
    return square, mean, cosine


def _frame_values(width, depth, layer, count=16):
    model, _, _, _ = build_case(width, depth, 0, "alpha_half")
    rows = frame_scalars(model, layer, *sphere_tangents(width, count, torch.Generator().manual_seed(layer)))
    return dict(zip(FRAME_COLUMNS, rows.T, strict=True)), rows


def test_frame_scalars_satisfy_the_exact_per_block_identities():
    """Init-transport item 3.1 on the shipped block's JVP and minimal rotation."""
    width, depth = 8, 16
    cp = depth ** -0.5 / (1 - depth ** -0.5)
    for layer in range(3):
        values, _ = _frame_values(width, depth, layer)
        square, mean, cosine = _closed_forms(values, cp, width)

        assert float(values["g2"].median()) > 1e-2 and float((1 - cosine).median()) > 1e-4
        assert torch.allclose(values["square"], square, rtol=1e-12, atol=1e-13)
        assert torch.allclose(values["mean"], mean, rtol=1e-12, atol=1e-13)


def test_second_order_coefficients_are_the_exact_expansion():
    """(F(c') - 1 - c' F'(0))/c'^2 -> the sampled coefficient as c' -> 0, at rate c', for both closed forms."""
    width = 8
    values, rows = _frame_values(width, 16, 1)
    coefficients = second_order_coefficients(rows, width)
    gaps = []
    for cp in (1e-3, 1e-4):
        square, mean, _ = _closed_forms(values, cp, width)
        first = values["a"] - values["rho"]
        gaps.append(torch.stack([(square - 1 - 2 * cp * first) / cp ** 2,
                                 (mean - 1 - cp * first) / cp ** 2], 1) - coefficients)
    assert float(gaps[0].abs().max()) > 1e-4
    assert torch.allclose(gaps[1], gaps[0] / 10, rtol=0.05, atol=1e-6)


def _even_parts(values, cp, width):
    """Items 3.3-3.4: the exact even parts in c' of W/N' and of <Re, Ae> = f P_1 + f^2 P_2 (f = N'^-1/2), and the
    three remainder terms T_A, T_B, T_C of <Re, Ae> past its c'^2 coefficient."""
    a, rho, beta2, sigma, tau, nu, g2 = (values[key] for key in FRAME_COLUMNS[2:])
    q = (beta2 - rho ** 2).sqrt()
    p, along, t = sigma / (width ** 0.5 * q), (nu - rho * tau) / (width ** 0.5 * q), tau / width ** 0.5
    u = 1 + cp ** 2 * beta2
    x = 2 * cp * rho / u
    phi, psi = ((1 + x) ** -0.5 + (1 - x) ** -0.5) / 2, ((1 + x) ** -0.5 - (1 - x) ** -0.5) / 2
    d2, d4 = 2 * beta2 - 4 * rho ** 2, beta2 ** 2
    product = 1 + cp ** 2 * d2 + cp ** 4 * d4
    kappa2 = p ** 2 * beta2 - 2 * rho * (rho * p ** 2 + p * along) + rho * p * along - q * p * t
    kappa4 = (rho * p * along - q * p * t) * beta2
    rational = (p ** 2 + cp ** 2 * kappa2 + cp ** 4 * kappa4) / product
    second = g2 - beta2 - 4 * rho * (a - rho)
    coefficient = (3 * rho ** 2 - beta2) / 2 - a * rho - sigma ** 2 / (2 * width) - sigma * tau / width
    quadratic = kappa2 - p ** 2 * d2
    return {"ratio": 1 + cp ** 2 * (second + cp ** 2 * (g2 - beta2) * beta2) / product,
            "mean": u ** -0.5 * ((1 - p ** 2) * phi + cp * (a - p * along) * psi) + rational,
            "coefficient": coefficient,
            "A": u ** -0.5 * (1 - p ** 2) * phi - (1 - p ** 2) * (1 - cp ** 2 * beta2 / 2 + 1.5 * cp ** 2 * rho ** 2),
            "B": cp * (a - p * along) * (u ** -0.5 * psi + cp * rho),
            "C": cp ** 4 * (kappa4 - p ** 2 * d4 - quadratic * (d2 + cp ** 2 * d4)) / product,
            "C_even": cp ** 4 * (-p ** 2 * d4 - (p ** 2 * (2 * rho ** 2 - beta2)) * (d2 + cp ** 2 * d4)) / product,
            "p": p, "along": along, "rho": rho, "beta2": beta2, "g": g2.sqrt(), "a": a}


def _admissible_scalars(width, count, generator):
    """Random frame scalars on the whole constraint set |rho| <= beta <= 1, |e| = 1, e ⊥ h (|g| unbounded)."""
    def draw(*shape):
        return torch.rand(*shape, generator=generator, dtype=torch.float64)

    beta2 = draw(count)
    rho = (2 * draw(count) - 1) * beta2.sqrt()
    q = (beta2 - rho ** 2).sqrt()
    p = 2 * draw(count) - 1
    along, t, rest = (3 * torch.randn(3, count, generator=generator, dtype=torch.float64))
    sigma = width ** 0.5 * q * p
    a = p * along + (1 - p ** 2).sqrt() * rest
    return {"a": a, "rho": rho, "beta2": beta2, "sigma": sigma, "tau": width ** 0.5 * t,
            "nu": width ** 0.5 * (q * along + rho * t), "g2": along ** 2 + t ** 2 + rest ** 2 + draw(count)}


def test_even_parts_and_remainder_terms_are_exact_and_satisfy_their_pointwise_bounds():
    """Items 3.3-3.4 on shipped frame scalars and on the whole constraint set: (F(c') + F(-c'))/2 equals the closed
    even forms, T_A + T_B + T_C is the remainder past the c'^2 coefficient, T_A >= -(15/4) c'^4 rho^2 beta2 (1-p^2),
    T_B is odd (mean 0) and T_C's even part >= -c'^4 (8+2c'^2) p^2 rho^2/(1-c'^2)^2, where odd and even are under
    the reflection of W_b across e^⊥ (a, sigma -> -a, -sigma)."""
    width = 8
    samples = [_frame_values(width, 16, layer)[0] for layer in range(3)]
    samples.append(_admissible_scalars(width, 4000, torch.Generator().manual_seed(0)))
    for values, cp in itertools.product(samples, (1 / 3, 1 / 7, 0.45, 2 / 3)):     # 2/3: start block at L = 16
        square, mean, _ = _closed_forms(values, cp, width)
        mirrored, mirrored_mean, _ = _closed_forms(values, -cp, width)
        parts = _even_parts(values, cp, width)

        def ratio(c, values=values):
            return (1 + 2 * c * values["a"] + c ** 2 * values["g2"]) / (
                1 + 2 * c * values["rho"] + c ** 2 * values["beta2"])

        assert torch.allclose((ratio(cp) + ratio(-cp)) / 2, parts["ratio"], rtol=1e-12, atol=1e-12)
        assert torch.allclose((mean + mirrored_mean) / 2, parts["mean"], rtol=1e-12, atol=1e-12)
        assert torch.allclose(parts["mean"] - 1 - cp ** 2 * parts["coefficient"],
                              parts["A"] + parts["B"] + parts["C"], rtol=1e-10, atol=1e-12)
        reflected = _even_parts({**values, "a": -values["a"], "sigma": -values["sigma"]}, cp, width)
        assert torch.allclose(reflected["A"], parts["A"], rtol=1e-12, atol=1e-15)
        assert torch.allclose(reflected["B"], -parts["B"], rtol=1e-12, atol=1e-15)
        assert torch.allclose((reflected["C"] + parts["C"]) / 2, parts["C_even"], rtol=1e-10, atol=1e-15)
        rho2 = parts["rho"] ** 2
        assert bool((parts["A"] >= -3.75 * cp ** 4 * rho2 * parts["beta2"] * (1 - parts["p"] ** 2) - 1e-15).all())
        assert bool(((parts["a"] - parts["p"] * parts["along"]).abs() <= parts["g"] + 1e-12).all())
        assert bool((parts["C_even"] >= -cp ** 4 * (8 + 2 * cp ** 2) * parts["p"] ** 2 * rho2
                     / (1 - cp ** 2) ** 2 - 1e-15).all())


def test_left_rotation_of_w_b_rotates_the_branch_and_its_derivative():
    """The Haar step of init-transport item 3.2 (used by items 3.3-3.4): W_b -> Q W_b leaves the init law invariant
    and maps b -> Q b, g -> Q g, so a, sigma, tau, rho rotate with Q while beta, |g|, nu stay; the reflection across
    e^⊥ negates a and sigma only."""
    width, depth, layer = 8, 4, 1
    model, _, _, _ = build_case(width, depth, 0, "alpha_half")
    generator = torch.Generator().manual_seed(3)
    states, tangents = sphere_tangents(width, 1, generator)
    rotation, _ = torch.linalg.qr(torch.randn(width, width, generator=generator, dtype=torch.float64))

    def branch(model):
        def outputs(state):
            return block_values(model, layer, state.reshape(1, 1, width))["branch_norm"].reshape(width)
        with stream_eps(0.0), torch.no_grad():
            return torch.func.jvp(outputs, (states[0],), (tangents[0],))

    before = branch(model)
    reflection = torch.eye(width, dtype=torch.float64) - 2 * torch.outer(tangents[0], tangents[0])
    for matrix in (rotation, reflection):
        rotated = copy.deepcopy(model)
        with torch.no_grad():
            rotated.params[f"W_b__{layer}"].copy_(matrix @ rotated.params[f"W_b__{layer}"])
        for value, rotated_value in zip(before, branch(rotated), strict=True):
            assert torch.allclose(rotated_value, matrix @ value, rtol=1e-12, atol=1e-12)
    plain = frame_scalars(model, layer, states, tangents)[0]
    with torch.no_grad():
        model.params[f"W_b__{layer}"].copy_(reflection @ model.params[f"W_b__{layer}"])
    reflected = frame_scalars(model, layer, states, tangents)[0]
    signs = {"a": -1, "rho": 1, "beta2": 1, "sigma": -1, "tau": 1, "nu": 1, "g2": 1}
    for key, sign in signs.items():
        index = FRAME_COLUMNS.index(key)
        assert float(reflected[index]) == pytest.approx(sign * float(plain[index]), rel=1e-10, abs=1e-12)
    assert abs(float(plain[FRAME_COLUMNS.index("a")])) > 1e-3


def test_branch_derivative_moments_match_the_shipped_branch(monkeypatch):
    """The quadrature over the (k, R, V) reduction against shipped-block samples at a branch eps where the k = 1
    window carries over a quarter of E|g|^2; the first-moment bound covers the sampled E|g|."""
    width, eps = 4, 1e-2
    shipped = torch_ops.norm
    with monkeypatch.context() as patch:   # every shipped norm at eps (the norm primitive passes its own eps=)
        patch.setattr(torch_ops, "norm", lambda *args, **kwargs: shipped(*args, **{**kwargs, "eps": eps}))
        rows = frame_samples(width, 16, 30, 0)
    moments = branch_derivative_moments(width, eps)
    g2, g = rows[:, SAMPLE_COLUMNS.index("g2")], rows[:, SAMPLE_COLUMNS.index("g")]
    defect = 1 - rows[:, SAMPLE_COLUMNS.index("beta2")]

    assert moments["window"] > moments["square"] / 4
    assert abs(float(g2.mean()) - moments["square"]) < 4 * float(g2.std()) / len(g2) ** 0.5
    assert abs(float(defect.mean()) - moments["defect"]) < 4 * float(defect.std()) / len(defect) ** 0.5
    assert float(g.mean()) + 4 * float(g.std()) / len(g) ** 0.5 < moments["first"]


def test_operator_bound_covers_the_shipped_branch_jacobian(shipped_moments):
    """E||Db P_h||^2 from the shipped branch's full Jacobian at random sphere states stays below the k >= 2 part of
    ``operator`` (main part and the rank-one part without the k = 1 window, joined by Minkowski)."""
    width, depth = 16, 16
    model, _, _, _ = build_case(width, depth, 0, "alpha_half")
    generator = torch.Generator().manual_seed(0)
    values = []
    for draw in range(20):
        redraw_init(model, width, generator)
        for layer in range(depth):
            state, _ = sphere_tangents(width, 1, generator)
            jacobian = torch.func.jacfwd(
                lambda h, layer=layer: block_values(model, layer, h.reshape(1, 1, width))["branch_norm"].reshape(-1))(
                state.reshape(-1))
            values.append(float(torch.linalg.matrix_norm(jacobian.detach() @ _tangent(state.reshape(-1)), ord=2)) ** 2)
    sample = torch.tensor(values)
    moments = shipped_moments(width)
    # n = 16, not 8: at n = 8 the k <= 2 patterns (P(k = 1) = 2^-5) give a heavy-tailed sample whose SE is useless;
    # at n = 16, P(k = 1) = 2^-12 and the window is not sampled.
    bulk = (moments["operator_main"] ** 0.5 + (moments["operator_tail"] - moments["operator_window"]) ** 0.5) ** 2
    assert float(sample.mean()) + 4 * float(sample.std()) / len(sample) ** 0.5 < bulk


def test_product_operator_covers_sampled_gaussian_products_and_beats_gordon_squared():
    """E||G1 G2||^2 for Gaussian n x (k-1) and (k-1) x (n-1) blocks (N(0, 1/n)) stays below the conditional
    Sudakov-Fernique bound, which is below the product of the two Gordon bounds."""
    generator = np.random.default_rng(0)
    for width, k in ((8, 2), (16, 9), (32, 16)):
        sample = np.array([np.linalg.norm(generator.standard_normal((width, k - 1))
                                          @ generator.standard_normal((k - 1, width - 1)), 2) ** 2 / width ** 2
                           for _ in range(400)])
        bound = _product_operator(width, k)
        assert sample.mean() + 4 * sample.std() / len(sample) ** 0.5 < bound
        assert bound < _gordon(width, k - 1, width) * _gordon(k - 1, width - 1, width)
    assert _product_operator(16, 1) == 0.0


def test_operator_variance_covers_the_shipped_moving_frame_maps(shipped_moments):
    """P_op on the shipped path: the sampled ||Ã_j - lambda I||^2/c'^2 (lambda by the trace) stays below
    operator_variance/c'^2 (truncated moments: the window is not sampled), and within a factor 8 of it."""
    width, depth = 16, 16
    sample = torch.cat([operator_deviations(width, depth, seed) for seed in range(3)])
    truncated, _ = truncated_moments(shipped_moments(width), width, 1e-12)
    cp = 1 / (depth ** 0.5 - 1)
    bound = operator_variance(width, cp, truncated) / cp ** 2
    assert float(sample.mean()) + 4 * float(sample.std()) / len(sample) ** 0.5 < bound < 8 * float(sample.mean())


def test_operator_deviations_are_each_moving_frame_maps_distance_to_the_mean_scalar():
    """P_op samples: ||Ã_j - lambda I||^2 / c'^2 with lambda the stack's mean tr Ã_j / (n - 1), the operator norm taken
    here from the largest eigenvalue of the Gram matrix."""
    width, depth = 6, 9
    model, x, _, _ = build_case(width, depth, 2, "alpha_half")
    maps = _init_maps(model, x)[1]
    scale = sum(float(torch.trace(matrix)) for matrix in maps) / (depth * (width - 1))
    eye = torch.eye(width - 1, dtype=torch.float64)
    gram_maxima = [float(torch.linalg.eigvalsh((matrix - scale * eye).T @ (matrix - scale * eye)).max())
                   for matrix in maps]
    cp = depth ** -0.5 / (1 - depth ** -0.5)
    assert operator_deviations(width, depth, 2).tolist() == pytest.approx([value / cp ** 2 for value in gram_maxima],
                                                                          rel=1e-9)


def test_init_measurement_rows_are_the_init_statistics_and_the_null_maxima():
    rows = list(init_measurement([5], [3, 4], 2))
    assert [row[:3] for row in rows] == [(5, depth, seed) for depth in (3, 4) for seed in range(2)]
    model, x, _, _ = build_case(5, 4, 1, "alpha_half")
    nulls = [_transport_statistics(null_maps(5, 4, 1, kind))[0] for kind in ("ginibre", "fixed_step")]
    assert rows[-1][3:] == pytest.approx((*init_statistics(model, x), *nulls), rel=1e-12)
    assert rows[0][3:] != pytest.approx(rows[-1][3:], rel=1e-3)


def test_one_active_unit_window_grows_like_eps_to_the_minus_half(shipped_moments):
    """E[|g|^2; k = 1] -> 2^-n E sqrt(chi^2_n) (3 pi / 8) / sqrt(2 pi eps) as eps -> 0: at the shipped 1e-12 it makes
    E|g|^2 about 29 at n = 16 and is below 1e-3 at n = 32; the lower and upper sums bracket the limit."""
    small, larger = (shipped_moments(width) for width in (16, 32))
    lower = shipped_moments(16, lower=True)
    root_mean = math.sqrt(2) * math.exp(math.lgamma(8.5) - math.lgamma(8))
    limit = 1e6 * 2.0 ** -16 * root_mean * 3 * math.pi / 8 / math.sqrt(2 * math.pi)

    assert lower["window"] < 1.001 * limit and 0.999 * limit < small["window"] < 1.015 * limit
    assert 25 < small["window"] < small["square"] < small["window"] + 1.5
    assert larger["window"] < 1e-3 and larger["square"] < 1.2


def test_branch_moment_sums_bracket_the_moments_and_keep_the_rare_patterns(shipped_moments):
    """The left-edge (upper) and right-edge (lower) Riemann sums of every moment differ by under 3%, and the
    k = 1, 2 patterns are integrated even at n = 128 (which patterns are skipped does not depend on the grid, so a
    coarse one checks it)."""
    upper = shipped_moments(16)
    lower = shipped_moments(16, lower=True)
    wide = branch_derivative_moments(128, 1e-12, points=(200, 100, 20, 60))

    for key in ("square", "square_tail", "operator_main", "operator_tail", "window", "two"):
        assert lower[key] <= upper[key] < 1.03 * lower[key]
    assert math.comb(128, 2) / 2 ** 128 < SKIPPED and wide["window"] > 0 and wide["two"] > 0


def test_chi2_cells_partition_the_support_with_exact_masses_and_partial_means():
    left, right, mass, mean = _chi2_cells(5, -30.0, 50, 20)
    assert left[0] == 0 and right[-1] == np.inf and np.array_equal(left[1:], right[:-1])
    assert mass.sum() == pytest.approx(1, abs=1e-14) and mean.sum() == pytest.approx(5, abs=1e-12)
    assert np.all(left * mass <= mean + 1e-15) and np.all(mean[:-1] <= right[:-1] * mass[:-1] + 1e-15)


def test_skipped_pattern_bound_covers_the_quadrature():
    """At k = 3 (the largest skipped bound per unit probability) the lower (right-edge) Riemann sums of E[. | k],
    below the true moments, stay below ``_skipped_bound``."""
    width, k, eps = 16, 3, 1e-12
    _, _, r_mass, _ = r_cells = _chi2_cells(k, math.log(eps) - 10, 2000, 1000)
    _, _, v_mass, v_mean = v_cells = _chi2_cells(width, math.log(width) - 20, 100, 600)
    s2 = np.outer(r_cells[1], v_cells[1]) / width ** 2 + eps
    cube = eps ** 2 / (width ** 2 * s2 ** 3)
    sums = {"square": ((k - 1) * (width - 1) / (width ** 2 * s2) + (k - 1) * cube) * v_mass + cube * v_mean,
            "square_tail": (k - 1) * cube * v_mass + cube * v_mean,
            "operator_main": _product_operator(width, k) / s2 * v_mass,
            "operator_tail": (width - 1) * cube * v_mean}
    bound = _skipped_bound(width, k)
    for key, value in sums.items():
        assert float((r_mass @ value).sum()) <= bound[key]


def test_truncated_moments_remove_the_window(shipped_moments):
    """The window's k = 1 part (all rank-one: operator_window = (n-1) window) is replaced by its off-window bound, and
    every moment is conditioned by 1/(1 - p_w); H_2 recombines its parts by Minkowski."""
    width, eps = 16, 1e-12
    moments = shipped_moments(width)
    truncated, probability = truncated_moments(moments, width, eps)
    tail = width / 2 ** width * eps ** 0.5 * width ** 4 / ((width - 2) * (width - 4))

    assert probability == pytest.approx(math.sqrt(2 / math.pi) * 1e-3 * 16 / 2 ** 16)
    assert moments["operator_window"] == pytest.approx((width - 1) * moments["window"], rel=1e-12)
    assert truncated["window"] == pytest.approx(tail / (1 - probability)) and truncated["window"] < 1e-6
    assert truncated["square"] == pytest.approx((moments["square"] - moments["window"] + tail) / (1 - probability))
    assert truncated["operator_tail"] == pytest.approx(
        (moments["operator_tail"] - moments["operator_window"] + (width - 1) * tail) / (1 - probability))
    assert truncated["operator"] == pytest.approx(
        (truncated["operator_main"] ** 0.5 + truncated["operator_tail"] ** 0.5) ** 2)
    assert truncated["operator"] < moments["operator"] / 30


def test_widened_moments_grow_only_the_eps_squared_parts(shipped_moments):
    moments = shipped_moments(16)
    wide = widened(moments, 2.0)
    assert wide["square"] == pytest.approx(moments["square"] + 3 * moments["square_tail"])
    assert wide["operator"] == pytest.approx((moments["operator_main"] ** 0.5 + 2 * moments["operator_tail"] ** 0.5)
                                             ** 2)
    assert wide["first"] == pytest.approx(moments["first"] + moments["square_tail"] ** 0.5)
    assert wide["defect"] == pytest.approx(2 * moments["defect"])


def test_sphere_mean_is_an_upper_sum_of_the_coordinate_law():
    """|u| for u a coordinate of a uniform unit vector: total mass 1, E u^2 = 1/n bounded from above within 1%, and an
    increasing function's sum is above the exact integral."""
    for width in (5, 16, 128):
        assert sphere_mean(width, lambda r: np.ones_like(r)) == pytest.approx(1, abs=1e-12)
        assert 1 / width <= sphere_mean(width, lambda r: r ** 2) < 1.01 / width
        log_norm = math.lgamma(width / 2) - math.lgamma((width - 1) / 2) - 0.5 * math.log(math.pi)
        exact = integrate.quad(lambda r, log_norm=log_norm, width=width: 2 * math.exp(log_norm)
                               * (1 - r * r) ** ((width - 3) / 2) * (1 - 2 * r / 3) ** -6, 0, 1, epsrel=1e-12)[0]
        assert exact <= sphere_mean(width, lambda r: (1 - 2 * r / 3) ** -6) < 1.01 * exact


def test_drift_terms_bound_the_exact_per_sample_derivatives():
    """On the whole constraint set and on shipped scalars, at every c' <= cp: |d/dc' (F - c'(a - rho))| <=
    c'(kink + gradient |g|) for F = <Re, Ae> (item 3.1), and the a, <d,g>, <h,g>/sqrt(n) coefficients of
    T_2 + T_3 + T_4 sum to at most c'^2 coefficient, with the terms read at |rho|."""
    width, step = 8, 1e-6
    samples = [_frame_values(width, 16, layer)[0] for layer in range(2)]
    samples.append(_admissible_scalars(width, 4000, torch.Generator().manual_seed(1)))
    for values, cp in itertools.product(samples, (1 / 3, 1 / 7, 2 / 3)):
        kink, gradient, coefficient = (torch.as_tensor(term) for term in drift_terms(cp, values["rho"].abs().numpy()))
        g = values["g2"].sqrt()
        for c in (cp / 3, cp):
            derivative = (_closed_forms(values, c + step, width)[1] - _closed_forms(values, c - step, width)[1]) / (
                2 * step) - values["a"] + values["rho"]
            assert bool((derivative.abs() <= c * (kink + gradient * g) + 1e-6).all())
        rho, beta2 = values["rho"], values["beta2"]
        normal = 1 + 2 * cp * rho + cp ** 2 * beta2
        f, q = normal ** -0.5, (beta2 - rho ** 2).sqrt()
        cosine, sine = (1 + cp * rho) * f, cp * q * f
        weights = cp * ((f - 1).abs() + (1 - cosine) * f + sine * f)
        assert bool((weights <= cp ** 2 * coefficient + 1e-12).all())


def test_embedding_probability_is_the_chi2_law_of_the_renormalised_radius():
    """r_0 = sqrt(m/(m + eps)), m = |z|^2/n: the shipped embedding renormalisation has this radius (W_e scaled so
    that m is near its 1e-12 eps), the closed form matches sampled radii, and it is O(eps^(n/4)) at 1e-12."""
    model, x, _, _ = build_case(16, 16, 0, "alpha_half")
    weight, = (parameter for name, parameter in model.named_parameters() if "W_e" in name)
    with torch.no_grad():
        weight.mul_(1e-6)
        m = float((weight[:, 0] ** 2).mean())
        _, recorded = forward(model, x, record=True)
    radius2 = float((recorded["embed_norm"][0] ** 2).mean())
    assert 0.1 < radius2 < 0.9 and radius2 == pytest.approx(m / (m + 1e-12), rel=1e-9)

    width, eps = 4, 1e-2
    z = np.random.default_rng(0).standard_normal((200000, width))
    m = (z ** 2).mean(1)
    sampled = float((np.sqrt(m / (m + eps)) < 1 - eps ** 0.5).mean())
    exact = embedding_probability(width, eps)
    assert abs(sampled - exact) < 4 * (exact / len(m)) ** 0.5 and exact > 1e-3
    assert embedding_probability(16, 1e-12) < 1e-40 < embedding_probability(16, 1e-6)


def test_init_suffix_bound_is_the_smaller_closed_form_and_tends_to_its_limit(shipped_moments):
    width = 32
    moments = shipped_moments(width)

    def growth_and_shrink(cp):
        bounds = per_block_bounds(width, cp, moments)
        return (cp ** 2 * (bounds["M2"] + cp * bounds["M3"] + cp ** 2 * bounds["M4"]),
                cp ** 2 * (bounds["Lambda2"] + cp ** 2 * bounds["Lambda4"]))

    depth = 64
    cp = 1 / 7
    growth, shrink = growth_and_shrink(cp)
    factor = width_factor(width, depth * operator_variance(width, cp, moments) / (1 + growth))
    doob = 16 * factor * math.exp(depth * growth + 2 * depth * shrink / (1 - shrink))
    scan = suffix_scan(width, moments)

    assert factor == width - 1
    assert init_suffix_bound(width, depth, moments) == pytest.approx(
        min(doob, (width - 1) * depth * (depth + 1) / 2 * math.exp(depth * growth)))
    assert 1 < init_suffix_bound(width, 10 ** 12, moments) / scan["K_inf"] < 1.01
    assert scan["L0"] == 40
    assert init_suffix_bound(width, scan["L0"], moments) <= 2 * scan["K_inf"] < init_suffix_bound(
        width, scan["L0"] - 1, moments)

    dense_depth = constants.DENSE_SUFFIX
    c = dense_depth ** -0.5
    growth, shrink = growth_and_shrink(c / (1 - c))
    tail = 16 * (width - 1) * math.exp(dense_depth * (max(0.0, growth) + 2 * shrink / (1 - shrink)))
    assert init_suffix_bound(width, dense_depth + 1, moments) <= tail


def test_per_block_bounds_need_width_four():
    with pytest.raises(ValueError, match="width >= 4"):
        per_block_bounds(3, 0.1, branch_derivative_moments(4, 1e-2))


def test_width_factor_is_the_smaller_of_frobenius_and_the_optimised_product_bound():
    """min(n - 1, min_(p >= 2) e^((p-1) v) (n-1)^(2/p)) against a grid over p; the product bound wins only once
    log n is large against v (about 8 v), and at fixed v it is n^o(1)."""
    for width, variance in ((32, 0.05), (10 ** 6, 0.3), (10 ** 30, 2.0), (32, 400.0)):
        log_d = math.log(width - 1)
        grid = min((p - 1) * variance + 2 * log_d / p for p in np.linspace(2, 400, 400001))
        assert math.log(width_factor(width, variance)) == pytest.approx(min(log_d, grid), rel=1e-6)
    assert width_factor(32, 400.0) == 31 and width_factor(10 ** 30, 2.0) < 1e-3 * 10 ** 30
    assert width_factor(10 ** 60, 2.0) / width_factor(10 ** 30, 2.0) < 1e9


def test_operator_constant_is_the_operator_variance_over_c2_lambda2(shipped_moments):
    width, depth = 32, 64
    moments = shipped_moments(width)
    cp = 1 / 7
    bounds = per_block_bounds(width, cp, moments)
    lam = 1 - cp ** 2 * (bounds["Lambda2"] + cp ** 2 * bounds["Lambda4"])
    assert operator_constant(width, depth, moments) == pytest.approx(
        operator_variance(width, cp, moments) * depth / lam ** 2)


def test_shipped_stream_eps_satisfies_the_theorem_conditions_from_l_star(shipped_moments):
    """The doc's claim at n = 32: every condition of the stream eps > 0 theorem holds at 1e-12 from L = 16 on (start
    radius r_0 in [1 - sqrt(eps), 1]), with eps_0 about 2e-6; C2 is the stated closed form."""
    moments = shipped_moments(32)
    scan = stream_eps_scan(32, moments)
    at = stream_eps_bounds(32, 16, 1e-12, moments)

    assert scan["L_star"] == 16
    assert at["budget"] <= 0.25 and at["lambda"] > 0 and at["lambda0"] > 0 and at["merge"] <= 0.5
    assert 1e-6 < scan["eps0_star"] < 1e-5
    assert not stream_eps_bounds(32, 16, 10 * scan["eps0_star"], moments)["budget"] <= 0.25
    c_lambda = 16 / 9 * max(1, 1 / at["lambda0"]) * max(1, at["lambda"] ** -15)
    assert at["C2"] == pytest.approx(256 * c_lambda ** 2 * at["width"] * at["mu0"] * at["mu"] ** 15)
    assert at["width"] == 31
    # Beyond the dense range the monotone tail bound holds and is close to the exact value at its start.
    tail, exact = (bound(32, 2001, 1e-12, moments) for bound in (stream_eps_tail, stream_eps_bounds))
    assert exact["budget"] <= tail["budget"] < 1.1 * exact["budget"] and tail["budget"] <= 0.25
    assert exact["C2"] <= tail["C2"] < 1.1 * exact["C2"]


def test_proved_per_block_bounds_cover_the_shipped_moments(shipped_moments):
    """mu_2 - 1 <= c'^2 (M2 + c' M3 + c'^2 M4) and lambda - 1 >= -c'^2 (Lambda2 + c'^2 Lambda4) on shipped samples,
    split into its two proved parts: the sampled c'^2 coefficients match the exact Haar averages
    M2 = G2 (1 - 1/n) - E beta2 (1 - 3/n) and -(1/2 - 1/n) E beta2 (E beta2 = 1 up to 2^-n at branch eps 1e-12), and
    the paired remainders (small SE) stay within c' M3 + c'^2 M4 and c'^2 Lambda4 (4 SE)."""
    width, depth = 32, 64
    (_, _, second, coefficient, square_rest, mean_rest), (upper, lower) = per_block_measurement(
        width, depth, 0, rows=256)
    exact = per_block_bounds(width, 0.0, shipped_moments(width))

    assert abs(second[0] - exact["M2"]) < 4 * second[1]
    assert abs(coefficient[0] + exact["Lambda2"]) < 4 * coefficient[1] + 2.0 ** -width
    assert square_rest[0] + 4 * square_rest[1] <= upper - exact["M2"]
    assert mean_rest[0] - 4 * mean_rest[1] >= lower + exact["Lambda2"]


TINY = ["--widths", "4", "--depths", "2", "--seeds", "1", "--base-lrs", "0.05"]


@pytest.mark.parametrize("mode, rows", [
    ([], 7), (["--insertion"], 20), (["--series", "--series-steps", "1", "--series-order", "2"], 1),
    (["--init-only"], 1), (["--suffixes"], 1), (["--per-block"], 1), (["--operator"], 1),
    (["--stream-eps", "0.01", "0"], 2), (["--flip-coupling", "--control"], 1), (["--second-order"], 2),
    (["--rotation-coupling", "--gelu"], 2),
])
def test_main_runs_each_mode_on_a_tiny_stack(monkeypatch, capsys, mode, rows):
    """One header, then every row with one field per header column."""
    monkeypatch.setattr(sys, "argv", ["normalized_stream_transport", *TINY, *mode])
    main()
    header, *lines = capsys.readouterr().out.splitlines()
    assert len(lines) == rows
    assert all(len(line.split()) == len(header.split()) for line in lines), header


@pytest.mark.parametrize("mode, message", [
    (["--control"], "--control needs --flip-coupling or --rotation-coupling"),
    (["--insertion", "--control"], "--control needs --flip-coupling or --rotation-coupling"),
    (["--gelu"], "--linear-adam and --gelu need --rotation-coupling"),
    (["--flip-coupling", "--linear-adam"], "--linear-adam and --gelu need --rotation-coupling"),
    (["--series-order", "2"], "--series-steps and --series-order need --series"),
    (["--insertion", "--series"], "argument --series: not allowed with argument --insertion"),
])
def test_main_rejects_options_without_their_mode(monkeypatch, capsys, mode, message):
    monkeypatch.setattr(sys, "argv", ["normalized_stream_transport", *TINY, *mode])
    with pytest.raises(SystemExit):
        main()
    assert message in capsys.readouterr().err


def test_constants_main_prints_the_full_and_truncated_rows(monkeypatch, capsys, shipped_moments):
    """n = 32 with the dense scans cut to L <= 2000 (suffix) and L <= 300 (stream; the 256 floor needs it): L0 = 40 and
    L_* = 16 lie inside both, so those two columns are the full scans' values."""
    def moments_at_default_eps(width, eps):
        assert (width, eps) == (32, 1e-12)
        return shipped_moments(width)

    monkeypatch.setattr(constants, "branch_derivative_moments", moments_at_default_eps)
    monkeypatch.setattr(constants, "DENSE_SUFFIX", 2000)
    monkeypatch.setattr(constants, "DENSE_STREAM", 300)
    monkeypatch.setattr(sys, "argv", ["normalized_stream_constants", "--widths", "32", "--operator-depths", "16", "64"])
    constants.main()
    header, *rows = capsys.readouterr().out.splitlines()
    assert header.startswith("width variant square")
    assert [row.split()[:2] for row in rows] == [["32", "full"], ["32", "truncated"]]
    for row in rows:
        fields = row.split()
        assert len(fields) == 27 and (fields[12], fields[14]) == ("40", "16")
    assert rows[0].split()[25] == "-" and float(rows[1].split()[25]) > 0


def _stream_with_branch_end(end, act="relu", between=False, **norm_kw):
    """An MLP branch into a normalised residual: ``end`` None leaves it raw, else a norm of that epsilon ends it
    (``between``: a reshape, a value-preserving op, after it)."""
    from tensor_engine import Graph, Mono

    g = Graph()
    d, d_ff = g.dim("d_model", width=1), g.dim("d_ff", width=1)
    h = g.stream(g.norm(g.linear(g.input("x", g.dim("in"), encoding="dense"), d, "W_e"), "embed_norm", gain=False),
                 "stream", depth=Mono.of(depth=1))
    b = g.linear(g.act(g.linear(h, d_ff, "W_a"), act, name="act"), d, "W_b")
    if end is not None or norm_kw:
        b = g.norm(b, "branch_norm", gain=False, **({} if end is None else {"eps": end}), **norm_kw)
    if between:
        b = g.reshape(b, b.dims, "regrouped")
    g.loss(g.linear(g.residual(h, b, "res", normalized="step"), g.dim("out"), "W_out"))
    return g


def _transport_issues(graph):
    from tensor_engine import ADAM, derive_for

    return [i for i in derive_for(graph, ADAM).issues if "NORMALIZED_STREAM_TRANSPORT" in i]


@pytest.mark.parametrize("build, reported", [
    (lambda: _stream_with_branch_end(None), True),
    (lambda: _stream_with_branch_end(None, act="gelu"), True),
    (lambda: _stream_with_branch_end(0.0), True),
    (lambda: _stream_with_branch_end(0.0, between=True), True),
    (lambda: _stream_with_branch_end(1e-12), False),
    (lambda: _stream_with_branch_end(1e-6), False),
    (lambda: _stream_with_branch_end(1e-6, between=True), False),
    (lambda: _stream_with_branch_end(None, default_eps=True), False),
    (lambda: _stream_with_branch_end(1e-6, clamp=True, kind="l2"), False),
])
def test_unfloored_branch_is_reported(build, reported):
    issues = _transport_issues(build())
    assert bool(issues) == reported
    assert all("not ended by a norm with a positive epsilon" in i for i in issues)


@pytest.mark.parametrize("build", [lambda: prenorm_mlp_stack(stream="normalized"),
                                   lambda: deep_transformer(stream="normalized")])
def test_model_zoo_normalised_streams_have_floored_branches(build):
    assert _transport_issues(build()) == []


def test_the_transport_assumption_links_its_alpha_one_special_case():
    """`NORMALIZED_STREAM_TRANSPORT` names `ngpt_transport_local` as a special case (the published map reads the link),
    and both condition on the same quantity: the realised average of K_l times the normaliser's local constant."""
    from tensor_engine.assumptions import NORMALIZED_STREAM_TRANSPORT
    from tensor_engine.claims import CLAIMS
    from tools.formalization_map import stated_sites

    assert NORMALIZED_STREAM_TRANSPORT.special_cases == ("ngpt_transport_local",)
    assert stated_sites()[0][NORMALIZED_STREAM_TRANSPORT.name]["special_cases"] == ["ngpt_transport_local"]
    claim = CLAIMS["ngpt_transport_local"]
    assert "17 + K k * NormStreamJoint.branchLam epsB" in claim.lean_identity
    assert "average (not the minimum) of K_l Lambda_l" in NORMALIZED_STREAM_TRANSPORT.statement
    assert "average of K_k Λ_k is O(1)" in claim.statement
