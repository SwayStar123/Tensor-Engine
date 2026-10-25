import copy
import functools
import itertools

import pytest
import torch

from experiments.normalized_stream_depth import _block_values, _forward, _states, build_case
from experiments.normalized_stream_transport import (
    _flat_block,
    _project,
    _transport_statistics,
    block_tangent_jacobians,
    coherent_control,
    insertion_nulls,
    insertion_norms,
    relu_flips,
    measure_model,
    pre_normalisation,
    run_case,
    state_rotations,
    tangent_rotation,
    transported_perturbations,
)
from tensor_engine import torch_ops
from tensor_engine.torch_optim import EngineOptimizer


def test_transport_measurement_reports_path_and_positive_denominators():
    rows = run_case(4, 2, 0, 0.05)

    assert [(step, t) for step, t, *_ in rows] == [
        (0, 0.0),
        (1, 0.0), (1, 0.5), (1, 1.0),
        (2, 0.0), (2, 0.5), (2, 1.0),
    ]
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
    _, recorded = _forward(model, x, record=True)
    states = _states(recorded)
    raw = torch.arange(5, dtype=x.dtype).reshape_as(states[0])
    vector = _project(raw, states[0])

    _, jvp = torch.func.jvp(_flat_block(model, 0, states[0].shape),
                            (states[0].reshape(-1),), (vector.reshape(-1),))
    expected = _project(jvp.reshape_as(states[1]), states[1]).reshape(-1)

    assert torch.allclose(block_tangent_jacobians(model, states)[0] @ raw.reshape(-1), expected,
                          rtol=1e-12, atol=1e-12)


def test_suffix_composition_matches_autograd_jacobian_of_the_multi_block_forward():
    model, x, _, _ = build_case(8, 4, 1, "alpha_half", 0.05)
    _, recorded = _forward(model, x, record=True)
    states = _states(recorded)
    flat = [state.reshape(-1) for state in states]

    def tangent(h):
        return torch.eye(h.numel(), dtype=h.dtype) - torch.outer(h, h) / h.square().sum()

    def norm(start, stop):
        def chain(h):
            value = h.reshape(states[0].shape)
            for layer in range(start, stop):
                value = _block_values(model, layer, value)["res"]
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


def test_pre_normalisation_sum_renormalises_to_the_recorded_block_output():
    model, x, _, _ = build_case(6, 4, 2, "alpha_half", 0.05)
    _, recorded = _forward(model, x, record=True)
    states = _states(recorded)

    for layer, (state, output) in enumerate(zip(states[:-1], states[1:], strict=True)):
        pre = pre_normalisation(model, layer, state)
        assert torch.allclose(torch_ops.norm(pre, n_over=1), output, rtol=1e-12, atol=1e-12)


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
    _, recorded = _forward(model, x, record=True)
    initial_states = [state.detach() for state in _states(recorded)]
    optimizer = EngineOptimizer(groups, betas=(0.9, 0.99))
    objective, _ = _forward(model, x)
    objective.backward()
    optimizer.step()
    _, recorded = _forward(model, x, record=True)
    return initial_model, model, initial_states, [state.detach() for state in _states(recorded)]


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
    _, recorded = _forward(model, x, record=True)
    states = [state.detach() for state in _states(recorded)]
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


def test_relu_flips_count_pre_activation_sign_changes():
    initial_model, model, initial_states, trained_states = _trained_point(8, 3, 2, 0.5)

    assert relu_flips(initial_model, initial_model, initial_states, initial_states) == 0
    assert relu_flips(initial_model, model, initial_states, trained_states) > 0
