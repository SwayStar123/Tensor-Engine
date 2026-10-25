import copy

import pytest
import torch

from experiments.normalized_stream_depth import _block_values, _forward, _states, build_case
from experiments.normalized_stream_transport import (
    _flat_block,
    _project,
    _transport_statistics,
    block_tangent_jacobians,
    first_insertion_term_norm_sum,
    insertion_controls,
    insertion_norms,
    measure_model,
    pre_normalisation,
    run_case,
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


def _random_maps(depth, size, seed):
    generator = torch.Generator().manual_seed(seed)
    base = [torch.eye(size, dtype=torch.float64) + 0.3 * torch.randn(size, size, generator=generator, dtype=torch.float64)
            for _ in range(depth)]
    perturbations = [0.2 * torch.randn(size, size, generator=generator, dtype=torch.float64) for _ in range(depth)]
    return base, perturbations


def test_insertion_norms_match_explicit_enumeration_of_ordered_insertions():
    base, perturbations = _random_maps(4, 3, 0)

    def product(maps):
        result = torch.eye(3, dtype=torch.float64)
        for matrix in maps:
            result = matrix @ result
        return result

    def term(start, stop, chosen):
        return product([perturbations[j] if j in chosen else base[j] for j in range(start, stop + 1)])

    def norm(matrix):
        return float(torch.linalg.matrix_norm(matrix, ord=2))

    intervals = [(start, stop) for start in range(4) for stop in range(start, 4)]
    first = {(l, m): norm(sum(term(l, m, {j}) for j in range(l, m + 1))) for l, m in intervals}
    second = {(l, m): norm(sum((term(l, m, {i, j}) for i in range(l, m + 1) for j in range(i + 1, m + 1)),
                               torch.zeros(3, 3, dtype=torch.float64))) for l, m in intervals}
    maxima, full = insertion_norms(base, perturbations, order=2)

    assert maxima == pytest.approx([max(first.values()), max(second.values())], rel=1e-12)
    assert full == pytest.approx([first[0, 3], second[0, 3]], rel=1e-12)
    assert first_insertion_term_norm_sum(base, perturbations) == pytest.approx(
        sum(norm(term(0, 3, {j})) for j in range(4)), rel=1e-12)


def test_transported_perturbations_preserve_every_trained_product_norm():
    model, x, groups, _ = build_case(6, 3, 0, "alpha_half", 0.5)
    _, recorded = _forward(model, x, record=True)
    initial_states = [state.detach() for state in _states(recorded)]
    initial = [matrix.detach() for matrix in block_tangent_jacobians(model, initial_states)]
    optimizer = EngineOptimizer(groups, betas=(0.9, 0.99))
    objective, _ = _forward(model, x)
    objective.backward()
    optimizer.step()
    _, recorded = _forward(model, x, record=True)
    trained_states = [state.detach() for state in _states(recorded)]
    trained = [matrix.detach() for matrix in block_tangent_jacobians(model, trained_states)]
    perturbations = transported_perturbations(initial, trained, initial_states, trained_states)
    rotation = tangent_rotation(initial_states[0], trained_states[0])
    u, v = (state.reshape(-1) / state.norm() for state in (initial_states[0], trained_states[0]))

    assert torch.allclose(rotation @ u, v, atol=1e-12)
    assert torch.allclose(rotation.T @ rotation, torch.eye(u.numel(), dtype=u.dtype), atol=1e-12)
    assert max(float((a - b).abs().max()) for a, b in zip(initial_states, trained_states)) > 1e-3
    for start in range(3):
        for stop in range(start, 3):
            moved = torch.linalg.multi_dot([trained[j] for j in reversed(range(start, stop + 1))] + [torch.eye(6, dtype=u.dtype)])
            carried = torch.linalg.multi_dot([initial[j] + perturbations[j] for j in reversed(range(start, stop + 1))]
                                             + [torch.eye(6, dtype=u.dtype)])
            assert float(torch.linalg.matrix_norm(carried, ord=2)) == pytest.approx(
                float(torch.linalg.matrix_norm(moved, ord=2)), rel=1e-10)


def test_insertion_controls_keep_the_block_norms():
    model, x, _, _ = build_case(6, 8, 1, "alpha_half", 0.05)
    _, recorded = _forward(model, x, record=True)
    states = [state.detach() for state in _states(recorded)]
    base = [matrix.detach() for matrix in block_tangent_jacobians(model, states)]
    perturbations = [0.01 * matrix for matrix in base]
    controls = insertion_controls(perturbations, states, torch.Generator().manual_seed(0))

    def norms(maps):
        return [float(torch.linalg.matrix_norm(matrix, ord=2)) for matrix in maps]

    assert norms(controls["sign"]) == pytest.approx(norms(perturbations), rel=1e-12)
    assert norms(controls["coherent"]) == pytest.approx(norms(perturbations), rel=1e-12)
    assert sorted(norms(controls["permuted"])) == pytest.approx(sorted(norms(perturbations)), rel=1e-12)
