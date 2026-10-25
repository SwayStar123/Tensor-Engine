import copy

import pytest
import torch

from experiments.normalized_stream_depth import _block_values, _forward, _states, build_case
from experiments.normalized_stream_transport import (
    _flat_block,
    _minimal_rotation,
    _project,
    _transport_statistics,
    block_tangent_jacobians,
    init_statistics,
    measure_model,
    null_maps,
    pre_normalisation,
    run_case,
)
from tensor_engine import torch_ops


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


def test_init_block_tangent_maps_are_rotation_equivariant():
    """The moving-frame theorem's premise: rotating every weight by Q rotates states and tangent maps by Q."""
    model, x, _, _ = build_case(6, 3, 4, "alpha_half", 0.05)
    rotation, _ = torch.linalg.qr(torch.randn(6, 6, generator=torch.Generator().manual_seed(0), dtype=x.dtype))
    rotated = copy.deepcopy(model)
    with torch.no_grad():
        for name, value in rotated.params.items():
            if name.startswith(("W_e", "W_b")):
                value.copy_(rotation @ value)
            elif name.startswith("W_a"):
                value.copy_(value @ rotation.T)
    _, recorded = _forward(model, x, record=True)
    _, rotated_recorded = _forward(rotated, x, record=True)
    states, rotated_states = _states(recorded), _states(rotated_recorded)

    for state, rotated_state in zip(states, rotated_states, strict=True):
        assert torch.allclose(rotated_state.reshape(-1), rotation @ state.reshape(-1), rtol=1e-12, atol=1e-12)
    for jacobian, rotated_jacobian in zip(block_tangent_jacobians(model, states),
                                          block_tangent_jacobians(rotated, rotated_states), strict=True):
        assert torch.allclose(rotated_jacobian, rotation @ jacobian @ rotation.T, rtol=1e-10, atol=1e-12)


def test_minimal_rotation_is_the_plane_rotation_between_two_directions():
    generator = torch.Generator().manual_seed(1)
    left, right, other = torch.randn(3, 5, generator=generator, dtype=torch.float64)
    rotation = _minimal_rotation(left, right)
    plane = torch.stack([left, right]).T
    complement = other - plane @ torch.linalg.lstsq(plane, other).solution

    assert torch.allclose(rotation.T @ rotation, torch.eye(5, dtype=torch.float64), atol=1e-12)
    assert torch.allclose(rotation @ (left / left.norm()), right / right.norm(), atol=1e-12)
    assert torch.allclose(rotation @ complement, complement, atol=1e-12)


def test_init_statistics_endpoint_is_the_full_product_and_bounded_by_the_interval_maximum():
    model, x, _, _ = build_case(8, 4, 1, "alpha_half", 0.05)
    _, recorded = _forward(model, x, record=True)
    jacobians = block_tangent_jacobians(model, _states(recorded))
    maximum, endpoint, _, mean_map, branch_rms = init_statistics(model, x)
    product = jacobians[3] @ jacobians[2] @ jacobians[1] @ jacobians[0]

    assert endpoint == pytest.approx(float(torch.linalg.matrix_norm(product.detach(), ord=2)), rel=1e-12)
    assert maximum == pytest.approx(_transport_statistics(jacobians)[0], rel=1e-12)
    assert endpoint <= maximum
    assert 0 < mean_map < 1.5
    assert branch_rms > 0


def test_ginibre_null_has_the_stated_mean_map():
    width, depth = 5, 4
    maps = torch.stack([block for seed in range(400) for block in null_maps(width, depth, seed, "ginibre")])
    error = maps.mean(0) - (1 - 1 / (2 * depth)) * torch.eye(width - 1, dtype=maps.dtype)
    standard_error = (depth * width) ** -0.5 / maps.shape[0] ** 0.5

    assert float(error.abs().max()) < 5 * standard_error * 2 ** 0.5
