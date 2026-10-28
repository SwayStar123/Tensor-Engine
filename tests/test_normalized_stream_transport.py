import copy
import functools
import itertools
import math

import pytest
import torch

from experiments.normalized_stream_constants import branch_derivative_moments
from experiments.normalized_stream_depth import _block_values, _forward, _states, build_case
from experiments.normalized_stream_transport import (
    FRAME_COLUMNS,
    SAMPLE_COLUMNS,
    _flat_block,
    _minimal_rotation,
    _residual_factor,
    _tangent,
    _transport_statistics,
    block_tangent_jacobians,
    branch_eps,
    coherent_control,
    init_statistics,
    insertion_norms,
    frame_samples,
    frame_scalars,
    insertion_nulls,
    mean_map_scale,
    measure_model,
    moving_frame_maps,
    null_maps,
    per_block_measurement,
    pre_normalisation,
    relu_flips,
    rotation_drift,
    run_insertion_case,
    run_case,
    state_rotations,
    stream_eps,
    stream_eps_statistics,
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
    vector = _tangent(states[0]) @ raw.reshape(-1)

    _, jvp = torch.func.jvp(_flat_block(model, 0, states[0].shape),
                            (states[0].reshape(-1),), (vector.reshape(-1),))
    expected = _tangent(states[1]) @ jvp.reshape(-1)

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


def test_relu_flips_count_a_hand_built_single_unit_flip():
    model, x, _, _ = build_case(8, 3, 2, "alpha_half", 0.5)
    _, recorded = _forward(model, x, record=True)
    states = [state.detach() for state in _states(recorded)]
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


def test_run_insertion_case_reports_every_variant_and_finite_diagnostics():
    rows = run_insertion_case(4, 3, 0, 0.05, steps=1, draws=2)

    assert [(step, name, draw) for step, name, draw, *_ in rows] == [
        (1, "trained", 0), (1, "own", 0), (1, "rotation", 0), (1, "coherent", 0),
        (1, "sign", 0), (1, "permuted", 0), (1, "sign", 1), (1, "permuted", 1)]
    for _, _, _, *values in rows:
        assert len(values) == 9
        assert all(math.isfinite(value) and value >= 0 for value in values)
    assert rows[0][3] > 0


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
    with pytest.raises(ValueError, match="antipodal"):
        _minimal_rotation(left, -2 * left)


def _init_maps(model, x):
    _, recorded = _forward(model, x, record=True)
    states = _states(recorded)
    jacobians = block_tangent_jacobians(model, states)
    return jacobians, moving_frame_maps(jacobians, states)


def test_moving_frame_maps_carry_every_suffix_norm_and_define_the_mean_map():
    model, x, _, _ = build_case(8, 4, 1, "alpha_half", 0.05)
    jacobians, frame_maps = _init_maps(model, x)
    maximum, endpoint, _, mean_map, _ = init_statistics(model, x)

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
        _, recorded = _forward(model, x, record=True)
        states = _states(recorded)
        jacobians = block_tangent_jacobians(model, states)
        for layer, (jacobian, left, right) in enumerate(zip(jacobians, states[:-1], states[1:], strict=True)):
            h, following = left.reshape(-1).detach(), right.reshape(-1).detach()
            r, r_next = float(h.square().mean().sqrt()), float(following.square().mean().sqrt())
            step = model.params[f"step__{layer}"].detach()
            assert bool((step == step[(0,) * step.dim()]).all())
            ca = c * float(step[(0,) * step.dim()])
            gamma = ca / ((1 - ca) * r + ca)

            def block(d, r=r, layer=layer, gamma=gamma, shape=left.shape):
                branch = _block_values(model, layer, (r * d).reshape(shape))["branch_norm"].reshape(-1)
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
        _, recorded = _forward(model, x, record=True)
        states = [state.detach() for state in _states(recorded)]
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


def _sphere_batch(width, count, seed):
    generator = torch.Generator().manual_seed(seed)
    states = torch.randn(count, width, generator=generator, dtype=torch.float64)
    states = states * width ** 0.5 / states.norm(dim=1, keepdim=True)
    tangents = torch.randn(count, width, generator=generator, dtype=torch.float64)
    tangents = tangents - (tangents * states).sum(1, keepdim=True) * states / width
    return states, tangents / tangents.norm(dim=1, keepdim=True)


def test_frame_scalars_satisfy_the_exact_per_block_identities():
    """Init-suffix item 3, step 1: with c' = c/(1-c), N' = 1 + 2c' rho + c'^2 beta2 and zeta = sigma + tau + c' nu,
    |Ãe|^2 = (|e + c'g|^2 - c'^2 zeta^2/(n N'))/N' and <Re, Ae> = N'^-1/2 (1 + c'a + (C-1) p (p + c' g_d) - S p c' t),
    C = (1 + c' rho) N'^-1/2, S = c' q N'^-1/2, q^2 = beta2 - rho^2, p = <d, e>, g_d = <d, g>, t = <h, g>/sqrt(n)."""
    width, depth = 8, 16
    model, _, _, _ = build_case(width, depth, 0, "alpha_half")
    cp = depth ** -0.5 / (1 - depth ** -0.5)
    for layer in range(3):
        values = dict(zip(FRAME_COLUMNS, frame_scalars(model, layer, *_sphere_batch(width, 16, layer)).T,
                          strict=True))
        a, rho, beta2, sigma, tau, nu, g2 = (values[key] for key in FRAME_COLUMNS[2:])
        normal = 1 + 2 * cp * rho + cp ** 2 * beta2
        zeta = sigma + tau + cp * nu
        q = (beta2 - rho ** 2).sqrt()
        p, along, t = sigma / (width ** 0.5 * q), (nu - rho * tau) / (width ** 0.5 * q), tau / width ** 0.5
        cosine, sine = (1 + cp * rho) / normal.sqrt(), cp * q / normal.sqrt()
        square = (1 + 2 * cp * a + cp ** 2 * g2 - cp ** 2 * zeta ** 2 / (width * normal)) / normal
        mean = (1 + cp * a + (cosine - 1) * p * (p + cp * along) - sine * p * cp * t) / normal.sqrt()

        assert float(g2.median()) > 1e-2 and float((1 - cosine).median()) > 1e-4
        assert torch.allclose(values["square"], square, rtol=1e-12, atol=1e-13)
        assert torch.allclose(values["mean"], mean, rtol=1e-12, atol=1e-13)


def test_branch_derivative_moments_match_the_shipped_branch():
    """The quadrature over the (k, R, V) reduction against shipped-block samples at a branch eps where the k = 1
    window carries over a quarter of E|g|^2."""
    width, eps = 4, 1e-2
    with branch_eps(eps):
        rows = frame_samples(width, 16, 30, 0)
    moments = branch_derivative_moments(width, eps)
    g2 = rows[:, SAMPLE_COLUMNS.index("g2")]
    defect = 1 - rows[:, SAMPLE_COLUMNS.index("beta2")]

    assert moments["window"] > moments["square"] / 4
    assert abs(float(g2.mean()) - moments["square"]) < 4 * float(g2.std()) / len(g2) ** 0.5
    assert abs(float(defect.mean()) - moments["defect"]) < 4 * float(defect.std()) / len(defect) ** 0.5


def test_one_active_unit_window_grows_like_eps_to_the_minus_half():
    """E[|g|^2; k = 1] -> 2^-n E sqrt(chi^2_n) (3 pi / 8) / sqrt(2 pi eps) as eps -> 0: at the shipped 1e-12 it makes
    E|g|^2 about 29 at n = 16 and is below 1e-3 at n = 32."""
    small, larger = (branch_derivative_moments(width, 1e-12) for width in (16, 32))
    root_mean = math.sqrt(2) * math.exp(math.lgamma(8.5) - math.lgamma(8))

    assert small["window"] * 1e-6 == pytest.approx(2.0 ** -16 * root_mean * 3 * math.pi / 8 / math.sqrt(2 * math.pi),
                                                   rel=1e-3)
    assert 25 < small["window"] < small["square"] < small["window"] + 1.5
    assert larger["window"] < 1e-3 and larger["square"] < 1.2


def test_proved_per_block_bounds_cover_the_shipped_moments():
    """mu_2 - 1 <= c'^2 (M2 + c' M3) and lambda - 1 >= -c'^2 (Lambda2 + c' Lambda3) on shipped samples (4 SE)."""
    (square, mean, _, _), (upper, lower) = per_block_measurement(32, 64, 0, rows=128)

    assert square[0] + 4 * square[1] <= upper
    assert mean[0] - 4 * mean[1] >= lower
