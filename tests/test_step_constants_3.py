import pytest

from tests.step_constants_cases import (
    test_a_drawn_first_step_is_stated_where_a_transform_reads_the_draw,
    test_a_drawn_first_step_is_stated_exactly_where_a_transform_reads_the_draw,
    test_a_spectral_read_of_one_rank_one_pair_states_no_drawn_step,
    test_the_rank_cap_range_reads_the_claims_constants,
    test_the_rank_cap_range_counts_the_executed_normalisation_and_steps,
    test_a_spectral_probe_corrects_muons_gain_for_many_uses,
    test_a_probe_leaves_the_flat_default_where_the_spectrum_is_not_identified,
    test_large_correlated_gradient_draw_keeps_rank_one,
    test_op_scales_are_composed_in_forward_and_backward_constants,
    test_dense_input_default_is_gaussian_and_can_be_stated_explicitly,
    test_a_gradient_read_as_a_gaussian_law_is_stated_where_a_trained_parameter_reads_it,
    test_first_step_random_map_states_its_exact_clt_constant,
    test_a_gaussian_sum_states_only_its_gaussian_law_where_it_is_read,
    test_the_clt_constant_is_stated_by_a_random_linear_maps_read_only,
    test_a_loss_without_a_first_step_law_is_refused,
    test_probe_group_constants_use_unprobed_theory,
    test_depth_tied_constants_raise_before_any_uses_are_dropped,
    test_scaled_attention_metadata_is_explicitly_unsupported,
    test_input_override_names_must_be_graph_inputs,
    test_selecting_input_overrides_are_reported,
    test_input_report_identifies_default_gaussian_law,
    test_input_reports_identify_supplied_correlations,
    test_mixed_use_correlations_absorb_rounding_only,
    test_drawn_steps_execute_the_transform_on_the_gradients_draw,
    test_block_and_factored_first_steps_are_their_maps_on_the_draw,
    test_sign_orthogonal_takes_the_sign_outer_product_on_one_use,
    test_post_second_moment_first_step_is_each_block_at_unit_rms,
    test_an_entry_moment_first_step_is_the_sign_step_with_the_inners_agreement,
    test_a_block_step_on_one_use_is_the_closed_form_of_its_signals_law,
    test_a_block_step_on_one_use_is_the_mean_of_executed_gains,
    test_a_block_step_on_a_one_hot_or_constant_input_reads_its_l1_norm,
    test_one_use_direction_is_what_the_executed_step_does,
    test_one_use_mis_declarations_fail_the_check,
    test_keeps_sign_is_what_the_executed_step_does,
    test_keeps_sign_mis_declarations_fail_the_check,
    test_a_post_moment_first_step_on_one_use_is_its_closed_form,
    test_a_population_mean_reads_the_draw,
    test_drawn_steps_refuse_what_they_cannot_read,
    test_a_trust_ratio_first_step_is_the_inner_at_the_init_rms,
    test_mlp_gains_of_the_factored_block_relative_and_post_moment_steps,
    test_shipped_optimizers_take_a_first_step_on_a_multi_position_model,

)

pytestmark = pytest.mark.torch_threads(1)    # small matrices: intra-op threads only add contention


def test_fixed_trace_spectral_integral_without_a_draw(monkeypatch):
    """For 2 x 2, singular fractions cos a, sin a have density 2 cos(2a), 0 < a < pi/4
    (real SVD Jacobian |s1²-s2²| on the unit circle). Independent integration of the executed polynomial."""
    import math
    import numpy as np
    from scipy.integrate import quad
    from tensor_engine import step_constants as sc
    from tensor_engine.newton_schulz import newton_schulz_polynomial

    monkeypatch.setattr(np.random, "default_rng", lambda *args: pytest.fail("unexpected Gaussian draw"))
    context = sc.StepContext(None, 1, 1, tracked=frozenset())
    law = sc.GradientLaw(2, (sc.Column(2, 1.0, 1.0),), 0.5, sc.Stat(1.0), 2, context=context)

    def integral(f):
        return quad(lambda a: 2 * math.cos(2 * a) * (f(math.cos(a)) + f(math.sin(a))), 0, math.pi / 4,
                    epsabs=1e-12, epsrel=1e-12)[0]

    response = sc.muon_spectrum_response(law)
    assert response.gain == pytest.approx(integral(lambda t: t * newton_schulz_polynomial(t)), rel=1e-12)
    assert response.fro ** 2 == pytest.approx(integral(lambda t: newton_schulz_polynomial(t) ** 2), rel=1e-12)
    spectrum = sc.spectral_law(law)
    _, dg = spectrum.polynomial(lambda t: t * newton_schulz_polynomial(t), 1563)
    _, de = spectrum.polynomial(lambda t: newton_schulz_polynomial(t) ** 2, 3125)
    assert 0 < de < sc.ENCLOSURE_TOLERANCE * response.fro ** 2
    assert 0 < dg < sc.ENCLOSURE_TOLERANCE * response.gain
    polar = sc.spectral_response(law, 0)
    assert polar.gain == pytest.approx((4 * math.sqrt(2) - 2) / 3)
    assert polar.fro == pytest.approx(math.sqrt(2))
    lower, upper = sc.muon_rank_cap_range(law)
    assert 0 < lower <= response.fro <= upper
    assert sc.GAUSSIAN_STEP in context.stated and sc.DRAWN_STEP not in context.stated


def test_fixed_trace_moments_and_active_block_lengths():
    """The many-use Gaussian model and a padded lookup with the same live rectangle. Stored widths
    include dead coordinates for block RMS, not for the Gram moments or the chi ratios."""
    import math
    import numpy as np
    from scipy.integrate import quad
    from scipy.stats import beta
    from tensor_engine import step_constants as sc
    from tensor_engine.calculus import Elementwise
    from tensor_engine.torch_optim import DEFAULT_BETAS
    from tests.step_constants_cases import _law

    m, n = 8, 4
    padded = sc.GradientLaw(10, (sc.Column(4, 1, 1), sc.Column(12, 0, 0, 0)), 1.0,
                            sc.Stat(1.0, profile=np.array([1.25] * m + [0.0, 0.0])), 4)
    for law in (_law(128, m, n), padded):
        spectrum = sc.spectral_law(law)
        energy = law.grad_f2()
        assert spectrum.rank == n
        assert spectrum.moment(1) == pytest.approx(energy)
        fourth, error = spectrum.polynomial(lambda t: t ** 4, 2)
        assert error == 0
        assert fourth == pytest.approx((m + n + 1) / (m * n + 2))
        assert sc.spectral_response(law, -1).fro ** 2 == pytest.approx(n * (m * n - 2) / (m - n - 1) / energy)
        for moment, count, live, stored in (("rows", m, n, law.cols), ("columns", n, m, law.rows)):
            step = Elementwise(moment=moment).first_step(law, DEFAULT_BETAS)
            fraction = beta(live / 2, (m * n - live) / 2)
            expected = count * quad(lambda u: math.sqrt(stored * energy * u) * fraction.pdf(u), 0, 1)[0]
            assert step.gain == pytest.approx(expected)
            assert step.fro == pytest.approx(math.sqrt(count * stored))


@pytest.mark.parametrize("gap,power", [(0, -0.25), (1, -0.75), (2, -0.5)])
def test_fractional_inverse_at_the_hard_edge(gap, power):
    """Rank two: y = sin(2a) has density (gap+1)y^gap by the real SVD Jacobian."""
    import math
    from scipy.integrate import quad
    from tensor_engine import step_constants as sc
    from tests.step_constants_cases import _law

    law = _law(64, 2, 2 + gap)
    response = sc.spectral_response(law, power)

    def integral(q):
        def density(a):
            radius = math.sqrt(law.grad_f2())
            return (2 * (gap + 1) * math.cos(2 * a) * math.sin(2 * a) ** gap
                    * ((radius * math.sin(a)) ** q + (radius * math.cos(a)) ** q))
        return quad(density, 0, math.pi / 4)[0]

    assert response.gain == pytest.approx(integral(1 + power))
    assert response.fro ** 2 == pytest.approx(integral(2 * power))


def test_lookup_colour_and_population_are_not_iid():
    import numpy as np
    from dataclasses import replace
    from tensor_engine import step_constants as sc
    from tensor_engine.use_kernels import Uses, coherence, equicorrelated
    from tests.step_constants_cases import _law

    u = Uses(np.eye(4), 0)
    signal = Uses(equicorrelated(4, 0.5), 0)
    context = sc.StepContext(None, 1, 1, tracked=frozenset())
    lookup = sc.GradientLaw(8, (sc.Column(4, 1, 1),), 1, sc.Stat(1), 4, context=context)
    for law in (replace(lookup, coherence=coherence(u, signal, 1)),
                replace(lookup, delta=sc.Stat(1, spectrum=np.arange(1, 9))),
                replace(lookup, mean=1)):
        context.stated.clear()
        sc.spectral_response(law, 0)
        assert sc.DRAWN_STEP in context.stated and sc.GAUSSIAN_STEP not in context.stated
    coloured = sc._lookup_colour(replace(lookup, coherence=coherence(u, signal, 1)))
    np.testing.assert_array_equal(coloured, signal.within)
    context.stated.clear()
    sc.spectral_response(replace(_law(256, 8, 4), context=context), 0)
    assert sc.GAUSSIAN_STEP in context.stated and sc.DRAWN_STEP not in context.stated


def test_lookup_active_counts_and_assumption_scope():
    import numpy as np
    from dataclasses import replace
    from tensor_engine import step_constants as sc
    from tensor_engine.errors import FirstStepRefused

    context = sc.StepContext(None, 1, 1, tracked=frozenset())
    d = sc.Stat(1)
    for k in (8, 32):
        law = sc.GradientLaw(32, sc.uniform_token_columns(32, k, d), 1, d, k, context=context)
        explicit = replace(law, columns=sc.token_columns([1 / 32] * 32, k, d))
        sampled = np.random.default_rng(0).multinomial(k, [1 / 32] * 32)
        assert sc.spectral_law(explicit).rank == np.count_nonzero(sampled)
        assert sc.spectral_response(explicit, 0) == sc.spectral_response(law, 0)
    context.stated.clear()
    sc.spectral_response(replace(law, columns=(sc.Column(1, 1, 1),)), 0)
    with pytest.raises(FirstStepRefused, match="negative spectral power"):
        sc.spectral_response(replace(law, columns=(sc.Column(32, 1, 1),)), -0.5)
    assert not context.stated


def test_wide_spectral_integral_refuses_without_stating_the_approximation(monkeypatch):
    """A high cosine just outside the retained range has a tail larger than the integral."""
    import numpy as np
    from tensor_engine import step_constants as sc
    from tensor_engine.errors import FirstStepRefused
    from tensor_engine.step_spectrum import ORDER

    def oscillating(steps, t):
        return t * np.cos(2 * ORDER * np.arccos(t))

    monkeypatch.setattr(sc, "ns_iterate", oscillating)
    context = sc.StepContext(None, 1, 1, tracked=frozenset())
    law = sc.GradientLaw(2, (sc.Column(2, 1, 1),), 1, sc.Stat(1), 2, context=context)
    with pytest.raises(FirstStepRefused, match="spectral gain"):
        sc.muon_spectrum_response(law)
    assert not context.stated


def test_zipf_lookup_preserves_live_count_and_energy():
    """Compare the active dimension and Gaussian energy to independent multinomial occupancies.
    The squared polar norm counts occupied columns because there are more rows than tokens."""
    import numpy as np
    from tensor_engine import step_constants as sc
    from tests import bands

    vocab, k = 32, 32
    probs = 1 / np.arange(1, vocab + 1)
    probs /= probs.sum()
    counts = np.random.default_rng(42).multinomial(k, probs, size=2048)
    d = sc.Stat(1)
    law = sc.GradientLaw(64, sc.token_columns(probs, k, d), 1, d, k)
    rng = np.random.default_rng(1)
    gradients = [sc._gradient_draw(law, rng)[0] for _ in counts]
    difference = np.array([g.shape[1] for g in gradients]) - np.count_nonzero(counts, axis=1)
    energy = np.array([(g ** 2).sum() / law.rows for g in gradients])
    assert abs(difference.mean()) <= bands.mean(difference, tests=2)
    assert abs(energy.mean() - k) <= bands.mean(energy, tests=2)
    selected = np.random.default_rng(0).multinomial(k, probs)
    assert sc.spectral_response(law, 0).fro ** 2 == pytest.approx(np.count_nonzero(selected))


@pytest.mark.parametrize("case", ["shared", "graft", "actual", "clip", "tokens", "inverse", "probe", "support"])
def test_spectral_admission_counterexamples(case):
    import math
    import numpy as np
    from dataclasses import replace
    from tensor_engine import step_constants as sc
    from tensor_engine.calculus import Elementwise, Grafted, Identity, Kronecker
    from tensor_engine.errors import FirstStepRefused
    from tensor_engine.torch_optim import DEFAULT_BETAS
    from tensor_engine.update_norms import Clipped, UnitRMS
    from tensor_engine.use_kernels import Uses, coherence

    context = sc.StepContext(None, 1, 1, tracked=frozenset())
    d = sc.Stat(1)
    law = sc.GradientLaw(2, (sc.Column(2, 1, 1),), 0.5, d, 2, context=context)
    if case == "shared":
        for n in (5, 9):
            c = coherence(Uses(np.eye(n), 0), Uses(np.ones((n, n)), 0), 1)
            shared = replace(law, rows=16, columns=(sc.Column(n, 1, 1),), uses=n, coherence=c)
            assert sc.spectral_response(shared, 0).fro == pytest.approx(1)
    elif case == "tokens":
        for p in ([0.35, 0.34, 0.31], [0.9, 0.1]):
            sample = replace(law, columns=sc.token_columns(p, 2, d))
            live = np.count_nonzero(np.random.default_rng(0).multinomial(2, p))
            assert sc.spectral_response(sample, 0).fro ** 2 == pytest.approx(live)
        assert sc.DRAWN_STEP in context.stated and sc.GAUSSIAN_STEP not in context.stated
        context.stated.clear()
        one = replace(law, columns=sc.token_columns([0.41, 0.4, 0.19], 1, d), uses=1)
        assert sc.spectral_response(one, 0).fro == pytest.approx(1) and not context.stated
    elif case == "inverse":
        with pytest.raises(FirstStepRefused, match="negative spectral power"):
            sc.spectral_response(replace(law, columns=sc.uniform_token_columns(4, 4, d), uses=4), -0.75)
    elif case == "support":
        # Two independent groups of identical coordinates: eigensolver noise is not extra rank.
        cov = np.kron(np.eye(2), np.ones((5, 5)))
        w = np.maximum(0, np.linalg.eigvalsh(cov)[::-1])
        w[2] = max(w[2], np.finfo(float).eps)  # exercise a positive residual even on exact-zero builds
        signal = sc.Stat(1, spectrum=w)
        wide = replace(law, rows=10, delta=signal, columns=(sc.Column(16, 1, 1),), uses=16)
        assert sc.spectral_response(wide, 0).fro ** 2 == pytest.approx(2)
        with pytest.raises(FirstStepRefused, match="negative spectral power"):
            sc.spectral_response(replace(law, rows=10, delta=signal), -0.75)
    elif case == "probe":
        with pytest.raises(FirstStepRefused, match="eigenvectors"):
            Elementwise(moment="rows").first_step(replace(law, delta=sc.Stat(1, spectrum=[2, 0])), DEFAULT_BETAS)
    else:
        direction = Kronecker("14999/20000", 0, memory_class="fixed")
        transform = {"graft": Grafted(Identity(), direction), "actual": UnitRMS(direction, 0.5, "actual"),
                     "clip": Clipped(direction, 0.5)}[case]
        response = transform.first_step(law, DEFAULT_BETAS)
        s = np.linalg.svd(np.random.default_rng(0).standard_normal((2, 2)), compute_uv=False)
        s /= np.linalg.norm(s)
        step = s ** (-0.4999)
        assert response.gain == pytest.approx(s @ step / math.sqrt(step @ step))
        assert response.fro == pytest.approx(1)
        assert sc.DRAWN_STEP in context.stated and sc.GAUSSIAN_STEP not in context.stated


def test_odd_rank_inverse_moment():
    """For 3 x 4, the fixed-trace density is proportional to the absolute Vandermonde. Integrating out
    y,z (y+z=1−x) gives marginal 5(a²−b|b|), a=(3x−1)², b=a−(1−x)². Integrate 3/sqrt(x) about x=1/2."""
    import math
    from tensor_engine import step_constants as sc

    law = sc.GradientLaw(3, (sc.Column(4, 1, 1),), 1 / math.sqrt(12), sc.Stat(1), 4)
    assert sc.spectral_response(law, -0.5).fro ** 2 == pytest.approx((128 + 64 * math.sqrt(2)) / 21)


def test_many_white_uses_keep_the_joint_stein_reading():
    from dataclasses import replace
    import numpy as np
    from tensor_engine import step_constants as sc
    from tensor_engine.use_kernels import Uses, coherence
    from tests.step_constants_cases import _law

    u = Uses(np.eye(1), 0)
    law = _law(129, 16, 16)
    for response in (sc.muon_spectrum_response, lambda g: sc.spectral_response(g, 0)):
        context = sc.StepContext(None, 1, 1, tracked=frozenset())
        marginal = response(law)
        joint = response(replace(law, context=context, coherence=coherence(u, u, 129, inputs=16)))
        assert (joint.gain, joint.fro) == pytest.approx((marginal.gain, marginal.fro))
        assert joint.shared is not None and joint.template is not None
        assert sc.GAUSSIAN_STEP in context.stated and sc.DRAWN_STEP in context.stated


def test_entry_post_moment_rescales_with_the_same_occupancy():
    """For the identity inner the signs agree exactly. Given the hit counts, each live column's
    absolute Gaussian mean is sqrt(2 hits / pi), and the step norm counts those same live columns."""
    import math
    import numpy as np
    from tensor_engine import step_constants as sc
    from tensor_engine.calculus import Identity
    from tensor_engine.torch_optim import DEFAULT_BETAS
    from tensor_engine.update_norms import PostSecondMoment, UnitRMS

    d = sc.Stat(1)
    law = sc.GradientLaw(8, sc.uniform_token_columns(200, 64, d), 1, d, 64)
    transform = UnitRMS(PostSecondMoment(Identity(memory_class="fixed"), "entry"), 1, "actual")
    step = transform.first_step(law, DEFAULT_BETAS)
    hits = np.random.default_rng(0).multinomial(64, [1 / 200] * 200)
    gain = law.rows * np.sqrt(2 * hits / math.pi).sum() * math.sqrt(law.cols / np.count_nonzero(hits))
    assert step.gain == pytest.approx(gain)
    assert step.fro == pytest.approx(math.sqrt(law.numel))
