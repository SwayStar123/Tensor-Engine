"""The optimizer fuzzer (experiments/fuzz/{chains,quadratic,optimum,closed_form,calibration,optim}.py)."""
import json
from fractions import Fraction

import numpy as np
import pytest
from scipy.stats import binomtest, norm

from experiments.fuzz import calibration, chains, closed_form, optim, optimum, quadratic, sign_sde
from experiments.fuzz.optimum import Band, Comparison, Slope
from experiments.fuzz.quadratic import Condition, Quadratic
from tensor_engine import ADAM, MUON, SGD, Chain, Mono, TrainingScale
from tensor_engine.assumptions import MOVING_BETA_STEP_BOUND
from tensor_engine.calculus import Elementwise, MemoryClass, executed_transforms
from tensor_engine.sde import NO_ISO_HORIZON_FAMILY
from tests.references import P16_LR

pytestmark = pytest.mark.usefixtures("one_thread")

K0 = optimum.FUZZ_STEPS
LARGE = Condition(1, optimum.SCALE_UP * K0)


@pytest.fixture(scope="module")
def band():
    return calibration.calibrated_band(SGD)


# Not calibrated: a band wide enough that nothing is flagged, for tests of plumbing only (never of a verdict).
PLUMBING_BAND = Band(((K0, 1.0), (LARGE.steps, 1.0), (1, 1.0)))
SMALL_STEPS = 4
SMALL_BAND = Band(((SMALL_STEPS, 1.0), (optimum.SCALE_UP * SMALL_STEPS, 1.0)))


@pytest.mark.parametrize("quantity, field", [("eps", "eps"), ("one_minus_beta1", "betas")])
def test_mutated_quadratic_coefficients_carry_no_group_verification(quantity, field):
    base, target = Condition(1, 64), Condition(1, 128)
    quad = Quadratic()
    scale = TrainingScale.noise_dominated(duration_exponent=Fraction(-1, 2))
    options = {"base_betas": (0.9, 0.99)}
    clean = quadratic.render(ADAM, quad, target, base, scale, **options)
    planted = quadratic.render(ADAM, quad, target, base, scale, {quantity: Mono.of(tokens=-1)}, **options)
    assert MOVING_BETA_STEP_BOUND in clean.rule.assumes and MOVING_BETA_STEP_BOUND in planted.rule.assumes
    assert clean.group[field] != planted.group[field]
    assert "verification" in clean.group and "verification" not in planted.group


def test_sweep_is_deterministic_and_round_trips_through_json():
    first, second = chains.sweep(3, 60), chains.sweep(3, 60)
    assert [chains.describe(c) for c in first.chains] == [chains.describe(c) for c in second.chains]
    assert first.rejections == second.rejections
    for chain in first.chains:
        spec = json.loads(json.dumps(chains.describe(chain)))
        assert chains.build(spec).transform == chain.transform


def test_sweep_covers_every_transform_class_and_counts_refusals():
    found = chains.sweep(0, 300)
    seen = {type(t) for c in found.chains for t in chains.nested(c.transform)}
    assert seen == chains.transform_classes()
    assert {type(t) for t in executed_transforms()} <= chains.transform_classes()
    assert found.rejections["ValueError: transform sgd cannot use hybrid memory: it has no running second moment"] > 0


def test_shrink_reaches_a_locally_minimal_failing_chain():
    def undamped(spec):
        return any(isinstance(t, Elementwise) and not t.damped for t in chains.nested(chains.build(spec).transform))

    wrapped = next(chains.describe(c) for c in chains.sweep(1, 200).chains
                   if undamped(chains.describe(c)) and chains.children(c.transform))
    minimal = chains.shrink_chain(wrapped, undamped)
    assert undamped(minimal)
    assert not chains.children(chains.build(minimal).transform)
    assert chains.build(minimal).transform == Elementwise(damped=False)


def test_shrink_resets_every_setting_the_failure_does_not_need():
    spec = chains.describe(Chain(Elementwise(damped=False, memory_class="slow")))

    def undamped(candidate):
        return not chains.build(candidate).transform.damped

    assert chains.build(chains.shrink_chain(spec, undamped)).transform == Elementwise(damped=False)
    assert chains.build(chains.shrink_chain(spec, lambda candidate: True)).transform == Elementwise()


def synthetic(residual, steps, degenerate=0.0, sd=0.01) -> Slope:
    return Slope("lr", "fixed_batch", steps, Fraction(0), None, None, residual, sd, degenerate, ())


def test_verdict_decides_on_the_larger_run_and_names_the_trend():
    band = Band(((K0, 0.05), (LARGE.steps, 0.01)))
    growing = Comparison(synthetic(0.0, K0), synthetic(0.2, LARGE.steps), band)
    persistent = Comparison(synthetic(0.2, K0), synthetic(0.2, LARGE.steps), band)
    shrunk = Comparison(synthetic(0.2, K0), synthetic(0.0, LARGE.steps), band)
    assert (growing.verdict, growing.trend) == ("mismatch", "growing")
    assert (persistent.verdict, persistent.trend) == ("mismatch", "persistent")
    assert (shrunk.verdict, shrunk.trend) == ("consistent", None)
    with pytest.raises(ValueError, match="not calibrated at 64"):
        Comparison(synthetic(0.0, 16), synthetic(0.2, 64), band).verdict


def test_degenerate_draws_count_inside_the_band_and_refuse_above_the_limit():
    band = Band(((K0, 0.05), (LARGE.steps, 0.01)))
    clear = synthetic(0.2, LARGE.steps)
    assert clear.p_value(0.01) < 1e-6
    assert synthetic(0.2, LARGE.steps, degenerate=0.04).p_value(0.01) == pytest.approx(0.04 + clear.p_value(0.01))
    refused = Comparison(synthetic(0.0, K0), synthetic(0.2, LARGE.steps, degenerate=optimum.MAX_DEGENERATE + 0.01),
                         band)
    assert refused.verdict == "unresolved"


def test_a_vertex_outside_its_fit_window_is_degenerate_not_clipped():
    grid = np.arange(5.0)
    assert optimum.parabola_vertex(grid, np.exp((grid - 2.0) ** 2)) == (pytest.approx(2.0), None)
    zigzag = optimum.parabola_vertex(grid, np.exp([1.8, 0.1, 2.2, 0.0, 2.3]))
    assert zigzag == (3.0, "parabola vertex outside its fit window")


@pytest.mark.parametrize("boundary", [0.0, 4.0])
def test_parabola_vertex_preserves_the_grid_edge_and_its_reason(boundary):
    grid = np.arange(5.0)
    assert optimum.parabola_vertex(grid, np.exp((grid - boundary) ** 2)) == (boundary, optimum.EDGE)


def test_holm_steps_down():
    assert optimum.holm([0.001, 0.02, 0.04], 0.05) == [True, True, True]
    assert optimum.holm([0.001, 0.03, 0.04], 0.05) == [True, False, False]
    assert optimum.holm([0.02, 0.02], 0.03) == [False, False]


def test_the_closed_form_refuses_a_step_that_is_not_heavy_ball():
    with pytest.raises(ValueError, match="adam's executed step is not"):
        closed_form.exact_residuals(ADAM, Quadratic(), "fixed_batch", Condition(1, K0))


@pytest.mark.parametrize("warm", (False, True))
def test_the_closed_form_is_the_shipped_heavy_ball_cold_and_warmed(warm):
    """exact_loss against the shipped step's seed mean (4 standard errors); warming moves the loss by far more."""
    quad, condition, log2_lr = Quadratic(ratio=0.2, warm=warm), Condition(1, 32), -6.0     # beta = 3/4
    rendered = quadratic.render(SGD, quad, condition, condition, quad.training((condition,), condition))
    lr, beta = rendered.group["lr"] * 2 ** log2_lr, rendered.group["betas"][0]
    finals = quadratic.losses(rendered, quad, condition, condition, "lr", [log2_lr], 20000)[0]
    exact = closed_form.exact_loss(quad, condition, condition, lr, beta)
    other = closed_form.exact_loss(Quadratic(ratio=0.2, warm=not warm), condition, condition, lr, beta)
    error = finals.std(ddof=1) / np.sqrt(finals.size)
    assert abs(finals.mean() - exact) < 4 * error < abs(other - exact)


def test_the_sign_covariance_at_mean_zero_is_p16s_arcsin_series():
    """p16 (9.1): q(h) = h [1 + (4 / pi) sum_l arcsin((1 - h)^l)]."""
    for h in (0.3, 0.05):
        lags = np.arange(1, 100_000)
        series = h * (1 + 4 / np.pi * np.arcsin((1 - h) ** lags).sum())
        assert np.isclose(sign_sde.integrated_covariance(h, 0.0), series, rtol=1e-6)


def test_the_sign_sde_solver_is_the_linear_ou_closed_form_where_the_drift_is_linear():
    """At theta -> 0 (lambda huge) the drift is p16 (9.3)'s, sqrt(2 (2 - h) / pi) H~ c X: an OU process."""
    c, h, lam, force, starts = 0.4, 0.3, 1e8, 2.0, np.array([-1.0, 0.5, 1.5])
    rate = c * np.sqrt(2 * (2 - h) / np.pi) * force
    noise = c * c * sign_sde.integrated_covariance(h, 0.0) * (1 - np.exp(-2 * rate)) / (2 * rate)
    ou = starts ** 2 * np.exp(-2 * rate) + noise
    for saturated in (False, True):
        assert np.allclose(sign_sde.final_second_moment(c, h, lam, force, starts, saturated), ou, rtol=1e-2)


@pytest.mark.parametrize("saturated", (False, True))
def test_the_sign_sde_solver_relaxes_to_the_stationary_law_where_the_drift_saturates(saturated):
    """theta = 1.3 and fast relaxation: E X(1)^2 is the stationary density's, p ~ exp(int 2 b / D) / D (quadrature)."""
    c, h, lam, force, starts = 3.0, 0.3, 16.0, 4.0, np.array([-2.0, 0.0, 2.0])
    x = sign_sde.GRID
    theta = force * np.sqrt((2 - h) / lam)
    drift = -c * np.sqrt(lam) * (2 * norm.cdf(theta * x) - 1)
    diffusion = c * c * sign_sde.integrated_covariance(h, theta * x if saturated else 0 * x)
    steps = ((2 * drift / diffusion)[1:] + (2 * drift / diffusion)[:-1]) / 2 * np.diff(x)
    middle = len(x) // 2        # x = 0: the potential's maximum, integrated outward (its tails reach 1e30)
    potential = np.concatenate((-np.cumsum(steps[:middle][::-1])[::-1], [0.0], np.cumsum(steps[middle:])))
    density = np.exp(potential - np.log(diffusion) + np.log(diffusion[middle]))
    stationary = (x ** 2 * density).sum() / density.sum()
    found = sign_sde.final_second_moment(c, h, lam, force, starts, saturated)
    assert np.allclose(found, stationary, rtol=1e-2)


def test_the_sign_sde_refuses_a_step_that_is_not_sign_of_one_ema():
    with pytest.raises(ValueError, match="adam's executed step is not"):
        sign_sde.predicted_slope(ADAM, Quadratic(), "fixed_batch", Condition(1, K0), (0.9, 0.9), False)


def test_the_sign_sde_sees_b_only_through_k():
    """B cancels (p16 section 2): the B path at K0 = 512, ratio 0.1, is minus the K path at 128, ratio 0.2."""
    along_b = optim.sign_sde_slopes(steps=512, quad=Quadratic(ratio=0.1))[1]
    along_k = optim.sign_sde_slopes(steps=128, quad=Quadratic(ratio=0.2))[0]
    for key in ("drift_saturated", "drift_and_covariance_saturated"):
        assert abs(along_b[key] + along_k[key]) < 1e-9


def test_each_named_case_is_judged_on_heavy_balls_null_in_its_memory_class(band):
    nulls = {(c.name, c.kind): optim.case_null(c, band) for c in optim.named_cases()}
    fixed = optim._class_band(MemoryClass.FIXED)
    assert fixed.by_steps != band.by_steps
    assert nulls["fixed-beta lion", "fixed_batch"] is fixed and nulls["p9 sign after a slow EMA", "fixed_batch"] is band
    assert nulls["fixed-beta adam hybrid", "fixed_tokens"] is None


@pytest.mark.slow
def test_measurement_recovers_the_closed_form_sgd_exponent(band):
    limit = closed_form.exact_residuals(SGD, Quadratic(), "fixed_tokens", LARGE)
    measured = optimum.slope(SGD, Quadratic(), "fixed_tokens", LARGE)
    lo, hi = measured.ci()
    assert lo <= limit.estimate <= hi
    assert measured.predicted == limit.predicted and not measured.flagged(band(LARGE.steps))


@pytest.mark.slow
@pytest.mark.parametrize("chain, kind, quantity, mutant", [
    (SGD, "fixed_tokens", "lr", {"lr": Mono.of(batch="1/2")}),
    (SGD, "fixed_batch", "one_minus_beta1", {"one_minus_beta1": Mono.of(batch=-1, tokens=1)}),
    (ADAM, "fixed_tokens", "lr", {"lr": Mono.of(batch="1/2")}),
    (ADAM, "fixed_tokens", "eps", {"eps": Mono.of(batch="1/2")}),
])
def test_a_planted_exponent_is_flagged_and_the_unplanted_rule_is_not(band, chain, kind, quantity, mutant):
    clean = optimum.compare(chain, Quadratic(), kind, K0, band, quantity)
    planted = optimum.compare(chain, Quadratic(), kind, K0, band, quantity, mutant=mutant)
    assert clean.verdict == "consistent", clean.large
    assert planted.verdict == "mismatch" and planted.trend == "persistent"
    offset = float(quadratic.path_exponent(mutant[quantity], kind))
    lo, hi = planted.large.ci()
    assert lo - band(LARGE.steps) <= -offset <= hi + band(LARGE.steps)


@pytest.mark.slow
def test_adam_and_sign_after_a_slow_ema_match_their_schedules(band):
    adam = optimum.slope(ADAM, Quadratic(), "fixed_batch", LARGE)
    sign = optimum.slope(Chain(Elementwise(damped=False, memory_class="slow")), Quadratic(), "fixed_batch", LARGE)
    assert (adam.predicted, sign.predicted) == (-0.5, -1)        # lr ~ (B / D)^(1/2), and lr ~ K^-1 at fixed B
    assert not adam.flagged(band(LARGE.steps)) and not sign.flagged(band(LARGE.steps))


def test_an_undetermined_rule_is_recorded_with_its_reason():
    muon = optimum.compare(MUON, Quadratic(), "fixed_tokens", K0, PLUMBING_BAND)
    assert muon.verdict == "undetermined"
    assert "fixed-beta stationary response and integrated covariance are underived" in muon.large.reason


@pytest.mark.slow
def test_the_stated_displacement_moves_the_exponent_as_heavy_balls_exact_optimum(band):
    """Fuzzer A5: "force" and "offset" share the mean gradient; the offset's displacement D^-1/2 moves the engine's
    exponent by its path exponent, and both sit within the band of heavy ball's exact optima."""
    force, offset = (closed_form.exact_residuals(SGD, Quadratic(scaling=s), "fixed_batch", LARGE)
                     for s in ("force", "offset"))
    shift = quadratic.path_exponent(Quadratic(scaling="offset").offset_scaling, "fixed_batch")
    assert shift != 0 and offset.predicted == force.predicted + shift
    assert abs(force.exact) <= band(LARGE.steps) and abs(offset.exact) <= band(LARGE.steps)
    clock = closed_form.exact_residuals(SGD, Quadratic(scaling="offset"), "fixed_batch", LARGE,
                                        quantity="one_minus_beta1")
    assert abs(clock.exact) <= band(LARGE.steps)        # the clock does not read the displacement


def test_a_fixed_force_is_refused_under_both_readings_of_mean_noise_ratio():
    """At a fixed A (A / (sigma / sqrt D) from 4.5 to 9.1) there is no iso-horizon family (finding A3): heavy ball's exact
    exponent drifts between the readings' -2 and -3/2 (results/fuzz/optim/cases.json probes), and both readings refuse."""
    case = next(c for c in optim.named_cases() if c.name.startswith("input reading"))
    base = Condition(1, case.steps)
    for relative in (False, True):
        assert quadratic.engine_exponent(case.chain, case.quad, case.kind, base, base_relative=relative) == (
            None, NO_ISO_HORIZON_FAMILY)


def test_stacked_seeds_equal_members_for_every_entrywise_chain():
    entrywise = [c for c in chains.sweep(2, 150).chains if c.transform.executable and c.transform.entrywise]
    assert {c.transform.name for c in entrywise} >= {"sgd", "adam", "lion"}
    for chain in entrywise:
        assert quadratic.stacked_matches_members(chain, Quadratic()), chains.describe(chain)


@pytest.mark.slow
def test_named_cases_run_end_to_end(band):
    rows = {row["case"] + " " + row["path"]: row
            for row in (optim.run_case(c, optim.case_null(c, band)) for c in optim.named_cases())}
    assert rows["p9 sign after a slow EMA fixed_batch"]["engine_verdict"] == "consistent"
    assert rows["p11 one step, sgd (d=1) fixed_steps"]["claim_verdict"] == "consistent"
    # finding A3 of docs/research/fuzz_report.md: one step at a fixed force has no iso-horizon family, so the engine refuses
    assert rows["p11 one step, sgd (d=1) fixed_steps"]["engine"] is None
    assert rows["p11 one step, sgd (d=1) fixed_steps"]["engine_reason"] == NO_ISO_HORIZON_FAMILY
    # fixed Lion is derived: alpha = 0, p16's rule at gamma = 0, judged on fixed-memory heavy ball's null
    for kind in ("fixed_tokens", "fixed_batch"):
        row = rows[f"fixed-beta lion {kind}"]
        assert row["engine"] == str(quadratic.path_exponent(P16_LR(0), kind)) and row["engine_verdict"] == "consistent"
    assert rows["fixed-beta adam hybrid fixed_tokens"]["engine_verdict"] is None      # no heavy-ball null


@pytest.mark.slow
def test_an_ema_clock_between_fixed_and_slow_follows_the_engines_alpha():
    """The engine's rule at the readout's alpha (`sde._squared_weight_ratio`, docs/research/optimizer_calculus.md),
    judged on heavy ball's closed-form null at the declared clock: the measured exponent is the engine's, its rivals'
    (the engine's fixed and slow rules; the sign rule for Adam) are rejected, and sign meets p16's claim."""
    band, _ = optim.grade_null()
    for case in optim.grade_cases():
        row = optim.run_case(case, band)
        assert row["engine_verdict"] == "consistent", row
        assert case.claimed is None or row["claim_verdict"] == "consistent", row
        assert row["rival_verdicts"] and set(row["rival_verdicts"]) == {"mismatch"}, row


@pytest.mark.slow
def test_the_sd_inflation_is_the_one_calibration_selects(band):
    assert calibration.select_inflation(SGD, band, 12) == optimum.SD_INFLATION


@pytest.mark.slow
def test_held_out_false_positive_rate_and_coverage(band):
    rates = calibration.held_out_rates(SGD, band, repeats=3)
    assert rates["judged"] == len(rates["rows"]), rates["not_judged"]
    assert binomtest(rates["false_positives"], rates["judged"], optimum.LEVEL, alternative="greater").pvalue > 0.01
    coverage = 1 - optimum.LEVEL
    assert binomtest(rates["covered"], rates["slopes"], coverage, alternative="less").pvalue > 0.01


def test_fuzz_accounts_for_every_attempt_and_records_are_well_formed():
    """Plumbing at 4 steps, 4 seeds and a wide band: not a calibrated gate, so no verdict is asserted. Seed 3 is chosen
    to yield a judged row, so the Holm path runs."""
    attempts = 6
    record = optim.fuzz(3, attempts, SMALL_BAND, steps=SMALL_STEPS, seeds=4, kinds=("fixed_tokens",))
    constructed = chains.sweep(3, attempts)
    refused_at_construction = sum(constructed.rejections.values())
    assert record["attempts"] == attempts and record["chains"] == attempts - refused_at_construction
    specs = [json.dumps(row["spec"]) for row in record["rows"]]
    after_construction = {json.dumps(chains.describe(c)) for c in constructed.chains}
    accounted = set(specs) | {json.dumps(c["spec"]) for c in record["crashed"]}
    assert set(specs) <= after_construction
    # a lower bound: a chain refused on one path and measured on another counts twice
    assert len(accounted) + sum(record["refused"].values()) - refused_at_construction >= record["chains"]
    verdicts = {"mismatch", "consistent", "undetermined", "no interior optimum", "unresolved"}
    assert record["rows"] and all(row["verdict"] in verdicts for row in record["rows"])
    judged = [row for row in record["rows"] if row["verdict"] in ("mismatch", "consistent")]
    assert judged and record["judged"] == len(judged) and all(row["p"] is not None for row in judged)
    assert all(row["p"] is None for row in record["rows"] if row not in judged)
    assert all(row["family_verdict"] in ("mismatch", "consistent") for row in judged)
    assert not [c for c in record["crashed"] if not c["error"]]
    json.dumps(record)


def test_the_cli_writes_json(tmp_path, monkeypatch):
    monkeypatch.setattr(optim, "_band", lambda: SMALL_BAND)
    optim.main(["fuzz", "--seed", "0", "--attempts", "2", "--out", str(tmp_path)])
    assert json.loads((tmp_path / "fuzz_0.json").read_text())["attempts"] == 2


def test_the_pro_answer_records_are_the_named_cases_claims_and_their_engine_verdicts():
    """`tests/references.py` holds the claims; the named cases carry the same exponents, the engine agrees with p9 and
    disagrees with p11 exactly where `KNOWN_DISAGREEMENTS` records it (finding A3)."""
    from tests.references import KNOWN_DISAGREEMENTS, PRO_ANSWER_CLAIMS
    cases = {case.name: case for case in optim.named_cases()}

    def engine(case):
        return quadratic.engine_exponent(case.chain, case.quad, case.kind, Condition(1, case.steps),
                                         factors=case.factors)[0]

    p9 = cases["p9 sign after a slow EMA"]
    claim = PRO_ANSWER_CLAIMS["P9_SIGN_SLOW_EMA"]["lr_along_steps"].get("tokens")
    assert p9.claimed == claim and engine(p9) == claim
    assert ("P11_ONE_STEP_LR", "batch") in KNOWN_DISAGREEMENTS
    for update, exponent in PRO_ANSWER_CLAIMS["P11_ONE_STEP_LR"].items():
        (case,) = [c for name, c in cases.items() if name.startswith(f"p11 one step, {update} ")]
        assert case.claimed == exponent.get("batch") and engine(case) is None


@pytest.mark.parametrize("warm", [False, True])
def test_exact_loss_holds_at_the_stability_boundary_over_long_memory(warm):
    """At lr = 2 (1 + beta), beta = 1 - 8 / K, the step matrix's two eigenvalues nearly coincide near -1, where repeated
    squaring amplifies rounding: `exact_loss` is the mean recursion evaluated at 80 digits (the noise at batch 1e20 is
    below 1e-9 of this loss)."""
    import mpmath
    quad, condition = Quadratic(n=1, ratio=1, scaling="fixed", warm=warm), Condition(batch=10**20, steps=10**5)
    beta = 1 - 8 / condition.steps
    lr = 2 * (1 + beta)
    with mpmath.workdps(80):
        h, b, step = (mpmath.mpf(float(quad.curvature(1.0).flatten()[0])), mpmath.mpf(beta), mpmath.mpf(lr))
        warm = b ** quadratic.warm_steps(quad, (beta,))
        mean = mpmath.matrix([[1 - step * h, -step * b], [h, b]]) ** condition.steps * mpmath.matrix(
            [1, h * (1 - warm) / (1 - b)])
        expected = float(mean[0] ** 2)
    assert closed_form.exact_loss(quad, condition, condition, lr, beta) == pytest.approx(expected, rel=1e-5)
