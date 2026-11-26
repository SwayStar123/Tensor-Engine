"""The beta-clock check (experiments/fuzz/clocks.py): the quadratic's A1-A4 constants, the paper's momentum rule as
rendered, the gates, and the comparison's plumbing."""
import math
import multiprocessing
from fractions import Fraction

import numpy as np
import pytest
import torch

from experiments.fuzz import clocks, closed_form, quadratic
from experiments.fuzz.optimum import Slope
from experiments.fuzz.quadratic import Condition, Quadratic, variable
from tensor_engine import SGD, Chain, Mono
from tensor_engine.calculus import Elementwise
from tensor_engine.sde import NO_ISO_HORIZON_FAMILY
from tensor_engine.torch_optim import EngineOptimizer
from tests import bands

pytestmark = pytest.mark.usefixtures("one_thread")

QUADRATICS = (*clocks.FAMILIES.values(), Quadratic(scaling="offset"))


@pytest.mark.parametrize("quad", (*QUADRATICS, *clocks.CALIBRATION, Quadratic(law="skewed")), ids=repr)
@pytest.mark.parametrize("tokens_ratio", (1.0, 4.0))
def test_the_quadratic_meets_the_stated_constants(quad, tokens_ratio):
    """A1 ||H d||_1 <= L ||d||_inf, A3 ||grad f||_1 >= mu f on the ball ||x||_inf <= ||x0||_inf (A3 is global in the
    paper; mu here only holds on that ball), A2 ||x||_1 <= rho ||x||_2, and A4 E||xi||_2^2 = sigma*^2 / B, the last by
    Monte Carlo within the band of its own sample."""
    c = clocks.constants(quad, tokens_ratio)
    h = quad.curvature(tokens_ratio).expand(quad.shape).flatten()
    radius = float(quad.offset(tokens_ratio).abs().max())
    generator = torch.Generator().manual_seed(0)
    x = (2 * torch.rand((4096, h.numel()), generator=generator, dtype=torch.float64) - 1) * radius
    x = torch.cat([x, quad.offset(tokens_ratio).flatten()[None], radius * torch.sign(x[:64])])
    assert ((h * x).abs().sum(1) >= c.mu * (h * x ** 2).sum(1) / 2 * (1 - 1e-12)).all()
    d = torch.randn((4096, h.numel()), generator=generator, dtype=torch.float64)
    assert ((h * d).abs().sum(1) <= c.L * d.abs().max(1).values * (1 + 1e-12)).all()
    assert (d.abs().sum(1) <= c.rho * d.norm(dim=1) * (1 + 1e-12)).all()
    for batch in (1, 4):
        squares = quad.noise(generator, 20000, batch).flatten(1).square().sum(1)
        error = bands.mean(squares.numpy(), tests=2)
        assert float(squares.mean()) == pytest.approx(c.sigma_star ** 2 / batch, abs=error)


def stated_alpha(quad: Quadratic, condition: Condition, base: Condition, form: str) -> float:
    """alpha as the TeX states it (O-form main:271, 304-309; full main:1463, 1600-1605 at c = clocks.C), with
    sigma = sigma* / sqrt(B) (A4, main:242)."""
    ratio = condition.tokens / base.tokens
    h = quad.curvature(ratio).expand(quad.shape)
    lip, mu = float(h.sum()), 2 / float(quad.offset(ratio).abs().max())
    rho = star = math.sqrt(h.numel())
    b, t, c = condition.batch, condition.tokens, clocks.C
    sigma = star / math.sqrt(b)
    if form == "O":
        eps = max(lip * b / (mu ** 2 * t), (lip * rho ** 2 * star ** 2 / (mu ** 4 * t)) ** (1 / 3),
                  rho * star / (mu * (t ** 2 * b) ** (1 / 6)))
        return min(1.0, (eps * mu) ** 2 / (rho * sigma) ** 2)
    eps = max(128 * lip * b * math.exp(3 * c) / (mu ** 2 * t),
              (128 * lip * math.exp(6 * c) * (32 * rho * star) ** 2 / (mu ** 4 * t)) ** (1 / 3),
              32 * math.exp(1.5 * c) * rho * star / (mu * (t ** 2 * b) ** (1 / 6)))
    return min(1.0, (eps * mu) ** 2 / ((32 * rho * sigma) ** 2 * math.exp(3 * c)))


@pytest.mark.parametrize("quad", QUADRATICS, ids=repr)
@pytest.mark.parametrize("base", clocks.BASES)
@pytest.mark.parametrize("kind", clocks.KINDS)
def test_the_paper_clock_renders_the_stated_formula(quad, base, kind):
    """Rendered 1 - beta under the paper's clock moves as the TeX's alpha under both constant forms, both betas tied;
    where the forms disagree along the path there is no paper clock."""
    conditions = quadratic.path(kind, base)
    stated = {f: [stated_alpha(quad, c, base, f) for c in conditions] for f in clocks.FORMS}
    for f, alphas in stated.items():
        assert clocks.paper_prediction(quad, kind, base, form=f)["alpha"] == pytest.approx(alphas, rel=1e-12)
    x = np.log2([getattr(c, variable(kind)) for c in conditions])
    slopes = {f: np.polyfit(x, np.log2(a), 1)[0] for f, a in stated.items()}
    linear = all(np.allclose(np.log2(a), np.polyval(np.polyfit(x, np.log2(a), 1), x), atol=1e-9)
                 for a in stated.values())
    if not linear or not math.isclose(*slopes.values(), abs_tol=1e-9):
        with pytest.raises(ValueError, match="no paper clock"):
            clocks.paper_mutant(quad, kind, base)
        return
    training = quad.training(conditions, base)
    mutant = clocks.paper_mutant(quad, kind, base)
    rendered = [quadratic.render(clocks.CHAIN, quad, c, base, training, mutant).group["betas"] for c in conditions]
    assert all(b1 == b2 for b1, b2 in rendered)
    for alphas in stated.values():
        assert [(1 - b[0]) / (1 - rendered[0][0]) for b in rendered] == pytest.approx(
            [a / alphas[0] for a in alphas], rel=1e-9)


def test_the_paper_clock_keeps_alpha_constant_under_bst():
    """main:355-365: BS ~ T^(2/3) in the middle regime keeps alpha constant (the paper's fixed L)."""
    clock = clocks.paper_clock(clocks.FAMILIES["fixed"], "middle")
    assert clock.get("batch") * Fraction(2, 3) + clock.get("tokens") == 0


def _physics(truth: float):
    """A stand-in `slope` whose optimal absolute 1 - beta follows D^truth along the path: the optimal multiplier is
    read off the betas the group is actually rendered with at each condition."""
    def fake(chain, quad, kind, base, quantity, *, seeds, mutant=None, seed=0):
        conditions = quadratic.path(kind, base)
        training = quad.training(conditions, base)
        rendered = [1 - quadratic.render(chain, quad, c, base, training, mutant).group["betas"][0] for c in conditions]
        x = np.log2([getattr(c, variable(kind)) for c in conditions])
        optima = truth * x - np.log2(rendered) + 1.0
        predicted, reason = quadratic.exponent_along(quadratic.render(chain, quad, base, base, training, mutant),
                                                     quantity, kind, mutant)
        return Slope(quantity, kind, base.steps, predicted, reason, None, float(np.polyfit(x, optima, 1)[0]), 0.01,
                     0.0, tuple(optima))

    return fake


@pytest.mark.parametrize("family, kind, base", [("force", "fixed_batch", Condition(1, 1024)),
                                                ("fixed", "fixed_steps", Condition(64, 1024))])
def test_the_measured_exponent_is_the_absolute_optimum_s_under_either_clock(monkeypatch, family, kind, base):
    """Under either rendering the row reports the optimal absolute value's exponent, judged against the derivation's
    exponent (or its Undetermined reason) and the paper's; a gated row carries the gate and no verdict."""
    quad, key = clocks.FAMILIES[family], clocks._key(base)
    engine, why = quadratic.engine_exponent(clocks.CHAIN, quad, kind, base, clocks.QUANTITY)
    paper = clocks.paper_rule(quad, kind, base)[0]
    truth = 0.3
    monkeypatch.setattr(clocks, "slope", _physics(truth))
    clock_set = ("engine", "paper") if paper is not None else ("engine",)
    for clock in clock_set:
        row = clocks._measure_row((family, kind, key, clock, 0.05, None, None, None))
        assert row["measured"] == pytest.approx(truth, abs=1e-9)
        if engine is None:
            assert row["engine"] == {"exponent": None, "verdict": f"undetermined ({why})"}
        else:
            assert row["engine"]["exponent"] == str(engine)
            assert row["engine"]["residual"] == pytest.approx(truth - float(engine), abs=1e-9)
            assert row["engine"]["verdict"] == "mismatch"
        gated = clocks._measure_row((family, kind, key, clock, 0.05, "not calibrated: test", None, None))
        assert gated["measured"] == row["measured"] and gated["gate"] == "not calibrated: test"
        assert all(gated[p]["verdict"] in ("not calibrated: test", row[p]["verdict"]) and "p" not in gated[p]
                   for p in ("engine", "paper"))
    monkeypatch.setattr(clocks, "slope", _physics(float(engine if engine is not None else
                                                        quadratic.path_exponent(paper, kind))))
    judged = "engine" if engine is not None else "paper"
    assert clocks._measure_row((family, kind, key, "engine", 0.05, None, None, None))[judged]["verdict"] == "consistent"
    weak = clocks._measure_row((family, kind, key, "engine", 0.05, None, "weak", "hb"))
    assert weak[judged]["verdict"] == "not rejected (weak; hb)"


def _rate(k, n):
    return {"k": k, "n": n, "cp": clocks.clopper_pearson(k, n)}


def test_a_base_issues_verdicts_only_where_its_null_passes():
    assert clocks.gate(_rate(0, 60), _rate(60, 60)) is None
    assert "false positives" in clocks.gate(_rate(30, 40), _rate(30, 40))
    assert "false positives" in clocks.gate(_rate(0, 20), _rate(20, 20))       # too few runs: CP upper 0.17
    assert "coverage" in clocks.gate(_rate(0, 60), _rate(10, 40))
    assert clocks.gate({"k": 0, "n": 0, "cp": None}, {"k": 0, "n": 0, "cp": None}) == "no judged null runs"


def test_consistency_needs_power_at_every_planted_offset():
    assert clocks.power_gate({"power": [{"offset": o, **_rate(20, 20)} for o in clocks.OFFSETS]}) is None
    assert "-1/4" in clocks.power_gate({"power": [{"offset": "-1/4", **_rate(10, 20)}, {"offset": "1/3",
                                                                                         **_rate(20, 20)}]})
    assert clocks.power_gate({"power": []}) == "power not measured at this base"


def test_a_row_is_gated_by_its_base_its_null_case_and_lion_s_spread():
    spread = {f"{f}/{k}": {"ratio": 1.0} for f, k in clocks.distinct_cases()}
    spread["fixed/fixed_steps"] = {"ratio": 2.0}
    entry = {"gate": None, "null_cases": ["force/fixed_batch", "fixed/fixed_steps"], "lion_spread": spread}
    calibration = {"inflation": 1.55, "bases": {"B=1,K=1024": entry, "B=64,K=1024": {**entry, "gate": "failed"}}}
    assert clocks.row_gate(calibration, None, "force", "fixed_batch", "B=1,K=1024") is None
    assert clocks.row_gate(calibration, None, "force", "fixed_batch", "B=64,K=1024") == "not calibrated: failed"
    assert "no heavy-ball null case" in clocks.row_gate(calibration, None, "force", "fixed_tokens", "B=1,K=1024")
    assert clocks.row_gate(calibration, None, "fixed", "fixed_steps", "B=1,K=1024").startswith("withheld")
    assert clocks.row_gate(calibration, {"ratio": 1.0}, "force", "fixed_tokens", "B=1,K=1024") is None
    assert clocks.row_gate(calibration, {"ratio": 2.0}, "force", "fixed_batch", "B=1,K=1024").startswith("withheld")


def test_a_row_with_a_measured_lion_bias_is_judged_against_its_base_s_lion_band():
    """Lion's band where the row's bias is measured (power then claimed only up to heavy ball's band); heavy ball's,
    qualified, where it is not."""
    power = [{"offset": o, **_rate(20, 20)} for o in clocks.OFFSETS]
    entry = {"gate": None, "band": 0.05, "power": power, "null_cases": ["force/fixed_batch"],
             "lion_spread": {"force/fixed_batch": {"ratio": 1.0}}}
    calibration = {"inflation": 1.55, "bases": {"a": entry}}
    measured = {"rows": {"force/fixed_steps/a": {"ratio": 1.0}}, "bands": {"a": 0.04}}
    assert clocks._judging(calibration, measured, "force", "fixed_steps", "a") == (0.04, None, None, None)
    assert clocks._judging(calibration, measured, "force", "fixed_batch", "a") == (0.05, None, None,
                                                                                  clocks.HEAVY_BALL_ONLY)
    wide = clocks._judging(calibration, {**measured, "bands": {"a": 0.08}}, "force", "fixed_steps", "a")
    assert wide[0] == 0.08 and "up to heavy ball's band" in wide[2]


def test_the_lion_band_is_the_largest_upper_bound_of_the_bias():
    z = float(clocks.norm.ppf(1 - clocks.LEVEL))
    entries = [{"bias": -0.03, "window_shift": 0.01, "bias_sd": 0.01}, {"bias": 0.02, "window_shift": 0.0,
                                                                      "bias_sd": 0.02}]
    assert clocks.lion_band(entries) == pytest.approx(max(0.04 + z * 0.01, 0.02 + z * 0.02))


def test_the_brute_force_finds_a_planted_optimum_and_refuses_an_edge():
    """A log loss quadratic in the log2 multiplier around 0.37 with multiplicative seed noise: recovered from a centre
    0.9 away (re-centred), its bootstrap sd below 0.02; a loss falling without bound raises."""
    rng = np.random.default_rng(0)

    def measure(grid):
        return np.exp(2 * (np.asarray(grid)[:, None] - 0.37) ** 2) * (1 + 0.05 * rng.standard_normal((len(grid), 512)))

    found = clocks.brute(measure, 0.37 + 0.9)
    assert found["log2_c"] == pytest.approx(0.37, abs=0.02) and found["wide"] == pytest.approx(0.37, abs=0.02)
    assert 0 < np.nanstd(found["draws"]) < 0.02
    with pytest.raises(ValueError, match="edge"):
        clocks.brute(lambda grid: np.exp(-np.asarray(grid))[:, None] * np.ones((1, 8)), 0.0)


def test_holm_tags_every_judged_verdict(monkeypatch):
    """`measure` with a stand-in physics far from every prediction: each judged verdict carries Holm's call, and a
    mismatch this large survives it."""
    monkeypatch.setattr(clocks, "slope", _physics(3.0))
    monkeypatch.setattr(clocks, "_pool", lambda function, jobs: [function(j) for j in jobs])
    monkeypatch.setattr(clocks, "BST_BASES", ())
    power = [{"offset": o, **_rate(20, 20)} for o in clocks.OFFSETS]
    spread = {f"{f}/{k}": {"ratio": 1.0} for f, k in clocks.distinct_cases()}
    entry = {"gate": None, "band": 0.05, "power": power, "null_cases": list(spread), "lion_spread": spread}
    calibration = {"inflation": 1.55, "bases": {k: entry for k in clocks.CONDITIONS}}
    found = clocks.measure(calibration, {"rows": {}, "bands": {}})
    judged = [r[p] for r in found["rows"] for p in ("engine", "paper") if "p" in r[p]]
    mismatches = [v for v in judged if v["verdict"].startswith("mismatch")]
    assert mismatches and all(v["holm"] for v in mismatches)
    assert all("holm" not in r[p] for r in found["rows"] for p in ("engine", "paper") if "p" not in r[p])


def test_rows_where_the_two_clocks_agree_are_marked_inseparable(monkeypatch):
    """Along B at fixed K in the force family both clocks predict 0: one measurement credits both and separates
    neither."""
    quad, base = clocks.FAMILIES["force"], clocks.BASES[0]
    engine = quadratic.engine_exponent(clocks.CHAIN, quad, "fixed_steps", base, clocks.QUANTITY)[0]
    paper = quadratic.path_exponent(clocks.paper_rule(quad, "fixed_steps", base)[0], "fixed_steps")
    assert engine == paper == 0
    monkeypatch.setattr(clocks, "slope", _physics(0.0))
    row = clocks._measure_row(("force", "fixed_steps", clocks._key(base), "engine", 0.05, None, None, None))
    assert row["separable"] is False and row["engine"]["verdict"] == row["paper"]["verdict"] == "consistent"


def test_the_band_is_the_widest_bias_per_base_over_interior_cases():
    rows = [{"base": "a", "estimate": 1.1, "exact": 1.0}, {"base": "a", "estimate": -0.3, "exact": 0.0},
            {"base": "a", "error": "edge"}, {"base": "b", "estimate": 2.0, "exact": 2.05}]
    assert clocks.widest(rows, ["a", "b"]) == pytest.approx({"a": 0.3, "b": 0.05})


def test_tied_lion_betas_execute_scg_with_the_sign_lmo():
    """Alg. 1 (main:162-174) without the Frank-Wolfe decay and with m0 = 0: m <- (1 - alpha) m + alpha g,
    x <- x - lr sign(m)."""
    quad, base = Quadratic(), Condition(1, 64)
    group = quadratic.render(clocks.CHAIN, quad, base, base, quad.training((base,), base)).group
    group = quadratic._scaled({**group, "lr": 0.01}, clocks.QUANTITY, 3.0)
    alpha = 1 - group["betas"][0]
    generator = torch.Generator().manual_seed(0)
    x = torch.randn(quad.shape, generator=generator, dtype=torch.float64)
    p = x.clone().requires_grad_(True)
    optimizer = EngineOptimizer([{**group, "params": [p], **quadratic.layout(True, quad, 1)}])
    m = torch.zeros_like(x)
    for _ in range(5):
        g = torch.randn(quad.shape, generator=generator, dtype=torch.float64)
        p.grad = g.clone()
        optimizer.step()
        m = (1 - alpha) * m + alpha * g
        x = x - 0.01 * torch.sign(m)
    assert torch.equal(p.detach(), x)


def test_tied_betas_read_one_rule_and_refuse_two_clocks():
    quad, base = Quadratic(), Condition(1, 64)
    rule = quadratic.render(clocks.CHAIN, quad, base, base, quad.training((base,), base)).rule
    assert quadratic.rule_value(rule, "one_minus_betas") == rule.one_minus_beta1 == rule.one_minus_beta2
    hybrid = Chain(Elementwise(memory_class="hybrid"))
    rule = quadratic.render(hybrid, quad, base, base, quad.training((base,), base)).rule
    with pytest.raises(ValueError, match="different clocks"):
        quadratic.rule_value(rule, "one_minus_betas")


def test_the_closed_form_beta_optimum_does_not_depend_on_the_rendering():
    """A planted exponent on 1 - beta1 moves heavy ball's exact optimal multiplier by exactly minus that exponent, and
    the estimator's infinite-seed limit sits within half the planted offset of the exact slope (it resolves it)."""
    base, offset = Condition(1, 32), Fraction(1, 3)
    clean, planted = (closed_form.exact_residuals(SGD, Quadratic(), "fixed_batch", base, mutant=m,
                                                  quantity="one_minus_beta1")
                      for m in (None, {"one_minus_beta1": Mono.of(tokens=offset)}))
    assert planted.predicted == clean.predicted + offset
    assert planted.exact == pytest.approx(clean.exact - float(offset), abs=1e-4)
    assert all(abs(e.estimate - e.exact) < float(offset) / 2 for e in (clean, planted))


@pytest.mark.slow
@pytest.mark.skipif(multiprocessing.get_start_method() != "fork",
                    reason="the pool's workers must inherit the reduced constants, which spawn does not give them")
def test_a_reduced_measurement_calibrates_its_own_null_then_reads_the_clocks(monkeypatch):
    """The measurement at one base, 64 seeds, 8 null repeats, 6 power repeats, the offsets +-1/3 and a 512-seed brute
    force: every case is a heavy-ball null case and the null passes its gates at this operating point (no false
    positive, coverage and power shown), every row's Lion bias is measured with a brute-force sd far inside its band,
    and the force family's K-path exponent is consistent with the engine's while the engine refuses the fixed family."""
    base = clocks.BASES[0]
    for name, value in {"SEEDS": 64, "REPEATS": 8, "POWER_REPEATS": 6, "BASES": (base,), "POWER_BASES": (base,),
                        "BST_BASES": (base,), "CONDITIONS": {clocks._key(base): base}, "OFFSETS": ("-1/3", "1/3"),
                        "BRUTE_SEEDS": 512}.items():
        monkeypatch.setattr(clocks, name, value)
    calibration = clocks.calibrate()
    entry = calibration["bases"][clocks._key(base)]
    assert entry["gate"] is None and clocks.power_gate(entry) is None
    assert entry["null_cases"] == [f"{f}/{k}" for f, k in clocks.distinct_cases()]
    assert entry["false_positives"]["k"] == 0 and entry["false_positives"]["n"] == len(clocks.distinct_cases()) * 8
    measured_bias = clocks.bias(calibration)
    band = measured_bias["bands"][clocks._key(base)]
    assert all("error" not in e and e["brute_sd"] < band / 4 for e in measured_bias["rows"].values())
    rows = {(r["family"], r["path"], r["rendered"]): r for r in clocks.measure(calibration, measured_bias)["rows"]}
    assert rows["force", "fixed_batch", "engine"]["band"] == band
    assert rows["force", "fixed_batch", "engine"]["engine"]["verdict"] == "consistent"
    for kind in ("fixed_batch", "fixed_steps"):
        assert rows["fixed", kind, "engine"]["engine"]["verdict"] == f"undetermined ({NO_ISO_HORIZON_FAMILY})"


def test_a_path_at_fixed_tokens_is_one_case_across_families():
    """Along fixed D every family visits its base problem, so the fixed family's fixed-D path repeats the force
    family's (one case); along K or B they differ."""
    force, fixed = clocks.FAMILIES["force"], clocks.FAMILIES["fixed"]
    for kind in clocks.KINDS:
        same = all(torch.equal(force.curvature(c.tokens / 1024), fixed.curvature(c.tokens / 1024))
                   for c in quadratic.path(kind, Condition(1, 1024)))
        assert (("fixed", kind) in clocks.distinct_cases()) != same and ("force", kind) in clocks.distinct_cases()


def test_a_ray_path_moves_batch_and_steps_by_its_powers():
    """BST's ray: B x f^2, K x f, read along tokens: B / D moves as T^(-1/3) and B^(1/2) K^(-1/2) as T^(1/6); the
    named paths are rays with the variable they always had."""
    assert quadratic.path(clocks.BST, Condition(1, 1024)) == (Condition(1, 1024), Condition(4, 2048),
                                                              Condition(16, 4096))
    assert variable(clocks.BST) == "tokens" and variable("fixed_tokens") == "batch"
    assert quadratic.path_exponent(Mono.of(batch=1, tokens=-1), clocks.BST) == Fraction(-1, 3)
    assert quadratic.path_exponent(Mono.of(batch=1, tokens="-1/2"), clocks.BST) == Fraction(1, 6)
    assert quadratic.path("fixed_tokens", Condition(4, 64)) == (Condition(4, 64), Condition(8, 32), Condition(16, 16))
    with pytest.raises(ValueError, match="unknown path"):
        quadratic.path("ray:1", Condition(1, 1))
    for kind in ("ray:0:0", "ray:1:-1"):
        with pytest.raises(ValueError, match="p \\+ q = 0"):
            quadratic.ray(kind)
    with pytest.raises(ValueError, match="not divisible"):
        quadratic.path("fixed_tokens", Condition(1, 6))


@pytest.mark.parametrize("kind", (*clocks.KINDS, clocks.BST))
def test_a_planted_offset_moves_the_path_exponent_by_itself(kind):
    for offset in clocks.OFFSETS:
        mono = clocks.offset_mutant(kind, offset, clocks.QUANTITY)[clocks.QUANTITY]
        assert quadratic.path_exponent(mono, kind) == Fraction(offset)


@pytest.mark.parametrize("truth, verdict", [(0.2, "mismatch (every constant form rejected)"),
                                            (-1.0, "undetermined"), (-2 / 3, "undetermined")])
def test_a_constant_sensitive_paper_row_is_a_mismatch_only_where_every_form_is_rejected(monkeypatch, truth, verdict):
    """Force family along K at B = 1: the O-form gives -2/3 and the full form -1; a measurement far from both rejects
    the paper's rule (p the larger of the forms'), one at either form leaves it undetermined."""
    quad, base, kind = clocks.FAMILIES["force"], clocks.BASES[0], "fixed_batch"
    forms = {f: quadratic.path_exponent(clocks.paper_prediction(quad, kind, base, form=f)["mono"], kind)
             for f in clocks.FORMS}
    assert forms == {"O": Fraction(-2, 3), "full": -1} and clocks.paper_rule(quad, kind, base)[0] is None
    monkeypatch.setattr(clocks, "slope", _physics(truth))
    row = clocks._measure_row(("force", kind, clocks._key(base), "engine", 0.05, None, None, None))["paper"]
    assert row["verdict"].startswith(verdict)
    assert ("p" in row) == verdict.startswith("mismatch")
    if "p" in row:
        assert row["forms"]["O"]["residual"] == pytest.approx(truth + 2 / 3, abs=1e-9)
