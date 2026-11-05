"""The beta-clock check (experiments/fuzz/clocks.py): the paper's momentum rule as rendered, and the comparison's
plumbing."""
import math
from fractions import Fraction

import pytest
import torch

from experiments.fuzz import clocks, closed_form, quadratic
from experiments.fuzz.optimum import Slope
from experiments.fuzz.quadratic import Condition, Quadratic
from tensor_engine import SGD, Chain, Mono
from tensor_engine.calculus import Elementwise
from tensor_engine.torch_optim import EngineOptimizer

pytestmark = pytest.mark.usefixtures("one_thread")


@pytest.mark.parametrize("family", clocks.FAMILIES)
@pytest.mark.parametrize("base", clocks.BASES)
@pytest.mark.parametrize("kind", clocks.KINDS)
def test_the_paper_clock_renders_the_stated_formula(family, base, kind):
    """Rendered 1 - beta under the paper's clock moves as alpha = min{1, (eps mu)^2 B / (rho sigma*)^2} (Thm main:271,
    A4 main:244) with eps the dominant term of eq. best_eps (main:309-315), evaluated numerically at each condition."""
    quad = clocks.FAMILIES[family]
    if clocks.paper_prediction(quad, kind, base)["mono"] is None:
        with pytest.raises(ValueError, match="regime changes"):
            clocks.paper_mutant(quad, kind, base)
        return
    conditions = quadratic.path(kind, base)
    training = quad.training(conditions, base)
    mutant = clocks.paper_mutant(quad, kind, base)
    rendered = [1 - quadratic.render(clocks.CHAIN, quad, c, base, training, mutant).group["betas"][i]
                for c in (base, conditions[-1]) for i in (0, 1)]
    assert rendered[0] == rendered[1] and rendered[2] == rendered[3]
    alphas = [clocks.paper_alpha(quad, c, base) for c in (base, conditions[-1])]
    assert rendered[2] / rendered[0] == pytest.approx(alphas[1] / alphas[0], rel=1e-9)


def test_the_paper_clock_keeps_alpha_constant_under_bst():
    """main:355-365: BS ~ T^(2/3) in the middle regime keeps alpha constant (the paper's fixed L)."""
    clock = clocks.paper_clock(clocks.FAMILIES["fixed"], "middle")
    assert clock.get("batch") * Fraction(2, 3) + clock.get("tokens") == 0


def test_the_comparison_reads_the_engine_exponent_from_the_derivation(monkeypatch):
    def fake(chain, quad, kind, base, quantity, **kwargs):
        rendered = quadratic.exponent_along(quadratic.render(chain, quad, base, base, quad.training(
            quadratic.path(kind, base), base), kwargs.get("mutant")), quantity, kind, kwargs.get("mutant"))[0]
        return Slope(quantity, kind, base.steps, rendered, None, None, 0.125, 0.01, 0.0, (0.0, 0.0, 0.0))

    monkeypatch.setattr(clocks, "slope", fake)
    for base, kind in ((Condition(1, 1024), "fixed_batch"), (Condition(64, 1024), "fixed_steps")):
        quad = clocks.FAMILIES["fixed"]
        engine, reason = quadratic.engine_exponent(clocks.CHAIN, quad, kind, base, clocks.QUANTITY)
        paper = quadratic.path_exponent(clocks.paper_prediction(quad, kind, base)["mono"], kind)
        rows = [clocks._measure_row(("fixed", kind, base, clock, 0.05)) for clock in ("engine", "paper")]
        rendered = quadratic.path_exponent(clocks.rendered_clock(clocks.CHAIN, quad, kind, base, clocks.QUANTITY),
                                           kind)
        assert [row["measured"] for row in rows] == [float(rendered) + 0.125, float(paper) + 0.125]
        assert all(row["paper"]["exponent"] == str(paper) and row["engine_reason"] == reason for row in rows)
        assert rows[0]["engine"] == (None if engine is None else {
            "exponent": str(engine), "residual": float(rendered) + 0.125 - float(engine),
            "p": rows[0]["engine"]["p"], "verdict": rows[0]["engine"]["verdict"]})
    assert rows[0]["engine"] is None        # B = 64..256 crosses mean = noise: the engine's clock is undetermined


def test_tied_lion_betas_execute_scg_with_the_sign_lmo():
    """Alg. 1 (main:162-174) without the Frank-Wolfe decay: m <- (1 - alpha) m + alpha g, x <- x - lr sign(m)."""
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


def test_tied_betas_refuse_two_clocks():
    hybrid = Chain(Elementwise(memory_class="hybrid"))
    quad, base = Quadratic(), Condition(1, 64)
    rule = quadratic.render(hybrid, quad, base, base, quad.training((base,), base)).rule
    with pytest.raises(ValueError, match="different clocks"):
        quadratic.rule_value(rule, "one_minus_betas")


def test_the_closed_form_beta_optimum_does_not_depend_on_the_rendering():
    """A planted exponent on 1 - beta1 moves heavy ball's exact optimal multiplier by exactly minus that exponent."""
    base, offset = Condition(1, 32), Fraction(1, 3)
    clean, planted = (closed_form.exact_residuals(SGD, Quadratic(), "fixed_batch", base, mutant=m,
                                                  quantity="one_minus_beta1")
                      for m in (None, {"one_minus_beta1": Mono.of(tokens=offset)}))
    assert planted.predicted == clean.predicted + offset
    assert planted.exact == pytest.approx(clean.exact - float(offset), abs=1e-4)
    assert math.isfinite(clean.estimate)
