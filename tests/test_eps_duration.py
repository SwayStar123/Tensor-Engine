"""experiments/eps_duration: the gauge control, the renderer and the family it relies on, and its detector."""
import math

import numpy as np

from experiments import eps_duration as E
from tests import references as ref

GRID = np.arange(-2.0, 4.01, 0.5)


def test_gauge_control_is_bitwise():
    a = E.run(1, 1, 0, trajectory=True)
    b = E.run(1, 1, 0, loss_scale=4.0, eps_scale=4.0, trajectory=True)
    assert float((a["path"] - b["path"]).abs().max()) == 0.0


def test_eps_star_moves_by_the_gauge_and_the_planted_factor():
    """loss x4 moves eps* by log2 4; a planted PAPER_EPS factor moves it by PAPER_EPS's tokens exponent per doubling."""
    star = lambda c: E.eps_star(c[next(iter(c))]["loss"])[0]
    one = E.STREAMS[:1]
    base = star(E.curves([(1, 1)], (0,), 1, streams=one))
    assert abs(star(E.curves([(1, 1)], (0,), 1, streams=one, loss_scale=4.0)) - base - math.log2(4)) < 1e-9
    plain = star(E.curves([(1, 4)], (0,), 1, streams=one))
    planted = star(E.curves([(1, 4)], (0,), 1, streams=one, loss_scale=E.PAPER_EPS.value({"tokens": 4})))
    assert abs((planted - plain) / math.log2(4) - float(E.PAPER_EPS.get("tokens"))) < 1e-9


def test_rendered_groups_follow_the_schedule_and_share_the_paper_lr_and_betas():
    for key in ("lr", "one_minus_beta1", "one_minus_beta2", "steps"):
        assert getattr(E.SCHEDULE, key) == ref.COMPLETE_D_P_SCHEDULE[key], key
    for rb in (1, 2, 4):
        for rd in (1, 4, 16):
            model, ratios = E._model(rb, rd, 0)
            (group,) = E.param_groups(model, E.LR0, E.EPS0, optimizer=E.ADAM, base_betas=E.BETAS)
            assert math.isclose(group["eps"], E.EPS0 * E.SCHEDULE.eps.value(ratios), rel_tol=1e-12)
            assert math.isclose(group["lr"], E.LR0 * E.SCHEDULE.lr.value(ratios), rel_tol=1e-12)


def test_family_realises_weak():
    for rd in (1, 4, 16, 64):
        ratios = {"batch": 1, "tokens": rd}
        c, noise = E._family(ratios, fixed=False)
        mean = E.WEAK.mean_gradient.value(ratios) / E.WEAK.displacement.value(ratios)
        assert math.isclose(c ** 2, mean, rel_tol=1e-12)
        assert math.isclose(noise * c, E.SIGMA * E.WEAK.token_noise.value(ratios), rel_tol=1e-12)
        assert E._family(ratios, fixed=True) == (1.0, E.SIGMA)


def _synthetic(k: float, b: float, batches, durations, seeds) -> dict:
    """Curves log L = (grid - k log2 rd - b log2 rb)^2 + 1 on two identical streams."""
    curve = lambda rb, rd: np.exp((GRID - k * math.log2(rd) - b * math.log2(rb)) ** 2 + 1)
    return {(rb, rd, s): {"loss": np.stack([curve(rb, rd)] * 2), "log2_rho": np.zeros((2, len(GRID)))}
            for rb in batches for rd in durations for s in seeds}


def test_detector_fires_both_ways():
    batches, durations, seeds = (1, 4), (1, 4, 16), (0, 1, 2)
    b = float(E.SCHEDULE.eps.get("batch"))
    for k, winner in ((float(E.SCHEDULE.eps.get("tokens")), "engine"),
                      (float(ref.COMPLETE_D_P_SCHEDULE["eps"].get("tokens")), "paper")):
        out = E.weak_verdicts(_synthetic(k, b, batches, durations, seeds), batches, durations, seeds, GRID)
        for rb in batches:
            row = out["per_B"][rb]
            assert abs(row["slope"] - k) < 1e-9
            loser = "paper" if winner == "engine" else "engine"
            assert abs(row["excess"][winner][0]) < 1e-12 < row["excess"][loser][0]
