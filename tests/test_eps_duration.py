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
    """loss x4 moves a bracketed eps* by log2 4; a planted PAPER_EPS factor by its tokens exponent per doubling."""
    one = E.STREAMS[:1]
    base = E.curves([(1, 1)], (0,), 1, streams=one)
    scaled = E.curves([(1, 1)], (0,), 1, streams=one, loss_scale=4.0)
    plain = E.curves([(1, 4)], (0,), 1, streams=one)
    planted = E.curves([(1, 4)], (0,), 1, streams=one, loss_scale=E.PAPER_EPS.value({"tokens": 4}))
    assert E.unbracketed(base, scaled, plain, planted) == []
    assert E.exact(E.shifts(base, scaled), math.log2(4))
    (added,) = E.shifts(plain, planted)
    assert E.exact([added / math.log2(4)], float(E.PAPER_EPS.get("tokens")))


def _parabola(centre: float) -> dict:
    return {(1, 1, 0): {"loss": np.exp((E.EPS_GRID - centre) ** 2)[None]}}


def test_unbracketed_optima_fail_the_shift_control():
    """Two extrapolated fits moving by exactly the planted shift must not pass; the same shift inside the grid does."""
    inside = (_parabola(0.3), _parabola(2.3))
    assert E.exact(E.shifts(*inside), 2.0) and E.unbracketed(*inside) == []
    out = (_parabola(E.EPS_GRID[-1] + 1), _parabola(E.EPS_GRID[-1] + 3))
    assert E.shifts(*out) == [None] and not E.exact(E.shifts(*out), 2.0)
    assert len(E.unbracketed(*out)) == 2


def test_run_trains_with_the_schedule_and_the_paper_eps_override():
    """The groups `run` builds, at a non-base cell: lr, eps and both betas from the schedule; the paper rule changes
    only eps, by PAPER_EPS."""
    for key in ("lr", "one_minus_beta1", "one_minus_beta2", "steps"):
        assert getattr(E.SCHEDULE, key) == ref.COMPLETE_D_P_SCHEDULE[key], key
    model, ratios = E._model(4, 16, 0)
    (engine,) = E._groups(model, ratios, E.LR0, E.EPS0, "engine")
    (paper,) = E._groups(model, ratios, E.LR0, E.EPS0, "paper")
    betas = tuple(1 - (1 - b) * getattr(E.SCHEDULE, f"one_minus_beta{i}").value(ratios) for i, b in ((1, E.BETAS[0]),
                                                                                                    (2, E.BETAS[1])))
    for group in (engine, paper):
        assert math.isclose(group["lr"], E.LR0 * E.SCHEDULE.lr.value(ratios), rel_tol=1e-12)
        assert all(math.isclose(a, b, rel_tol=1e-12) for a, b in zip(group["betas"], betas))
        assert group["betas"] != E.BETAS
    assert math.isclose(engine["eps"], E.EPS0 * E.SCHEDULE.eps.value(ratios), rel_tol=1e-12)
    assert math.isclose(paper["eps"], engine["eps"] * E.PAPER_EPS.value(ratios), rel_tol=1e-12)
    assert math.isclose(paper["eps"], E.EPS0 * E.PAPER["eps"].value(ratios), rel_tol=1e-12)
    assert E.PAPER_EPS.value(ratios) != 1.0


def test_family_realises_weak():
    for rd in (1, 4, 16, 64):
        ratios = {"batch": 1, "tokens": rd}
        c, noise = E._family(ratios, fixed=False)
        mean = E.WEAK.mean_gradient.value(ratios) / E.WEAK.displacement.value(ratios)
        assert math.isclose(c ** 2, mean, rel_tol=1e-12)
        assert math.isclose(noise * c, E.SIGMA * E.WEAK.token_noise.value(ratios), rel_tol=1e-12)
        assert E._family(ratios, fixed=True) == (1.0, E.SIGMA)


def _synthetic(k: float, b: float, batches, durations, seeds, jitter: float = 0.0, offset: float = 0.0) -> dict:
    """Curves log L = (grid - offset - (k + jitter (seed - 1)) log2 rd - b log2 rb)^2 + 1 on two identical streams."""
    curve = lambda rb, rd, s: np.exp((GRID - offset - (k + jitter * (s - 1)) * math.log2(rd) - b * math.log2(rb)) ** 2
                                     + 1)
    return {(rb, rd, s): {"loss": np.stack([curve(rb, rd, s)] * 2), "log2_rho": np.zeros((2, len(GRID)))}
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


def test_c1_is_invalid_when_an_optimum_sits_on_the_grid_edge():
    """The same exact engine slopes pass C1 with interior optima and are INVALID with edge optima."""
    batches, seeds = (1,), (0, 1, 2)
    k, b = float(E.SCHEDULE.eps.get("tokens")), float(E.SCHEDULE.eps.get("batch"))
    for offset, status in ((0.0, "PASS"), (GRID[-1] - 0.1, "INVALID")):
        cur = _synthetic(k, b, batches, (1, 4, 16, 64), seeds, jitter=0.01, offset=offset)
        short, long = (E.weak_verdicts(cur, batches, d, seeds, GRID) for d in ((1, 4, 16), (4, 16, 64)))
        assert E.finite_gates(short, long, batches)["C1 B1"]["status"] == status


def test_batch_slope_is_per_seed_with_the_stream_split_null():
    """One contrast per seed (mean over D); the null is the stream split of that same contrast."""
    seeds, durations = (0, 1, 2, 3), (1, 4, 16)
    rng = np.random.default_rng(0)
    split = rng.normal(size=len(seeds))
    root_v = {}
    for i, s in enumerate(seeds):
        for d in durations:
            root_v["engine", 1, d, s] = np.zeros(2)
            root_v["engine", 4, d, s] = 2 * (-0.5 + 0.01 * i + np.array([split[i], -split[i]]))
    m, emp, null = E.batch_slope(root_v, seeds, durations)
    per_seed = -0.5 + 0.01 * np.arange(len(seeds))
    assert math.isclose(m, per_seed.mean(), rel_tol=1e-12)
    assert math.isclose(emp, np.std(per_seed, ddof=1) / 2, rel_tol=1e-12)
    assert math.isclose(null, np.std(2 * split, ddof=1) / 2 / 2, rel_tol=1e-12)
