"""The d6 harness's `separation` reads d6's rho at the vertex or, with ``rho_k``, as the seed mean at that k, and keys
its planned SEs by (steps, depth)."""
import numpy as np
import pytest

from experiments import d6_makeup as d6

KS = (-1.0, 0.0, 1.0, 2.0, 3.0)


def rows(depth, centre, rho_at, seeds, noise=1e-4):
    """Seed-noisy quadratic val curves with their minimum at ``centre`` and rho = ``rho_at(k)``."""
    rng = np.random.default_rng(depth)
    return [{"depth": depth, "k": k, "seed": s, "steps": 9000, "log2_lr": -7, "width": 64, "corpus": d6.PINNED,
             "status": "complete", "val": 1.3 + 0.01 * (k - centre) ** 2 + noise * rng.standard_normal(),
             "rho": rho_at(k) + 1e-3 * s} for k in KS for s in seeds]


@pytest.fixture(scope="module")
def grid():
    return rows(4, 0.2, lambda k: 0.2 + 0.05 * k, range(6)) + rows(64, 2.1, lambda k: 0.02 + 0.03 * k, range(6))


def test_rho_is_read_at_k0_not_at_the_vertex(grid):
    at_vertex = d6.separation(grid, draws=50)["T=9000 L=64"]
    at_zero = d6.separation(grid, draws=50, rho_k=0.0)["T=9000 L=64"]
    mean_seed = 1e-3 * np.mean(range(6))
    assert at_zero["rho (L0, L)"] == pytest.approx([0.2 + mean_seed, 0.02 + mean_seed])
    assert at_vertex["rho (L0, L)"][1] == pytest.approx(0.02 + 0.03 * at_vertex["k*(L0), k*(L)"][1] + mean_seed)
    assert at_zero["d6 shift"] == pytest.approx(d6.predicted_shift(64, *at_zero["rho (L0, L)"][::-1])["d6"])
    assert at_zero["d6 shift"] != pytest.approx(at_vertex["d6 shift"])


def test_missing_rho_k_column_raises(grid):
    with pytest.raises(ValueError, match="no rows at k = 0.5"):
        d6.separation(grid, draws=10, rho_k=0.5)


def test_se_plan_is_per_cell():
    noisy = rows(4, 0.2, lambda k: 0.2, range(6), 1e-2) + rows(64, 2.1, lambda k: 0.02, range(6), 1e-2)
    loose = d6.separation(noisy, draws=200, se_plan={(9000, 64): 10.0}, rho_k=0.0)["T=9000 L=64"]
    tight = d6.separation(noisy, draws=200, se_plan={(9000, 64): loose["shift se"] / 2}, rho_k=0.0)["T=9000 L=64"]
    assert loose["verdict"] == "not separated"
    assert tight["verdict"] == "undetermined (underpowered)"
    with pytest.raises(ValueError, match=r"no planned SE for \(steps, depth\) \[\(9000, 64\)\]"):
        d6.separation(noisy, draws=10, se_plan={(3000, 64): 10.0}, rho_k=0.0)


@pytest.fixture(scope="module")
def tight():
    return rows(4, 0.2, lambda k: 0.2, range(6), 3e-3) + rows(64, 2.1, lambda k: 0.02, range(6), 3e-3)


def test_alpha_at_95_percent_is_the_one_level_reading(tight):
    assert d6.separation(tight, draws=400, rho_k=0.0, alpha=0.05) == d6.separation(tight, draws=400, rho_k=0.0)


def test_a_look_excludes_only_at_its_spent_level(tight):
    one = d6.separation(tight, draws=400, rho_k=0.0)["T=9000 L=64"]
    spent = d6.separation(tight, draws=400, rho_k=0.0, alpha=0.001)["T=9000 L=64"]
    assert one["verdict"] == "undetermined (d6 and rho=0 end both rejected)"
    wide, narrow = spent["shift - d6 ci0.999"], spent["shift - d6 ci95"]
    assert wide[0] <= narrow[0] and narrow[1] <= wide[1] and wide[0] <= 0 < narrow[0]
    assert spent["verdict"] == "unresolved at this look"


def test_futility_projects_the_shift_se_to_the_final_seed_count(tight):
    out = d6.separation(tight, draws=400, rho_k=0.0, n_final=24, z_final=1.976)["T=9000 L=64"]
    gap = abs(out["rho=0 end"] - out["d6 shift"])
    assert out["futility"]["projected z"] == pytest.approx(gap / (out["shift se"] * (6 / 24) ** 0.5))
    assert out["futility"]["futile"] == (out["futility"]["projected z"] < 1.976)
    noisy = rows(4, 0.2, lambda k: 0.2, range(6), 2e-2) + rows(64, 2.1, lambda k: 0.02, range(6), 2e-2)
    assert d6.separation(noisy, draws=400, rho_k=0.0, n_final=6, z_final=1.976)["T=9000 L=64"]["futility"]["futile"]
    with pytest.raises(ValueError, match="go together"):
        d6.separation(tight, draws=10, rho_k=0.0, n_final=24)


def test_regret_reads_each_candidate_off_the_deep_curve():
    rho = lambda L: (lambda k: 0.2 if L == 4 else 0.05)
    data = rows(4, 0.0, rho(4), range(6), 1e-9) + rows(64, 2.0, rho(64), range(6), 1e-9)
    out = d6.regret(data, draws=20)["T=9000 L=64"]
    shifts = d6.predicted_shift(64, 0.05 + 2.5e-3, 0.2 + 2.5e-3)       # rows add 1e-3 per seed index to rho
    curve = lambda k: 0.01 * (k - 2.0) ** 2
    floor = min(curve(k) for k in (-1, 0, 1, 2, 3))
    for name, key in (("rho=1 end", "rho=1 end"), ("rho=0 end", "rho=0 end"), ("d6 at k=0", "d6")):
        k = shifts[key]
        lo = max(x for x in (-1, 0, 1, 2, 3) if x <= k)
        hi = lo + 1
        expected = curve(lo) + (k - lo) * (curve(hi) - curve(lo)) - floor     # linear interpolation on the grid
        assert out[name]["regret"] == pytest.approx(expected, abs=1e-6) and out[name]["inside grid"]


def test_lr_tune_finds_the_joint_vertex():
    def bowl(lr, k, s):        # optimum at log2 lr = -5.4, where k* = 1 - 0.5 (lr + 5.4); seed noise tiny
        return 1.3 + 0.02 * (lr + 5.4) ** 2 + 0.01 * (k - 1 + 0.5 * (lr + 5.4)) ** 2 + 1e-7 * s
    data = [{"depth": 4, "k": float(k), "seed": s, "steps": 1000, "log2_lr": float(lr), "width": 64,
             "corpus": d6.PINNED, "status": "complete", "val": bowl(lr, k, s), "rho": 0.1}
            for lr in (-7, -6, -5, -4) for k in range(-2, 5) for s in range(6)]
    out = d6.lr_tune(data, draws=20)
    assert out["lr*"] == pytest.approx(-5.4, abs=1e-6) and out["lr* how"] == "interior"
    assert out["k* per lr"] == pytest.approx([1 - 0.5 * (lr + 5.4) for lr in (-7, -6, -5, -4)], abs=1e-6)
    assert out["k*(L0) at lr*"] == pytest.approx(1.0, abs=1e-6)
    with pytest.raises(ValueError, match="three or more base lrs"):
        d6.lr_tune([r for r in data if r["log2_lr"] in (-7, -6)], draws=5)
