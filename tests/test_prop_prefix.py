import math

import numpy as np
import pytest
import torch

from experiments.prop_prefix import (
    CONTROLS,
    STATS,
    abs_cosine_null,
    build,
    input_readers,
    kappa,
    optimizer_for,
    regression_batch,
    report,
    run_case,
    slope_text,
    summarize,
    train_step,
    width,
)
from tensor_engine.model_zoo.models import prenorm_mlp_stack

D = torch.float64


def vec(*entries: float) -> torch.Tensor:
    """One input, one position, width len(entries)."""
    return torch.tensor(entries, dtype=D).view(1, 1, -1)


def test_width_rays():
    assert [width(ray, 8) for ray in ("n=L", "n=4L", "n=512")] == [8, 32, 512]


def test_statistics_definitions_on_a_hand_built_case():
    """Exact values: Q_l, own_l, dx_l = x_l^T - x_l^0 (L + 1 states), zeta_l, width n = 2, one input."""
    Q = [vec(1, 0), vec(1, 0), vec(-1, 0)]
    own = [vec(1, 1), vec(0, 0), vec(0, 2)]
    dx = [vec(1, 0), vec(0, 1), vec(0, 0), vec(0, 3)]
    zeta = [vec(1, 0), vec(-1, -1), vec(5, 5)]
    s = summarize(Q, own, dx, zeta, 2)
    assert s["kQ"] == pytest.approx(1 / 3)                                  # |sum Q|^2 / sum |Q|^2 = 1 / 3
    assert s["pref"] == pytest.approx(6.0)                                  # L |sum_{l<=m} Q|^2 / sum |dx|^2: 3, 6, 1.5; the max
    assert s["disp"] == pytest.approx(math.sqrt(9 / 2))                     # max rms over all L + 1 states, the last included
    assert s["own_L"] == pytest.approx(3 * np.mean([1, 0, math.sqrt(2)]))
    assert s["align_abs"] == pytest.approx(math.sqrt(3) * np.mean([1, 1 / math.sqrt(2)]))   # |cos| = 1, 1/sqrt 2; dx_2 = 0 skipped
    assert s["neg_frac"] == pytest.approx(0.5)                              # cos = 1, -1/sqrt 2 over the two counted layers
    assert s["align_null"] == pytest.approx(math.sqrt(3) * 2 / math.pi)     # L = 3, dimension n P = 2: E|cos| = 2/pi
    assert kappa([vec(1, 2)] * 5) == pytest.approx(5)                       # parallel parts
    assert kappa([vec(1, 0, 0), vec(0, 2, 0), vec(0, 0, -3)]) == pytest.approx(1)    # orthogonal parts


def test_abs_cosine_null_matches_exact_values_and_monte_carlo():
    assert [abs_cosine_null(d) for d in (1, 2, 3)] == pytest.approx([1, 2 / math.pi, 1 / 2])
    assert abs_cosine_null(10_000) == pytest.approx(math.sqrt(2 / (math.pi * 10_000)), rel=1e-4)
    rng = np.random.default_rng(0)
    for dim in (2, 3, 20):
        a, b = rng.standard_normal((2, 2000, dim))
        samples = np.abs((a * b).sum(1)) / (np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1))
        assert abs(samples.mean() - abs_cosine_null(dim)) < 5 * samples.std(ddof=1) / math.sqrt(len(samples))


def test_positive_control_grows_with_depth_and_the_nulls_do_not():
    """P1 (aligned input changes) is the detector's defining case: its kappa grows with L and beats both nulls."""
    def mean_controls(L):
        rows = [run_case("half", "adam", "n=L", L, seed, 4, 0.1, (), ctrl=True)[0] for seed in range(3)]
        return {k: float(np.mean([r[k] for r in rows])) for k in CONTROLS}
    shallow, deep = mean_controls(8), mean_controls(16)
    assert deep["P1"] >= 1.5 * shallow["P1"]
    for c in (shallow, deep):
        assert c["P1"] > 1.5 * max(c["N1"], c["N2"])
    assert max(deep["N1"], deep["N2"]) < 2 and max(shallow["N1"], shallow["N2"]) < 2


@pytest.mark.parametrize("opt", ["sgd", "adam"])
def test_report_runs_the_slope_path_over_three_depths(opt, capsys):
    rows = [r for L in (4, 8, 16) for r in run_case("half", opt, "n=L", L, 0, 2, 0.1, (1, 2), ctrl=True)]
    assert [r["T"] for r in rows if r["type"] == "run"] == [1, 2] * 3
    for r in rows:
        if r["type"] == "run":
            assert all(math.isfinite(r[k]) for k in STATS) and all(r[k] > 0 for k in STATS if k != "neg_frac")
            assert r["kQ"] <= r["L"] + 1e-9                                  # Cauchy-Schwarz
    report(rows)
    out = capsys.readouterr().out
    assert "n/a (< 3 depths)" not in out
    assert all(k in out for k in (*STATS, *CONTROLS))
    for line in (line for line in out.splitlines() if line.lstrip().startswith(("kQ", "pref", "N1", "P1"))):
        assert "slope " in line and "n/a" not in line


def test_slope_text_refuses_a_log_of_non_positive_values():
    rows = [{"L": L, "a": v} for L, v in ((4, 1.0), (8, -1.0), (16, 2.0))]
    assert "non-positive" in slope_text(rows, "a", [4, 8, 16])


def test_embedding_is_found_from_the_graph_and_frozen_while_the_rest_trains():
    for stream in ("prenorm", "normalized"):
        assert input_readers(prenorm_mlp_stack(stream=stream)) == {"W_e"}
    model = build("one", "adam", 8, 8, 0)
    before = {k: p.detach().clone() for k, p in model.params.items()}
    x, y = regression_batch(1)
    optimizer = optimizer_for(model, "adam", 0.1, frozen=True)
    for _ in range(2):
        train_step(model, optimizer, x, y)
    moved = {k: not torch.equal(p, before[k]) for k, p in model.params.items()}
    embedding = {k for k in moved if k.rsplit("__", 1)[0] in input_readers(model.graph)}
    assert embedding and not any(moved[k] for k in embedding)
    assert all(moved[k] for k in moved if k not in embedding)
    (row,) = run_case("one", "adam", "n=L", 8, 0, 1, 0.1, (1,), frozen=True)
    assert row["frozen"] and all(math.isfinite(row[k]) for k in STATS)
