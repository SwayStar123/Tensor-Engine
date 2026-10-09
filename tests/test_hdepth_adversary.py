from __future__ import annotations

import math

import torch

from experiments.hdepth_adversary import DTYPE, SearchConfig, _kappa, run


def test_kappa_is_the_exact_aggregate_over_diagonal_ratio():
    a = torch.tensor([1.0, 2.0], dtype=DTYPE)
    b = torch.tensor([-3.0, 4.0], dtype=DTYPE)
    expected = (a + b).square().mean() / (a.square().mean() + b.square().mean())
    assert _kappa((a, b)) == expected


def test_hdepth_adversary_is_finite_deterministic_and_nontrivial():
    cfg = SearchConfig(depths=(3,), width=6, steps=2, epochs=2, restarts=1, seed=17)
    first = run(cfg)
    second = run(cfg)
    assert first == second
    row = first["rows"][0]
    assert row["depth"] == 3
    assert math.isfinite(row["kappa"])
    assert 0 < row["kappa"] <= 3
    assert math.isfinite(row["heldout_kappa_mean"])
    assert 0 < row["heldout_kappa_mean"] <= 3
    assert row["epoch"] >= 0
