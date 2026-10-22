import json
from types import SimpleNamespace

import pytest

from experiments import dropout_transfer


def _grid_rows(a1_target_index, a2_target_index):
    rows = []
    for family, target_indices in (("one", a1_target_index), ("a2", a2_target_index)):
        for depth in (2, 8):
            for seed in range(3):
                optimum = 2 if depth == 2 else target_indices[seed]
                for index, rate in enumerate(dropout_transfer.RATES):
                    rows.append({"family": family, "depth": depth, "seed": seed, "p0": rate,
                                 "val_loss": float((index - optimum) ** 2)})
    return rows


def test_paired_movement_decision_uses_grid_intervals():
    firing = dropout_transfer.paired_movement_decisions(_grid_rows([5, 5, 5], [2, 2, 2]))[0]
    assert firing == {"depth": 8, "a1_movement": [3.0, 3.0, 3.0], "a2_movement": [0.0, 0.0, 0.0],
                      "paired_mean": 3.0, "ci95": [3.0, 3.0], "a2_within_interval": True,
                      "reject_null": True}

    non_firing = dropout_transfer.paired_movement_decisions(_grid_rows([3, 3, 3], [2, 2, 2]))[0]
    assert non_firing["ci95"] == [1.0, 1.0]
    assert non_firing["reject_null"] is False


def test_lr_stage_rejects_incomplete_cell(tmp_path, monkeypatch):
    monkeypatch.setattr(dropout_transfer, "OUT", tmp_path)
    monkeypatch.setattr(dropout_transfer, "FAMILIES", {"one": dropout_transfer.FAMILIES["one"]})
    monkeypatch.setattr(dropout_transfer, "LRS", (0.25,))
    (tmp_path / "lr.jsonl").write_text(json.dumps({"family": "one", "depth": 2, "lr": 0.25,
                                                   "seed": 0, "val_loss": 1.0}) + "\n")
    monkeypatch.setattr(dropout_transfer, "execute", lambda *args: None)
    args = SimpleNamespace(depths="2", epochs=1, lr_seeds=2, workers=1)

    with pytest.raises(ValueError, match=r"incomplete LR cell family=one, depth=2, lr=0.25"):
        dropout_transfer.stage_lr(args)


def test_lr_stage_rejects_non_finite_cell(tmp_path, monkeypatch):
    monkeypatch.setattr(dropout_transfer, "OUT", tmp_path)
    monkeypatch.setattr(dropout_transfer, "FAMILIES", {"one": dropout_transfer.FAMILIES["one"]})
    monkeypatch.setattr(dropout_transfer, "LRS", (0.25,))
    rows = [{"family": "one", "depth": 2, "lr": 0.25, "seed": seed, "val_loss": value}
            for seed, value in enumerate((1.0, float("inf")))]
    (tmp_path / "lr.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
    monkeypatch.setattr(dropout_transfer, "execute", lambda *args: None)
    args = SimpleNamespace(depths="2", epochs=1, lr_seeds=2, workers=1)

    with pytest.raises(ValueError, match=r"non-finite LR cell family=one, depth=2, lr=0.25"):
        dropout_transfer.stage_lr(args)
