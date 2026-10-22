import json
from types import SimpleNamespace

import pytest

from experiments import dropout_transfer


def _grid_rows(a1_base, a1_target, a2_base, a2_target):
    rows = []
    for family, base_indices, target_indices in (("one", a1_base, a1_target), ("a2", a2_base, a2_target)):
        for depth in (2, 8):
            for seed in range(3):
                optimum = base_indices[seed] if depth == 2 else target_indices[seed]
                for index, rate in enumerate(dropout_transfer.RATES):
                    rows.append({"family": family, "depth": depth, "seed": seed, "p0": rate,
                                 "val_loss": float((dropout_transfer.RATE_ODDS[index]
                                                    - dropout_transfer.RATE_ODDS[optimum]) ** 2)})
    return rows


def test_paired_movement_decision_uses_continuous_dropout_odds():
    result = dropout_transfer.paired_movement_decisions(
        _grid_rows([2] * 3, [3] * 3, [10] * 3, [11] * 3)
    )[0]

    narrow = dropout_transfer.RATE_ODDS[3] - dropout_transfer.RATE_ODDS[2]
    wide = dropout_transfer.RATE_ODDS[11] - dropout_transfer.RATE_ODDS[10]
    assert result["a1_movement"] == pytest.approx([narrow] * 3)
    assert result["a2_movement"] == pytest.approx([wide] * 3)
    assert narrow != pytest.approx(wide)
    assert result["a2_mean"] == pytest.approx(wide)
    assert result["a2_ci90"] == pytest.approx([wide, wide])
    assert result["null_margin"] == pytest.approx(dropout_transfer.MOVEMENT_MARGIN)
    assert result["verdict"] == "not_equivalent"


def test_paired_movement_rejects_equivalence_for_large_negative_movement():
    result = dropout_transfer.paired_movement_decisions(
        _grid_rows([2] * 3, [3] * 3, [10] * 3, [2] * 3)
    )[0]

    expected = dropout_transfer.RATE_ODDS[2] - dropout_transfer.RATE_ODDS[10]
    assert expected < -dropout_transfer.MOVEMENT_MARGIN
    assert result["a2_movement"] == pytest.approx([expected] * 3)
    assert result["a2_ci90"] == pytest.approx([expected, expected])
    assert result["verdict"] == "not_equivalent"


def test_paired_movement_accepts_equivalence_when_a2_optimum_is_stable():
    result = dropout_transfer.paired_movement_decisions(
        _grid_rows([2] * 3, [3] * 3, [7] * 3, [7] * 3)
    )[0]

    assert result["a2_movement"] == pytest.approx([0.0] * 3)
    assert result["a2_ci90"] == pytest.approx([0.0, 0.0])
    assert result["verdict"] == "equivalent"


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
