"""Tiny CPU execution of each preregistered GPU harness."""
from __future__ import annotations

import json
import math
import subprocess
import sys

import pytest


@pytest.mark.parametrize(
    ("module", "arguments", "needle"),
    [
        ("experiments.lora_coord_check", ["--smoke"], "coord-median h.3.c_out"),
        ("experiments.dropout_transfer", ["grid", "--smoke"], "smoke val_loss="),
        ("experiments.pretrained_base_coord", ["--arm", "muon", "--smoke"], "wrote"),
        ("experiments.pretrained_base_coord", ["--arm", "hyperp", "--smoke"], "wrote"),
    ],
)
def test_gpu_harness_cpu_smoke(tmp_path, module, arguments, needle):
    out = tmp_path / (module.rsplit(".", 1)[-1] + ".json")
    command = [sys.executable, "-m", module, *arguments, "--out", str(out)]
    completed = subprocess.run(command, check=True, capture_output=True, text=True, timeout=240)

    assert needle in completed.stdout
    result_path = out
    if module.endswith("lora_coord_check"):
        result_path = out / "fresh_base.json"
    elif module.endswith("dropout_transfer"):
        result_path = out / "smoke.json"
    payload = json.loads(result_path.read_text())
    if module.endswith("pretrained_base_coord"):
        record = payload["runs"]["0"]["16"]
        assert record["pretrain_updated"] and record["finetune_updated"]
        assert record["pretrain_update"] > 0
        assert record["pretrain_groups"] > 0 and record["adam_groups"] > 0
        expected = {"muon"} if arguments[1] == "muon" else {"adam", "muon"}
        assert set(record["pretrain_directions"]) == expected
        assert record["metrics"] and record["pretrain_scales"]
        for metric in record["metrics"].values():
            assert all(math.isfinite(metric[key]) for key in ("rms", "coordinate_median", "coordinate_max"))
        assert any(metric["coordinate_max"] > 0 for metric in record["metrics"].values())
        assert all(math.isfinite(value) and value > 0 for value in record["pretrain_scales"].values())
    elif module.endswith("dropout_transfer"):
        assert all(math.isfinite(payload[key]) for key in ("val_loss", "test_loss", "parameter_update"))
        assert payload["parameter_update"] > 0
        assert payload["optimizer_groups"]
        assert all(group["direction"] == "adam" for group in payload["optimizer_groups"])
    else:
        required = {"coord-median h.3.c_out.A", "coord-max/rms h.3.c_out.A", "h.3.c_out.A"}
        for width in ("32", "64"):
            steps = payload["0"][width]
            assert all(math.isfinite(steps[0][key]) and steps[0][key] > 0 for key in required)
        report = json.loads((out / "fresh_base_report.json").read_text())["1"]
        assert "h.3.c_out.A" in report
        assert math.isfinite(report["h.3.c_out.A"]["median"]["slopes"][0])
        assert math.isfinite(report["h.3.c_out.A"]["concentration"]["slopes"][0])
        assert isinstance(report["h.3.c_out.A"]["concentration"]["max_rms_increases"], bool)
        assert "outlier_confined" not in report["h.3.c_out.A"]


def test_frontier_harness_refuses_the_undetermined_routed_lr(tmp_path):
    """The replicas' routes declare no selection law, so Adam's routed lr is open and the harness refuses (todo)."""
    command = [sys.executable, "-m", "experiments.frontier_transfer", "--model", "deepseek_v41", "--arm", "engine",
               "--smoke", "--out", str(tmp_path / "frontier_transfer.json")]
    completed = subprocess.run(command, capture_output=True, text=True, timeout=240)
    assert completed.returncode != 0
    assert "moe.body.router.weight: lr is undetermined" in completed.stderr
