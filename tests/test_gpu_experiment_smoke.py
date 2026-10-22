"""Tiny CPU execution of each preregistered GPU harness."""
from __future__ import annotations

import json
import subprocess
import sys

import pytest


@pytest.mark.parametrize(
    ("module", "arguments", "needle"),
    [
        ("experiments.lora_coord_check", ["--smoke"], "coord-median h.3.c_out"),
        ("experiments.pretrained_base_coord", ["--arm", "muon", "--smoke"], "wrote"),
        ("experiments.dropout_transfer", ["grid", "--smoke"], "smoke val_loss="),
        ("experiments.frontier_transfer", ["--model", "deepseek_v41", "--arm", "engine", "--smoke"],
         "smoke wrote"),
        ("experiments.attnres_depth_steps", ["--optimizer", "adam", "--smoke"], ""),
    ],
)
def test_gpu_harness_cpu_smoke(tmp_path, module, arguments, needle):
    out = tmp_path / (module.rsplit(".", 1)[-1] + ".json")
    command = [sys.executable, "-m", module, *arguments, "--out", str(out)]
    completed = subprocess.run(command, check=True, capture_output=True, text=True, timeout=90)

    assert needle in completed.stdout
    result_path = out
    if module.endswith("lora_coord_check"):
        result_path = out / "fresh_base.json"
    elif module.endswith("dropout_transfer"):
        result_path = out / "smoke.json"
    payload = json.loads(result_path.read_text())
    if module.endswith("attnres_depth_steps"):
        assert payload[0]["violation"] != payload[0]["null"]
    elif module.endswith("dropout_transfer"):
        assert payload["val_loss"] > 0
    elif module.endswith(("pretrained_base_coord", "frontier_transfer")):
        smoke = payload["smoke"]
        assert smoke["parameters"] > 0
        assert smoke["loss"] > 0
    else:
        arm = payload["0"]["32"][0]
        assert arm["coord-median h.3.c_out.A"] > 0
