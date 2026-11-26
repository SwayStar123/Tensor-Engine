"""Tiny CPU execution of each preregistered GPU harness."""
from __future__ import annotations

import json
import math
import os
import subprocess
import sys

import pytest

# the tests taking more than ~10 s, marked `slow` by tests/conftest.py (with parameters: that case only)
SLOW_TESTS = frozenset({
    "test_gpu_harness_cpu_smoke[experiments.frontier_transfer-arguments2-smoke wrote]",
    "test_gpu_harness_cpu_smoke[experiments.lora_coord_check-arguments0-coord-median h.3.c_out]",
})

# Budget on the child's own CPU seconds, so the verdict does not depend on how many xdist workers share the machine
# (the slowest harness, a 35-45 CPU-s DeepSeek replica derivation, took 140-190 s of wall alone on the cloud VMs).
CPU_BUDGET = 600
# Backstop for a hang that burns no CPU.
HANG_WALL = 3600
WATCHDOG = (
    "import os, runpy, sys, threading, time\n"
    "module, budget = sys.argv[1], float(sys.argv[2])\n"
    "sys.argv = [module, *sys.argv[3:]]\n"
    "def watch():\n"
    "    while time.process_time() < budget:\n"
    "        time.sleep(1)\n"
    "    sys.stderr.write(f'cpu budget {budget}s exceeded\\n')\n"
    "    os._exit(124)\n"
    "threading.Thread(target=watch, daemon=True).start()\n"
    "runpy.run_module(module, run_name='__main__', alter_sys=True)\n"
)


@pytest.mark.parametrize(
    ("module", "arguments", "needle"),
    [
        ("experiments.lora_coord_check", ["--smoke"], "coord-median h.3.c_out"),
        ("experiments.dropout_transfer", ["grid", "--smoke"], "smoke val_loss="),
        ("experiments.frontier_transfer", ["--model", "deepseek_v41", "--arm", "engine", "--smoke"],
         "smoke wrote"),
        ("experiments.pretrained_base_coord", ["--arm", "muon", "--smoke"], "wrote"),
        ("experiments.pretrained_base_coord", ["--arm", "hyperp", "--smoke"], "wrote"),
    ],
)
def test_gpu_harness_cpu_smoke(tmp_path, module, arguments, needle):
    out = tmp_path / (module.rsplit(".", 1)[-1] + ".json")
    command = [sys.executable, "-c", WATCHDOG, module, str(CPU_BUDGET), *arguments, "--out", str(out)]
    # One torch thread: each xdist worker owns one core, and tiny tensors gain nothing from more.
    env = {**os.environ, "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"}
    completed = subprocess.run(command, check=True, capture_output=True, text=True, timeout=HANG_WALL, env=env)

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
    elif module.endswith("frontier_transfer"):
        smoke = payload["smoke"]
        assert all(math.isfinite(smoke[key]) for key in ("train", "val", "test", "parameter_update"))
        assert smoke["parameter_update"] > 0
        assert smoke["module_changes"]
        assert smoke["optimizer_groups"]
        directions = {group["direction"] for group in smoke["optimizer_groups"]}
        assert "adam" in directions and "muon_rms" in directions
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
