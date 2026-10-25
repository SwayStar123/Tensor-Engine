import math
import subprocess
import sys

import pytest

from experiments.lora_coord_check import analyse_concentration, run, validate_configuration, validate_results


def test_concentration_reports_only_observed_max_rms_trend():
    widths = [1, 2, 4]
    values = {0: dict(zip(widths, [1.0, 2.0, 4.0]))}

    report = analyse_concentration(values, widths, [0])

    assert report["slopes"] == pytest.approx([1.0])
    assert report["max_rms_increases"] is True
    assert "outlier_confined" not in report


def production_results(value=1.0):
    required = {"layer", "coord-median layer", "coord-max/rms layer"}
    return ({seed: {width: [{metric: value for metric in required}] for width in (16, 32)}
             for seed in (0, 1, 2)}, required)


@pytest.mark.parametrize("missing", ["layer", "coord-median layer", "coord-max/rms layer"])
def test_validation_rejects_missing_preregistered_metric(missing):
    results, required = production_results()
    del results[1][32][0][missing]

    with pytest.raises(ValueError, match="missing metrics.*seed 1, width 32"):
        validate_results(results, [16, 32], [0, 1, 2], [0], required)


def test_validation_rejects_empty_metric_set():
    results, _ = production_results()

    with pytest.raises(ValueError, match="no preregistered metrics"):
        validate_results(results, [16, 32], [0, 1, 2], [0], set())


@pytest.mark.parametrize("value", [math.nan, math.inf, 0.0, -1.0])
def test_validation_rejects_nonpositive_or_nonfinite_metric(value):
    results, required = production_results()
    results[2][16][0]["coord-median layer"] = value

    with pytest.raises(ValueError, match="coord-median layer.*finite and positive"):
        validate_results(results, [16, 32], [0, 1, 2], [0], required)


def test_validation_rejects_incomplete_grid():
    results, required = production_results()
    del results[0][32]

    with pytest.raises(ValueError, match="missing seed 0, width 32"):
        validate_results(results, [16, 32], [0, 1, 2], [0], required)


@pytest.mark.parametrize("seeds", [[0], [0, 1], [0, 1, 1], [0, 1, 2, 3]])
def test_production_configuration_requires_exactly_three_distinct_seeds(seeds):
    with pytest.raises(ValueError, match="exactly three distinct seeds"):
        validate_configuration([16, 32], seeds, ["pretrained"], 1, smoke=False)


@pytest.mark.parametrize("arm", ["pretrained", "upstream-first", "full"])
def test_base_dependent_arm_rejects_missing_checkpoint_before_setup(arm):
    with pytest.raises(ValueError, match=rf"{arm!r}.*checkpoint"):
        run(arm, None, 32, 0, 1, None, None, 1)


@pytest.mark.parametrize(("arms", "message"), [("typo", "unknown"), ("full,full", "distinct")])
def test_cli_rejects_invalid_arms_before_writing(tmp_path, arms, message):
    out = tmp_path / "results"
    command = [sys.executable, "-m", "experiments.lora_coord_check", "--arms", arms,
               "--out", str(out)]

    completed = subprocess.run(command, capture_output=True, text=True, timeout=30)

    assert completed.returncode == 2
    assert message in completed.stderr
    assert not out.exists()


@pytest.mark.parametrize(
    ("arguments", "message"),
    [
        (["--widths", "16"], "at least two distinct positive widths"),
        (["--widths", "16,16"], "at least two distinct positive widths"),
        (["--widths", "16,0"], "at least two distinct positive widths"),
        (["--seeds", "0"], "exactly three distinct seeds"),
        (["--seeds", "0,1"], "exactly three distinct seeds"),
        (["--seeds", "0,1,1"], "exactly three distinct seeds"),
        (["--seeds", "0,1,2,3"], "exactly three distinct seeds"),
        (["--batch", "0"], "--batch must be positive"),
    ],
)
def test_cli_rejects_invalid_production_grid_before_writing(tmp_path, arguments, message):
    out = tmp_path / "results"
    command = [sys.executable, "-m", "experiments.lora_coord_check", "--out", str(out), *arguments]

    completed = subprocess.run(command, capture_output=True, text=True, timeout=30)

    assert completed.returncode == 2
    assert message in completed.stderr
    assert not out.exists()


@pytest.mark.parametrize("arguments", [["--widths", "16"], ["--seeds", "0,1"], ["--batch", "0"]])
def test_smoke_rejects_invalid_requested_grid_before_writing(tmp_path, arguments):
    out = tmp_path / "results"
    command = [sys.executable, "-m", "experiments.lora_coord_check", "--smoke", "--out", str(out), *arguments]

    completed = subprocess.run(command, capture_output=True, text=True, timeout=30)

    assert completed.returncode == 2
    assert not out.exists()


@pytest.mark.parametrize(("option", "value"), [("--widths", ""), ("--seeds", "one")])
def test_cli_rejects_malformed_integer_lists_before_writing(tmp_path, option, value):
    out = tmp_path / "results"
    command = [sys.executable, "-m", "experiments.lora_coord_check", option, value, "--out", str(out)]

    completed = subprocess.run(command, capture_output=True, text=True, timeout=30)

    assert completed.returncode == 2
    assert "comma-separated list" in completed.stderr or "at least one integer" in completed.stderr
    assert "Traceback" not in completed.stderr
    assert not out.exists()


@pytest.mark.parametrize(
    ("steps", "report", "message"),
    [("1", "", "at least one"), ("1", "1,1", "distinct"), ("1", "0,1", "within 1..1"),
     ("2", "1,3", "within 1..2"), ("0", "1", "must be positive")],
)
def test_cli_rejects_invalid_report_schedule_before_writing(tmp_path, steps, report, message):
    out = tmp_path / "results"
    command = [sys.executable, "-m", "experiments.lora_coord_check", "--steps", steps,
               "--report", report, "--out", str(out)]

    completed = subprocess.run(command, capture_output=True, text=True, timeout=30)

    assert completed.returncode == 2
    assert message in completed.stderr
    assert not out.exists()


def test_fresh_only_production_run_does_not_resolve_pretrained_bases(tmp_path):
    out = tmp_path / "results"
    program = """
import sys
import experiments.lora_coord_check as experiment

class Derivation:
    issues = []

    def lazy(self):
        return set()

experiment.CodeBytes = lambda: object()
experiment.bases_dir = lambda path: (_ for _ in ()).throw(AssertionError("resolved pretrained bases"))
experiment.engine = lambda arm: (object(), Derivation(), object())
experiment.run = lambda *args: [{}]
experiment.decision = lambda *args: {}
sys.argv = ["lora_coord_check", "--arms", "fresh base", "--widths", "1,2", "--seeds", "0,1,2",
            "--steps", "1", "--report", "1", "--batch", "1", "--out", sys.argv[1]]
experiment.main()
"""

    completed = subprocess.run([sys.executable, "-c", program, str(out)], capture_output=True, text=True, timeout=30)

    assert completed.returncode == 0, completed.stderr
    assert (out / "fresh_base.json").exists()
