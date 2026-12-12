import math
import subprocess
import sys

import pytest
import torch

from experiments import lora_coord_check as experiment
from experiments.lora_coord_check import analyse_concentration, run, validate_configuration, validate_results
from tests.conftest import torch_threads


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


@pytest.fixture
def rejected_cli(tmp_path, monkeypatch, capsys):
    def reject(arguments, *, subprocess_case):
        out = tmp_path / "results"
        argv = ["--out", str(out), *arguments]
        if subprocess_case:
            command = [sys.executable, "-m", "experiments.lora_coord_check", *argv]
            completed = subprocess.run(command, capture_output=True, text=True, timeout=30)
            assert completed.returncode == 2
            stderr = completed.stderr
        else:
            monkeypatch.setattr(sys, "argv", ["lora_coord_check", *argv])
            monkeypatch.setattr(experiment, "OUT", out)
            with torch_threads(torch.get_num_threads()), pytest.raises(SystemExit) as error:
                experiment.main()
            assert error.value.code == 2
            stderr = capsys.readouterr().err
        assert not out.exists()
        return stderr

    return reject


@pytest.mark.parametrize(("arms", "message"), [("typo", "unknown"), ("full,full", "distinct")])
def test_cli_rejects_invalid_arms_before_writing(rejected_cli, arms, message):
    assert message in rejected_cli(["--arms", arms], subprocess_case=arms == "typo")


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
def test_cli_rejects_invalid_production_grid_before_writing(rejected_cli, arguments, message):
    assert message in rejected_cli(arguments, subprocess_case=arguments == ["--widths", "16"])


@pytest.mark.parametrize("arguments", [["--widths", "16"], ["--seeds", "0,1"], ["--batch", "0"]])
def test_smoke_rejects_invalid_requested_grid_before_writing(rejected_cli, arguments):
    messages = {"--widths": "at least two distinct positive widths", "--seeds": "exactly three distinct seeds",
                "--batch": "--batch must be positive"}
    assert messages[arguments[0]] in rejected_cli(["--smoke", *arguments], subprocess_case=arguments[0] == "--widths")


@pytest.mark.parametrize(("option", "value"), [("--widths", ""), ("--seeds", "one")])
def test_cli_rejects_malformed_integer_lists_before_writing(rejected_cli, option, value):
    stderr = rejected_cli([option, value], subprocess_case=option == "--widths")
    assert "comma-separated list" in stderr or "at least one integer" in stderr
    assert "Traceback" not in stderr


@pytest.mark.parametrize(
    ("steps", "report", "message"),
    [("1", "", "at least one"), ("1", "1,1", "distinct"), ("1", "0,1", "within 1..1"),
     ("2", "1,3", "within 1..2"), ("0", "1", "must be positive")],
)
def test_cli_rejects_invalid_report_schedule_before_writing(rejected_cli, steps, report, message):
    assert message in rejected_cli(["--steps", steps, "--report", report], subprocess_case=report == "")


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
