import json
import math
import subprocess
import sys
from types import SimpleNamespace

import pytest

from experiments.frontier_transfer import main, write_report


@pytest.mark.parametrize(
    ("arguments", "message"),
    [
        (["--steps", "0"], "--steps must be positive"),
        (["--batch", "0"], "--batch must be positive"),
        (["--seeds", "0"], "--seeds must be 3 seeds, 0,1,2, for the preregistered three-seed report"),
        (["--seeds", "2"], "--seeds must be 3 seeds, 0,1,2, for the preregistered three-seed report"),
        (["--width", "0"], "--width must be positive"),
        (["--depth", "-1"], "--depth must be positive"),
        (["--experts", "0"], "--experts must be positive"),
        (["--values", "64"], "--values must contain at least two sizes"),
        (["--values", "64,64"], "--values must not contain duplicate sizes"),
        (["--values", "64,0"], "--values must contain only positive sizes"),
        (["--lrs=-8,nan"], "--lrs must contain only finite exponents"),
        (["--lrs=-8,inf"], "--lrs must contain only finite exponents"),
        (["--lrs=-8,-8"], "--lrs must not contain duplicate exponents"),
        (["--model", "unknown"], "argument --model: invalid choice: 'unknown'"),
    ],
)
def test_cli_rejects_invalid_sweep_before_writing(tmp_path, arguments, message, monkeypatch, capsys):
    out = tmp_path / "frontier.jsonl"
    options = ["--arm", "engine", "--out", str(out), *arguments]
    if arguments == ["--steps", "0"]:
        command = [sys.executable, "-m", "experiments.frontier_transfer", *options]
        completed = subprocess.run(command, capture_output=True, text=True, timeout=30)
        assert completed.returncode == 2
        stderr = completed.stderr
    else:
        monkeypatch.setattr(sys, "argv", ["frontier_transfer.py", *options])
        with pytest.raises(SystemExit) as exited:
            main()
        assert exited.value.code == 2
        stderr = capsys.readouterr().err
    diagnostic = stderr.splitlines()[-1].partition(": error: ")[2]
    if arguments[0] == "--model":
        diagnostic = diagnostic.partition(" (choose from ")[0]
    assert diagnostic == message
    assert not out.exists()


def test_write_report_creates_custom_parent(tmp_path):
    report = {"movement_accepts": True}
    path = tmp_path / "separate" / "nested" / "report.json"

    write_report(report, str(path))

    assert json.loads(path.read_text(encoding="utf-8")) == report


def _fake_sweep(monkeypatch):
    """Mocked training whose loss depends on the build the base lr is tuned at."""
    from experiments import frontier_transfer

    def run_one(model, arm, sizes, lr, seed, steps, batch, data, traced, rules, reference, axis):
        shift = math.log2(sizes[axis] / reference[axis])
        loss = 1 + (math.log2(lr) + 8 + shift) ** 2 + 0.01 * seed
        return {"status": "complete", "val": loss, "test": loss, "train": loss, "parameter_update": 0.1,
                "module_changes": {"m": sizes[axis] ** (0.01 * (seed - 1))}, "module_expected": {"m": 0.0},
                "optimizer_groups": []}

    monkeypatch.setattr(frontier_transfer, "engine", lambda model: (SimpleNamespace(bases={"width": 64}), None))
    monkeypatch.setattr(frontier_transfer, "text", lambda seq: None)
    monkeypatch.setattr(frontier_transfer, "run_one", run_one)


def _run(monkeypatch, *options):
    monkeypatch.setattr(sys, "argv", ["frontier_transfer.py", "--arm", "published", "--lrs=-9,-8,-7",
                                      "--steps", "1", *options])
    main()


def _records(path):
    return sorted((json.dumps({k: v for k, v in json.loads(line).items() if k != "seconds"}, sort_keys=True)
                   for line in path.read_text().splitlines()))


def _report(monkeypatch, capsys, path):
    from experiments import frontier_transfer_report
    capsys.readouterr()
    monkeypatch.setattr(sys, "argv", ["frontier_transfer_report.py", str(path)])
    frontier_transfer_report.main()
    return capsys.readouterr().out


def test_sharded_sweep_matches_the_unsharded_records_and_report(tmp_path, monkeypatch, capsys):
    """One --values entry per shard, every shard naming the sweep's tuning build, reproduces the single run."""
    _fake_sweep(monkeypatch)
    whole, shards = tmp_path / "whole.jsonl", tmp_path / "shards.jsonl"
    _run(monkeypatch, "--values", "64,128", "--out", str(whole))
    for value in (64, 128):
        for seed in (0, 1, 2):
            _run(monkeypatch, "--values", str(value), "--seeds", str(seed), "--shard", "--reference", "64",
                 "--out", str(shards))
    assert {json.loads(line)["reference"]["width"] for line in whole.read_text().splitlines()} == {64}
    assert _records(shards) == _records(whole)
    report = _report(monkeypatch, capsys, whole)
    assert "reference={'depth': 2, 'experts': 4, 'width': 64}" in report
    assert "regret of the lr chosen at width=64" in report
    assert _report(monkeypatch, capsys, shards) == report

    _run(monkeypatch, "--values", "128", "--seeds", "0", "--shard", "--reference", "128", "--out", str(shards))
    with pytest.raises(ValueError, match="different builds"):
        _report(monkeypatch, capsys, shards)


def test_a_shard_must_name_the_sweep_tuning_build(tmp_path, monkeypatch, capsys):
    out = tmp_path / "frontier.jsonl"
    with pytest.raises(SystemExit):
        _run(monkeypatch, "--values", "128", "--seeds", "0", "--shard", "--out", str(out))
    assert capsys.readouterr().err.splitlines()[-1].endswith("--shard requires --reference, the sweep's tuning size")
    assert not out.exists()
