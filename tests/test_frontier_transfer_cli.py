import json
import subprocess
import sys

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
