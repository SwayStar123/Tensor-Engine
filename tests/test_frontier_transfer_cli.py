import subprocess
import sys

import pytest


@pytest.mark.parametrize(
    ("arguments", "message"),
    [
        (["--steps", "0"], "--steps must be positive"),
        (["--batch", "0"], "--batch must be positive"),
        (["--seeds", "0"], "--seeds must be 3"),
        (["--seeds", "2"], "--seeds must be 3"),
        (["--width", "0"], "--width must be positive"),
        (["--depth", "-1"], "--depth must be positive"),
        (["--experts", "0"], "--experts must be positive"),
        (["--values", "64"], "--values must contain at least two sizes"),
        (["--values", "64,64"], "--values must not contain duplicate sizes"),
        (["--values", "64,0"], "--values must contain only positive sizes"),
        (["--lrs=-8,nan"], "--lrs must contain only finite exponents"),
        (["--lrs=-8,inf"], "--lrs must contain only finite exponents"),
        (["--lrs=-8,-8"], "--lrs must not contain duplicate exponents"),
    ],
)
def test_cli_rejects_invalid_sweep_before_writing(tmp_path, arguments, message):
    out = tmp_path / "frontier.jsonl"
    command = [sys.executable, "-m", "experiments.frontier_transfer", "--arm", "engine",
               "--out", str(out), *arguments]

    completed = subprocess.run(command, capture_output=True, text=True, timeout=30)

    assert completed.returncode == 2
    assert message in completed.stderr
    assert not out.exists()

