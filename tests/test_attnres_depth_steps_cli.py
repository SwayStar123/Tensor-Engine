import subprocess
import sys

import pytest


@pytest.mark.parametrize(
    ("steps", "message"),
    [
        ("", "--steps must contain distinct positive steps"),
        ("0,20,50", "--steps must contain distinct positive steps"),
        ("-5,20,50", "--steps must contain distinct positive steps"),
        ("5,5,50", "--steps must contain distinct positive steps"),
        ("5,10,50", "production --steps must be 5,20,50"),
        ("five,20,50", "--steps must be a comma-separated list of integers"),
    ],
)
def test_cli_rejects_invalid_schedule_before_writing(tmp_path, steps, message):
    out = tmp_path / "result.json"
    command = [sys.executable, "-m", "experiments.attnres_depth_steps", "--optimizer", "adam",
               f"--steps={steps}", "--out", str(out)]

    completed = subprocess.run(command, capture_output=True, text=True, timeout=30)

    assert completed.returncode == 2
    assert message in completed.stderr
    assert not out.exists()
