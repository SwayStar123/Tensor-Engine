import subprocess
import sys

import pytest


@pytest.mark.parametrize(
    ("arguments", "message"),
    [
        (["--seeds", "2"], "--seeds must be 3"),
        (["--seeds", "4"], "--seeds must be 3"),
        (["--epochs", "0"], "--epochs must be positive"),
        (["--lr-seeds", "2"], "--lr-seeds must be 3"),
        (["--lr-seeds", "4"], "--lr-seeds must be 3"),
        (["--workers", "0"], "--workers must be positive"),
        (["--depths", "2"], "--depths must contain at least two depths"),
        (["--depths", "2,2"], "--depths must not contain duplicate depths"),
        (["--depths", "2,0"], "--depths must contain only positive depths"),
        (["--depths", "2,x"], "--depths must contain integers"),
    ],
)
def test_cli_rejects_invalid_sweep_before_writing(tmp_path, arguments, message):
    out = tmp_path / "dropout"
    command = [sys.executable, "-m", "experiments.dropout_transfer", "grid",
               "--out", str(out), *arguments]

    completed = subprocess.run(command, capture_output=True, text=True, timeout=30)

    assert completed.returncode == 2
    assert message in completed.stderr
    assert not out.exists()
