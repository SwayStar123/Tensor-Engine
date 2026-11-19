import subprocess
import sys

import pytest


@pytest.mark.parametrize(
    ("arguments", "message"),
    [
        (["--seeds", "2"], "--seeds must be 3"),
        (["--seeds", "4"], "--seeds must be 3"),
        (["--lr-seeds", "2"], "--lr-seeds must be 3"),
        (["--lr-seeds", "4"], "--lr-seeds must be 3"),
        (["--workers", "0"], "--workers must be positive"),
        (["--depths", "2"], "--depths must contain at least two depths"),
        (["--depths", "2,2"], "--depths must not contain duplicate depths"),
        (["--depths", "2,0"], "--depths must contain only positive depths"),
        (["--depths", "2,x"], "--depths must contain integers"),
    ],
)
def test_cli_rejects_invalid_sweep_before_writing(tmp_path, monkeypatch, capsys, arguments, message):
    from experiments import dropout_transfer

    out = tmp_path / "dropout"
    monkeypatch.setattr(sys, "argv", ["dropout_transfer", "grid", "--out", str(out), *arguments])

    with pytest.raises(SystemExit) as exc:
        dropout_transfer.main()

    assert exc.value.code == 2
    assert message in capsys.readouterr().err
    assert not out.exists()


def test_cli_module_rejects_zero_epochs_before_writing(tmp_path):
    out = tmp_path / "dropout"
    command = [sys.executable, "-m", "experiments.dropout_transfer", "grid",
               "--out", str(out), "--epochs", "0"]

    completed = subprocess.run(command, capture_output=True, text=True, timeout=30)

    assert completed.returncode == 2
    assert "--epochs must be positive" in completed.stderr
    assert not out.exists()
