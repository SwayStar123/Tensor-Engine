import sys

import pytest


def rejected_stderr(main, argv, monkeypatch, capsys):
    """Run an argparse entry point in-process; assert it exits with status 2 and return its stderr."""
    monkeypatch.setattr(sys, "argv", ["prog", *argv])
    with pytest.raises(SystemExit) as exit_info:
        main()
    assert exit_info.value.code == 2
    return capsys.readouterr().err
