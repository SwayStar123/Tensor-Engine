import os
import socket
import pytest
from experiments.release import dryrun, sweep


def test_offline_guard_refuses_internet_connections():
    with dryrun.offline():
        assert os.environ["HF_HUB_OFFLINE"] == "1"
        with pytest.raises(ConnectionRefusedError, match="dry run is offline"):
            socket.create_connection(("127.0.0.1", 9))


def test_only_a_root_the_dry_run_marked_shrinks_its_stage_1a_runs(tmp_path):
    """An unmarked root registers its configs unchanged; a marker the dry run did not write for that root (a stray file,
    a copied directory's) raises rather than shrink a real root's runs."""
    configs = {"run": object()}
    phase = next(iter(sweep.DIAGNOSTIC_PHASES["smoke"]))
    assert sweep.at_root(tmp_path, "variant", phase, configs) is configs
    (tmp_path / sweep.DRYRUN).touch()
    with pytest.raises(ValueError, match="was not written by a dry run"):
        sweep.at_root(tmp_path, "variant", phase, configs)
    (tmp_path / "elsewhere").mkdir()
    sweep.mark_dry(tmp_path / "elsewhere")
    (tmp_path / sweep.DRYRUN).write_text((tmp_path / "elsewhere" / sweep.DRYRUN).read_text())     # a copied marker
    with pytest.raises(ValueError, match="was not written by a dry run"):
        sweep.at_root(tmp_path, "variant", phase, configs)


def test_a_dry_run_root_is_cleared_for_a_rerun_but_a_foreign_directory_is_refused(tmp_path):
    root = tmp_path / "root"
    dryrun._fresh_root(root)
    (root / "source").mkdir()
    (root / "source" / "file").write_text("x")
    (root / "dryrun.json").write_text("{}")
    dryrun._fresh_root(root)
    assert [path.name for path in root.iterdir()] == [sweep.DRYRUN]
    foreign = tmp_path / "foreign"
    foreign.mkdir()
    (foreign / "keep.txt").write_text("mine")
    with pytest.raises(ValueError, match="not created by a dry run"):
        dryrun._fresh_root(foreign)
    assert [path.name for path in foreign.iterdir()] == ["keep.txt"]
