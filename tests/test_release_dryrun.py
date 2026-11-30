import json
import os
import socket

import pyarrow.parquet as pq
import pytest

from experiments.release import dryrun, preprocess, sweep


@pytest.fixture(scope="module")
def dry(tmp_path_factory, one_thread):
    root = tmp_path_factory.mktemp("dryrun")
    with pytest.MonkeyPatch.context() as patch:
        patch.setenv("RELEASE_ROOT", str(root))
        return root, dryrun.run(root)


def test_offline_guard_refuses_internet_connections():
    with dryrun.offline():
        assert os.environ["HF_HUB_OFFLINE"] == "1"
        with pytest.raises(ConnectionRefusedError, match="dry run is offline"):
            socket.create_connection(("127.0.0.1", 9))


def test_download_selects_files_and_tokenized_shards_verify(dry):
    root, report = dry
    sources = json.loads((root / "source" / "sources.json").read_text())
    assert [entry["path"] for entry in sources["files"]] == [
        "sample/100BT/000_00000.parquet", "sample/100BT/001_00000.parquet"
    ]
    assert sources["tokenizer"]["path"] == "tokenizer.json"
    assert report["data"] == {"bytes": True, "gpt2": True}
    expected = {"train": 0, "val": 0, "test": 0}
    for entry in sources["files"]:
        table = pq.read_table(root / "source" / entry["path"], columns=["id", "text"]).to_pylist()
        for row in table:
            expected[preprocess._split(row["id"])] += len(row["text"].encode()) + 1    # bytes plus EOS
    for tokenizer in ("bytes", "gpt2"):
        data = root / "data" / tokenizer
        assert preprocess.verify(data)
        manifest = json.loads((data / "manifest.json").read_text())
        assert manifest["source"]["files"] == sources["files"]
        if tokenizer == "bytes":
            assert {split: sum(e["tokens"] for e in entries) for split, entries in manifest["splits"].items()} == expected


def test_every_arm_and_architecture_finishes(dry):
    root, report = dry
    smoke = [c for c in sweep.diagnostic_phase(root, "smoke") if c["ckpt_minutes"] != sweep.DRY_TIMER]
    finished = {}
    for config in smoke:
        final = json.loads((root / "runs" / config["name"] / "final.json").read_text())
        finished[(final["arch"], final["arm"], final["width"])] = (final["finished"], final["steps"])
        assert report["exits"][config["name"]] == [0]
    assert finished == {(arch, arm, 64): (True, sweep.DRY_STEPS)
                        for arch in ("llama", "deepseek") for arm in ("sp", "mup", "engine")}


def test_stop_resume_is_bitwise_and_passes_gate_1a3(dry):
    root, report = dry
    pairs = {}
    for config in sweep.diagnostic_phase(root, "gpuresume"):
        pairs.setdefault((config["arch"], config["deterministic"]), {})[bool(config["stop_at_step"])] = config["name"]
    assert set(pairs) == {(arch, det) for arch in ("llama", "deepseek") for det in (True, False)}
    for pair in pairs.values():
        stopped, uninterrupted = pair[True], pair[False]
        assert report["exits"][stopped] == [3, 0]
        full = dryrun.records(root, uninterrupted)
        assert full and dryrun.records(root, stopped) == full
    assert report["gates"]["1a"]["1a.3 GPU resume"] == "PASS"


def test_hard_kill_resume_equals_the_uninterrupted_run(dry):
    root, report = dry
    kills = [c for c in sweep.diagnostic_phase(root, "smoke") if c["ckpt_minutes"] == sweep.DRY_TIMER and c["arm"] == "sp"]
    assert sorted(c["arch"] for c in kills) == ["deepseek", "llama"]
    for name in (c["name"] for c in kills):
        assert report["exits"][name] == [dryrun.KILLED, 0]
        killed = dryrun.records(root, name)
        config = json.loads((root / "runs" / name / "config.json").read_text())
        timer = {"name": None, "ckpt_minutes": None}
        (twin,) = [    # the uninterrupted twin differs only in name and timer
            path.parent.name for path in (root / "runs").glob("*/config.json")
            if path.parent.name != config["name"] and {**json.loads(path.read_text()), **timer} == {**config, **timer}
        ]
        full = dryrun.records(root, twin)
        assert killed == full
    assert report["resume"] == {"llama": True, "deepseek": True}


def test_advance_plans_the_first_landscape_grid(dry):
    _, report = dry
    assert report["advance"]["state"] == "submit"
    assert report["advance"]["phase"] == "grid"


def test_collect_reports_every_gate_with_its_status(dry):
    root, report = dry
    assert report["gates"]["1a"] == {
        "1a.1 coordinates": "MISSING",    # coord.py is too slow on CPU at its widths
        "1a.2 tiny landscape": "MISSING",    # three points of one curve per architecture
        "1a.3 GPU resume": "PASS",
    }
    assert report["gates"]["1b"] == dict.fromkeys(
        ("1b.1 environment", "1b.2 throughput", "1b.3 requeue", "1b.4 data order"), "MISSING"
    )
    assert report["gates"]["2"] == dict.fromkeys(
        ("2.1 width transfer", "2.2 parity", "2.3 transfer", "2.4 beta control", "2.5 stability"), "MISSING"
    )
    planned = {row["name"] for row in sweep.diagnostic_phase(root, "tiny")}
    curves = {name: codes for name, codes in report["exits"].items() if name in planned}
    assert len(curves) == 2 * dryrun.TINY_LRS and all(codes == [0] for codes in curves.values())
    output = root / "collect" / "1a"
    for arch in ("llama", "deepseek"):
        assert any(output.glob(f"landscape-smoke-{arch}-engine-*.png"))
    for stage in ("1a", "1b", "2"):
        assert (root / "collect" / f"{stage}.tar.gz").exists()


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
