import json
import os
import socket

import pyarrow.parquet as pq
import pytest

from experiments.release import dryrun, preprocess, sweep

pytestmark = pytest.mark.slow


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
    finished = {}
    for path in (root / "runs").glob("smoke-*/final.json"):
        final = json.loads(path.read_text())
        finished[(final["arch"], final["arm"], final["width"])] = (final["finished"], final["steps"])
    for arch in ("llama", "deepseek"):
        for arm in ("sp", "mup", "engine"):
            assert finished[(arch, arm, 64)] == (True, dryrun.STEPS)
    assert all(codes == [0] for name, codes in report["exits"].items() if name.startswith("smoke-"))


def test_stop_resume_is_bitwise_and_passes_gate_1a3(dry):
    root, report = dry
    for arch in ("llama", "deepseek"):
        for mode in ("det", "bf16"):
            stopped = f"gpuresume-{arch}-{mode}-stop"
            assert report["exits"][stopped] == [3, 0]
            full = dryrun.records(root, f"gpuresume-{arch}-{mode}-full")
            assert full and dryrun.records(root, stopped) == full
    assert report["gates"]["1a"]["1a.3 GPU resume"] == "PASS"


def _deduplicated(records):
    return [record for index, record in enumerate(records) if index == 0 or record != records[index - 1]]


def test_hard_kill_resume_repeats_only_the_records_after_its_checkpoint(dry):
    root, report = dry
    for arch in ("llama", "deepseek"):
        assert report["exits"][f"dryrun-kill-{arch}"] == [dryrun.KILLED, 0]
        killed = dryrun.records(root, f"dryrun-kill-{arch}")
        full = dryrun.records(root, f"smoke-{arch}-sp-d64-L2-lr-10.0-s1-B8")
        assert _deduplicated(killed) == full


@pytest.mark.xfail(
    strict=True,
    reason="train.py re-logs the records between the last checkpoint and a hard kill (fix in flight in train.py)",
)
def test_hard_kill_resume_is_bitwise(dry):
    _, report = dry
    assert report["resume"] == {"llama": True, "deepseek": True}


def test_advance_plans_the_first_landscape_grid(dry):
    _, report = dry
    assert report["advance"]["state"] == "submit"
    assert report["advance"]["phase"] == "grid"


def test_collect_reports_every_gate_with_its_status(dry):
    root, report = dry
    assert report["gates"]["1a"] == {
        "1a.1 coordinates": "MISSING",    # coord.py is too slow on CPU at its widths
        "1a.2 tiny landscape": "MISSING",    # one curve per architecture of the 126-run matrix
        "1a.3 GPU resume": "PASS",
    }
    assert report["gates"]["1b"] == dict.fromkeys(
        ("1b.1 environment", "1b.2 throughput", "1b.3 requeue", "1b.4 data order"), "MISSING"
    )
    assert report["gates"]["2"] == dict.fromkeys(
        ("2.1 engine optimum fixed", "2.2 parity", "2.3 transfer", "2.4 beta control", "2.5 stability"), "MISSING"
    )
    planned = {row["name"] for row in sweep.generate("small", "smoke", "tiny", root / "absent")}
    curves = {name: codes for name, codes in report["exits"].items() if name in planned}
    assert len(curves) == 2 * dryrun.TINY_LRS and all(codes == [0] for codes in curves.values())
    output = root / "collect" / "1a"
    for arch in ("llama", "deepseek"):
        assert any(output.glob(f"landscape-smoke-{arch}-engine-*.png"))
    for stage in ("1a", "1b", "2"):
        assert (root / "collect" / f"{stage}.tar.gz").exists()
