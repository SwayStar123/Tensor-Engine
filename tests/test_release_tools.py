import json
import math
import pytest
import torch

from experiments.release import (
    analyze,
    collect,
    gpt2_reference,
    pack,
    preprocess,
    sweep,
)


def test_preprocess_shards_and_verify(tmp_path):
    docs = [("0", "abc"), ("1", "defgh")]
    manifest = preprocess.encode_documents(
        docs,
        lambda text: list(text.encode()),
        tmp_path,
        tokenizer="bytes",
        vocab=256,
        eos=256,
        shard_tokens=4,
    )
    manifest["source"] = {"dataset": "text", "config": None, "files": []}
    (tmp_path / "manifest.json").write_text(json.dumps(manifest))
    assert preprocess.verify(tmp_path)
    shard = next(tmp_path.glob("*.bin"))
    content = bytearray(shard.read_bytes())
    content[0] ^= 1
    shard.write_bytes(content)
    assert not preprocess.verify(tmp_path)


def test_sweep_grid_and_reference():
    rows = sweep.generate("medium", "W", "grid", "/does/not/exist")
    curve = [
        r
        for r in rows
        if r["arch"] == "llama" and r["arm"] == "engine" and r["width"] == 256
    ]
    assert [r["log2_lr"] for r in curve] == [-9.5, -9, -8.5, -8, -7.5, -7, -6.5]
    assert all(
        r["reference"] == {"batch_seqs": 256, "tokens": 2_100_000_000} for r in curve
    )


def test_tiny_grid_and_pack_decision(tmp_path):
    rows = sweep.generate("small", "smoke", "tiny", tmp_path)
    assert len(rows) == 126
    curve = [
        row
        for row in rows
        if row["arch"] == "deepseek" and row["arm"] == "mup" and row["width"] == 512
    ]
    assert [row["log2_lr"] for row in curve] == [-11.5, -11, -10.5, -10, -9.5, -9, -8.5]
    task_list = tmp_path / "tasks.list"
    task_list.write_text("# note\nfirst\n\nsecond\nthird\n")
    assert pack.commands(task_list, 1, 2) == [(5, "third")]
    assert pack.outcome([0, 3]) == "requeue"
    assert pack.outcome([0, 7]) == "failed"


def test_collect_reports_pass_fail_and_missing(tmp_path, monkeypatch):
    (tmp_path / "coord").mkdir()
    (tmp_path / "coord" / "llama.json").write_text(json.dumps({"passed": True}))
    (tmp_path / "coord" / "deepseek.json").write_text(json.dumps({"passed": False}))
    monkeypatch.setattr(analyze, "plot_landscapes", lambda _rows, _output: None)
    output = collect.collect("1a", tmp_path)
    summary = (output / "summary.md").read_text()
    assert "1a.1 coordinates" in summary and "**FAIL**" in summary
    assert "1a.2 tiny landscape" in summary and "**MISSING**" in summary
    assert (tmp_path / "collect" / "1a.tar.gz").exists()
    (tmp_path / "check_env.json").write_text("{}")
    rows, _ = collect.gate_rows("1b", tmp_path)
    assert rows[0][2] == "FAIL"


def test_environment_gate_validates_payload(tmp_path):
    payload = {
        "torch": "2.9",
        "cuda": "13",
        "nccl": "2.27",
        "world": 8,
        "nodes": 2,
        "gpus_per_node": 4,
        "bf16": True,
        "flash_sdpa": True,
        "allreduce": True,
        "compile": {"llama": True, "deepseek": True},
        "trace": {
            "llama": {"seconds": 1.0, "issues": []},
            "deepseek": {"seconds": 2.0, "issues": []},
        },
        "passed": True,
    }
    (tmp_path / "check_env.json").write_text(json.dumps(payload))
    rows, _ = collect.gate_rows("1b", tmp_path)
    assert rows[0][2] == "PASS"
    payload["trace"]["deepseek"]["issues"] = ["unsupported op"]
    (tmp_path / "check_env.json").write_text(json.dumps(payload))
    rows, _ = collect.gate_rows("1b", tmp_path)
    assert rows[0][2] == "FAIL"


def test_duration_parity_smoke_and_requeue_matrices(tmp_path):
    duration = sweep.generate("small", "D", "grid", tmp_path)
    llama_engine = [
        row for row in duration if row["arch"] == "llama" and row["arm"] == "engine"
    ]
    assert {
        (row["duration_factor"], row["tokens"] / row["reference"]["tokens"])
        for row in llama_engine
    } == {
        (0.25, 1.0),
        (1.0, 1.0),
        (4.0, 1.0),
    }
    parity = sweep.generate("small", "T", "parity", tmp_path)
    assert [
        (row["arch"], row["width"], row["depth"], row["batch_seqs"], row["tokens"])
        for row in parity
    ] == [("llama", 768, 12, 512, 10_000_000_000)]
    smoke = sweep.generate("small", "smoke", "smoke", tmp_path)
    assert all(
        row["head_dim"] == 16 and row["batch_seqs"] == 8 and row["micro_seqs"] == 4
        for row in smoke
    )
    assert (
        sweep.generate("small", "requeue", "requeue", tmp_path)[0]["name"]
        == "requeue-llama"
    )


def test_target_center_is_architecture_specific():
    rows = []
    for arch, losses in (("llama", ((1, 3), (3, 1))), ("deepseek", ((3, 1), (1, 3)))):
        for width, pair in zip((256, 512), losses):
            for lr, loss in zip((-10.0, -9.0), pair):
                rows.append(
                    {
                        "stage": "W",
                        "arch": arch,
                        "arm": "sp",
                        "seed": 1,
                        "width": width,
                        "log2_lr": lr,
                        "val_loss": loss,
                        "nonembedding_params": width * width,
                    }
                )
    assert sweep.target_sp_center(rows, "llama") > sweep.target_sp_center(
        rows, "deepseek"
    )


def test_extend_edge_and_seed_neighbours(tmp_path):
    for i, lr in enumerate((-10, -9.5, -9)):
        d = tmp_path / str(i)
        d.mkdir()
        (d / "final.json").write_text(
            json.dumps(
                {
                    "stage": "W",
                    "arch": "llama",
                    "arm": "sp",
                    "width": 256,
                    "depth": 8,
                    "seed": 1,
                    "log2_lr": lr,
                    "val_loss": lr + 11,
                }
            )
        )
    extended = sweep.generate("small", "W", "extend", tmp_path)
    assert [x["log2_lr"] for x in extended] == [-11, -10.5]
    seeds = sweep.generate("small", "W", "seeds", tmp_path)
    assert {(x["seed"], x["log2_lr"]) for x in seeds} == {
        (2, -10.5),
        (2, -10),
        (2, -9.5),
        (3, -10.5),
        (3, -10),
        (3, -9.5),
    }


def test_analysis_math_and_claim():
    assert analyze.parabola_optimum([-1, 0, 1], [4, 1, 2]) == pytest.approx(0.25)
    assert analyze.drift_slope([2, 4, 8], [1, 1.5, 2]) == pytest.approx(0.5)
    assert analyze.claim_verdict([1, 1.2, 1.1], [1.1, 1.2, 1.15])["matches"]
    assert not analyze.claim_verdict([2, 2.1, 2.05], [1, 1.1, 1.05])["matches"]


def test_gpt2_zero_checkpoint_loss():
    vocab, dim, seq = 7, 4, 3
    state = {
        "wte.weight": torch.zeros(vocab, dim),
        "wpe.weight": torch.zeros(seq, dim),
        "ln_f.weight": torch.ones(dim),
        "ln_f.bias": torch.zeros(dim),
    }
    inputs = torch.zeros((2, seq), dtype=torch.long)
    targets = torch.arange(6).reshape(2, seq) % vocab
    assert gpt2_reference.loss(state, inputs, targets, n_head=2) == pytest.approx(
        math.log(vocab)
    )
