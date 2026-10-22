import json
import math
import csv
import pytest
import torch

from experiments.models.deepseek import DeepSeekV41, Dims
from experiments.models.llama import Llama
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


@pytest.mark.parametrize("arch", ["llama", "deepseek"])
def test_parameter_estimate_is_exact_model_count(arch):
    width, depth, vocab, experts = 128, 2, 320, 4
    if arch == "llama":
        model = Llama(width, depth, vocab, 128, head_dim=64)
    else:
        model = DeepSeekV41(
            width, depth, experts, vocab=vocab,
            dims=Dims(**sweep.DEEPSEEK_DIMS),
        )
    assert sweep._estimate_params(arch, width, depth, vocab, experts) == sum(
        parameter.numel() for parameter in model.parameters()
    )


def test_medium_target_resources_follow_time_and_parallel_rules():
    llama = sweep.base_config("medium", "T", "llama", "engine", 2048, 24, -8, 1)
    deepseek = sweep.base_config("medium", "T", "deepseek", "engine", 1536, 6, -8, 1)
    assert llama["nodes"] == 4
    assert deepseek["nodes"] == 2
    assert llama["parallel"] == "ddp"
    assert deepseek["parallel"] == "ddp"


def test_bench_has_three_micro_batches_per_release_shape(tmp_path):
    rows = sweep.generate("medium", "1b", "bench", tmp_path)
    identities = [
        tuple(row[key] for key in (
            "arch", "width", "depth", "experts", "batch_seqs", "nodes",
            "parallel", "micro_seqs", "act_ckpt",
        ))
        for row in rows
    ]
    assert len(identities) == len(set(identities))
    assert all(row["tokens"] == 60 * row["batch_seqs"] * row["seq"] for row in rows)
    shape = next(row for row in rows if row["planned_stage"] == "P" and row["arch"] == "llama")
    estimate = sweep.base_config("medium", "P", "llama", "engine", shape["width"], shape["depth"], -8, 1)["micro_seqs"]
    assert sorted(
        row["micro_seqs"] for row in rows
        if sweep.shape_key(row) == sweep.shape_key(shape)
    ) == sorted(value for value in (estimate, estimate // 2, estimate // 4) if value >= 1)
    assert all(row["stage"] == "bench" and f"micro{row['micro_seqs']}" in row["name"] for row in rows)
    targets = {(row["arch"], row["width"], row["depth"]) for row in rows if row["planned_stage"] == "T"}
    assert targets == {("llama", 2048, 24), ("deepseek", 1536, 6)}
    assert (
        sweep.generate("small", "requeue", "requeue", tmp_path)[0]["name"]
        == "requeue-llama"
    )


def test_target_center_is_architecture_specific():
    rows = []
    for arch, optima in (("llama", (-10.0, -9.0)), ("deepseek", (-9.0, -10.0))):
        for width, optimum in zip((256, 512), optima):
            for lr in (-10.5, -10.0, -9.5, -9.0, -8.5):
                loss = (lr - optimum) ** 2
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
        config = sweep.base_config("small", "W", "llama", "sp", 256, 8, lr, 1)
        (d / "final.json").write_text(
            json.dumps(
                {
                    **config,
                    "config": config,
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


def test_duration_followups_preserve_each_curve_identity(tmp_path):
    configs = sweep.generate("small", "D", "grid", tmp_path / "runs")
    for config in configs:
        optimum = -10.5 + 0.5 * math.log2(config["duration_factor"])
        _write_run(tmp_path, {**config, "val_loss": (config["log2_lr"] - optimum) ** 2})
    followups = sweep.generate("small", "D", "seeds", tmp_path / "runs")
    llama_sp = [row for row in followups if row["arch"] == "llama" and row["arm"] == "sp"]
    assert sorted({row["duration_factor"] for row in llama_sp}) == [0.25, 1.0, 4.0]
    for row in llama_sp:
        assert row["tokens"] == row["reference"]["tokens"]
        center = -10.5 + 0.5 * math.log2(row["duration_factor"])
        assert row["log2_lr"] in {center - 0.5, center, center + 0.5}


def test_identity_requires_embedded_fields_and_distinguishes_beta_control():
    config = sweep.base_config("small", "T", "llama", "engine", 1024, 16, -8, 1)
    normal = analyze.ExperimentIdentity.from_row({**config, "config": config})
    held = {**config, "engine_hold_betas": True}
    assert analyze.ExperimentIdentity.from_row({**held, "config": held}) != normal
    missing = dict(config)
    missing.pop("duration_factor")
    with pytest.raises(ValueError, match="duration_factor"):
        analyze.ExperimentIdentity.from_row({**missing, "config": missing})
    with pytest.raises(ValueError, match="disagrees"):
        analyze.ExperimentIdentity.from_row({**config, "gauge": "unit", "config": config})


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


def _write_run(root, row, events=()):
    config = {
        "stage": row.get("stage", "smoke"),
        "arch": row.get("arch", "llama"),
        "arm": row.get("arm", "engine"),
        "width": row.get("width", 64),
        "depth": row.get("depth", 2),
        "experts": row.get("experts", 0),
        "tokens": row.get("tokens", 1),
        "batch_seqs": row.get("batch_seqs", 1),
        "gauge": row.get("gauge", "mup"),
        "role_lr": row.get("role_lr", {}),
        "engine_hold_betas": row.get("engine_hold_betas", False),
        "transfer_source": row.get("transfer_source", ""),
        "duration_factor": row.get("duration_factor", 1.0),
        "reference": row.get("reference", {"batch_seqs": row.get("batch_seqs", 1), "tokens": row.get("tokens", 1)}),
    }
    row = {**row, "config": config}
    path = root / "runs" / row["name"]
    path.mkdir(parents=True, exist_ok=True)
    (path / "final.json").write_text(json.dumps(row))
    (path / "log.jsonl").write_text(
        "".join(json.dumps(event) + "\n" for event in events)
    )


def _gate_status(stage, root, number):
    rows, _ = collect.gate_rows(stage, root)
    return next(status for gate, _, status in rows if gate.startswith(number))


def test_gate_1a1_pass_fail_and_missing(tmp_path):
    assert _gate_status("1a", tmp_path, "1a.1") == "MISSING"
    for arch in ("llama", "deepseek"):
        path = tmp_path / "coord" / f"{arch}.json"
        path.parent.mkdir(exist_ok=True)
        path.write_text(
            json.dumps(
                {
                    "passed": True,
                    "conformance_failures": [],
                    "criteria": [{"passed": True}],
                }
            )
        )
    assert _gate_status("1a", tmp_path, "1a.1") == "PASS"
    (tmp_path / "coord" / "llama.json").write_text(json.dumps({"passed": False}))
    assert _gate_status("1a", tmp_path, "1a.1") == "FAIL"


def test_gate_1a2_pass_fail_duplicate_and_missing(tmp_path):
    assert _gate_status("1a", tmp_path, "1a.2") == "MISSING"
    for row in sweep.generate("small", "smoke", "tiny", tmp_path / "absent"):
        _write_run(tmp_path, {**row, "finished": True, "val_loss": 1.0})
    output = tmp_path / "analysis" / "small"
    output.mkdir(parents=True)
    for arch in ("llama", "deepseek"):
        (output / f"landscape-smoke-{arch}-fixture.png").write_bytes(b"png")
    assert _gate_status("1a", tmp_path, "1a.2") == "PASS"
    duplicate = next((tmp_path / "runs").iterdir())
    copied = json.loads((duplicate / "final.json").read_text())
    copied_path = tmp_path / "runs" / "duplicate-directory"
    copied_path.mkdir()
    (copied_path / "final.json").write_text(json.dumps(copied))
    (copied_path / "log.jsonl").write_text("")
    assert _gate_status("1a", tmp_path, "1a.2") == "FAIL"


def test_gate_1a3_exact_and_bf16_tolerances(tmp_path):
    assert _gate_status("1a", tmp_path, "1a.3") == "MISSING"
    for arch in ("llama", "deepseek"):
        for mode in ("det", "bf16"):
            events = ({"kind": "train", "step": 1, "loss": 2.0},)
            for kind in ("full", "stop"):
                name = f"gpuresume-{arch}-{mode}-{kind}"
                _write_run(tmp_path, {"name": name, "finished": True}, events)
    assert _gate_status("1a", tmp_path, "1a.3") == "PASS"
    path = tmp_path / "runs" / "gpuresume-llama-bf16-stop" / "log.jsonl"
    path.write_text(
        json.dumps({"kind": "train", "step": 1, "loss": 2.0 * (1 + 0.9e-3)}) + "\n"
    )
    assert _gate_status("1a", tmp_path, "1a.3") == "PASS"
    path.write_text(
        json.dumps({"kind": "train", "step": 1, "loss": 2.0 * (1 + 1.1e-3)}) + "\n"
    )
    assert _gate_status("1a", tmp_path, "1a.3") == "FAIL"


def _environment_payload():
    return {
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
        "trace": {arch: {"issues": []} for arch in ("llama", "deepseek")},
        "passed": True,
    }


def test_gate_1b1_pass_fail_and_missing(tmp_path):
    assert _gate_status("1b", tmp_path, "1b.1") == "MISSING"
    (tmp_path / "check_env.json").write_text(json.dumps(_environment_payload()))
    assert _gate_status("1b", tmp_path, "1b.1") == "PASS"
    payload = _environment_payload()
    payload["gpus_per_node"] = 3
    (tmp_path / "check_env.json").write_text(json.dumps(payload))
    assert _gate_status("1b", tmp_path, "1b.1") == "FAIL"


def _write_bench_matrix(root):
    for config in sweep.generate("small", "1b", "bench", root / "absent"):
        row = {
            **config,
            "finished": True,
            "steps": 60,
            "tokens_per_s": 10.0,
            "mfu": 0.2,
            "max_mem_gb": 80.0,
        }
        if row["arch"] == "deepseek":
            row.update(sparse_tokens_per_s=8.0, dense_tokens_per_s=2.0)
        _write_run(root, row)


def test_gate_1b2_pass_fail_and_missing(tmp_path):
    assert _gate_status("1b", tmp_path, "1b.2") == "MISSING"
    _write_bench_matrix(tmp_path)
    assert _gate_status("1b", tmp_path, "1b.2") == "PASS"
    path = next(
        path for path in (tmp_path / "runs").glob("*/final.json")
        if json.loads(path.read_text()).get("bench")
    )
    victim = json.loads(path.read_text())
    for candidate in (tmp_path / "runs").glob("*/final.json"):
        row = json.loads(candidate.read_text())
        if sweep.shape_key(row) == sweep.shape_key(victim):
            row.update(finished=False, oom=True)
            candidate.write_text(json.dumps(row))
    assert _gate_status("1b", tmp_path, "1b.2") == "FAIL"


def test_collect_picks_largest_safe_micro_and_writes_calibration(tmp_path, monkeypatch):
    _write_bench_matrix(tmp_path)
    rows = list((tmp_path / "runs").glob("*/final.json"))
    victim = json.loads(rows[0].read_text())
    same_shape = []
    for path in rows:
        row = json.loads(path.read_text())
        if sweep.shape_key(row) == sweep.shape_key(victim):
            same_shape.append((path, row))
    largest_path, largest = max(same_shape, key=lambda item: item[1]["micro_seqs"])
    largest["max_mem_gb"] = 89.0
    largest_path.write_text(json.dumps(largest))
    monkeypatch.setattr(analyze, "plot_landscapes", lambda _rows, _output: None)
    collect.collect("1b", tmp_path)
    calibration = json.loads((tmp_path / "calibration" / "micro.json").read_text())
    expected = max(row["micro_seqs"] for _, row in same_shape if row is not largest)
    assert calibration[sweep.shape_key(victim)] == expected


def test_sweep_consumes_calibration_and_rejects_missing_shape(tmp_path, monkeypatch):
    monkeypatch.setenv("RELEASE_ROOT", str(tmp_path))
    config = sweep.base_config("small", "W", "llama", "engine", 256, 8, -8, 1)
    path = tmp_path / "calibration" / "micro.json"
    path.parent.mkdir()
    path.write_text(json.dumps({sweep.shape_key(config): 1}))
    with pytest.raises(ValueError, match="lacks shape"):
        sweep.generate("small", "W", "grid", tmp_path / "results")
    path.write_text(json.dumps({
        sweep.shape_key(row): 1
        for row in sweep.generate("small", "1b", "bench", tmp_path / "results")
    }))
    rows = sweep.generate("small", "W", "grid", tmp_path / "results")
    assert all(row["micro_seqs"] == 1 for row in rows)


def test_gate_1b3_matching_and_mismatching_resume(tmp_path):
    assert _gate_status("1b", tmp_path, "1b.3") == "MISSING"
    row = {"name": "requeue-llama", "finished": True, "batch_seqs": 2, "seq": 4}
    events = (
        {"kind": "ckpt", "reason": "stop", "step": 3},
        {"kind": "start", "resumed_from": 3},
        {"kind": "train", "step": 4, "tokens": 32},
    )
    _write_run(tmp_path, row, events)
    assert _gate_status("1b", tmp_path, "1b.3") == "PASS"
    _write_run(
        tmp_path,
        row,
        (
            {"kind": "ckpt", "reason": "stop", "step": 3},
            {"kind": "start", "resumed_from": 2},
            {"kind": "train", "step": 4, "tokens": 32},
        ),
    )
    assert _gate_status("1b", tmp_path, "1b.3") == "FAIL"


def test_gate_1b4_rank_order_pass_fail_and_missing(tmp_path):
    assert _gate_status("1b", tmp_path, "1b.4") == "MISSING"
    row = {"name": "order", "finished": True}
    event = {
        "kind": "data",
        "ranks": ["rank-0", "rank-1"],
        "expected": ["rank-0", "rank-1"],
    }
    _write_run(tmp_path, row, (event,))
    assert _gate_status("1b", tmp_path, "1b.4") == "PASS"
    event["ranks"] = ["rank-0", "wrong-rank"]
    _write_run(tmp_path, row, (event,))
    assert _gate_status("1b", tmp_path, "1b.4") == "FAIL"


@pytest.mark.parametrize(
    "variant,dw,target",
    [
        ("small", 1_050_000_000, (1024, 16)),
        ("medium", 2_100_000_000, (2048, 24)),
    ],
)
def test_exact_llama_grid_and_target_matrices(tmp_path, variant, dw, target):
    grid = sweep.generate(variant, "W", "grid", tmp_path)
    actual = {
        (
            r["stage"],
            r["arch"],
            r["arm"],
            r["width"],
            r["depth"],
            r["tokens"],
            r["log2_lr"],
            r["seed"],
        )
        for r in grid
        if r["arch"] == "llama"
    }
    expected = {
        ("W", "llama", arm, width, 8, dw, center + offset, 1)
        for arm, center in (("sp", -10), ("mup", -10), ("engine", -8))
        for width in (256, 512, 1024, 2048)
        for offset in (-1.5, -1, -0.5, 0, 0.5, 1, 1.5)
    }
    assert actual == expected
    results = []
    for arch in ("llama", "deepseek"):
        for width in (256, 512, 1024, 2048):
            for lr in (-12, -11.5, -11, -10.5, -10, -9.5):
                results.append(
                    {
                        "name": f"w-{arch}-{width}-{lr}",
                        "stage": "W",
                        "arch": arch,
                        "arm": "sp",
                        "width": width,
                        "depth": 8 if arch == "llama" else 2,
                        "seed": 1,
                        "log2_lr": lr,
                        "val_loss": (lr + 10 + 0.5 * math.log2(width / 256)) ** 2,
                        "nonembedding_params": width * width,
                        "finished": True,
                    }
                )
        for arm, lr in (("sp", -10), ("mup", -10), ("engine", -8)):
            results.append(
                {
                    "name": f"p-{arch}-{arm}",
                    "stage": "P",
                    "arch": arch,
                    "arm": arm,
                    "width": 512,
                    "depth": 8 if arch == "llama" else 2,
                    "seed": 1,
                    "log2_lr": lr,
                    "val_loss": 1,
                    "finished": True,
                }
            )
    for row in results:
        _write_run(tmp_path, row)
    target_rows = [
        r
        for r in sweep.generate(variant, "T", "target", tmp_path / "runs")
        if r["arch"] == "llama"
    ]
    target_tokens = 20 * sweep._estimate_params("llama", *target)
    actual_target = {
        (
            r["stage"],
            r["arch"],
            r["arm"],
            r["width"],
            r["depth"],
            r["tokens"],
            r["log2_lr"],
            r["seed"],
        )
        for r in target_rows
    }
    expected_target = {
        ("T", "llama", "sp", *target, target_tokens, lr, 1)
        for lr in (-12.5, -12, -11.5, -11, -10.5)
    }
    expected_target |= {
        ("T", "llama", "engine", *target, target_tokens, -8, seed) for seed in (1, 2, 3)
    }
    expected_target |= {
        ("T", "llama", "sp", *target, target_tokens, -10, 1),
        ("T", "llama", "mup", *target, target_tokens, -10, 1),
    }
    assert actual_target == expected_target


def _stage2_fixture(root, engine_drift=0.0):
    for arch in ("llama", "deepseek"):
        for arm in ("sp", "engine"):
            for width in (256, 512, 1024, 2048):
                optimum = (
                    (-10 - 0.5 * math.log2(width / 256))
                    if arm == "sp"
                    else (-8 + engine_drift * math.log2(width / 256))
                )
                for seed in (1, 2, 3):
                    for offset in (-0.5, 0, 0.5):
                        lr = optimum + offset
                        name = f"W-{arch}-{arm}-{width}-{lr}-{seed}"
                        _write_run(
                            root,
                            {
                                "name": name,
                                "stage": "W",
                                "arch": arch,
                                "arm": arm,
                                "width": width,
                                "depth": 8 if arch == "llama" else 2,
                                "tokens": 1_050_000_000,
                                "batch_seqs": 256,
                                "seed": seed,
                                "log2_lr": lr,
                                "val_loss": 1 + offset * offset,
                                "finished": True,
                            },
                        )
        for arm, base in (("engine", 1.0), ("sp", 1.001)):
            for seed in (1, 2, 3):
                _write_run(
                    root,
                    {
                        "name": f"T-{arch}-{arm}-{seed}",
                        "stage": "T",
                        "arch": arch,
                        "arm": arm,
                        "width": 1024,
                        "depth": 4,
                        "tokens": 100,
                        "batch_seqs": 256,
                        "seed": seed,
                        "log2_lr": -8,
                        "test_loss": base + seed * 0.001,
                        "finished": True,
                    },
                )
        _write_run(
            root,
            {
                "name": f"T-{arch}-beta",
                "stage": "T",
                "arch": arch,
                "arm": "engine",
                "width": 1024,
                "depth": 4,
                "tokens": 100,
                "batch_seqs": 256,
                "seed": 1,
                "log2_lr": -8,
                "test_loss": 1.0,
                "engine_hold_betas": True,
                "finished": True,
            },
        )
    (root / "gpt2_reference.json").write_text(json.dumps({"test_loss": 2.0}))
    _write_run(
        root,
        {
            "name": "parity",
            "stage": "parity",
            "arch": "llama",
            "arm": "sp",
            "width": 768,
            "depth": 12,
            "tokens": 10_000,
            "batch_seqs": 512,
            "seed": 1,
            "log2_lr": -10,
            "test_loss": 1.5,
            "finished": True,
        },
    )


def test_stage2_gates_pass_fail_missing_duplicate_and_divergence(tmp_path):
    assert [_gate_status("2", tmp_path, f"2.{i}") for i in range(1, 6)] == [
        "MISSING"
    ] * 5
    _stage2_fixture(tmp_path)
    assert [_gate_status("2", tmp_path, f"2.{i}") for i in range(1, 6)] == [
        "PASS", "PASS", "PASS", "PASS", "MISSING"
    ]
    victim = tmp_path / "runs" / "W-llama-engine-256--8.0-1" / "final.json"
    saved = victim.read_text()
    victim.unlink()
    assert _gate_status("2", tmp_path, "2.1") == "MISSING"
    assert _gate_status("2", tmp_path, "2.5") == "MISSING"
    victim.write_text(saved)
    row = json.loads(victim.read_text())
    row["name"] = "duplicate"
    _write_run(tmp_path, row)
    assert _gate_status("2", tmp_path, "2.1") == "FAIL"
    assert _gate_status("2", tmp_path, "2.5") == "MISSING"

    duplicate = tmp_path / "runs" / "duplicate"
    for path in duplicate.iterdir():
        path.unlink()
    duplicate.rmdir()
    neighbour = tmp_path / "runs" / "W-llama-engine-256--7.5-1" / "final.json"
    row = json.loads(neighbour.read_text())
    row["val_loss"] = None
    neighbour.write_text(json.dumps(row))
    assert _gate_status("2", tmp_path, "2.5") == "MISSING"
    assert any(r.get("name") == row["name"] for r in analyze.load_runs(tmp_path))


def _save_generated(root, configs, engine_drift=0.0):
    for config in configs:
        lr = config["log2_lr"]
        if config["arm"] == "sp":
            optimum = -10 - 0.5 * math.log2(config["width"] / 256)
        else:
            optimum = -8 + engine_drift * math.log2(config["width"] / 256)
        row = {
            **config,
            "val_loss": 1 + 0.2 * (lr - optimum) ** 2 + (
                math.log2(config["role_lr"][config["scan_role"]]) ** 2
                if config.get("scan_role") else 0
            ),
            "test_loss": 1 + 0.2 * (lr - optimum) ** 2,
            "finished": True,
            "nonembedding_params": config["width"] ** 2 * config["depth"],
        }
        _write_run(root, row)


def _synthetic_small_run(root, engine_drift=0.0):
    for stage in ("W", "L", "D", "P"):
        _save_generated(
            root, sweep.generate("small", stage, "grid", root / "runs"), engine_drift
        )
        _save_generated(
            root, sweep.generate("small", stage, "extend", root / "runs"), engine_drift
        )
        _save_generated(
            root, sweep.generate("small", stage, "seeds", root / "runs"), engine_drift
        )
    _save_generated(
        root, sweep.generate("small", "T", "target", root / "runs"), engine_drift
    )
    _save_generated(
        root, sweep.generate("small", "T", "target-seeds", root / "runs"), engine_drift
    )
    _save_generated(
        root, sweep.generate("small", "T", "parity", root / "runs"), engine_drift
    )
    _save_generated(
        root, sweep.generate("small", "X", "xglobal", root / "runs"), engine_drift
    )
    for _ in range(5):
        generated = sweep.generate("small", "X", "xroles", root / "runs")
        assert {row["scan_role"] for row in generated} == {
            ("in", "hidden", "write", "out", "vector")[_]
        }
        _save_generated(root, generated, engine_drift)
    _save_generated(
        root, sweep.generate("small", "X", "xfinal", root / "runs"), engine_drift
    )
    _save_generated(
        root, sweep.generate("small", "X", "xtransfer", root / "runs"), engine_drift
    )
    _save_generated(
        root, sweep.generate("small", "X", "xtransfer-seeds", root / "runs"), engine_drift
    )
    _save_generated(
        root, sweep.generate("small", "XT", "xtarget", root / "runs"), engine_drift
    )


def test_stage2_analysis_dry_run_and_planted_drift(tmp_path):
    _synthetic_small_run(tmp_path)
    analyze.main(["--root", str(tmp_path), "--variant", "small"])
    output = collect.collect("2", tmp_path)
    assert _gate_status("2", tmp_path, "2.1") == "PASS"
    with (tmp_path / "analysis" / "small" / "optima.csv").open() as stream:
        optima = list(csv.DictReader(stream))
    width_rows = [
        row for row in optima if row["stage"] == "W" and row["arch"] == "llama"
    ]
    engine = sorted(
        (int(row["width"]), float(row["log2_lr_optimum"]))
        for row in width_rows
        if row["arm"] == "engine"
    )
    sp = sorted(
        (int(row["width"]), float(row["log2_lr_optimum"]))
        for row in width_rows
        if row["arm"] == "sp"
    )
    assert [value for _, value in engine] == pytest.approx([-8, -8, -8, -8], abs=0.05)
    assert analyze.drift_slope(*zip(*engine)) == pytest.approx(0, abs=0.05)
    assert analyze.drift_slope(*zip(*sp)) == pytest.approx(-0.5, abs=0.05)
    analysis = tmp_path / "analysis" / "small"
    assert (analysis / "transfer.md").read_text().startswith("# Transfer")
    assert (analysis / "exploratory.md").read_text().startswith("# Exploratory")
    for arch in ("llama", "deepseek"):
        plots = list(output.glob(f"landscape-*-{arch}-*.png"))
        assert plots and all(path.stat().st_size > 0 for path in plots)

    drifting = tmp_path / "drifting"
    _synthetic_small_run(drifting, engine_drift=0.3)
    assert _gate_status("2", drifting, "2.1") == "FAIL"
