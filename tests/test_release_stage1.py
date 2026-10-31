import argparse
from datetime import timedelta
import json
from pathlib import Path

import pytest
import torch

from experiments.models.deepseek import DeepSeekV41, Dims, MoE, STREAMS
from experiments.release import check_env, collect, coord, sweep
from experiments.release.config import RunConfig
from tensor_engine.validate import Check


def _load_generated(tmp_path, config):
    path = tmp_path / f"{config['name']}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(config))
    loaded = RunConfig.load(path)
    roundtrip = path.with_name(path.stem + "-roundtrip.json")
    loaded.dump(roundtrip)
    assert RunConfig.load(roundtrip) == loaded


@pytest.mark.parametrize("variant", ["small", "medium", "large"])
def test_every_independent_sweep_config_loads(variant, tmp_path, monkeypatch):
    monkeypatch.setenv("RELEASE_ROOT", str(tmp_path / "root"))
    phases = [(stage, "grid") for stage in ("W", "L", "D", "P")]
    phases += [("1a", phase) for phase in ("tiny", "gpuresume", "parity", "requeue", "smoke", "bench")]
    phases += [("X", "xglobal")]
    for stage, phase in phases:
        configs = sweep.generate(variant, stage, phase, tmp_path / "results")
        assert configs
        for config in configs:
            _load_generated(tmp_path / phase, config)


def test_environment_collector_accepts_probe_serialization(tmp_path):
    versions = [
        {"host": host, "gpus": 4, "torch": "2", "cuda": "12", "nccl": "3"}
        for host in ("node-a", "node-b")
        for _ in range(4)
    ]
    payload = check_env._artifact_payload(
        versions,
        8,
        {"llama": True, "deepseek": True},
        {"llama": {"issues": []}, "deepseek": {"issues": []}},
    )
    path = tmp_path / "check_env.json"
    path.write_text(json.dumps(payload))
    assert collect._environment(path) == "PASS"
    payload["gpus_per_node"][1] = 3
    path.write_text(json.dumps(payload))
    assert collect._environment(path) == "FAIL"


def test_deepseek_bench_configs_are_sparse_dense_pairs(tmp_path, monkeypatch):
    monkeypatch.setenv("RELEASE_ROOT", str(tmp_path))
    configs = sweep.generate("small", "1b", "bench", tmp_path / "results")
    deepseek = [row for row in configs if row["arch"] == "deepseek"]
    identities = {}
    for row in deepseek:
        key = (sweep.shape_key(row), row["micro_seqs"])
        identities.setdefault(key, set()).add(row.get("dense_moe_benchmark", False))
        _load_generated(tmp_path / "configs", row)
    assert identities
    assert all(values == {False, True} for values in identities.values())


def test_dense_moe_benchmark_is_rejected_outside_deepseek_bench():
    config = sweep.base_config("small", "W", "deepseek", "engine", 256, 2, -8, 1)
    config["name"] = "invalid-dense"
    config["dense_moe_benchmark"] = True
    with pytest.raises(ValueError, match="requires a DeepSeek bench"):
        RunConfig(**config)


@pytest.mark.parametrize("variant", ["small", "medium", "large"])
def test_every_config_fills_whole_gpus_with_whole_microbatches(variant, tmp_path, monkeypatch):
    monkeypatch.setenv("RELEASE_ROOT", str(tmp_path / "root"))
    phases = [(stage, "grid") for stage in ("W", "L", "D", "P")]
    phases += [("1a", phase) for phase in ("tiny", "gpuresume", "parity", "requeue", "smoke", "bench")]
    phases += [("X", "xglobal")]
    configs = [c for stage, phase in phases for c in sweep.generate(variant, stage, phase, tmp_path / "results")]
    for stage in ("T", "XT"):
        for arch in ("llama", "deepseek"):
            width, depth = sweep._shape("T", arch, variant)[0]
            configs.append(sweep.base_config(variant, stage, arch, "engine", width, depth, -8, 1))
    for c in configs:
        gpus = 1 if c["stage"] == "smoke" else 4 * c["nodes"]    # the smoke stage runs as one-GPU packed tasks
        assert c["batch_seqs"] % (gpus * c["micro_seqs"]) == 0, c["name"]


def test_proxy_stages_share_the_proxy_batch():
    batches = {
        stage: sweep.base_config("small", stage, "llama", "engine", 512, 8, -8, 1)["batch_seqs"]
        for stage in ("P", "D", "X")
    }
    assert batches == {"P": 128, "D": 128, "X": 128}    # PROTOCOL: X runs at the P shapes, token counts and batch


def test_requeue_job_literals_match_the_protocol():
    spec = sweep.PROTOCOL["requeue"]
    script = (Path(__file__).parents[1] / "experiments/release/slurm/stage1b.sh").read_text()
    assert f"--nodes={spec['nodes']} --time=00:{spec['minutes']}:00" in script
    assert f"--signal=B:USR1@{spec['lead_minutes'] * 60}" in script


def test_deepseek_compile_probe_block_is_the_block_training_builds():
    dims = Dims(head_dim=16, rotary_dim=4, index_dim=8, index_heads=2, window=16, groups=2, topk_encoder=8, topk_decoder=8)
    trained = DeepSeekV41(64, 1, 8, vocab=320, dims=dims, sparse_moe=True, indexer_loss=True).enc[0]
    probe = check_env._deepseek_block(64, dims)
    assert [(n, p.shape) for n, p in probe.named_parameters()] == [(n, p.shape) for n, p in trained.named_parameters()]
    moes = [module for module in probe.modules() if isinstance(module, MoE)]
    assert moes and all(module.sparse_moe for module in moes)
    assert any(getattr(module, "compute_indexer_loss", False) for module in probe.modules())
    X = torch.randn(1, 32, STREAMS, 64)
    probe(X).square().mean().backward()    # what the probe compiles


def test_environment_probe_waits_an_hour_for_the_slowest_node(monkeypatch, tmp_path):
    seen = {}

    class Reached(Exception):
        pass

    def init(backend, **options):
        seen.update(backend=backend, **options)
        raise Reached

    monkeypatch.setattr(check_env.dist, "init_process_group", init)
    monkeypatch.setattr(check_env.torch.cuda, "set_device", lambda device: None)
    monkeypatch.setenv("RELEASE_ROOT", str(tmp_path))
    monkeypatch.setenv("LOCAL_RANK", "0")
    with pytest.raises(Reached):
        check_env.main()
    assert seen == {"backend": "nccl", "timeout": timedelta(minutes=60)}


def _coord_args(**changes):
    values = dict(arch="llama", log2_lr=-8, steps=2, seeds=1, device="cpu", out=None)
    return argparse.Namespace(**{**values, **changes})


def test_coord_reports_engine_conformance_checks_beyond_tolerance(monkeypatch):
    checks = {"width": [Check("forward", "ok", 0.0, 0.1, 0.05), Check("grad", "off", 0.0, 0.5, 0.05)], "depth": []}
    seen = {}

    def conformance(cfg, **options):
        seen.update(arm=cfg.arm, **options)
        return checks

    monkeypatch.setattr(coord, "engine_conformance", conformance)
    failures = coord.conformance_failures(_coord_args(), [128, 256, 512])
    assert len(failures) == 1 and failures[0].startswith("width: ") and "off" in failures[0]
    assert seen["arm"] == "engine"
    assert seen["seeds"] == coord.CONFORMANCE_SEEDS     # the gate's derived count, not the coord check's --seeds


@pytest.mark.parametrize("error", [
    ValueError("delta keymask: non-finite or negative RMS"),
    AssertionError("sdpa: the reference path's value differs from the fused op's"),
    RuntimeError("held top-k selection was not recorded"),
], ids=lambda error: type(error).__name__)
def test_coord_gates_a_conformance_measurement_error(tmp_path, monkeypatch, error):
    def failing(cfg, **options):
        raise error

    monkeypatch.setattr(coord, "engine_conformance", failing)
    out = tmp_path / "coord.json"
    args = ["--arch", "llama", "--widths", "128,256,512", "--seeds", "1", "--steps", "1", "--out", str(out), "--device", "cpu"]
    monkeypatch.setattr("sys.argv", ["coord", *args])
    code = coord.main()
    result = json.loads(out.read_text())
    assert result["conformance_failures"] == [f"{type(error).__name__}: {error}"]
    assert result["passed"] is False
    assert code == 1
