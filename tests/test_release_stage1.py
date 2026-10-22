import json

import pytest

from experiments.release import check_env, collect, sweep
from experiments.release.config import RunConfig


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
