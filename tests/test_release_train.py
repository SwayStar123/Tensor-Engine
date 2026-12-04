import copy
import gc
import json
import math
import os
import re
from dataclasses import replace
from functools import cache
from typing import NamedTuple
from contextlib import nullcontext
from datetime import timedelta
from fractions import Fraction
from pathlib import Path
import signal
import shutil
import socket
import subprocess
import sys
import time
import numpy as np
import pytest
import torch
import torch.distributed.checkpoint
from torch.distributed._composable import checkpoint
from torch.distributed.tensor import DTensor
import torch.nn.functional as F
from torch.nn.utils import parametrize
from torch.utils._python_dispatch import TorchDispatchMode

from experiments.models.deepseek import DeepSeekV41, Dims
from experiments.models.llama import MIXERS, Llama
from experiments.release import arms, gates, premises, sweep, train
from experiments.release.arms import (
    target_scale,
    _width_scaled_shapes,
    assert_fast_matches_reference,
    build,
    construct,
    initialize,
)
from experiments.release.config import RunConfig
from tensor_engine.primitives.route import Run
from experiments.release.data import Order, Shards
from experiments.release.train import Throughput, _eval_windows, _ema_update, _load, _save, _swap, digest, is_logged, next_logged
from experiments.release.train import main as train_main
from tensor_engine import ADAM, UnitInit, derive_for, lint, parameterize, solve, trace
from tensor_engine.assumptions import PREMISE_CHECKS, NotMaximal
from tensor_engine.errors import DerivationError
from tensor_engine.observed import observed
from tensor_engine.exponents import Mono
from tensor_engine.onset import invariant_layers
from tests.known_misses import listed


TINY_DIMS = {
    "head_dim": 16,
    "rotary_dim": 4,
    "index_dim": 8,
    "index_heads": 2,
    "window": 16,
    "groups": 2,
    "topk_encoder": 8,
    "topk_decoder": 8,
}


def _write_data(root, *, seq=128, windows=40):
    data = root / "data"
    data.mkdir(parents=True, exist_ok=True)
    splits = {}
    for offset, split in enumerate(("train", "val", "test")):
        values = ((np.arange(windows * seq + 1) + offset * 17) % 320).astype("<u2")
        filename = f"{split}.bin"
        values.tofile(data / filename)
        splits[split] = [{"file": filename, "tokens": len(values), "sha256": ""}]
    (data / "manifest.json").write_text(json.dumps({"dtype": "uint16", "splits": splits}))


TINY = set()    # the names of the configs `_tiny_config` built
REAL_AUTHORIZE = train.authorize


@pytest.fixture
def tiny_registry(monkeypatch):
    """For a module that opts in with `pytestmark`: the trainer admits the tiny configs no release phase registers
    (`TINY`) and authorizes every other config for real."""
    monkeypatch.setattr(train, "authorize",
                        lambda config, root: None if config["name"] in TINY else REAL_AUTHORIZE(config, root))


pytestmark = pytest.mark.usefixtures(tiny_registry.__name__)    # the trainer checks train tiny configs no phase registers


def _tiny_config(root, name, arch="llama", arm="engine", **changes):
    values = dict(
        name=name, stage="smoke", arch=arch, arm=arm, width=64, depth=1,
        experts=4 if arch == "deepseek" else 0,
        dims=TINY_DIMS if arch == "deepseek" else {}, vocab=320, seq=128,
        head_dim=16, qk_norm=True, log2_lr=-8, seed=7, batch_seqs=8,
        tokens=2 * 8 * 128, micro_seqs=4, warmup_frac=0.1,
        final_lr_frac=0.1, betas=[0.9, 0.95], eps=1e-8,
        weight_decay=0.1, clip=None if arm == "engine" else 1.0,
        sp_init_std=0.02, mup_base_width=64,
        trace_axes={"width": [64, 128], "depth": [1, 2], **({"experts": [4, 8]} if arch == "deepseek" else {})},
        reference={"width": 64, "depth": 1, **({"experts": 4} if arch == "deepseek" else {}), "batch_seqs": 4,
                   "tokens": 512},
        eval_every=1,
        eval_tokens=128, final_eval_tokens=128, data_dir="data",
        compile=False, act_ckpt=False, parallel="ddp", ckpt_minutes=0,
        deterministic=True, engine_hold_betas=False, nodes=1, ranks_per_node=1,
    )
    values.update(changes)
    cfg = RunConfig(**values)
    path = root / f"{name}.json"
    cfg.dump(path)
    TINY.add(name)
    return cfg, path


def _records(root, name, kind=None):
    rows = [json.loads(line) for line in (root / "runs" / name / "log.jsonl").read_text().splitlines()]
    return rows if kind is None else [row for row in rows if row["kind"] == kind]


def _distributed_train(rank, world, port, root, config):
    os.environ.update(
        RELEASE_ROOT=root,
        MASTER_ADDR="127.0.0.1",
        MASTER_PORT=str(port),
        RANK=str(rank),
        LOCAL_RANK=str(rank),
        LOCAL_WORLD_SIZE=str(world),
        WORLD_SIZE=str(world),
    )
    name = RunConfig.load(config).name    # a spawned process: the trainer checks' registry admits this config
    train.authorize = lambda found, _root: None if found["name"] == name else f"{found['name']} is not {name}"
    train_main(config)
    torch.distributed.destroy_process_group()


def _free_port():
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def _save_replicated(rank, port, directory):
    os.environ.update(MASTER_ADDR="127.0.0.1", MASTER_PORT=str(port))
    torch.distributed.init_process_group("gloo", rank=rank, world_size=2)
    torch.manual_seed(0)
    model = torch.nn.parallel.DistributedDataParallel(torch.nn.Linear(256, 256))
    optimizer = torch.optim.AdamW(model.parameters())
    model(torch.randn(2, 256)).sum().backward()
    optimizer.step()
    _save(Path(directory), model, optimizer, 1, 0.0, 0, rank, 2)
    torch.distributed.destroy_process_group()


@pytest.mark.skipif(sys.platform == "win32", reason="gloo cannot bind the hostname on Windows")
def test_ddp_checkpoint_stores_the_replicated_state_once(tmp_path):
    torch.multiprocessing.spawn(_save_replicated, args=(_free_port(), str(tmp_path)), nprocs=2)
    parameters = 256 * 256 + 256
    written = sum(file.stat().st_size for file in (tmp_path / "step_1").glob("*.distcp"))
    # fp32 weight and both Adam moments, once (train.py's 12 bytes per parameter that check_env budgets), not once per rank
    assert 12 * parameters <= written < 12 * parameters * 1.1


class _Branches(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.used, self.unused = torch.nn.Linear(4, 4), torch.nn.Linear(4, 4)

    def forward(self, inputs):
        return self.used(inputs)


def _sharded_branches():
    from torch.distributed.fsdp import fully_shard

    torch.manual_seed(0)
    model = _Branches()
    fully_shard(model.used)
    fully_shard(model.unused)
    fully_shard(model)
    return model, torch.optim.AdamW(model.parameters())


def _fsdp_save_and_load(rank, port, directory):
    os.environ.update(MASTER_ADDR="127.0.0.1", MASTER_PORT=str(port))
    torch.distributed.init_process_group("gloo", rank=rank, world_size=2)
    model, optimizer = _sharded_branches()
    model(torch.randn(2, 4)).sum().backward()
    optimizer.step()
    assert all(parameter not in optimizer.state for parameter in model.unused.parameters())
    _save(Path(directory), model, optimizer, 1, 2.0, 5, rank, 2)
    restored, restored_optimizer = _sharded_branches()
    assert _load(Path(directory), restored, restored_optimizer, rank, 2) == (1, 2.0, 5, None)
    assert all(parameter not in restored_optimizer.state for parameter in restored.unused.parameters())
    local = lambda value: value.to_local() if isinstance(value, DTensor) else value    # Adam's step is not sharded
    for before, after in zip(model.used.parameters(), restored.used.parameters()):
        assert torch.equal(after.to_local(), before.to_local())
        assert restored_optimizer.state[after].keys() == optimizer.state[before].keys()
        for key, value in optimizer.state[before].items():
            assert torch.equal(local(restored_optimizer.state[after][key]), local(value)), key
    torch.distributed.destroy_process_group()


@pytest.mark.skipif(sys.platform == "win32", reason="gloo cannot bind the hostname on Windows")
def test_fsdp_checkpoint_preserves_absent_optimizer_state(tmp_path):
    torch.multiprocessing.spawn(_fsdp_save_and_load, args=(_free_port(), str(tmp_path)), nprocs=2)


def _train_two_processes(root, config, seconds=90):
    context = torch.multiprocessing.spawn(
        _distributed_train,
        args=(2, _free_port(), str(root), str(config)),
        nprocs=2,
        join=False,
    )
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline and not context.join(timeout=1):
        pass
    if any(process.is_alive() for process in context.processes):
        for process in context.processes:
            process.terminate()
            process.join()
        pytest.fail(f"{config} on two ranks did not complete within {seconds} seconds")


class _Running:
    """A spawned rank that runs until terminated."""

    def __init__(self):
        self.alive = True

    def is_alive(self):
        return self.alive

    def terminate(self):
        self.alive = False

    def join(self, timeout=None):
        return None


def test_a_two_rank_run_past_its_deadline_fails_naming_no_backend(tmp_path, monkeypatch):
    """The deadline message serves the gloo and the NCCL tests alike, and both ranks are stopped."""
    ranks = [_Running(), _Running()]
    context = type("Context", (), {"processes": ranks, "join": lambda self, timeout=None: False})()
    monkeypatch.setattr(torch.multiprocessing, "spawn", lambda *args, **kwargs: context)
    with pytest.raises(pytest.fail.Exception, match=r"run\.json on two ranks did not complete within 0 seconds"):
        _train_two_processes(tmp_path, tmp_path / "run.json", seconds=0)
    assert not any(rank.is_alive() for rank in ranks)


@pytest.mark.parametrize("arch", ["llama", "deepseek"])
@pytest.mark.parametrize("arm", ["sp", "mup", "engine"])
def test_real_trainer_steps_every_arm_and_parameter(tmp_path, monkeypatch, arch, arm):
    monkeypatch.setenv("RELEASE_ROOT", str(tmp_path))
    _write_data(tmp_path)
    cfg, path = _tiny_config(
        tmp_path, f"step-{arch}-{arm}", arch, arm,
        log2_lr=-4, tokens=4 * 8 * 128,
    )
    initial = construct(cfg, indexer_loss=arch == "deepseek")
    initialize(cfg, initial)
    shards = Shards(tmp_path / "data", "train")
    indices = Order(shards.windows(cfg.seq), cfg.seed).global_batch(0, cfg.batch_seqs)
    inputs = torch.from_numpy(np.stack([shards.window(int(i), cfg.seq) for i in indices]))
    logits = initial(inputs[:, :-1])
    loss = F.cross_entropy(logits.flatten(0, 1), inputs[:, 1:].flatten())
    for module in initial.modules():
        if hasattr(module, "indexer_kl") and module.indexer_kl is not None:
            loss = loss + module.indexer_kl
    loss.backward()
    gradients = {
        name: parameter.grad.detach().abs().max().item()
        for name, parameter in initial.named_parameters()
        if parameter.requires_grad and parameter.grad is not None
    }
    initial.zero_grad(set_to_none=True)

    monkeypatch.setattr(train, "_prune", lambda run, final: None)    # the trained weights are read back below
    assert train_main(path) == 0
    rows = _records(tmp_path, cfg.name, "train")
    assert rows and all(math.isfinite(row["loss"]) for row in rows)
    assert all(row["max_mem_gb"] is None for row in rows)
    start = _records(tmp_path, cfg.name, "start")[0]
    assert start["device"] == "cpu"
    assert start["world"] == 1
    final = json.loads((tmp_path / "runs" / cfg.name / "final.json").read_text())
    assert final["finished"] is True
    assert final["steps"] == 4
    assert final["params"] == sum(parameter.numel() for parameter in initial.parameters())
    assert final["gpu_seconds"] > 0

    restored, groups, _ = build(cfg)
    optimizer = torch.optim.AdamW(groups)
    _load(tmp_path / "runs" / cfg.name / "ckpt", restored, optimizer, 0, 1)
    exempt = set()
    for (name, before), (_, after) in zip(initial.named_parameters(), restored.named_parameters()):
        if not before.requires_grad:
            continue
        if gradients[name] > 1e-12:
            assert not torch.equal(before, after), name
        else:
            exempt.add(name)
    if arch == "llama":
        assert exempt == set()
    else:
        assert exempt
        assert all(
            name.startswith("enc.0.attn.hc.")
            and name.rsplit(".", 1)[-1] in {"alpha_res", "base_res"}
            for name in exempt
        )
        random_model = construct(cfg, indexer_loss=True)
        initialize(cfg, random_model)
        random_logits = random_model(torch.randint(0, cfg.vocab, (cfg.batch_seqs, cfg.seq)))
        random_logits.square().mean().backward()
        random_gradients = dict(random_model.named_parameters())
        assert all(random_gradients[name].grad.abs().max().item() < 1e-12 for name in exempt)


@pytest.mark.parametrize("arch", ["llama", "deepseek"])
def test_resume_is_bit_exact(tmp_path, monkeypatch, arch):
    monkeypatch.setenv("RELEASE_ROOT", str(tmp_path))
    _write_data(tmp_path, windows=64)
    common = {"tokens": 4 * 8 * 128}
    _, full_path = _tiny_config(tmp_path, f"full-{arch}", arch, **common)
    stopped, stopped_path = _tiny_config(
        tmp_path, f"resumed-{arch}", arch, stop_at_step=2, **common
    )
    assert train_main(full_path) == 0
    assert train_main(stopped_path) == 3
    assert _records(tmp_path, stopped.name, "ckpt")[-1]["reason"] == "stop"
    replace(stopped, stop_at_step=None).dump(stopped_path)
    assert train_main(stopped_path) == 0

    fields = ("step", "loss", "grad_norm", "indexer_loss")
    full_train = [{key: row[key] for key in fields} for row in _records(tmp_path, f"full-{arch}", "train")]
    resumed_train = [{key: row[key] for key in fields} for row in _records(tmp_path, f"resumed-{arch}", "train")]
    assert resumed_train == full_train
    eval_fields = ("step", "split", "loss")
    full_eval = [{key: row[key] for key in eval_fields} for row in _records(tmp_path, f"full-{arch}", "eval")]
    resumed_eval = [{key: row[key] for key in eval_fields} for row in _records(tmp_path, f"resumed-{arch}", "eval")]
    assert resumed_eval == full_eval
    for split in ("val_loss", "test_loss"):
        full = json.loads((tmp_path / "runs" / f"full-{arch}" / "final.json").read_text())
        resumed = json.loads((tmp_path / "runs" / f"resumed-{arch}" / "final.json").read_text())
        assert resumed[split] == full[split]


def test_ema_update_and_swap_match_hand_computation():
    decay = 2 ** (-1 / 3)
    params = {"w": torch.tensor([1.0, -2.0]), "b": torch.tensor([0.5])}
    ema = {name: value.clone() for name, value in params.items()}
    params["w"] += torch.tensor([1.0, 1.0])
    params["b"] -= 1.0
    _ema_update(ema, params, decay)
    torch.testing.assert_close(ema["w"], decay * torch.tensor([1.0, -2.0]) + (1 - decay) * torch.tensor([2.0, -1.0]), rtol=0, atol=1e-7)
    torch.testing.assert_close(ema["b"], decay * torch.tensor([0.5]) + (1 - decay) * torch.tensor([-0.5]), rtol=0, atol=1e-7)
    trained, averaged = {k: v.clone() for k, v in params.items()}, {k: v.clone() for k, v in ema.items()}
    _swap(params, ema)
    assert all(torch.equal(params[k], averaged[k]) and torch.equal(ema[k], trained[k]) for k in params)
    _swap(params, ema)
    assert all(torch.equal(params[k], trained[k]) and torch.equal(ema[k], averaged[k]) for k in params)


def test_ema_update_over_steps_weights_the_init_and_each_value_by_the_closed_form():
    """After T updates the EMA is d^T x_0 + Σ_t (1 - d) d^(T-t) x_t (weights summing to 1), at the half-life decay
    d = 2^(-1/h) the trainer uses: the init's weight after h steps is 1/2."""
    halflife, steps = 3, 7
    decay = 2 ** (-1 / halflife)
    generator = torch.Generator().manual_seed(0)
    values = [torch.randn(5, generator=generator, dtype=torch.float64) for _ in range(steps + 1)]    # x_0 .. x_T
    ema = {"w": values[0].float()}
    for x in values[1:]:
        _ema_update(ema, {"w": x.float()}, decay)
    weights = [decay**steps] + [(1 - decay) * decay ** (steps - t) for t in range(1, steps + 1)]
    assert sum(weights) == pytest.approx(1.0, abs=1e-12)
    expected = sum(w * x.float().double() for w, x in zip(weights, values))
    torch.testing.assert_close(ema["w"].double(), expected, rtol=0, atol=steps * 2**-23 * float(max(abs(x).max() for x in values)))
    assert decay**halflife == pytest.approx(0.5, abs=1e-15)


def test_checkpoint_round_trips_the_ema(tmp_path):
    model = torch.nn.Linear(2, 2)
    optimizer = torch.optim.AdamW(model.parameters())
    ema = {name: torch.randn_like(p) for name, p in model.named_parameters()}
    _save(tmp_path, model, optimizer, 1, 1.0, 0, 0, 1, ema)
    restored = {name: torch.zeros_like(value) for name, value in ema.items()}
    _load(tmp_path, model, optimizer, 0, 1, restored)
    assert all(torch.equal(restored[name], ema[name]) for name in ema)


def test_ema_evaluates_at_the_end_and_resumes_bit_exact(tmp_path, monkeypatch):
    monkeypatch.setenv("RELEASE_ROOT", str(tmp_path))
    _write_data(tmp_path, windows=64)
    common = {"tokens": 4 * 8 * 128, "ema_halflife": 2}
    _, full_path = _tiny_config(tmp_path, "ema-full", **common)
    stopped, stopped_path = _tiny_config(tmp_path, "ema-resumed", stop_at_step=2, **common)
    _, plain_path = _tiny_config(tmp_path, "ema-none", tokens=common["tokens"])
    assert train_main(full_path) == 0
    assert train_main(plain_path) == 0
    assert train_main(stopped_path) == 3
    replace(stopped, stop_at_step=None).dump(stopped_path)
    assert train_main(stopped_path) == 0

    final = {name: json.loads((tmp_path / "runs" / name / "final.json").read_text()) for name in ("ema-full", "ema-resumed", "ema-none")}
    full = final["ema-full"]
    assert math.isfinite(full["ema_val_loss"]) and math.isfinite(full["ema_test_loss"])
    assert full["ema_val_loss"] != full["val_loss"] and full["ema_test_loss"] != full["test_loss"]
    assert final["ema-none"]["ema_val_loss"] is None and final["ema-none"]["ema_test_loss"] is None
    for key in ("ema_val_loss", "ema_test_loss"):
        assert final["ema-resumed"][key] == full[key]
    ema_rows = [row for row in _records(tmp_path, "ema-full", "eval") if row.get("weights") == "ema"]
    assert [(row["split"], row["loss"]) for row in ema_rows] == [("val", full["ema_val_loss"]), ("test", full["ema_test_loss"])]


def test_the_trained_ema_is_the_recursion_over_the_parameters_after_every_optimizer_step(tmp_path, monkeypatch):
    """Record the parameters before the first and after every `AdamW.step` and each `_ema_update` call: the updates
    alternate with the steps (one after each), and the final EMA equals the half-life recursion
    ema_t = d ema_(t-1) + (1 - d) x_t from the init, d = 2^(-1/ema_halflife) (an EMA updated before the step, or at another
    decay, moves each tensor by ~lr per step, far above the fp32 rounding tolerance)."""
    monkeypatch.setenv("RELEASE_ROOT", str(tmp_path))
    _write_data(tmp_path, windows=64)
    halflife = 2
    cfg, path = _tiny_config(tmp_path, "ema-recursion", tokens=4 * 8 * 128, ema_halflife=halflife)
    events, seen = [], {}
    adam_step = torch.optim.AdamW.step
    ema_update = train._ema_update

    def step(self, *args, **kwargs):
        tensors = [p for group in self.param_groups for p in group["params"]]
        if not events:
            events.append(("init", [p.detach().double().clone() for p in tensors]))
        result = adam_step(self, *args, **kwargs)
        events.append(("step", [p.detach().double().clone() for p in tensors]))
        seen["tensors"] = tensors
        return result

    def update(ema, params, decay):
        events.append(("ema", None))
        seen["ema"], seen["params"] = ema, params
        return ema_update(ema, params, decay)

    monkeypatch.setattr(torch.optim.AdamW, "step", step)
    monkeypatch.setattr(train, "_ema_update", update)
    assert train_main(path) == 0
    kinds = [kind for kind, _ in events]
    steps = cfg.tokens // (cfg.batch_seqs * cfg.seq)
    assert kinds == ["init"] + ["step", "ema"] * steps
    decay = 2 ** (-1 / halflife)
    index = {id(t): i for i, t in enumerate(seen["tensors"])}
    snapshots = [value for kind, value in events if kind != "ema"]    # the init, then after each step
    assert seen["ema"].keys() == seen["params"].keys() and seen["ema"]
    for name, final in seen["ema"].items():
        i = index[id(seen["params"][name])]
        expected = snapshots[0][i]
        for after in snapshots[1:]:
            expected = decay * expected + (1 - decay) * after[i]
        scale = float(max(abs(after[i]).max() for after in snapshots))
        torch.testing.assert_close(final.double(), expected, rtol=0, atol=steps * 2**-23 * scale)
        assert float((snapshots[-1][i] - expected).abs().max()) > 100 * steps * 2**-23 * scale, name    # not the last params


@pytest.mark.skipif(os.name == "nt", reason="SIGUSR1 is unavailable on Windows")
def test_sigusr1_handler_stops_at_step_boundary(tmp_path, monkeypatch):
    monkeypatch.setenv("RELEASE_ROOT", str(tmp_path))
    _write_data(tmp_path)
    cfg, path = _tiny_config(tmp_path, "signal-stop")
    def install(signum, handler):
        assert signum == signal.SIGUSR1
        handler(signum, None)

    monkeypatch.setattr(signal, "signal", install)
    assert train_main(path) == 3
    assert _records(tmp_path, cfg.name, "ckpt")[-1] == {
        "kind": "ckpt", "reason": "stop", "step": 1
    }


def test_finished_run_is_idempotent(tmp_path, monkeypatch):
    monkeypatch.setenv("RELEASE_ROOT", str(tmp_path))
    _write_data(tmp_path)
    cfg, path = _tiny_config(tmp_path, "idempotent", arm="sp")
    assert train_main(path) == 0
    log = tmp_path / "runs" / cfg.name / "log.jsonl"
    before = log.read_bytes()
    assert train_main(path) == 0
    assert log.read_bytes() == before


@pytest.mark.parametrize("stage,handled", [("bench", True), ("W", False)])
def test_training_oom_is_only_handled_for_bench(
    tmp_path, monkeypatch, stage, handled
):
    monkeypatch.setenv("RELEASE_ROOT", str(tmp_path))
    monkeypatch.setattr(gates, "authorize", lambda config, root: None)    # a tiny stand-in W run: not gated here
    _write_data(tmp_path)
    cfg, path = _tiny_config(
        tmp_path,
        f"oom-{stage}",
        arm="sp",
        stage=stage,
        bench=handled,
        planned_stage="W" if handled else None,
        eval_every=0,
    )

    def oom(_model, _inputs):
        raise torch.OutOfMemoryError("synthetic training OOM")

    monkeypatch.setattr(Llama, "forward", oom)
    if not handled:
        with pytest.raises(torch.OutOfMemoryError, match="synthetic training OOM"):
            train_main(path)
        assert not (tmp_path / "runs" / cfg.name / "final.json").exists()
        return
    assert train_main(path) == 0
    final = json.loads((tmp_path / "runs" / cfg.name / "final.json").read_text())
    assert final["finished"] is False
    assert final["oom"] is True


def test_mup_matches_sp_only_at_base_width(tmp_path, monkeypatch):
    monkeypatch.setenv("RELEASE_ROOT", str(tmp_path))
    _write_data(tmp_path)
    losses = {}
    for width in (64, 128):
        for arm in ("sp", "mup"):
            name = f"equivalence-{width}-{arm}"
            _, path = _tiny_config(tmp_path, name, arm=arm, width=width)
            assert train_main(path) == 0
            final = json.loads((tmp_path / "runs" / name / "final.json").read_text())
            losses[width, arm] = (final["val_loss"], final["test_loss"])
    assert losses[64, "mup"] == losses[64, "sp"]
    assert losses[128, "mup"] != losses[128, "sp"]


@pytest.mark.parametrize("arch", ["llama", "deepseek"])
def test_mup_init_std_scales_by_parameter_kind(tmp_path, arch):
    # TP5 Table 3 in base-width form: hidden std / sqrt(ntilde), output std / ntilde, input std unchanged
    expected = {"hidden": 0.5, "output": 0.25, "input": 1.0}
    stds = {}
    for width in (64, 256):
        cfg, _ = _tiny_config(tmp_path, f"std-{width}", arch=arch, arm="mup", width=width)
        model, _, info = build(cfg)
        parameters = dict(model.named_parameters())
        stds[width] = {
            kind: [float(parameters[name].detach().std()) for name, k in info["mup_shapes"].items() if k == kind]
            for kind in expected
        }
    for kind, ratio in expected.items():
        assert stds[64][kind], kind
        for small, large in zip(stds[64][kind], stds[256][kind]):
            # >= 64 * 64 draws per tensor: the sample std is within ~2% (> 5 sigma) of its scale
            assert large / small == pytest.approx(ratio, rel=0.05), kind


def test_engine_group_coefficients_controls_and_roles(tmp_path, monkeypatch):
    monkeypatch.setenv("RELEASE_ROOT", str(tmp_path))
    _write_data(tmp_path)
    cfg, path = _tiny_config(
        tmp_path, "engine-groups", width=128, batch_seqs=8,
        tokens=2048, reference={"width": 64, "depth": 1, "batch_seqs": 4, "tokens": 512},
        engine_hold_betas=True, role_lr={"hidden": 3.0},
    )
    assert train_main(path) == 0
    start = _records(tmp_path, cfg.name, "start")[0]
    logged = {group["name"]: group for group in start["engine"]["groups"]}
    model, _, info = build(replace(cfg, role_lr={"hidden": 1.0}, engine_hold_betas=False))
    ratios = info["traced"].ratios(target_scale(cfg))
    for name in ("blocks.0.mixer.wq.weight", "out.weight"):
        engine_name = info["traced"].engine_name(name)
        expected = info["rules"][engine_name].lr.value(ratios) * 2**cfg.log2_lr
        multiplier = 3.0 if logged[name]["role"] == "hidden" else 1.0
        assert logged[name]["lr"] == expected * multiplier
    assert all(group["betas"] == cfg.betas for group in logged.values())


def test_group_lr_scales_its_engine_group_only_and_refuses_unknown_groups(tmp_path):
    cfg, _ = _tiny_config(tmp_path, "group-lr", width=128, role_lr={"hidden": 3.0})
    _, plain, info = build(cfg)
    group = info["traced"].engine_name("blocks.0.mixer.wq.weight")
    _, scaled, _ = build(replace(cfg, group_lr={group: -1.5}))
    for before, after in zip(plain, scaled):
        assert before["name"] == after["name"]
        moved = info["traced"].engine_name(after["name"]) == group
        assert after["lr"] == before["lr"] * (2**-1.5 if moved else 1.0), after["name"]
    assert any(info["traced"].engine_name(g["name"]) == group for g in scaled)
    with pytest.raises(ValueError, match="names no stepped engine group"):
        build(replace(cfg, group_lr={"no.such.weight": 1.0}))
    with pytest.raises(ValueError, match="group_lr is an engine-arm control"):
        replace(cfg, arm="sp", role_lr={}, group_lr={group: 1.0})


def test_engine_groups_are_the_base_values_at_the_tuning_build_and_move_from_there(tmp_path):
    """The reference (here a proxy at width 128, depth 2) is where the base constants are tuned, not the trace base
    (64, 1): there every group's lr, eps, weight decay and betas are the base values; at a target, each moves by its
    rule's proxy-to-target factor (a beta by its complement's)."""
    proxy = {"width": 128, "depth": 2, "batch_seqs": 4, "tokens": 256}
    cfg, _ = _tiny_config(tmp_path, "tuned-at", **proxy, reference=proxy)
    base = {"lr": 2**cfg.log2_lr, "eps": cfg.eps, "weight_decay": cfg.weight_decay}
    _, at_proxy, info = build(cfg)
    assert at_proxy
    for group in at_proxy:
        assert [group[c] for c in base] == pytest.approx(list(base.values()), rel=1e-12), group["name"]
        assert group["betas"] == pytest.approx(cfg.betas, rel=1e-12), group["name"]
    target = replace(cfg, width=256, depth=4, batch_seqs=8, tokens=2048)
    _, at_target, _ = build(target)
    traced, rules = info["traced"], info["rules"]
    to_target, to_proxy = traced.ratios(target_scale(target)), traced.ratios(arms.tuned_scale(cfg))

    def factor(scale):
        return scale.value(to_target) / scale.value(to_proxy)

    moved = set()
    for group in at_target:
        rule = rules[traced.engine_name(group["name"])]
        for coefficient, value in base.items():
            assert group[coefficient] == pytest.approx(value * factor(getattr(rule, coefficient)), rel=1e-12), (
                group["name"], coefficient)
        complements = (rule.one_minus_beta1, rule.one_minus_beta2)
        assert group["betas"] == pytest.approx([1 - (1 - b) * factor(c) for b, c in zip(cfg.betas, complements)],
                                               rel=1e-12), group["name"]
        moved |= {(c, "trace") for c in base if getattr(rule, c).value(to_proxy) != pytest.approx(1, rel=1e-6)}
        moved |= {(c, "target") for c, value in zip(("one_minus_beta1", "one_minus_beta2"), complements)
                  if factor(value) != pytest.approx(1, rel=1e-6)}
    # every value moves: lr, eps and decay from the trace base (which would give other values), the betas to the target
    assert moved == {("lr", "trace"), ("eps", "trace"), ("weight_decay", "trace"), ("one_minus_beta1", "target"),
                     ("one_minus_beta2", "target")}


def test_large_lr_divergence_is_recorded(tmp_path, monkeypatch):
    monkeypatch.setenv("RELEASE_ROOT", str(tmp_path))
    _write_data(tmp_path, windows=128)
    cfg, path = _tiny_config(
        tmp_path, "diverged", arm="sp", log2_lr=10,
        tokens=16 * 8 * 128, eval_every=0,
    )
    assert train_main(path) == 0
    final = json.loads((tmp_path / "runs" / cfg.name / "final.json").read_text())
    assert final["finished"] is False
    assert isinstance(final["diverged"], int)
    assert final["val_loss"] is None
    assert final["test_loss"] is None


@pytest.fixture(scope="module")
def distributed_full(tmp_path_factory):
    """One uninterrupted four-step reference per parallel mode and architecture."""
    @cache
    def run(parallel, arch):
        root = tmp_path_factory.mktemp(f"world2-{parallel}-{arch}")
        _write_data(root, windows=64)
        cfg, path = _tiny_config(root, "world2-full", arch, arm="sp", parallel=parallel, ranks_per_node=2,
                                 tokens=4 * 8 * 128, eval_tokens=2 * 128, final_eval_tokens=2 * 128)
        _train_two_processes(root, path)
        return root, cfg

    return run


@pytest.mark.parametrize("parallel", ["ddp", "fsdp"])
@pytest.mark.skipif(sys.platform == "win32", reason="gloo cannot bind the hostname on Windows")
def test_two_process_cpu_matches_single_process(distributed_full, monkeypatch, parallel):
    root, full = distributed_full(parallel, "llama")
    monkeypatch.setenv("RELEASE_ROOT", str(root))
    single_config = replace(full, name=f"single-{parallel}", parallel="ddp", ranks_per_node=1)
    single_path = root / f"{single_config.name}.json"
    single_config.dump(single_path)
    TINY.add(single_config.name)
    assert train_main(single_path) == 0
    assert _records(root, full.name, "start")[0]["parallel_runtime"] == parallel
    single = _records(root, single_config.name, "train")
    distributed = _records(root, full.name, "train")
    assert [row["step"] for row in distributed] == [row["step"] for row in single]
    assert [row["loss"] for row in distributed] == pytest.approx(
        [row["loss"] for row in single], abs=1e-5, rel=0
    )
    for row in _records(root, full.name, "data"):
        indices = np.asarray(row["indices"])
        assert row["ranks"] == [digest(Order.rank_slice(indices, rank, 2)) for rank in range(2)]


# FSDP also on DeepSeek: its encoder and decoder stacks are sharded separately
@pytest.mark.parametrize("parallel,arch", [("ddp", "llama"), ("fsdp", "llama"), ("fsdp", "deepseek")])
@pytest.mark.skipif(sys.platform == "win32", reason="gloo cannot bind the hostname on Windows")
def test_two_process_cpu_stop_and_resume_is_bit_exact(distributed_full, parallel, arch):
    root, full = distributed_full(parallel, arch)
    stopped = replace(full, name="world2-stopped", stop_at_step=2)
    stopped_path = root / f"{stopped.name}.json"
    stopped.dump(stopped_path)
    _train_two_processes(root, stopped_path)
    assert _records(root, stopped.name, "ckpt") == [{"kind": "ckpt", "reason": "stop", "step": 2}]
    assert not (root / "runs" / stopped.name / "final.json").exists()
    saved = torch.distributed.checkpoint.FileSystemReader(
        root / "runs" / stopped.name / "ckpt" / "step_2"
    ).read_metadata().state_dict_metadata
    # FSDP saves each weight and Adam moment as one chunk per rank; DDP saves the replicated tensor once
    chunks = {len(item.chunks) for key, item in saved.items() if key.endswith(("weight", "exp_avg", "exp_avg_sq"))}
    assert chunks == {2 if parallel == "fsdp" else 1}
    replace(stopped, stop_at_step=None).dump(stopped_path)
    _train_two_processes(root, stopped_path)
    assert _records(root, stopped.name, "start")[-1]["resumed_from"] == 2
    assert [row for row in _replayable(root, stopped.name) if row["kind"] != "ckpt"] == [
        row for row in _replayable(root, full.name) if row["kind"] != "ckpt"
    ]
    finals = [json.loads((root / "runs" / name / "final.json").read_text()) for name in (full.name, stopped.name)]
    assert finals[1]["val_loss"] == finals[0]["val_loss"]
    assert finals[1]["test_loss"] == finals[0]["test_loss"]


def assert_only_crossed_inits_held(graph, issues):
    """A crossed fan's init held at its per-axis product is a `NotMaximal` issue (stable, short of its joint bound:
    `solve._crossed_init_held`); the derivation reports nothing else."""
    crossed = solve._crossed_fans(graph)
    assert all(isinstance(issue, NotMaximal) and issue.params[0] in crossed and "init is held" in issue
               for issue in issues), "\n".join(map(str, issues))


def test_release_dims_trace_derives_and_sparse_execution_matches():
    dims = Dims(
        head_dim=64, rotary_dim=16, index_dim=32, index_heads=4,
        window=128, topk_encoder=64, topk_decoder=128,
    )
    builder = lambda width, depth, experts: DeepSeekV41(
        width, depth, experts, vocab=512, dims=dims, sparse_moe=False
    )
    example = lambda model: (torch.randint(0, 512, (2, 256)),)
    traced = trace(
        builder, example, None, {"idx": "BT"},
        axes={"width": [256, 512], "depth": [1, 2], "experts": [4, 8]},
    )
    derivation = derive_for(traced.graph, ADAM)
    assert_only_crossed_inits_held(traced.graph, derivation.issues)
    model = DeepSeekV41(256, 1, 4, vocab=512, dims=dims, sparse_moe=True)
    assert_fast_matches_reference(model)


def test_llama_smoke_dims_trace_derives_with_sdpa_gqa():
    builder = lambda width, depth: Llama(width, depth, vocab=320, seq=128, head_dim=16)
    traced = trace(
        builder,
        lambda model: (torch.randint(0, 320, (2, 128)),),
        None,
        {"idx": "BT"},
        axes={"width": [64, 128], "depth": [1, 2]},
    )
    assert derive_for(traced.graph, ADAM).issues == []


def test_data_order_is_bijective_and_rank_slices_reassemble():
    for count in (1, 17, 1000):
        for seed in (0, 1, 19):
            order = Order(count, seed)
            assert sorted(order.index(index) for index in range(count)) == list(range(count))
    order = Order(100, 7)
    batch = order.global_batch(2, 20)
    for world in (1, 2, 4):
        assert np.array_equal(np.concatenate([order.rank_slice(batch, rank, world) for rank in range(world)]), batch)


def test_shards_windows_cross_file_boundaries(tmp_path):
    first, second = np.arange(7, dtype="<u2"), np.arange(7, 20, dtype="<u2")
    first.tofile(tmp_path / "a.bin")
    second.tofile(tmp_path / "b.bin")
    manifest = {"dtype": "uint16", "splits": {"train": [
        {"file": "a.bin", "tokens": 7, "sha256": ""}, {"file": "b.bin", "tokens": 13, "sha256": ""}]}}
    (tmp_path / "manifest.json").write_text(json.dumps(manifest))
    shards = Shards(tmp_path, "train")
    assert np.array_equal(shards.window(1, 6), np.arange(6, 13))


def test_sparse_moe_matches_dense_and_checker_fires(monkeypatch):
    model = DeepSeekV41(64, 1, 4, dims=Dims(), sparse_moe=True)
    assert_fast_matches_reference(model)
    original = torch.Tensor.index_add_

    def perturbed(tensor, dim, index, source, *args, **kwargs):
        return original(tensor, dim, index, source * 1.01, *args, **kwargs)

    monkeypatch.setattr(torch.Tensor, "index_add_", perturbed)
    with pytest.raises(RuntimeError, match="fast executor"):
        assert_fast_matches_reference(model)


def test_sparse_moe_runs_forward_and_backward_under_bf16_autocast():
    torch.manual_seed(3)
    model = DeepSeekV41(64, 1, 4, vocab=320, dims=Dims(), sparse_moe=True)
    tokens = torch.randint(0, 320, (2, 16))
    with torch.autocast("cpu", dtype=torch.bfloat16):
        logits = model(tokens)
        loss = F.cross_entropy(logits.flatten(0, 1), tokens.flatten())
    loss.backward()
    assert torch.isfinite(loss)
    assert all(p.grad is not None for n, p in model.named_parameters() if "w_gate" in n)


def test_indexer_kl_only_trains_indexer_and_does_not_change_logits():
    torch.manual_seed(3)
    model = DeepSeekV41(64, 1, 4, vocab=320, dims=Dims(), indexer_loss=True)
    tokens = torch.randint(0, 320, (2, 16))
    logits = model(tokens)
    enabled_logits = logits.detach().clone()
    losses = [module.indexer_kl for module in model.modules() if hasattr(module, "indexer_kl")]
    lm_loss = F.cross_entropy(logits.flatten(0, 1), tokens.flatten())
    lm_loss.backward(retain_graph=True)
    lm_grads = {
        name: None if parameter.grad is None else parameter.grad.clone()
        for name, parameter in model.named_parameters()
    }
    model.zero_grad(set_to_none=True)
    (lm_loss + sum(losses)).backward()
    for name, parameter in model.named_parameters():
        if ".indexer." in name:
            assert parameter.grad is not None
            assert torch.count_nonzero(parameter.grad) > 0
        else:
            expected = lm_grads[name]
            if expected is None:
                assert parameter.grad is None
            else:
                torch.testing.assert_close(parameter.grad, expected)
    model.zero_grad(set_to_none=True)
    for module in model.modules():
        if hasattr(module, "compute_indexer_loss"):
            module.compute_indexer_loss = False
    torch.testing.assert_close(model(tokens), enabled_logits, rtol=0, atol=0)


def _classification_config(arch):
    dims = Dims().__dict__ if arch == "deepseek" else {}
    return RunConfig(
        "classify", "smoke", arch, "mup", 64, 1, 4 if arch == "deepseek" else 0,
        dims, 320, 16, 16, True, -8, 1, 2, 32, 2, 0.1, 0.1,
        [0.9, 0.95], 1e-8, 0.1, None, 0.02, 64,
        {"width": [64, 128], "depth": [1, 2]},
        {"batch_seqs": 2, "tokens": 32}, 0, 16, 16, "", False, False,
        "ddp", 30, True, False, 1,
    )


@pytest.mark.parametrize("arch,mixers", [("llama", (mixer,)) for mixer in MIXERS] + [("deepseek", ("attention",))])
def test_the_trained_executors_are_causal(tmp_path, arch, mixers):
    """The executors a release run trains (`construct`: DeepSeek's sparse MoE with its indexer loss, Llama's chunked
    scans), float64: a token changed at position t leaves every logit before t unchanged."""
    cfg, _ = _tiny_config(tmp_path, f"causal-{arch}-{'-'.join(mixers)}", arch, mixers=mixers)
    net = construct(cfg, indexer_loss=arch == "deepseek").double().eval()
    idx = torch.randint(0, cfg.vocab, (2, cfg.seq), generator=torch.Generator().manual_seed(0))
    with torch.no_grad():
        logits = net(idx)
        for t in (1, cfg.seq // 3, cfg.seq // 2, cfg.seq - 1):
            changed = idx.clone()
            changed[:, t] = (idx[:, t] + 1) % cfg.vocab
            torch.testing.assert_close(net(changed)[:, :t], logits[:, :t], rtol=0, atol=1e-12, msg=f"t={t}")


@pytest.mark.parametrize("arch", ["llama", "deepseek"])
def test_mup_classifies_every_parameter_from_its_shape(arch):
    cfg = _classification_config(arch)
    kinds = _width_scaled_shapes(cfg)
    from experiments.release.arms import construct

    small = dict(construct(cfg, fast=False).named_parameters())
    large = dict(construct(cfg.__class__(**(cfg.__dict__ | {"width": 128})), fast=False).named_parameters())
    for name, parameter in small.items():
        ratios = [] if parameter.ndim < 2 else [b / a for a, b in zip(parameter.shape[-2:], large[name].shape[-2:])]
        expected = {
            (2, 2): "hidden",
            (2, 1): "input",
            (1, 1): "fixed",
        }.get(tuple(ratios))
        if ratios == [1, 2]:
            path = name.rsplit(".", 1)[0]
            expected = "input" if isinstance(construct(cfg, fast=False).get_submodule(path), torch.nn.Embedding) else "output"
        if parameter.ndim < 2:
            expected = "vector"
        assert kinds[name] == expected, name


def test_axis_rule_diff_width_classes_agree_with_the_arms_shapes():
    """`tools/axis_rule_diff.width_classes` (a graph parameter's class from its fans along width) equals the muP arm's
    `_width_scaled_shapes` (from the shapes of two builds) on the release Llama, for every traced parameter."""
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools"))
    from axis_rule_diff import width_classes
    from experiments.release import arms
    cfg = _classification_config("llama")
    traced, _, _ = arms.engine(cfg)
    graph_classes = width_classes(traced.graph)
    shapes = _width_scaled_shapes(cfg)
    assert {traced.engine_name(name): kind for name, kind in shapes.items()} == graph_classes


@pytest.mark.parametrize("arch", ["llama", "deepseek"])
@pytest.mark.parametrize("ntilde", [1, 4])
def test_mup_init_and_lr_follow_tp5_table_3_base_width_form(arch, ntilde):
    """Against constant-std SP: hidden std sigma/sqrt(ntilde), output sigma/ntilde, rest as SP; lr / ntilde."""
    base = _classification_config(arch)
    sp_cfg = replace(base, arm="sp", width=64 * ntilde)
    mup_cfg = replace(sp_cfg, arm="mup")
    sp_model = construct(sp_cfg)
    initialize(sp_cfg, sp_model)
    mup_model = construct(mup_cfg)
    info = initialize(mup_cfg, mup_model)
    factor = {"hidden": ntilde**-0.5, "output": 1 / ntilde}
    lr = {group["name"]: group["lr"] for group in arms.make_groups(mup_cfg, mup_model, info)}
    sp_parameters = dict(sp_model.named_parameters())
    kinds_seen = set()
    for name, parameter in mup_model.named_parameters():
        kind = info["mup_shapes"][name]
        kinds_seen.add(kind)
        sp_parameter = sp_parameters[name]
        scale = factor.get(kind, 1)
        if ntilde == 1 or parameter.ndim < 2:
            assert torch.equal(parameter, sp_parameter), name
        else:
            torch.testing.assert_close(parameter, sp_parameter * scale, rtol=1e-6, atol=0, msg=name)
            n = parameter.numel()
            assert abs(float(parameter.detach().std()) / (sp_cfg.sp_init_std * scale) - 1) < 6 / math.sqrt(2 * n), name
        assert lr[name] == pytest.approx(2**mup_cfg.log2_lr * (1 / ntilde if kind in factor else 1)), name
    assert {"hidden", "output", "input", "vector"} <= kinds_seen


def test_checkpoint_preserves_absent_optimizer_state_and_rejects_incomplete(tmp_path):
    model = torch.nn.Sequential(torch.nn.Linear(3, 4), torch.nn.Linear(4, 2))
    optimizer = torch.optim.AdamW(model.parameters())
    model[0](torch.randn(2, 3)).sum().backward()
    model[1].weight.grad = None
    model[1].bias.grad = None
    optimizer.step()
    assert model[1].weight not in optimizer.state
    _save(tmp_path, model, optimizer, 1, 2.0, 5, 0, 1)
    restored = torch.nn.Sequential(torch.nn.Linear(3, 4), torch.nn.Linear(4, 2))
    restored_optimizer = torch.optim.AdamW(restored.parameters())
    assert _load(tmp_path, restored, restored_optimizer, 0, 1) == (1, 2.0, 5, None)
    assert restored[1].weight not in restored_optimizer.state
    torch.testing.assert_close(restored[0].weight, model[0].weight)
    for before, after in zip(model[0].parameters(), restored[0].parameters()):
        assert restored_optimizer.state[after].keys() == optimizer.state[before].keys()
        for key, value in optimizer.state[before].items():
            assert torch.equal(restored_optimizer.state[after][key], value), key
    (tmp_path / "step_1" / ".metadata").unlink()
    with pytest.raises(RuntimeError, match="no complete checkpoint"):
        _load(tmp_path, restored, restored_optimizer, 0, 1)


def test_checkpoint_falls_back_to_previous_complete_checkpoint(tmp_path):
    model = torch.nn.Linear(2, 2)
    optimizer = torch.optim.AdamW(model.parameters())
    _save(tmp_path, model, optimizer, 1, 1.0, 0, 0, 1)
    _save(tmp_path, model, optimizer, 2, 2.0, 0, 0, 1)
    (tmp_path / "step_2" / "rng_0.pt").unlink()
    assert _load(tmp_path, model, optimizer, 0, 1) == (1, 1.0, 0, None)


def test_a_skipped_unusable_checkpoint_is_reported_with_its_reason(tmp_path, capsys):
    model = torch.nn.Linear(2, 2)
    optimizer = torch.optim.AdamW(model.parameters())
    _save(tmp_path, model, optimizer, 1, 1.0, 0, 0, 1)
    _save(tmp_path, model, optimizer, 2, 2.0, 0, 0, 1)
    (tmp_path / "step_2" / "rng_0.pt").unlink()
    assert _load(tmp_path, model, optimizer, 0, 1)[0] == 1
    assert f"skipping checkpoint {tmp_path / 'step_2'}: missing rng_0.pt" in capsys.readouterr().err


def test_dropped_optimizer_state_must_be_exactly_the_parameters_without_a_gradient(tmp_path, capsys):
    model = torch.nn.Sequential(torch.nn.Linear(3, 4), torch.nn.Linear(4, 2))
    optimizer = torch.optim.AdamW(model.parameters())
    model[0](torch.randn(2, 3)).sum().backward()
    model[1].weight.grad = None
    model[1].bias.grad = None
    optimizer.step()
    _save(tmp_path, model, optimizer, 1, 2.0, 5, 0, 1)

    def restore():
        restored = torch.nn.Sequential(torch.nn.Linear(3, 4), torch.nn.Linear(4, 2))
        _load(tmp_path, restored, torch.optim.AdamW(restored.parameters()), 0, 1)

    restore()
    assert "['1.bias', '1.weight']" in capsys.readouterr().err
    meta = tmp_path / "step_1" / "meta.json"
    meta.write_text(json.dumps({**json.loads(meta.read_text()), "stateless": ["1.bias"]}))
    with pytest.raises(RuntimeError, match=r"no optimizer state for \['1.bias', '1.weight'\]"):
        restore()


def test_checkpoint_refuses_another_world_size_and_an_unreadable_manifest(tmp_path):
    model = torch.nn.Linear(2, 2)
    optimizer = torch.optim.AdamW(model.parameters())
    _save(tmp_path, model, optimizer, 1, 1.0, 0, 0, 1)
    with pytest.raises(RuntimeError, match="written by 1 processes but this job has 2"):
        _load(tmp_path, model, optimizer, 0, 2)
    (tmp_path / "manifest.json").write_text('{"checkpoints": ["step_1"')
    with pytest.raises(RuntimeError, match="manifest.json is unreadable"):
        _load(tmp_path, model, optimizer, 0, 1)


class _Crash(Exception):
    pass


# where a save of step 3 dies: (module, function, crash after the call?, index of the call within the save)
CRASH_POINTS = {
    "after-rng": (torch, "save", True, 0),
    "after-shards": (torch.distributed.checkpoint, "save", True, 0),
    "before-rename": (os, "replace", False, 0),
    "before-manifest": (os, "replace", True, 0),
    "before-cleanup": (os, "replace", True, 1),
}
WALL_CLOCK = {"seconds", "tokens_per_s", "max_mem_gb"}


def _replayable(root, name):
    """Every record but ``start``, without the fields that depend on the machine rather than the run."""
    return [
        {key: value for key, value in row.items() if key not in WALL_CLOCK}
        for row in _records(root, name) if row["kind"] != "start"
    ]


@pytest.mark.parametrize("point", CRASH_POINTS)
def test_crash_inside_a_save_resumes_from_the_newest_complete_checkpoint(tmp_path, monkeypatch, point):
    monkeypatch.setenv("RELEASE_ROOT", str(tmp_path))
    _write_data(tmp_path)
    common = dict(tokens=4 * 8 * 128, ckpt_minutes=1e-9)    # a timer checkpoint after every step
    _, full_path = _tiny_config(tmp_path, "uninterrupted", **common)
    _, crashed_path = _tiny_config(tmp_path, "crashed", **common)
    assert train_main(full_path) == 0
    owner, function, after, index = CRASH_POINTS[point]
    original_save = train._save

    def save(path, model, optimizer, step, *args):
        if step != 3:
            return original_save(path, model, optimizer, step, *args)
        original, calls = getattr(owner, function), []

        def crash(*call_args, **call_kwargs):
            calls.append(None)
            if len(calls) - 1 == index and not after:
                raise _Crash(point)
            result = original(*call_args, **call_kwargs)
            if len(calls) - 1 == index:
                raise _Crash(point)
            return result

        with monkeypatch.context() as patch:
            patch.setattr(owner, function, crash)
            original_save(path, model, optimizer, step, *args)

    monkeypatch.setattr(train, "_save", save)
    with pytest.raises(_Crash):
        train_main(crashed_path)
    monkeypatch.setattr(train, "_save", original_save)
    assert train_main(crashed_path) == 0
    resumed_from = _records(tmp_path, "crashed", "start")[-1]["resumed_from"]
    assert resumed_from == (3 if point == "before-cleanup" else 2)
    assert _replayable(tmp_path, "crashed") == _replayable(tmp_path, "uninterrupted")
    finals = [json.loads((tmp_path / "runs" / name / "final.json").read_text()) for name in ("uninterrupted", "crashed")]
    assert [final["val_loss"] for final in finals] == [finals[0]["val_loss"]] * 2
    assert [final["test_loss"] for final in finals] == [finals[0]["test_loss"]] * 2


TRAINER = """
import os, signal, sys
from experiments.release import train
from experiments.release.config import RunConfig
name = RunConfig.load(sys.argv[1]).name    # a fresh process: the trainer checks' registry admits this config
train.authorize = lambda found, _root: None if found["name"] == name else f"{found['name']} is not {name}"
log = train._log
def log_then_die(path, record):
    log(path, record)
    if record["kind"] == "train" and record["step"] == int(sys.argv[2]):
        os.kill(os.getpid(), signal.SIGKILL)
train._log = log_then_die
raise SystemExit(train.main(sys.argv[1]))
"""


def _trainer_process(root, config, kill_after_train_step=0):
    """A fresh trainer process, SIGKILLed right after it logs the given train step (0: never)."""
    return subprocess.run(
        [sys.executable, "-c", TRAINER, str(config), str(kill_after_train_step)],
        cwd=Path(__file__).parents[1], env={**os.environ, "RELEASE_ROOT": str(root)},
    ).returncode


@pytest.mark.skipif(not hasattr(signal, "SIGKILL"), reason="SIGKILL is unavailable on Windows")
def test_hard_kill_after_a_timer_checkpoint_resumes_without_duplicate_records(tmp_path):
    _write_data(tmp_path, windows=128)
    common = dict(tokens=12 * 8 * 128, ckpt_minutes=1e-9)    # train records at steps 1, 11, 12; a checkpoint each step
    _, full_path = _tiny_config(tmp_path, "uninterrupted", **common)
    _, killed_path = _tiny_config(tmp_path, "killed", **common)
    assert _trainer_process(tmp_path, full_path) == 0
    assert _trainer_process(tmp_path, killed_path, kill_after_train_step=11) == -signal.SIGKILL
    logged = _records(tmp_path, "killed")
    assert logged[-1]["kind"] == "train" and logged[-1]["step"] == 11
    assert [row["step"] for row in logged if row["kind"] == "ckpt"][-1] == 10
    assert _trainer_process(tmp_path, killed_path) == 0
    assert _records(tmp_path, "killed", "start")[-1]["resumed_from"] == 10
    assert _replayable(tmp_path, "killed") == _replayable(tmp_path, "uninterrupted")


def test_final_record_contains_complete_typed_config(tmp_path, monkeypatch):
    monkeypatch.setenv("RELEASE_ROOT", str(tmp_path))
    _write_data(tmp_path)
    cfg, path = _tiny_config(
        tmp_path,
        "typed-final",
        role_lr={"hidden": 2.0},
        transfer_source="own",
        duration_factor=4.0,
    )
    assert train_main(path) == 0
    final = json.loads((tmp_path / "runs" / cfg.name / "final.json").read_text())
    assert final["config"] == json.loads(json.dumps(cfg.__dict__))    # JSON reads tuples back as lists
    assert final["transfer_source"] == "own"
    assert final["role_lr"] == {"hidden": 2.0}
    assert final["duration_factor"] == 4.0


def test_checkpoint_manifest_keeps_the_newest_two_and_writes_no_latest_file(tmp_path):
    model = torch.nn.Linear(2, 2)
    optimizer = torch.optim.AdamW(model.parameters())
    for step in (1, 2, 3):
        _save(tmp_path, model, optimizer, step, float(step), 0, 0, 1)
    assert json.loads((tmp_path / "manifest.json").read_text()) == {"checkpoints": ["step_3", "step_2"]}
    assert sorted(path.name for path in tmp_path.iterdir()) == ["manifest.json", "step_2", "step_3"]


def test_finished_run_keeps_no_checkpoint_and_a_rerun_prunes_a_killed_pruning(tmp_path, monkeypatch):
    monkeypatch.setenv("RELEASE_ROOT", str(tmp_path))
    _write_data(tmp_path)
    run = tmp_path / "runs" / "pruned"
    _, path = _tiny_config(tmp_path, "pruned", tokens=4 * 8 * 128, ckpt_minutes=1e-9)
    assert train_main(path) == 0
    assert (run / "final.json").exists()
    assert not (run / "ckpt").exists()
    assert not (run / "final.json.tmp").exists()
    (run / "ckpt" / "step_4").mkdir(parents=True)    # what a kill between final.json and the pruning leaves
    assert train_main(path) == 0
    assert not (run / "ckpt").exists()


def test_a_crash_before_final_json_keeps_a_loadable_checkpoint(tmp_path, monkeypatch):
    monkeypatch.setenv("RELEASE_ROOT", str(tmp_path))
    _write_data(tmp_path)
    run = tmp_path / "runs" / "unfinished"
    _, path = _tiny_config(tmp_path, "unfinished", tokens=4 * 8 * 128)
    original = os.replace

    def replace_final(source, target):
        if Path(target).name == "final.json":
            raise _Crash("final.json")
        return original(source, target)

    with monkeypatch.context() as patch:
        patch.setattr(os, "replace", replace_final)
        with pytest.raises(_Crash):
            train_main(path)
    assert not (run / "final.json").exists()
    model, groups, _ = build(RunConfig.load(path))
    assert _load(run / "ckpt", model, torch.optim.AdamW(groups), 0, 1)[0] == 4
    assert train_main(path) == 0
    assert _records(tmp_path, "unfinished", "start")[-1]["resumed_from"] == 4
    assert (run / "final.json").exists()
    assert not (run / "ckpt").exists()


def test_manifest_previous_is_the_newest_usable_older_checkpoint(tmp_path):
    model = torch.nn.Linear(2, 2)
    optimizer = torch.optim.AdamW(model.parameters())
    _save(tmp_path, model, optimizer, 10, 1.0, 0, 0, 1)
    _save(tmp_path, model, optimizer, 20, 2.0, 0, 0, 1)
    (tmp_path / "step_20" / "rng_0.pt").unlink()    # a damaged newest checkpoint: the resume falls back to step 10
    assert _load(tmp_path, model, optimizer, 0, 1)[0] == 10
    _save(tmp_path, model, optimizer, 15, 1.5, 0, 0, 1)
    assert json.loads((tmp_path / "manifest.json").read_text()) == {"checkpoints": ["step_15", "step_10"]}
    assert sorted(path.name for path in tmp_path.iterdir()) == ["manifest.json", "step_10", "step_15"]


def test_a_checkpoint_syncs_the_log_it_records_and_what_the_resume_reads(tmp_path, monkeypatch):
    monkeypatch.setenv("RELEASE_ROOT", str(tmp_path))
    _write_data(tmp_path)
    cfg, path = _tiny_config(tmp_path, "durable", tokens=2 * 8 * 128, stop_at_step=1)
    run = tmp_path / "runs" / cfg.name
    synced = []
    original = train._sync

    def recording_sync(target):
        synced.append(target)
        original(target)

    written = []
    original_write = train._write_durable

    def recording_write(target, text):
        written.append(target)
        original_write(target, text)

    monkeypatch.setattr(train, "_sync", recording_sync)
    monkeypatch.setattr(train, "_write_durable", recording_write)
    assert train_main(path) == 3
    assert synced.index(run / "log.jsonl") < synced.index(run / "ckpt" / "step_1.tmp")    # before its size is recorded
    assert {run / "ckpt", run / "ckpt" / "step_1.tmp", run / "ckpt" / "step_1.tmp" / "rng_0.pt"} <= set(synced)
    assert {run / "ckpt" / "step_1.tmp" / "meta.json", run / "ckpt" / "manifest.json.tmp"} <= set(written)


def test_final_json_is_written_after_the_log_it_summarises_is_durable(tmp_path, monkeypatch):
    monkeypatch.setenv("RELEASE_ROOT", str(tmp_path))
    _write_data(tmp_path)
    cfg, path = _tiny_config(tmp_path, "final-durable", tokens=2 * 8 * 128)
    run = tmp_path / "runs" / cfg.name
    events = []
    original_sync, original_write = train._sync, train._write_durable
    monkeypatch.setattr(train, "_sync", lambda target: (events.append(target), original_sync(target)))
    monkeypatch.setattr(train, "_write_durable", lambda target, text: (events.append(target), original_write(target, text)))
    assert train_main(path) == 0
    assert max(i for i, target in enumerate(events) if target == run / "log.jsonl") < events.index(run / "final.json.tmp")


def test_a_timer_checkpoint_on_the_last_step_is_not_saved_again_as_final(tmp_path, monkeypatch):
    monkeypatch.setenv("RELEASE_ROOT", str(tmp_path))
    _write_data(tmp_path)
    cfg, path = _tiny_config(tmp_path, "timer-last", tokens=2 * 8 * 128, ckpt_minutes=1e-9, eval_every=0)
    saved = []
    original = train._save
    monkeypatch.setattr(train, "_save", lambda directory, model, optimizer, step, *args: (saved.append(step), original(directory, model, optimizer, step, *args)))
    assert train_main(path) == 0
    assert saved == [1, 2]
    assert [(row["reason"], row["step"]) for row in _records(tmp_path, cfg.name, "ckpt")] == [("timer", 1), ("timer", 2)]


@pytest.mark.parametrize(
    "request_stop",
    ["STOP file", pytest.param("SIGUSR1", marks=pytest.mark.skipif(not hasattr(signal, "SIGUSR1"), reason="no SIGUSR1"))],
)
def test_a_stop_during_the_final_evaluation_aborts_it_requeues_and_the_resume_evaluates(
    tmp_path, monkeypatch, request_stop
):
    monkeypatch.setenv("RELEASE_ROOT", str(tmp_path))
    _write_data(tmp_path)
    # two evaluation micro-batches per split: the stop arrives after the first test micro-batch, val already done
    cfg, path = _tiny_config(tmp_path, "late-stop", tokens=2 * 8 * 128, eval_every=0, final_eval_tokens=8 * 128)
    run = tmp_path / "runs" / cfg.name
    original = train._evaluate
    checks = []

    def evaluate_then_stop(*args, should_stop):
        split = "test" if "val" in checks else "val"    # the final evaluation runs val, then test

        def stop_after_one_test_batch():
            checks.append(split)
            if checks.count("test") == 2:
                if request_stop == "STOP file":
                    (run / "STOP").touch()
                else:
                    os.kill(os.getpid(), signal.SIGUSR1)
            return should_stop()

        return original(*args, should_stop=stop_after_one_test_batch)

    monkeypatch.setattr(train, "_evaluate", evaluate_then_stop)
    handler = signal.getsignal(signal.SIGUSR1) if hasattr(signal, "SIGUSR1") else None
    try:
        assert train_main(path) == 3
    finally:
        if handler is not None:
            signal.signal(signal.SIGUSR1, handler)
    assert checks == ["val", "val", "test", "test"]    # val finished; the second test micro-batch never ran
    assert (run / "REQUEUE").exists()
    assert not (run / "final.json").exists()
    assert not _records(tmp_path, cfg.name, "eval")
    monkeypatch.setattr(train, "_evaluate", original)
    assert train_main(path) == 0
    assert _records(tmp_path, cfg.name, "start")[-1]["resumed_from"] == 2
    assert {row["split"] for row in _records(tmp_path, cfg.name, "eval")} == {"val", "test"}
    assert (run / "final.json").exists()


def test_a_diverged_run_keeps_its_checkpoints_for_diagnosis(tmp_path, monkeypatch):
    monkeypatch.setenv("RELEASE_ROOT", str(tmp_path))
    _write_data(tmp_path, windows=128)
    cfg, path = _tiny_config(
        tmp_path, "diverged-kept", arm="sp", log2_lr=10, tokens=16 * 8 * 128, eval_every=0, ckpt_minutes=1e-9
    )
    run = tmp_path / "runs" / cfg.name
    assert train_main(path) == 0
    assert json.loads((run / "final.json").read_text())["diverged"] > 0
    assert (run / "ckpt" / "manifest.json").exists()
    assert len(json.loads((run / "ckpt" / "manifest.json").read_text())["checkpoints"]) == 1    # the newest only
    assert [path.name for path in (run / "ckpt").glob("step_*")] == json.loads((run / "ckpt" / "manifest.json").read_text())["checkpoints"]
    assert train_main(path) == 0    # a rerun of the finished run does not prune it either
    assert (run / "ckpt" / "manifest.json").exists()


def test_throughput_counts_from_the_end_of_warmup():
    meter = Throughput(tokens_per_step=100, warmup=10)
    # steps 1-10 are slow (compile): 50 s each; later steps take 2 s each
    clock = [50.0 * done for done in range(1, 11)]
    assert [meter.update(done, now) for done, now in enumerate(clock, 1)] == [None] * 10
    assert meter.update(11, clock[-1] + 2) == pytest.approx(50.0)
    assert meter.update(15, clock[-1] + 10) == pytest.approx(4 * 100 / 8)


def test_logged_steps_match_the_trainer_and_the_next_one_is_predictable():
    steps = 40
    logged = [step + 1 for step in range(steps) if is_logged(step, steps)]
    assert logged == [1, 11, 21, 31, 40]
    for done in range(1, steps):
        assert next_logged(done, steps) == min(step for step in logged if step > done)


def test_stop_asks_for_a_requeue_through_a_marker_and_a_finished_run_does_not(tmp_path, monkeypatch):
    monkeypatch.setenv("RELEASE_ROOT", str(tmp_path))
    _write_data(tmp_path)
    marker = tmp_path / "runs" / "marker" / "REQUEUE"
    _, path = _tiny_config(tmp_path, "marker", tokens=4 * 8 * 128, stop_at_step=2)
    assert train_main(path) == 3
    assert marker.exists()
    marker.unlink()
    assert train_main(path) == 0
    assert not marker.exists()


def test_eval_windows_give_every_rank_the_same_count():
    for world in (1, 2, 4, 8):
        for available in range(world, 40):
            ranks = [_eval_windows(available, 10 * 128, 128, rank, world) for rank in range(world)]
            assert len({len(windows) for windows in ranks}) == 1
            assert sorted(w for windows in ranks for w in windows) == list(range(len(ranks[0]) * world))
    with pytest.raises(ValueError, match="at least 4 windows"):
        _eval_windows(3, 10 * 128, 128, 0, 4)


def test_shards_windows_in_many_small_files(tmp_path):
    lengths = [5, 2, 3, 7, 1, 9]
    values = np.arange(sum(lengths)).astype("<u2")
    splits = []
    for index, (start, length) in enumerate(zip(np.cumsum([0] + lengths), lengths)):
        values[start : start + length].tofile(tmp_path / f"shard{index}.bin")
        splits.append({"file": f"shard{index}.bin"})
    (tmp_path / "manifest.json").write_text(json.dumps({"dtype": "uint16", "splits": {"train": splits}}))
    shards = Shards(tmp_path, "train")
    for seq in (1, 2, 3, 4, 5, 8):
        for j in range(shards.windows(seq)):
            np.testing.assert_array_equal(shards.window(j, seq), values[j * seq : j * seq + seq + 1])
    with pytest.raises(IndexError):
        shards.window(shards.windows(8), 8)


def test_engine_init_does_not_depend_on_whether_the_trace_was_cached(tmp_path):
    cfg, _ = _tiny_config(tmp_path, "cache-state")

    def initialized():
        model = construct(cfg)
        initialize(cfg, model)
        return {name: parameter.detach().clone() for name, parameter in model.named_parameters()}

    arms._cached_engine.cache_clear()
    cold = initialized()    # traces, drawing random inputs
    warm = initialized()    # hits the cache
    for name, parameter in cold.items():
        torch.testing.assert_close(warm[name], parameter, rtol=0, atol=0)


def test_throughput_is_reported_only_after_the_warmup_steps(tmp_path, monkeypatch):
    monkeypatch.setenv("RELEASE_ROOT", str(tmp_path))
    _write_data(tmp_path, windows=200)
    for name, steps in (("short", 8), ("long", 14)):
        cfg, path = _tiny_config(tmp_path, name, tokens=steps * 8 * 128, eval_every=0)
        assert train_main(path) == 0
    short = json.loads((tmp_path / "runs" / "short" / "final.json").read_text())
    long = json.loads((tmp_path / "runs" / "long" / "final.json").read_text())
    assert short["tokens_per_s"] is None and short["mfu"] is None    # no step has followed the warm-up yet
    assert long["tokens_per_s"] > 0 and long["mfu"] > 0


@pytest.mark.parametrize("arch", ["llama", "deepseek"])
def test_engine_arm_executes_every_lint_fix(tmp_path, arch):
    """Lint finds only rescaling gauges, each restored by the arm's positive weight decay on every parameter it names,
    exposure groups, whose exposure the rules carry (`training=`), and the derivation's one-sided gradients (a premise,
    not a defect); nothing dead, lazy, vanishing or undetermined. A route selecting on a bias buffer adds what
    `test_lint_demo`'s biased routers find: its router's selection margin below its trained scale (a diagnostic, not a
    vanishing read) and liveness unchecked, the buffer being its stacked block's (todo: a buffer inside a repeated
    block), so that arm's dead parameters go unchecked."""
    cfg, _ = _tiny_config(tmp_path, f"lint-{arch}", arch)
    traced, derivation, rules = arms.engine(cfg)
    findings = lint(traced, ADAM, training=arms.engine_training(derivation), derivation=derivation)
    # smoke dims (the release dims trace needs > 10 GB): lint reads the graph's structure, not its sizes
    assert {finding.kind for finding in findings} <= {"gauge", "exposure", "not_maximal", "one_sided", "unchecked",
                                                      "vanishing"}, "\n".join(map(str, findings))
    routes = [op for op in traced.graph.ops if op.kind == "route"]
    reads = [read for read, ray in derivation.regimes().items() if ray not in (None, "unknown")]
    assert all(read.ratio and read.diagnostic and read.op in {op.output.name for op in routes} for read in reads)
    assert {finding.params for finding in findings if finding.kind == "vanishing"} == {(read.tensor,) for read in reads}
    buffers = sorted(op.attrs["buffer"] for op in routes if "buffer" in op.attrs)
    assert [finding.reason for finding in findings if finding.kind == "unchecked"] == [
        f"liveness: the graph loads module buffers {buffers}, whose values it does not hold"] * bool(buffers)
    assert {p for finding in findings if finding.kind == "one_sided" for p in finding.params} == set(
        derivation.unattained_grads[0])
    assert {finding.reason for finding in findings if finding.kind == "not_maximal"} == {
        str(issue) for issue in derivation.issues if isinstance(issue, NotMaximal)}
    _, groups, _ = arms.build(cfg)
    decays = {}    # every torch group of an engine parameter: one zero-decay group would leave the gauge free
    for group in groups:
        decays.setdefault(traced.engine_name(group["name"]), []).append(group["weight_decay"])
    for finding in findings:
        if finding.kind == "gauge":
            assert all(min(decays[name]) > 0 for name in finding.params), finding
        elif finding.kind in ("exposure", "not_maximal"):     # one-sided, unchecked, vanishing: checked above
            assert all(rules[name].exposure.scale != Mono() for name in finding.params), finding
    assert_only_crossed_inits_held(traced.graph, derivation.issues)


def _effective(model):
    """{original name: (stored tensor, the tensor the forward reads)}."""
    tensors = {}
    for path, module in model.named_modules():
        if "parametrizations" in path.split("."):
            continue    # a parametrization's own modules: its original is read below
        prefix = f"{path}." if path else ""
        for name, parameter in module.named_parameters(recurse=False):
            tensors[prefix + name] = (parameter, parameter)
        if parametrize.is_parametrized(module):
            for name, parametrization in module.parametrizations.items():
                tensors[prefix + name] = (parametrization.original, getattr(module, name))
    return tensors


aten = torch.ops.aten


class _Selections(TorchDispatchMode):
    """The discrete choices a pass makes: selections' indices, comparison and condition masks, and each kink's branch
    (relu, threshold, clamps, hardtanh, elementwise max / min, abs), cloned at capture."""
    INDICES = {aten.topk, aten.sort, aten.argmax, aten.argmin, aten.max, aten.min, aten.kthvalue, aten.median,
               aten.mode, aten.searchsorted, aten.bucketize, aten.nonzero, aten.unique_dim, aten._unique2}
    MASKS = {aten.gt, aten.ge, aten.lt, aten.le, aten.eq, aten.ne}
    # kink -> its (lower, upper) bounds from (args, kwargs); None: that side has none
    BOUNDS = {aten.relu: lambda a, k: (0, None), aten.threshold: lambda a, k: (a[1], None),
              aten.clamp: lambda a, k: (a[1] if len(a) > 1 else k.get("min"), a[2] if len(a) > 2 else k.get("max")),
              aten.clamp_min: lambda a, k: (a[1], None), aten.clamp_max: lambda a, k: (None, a[1]),
              aten.hardtanh: lambda a, k: (a[1] if len(a) > 1 else -1, a[2] if len(a) > 2 else 1),
              aten.abs: lambda a, k: (0, 0)}
    PAIRS = {aten.maximum, aten.minimum, aten.max, aten.min}

    def __init__(self):
        super().__init__()
        self.choices = []

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        out = func(*args, **(kwargs or {}))
        packet = func.overloadpacket
        if packet in self.PAIRS and len(args) == 2 and isinstance(args[1], torch.Tensor):    # elementwise
            found = [args[0] > args[1], args[0] < args[1]]
        elif packet in self.INDICES or packet is aten.where and len(args) == 1:
            found = [t for t in (out if isinstance(out, (tuple, list)) else (out,)) if not t.is_floating_point()]
        elif packet in self.MASKS:
            found = [out]
        elif packet is aten.where:
            found = [args[0]]
        elif packet in self.BOUNDS:
            low, high = self.BOUNDS[packet](args, kwargs or {})
            found = [*([args[0] < low] if low is not None else []), *([args[0] > high] if high is not None else [])]
        else:
            found = []
        self.choices += [t.clone() for t in found]
        return out


def _backward(model, batch):
    """The loss, its gradients in ``.grad``, and the pass's discrete choices."""
    model.zero_grad(set_to_none=True)
    with _Selections() as selections:
        logits = model(batch[:, :-1])
        loss, terms = train.training_loss(model, logits, batch[:, 1:])
        (loss + sum(terms, logits.new_zeros(()))).backward()
    return loss, selections.choices


def _rounding_levels(model, batch, choices):
    """Per parameter ρ = (u64/u32) × its stored gradient's largest |g32 − g64| entry: a first-order rounding scale,
    which also scales dtype-dependent eps and tiny clamps (e.g. deepseek.py's indexer KL)."""
    single = copy.deepcopy(model).float()
    _, rounded_choices = _backward(single, batch)
    assert len(rounded_choices) == len(choices) and all(
        torch.equal(a, b) for a, b in zip(rounded_choices, choices)), "float32 chooses differently: not rounding"
    ratio = torch.finfo(torch.float64).eps / torch.finfo(torch.float32).eps
    levels = {}
    for (name, (stored, _)), (_, (rounded, _)) in zip(_effective(model).items(), _effective(single).items()):
        assert (rounded.grad is None) == (stored.grad is None), name
        if stored.grad is not None:
            levels[name] = ratio * (rounded.grad.double() - stored.grad).abs().max().item()
    return levels


def _train(model, groups, data):
    """AdamW on ``data``: the losses, the discrete choices, and per step the stored gradients and rounding levels (a
    parameter without a gradient, which AdamW skips, at no step)."""
    optimizer = torch.optim.AdamW(groups)
    assert not any(group["amsgrad"] or group["maximize"] for group in optimizer.param_groups)
    losses, choices, grads, levels = [], [], [], []
    for batch in data:
        loss, chosen = _backward(model, batch)
        losses.append(loss.item())
        choices += chosen
        levels.append(_rounding_levels(model, batch, chosen))
        grads.append({name: stored.grad.detach().clone() for name, (stored, _) in _effective(model).items()
                      if stored.grad is not None})
        assert grads[-1].keys() == grads[0].keys()
        optimizer.step()
    return losses, choices, grads, levels


class _Moments(NamedTuple):
    """Adam's step k: bias-corrected m̂ and √v̂, its saturation |m̂|/√v̂ <= sqrt(Σ_j w_j² / u_j) (Cauchy-Schwarz),
    and the weights w_j = ∂m̂/∂g_j, u_j = ∂v̂/∂(g_j²)."""
    m: torch.Tensor
    root: torch.Tensor
    cap: float
    w: list
    u: list


def _adam_moments(grads, b1, b2):
    out = []
    for k in range(1, len(grads) + 1):
        w = [(1 - b1) * b1 ** (k - j) / (1 - b1 ** k) for j in range(1, k + 1)]
        u = [(1 - b2) * b2 ** (k - j) / (1 - b2 ** k) for j in range(1, k + 1)]
        m = sum(wj * g for wj, g in zip(w, grads))
        root = sum(uj * g * g for uj, g in zip(u, grads)).sqrt()
        out.append(_Moments(m, root, math.sqrt(sum(wj * wj / uj for wj, uj in zip(w, u))), w, u))
    return out


def _adam_drift(grads, levels, group):
    """First-order estimate, not a strict bound, of how far rounding ρ_j of each nonzero stored gradient entry moves
    AdamW's stored value: lr Σ_k min(Σ_j |∂(m̂_k/(√v̂_k+ε))/∂g_j| ρ_j, 2 × the step's saturation)."""
    eps, total = group["eps"], torch.zeros_like(grads[0])
    for m, root, cap, w, u in _adam_moments(grads, *group["betas"]):
        first = sum((wj / (root + eps) - m * torch.where(root > 0, uj * g / root, 0.0) / (root + eps) ** 2).abs()
                    * rho * (g != 0) for wj, uj, g, rho in zip(w, u, grads, levels))
        total += torch.clamp(first, max=2 * cap)
    return group["lr"] * total


def _unit_gauge(tmp_path, arch, **dims):
    """``arch``'s tiny config, its engine (traced, derivation, μP rules) and its unit gauge's rules."""
    cfg, _ = _tiny_config(tmp_path, f"gauge-{arch}", arch, width=128, depth=2, **dims)
    traced, derivation, rules = arms.engine(cfg)
    return cfg, traced, derivation, rules, parameterize(derivation, ADAM, UnitInit(),
                                                        training=arms.engine_training(derivation))


@pytest.mark.parametrize("arch", ["llama", "deepseek"])
def test_unit_gauge_trains_the_mup_gauge_at_its_own_base_constants(tmp_path, monkeypatch, arch):
    """The unit gauge executes unit scaling (#369): unit stored entries under a forward multiplier α carrying the base
    gain and op constants, with lr / α, ε α and wd α. So plain AdamW trains the μP gauge's trajectory at the unit
    gauge's base constants (its effective init, lr α, ε / α, wd / α; `docs/research/cross_arch_constants.md`
    Proposition 4), which differ from μP's. Exact in real arithmetic; here within fp64 rounding, which Adam amplifies
    where ε dominates. A gauge whose op constants have no init moment is listed (`tests/known_misses.py`, 'unit gauge
    refusals'; DeepSeek's: its loss-ignored layers' decay bounds, c788d6842, return with it)."""
    cfg, traced, derivation, rules, unit_rules = _unit_gauge(tmp_path, arch,
                                                             **({"experts": 8} if arch == "deepseek" else {}))
    refusal = listed("unit gauge refusals").get(arch)
    monkeypatch.setattr(arms, "engine", lambda _: (traced, derivation, unit_rules))
    try:
        unit_model, unit_groups, _ = build(cfg)
    except DerivationError as error:
        if refusal is None or refusal not in str(error):
            raise
        pytest.xfail(f"listed in tests/known_misses.py ('unit gauge refusals'): {error}")
    assert refusal is None, "closed: remove it from tests/known_misses.py ('unit gauge refusals')"
    monkeypatch.setattr(arms, "engine", lambda _: (traced, derivation, rules))
    mup_model, mup_groups, _ = build(cfg)
    scale = target_scale(cfg)
    ratios = traced.ratios(scale)
    assert any(ratio != 1 for ratio in ratios.values())
    alphas = traced.parameter_multipliers(unit_model, unit_rules, ratios, derivation, cfg.seq)
    assert alphas and not traced.parameter_multipliers(mup_model, rules, ratios)
    mup, unit = _effective(mup_model), _effective(unit_model)
    drawn = {name: std for name, kind, std in traced.init_plan(mup_model, rules, scale) if kind == "normal"}
    assert drawn
    for name, std in drawn.items():         # one draw: the unit gauge stores μP's entries at unit RMS
        torch.testing.assert_close(unit[name][0], mup[name][1] / std, rtol=1e-6, atol=0)
    by_name = {group["name"]: group for group in mup_groups}
    assert any(group["lr"] * alphas.get(group["name"], 1.0) != pytest.approx(by_name[group["name"]]["lr"])
               for group in unit_groups), "the unit gauge's base constants are μP's"
    for group in unit_groups:   # μP at the unit gauge's base constants
        alpha, reference = alphas.get(group["name"], 1.0), by_name[group["name"]]
        assert group["betas"] == reference["betas"]
        reference.update(lr=group["lr"] * alpha, eps=group["eps"] / alpha, weight_decay=group["weight_decay"] / alpha)
    mup_model.double()
    unit_model.double()
    with torch.no_grad():    # start both from one fp64 point: what remains is the update's own rounding
        for name, (_, read) in _effective(unit_model).items():
            mup[name][0].copy_(read)
    starts = {name: read.detach().clone() for name, (_, read) in _effective(mup_model).items()}
    assert not any(any(v.layers) for v in invariant_layers(traced.graph).values())   # none only decays
    data = torch.randint(0, cfg.vocab, (5, 2, cfg.seq + 1), generator=torch.Generator().manual_seed(0))
    gauges = {"mup": (mup_model, mup_groups, {}), "unit": (unit_model, unit_groups, alphas)}
    runs = {label: _train(model, groups, data) for label, (model, groups, _) in gauges.items()}
    assert runs["unit"][0] == pytest.approx(runs["mup"][0], rel=1e-12)
    choices = [runs[label][1] for label in gauges]
    assert len(choices[0]) == len(choices[1]) and all(map(torch.equal, *choices))
    drift, weak = {}, {}
    for label, (model, groups, alpha_of) in gauges.items():
        _, _, grads, levels = runs[label]
        for group in groups:
            name, alpha = group["name"], alpha_of.get(group["name"], 1.0)
            if name not in grads[0]:
                continue        # never stepped: compared with no slack
            steps, rho = [g[name] for g in grads], [level[name] for level in levels]
            drift[name] = drift.get(name, 0) + alpha * _adam_drift(steps, rho, group)
            dominated = torch.stack([(step.root <= group["eps"]) & (step.root > 0)
                                     for step in _adam_moments(steps, *group["betas"])]).any(0)
            weak[name] = weak.get(name, dominated) | dominated
    blind = {}
    for name, (_, read) in _effective(unit_model).items():
        reference = _effective(mup_model)[name][1]
        moved = (reference - starts[name]).abs()
        slack = drift.get(name, torch.zeros_like(moved))      # none: a parameter AdamW never steps
        # 1e-9 moved + 1e-12 also absorbs a single-draw ρ that underestimates its terms
        assert ((read - reference).abs() <= 1e-9 * moved + 1e-12 + slack).all(), name
        if name in weak:        # a gauge bug above 1e-6 of the move still fires (1e-3 where a step is ε-dominated)
            assert (slack <= 1e-6 * moved)[~weak[name]].all(), name
            blind[name] = int(((slack > 1e-3 * moved) & weak[name]).sum())
    # entries where even 1e-3 is lost (e.g. a gradient at its rounding level): at most 1e-4 of the stepped ones, listed
    assert sum(blind.values()) <= 1e-4 * sum(mask.numel() for mask in weak.values()), {
        name: count for name, count in blind.items() if count}


@pytest.mark.parametrize("tamper", ["not_adamw", "ungrouped"])
def test_engine_arm_refuses_rules_adamw_would_drop(tmp_path, tamper):
    cfg, _ = _tiny_config(tmp_path, f"drop-{tamper}", "llama")
    model = construct(cfg)
    info = initialize(cfg, model)
    name = next(iter(info["rules"]))
    if tamper == "not_adamw":       # refused against the arm's descriptor where its groups are rendered
        info["rules"] = {**info["rules"], name: replace(info["rules"][name], stock=None)}
        expected, error = "torch.optim.None where the descriptor executes torch.optim.AdamW", ValueError
    else:
        info["rules"] = {**info["rules"], name: replace(info["rules"][name], lr=None)}
        expected, error = "never be updated", ValueError
    with pytest.raises(error, match=expected):
        arms.make_groups(cfg, model, info)


def test_engine_arm_refuses_a_group_missing_an_adamw_hyperparameter(tmp_path):
    cfg, _ = _tiny_config(tmp_path, "drop-incomplete", "llama")
    model, groups, info = build(cfg)
    arms._require_adamw_executes_rules(info["rules"], model, groups)
    del groups[0]["eps"]
    with pytest.raises(ValueError, match=f"missing an AdamW hyperparameter.*{groups[0]['name']}"):
        arms._require_adamw_executes_rules(info["rules"], model, groups)


def test_the_trainer_waits_as_long_as_the_probe_for_the_slowest_rank_to_trace(monkeypatch):
    seen = {}
    monkeypatch.setenv("WORLD_SIZE", "2")
    monkeypatch.setattr(train.dist, "is_initialized", lambda: False)
    monkeypatch.setattr(train.dist, "init_process_group", lambda backend, **options: seen.update(backend=backend, **options))
    train._distributed(torch.device("cpu"))
    assert seen == {"backend": "gloo", "timeout": timedelta(minutes=60)}


def test_deepseek_traced_at_four_experts_transfers_its_routed_eps_from_an_eight_expert_reference(tmp_path):
    """DeepSeek-V4.1 traced at 4 and 8 experts (base 4) with its reference at 8, as the release sweep's is: each routed
    eps rests on its selection's tail (`route.SelectionTail`), which the reference (P k / N = 128) and a 4-expert
    target (256) both lie in over the reference run's steps, so it admits the expert-count transfer. At the width
    target the routed rules are refused only by the mHC norms' premised ends, given no evidence (the premise test
    below); at the reference's width their eps groups render as the rule moves them; at 64 experts (P k / N = 32) the
    target leaves the region and is refused, as is any move with the run's steps undeclared. At the release sweep's proxy counts
    (128 x 1024 positions per step, top 2 of 8 experts, its T = D / B steps) c = 32768 clears the bound's
    8 ln(N T / eta)."""
    from tensor_engine.exponents import joint
    from tensor_engine.torch_bridge import param_groups
    cfg, _ = _tiny_config(tmp_path, "deepseek-experts", "deepseek", width=128,
                          reference={"width": 64, "depth": 1, "experts": 8, "batch_seqs": 4, "tokens": 512})
    traced, _, rules = arms.engine(cfg)
    tuned, at = (traced.ratios(scale, set()) for scale in (arms.tuned_scale(cfg), arms.target_scale(cfg)))
    assert (tuned["experts"], at["experts"]) == (2, 1)
    routed = {name: rule for name, rule in rules.items() if any(p.tail is not None for p in rule.past_crossover)}
    assert len(routed) == 8
    mhc = {"enc.0.attn.body.kv_norm.weight", "enc.0.attn.body.c_norm.weight", "kv_global_norm.weight",
           "dec.0.attn.body.kv_norm.weight"}
    steps = arms.reference_run(cfg)
    assert all({p.tensor for p in rule.past_crossover if p.excludes(at, reference=tuned, steps=steps)} == mhc
               for rule in routed.values())
    params = {name: torch.zeros(1, requires_grad=True) for name in routed}

    def groups(target, run=steps):
        ratios = {axis: target[axis] / tuned[axis] for axis in target.keys() & tuned.keys()}
        found = param_groups(params, routed, ratios, 1e-3, cfg.eps, base_betas=tuple(cfg.betas), branch_ratios=target,
                             branch_reference=tuned, base_steps=run, stock=True)    # AdamW, as `arms.make_groups`
        return ratios, {g["name"]: g["eps"] for g in found}
    same_width = {**at, "width": tuned["width"]}
    ratios, rendered = groups(same_width)
    assert rendered == {name: joint(rule.eps, ratios, name).value(ratios, cfg.eps) for name, rule in routed.items()}
    with pytest.raises(DerivationError, match="every member's count at every step within"):
        groups({**same_width, "experts": 16})
    with pytest.raises(DerivationError, match="the run's steps are not declared"):
        groups(same_width, None)
    proxy = sweep.base_config("small", "P", "deepseek", "engine", *sweep.PROTOCOL["proxy"]["deepseek"], -8, 0)
    positions = proxy["batch_seqs"] * proxy["seq"]
    for tail in {p.tail for rule in routed.values() for p in rule.past_crossover if p.tail is not None}:
        batch = Fraction(positions) / tail.positions[0]
        reference, target = {"batch": batch, "experts": 2}, {"batch": batch, "experts": 1}
        assert tail.selected[0] * math.prod(Fraction(reference.get(axis, 1)) ** order
                                            for axis, order in tail.selected[1]) == 32768, tail
        assert tail.refusal(reference, target, Run(Fraction(proxy["tokens"], positions), arms.EXECUTED)) is None


def _deepseek_run(root, name, **changes):
    """Train a tiny DeepSeek-V4.1 engine run (the trace's base width 64 unless ``changes`` say); its config."""
    cfg, path = _tiny_config(root, name, "deepseek", **changes)
    assert train_main(path) == 0
    return cfg


@pytest.mark.parametrize("check", [None, "no base run", *PREMISE_CHECKS])
def test_deepseek_applies_its_width_target_once_its_own_runs_confirm_its_premises(tmp_path, monkeypatch, check):
    """DeepSeek-V4.1's kv, c and global kv norms read the mHC streams and the compressor pool: each eps-free end is
    located under its premises (`PastCrossover.premise`). A run reads every premise check they name on its own first
    forwards at init, step 0's micro-batches as trained (`premises`), and records them with its provenance; at 2x the
    base width a base value's premise also needs the base build's run's reading (the sweep's base run, same seed and
    code): with it the target applies; without it the run refuses before its first step; one check's reading refuted
    at the target (``check``, planted on its real reading) refuses it, naming its sites."""
    from tensor_engine import validate
    from tensor_engine.validate import CheckReading
    monkeypatch.setenv("RELEASE_ROOT", str(tmp_path))
    _write_data(tmp_path)
    cfg, path = _tiny_config(tmp_path, "deepseek-target", "deepseek", width=128)
    traced, _, rules = arms.engine(cfg)
    ends = [p for rule in rules.values() for p in rule.past_crossover if p.tail is None]
    assert {p.tensor for p in ends} == {"enc.0.attn.body.kv_norm.weight", "enc.0.attn.body.c_norm.weight",
                                        "kv_global_norm.weight", "dec.0.attn.body.kv_norm.weight"}
    assert all(p.at is not None and p.premise for p in ends)
    sites = {s for p in ends for s in p.premise}
    if check == "no base run":
        with pytest.raises(DerivationError, match="located under the premises of"):
            train_main(path)
        assert not _records(tmp_path, cfg.name, "train")
        logged = _records(tmp_path, cfg.name, "premises")
        assert len(logged) == 1 and not sites <= set(logged[0]["confirmed"])
        return
    base = _deepseek_run(tmp_path, "deepseek-base")
    if check is not None:
        real, refuted = validate.PREMISE_READINGS[check], []

        def planted(model, **options):
            reading = real[0](model, **options)
            refuted.extend(reading.margins)
            return CheckReading({site: (0.0,) for site in reading.margins}, reading.unmeasured, reading.partial)
        monkeypatch.setitem(validate.PREMISE_READINGS, check, (planted, real[1]))
        with pytest.raises(DerivationError, match="located under the premises of") as error:
            train_main(path)
        assert refuted and any(site in str(error.value) for site in refuted), (refuted, error.value)
        assert not _records(tmp_path, cfg.name, "train")
        return
    assert train_main(path) == 0
    for run in (base, cfg):
        logged = _records(tmp_path, run.name, "premises")
        assert len(logged) == 1 and sites <= set(logged[0]["confirmed"])
        assert logged[0]["builds"]["reference"]["batch"] != run.batch_seqs and not logged[0]["reference_confirmed"]
        assert "step 0's 2 micro-batches of 4 windows" in logged[0]["windows"]
        model = arms.run_model(run)
        arms.initialize(run, model)
        assert logged[0]["init_digest"] == premises.init_digest(model)     # the run's own draw


def test_the_premises_are_read_on_the_trained_forward(tmp_path, monkeypatch):
    """The trainer's sparse MoE executor matches the traced dense path in float64 only (BF16 rounding makes them
    differ): a run reads its premises on the forward it trains on, so a routed output going non-finite outside float64
    refuses the run before its first step, where reading the traced reference path would have passed it."""
    from experiments.models import deepseek
    real = deepseek.sparse_swiglu_route

    def drifting(x, *args, **kwargs):
        out = real(x, *args, **kwargs)
        return out if x.dtype == torch.float64 else out * math.nan
    monkeypatch.setattr(deepseek, "sparse_swiglu_route", drifting)
    monkeypatch.setenv("RELEASE_ROOT", str(tmp_path))
    _write_data(tmp_path)
    with pytest.raises(DerivationError, match="premise") as error:
        _deepseek_run(tmp_path, "deepseek-drift")
    assert "non-finite" in str(error.value) or "located under the premises of" in str(error.value), error.value
    assert not _records(tmp_path, "deepseek-drift", "train")
    assert not list((tmp_path / "runs" / "deepseek-drift").glob("ckpt/step_*"))


@pytest.mark.parametrize("unread", [False, True])
def test_a_premise_run_fails_loudly_where_it_reads_no_value(tmp_path, monkeypatch, unread):
    """A premise run is evidence for other runs: one leaving a site unread (on a GPU, FSDP's forward on DTensors, say)
    fails, its record kept, rather than finishing with nothing the runs waiting on it can use."""
    from tensor_engine import validate
    from tensor_engine.validate import CheckReading
    monkeypatch.setenv("RELEASE_ROOT", str(tmp_path))
    _write_data(tmp_path)
    cfg, path = _tiny_config(tmp_path, "deepseek-premise", "deepseek", stage=sweep.PREMISE, tokens=8 * 128)
    if unread:
        real = validate.PREMISE_READINGS["pool_output_floor"]

        def planted(model, **options):
            reading = real[0](model, **options)
            return CheckReading({}, {**reading.unmeasured, **{site: "planted" for site in reading.margins}})
        monkeypatch.setitem(validate.PREMISE_READINGS, "pool_output_floor", (planted, real[1]))
        with pytest.raises(DerivationError, match="the premise run read no value at .*planted"):
            train_main(path)
    else:
        assert train_main(path) == 0
    [logged] = _records(tmp_path, cfg.name, "premises")
    assert bool(logged["unread"]) == unread and (tmp_path / "runs" / cfg.name / premises.RECORD).exists()
    assert (tmp_path / "runs" / cfg.name / "final.json").exists() != unread


@pytest.mark.skipif(torch.cuda.device_count() < 2, reason="the release path: two CUDA ranks")
def test_a_two_rank_cuda_ddp_premise_run_reads_its_premises_under_bf16_autocast(tmp_path, monkeypatch):
    """The release premise path, as the DeepSeek runs train (DDP over NCCL, BF16 autocast, activation checkpointing):
    every premise site is read, and the run finishes."""
    monkeypatch.setenv("RELEASE_ROOT", str(tmp_path))
    _write_data(tmp_path)
    cfg, path = _tiny_config(tmp_path, "deepseek-cuda", "deepseek", stage=sweep.PREMISE, ranks_per_node=2,
                             act_ckpt=True, tokens=8 * 128)
    _train_two_processes(tmp_path, path, seconds=900)
    [logged] = _records(tmp_path, cfg.name, "premises")
    assert not logged["unread"] and "BF16 autocast" in logged["windows"], logged
    assert (tmp_path / "runs" / cfg.name / "final.json").exists()


@pytest.mark.skipif(not os.environ.get("RELEASE_COST_PROBE") or not torch.cuda.is_available(),
                    reason="opt-in (RELEASE_COST_PROBE=1, a GPU): the release micro-batch, ~18.4 GiB for its logits")
def test_the_observers_step0_cost_at_the_release_micro_batch(capsys):
    """Prints an estimate of the observer's step-0 cost: one unwrapped micro-batch at the release size, without and
    with the observer."""
    release = RunConfig(**{**sweep.base_config("small", "W", "deepseek", "engine", 512, 4, -10.0, 1), "name": "cost"})
    for observe in (False, True):
        seconds, peak = _step0_cost(release, torch.device("cuda", 0), observe)
        with capsys.disabled():
            print(f"step 0, {release.micro_seqs} x {release.seq} tokens, observed={observe}: {seconds:.2f} s, "
                  f"peak {peak / 2**30:.2f} GiB allocated")


def _step0_cost(cfg, device, observe):
    """(seconds, CUDA peak bytes allocated) of one step-0 micro-batch's forward, loss and backward of a fresh ``cfg``
    model as `train` runs it (unwrapped), observed and read or not, after one unobserved warm-up of the same."""
    gc.collect()
    torch.cuda.empty_cache()
    model = arms.run_model(cfg)
    arms.initialize(cfg, model)
    model.to(device)
    inputs, targets = (torch.randint(cfg.vocab, (cfg.micro_seqs, cfg.seq), device=device) for _ in range(2))
    reader = premises.reader(cfg, model, device, inputs) if observe else None
    if cfg.act_ckpt:
        for block in model.blocks if cfg.arch == "llama" else [*model.enc, *model.dec]:
            checkpoint(block)

    def step(read):
        with arms.autocast(device), observed(reader.found) if read else nullcontext() as forward:
            logits = model(inputs)
            loss, terms = train.training_loss(model, logits, targets)
            loss = loss + sum(terms, logits.new_zeros(()))
        loss.backward()
        if read:
            reader.read(forward)
        model.zero_grad(set_to_none=True)

    step(False)
    torch.cuda.synchronize(device)
    torch.cuda.reset_peak_memory_stats(device)
    start = time.perf_counter()
    step(observe)
    torch.cuda.synchronize(device)
    return time.perf_counter() - start, torch.cuda.max_memory_allocated(device)


@pytest.mark.skipif(sys.platform == "win32", reason="gloo cannot bind the hostname on Windows")
def test_a_two_rank_fsdp_premise_run_fails_loudly(tmp_path, monkeypatch):
    """FSDP2 delivers operands through ``view_as`` by its hooks and frees and regrows its parameters' storages in the
    forward (``untyped_storage``, `observed.EXPOSURES`), so the observer reads no value: a premise run on two gloo ranks
    of the trainer's own FSDP wrapping fails loudly, its record saying why."""
    monkeypatch.setenv("RELEASE_ROOT", str(tmp_path))
    _write_data(tmp_path)
    cfg, path = _tiny_config(tmp_path, "deepseek-fsdp", "deepseek", stage=sweep.PREMISE, parallel="fsdp",
                             ranks_per_node=2, tokens=8 * 128)
    with pytest.raises(torch.multiprocessing.ProcessRaisedException, match="the premise run read no value"):
        _train_two_processes(tmp_path, path, seconds=900)    # the premise read takes ~400 s per rank on CPU
    [logged] = _records(tmp_path, cfg.name, "premises")
    assert logged["unread"] and all("hooks delivered other operands" in why or "exposed memory" in why
                                    for why in logged["unread"].values()), logged["unread"]
    assert not (tmp_path / "runs" / cfg.name / "final.json").exists()


def test_no_release_run_with_premise_sites_is_sharded(tmp_path):
    """Premises are read on unsharded forwards alone (FSDP2's exposes storage: above): every release run of DeepSeek,
    whose locations rest on premises, is replicated (DDP), and Llama's rest on none."""
    for variant in sweep.PROTOCOL["variants"]:
        for stage in ("W", "L", "P", "T", "XT"):
            for width, depth in sweep._shape(stage, "deepseek", variant):
                config = sweep.base_config(variant, stage, "deepseek", "engine", width, depth, -8, 0)
                assert config["parallel"] == "ddp", (variant, stage, width, depth)
    assert not arms.premised(arms.engine(_tiny_config(tmp_path, "llama-sites", "llama")[0])[1])


@pytest.mark.parametrize("seed", [7, 8])
def test_a_resume_carries_only_its_own_draws_evidence(tmp_path, monkeypatch, seed):
    """A checkpoint carries its run's init read with its provenance (seed, code, init digest): a run of the same draw
    resumes from it at 2x the base width; one at another seed (whose draw the evidence is not about) refuses before
    training on it."""
    monkeypatch.setenv("RELEASE_ROOT", str(tmp_path))
    monkeypatch.setattr(train, "_prune", lambda run, final: None)    # its final checkpoint is resumed below
    _write_data(tmp_path)
    _deepseek_run(tmp_path, "deepseek-base")
    _deepseek_run(tmp_path, "deepseek-first", width=128)
    cfg, path = _tiny_config(tmp_path, f"deepseek-resumed-{seed}", "deepseek", width=128, seed=seed)
    first, resumed = tmp_path / "runs" / "deepseek-first", tmp_path / "runs" / cfg.name
    shutil.copytree(first / "ckpt", resumed / "ckpt")
    shutil.copy(first / "log.jsonl", resumed / "log.jsonl")
    if seed == 7:
        assert train_main(path) == 0
        return
    with pytest.raises(DerivationError, match="carries no premise evidence of this run's draw"):
        train_main(path)


@pytest.mark.parametrize("held", ["both", "target only", "reference only", "neither"])
def test_the_premise_gate_refuses_where_the_draw_and_groups_would(tmp_path, held):
    """`premises.require_premises` makes the branch checks of the draw (`arms._draw`) and the groups
    (`arms.make_groups`) at the run's confirmed sets: it refuses exactly where either of them would (the reference
    here is the base build, which needs no evidence; the target off it does)."""
    cfg = _tiny_config(tmp_path, f"deepseek-gate-{held}", "deepseek", width=128)[0]
    every = arms.premised(arms.engine(cfg)[1])
    confirmed = every if held in ("both", "target only") else frozenset()
    reference = every if held in ("both", "reference only") else frozenset()
    model = arms.construct(cfg)
    try:
        info = arms._draw(cfg, model, confirmed)
        arms.make_groups(cfg, model, {**info, "reference_confirmed": reference})
    except DerivationError:
        built = False
    else:
        built = True
    assert built == (held in ("both", "target only"))
    info = arms.initialize(cfg, arms.construct(cfg))
    if built:
        premises.require_premises(cfg, info, confirmed, reference)
    else:
        with pytest.raises(DerivationError, match="located under the premises of"):
            premises.require_premises(cfg, info, confirmed, reference)


@pytest.mark.parametrize("arm", ["sp", "engine"])
def test_a_four_window_run_of_one_batch_trains(tmp_path, monkeypatch, arm):
    """A run needing every one of its four windows reads no window past them: SP reads no premise; Llama's engine arm
    has no location resting on one, so it reads and records none."""
    monkeypatch.setenv("RELEASE_ROOT", str(tmp_path))
    _write_data(tmp_path, windows=4)
    cfg, path = _tiny_config(tmp_path, f"four-windows-{arm}", "llama", arm, batch_seqs=4, micro_seqs=4,
                             tokens=4 * 128, eval_tokens=128, final_eval_tokens=128)
    assert train_main(path) == 0
    assert _records(tmp_path, cfg.name, "train")
    assert not _records(tmp_path, cfg.name, "premises")
    assert not (tmp_path / "runs" / cfg.name / "premises.json").exists()
