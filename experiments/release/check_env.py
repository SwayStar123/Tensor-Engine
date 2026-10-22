"""Fail-closed JUPITER environment probes for the release run."""

from __future__ import annotations

from datetime import timedelta
import json
import os
from pathlib import Path
import socket
import time

import torch
import torch.distributed as dist

from experiments.models.deepseek import Dims, STREAMS, V41EncoderBlock
from experiments.models.llama import LlamaBlock
from experiments.release import arms
from experiments.release.config import RunConfig
from experiments.release.sweep import DEEPSEEK_DIMS, PROTOCOL, base_config


INIT_TIMEOUT_MINUTES = 60    # the first collective waits for the slowest node to start and import


def _artifact_payload(versions, world, compile_results, traces):
    hosts = {}
    for item in versions:
        hosts[item["host"]] = item["gpus"]
    return {
        "torch": versions[0]["torch"],
        "cuda": versions[0]["cuda"],
        "nccl": versions[0]["nccl"],
        "world": world,
        "nodes": len(hosts),
        "gpus_per_node": [hosts[name] for name in sorted(hosts)],
        "bf16": True,
        "flash_sdpa": True,
        "allreduce": True,
        "compile": compile_results,
        "trace": traces,
        "passed": True,
    }


def _distributed_probe(name, function, *, rank_zero_only=False):
    rank = dist.get_rank()
    value = None
    error = None
    if not rank_zero_only or rank == 0:
        try:
            value = function()
        except Exception as exc:
            error = f"{type(exc).__name__}: {exc}"
    reports = [None] * dist.get_world_size()
    dist.all_gather_object(reports, {"rank": rank, "value": value, "error": error})
    failures = [item for item in reports if item["error"]]
    if failures:
        detail = "; ".join(f"rank {item['rank']}: {item['error']}" for item in failures)
        raise RuntimeError(f"{name} probe failed: {detail}")
    return reports[0]["value"] if rank_zero_only else [item["value"] for item in reports]


def _deepseek_block(width=1024, dims=Dims(**DEEPSEEK_DIMS)):
    """The encoder block exactly as training builds it: sparse MoE and the indexer loss on."""
    return V41EncoderBlock(width, 8, 1, dims, sparse_moe=True, indexer_loss=True)


def _compile_block(block, value):
    block = block.cuda().to(torch.bfloat16)
    value = value.cuda().to(torch.bfloat16).requires_grad_(True)
    output = torch.compile(block)(value)
    output.float().square().mean().backward()
    torch.cuda.synchronize()
    if value.grad is None or not torch.isfinite(value.grad).all():
        raise RuntimeError("compiled backward produced no finite input gradient")
    return True


def _trace_arch(arch):
    width, depth = PROTOCOL["variants"]["small"]["targets"][arch]
    config = base_config("small", "T", arch, "engine", width, depth, -8, 1)
    config["name"] = f"check-env-{arch}"
    cfg = RunConfig(**config)
    started = time.perf_counter()
    _, derivation, _ = arms._engine(cfg)
    return {"seconds": time.perf_counter() - started, "issues": list(derivation.issues)}


def main():
    root = Path(os.environ["RELEASE_ROOT"])
    artifact = root / "check_env.json"
    local_rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local_rank)
    dist.init_process_group("nccl", timeout=timedelta(minutes=INIT_TIMEOUT_MINUTES))
    rank = dist.get_rank()
    if rank == 0:
        artifact.unlink(missing_ok=True)

    try:
        versions = _distributed_probe(
            "versions",
            lambda: {
                "host": socket.gethostname(),
                "torch": torch.__version__,
                "cuda": torch.version.cuda,
                "nccl": str(torch.cuda.nccl.version()),
                "gpus": torch.cuda.device_count(),
            },
        )
        if any(item["gpus"] != 4 for item in versions):
            raise RuntimeError(f"GPU count probe failed: {[(x['host'], x['gpus']) for x in versions]}")
        if len({item["torch"] for item in versions}) != 1 or len({item["cuda"] for item in versions}) != 1:
            raise RuntimeError("versions probe failed: torch/CUDA versions differ across ranks")

        _distributed_probe(
            "bf16",
            lambda: torch.cuda.is_bf16_supported()
            or (_ for _ in ()).throw(RuntimeError("bf16 unsupported")),
        )

        def flash():
            q = torch.randn(2, 8, 1024, 64, device="cuda", dtype=torch.bfloat16)
            with torch.nn.attention.sdpa_kernel(torch.nn.attention.SDPBackend.FLASH_ATTENTION):
                result = torch.nn.functional.scaled_dot_product_attention(q, q, q, is_causal=True)
            torch.cuda.synchronize()
            if not torch.isfinite(result).all():
                raise RuntimeError("flash SDPA returned non-finite values")
            return True

        _distributed_probe("flash_sdpa", flash)

        def allreduce():
            value = torch.tensor(float(dist.get_rank() + 1), device="cuda")
            dist.all_reduce(value)
            expected = dist.get_world_size() * (dist.get_world_size() + 1) / 2
            if value.item() != expected:
                raise RuntimeError(f"got {value.item()}, expected {expected}")
            return True

        _distributed_probe("allreduce", allreduce)
        compile_results = {
            "llama": _distributed_probe(
                "compile llama",
                lambda: _compile_block(
                    LlamaBlock(1024, 64, True, 1024),
                    torch.randn(1, 1024, 1024),
                ),
                rank_zero_only=True,
            ),
            "deepseek": _distributed_probe(
                "compile deepseek",
                lambda: _compile_block(
                    _deepseek_block(),
                    torch.randn(1, 1024, STREAMS, 1024),
                ),
                rank_zero_only=True,
            ),
        }
        traces = {
            arch: _distributed_probe(
                f"trace {arch}", lambda arch=arch: _trace_arch(arch), rank_zero_only=True
            )
            for arch in ("llama", "deepseek")
        }
        hosts = {}
        for item in versions:
            hosts[item["host"]] = item["gpus"]
        if len(hosts) != 2:
            raise RuntimeError(f"node topology probe failed: expected 2 hosts, found {sorted(hosts)}")
        payload = _artifact_payload(
            versions, dist.get_world_size(), compile_results, traces
        )
        if rank == 0:
            root.mkdir(parents=True, exist_ok=True)
            temporary = artifact.with_suffix(".json.tmp")
            temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
            os.replace(temporary, artifact)
    except Exception:
        if rank == 0:
            artifact.unlink(missing_ok=True)
        raise
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
