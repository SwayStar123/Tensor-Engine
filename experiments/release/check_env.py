"""Fail-closed JUPITER environment probes for the release run."""

from __future__ import annotations

import argparse
from datetime import timedelta
import importlib
from importlib import metadata
import json
import os
from pathlib import Path
import platform
import re
import resource
import shutil
import socket
import subprocess
import sys
import time

import torch
import torch.distributed as dist
from torch.distributed._composable import checkpoint

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # this checkout, not the editable install

from experiments.models.deepseek import Dims, STREAMS, V41EncoderBlock
from experiments.models.llama import LlamaBlock
from experiments.release import arms, preprocess
from experiments.release.config import RunConfig
from experiments.release.sweep import (
    DEEPSEEK_DIMS, GPUS_PER_NODE, MAX_ARRAY_SIZE, MAX_NODES, PROTOCOL, _estimate_params, _shape, base_config,
)
from experiments.release.train import INIT_TIMEOUT_MINUTES
from tensor_engine import ADAM, lint


REQUIREMENTS = Path(__file__).parent / "slurm" / "requirements.txt"    # pinned names that are also the import names
SHADOWABLE = ("torch", "numpy")    # the module provides them; a pip copy in the venv would shadow it
ELF_MACHINES = {"x86_64": 62, "aarch64": 183}
STAGE_SHAPES = ("W", "L", "D", "P", "T", "X")
QUOTA_TOOLS = (("jutil", "user", "dataquota"), ("mmlsquota",))    # JSC / GPFS; the first on PATH runs, its output is shown as is
LIVE_CHECKPOINTS = 3    # train._save writes a checkpoint before it deletes the one older than the previous
CHECKPOINT_BYTES_PER_PARAM = 12    # fp32 weight + Adam exp_avg + exp_avg_sq, once (measured: DCP dedups DDP replicas)
GIB = 2**30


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


def _require_nodes(versions):
    """The ranks span every node of the allocation, and at least two (the gate is a cross-node all-reduce)."""
    hosts = {item["host"] for item in versions}
    allocated = int(os.environ["SLURM_JOB_NUM_NODES"])
    if len(hosts) != allocated or allocated < 2:
        raise RuntimeError(
            f"node topology probe failed: {allocated} nodes allocated (at least 2 needed), ranks ran on {sorted(hosts)}"
        )


def _deepseek_block(width=1024, dims=Dims(**DEEPSEEK_DIMS)):
    """The encoder block exactly as training builds it: sparse MoE and the indexer loss on."""
    return V41EncoderBlock(width, 8, 1, dims, sparse_moe=True, indexer_loss=True)


def _target_config(arch):
    """The SMALL target run the probes stand in for."""
    width, depth = PROTOCOL["variants"]["small"]["targets"][arch]
    config = base_config("small", "T", arch, "engine", width, depth, -8, 1)
    config["name"] = f"check-env-{arch}"
    return config


def _compile_block(block, value, act_ckpt):
    """One block forward and backward as train.py runs it: fp32 parameters under bf16 autocast, checkpointed if the run is."""
    block = block.cuda()
    if act_ckpt:
        checkpoint(block)
    block.compile()
    value = value.cuda().requires_grad_(True)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        output = block(value)
    output.float().square().mean().backward()
    torch.cuda.synchronize()
    if value.grad is None or not torch.isfinite(value.grad).all():
        raise RuntimeError("compiled backward produced no finite input gradient")
    return True


def _compile_llama():
    config = _target_config("llama")
    block = LlamaBlock(config["width"], config["head_dim"], config["qk_norm"], config["seq"])
    value = torch.randn(config["micro_seqs"], config["seq"], config["width"])
    return _compile_block(block, value, config["act_ckpt"])


def _compile_deepseek():
    config = _target_config("deepseek")
    value = torch.randn(config["micro_seqs"], config["seq"], STREAMS, config["width"])
    return _compile_block(_deepseek_block(config["width"]), value, config["act_ckpt"])


def _trace_arch(arch):
    cfg = RunConfig(**_target_config(arch))
    started = time.perf_counter()
    traced, derivation, _ = arms._engine(cfg)
    findings = lint(traced, ADAM, training=arms.engine_training(traced.graph, derivation), derivation=derivation)
    return {
        "seconds": time.perf_counter() - started,
        "issues": list(derivation.issues),    # every issue, `NotMaximal` included: a report, not a gate
        "lint_findings": len(findings),    # reported, not gated
        "lint_messages": [str(finding) for finding in findings],
        "cumulative_peak_rss_gib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20,    # KiB on Linux; the process peak so far, later architectures include earlier ones
    }


def _elf_machine(path):
    with path.open("rb") as binary:
        header = binary.read(20)
    if header[:4] != b"\x7fELF":
        raise ValueError(f"{path} is not an ELF binary")
    return int.from_bytes(header[18:20], "little")


def _required_packages():
    pinned = [line.split("==")[0].strip().replace("-", "_") for line in REQUIREMENTS.read_text().splitlines() if line.strip()]
    return ("torch", "numpy", *pinned)


def _torch_origin_problem(torch_file):
    """torch must come from the route's provider: the PyTorch module, or the container's own Python prefix.

    A venv pip wheel or a ~/.local user-site copy is under neither, so both fail.
    """
    path = Path(torch_file).resolve()
    if os.environ.get("RELEASE_CONTAINER"):
        provider, label = sys.base_prefix, "the container's Python prefix (sys.base_prefix)"
    else:
        provider, label = os.environ.get("EBROOTPYTORCH"), "EBROOTPYTORCH"
        if not provider:
            return "EBROOTPYTORCH is not set: the PyTorch module is not loaded (or set RELEASE_CONTAINER for the container route)"
    if Path(provider).resolve() not in path.parents:
        return f"torch comes from {path}, not from {label} {provider}"
    return None


def _dependency_problems(machine, venv):
    info, problems = [], []
    for name in _required_packages():
        try:
            module = importlib.import_module(name)
        except Exception as exc:
            problems.append(f"{name}: import failed ({type(exc).__name__}: {exc})")
            continue
        try:
            version = metadata.version(name)
        except metadata.PackageNotFoundError:    # a module build without dist metadata
            version = getattr(module, "__version__", None)
        if version is None:
            problems.append(f"{name}: no distribution metadata and no __version__ in {module.__file__}")
        info.append(f"{name} {version} from {module.__file__}")
        if name in SHADOWABLE and venv and venv.resolve() in Path(module.__file__).resolve().parents:
            problems.append(f"{name} is a pip copy inside RELEASE_VENV and shadows the module's build; recreate the venv")
        if name == "torch" and (problem := _torch_origin_problem(module.__file__)):
            problems.append(problem)
        package = Path(module.__file__)
        binary = next(package.parent.rglob("*.so*"), None) if package.name == "__init__.py" else None    # pure Python ships none
        if binary is not None and _elf_machine(binary) != ELF_MACHINES[machine]:
            problems.append(f"{name}: {binary.name} is built for ELF machine {_elf_machine(binary)}, this host is {machine}")
    return info, problems


def _gpu_problems():
    if torch.version.cuda is None:
        return [f"torch {torch.__version__} is built without CUDA (a pip CPU wheel shadowing the module's torch?)"]
    if not torch.cuda.is_available():
        return [f"torch {torch.__version__} (CUDA {torch.version.cuda}) sees no GPU"]
    return []


def storage_estimate(variant):
    """Bytes of the in-flight checkpoints at the heaviest moment and of the token shards.

    A finished run keeps no checkpoint (train._finish; a diverged one keeps its last, rare and not counted), so only
    live runs count: MAX_NODES nodes of the planned shape with the most state, each run with LIVE_CHECKPOINTS
    checkpoints of fp32 weights + Adam moments that DCP writes once under DDP and sharded under FSDP. Logs and
    final.json are negligible.
    """
    in_flight = tokens = 0
    for arch in ("llama", "deepseek"):
        for stage in STAGE_SHAPES:
            for width, depth in _shape(stage, arch, variant):
                config = base_config(variant, stage, arch, "engine", width, depth, -8, 1)
                runs = MAX_NODES // config["nodes"]
                in_flight = max(in_flight, runs * LIVE_CHECKPOINTS * CHECKPOINT_BYTES_PER_PARAM * _estimate_params(arch, width, depth))
                tokens = max(tokens, config["tokens"])
    return in_flight, 2 * tokens


def _directory(name, problems):
    value = os.environ.get(name)
    if not value:
        problems.append(f"{name} is not set")
        return None
    path = Path(value)
    home = Path.home().resolve()
    if not path.is_absolute():
        problems.append(f"{name}={value} is not absolute")
    elif path.resolve() == home or home in path.resolve().parents:
        problems.append(f"{name}={value} is under $HOME ({home}); its quota is small, use a SCRATCH or PROJECT path")
    elif not path.is_dir() or not os.access(path, os.W_OK | os.X_OK):
        problems.append(f"{name}={value} is not an existing writable directory")
    else:
        return path
    return None


def _quota():
    """The site's quota tool output next to the estimate: free space on GPFS is the filesystem's, not the project's."""
    for command in QUOTA_TOOLS:
        if shutil.which(command[0]):
            try:
                run = subprocess.run(command, capture_output=True, text=True, timeout=60)
            except (OSError, subprocess.TimeoutExpired) as exc:
                return f"quota: `{' '.join(command)}` failed ({type(exc).__name__}: {exc})"
            return f"quota: `{' '.join(command)}` exit {run.returncode}:\n{run.stdout.strip()}\n{run.stderr.strip()}".strip()
    return "quota not checked (no jutil or mmlsquota on PATH)"


def _storage_problems(root, variant, data_present):
    checkpoints, shards = storage_estimate(variant)
    needed = checkpoints + (0 if data_present else shards)
    free = shutil.disk_usage(root).free
    message = (
        f"{root}: {free / GIB:.0f} GiB filesystem free space, need about {needed / GIB:.0f} GiB for {variant} "
        f"({checkpoints / GIB:.0f} GiB in-flight checkpoints on {MAX_NODES} nodes"
        f"{'' if data_present else f' + {shards / GIB:.0f} GiB tokens'})\n{_quota()}"
    )
    return message, ([] if free >= needed else [f"not enough disk: {message}"])


def _array_size_problems():
    """Slurm's MaxArraySize (`scontrol show config`) against the MAX_ARRAY_SIZE the arrays are split to."""
    try:
        run = subprocess.run(["scontrol", "show", "config"], capture_output=True, text=True, timeout=60)
    except (OSError, subprocess.TimeoutExpired) as exc:
        return [f"cannot read Slurm's MaxArraySize: `scontrol show config` failed ({type(exc).__name__}: {exc})"]
    found = re.search(r"^MaxArraySize\s*=\s*(\d+)\s*$", run.stdout, re.MULTILINE)
    if run.returncode or not found:
        return [f"cannot read Slurm's MaxArraySize: `scontrol show config` exit {run.returncode} names none"]
    if int(found[1]) < MAX_ARRAY_SIZE:
        return [f"Slurm's MaxArraySize {found[1]} is below the {MAX_ARRAY_SIZE} the arrays are split to (sweep.MAX_ARRAY_SIZE)"]
    return []


def _offline_problems(root, verify_data):
    problems = []
    for name in ("sources.json", preprocess.TOKENIZER, preprocess.REFERENCE):
        if not (root / "source" / name).is_file():
            problems.append(f"missing {root / 'source' / name}; run preprocess download on the login node")
    data = root / "data"
    if not (data / "manifest.json").is_file():
        problems.append(f"missing {data / 'manifest.json'}; run preprocess tokenize")
    elif verify_data and not preprocess.verify(data):
        problems.append(f"{data} fails preprocess verify")
    return problems


def _cpu_info(info):
    """The cores this process may run on; JUPITER's 288 per booster node (4 x 72 Grace cores) is an assumption this cannot verify offline."""
    cores = len(os.sched_getaffinity(0))
    info.append(f"{cores} cores in the affinity mask")
    requested = int(os.environ.get("SLURM_CPUS_PER_TASK", 0))
    return [f"affinity mask has {cores} cores, the job asked for {requested} per task"] if cores < requested else []


def env_preflight(*, gpu):
    """The install checks every node needs and no release input: dependencies, torch origin, directories; ``gpu`` adds CUDA and the CPU mask."""
    machine = platform.machine()
    info, problems = [f"machine {machine}"], []
    if machine not in ELF_MACHINES:
        return info, [f"unsupported machine {machine}"]
    _directory("RELEASE_ROOT", problems)
    venv = _directory("RELEASE_VENV", problems)
    found, found_problems = _dependency_problems(machine, venv)
    info += found
    problems += found_problems
    if gpu:
        problems += _gpu_problems() + _cpu_info(info)
    return info, problems


def release_preflight(variant):
    """The login-node check: the environment plus Slurm's array limit, the release inputs, their hashes and the disk
    estimate."""
    info, problems = env_preflight(gpu=False)
    problems += _array_size_problems()
    root = _directory("RELEASE_ROOT", [])
    if root:
        problems += _offline_problems(root, verify_data=True)
        message, storage = _storage_problems(root, variant, (root / "data" / "manifest.json").is_file())
        info.append(message)
        problems += storage
    return info, problems


def main():
    root = Path(os.environ["RELEASE_ROOT"])
    artifact = root / "check_env.json"
    artifact.unlink(missing_ok=True)    # an earlier pass must not stand for this run
    _, problems = env_preflight(gpu=True)    # before any collective, so a bad install fails every rank at once
    if problems:
        raise RuntimeError("preflight failed:\n" + "\n".join(problems))
    local_rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local_rank)
    dist.init_process_group("nccl", timeout=timedelta(minutes=INIT_TIMEOUT_MINUTES))
    rank = dist.get_rank()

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
        if any(item["gpus"] != GPUS_PER_NODE for item in versions):
            raise RuntimeError(f"GPU count probe failed: {[(x['host'], x['gpus']) for x in versions]}")
        if len({item["torch"] for item in versions}) != 1 or len({item["cuda"] for item in versions}) != 1:
            raise RuntimeError("versions probe failed: torch/CUDA versions differ across ranks")
        _require_nodes(versions)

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
            "llama": _distributed_probe("compile llama", _compile_llama, rank_zero_only=True),
            "deepseek": _distributed_probe("compile deepseek", _compile_deepseek, rank_zero_only=True),
        }
        traces = {
            arch: _distributed_probe(
                f"trace {arch}", lambda arch=arch: _trace_arch(arch), rank_zero_only=True
            )
            for arch in ("llama", "deepseek")
        }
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


def cli(argv=None):
    parser = argparse.ArgumentParser(description="--preflight env|release checks the install; without it, the 2-node GPU probes")
    parser.add_argument("--preflight", choices=("env", "release"), help="env: this node's install; release: login node, adds the release inputs and disk")
    parser.add_argument("--gpu", action="store_true", help="with --preflight env: also require CUDA and the job's cores")
    parser.add_argument("--variant", default="small", choices=sorted(PROTOCOL["variants"]), help="sizes the release disk estimate")
    args = parser.parse_args(argv)
    if args.preflight != "env" and args.gpu:
        parser.error("--gpu only applies to --preflight env")
    if not args.preflight:
        main()
        return 0
    info, problems = release_preflight(args.variant) if args.preflight == "release" else env_preflight(gpu=args.gpu)
    print("\n".join(info))
    for problem in problems:
        print(f"PREFLIGHT FAIL: {problem}", file=sys.stderr)
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(cli())
