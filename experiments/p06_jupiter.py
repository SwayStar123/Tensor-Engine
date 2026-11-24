"""Package the P0.6 validation runs for the JUPITER release harness."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import shlex
import signal
import subprocess
import sys
import tarfile
import urllib.request
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.stats import t

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # this checkout, not the editable install

from experiments.reporting import bootstrap_optimum, drift, quadratic_optimum  # shared release statistics
from experiments.release.sweep import array_jobs

SEEDS = range(5)
EXPERIMENTS = ("lora", "hyperp", "rank", "frontier", "mhc")
# Placeholder estimates, replaced by measured shard timings after the first collection.
RUN_HOURS = {("lora", 256): 0.4, ("lora", 512): 0.8, ("lora", 1024): 1.6,
             ("hyperp", "width"): 0.7, ("hyperp", "depth"): 0.7,
             ("rank", "width"): 0.7, ("rank", "depth"): 0.7,
             ("frontier", 600): 0.5, ("frontier", 2000): 1.5,
             ("mhc", 600): 0.6, ("mhc", 2000): 1.8}
REQUEUE_CODE = 3    # pack.sbatch requeues an element whose tasks exit with it
CIFAR_URL = "https://www.cs.toronto.edu/~kriz/cifar-10-python.tar.gz"
CIFAR_MD5 = "c58f30108f718f92721af3b95e74349a"    # published with the archive
CIFAR_FILES = (*(f"data_batch_{i}" for i in range(1, 6)), "test_batch", "batches.meta")
TINYSTORIES = ("roneneldan/TinyStories", "TinyStoriesV2-GPT4-valid.txt")


@dataclass(frozen=True)
class Task:
    script: str
    args: tuple[str, ...]


def _task(script: str, *args) -> Task:
    return Task(script, tuple(str(value) for value in args))


def _matrix() -> dict[str, tuple[Task, ...]]:
    out: dict[str, list[Task]] = {name: [] for name in EXPERIMENTS}
    for width in (256, 512, 1024):
        for group in ("baselines_wide", "radius"):
            for seed in SEEDS:
                out["lora"].append(_task("lora_gap", "--width", width, "--depth", 4, "--steps", 1000,
                                         "--variants", group, "--seeds", seed))
    axes = (("vit", "width", (64, 128, 256, 512, 1024), 128, 4),
            ("resnet", "width", (16, 32, 64, 128, 256), 64, 2),
            ("vit", "depth", (2, 4, 8, 16, 32), 128, 4),
            ("resnet", "depth", (2, 4, 8, 16), 64, 2))
    for task, axis, values, width, depth in axes:
        for method in ("hyperp", "hyperp_spectral", "mup"):
            for value in values:
                for seed in SEEDS:
                    fixed = ("--depth", depth) if axis == "width" else ("--width", width)
                    common = ("--task", task, "--axis", axis, "--values", value, *fixed,
                              "--steps", 2000, "--seeds", seed)
                    out["hyperp"].append(_task("xarch_transfer", *common, "--methods", method, "--spacing", 0.5,
                                               "--reference", values[0]))
                    out["rank"].append(_task("sphere_step_rank", *common, "--methods", method))
    widths = (64, 128, 256, 512, 1024)
    for value in widths:
        for seed in SEEDS:
            out["hyperp"].append(_task("xarch_transfer", "--task", "vit", "--axis", "width",
                "--values", value, "--depth", 4, "--steps", 8000, "--seeds", seed,
                "--methods", "hyperp", "--spacing", 0.5, "--reference", widths[0]))
    lrs = ",".join(f"{x / 2:g}" for x in range(-20, -7))
    for arm in ("engine", "published"):
        for axis, values, horizons in (("width", (64, 128, 256, 512), (600, 2000)),
                                       ("depth", (1, 2, 4, 8), (600,))):
            for value in values:
                for steps in horizons:
                    for seed in SEEDS:
                        out["frontier"].append(_task("frontier_transfer", "--model", "deepseek_v4",
                            "--arm", arm, "--axis", axis, "--values", value, "--width", 64,
                            "--lrs", lrs, "--steps", steps, "--seeds", seed, "--shard", "--reference", values[0]))
    for arm in ("engine", "published"):
        for depth in (1, 2, 4, 8, 16):
            for steps in (600, 2000):
                for seed in SEEDS:
                    out["mhc"].append(_task("mhc_grown_coherence", "--models", "deepseek_v4",
                        "--arms", arm, "--depths", depth, "--steps", steps, "--seeds", seed))
    return {name: tuple(tasks) for name, tasks in out.items()}


MATRIX = _matrix()


def task_id(index: int) -> str:
    return f"{index:04d}"


def selected(value: str) -> tuple[str, ...]:
    names = tuple(value.split(","))
    unknown = sorted(set(names) - set(EXPERIMENTS))
    if unknown:
        raise ValueError(f"unknown experiments: {', '.join(unknown)}")
    return names


def _require_env(name: str) -> str:
    try:
        return os.environ[name]
    except KeyError as error:
        raise RuntimeError(f"{name} is required: export it as for the other release stages "
                           "(experiments/release/slurm/env.sh)") from error


def release_root() -> Path:
    return Path(_require_env("RELEASE_ROOT"))


def staged_inputs(root: Path) -> dict[str, Path]:
    """The input caches env.sh exports under RELEASE_ROOT; prefetch must fill the ones the tasks will read."""
    return {"HF_HOME": root / "cache" / "hf", "TE_DATA": root / "p06" / "data",
            "TE_BASES": root / "p06" / "bases"}


def _in_release_env(command: str) -> str:
    return f"source experiments/release/slurm/env.sh && {command}"


def release_python() -> str:
    """The `release_python` array of env.sh as a shell command (python cannot read a bash array, so this mirrors
    env.sh, from the same RELEASE_VENV / RELEASE_CONTAINER): tasks run on the host under pack.sbatch, never the
    generating shell's `python`."""
    python = f"{_require_env('RELEASE_VENV')}/bin/python"
    container = os.environ.get("RELEASE_CONTAINER")
    return shlex.join(["apptainer", "exec", "--nv", container, python] if container else [python])


def write_tasks(out_dir: Path, names: tuple[str, ...]) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    python = release_python()
    tasks = {name: [f"{python} -m experiments.p06_jupiter run {name} {task_id(i)}" for i in range(len(MATRIX[name]))]
             for name in names}
    elements = [(1, math.ceil(len(lines) / 4)) for lines in tasks.values()]    # pack.sbatch: 4 tasks per one-node element
    arrays = array_jobs(elements)
    for i, (name, lines) in enumerate(tasks.items()):
        path = out_dir / f"p06_{name}.txt"
        estimate = sum(_run_hours(name, task) for task in MATRIX[name])
        path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        print(f"{path}: {len(lines)} tasks; estimated {estimate:.1f} GPU-hours (placeholder)")
        for _, _, offset, count, throttle in (array for array in arrays if array[0] == i):
            print(f'sbatch --account="$ACCOUNT" --array=0-{count - 1}%{throttle} experiments/release/slurm/pack.sbatch {path} 4 {offset}')
    print(f"total: {sum(map(len, tasks.values()))} tasks")
    print("before submitting, on the login node (compute nodes are offline): "
          + _in_release_env(f"{python} -m experiments.p06_jupiter prefetch"))


def _arg(task, name):
    return task.args[task.args.index(name) + 1]


def _run_hours(name, task):
    if name == "lora":
        size = int(_arg(task, "--width"))
    elif name in ("hyperp", "rank"):
        size = _arg(task, "--axis")
    else:
        size = int(_arg(task, "--steps"))
    return RUN_HOURS[(name, size)]


def run_task(name: str, identifier: str) -> int:
    index = int(identifier)
    if identifier != task_id(index) or index < 0 or index >= len(MATRIX[name]):
        raise ValueError(f"unknown {name} task id {identifier}")
    root = release_root() / "p06" / name
    root.mkdir(parents=True, exist_ok=True)
    done = root / f"{identifier}.done"
    task = MATRIX[name][index]
    if done.exists() and _validate_shard(name, task, _load(root / f"{identifier}.jsonl")):
        return 0
    shard = root / f"{identifier}.jsonl"
    # A killed task leaves a partial shard: the scripts append cell by cell and skip cells already in --out, so
    # the rerun resumes it, and only a clean exit plus a full validation writes the done marker.
    command = [sys.executable, "-m", f"experiments.{task.script}", *task.args, "--out", str(shard)]
    stopped = []
    child = None

    def stop(*_):    # pack.sbatch's SIGUSR1, ahead of the time limit
        stopped.append(True)
        if child is not None:
            child.terminate()

    previous = signal.signal(signal.SIGUSR1, stop)
    try:
        child = subprocess.Popen(command)
        if stopped:    # the signal landed before child was bound
            child.terminate()
        code = child.wait()
    finally:
        signal.signal(signal.SIGUSR1, previous)
    if code == 0:
        _validate_shard(name, task, _load(shard))
        done.touch()
    return REQUEUE_CODE if stopped and code != 0 else code


def prefetch() -> int:
    """Fetch the datasets the tasks read (login node: compute nodes are offline) and check every input."""
    stray = [f"{name}={os.environ.get(name, '<unset>')} (env.sh: {path})"
             for name, path in staged_inputs(release_root()).items() if os.environ.get(name) != str(path)]
    if stray:
        raise RuntimeError("prefetch would fill caches the tasks never read; source "
                           f"experiments/release/slurm/env.sh first: {'; '.join(stray)}")
    from experiments import tinystories
    from experiments import xarch_common as xc
    if not all((xc.data_root() / "cifar-10-batches-py" / name).is_file() for name in CIFAR_FILES):    # a partial extraction counts as absent
        xc.data_root().mkdir(parents=True, exist_ok=True)
        archive, _ = urllib.request.urlretrieve(CIFAR_URL)
        try:
            digest = hashlib.md5(Path(archive).read_bytes()).hexdigest()
            if digest != CIFAR_MD5:
                raise RuntimeError(f"{CIFAR_URL} has md5 {digest}, expected {CIFAR_MD5}")
            with tarfile.open(archive) as tar:
                tar.extractall(xc.data_root(), filter="data")
        finally:
            Path(archive).unlink()
    try:
        tinystories.path()
    except FileNotFoundError:
        from huggingface_hub import hf_hub_download
        hf_hub_download(TINYSTORIES[0], TINYSTORIES[1], repo_type="dataset")
    xc.dataset("cifar")
    xc.dataset("stories")
    sizes = {(int(_arg(task, "--width")), int(_arg(task, "--depth"))) for task in MATRIX["lora"]}
    missing = sorted(size for size in sizes if not xc.base_path(*size).exists())
    for depth in sorted({depth for _, depth in missing}):
        widths = ",".join(str(width) for width, d in missing if d == depth)
        pretrain = _in_release_env(f"{release_python()} -m experiments.xarch_pretrain --widths {widths} --depth {depth}")
        print(f"missing LoRA bases in {xc.BASES}; pretrain them on a GPU node, from the repository: "
              f"sbatch --account=$ACCOUNT --partition=booster --gres=gpu:1 --time=12:00:00 --wrap {shlex.quote(pretrain)}")
    if missing:
        return 1
    print("prefetch complete")
    return 0


def _load(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as source:
        return [json.loads(line) for line in source if line.strip()]


def _optional_arg(task: Task, name: str, default):
    return _arg(task, name) if name in task.args else default


def _validate_shard(name: str, task: Task, rows: list[dict]) -> bool:
    if not rows:
        raise ValueError(f"{name} shard is empty")
    seed = int(_arg(task, "--seeds"))
    steps = int(_arg(task, "--steps"))
    if name == "lora":
        from experiments.lora_gap import resolve
        from experiments.xarch_common import DEVICE, TASKS
        specs = resolve(_arg(task, "--variants"))
        expected = {spec["name"] for spec in specs}
        expected_specs = {spec["name"]: {k: v for k, v in spec.items() if k != "name"} for spec in specs}
        actual = {row.get("variant") for row in rows}
        identities = [(row.get("variant"), row.get("width"), row.get("depth"), row.get("seed"), row.get("steps"))
                      for row in rows]
        valid = actual == expected and all(identity[1:] == (int(_arg(task, "--width")),
                                                             int(_arg(task, "--depth")), seed, steps)
                                           for identity in identities)
        valid = valid and all(
            row.get("task") == "lora" and row.get("spec") == expected_specs.get(row.get("variant"))
            and row.get("method") == expected_specs.get(row.get("variant"), {}).get("method")
            and row.get("lr") == expected_specs.get(row.get("variant"), {}).get("lr")
            and row.get("batch_size") == TASKS["lora"].batch_size and row.get("device") == DEVICE
            for row in rows
        )
    elif name in ("hyperp", "rank"):
        axis = _arg(task, "--axis")
        value = int(_arg(task, "--values"))
        method = _arg(task, "--methods")
        fixed_axis = "depth" if axis == "width" else "width"
        fixed = int(_arg(task, f"--{fixed_axis}"))
        task_name = _arg(task, "--task")
        configs = [(row.get("task"), row.get("method"), row.get(axis), row.get(fixed_axis), row.get("seed"),
                    row.get("steps")) for row in rows]
        valid = all(config == (task_name, method, value, fixed, seed, steps) for config in configs)
        if name == "hyperp":
            tuned = int(_arg(task, "--reference"))
            expected_reference = [tuned, fixed] if axis == "width" else [fixed, tuned]
            valid = valid and all(row.get("reference") == expected_reference for row in rows)
        identities = [(*config, row.get("lr")) if name == "hyperp" else config
                      for config, row in zip(configs, rows)]
        if name == "hyperp":
            from experiments.xarch_common import TASKS
            from experiments.xarch_transfer import OFFSETS
            spacing = float(_optional_arg(task, "--spacing", 1.0))
            centre = TASKS[task_name].centre["hyperp" if method == "hyperp_spectral" else method]
            expected = {centre + offset * spacing for offset in OFFSETS}
            actual = {math.log2(row["lr"]) for row in rows}
            low = [min(expected) - spacing * i for i in range(1, 4)]
            high = [max(expected) + spacing * i for i in range(1, 4)]
            extra = actual - expected
            valid_extra = any(extra == set(side[:n]) for side in (low, high) for n in range(4))
            valid = valid and valid_extra and expected <= actual and len(actual) == len(rows)
            expected_batch = TASKS[task_name].batch_size
            valid = valid and all(row.get("batch_size") == expected_batch and row.get("wd") == 0.0
                                  for row in rows)
        else:
            from experiments.sphere_step_rank import DEFAULT_LR, default_log_steps
            from experiments.xarch_common import TASKS
            expected_lr = 2.0 ** DEFAULT_LR[method]
            expected_batch = TASKS[task_name].batch_size
            expected_logs = default_log_steps(steps)
            valid = valid and all(row.get("lr") == expected_lr
                                  and row.get("batch_size") == expected_batch
                                  and row.get("log_steps") == expected_logs for row in rows)
    elif name == "frontier":
        from experiments.frontier_transfer import DEFAULT_BATCH, SIZE_AXES
        from experiments.models.frontier import REPLICAS
        expected = {float(value) for value in _arg(task, "--lrs").split(",")}
        identities = [(row.get("model"), row.get("arm"), row.get("axis"), row.get("value"), row.get("seed"),
                       row.get("steps"), row.get("log2_lr")) for row in rows]
        prefix = (_arg(task, "--model"), _arg(task, "--arm"), _arg(task, "--axis"),
                  int(_arg(task, "--values")), seed, steps)
        valid = ({identity[-1] for identity in identities} == expected
                 and all(identity[:-1] == prefix for identity in identities))
        rep = REPLICAS[prefix[0]]
        base = dict(rep.defaults)
        base[prefix[2]] = prefix[3]
        reference = {**{axis: base[axis] for axis in SIZE_AXES}, prefix[2]: int(_arg(task, "--reference"))}
        valid = valid and all(all(row.get(field) == value for field, value in base.items())
                              and row.get("batch") == DEFAULT_BATCH and row.get("reference") == reference
                              for row in rows)
    else:
        from experiments.models.frontier import REPLICAS
        from experiments.mhc_grown_coherence import (DEFAULT_BATCH, DEFAULT_EXPERTS, DEFAULT_LOG2_LR,
                                                      DEFAULT_NULL_DRAWS, DEFAULT_WIDTH)
        identities = [(row.get("model"), row.get("arm"), row.get("depth"), row.get("seed"), row.get("steps"))
                      for row in rows]
        expected = (_arg(task, "--models"), _arg(task, "--arms"), int(_arg(task, "--depths")), seed, steps)
        valid = identities == [expected]
        valid = valid and all(
            row.get("width") == DEFAULT_WIDTH and row.get("experts") == DEFAULT_EXPERTS
            and row.get("batch") == DEFAULT_BATCH
            and row.get("sequence_length") == REPLICAS[expected[0]].seq
            and row.get("log2_lr") == DEFAULT_LOG2_LR and row.get("null_draws") == DEFAULT_NULL_DRAWS
            for row in rows
        )
    if len(identities) != len(set(identities)):
        raise ValueError(f"{name} shard has duplicate cells")
    if not valid:
        raise ValueError(f"{name} shard does not match task {task.args}")
    return True


def _interval(values):
    if len(values) != len(SEEDS):
        raise ValueError(f"interval requires {len(SEEDS)} registered values, got {len(values)}")
    mean = float(np.mean(values))
    radius = float(t.ppf(0.975, len(values) - 1) * np.std(values, ddof=1) / math.sqrt(len(values)))
    return mean, (mean - radius, mean + radius)


def _status(ok):
    return "PASS" if ok else "FAIL"


def _require_registered_seeds(cells: dict[int, object]) -> str | None:
    expected = set(SEEDS)
    actual = set(cells)
    if actual == expected:
        return None
    missing = sorted(expected - actual)
    unexpected = sorted(actual - expected)
    parts = []
    if missing:
        parts.append(f"missing seeds {missing}")
    if unexpected:
        parts.append(f"unexpected seeds {unexpected}")
    return "; ".join(parts)


def _lora(rows):
    by_width = {}
    lines = []
    for width in sorted({r["width"] for r in rows}):
        selected = [r for r in rows if r["width"] == width]
        radius = [r for r in selected if r["method"] == "hyperp" and not r.get("spec", {}).get("free_A", False)]
        mup = [r for r in selected if r["method"] == "mup"]
        sp = [r for r in selected if r["method"] == "sp"]
        if not radius or not mup or not sp:
            return [f"L1 INCOMPLETE width={width} missing radius/mup/sp cells",
                    f"L2 INCOMPLETE width={width} missing radius/mup/sp cells",
                    f"L3 INCOMPLETE width={width} missing radius/mup/sp cells"]
        losses = {}
        radius_lr_fits = {}
        for k in sorted({float(r.get("spec", {}).get("init_A", 1)) for r in radius}):
            arm = [r for r in radius if float(r.get("spec", {}).get("init_A", 1)) == k]
            lrs = sorted({r["lr"] for r in arm})
            lr_losses = [float(np.mean([r["val_loss"] for r in arm if r["lr"] == lr])) for lr in lrs]
            losses[k] = min(lr_losses)
            radius_lr_fits[k] = quadratic_optimum([math.log2(lr) for lr in lrs], lr_losses)
        ks = sorted(losses)
        fit = quadratic_optimum([math.log2(k) for k in ks], [losses[k] for k in ks])
        best_k = min(ks, key=losses.__getitem__)
        best_i = ks.index(best_k)
        start = min(max(0, best_i - 1), max(0, len(ks) - 3))
        fitted_ks = ks[start:start + 3]
        nested_flags = {k: radius_lr_fits[k].flag for k in fitted_ks if radius_lr_fits[k].flag}
        all_nested_flags = {k: radius_lr_fits[k].flag or "-" for k in ks}
        logk = fit.fit if fit.fit is not None else fit.grid
        best_mup_lr = min({r["lr"] for r in mup}, key=lambda lr: np.mean([r["val_loss"] for r in mup if r["lr"] == lr]))
        tuned_mup = [r for r in mup if r["lr"] == best_mup_lr]
        growth = float(np.mean([r["diag"]["A_growth"]["all"] for r in tuned_mup]))
        mup_lrs = sorted({r["lr"] for r in mup})
        mup_fit = quadratic_optimum([math.log2(x) for x in mup_lrs],
                                    [np.mean([r["val_loss"] for r in mup if r["lr"] == x]) for x in mup_lrs])
        sp_lrs = sorted({r["lr"] for r in sp})
        sp_fit = quadratic_optimum([math.log2(x) for x in sp_lrs],
                                   [np.mean([r["val_loss"] for r in sp if r["lr"] == x]) for x in sp_lrs])
        by_width[width] = (logk, growth, radius, tuned_mup, sp, fit, mup_fit, sp_fit,
                           nested_flags, all_nested_flags)
        delta = abs(logk - math.log2(growth))
        status = "INCOMPLETE" if fit.flag or nested_flags else _status(delta <= 1)
        flags = f" flags=radius:{fit.flag or '-'},nested_lr:{all_nested_flags}"
        lines.append(f"L1 {status} width={width} log2_k={logk:.3f} log2_g={math.log2(growth):.3f} delta={delta:.3f} limit=1{flags} cells={len(selected)}")
    if len(by_width) < 2:
        lines.append(f"L2 INCOMPLETE fewer than 2 widths widths={list(by_width)}")
        return lines
    radius_flags = {width: values[5].flag for width, values in by_width.items() if values[5].flag}
    nested_flags = {width: values[8] for width, values in by_width.items() if values[8]}
    all_nested_flags = {width: values[9] for width, values in by_width.items()}
    slope = float(np.polyfit(np.log2(list(by_width)), [x[0] for x in by_width.values()], 1)[0])
    status = "INCOMPLETE" if radius_flags or nested_flags else _status(abs(slope) <= .25)
    lines.append(f"L2 {status} slope={slope:.3f} limit=0.25 widths={list(by_width)} "
                 f"flags=radius:{radius_flags or '-'},nested_lr:{all_nested_flags}")
    for width, (_, _, radius, mup, sp, fit, mup_fit, sp_fit, _, _) in by_width.items():
        k = min({float(r.get("spec", {}).get("init_A", 1)) for r in radius},
                key=lambda x: abs(math.log2(x) - fit.grid))
        arm = [r for r in radius if float(r.get("spec", {}).get("init_A", 1)) == k]
        radius_lrs = sorted({r["lr"] for r in arm})
        radius_lr_fit = quadratic_optimum(
            [math.log2(x) for x in radius_lrs],
            [np.mean([r["val_loss"] for r in arm if r["lr"] == x]) for x in radius_lrs],
        )
        lr = min(radius_lrs, key=lambda x: np.mean([r["val_loss"] for r in arm if r["lr"] == x]))
        hyper = [r["test_loss"] for r in arm if r["lr"] == lr]
        mtests = [r["test_loss"] for r in mup]
        best_sp_lr = min({r["lr"] for r in sp}, key=lambda x: np.mean([r["val_loss"] for r in sp if r["lr"] == x]))
        sptests = [r["test_loss"] for r in sp if r["lr"] == best_sp_lr]
        gap = float(np.mean(hyper) - np.mean(mtests))
        limit = max(np.ptp(hyper), np.ptp(mtests))
        flags = (f"flags=radius:{fit.flag or '-'},radius_lr:{radius_lr_fit.flag or '-'},"
                 f"mup:{mup_fit.flag or '-'},sp:{sp_fit.flag or '-'}")
        status = "INCOMPLETE" if any((fit.flag, radius_lr_fit.flag, mup_fit.flag, sp_fit.flag)) else _status(gap <= limit)
        lines.append(f"L3 {status} width={width} gap_mup={gap:.4f} gap_sp={np.mean(hyper)-np.mean(sptests):.4f} limit={limit:.4f} k={k:g} {flags} cells={len(arm)+len(mup)+len(sp)}")
    return lines


def _reference(rows, label):
    """The one build a sweep's base lrs are tuned at (None without records); records tuned at several are refused."""
    references = {json.dumps(r["reference"], sort_keys=True) for r in rows}
    if len(references) > 1:
        raise ValueError(f"{label}: records tuned at different builds {sorted(references)}")
    return json.loads(references.pop()) if references else None


def _hyper(rows):
    from experiments.xarch_transfer import per_seed_drifts
    lines = []
    for task, axis in {(r["task"], r["axis"]) for r in rows}:
        _reference([r for r in rows if (r["task"], r["axis"]) == (task, axis)], f"{task}/{axis}")
    groups = sorted({(r["task"], r["axis"], r["method"], r["steps"]) for r in rows})
    h1_results = {}
    for task, axis, method, steps in groups:
        if method == "hyperp" and steps == 2000:
            selected = [r for r in rows if (r["task"], r["axis"], r["method"], r["steps"])
                        == (task, axis, method, steps)]
            per_seed = per_seed_drifts(selected, axis)
            if not _require_registered_seeds(per_seed):
                ds = list(per_seed.values())
                h1_results[(task, axis)] = all(d < 0 for d in ds) and float(np.mean(ds)) <= -.1
    for task, axis, method, steps in groups:
        selected = [r for r in rows if (r["task"], r["axis"], r["method"], r["steps"])
                    == (task, axis, method, steps)]
        if steps == 8000 and method == "hyperp" and task == "vit" and axis == "width":
            per_seed = per_seed_drifts(selected, axis)
            error = _require_registered_seeds(per_seed)
            if error:
                lines.append(f"H1h INCOMPLETE vit/width steps=8000 {error}")
            else:
                ds = list(per_seed.values())
                mean, ci = _interval(ds)
                lines.append(f"H1h REPORTED vit/width steps=8000 mean={mean:.3f} ci95=[{ci[0]:.3f},{ci[1]:.3f}] drifts={ds} cells={len(selected)}")
            continue
        if steps != 2000:
            continue
        per_seed = per_seed_drifts(selected, axis)
        seed_error = _require_registered_seeds(per_seed)
        key = f"{task}/{axis}"
        claim = "H1" if method == "hyperp" else "H3" if method == "hyperp_spectral" else "H4"
        if method == "hyperp_spectral" and not h1_results.get((task, axis), False):
            lines.append(f"H3 N/A {key} (H1 not PASS)")
            continue
        if seed_error:
            lines.append(f"{claim} INCOMPLETE {key} {seed_error}")
            continue
        ds = list(per_seed.values())
        mean, ci = _interval(ds)
        if method == "hyperp":
            result = "PASS" if all(d < 0 for d in ds) and mean <= -.1 else ("REFUTED" if ci[0] <= 0 <= ci[1] else "INCONCLUSIVE")
            lines.append(f"H1 {result} {key} mean={mean:.3f} ci95=[{ci[0]:.3f},{ci[1]:.3f}] drifts={ds} cells={len(selected)}")
        elif method == "hyperp_spectral":
            lines.append(f"H3 {_status(ci[0] <= 0 <= ci[1] or abs(mean) <= .1)} {key} mean={mean:.3f} ci95=[{ci[0]:.3f},{ci[1]:.3f}] limit=0.1 cells={len(selected)}")
        elif method == "mup" and task == "vit" and axis == "width":
            lines.append(f"H4 {_status(abs(mean) <= .1)} vit/width mean={mean:.3f} ci95=[{ci[0]:.3f},{ci[1]:.3f}] limit=0.1 cells={len(selected)}")
    return lines


def _frontier(rows):
    from experiments.frontier_transfer_report import cells, optimum
    lines = []
    for axis in ("width", "depth"):
        for steps in sorted({r["steps"] for r in rows if r["axis"] == axis}):
            reference = _reference([r for r in rows if r["axis"] == axis and r["steps"] == steps],
                                   f"{axis} steps={steps}")
            stats = {}
            for arm in ("engine", "published"):
                chosen = [r for r in rows if r["axis"] == axis and r["steps"] == steps and r["arm"] == arm]
                values = sorted({r["value"] for r in chosen})
                grids = {v: cells([r for r in chosen if r["value"] == v]) for v in values}
                opts = {v: optimum(grids[v]) for v in values}
                seed_grids = {v: {s: {r["log2_lr"]: r["val"] for r in chosen if r["value"] == v and r["seed"] == s}
                                  for s in {r["seed"] for r in chosen}} for v in values}
                seed_errors = [] if reference[axis] in values else [f"tuning build {axis}={reference[axis]} not run"]
                for value, by_seed in seed_grids.items():
                    error = _require_registered_seeds(by_seed)
                    if error:
                        seed_errors.append(f"value={value} {error}")
                    grids_at_value = list(by_seed.values())
                    if grids_at_value and any(set(grid) != set(grids_at_value[0]) for grid in grids_at_value[1:]):
                        seed_errors.append(f"value={value} incomplete LR cells")
                if seed_errors:
                    stats[arm] = (None, None, [], len(chosen), {}, seed_errors)
                    continue
                _, ci = bootstrap_optimum(seed_grids)
                d = drift(values, [quadratic_optimum(list(grids[v]), [grids[v][e]["val"] for e in grids[v]]) for v in values])
                base_lr = opts[reference[axis]]["best"]
                regrets = [grids[v][base_lr]["val"] - opts[v]["val"] for v in values]
                flags = {v: opts[v]["flag"] for v in values if opts[v]["flag"]}
                stats[arm] = (d, ci, regrets, len(chosen), flags, [])
            errors = stats["engine"][5] + stats["published"][5]
            if errors:
                claim = "F1" if axis == "width" else "F2"
                lines.append(f"{claim} INCOMPLETE steps={steps} {'; '.join(errors)}")
                continue
            d, ci, regrets, count, flags, _ = stats["engine"]
            pub = stats["published"][0]
            published_flags = stats["published"][4]
            ok = d is not None and abs(d) <= .25 and (axis == "depth" or max(regrets) <= .01)
            claim = "F1" if axis == "width" else "F2"
            status = "INCOMPLETE" if flags else _status(ok)
            drift_text = "n/a" if d is None else f"{d:.3f}"
            pub_text = "n/a" if pub is None else f"{pub:.3f}"
            lines.append(f"{claim} {status} steps={steps} engine_drift={drift_text} bootstrap_interval={ci} published_drift={pub_text} regrets={regrets} flags={flags or '-'} published_flags={published_flags or '-'} limits=0.25/0.01 cells={count+stats['published'][3]}")
    return lines


def _rank(rows, hyper_rows):
    import torch
    from experiments.sphere_step_rank import hidden_families, stable_rank
    from tensor_engine.newton_schulz import orthogonalise
    from experiments.xarch_transfer import per_seed_drifts
    lines = []
    groups = sorted({(r["task"], r["axis"], r["method"], r["steps"],
                      r["depth"] if r["axis"] == "width" else r["width"]) for r in rows})
    for task, axis, method, steps, fixed in groups:
        if method != "hyperp":
            continue
        fixed_axis = "depth" if axis == "width" else "width"
        selected = [r for r in rows if (r["task"], r["axis"], r["method"], r["steps"], r[fixed_axis])
                    == (task, axis, method, steps, fixed)]
        key = f"{task}/{axis} steps={steps} {fixed_axis}={fixed}"
        if steps != 2000:
            continue
        hidden = hidden_families(selected)
        gap, rho, shapes = {}, {}, {}
        expected_cells = {(record["value"], record["seed"]) for record in selected}
        if len(expected_cells) != len(selected):
            raise ValueError(f"duplicate rank cells in {key}")
        for record in selected:
            measured = [m for m in record["measurements"] if m["parameter"] in hidden and m["step"] >= 100]
            if measured:
                cell = (record["value"], record["seed"])
                if cell in gap:
                    raise ValueError(f"duplicate rank cell {key} value={cell[0]} seed={cell[1]}")
                gap[cell] = float(np.median([math.log2(min(m["fan_in"], m["fan_out"]) / m["r_eff"]) for m in measured]))
                rho[cell] = float(np.median([math.log2(m["rho"]) for m in measured]))
                shapes[cell] = [(m["fan_in"], m["fan_out"]) for m in measured]
        values = sorted({v for v, _ in expected_cells})
        structural = {m["parameter"] for record in selected for m in record["measurements"]
                      if m["fan_in_grows"] and m["fan_out_grows"]}
        missing_measurements = sorted(expected_cells - set(gap))
        if not hidden or missing_measurements:
            if not structural:
                detail = "empty hidden family set"
            elif not hidden:
                missing = sorted((record["value"], record["seed"]) for record in selected
                                 if not any(m["parameter"] in structural and m["step"] >= 100
                                            for m in record["measurements"]))
                detail = f"missing measurements {missing}"
            else:
                detail = f"missing measurements {missing_measurements}"
            lines.append(f"H2 INCOMPLETE {key} {detail}")
            continue
        gap_slopes = {s: float(np.polyfit(np.log2(values), [gap[(v, s)] for v in values], 1)[0])
                      for s in SEEDS if all((v, s) in gap for v in values)}
        rho_slopes = {s: float(np.polyfit(np.log2(values), [rho[(v, s)] for v in values], 1)[0])
                      for s in SEEDS if all((v, s) in rho for v in values)}
        null_slopes = {}
        for null_name in ("gaussian", "newton_schulz"):
            per_seed = {}
            for seed in SEEDS:
                medians = []
                for value in values:
                    ranks = []
                    for occurrence, (fan_in, fan_out) in enumerate(shapes.get((value, seed), [])):
                        generator = torch.Generator().manual_seed(value + seed + fan_in + fan_out + occurrence)
                        matrix = torch.randn(fan_out, fan_in, generator=generator, dtype=torch.float64)
                        if null_name == "newton_schulz":
                            matrix = orthogonalise(matrix)
                        ranks.append(stable_rank(matrix))
                    if ranks:
                        medians.append(float(np.median(ranks)))
                if len(medians) == len(values) and len(values) >= 2:
                    per_seed[seed] = float(np.polyfit(np.log2(values), np.log2(medians), 1)[0])
            null_slopes[null_name] = per_seed
        hrows = [r for r in hyper_rows if r["task"] == task and r["axis"] == axis
                 and r["method"] == "hyperp" and r["steps"] == steps and r[fixed_axis] == fixed]
        drifts = per_seed_drifts(hrows, axis)
        errors = [_require_registered_seeds(cells) for cells in
                  (gap_slopes, rho_slopes, drifts, *null_slopes.values())]
        if any(errors):
            detail = "; ".join(error for error in errors if error)
            lines.append(f"H2 INCOMPLETE {key} {detail}")
            continue
        predicted_by_seed = {seed: -.5 * gap_slopes[seed] for seed in SEEDS}
        predicted = float(np.mean(list(predicted_by_seed.values())))
        measured = float(np.mean([drifts[seed] for seed in SEEDS]))
        delta = abs(predicted - measured)
        gaussian = float(np.mean(list(null_slopes["gaussian"].values())))
        ns = float(np.mean(list(null_slopes["newton_schulz"].values())))
        status = _status(delta <= .1) if axis == "width" else "READING"
        if not .8 <= ns <= 1.2:
            status = "INVALID"
        # Pool hidden-family rows and steps >=100 within cells, fit per seed, then average seeds.
        lines.append(f"H2 {status} {key} pooling=median(hidden-families,steps>=100)/cell,per-seed-slope,mean-seeds predicted={predicted:.3f} measured={measured:.3f} delta={delta:.3f} rho_slope={np.mean(list(rho_slopes.values())):.3f} gaussian_null_slope={gaussian:.3f} newton_schulz_null_slope={ns:.3f} limit=0.1 cells={len(selected)} families={sorted(hidden)}")
    return lines


def _mhc(rows):
    from experiments.mhc_grown_coherence import kappa_slopes
    lines = []
    for arm, steps in sorted({(r["arm"], r["steps"]) for r in rows}):
        selected = [r for r in rows if r["arm"] == arm and r["steps"] == steps]
        for statistic in ("dA", "dC", "dB", "stream", "logits"):
            slopes = {seed: values[0] for seed in SEEDS
                      if len(values := kappa_slopes([r for r in selected if r["seed"] == seed], statistic)) == 1}
            random = {seed: values[0] for seed in SEEDS
                      if len(values := kappa_slopes([r for r in selected if r["seed"] == seed], statistic,
                                                    "random_control")) == 1}
            errors = [_require_registered_seeds(slopes), _require_registered_seeds(random)]
            if any(errors):
                detail = "; ".join(error for error in errors if error)
                lines.append(f"M1 INCOMPLETE arm={arm} steps={steps} statistic={statistic} {detail}")
                continue
            mean, ci = _interval(list(slopes.values()))
            _, random_ci = _interval(list(random.values()))
            reading = "coherent" if mean >= .75 and ci[0] > .5 else "independent" if mean <= .25 and ci[1] < .5 else "partial"
            valid = random_ci[0] >= -.15 and random_ci[1] <= .15
            lines.append(f"M1 {'VALID' if valid else 'INVALID'} arm={arm} steps={steps} statistic={statistic} reading={reading} mean={mean:.3f} ci95=[{ci[0]:.3f},{ci[1]:.3f}] random_ci95=[{random_ci[0]:.3f},{random_ci[1]:.3f}] cells={len(selected)}")
    return lines


def evaluate_criteria(records: dict[str, list[dict]], missing: dict[str, list[str]]) -> list[str]:
    evaluators = (("lora", ("L1", "L2", "L3"), _lora), ("hyperp", ("H1", "H3", "H4"), _hyper),
                  ("frontier", ("F1", "F2"), _frontier), ("mhc", ("M1",), _mhc))
    lines = []
    for experiment, claims, evaluator in evaluators:
        if not records.get(experiment):
            lines.extend(f"{claim} INCOMPLETE missing all task ids" for claim in claims)
            continue
        absent_by_claim = {claim: _missing_for(experiment, claim, missing.get(experiment, [])) for claim in claims}
        evaluated = [] if all(absent_by_claim.values()) else evaluator(records[experiment])
        for claim in claims:
            absent = absent_by_claim[claim]
            if absent:
                lines.append(f"{claim} INCOMPLETE missing {','.join(absent)}")
            else:
                lines.extend(line for line in evaluated if line.startswith(claim + " "))
    # H2 consumes both experiment families and is never inferred from a report string.
    rank_missing = _missing_for("rank", "H1", missing.get("rank", []))
    hyper_missing = _missing_for("hyperp", "H1", missing.get("hyperp", []))
    if not records.get("rank") or not records.get("hyperp") or rank_missing or hyper_missing:
        detail = [*(f"rank/{x}" for x in rank_missing), *(f"hyperp/{x}" for x in hyper_missing)]
        lines.append(f"H2 INCOMPLETE missing {','.join(detail) or 'rank/hyperp task ids'}")
    else:
        lines.extend(_rank(records["rank"], records["hyperp"]))
    return lines


def _missing_for(experiment, claim, identifiers):
    selected_ids = []
    for identifier in identifiers:
        task = MATRIX[experiment][int(identifier)]
        args = task.args
        method = _arg(task, "--methods") if "--methods" in args else None
        axis = _arg(task, "--axis") if "--axis" in args else None
        task_name = _arg(task, "--task") if "--task" in args else None
        steps = int(_arg(task, "--steps")) if "--steps" in args else None
        relevant = (claim.startswith("L") or claim == "M1"
                    or claim == "H1" and method == "hyperp" and steps == 2000
                    or claim == "H3" and method == "hyperp_spectral"
                    or claim == "H4" and method == "mup" and task_name == "vit" and axis == "width"
                    or claim == "F1" and axis == "width"
                    or claim == "F2" and axis == "depth")
        if relevant:
            selected_ids.append(identifier)
    return selected_ids


def _report_command(name: str, merged: Path, group=None) -> list[str]:
    if name == "lora":
        return [sys.executable, "-m", "experiments.lora_gap", "--report", "--out", str(merged)]
    if name == "hyperp":
        return [sys.executable, "-m", "experiments.xarch_transfer", "--axis", group[1],
                "--report", str(merged)]
    if name == "rank":
        return [sys.executable, "-m", "experiments.sphere_step_rank", "--report", "--out", str(merged)]
    if name == "frontier":
        return [sys.executable, "-m", "experiments.frontier_transfer_report", str(merged)]
    return [sys.executable, "-m", "experiments.mhc_grown_coherence", "--report", "--out", str(merged)]


def _annotate_shard(name: str, task: Task, rows: list[dict]) -> list[dict]:
    """Attach the matrix coordinates which single-run record formats omit."""
    if name not in ("hyperp", "rank"):
        return rows
    task_name = _arg(task, "--task")
    axis = _arg(task, "--axis")
    steps = int(_arg(task, "--steps"))
    fixed_axis = "depth" if axis == "width" else "width"
    fixed = int(_arg(task, f"--{fixed_axis}"))
    return [{**row, "task": task_name, "axis": axis, "steps": steps, fixed_axis: fixed}
            for row in rows]


def _write_summary(name: str, rows: list[dict], summary: Path) -> None:
    if name in ("hyperp", "rank"):
        groups = sorted({(_arg(task, "--task"), _arg(task, "--axis"),
                          int(_arg(task, "--steps"))) for task in MATRIX[name]})
    else:
        groups = [None]
    for group in groups:
        selected_rows = (rows if group is None else
                         [row for row in rows if (row["task"], row["axis"], row["steps"]) == group])
        suffix = "" if group is None else "_" + "_".join(map(str, group))
        merged = summary / f"{name}{suffix}.jsonl"
        with merged.open("w", encoding="utf-8") as destination:
            for row in selected_rows:
                destination.write(json.dumps(row, sort_keys=True) + "\n")
        with (summary / f"{name}{suffix}.txt").open("w", encoding="utf-8") as output:
            subprocess.run(_report_command(name, merged, group), stdout=output,
                           stderr=subprocess.STDOUT, check=True)


def collect(names: tuple[str, ...]) -> None:
    base = release_root() / "p06"
    summary = base / "summary"
    summary.mkdir(parents=True, exist_ok=True)
    records, missing = {}, {}
    for name in names:
        folder = base / name
        absent, failed, rows = [], [], []
        for i, task in enumerate(MATRIX[name]):
            identifier = task_id(i)
            shard, done = folder / f"{identifier}.jsonl", folder / f"{identifier}.done"
            if not shard.exists():
                absent.append(identifier)
            elif not done.exists():
                failed.append(identifier)
            else:
                try:
                    shard_rows = _load(shard)
                    _validate_shard(name, task, shard_rows)
                except (KeyError, TypeError, ValueError):
                    failed.append(identifier)
                else:
                    rows.extend(_annotate_shard(name, task, shard_rows))
        missing[name] = absent + failed
        records[name] = rows
        print(f"{name}: missing={','.join(absent) or '-'} failed={','.join(failed) or '-'}")
        timings = [r["seconds"] for r in rows if isinstance(r.get("seconds"), (int, float))]
        if timings:
            print(f"{name}: measured mean seconds per run={np.mean(timings):.1f}")
        _write_summary(name, rows, summary)
    (summary / "criteria.txt").write_text("\n".join(evaluate_criteria(records, missing)) + "\n", encoding="utf-8")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)
    tasks = sub.add_parser("tasks")
    tasks.add_argument("--out-dir", type=Path, required=True)
    tasks.add_argument("--experiments", default=",".join(EXPERIMENTS))
    run = sub.add_parser("run")
    run.add_argument("experiment", choices=EXPERIMENTS)
    run.add_argument("task_id")
    sub.add_parser("prefetch")
    gather = sub.add_parser("collect")
    gather.add_argument("--experiments", default=",".join(EXPERIMENTS))
    args = parser.parse_args(argv)
    if args.command == "tasks":
        write_tasks(args.out_dir, selected(args.experiments))
        return 0
    if args.command == "run":
        return run_task(args.experiment, args.task_id)
    if args.command == "prefetch":
        return prefetch()
    collect(selected(args.experiments))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
