"""Collect one validation stage into a portable report."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import shutil
import tarfile

import numpy as np

from . import analyze
from . import sweep
from .data import Order


def _log(row):
    path = row.get("path")
    log = Path(path) / "log.jsonl" if path else None
    if not log or not log.exists():
        return []
    return [json.loads(line) for line in log.read_text().splitlines() if line.strip()]


def _resume_status(runs):
    by_name = {row.get("name"): row for row in runs}
    for arch in ("llama", "deepseek"):
        for mode in ("det", "bf16"):
            full = by_name.get(f"gpuresume-{arch}-{mode}-full")
            stopped = by_name.get(f"gpuresume-{arch}-{mode}-stop")
            if full is None or stopped is None:
                return "MISSING", f"missing {arch} {mode} pair"
            left = [
                event for event in _log(full) if event.get("kind") in ("train", "eval")
            ]
            right = [
                event
                for event in _log(stopped)
                if event.get("kind") in ("train", "eval")
            ]
            if len(left) != len(right):
                return "FAIL", f"{arch} {mode}: record count differs"
            for index, (a, b) in enumerate(zip(left, right)):
                if mode == "det":
                    equal = a == b
                else:
                    keys = set(a) | set(b)
                    equal = all(
                        (
                            math.isclose(a[key], b[key], rel_tol=1e-3, abs_tol=0)
                            if isinstance(a.get(key), (int, float))
                            and isinstance(b.get(key), (int, float))
                            else a.get(key) == b.get(key)
                        )
                        for key in keys
                    )
                if not equal:
                    return "FAIL", f"{arch} {mode}: record {index} differs"
    return "PASS", "all records agree"


def _environment(path):
    if not path.exists():
        return "MISSING"
    payload = json.loads(path.read_text())
    required = (
        payload.get("passed") is True
        and payload.get("world", 0) >= 8
        and payload.get("nodes", 0) >= 2
        and isinstance(payload.get("gpus_per_node"), list)
        and len(payload["gpus_per_node"]) == payload.get("nodes")
        and all(count == 4 for count in payload["gpus_per_node"])
    )
    required &= all(
        payload.get(key)
        for key in ("torch", "cuda", "nccl", "bf16", "flash_sdpa", "allreduce")
    )
    required &= all(
        payload.get("compile", {}).get(arch) for arch in ("llama", "deepseek")
    )
    required &= all(
        payload.get("trace", {}).get(arch, {}).get("issues") == []
        for arch in ("llama", "deepseek")
    )
    return "PASS" if required else "FAIL"


def _requeue(runs):
    rows = [row for row in runs if row.get("name") == "requeue-llama"]
    if not rows:
        return "MISSING"
    if len(rows) != 1:
        return "FAIL"
    events = _log(rows[0])
    stops = [
        event
        for event in events
        if event.get("kind") == "ckpt" and event.get("reason") == "stop"
    ]
    if not stops or rows[0].get("finished") is not True:
        return "FAIL"
    step = stops[-1].get("step")
    starts = [
        event
        for event in events
        if event.get("kind") == "start" and event.get("resumed_from") == step
    ]
    stop_start = starts[-1] if starts else {}
    earlier_starts = [event for event in events if event.get("kind") == "start"]
    original = earlier_starts[-2] if len(earlier_starts) >= 2 else {}
    slurm_requeued = (
        stop_start.get("slurm_job_id") is not None
        and stop_start.get("slurm_job_id") == original.get("slurm_job_id")
        and stop_start.get("slurm_array_job_id") == original.get("slurm_array_job_id")
        and stop_start.get("slurm_array_task_id") == original.get("slurm_array_task_id")
        and stop_start.get("slurm_restart_count")
        == original.get("slurm_restart_count", -1) + 1
    )
    trains = [
        event
        for event in events
        if event.get("kind") == "train" and event.get("step", -1) > step
    ]
    consistent = all(
        event.get("tokens") == event["step"] * rows[0]["batch_seqs"] * rows[0]["seq"]
        for event in trains
    )
    return "PASS" if starts and trains and consistent and slurm_requeued else "FAIL"


def _bench_calibration(runs):
    bench = [row for row in runs if row.get("bench") is True]
    if not bench:
        return "MISSING", {}
    expected_rows = sweep.generate("small", "1b", "bench", Path("/nonexistent"))
    expected = {(sweep.shape_key(row), row["micro_seqs"]) for row in expected_rows}
    actual = {(sweep.shape_key(row), row.get("micro_seqs")) for row in bench}
    if actual != expected:
        return "FAIL", {}
    selected = {}
    for key in {sweep.shape_key(row) for row in expected_rows}:
        candidates = [
            row for row in bench
            if sweep.shape_key(row) == key
            and row.get("finished") is True
            and row.get("steps", 0) >= 60
            and row.get("max_mem_gb") is not None
            and row["max_mem_gb"] <= 88
            and row.get("tokens_per_s", 0) > 0
            and row.get("mfu", 0) > 0
        ]
        if not candidates:
            return "FAIL", {}
        if candidates[0].get("arch") == "deepseek":
            pairs = {}
            for row in candidates:
                pair = (row["micro_seqs"], row.get("dense_moe_benchmark", False))
                pairs[pair] = row
            micros = {
                row["micro_seqs"] for row in candidates
                if (row["micro_seqs"], False) in pairs
                and (row["micro_seqs"], True) in pairs
            }
            if not micros:
                return "FAIL", {}
            micro = max(micros)
            sparse, dense = pairs[(micro, False)], pairs[(micro, True)]
            selected[key] = {
                **sparse,
                "sparse_tokens_per_s": sparse["tokens_per_s"],
                "dense_tokens_per_s": dense["tokens_per_s"],
            }
        else:
            selected[key] = max(candidates, key=lambda row: row["micro_seqs"])
    return "PASS", selected


def _throughput(runs):
    return _bench_calibration(runs)[0]


def _data_order(runs):
    probes = [row for row in runs if row.get("name") == "requeue-llama"]
    if len(probes) != 1:
        return "MISSING"
    row = probes[0]
    events = _log(row)
    starts = [event for event in events if event.get("kind") == "start"]
    records = [event for event in events if event.get("kind") == "data"]
    if not starts or {event.get("step") for event in records} != {0, 1, 2}:
        return "FAIL"
    start = starts[0]
    valid = start.get("world") == 8 and len(start.get("hosts", ())) == 2
    order = Order(start.get("order_windows", 0), row["seed"])
    for event in records:
        indices = order.global_batch(event["step"], row["batch_seqs"])
        expected = [
            hashlib.sha256(
                np.asarray(Order.rank_slice(indices, rank, 8), dtype="<i8").tobytes()
            ).hexdigest()
            for rank in range(8)
        ]
        valid &= event.get("indices") == indices.tolist()
        valid &= event.get("ranks") == expected
    return "PASS" if valid else "FAIL"


def _stage2(runs, root):
    duplicate = len(runs) != len(
        {
            (
                analyze.ExperimentIdentity.from_row(row),
                row.get("seed"),
                row.get("log2_lr"),
            )
            for row in runs
            if all(
                key in row
                for key in (
                    "stage",
                    "arch",
                    "arm",
                    "width",
                    "depth",
                    "tokens",
                    "batch_seqs",
                )
            )
        }
    )
    curves = {}
    for row in runs:
        if row.get("stage") not in ("W", "L", "D", "P", "T", "X"):
            continue
        scan_role = row.get("scan_role", "")
        role_lr = tuple(sorted(
            (role, value) for role, value in row.get("role_lr", {}).items()
            if role != scan_role
        ))
        key = (
            row["stage"], row["arch"], row["arm"], row["width"], row["depth"],
            row["tokens"], row["batch_seqs"], row.get("gauge", "mup"),
            scan_role, role_lr, row.get("transfer_source", ""),
            row.get("duration_factor", 1.0),
        )
        curves.setdefault(key, []).append(row)
    optima = {}
    stable = True
    complete = True
    width_complete = True
    checked_curves = 0
    for key, values in curves.items():
        by_lr = {}
        for row in values:
            coordinate = (
                math.log2(row["role_lr"][key[8]]) if key[8] else row["log2_lr"]
            )
            by_lr.setdefault(coordinate, []).append(analyze.measured_loss(row))
        xs = sorted(by_lr)
        if len(xs) < 3:
            continue
        checked_curves += 1
        ys = [float(sum(losses) / len(losses)) for losses in map(by_lr.get, xs)]
        if not ys or all(not math.isfinite(value) for value in ys):
            continue
        best = min(range(len(ys)), key=ys.__getitem__)
        neighbour_lrs = set(xs[max(0, best - 1) : min(len(xs), best + 2)])
        stage, source = key[0], key[10]
        seeds = {
            seed: {
                math.log2(row["role_lr"][key[8]]) if key[8] else row["log2_lr"]
                for row in values if row.get("seed") == seed
            }
            for seed in (1, 2, 3)
        }
        if stage in ("W", "L", "D", "P"):
            curve_complete = all(seeds[seed] >= neighbour_lrs for seed in (1, 2, 3))
        elif stage == "T" or source == "llama-retuned":
            curve_complete = seeds[1] >= set(xs) and all(xs[best] in seeds[seed] for seed in (2, 3))
        else:
            curve_complete = seeds[1] >= set(xs)
        complete &= curve_complete
        if key[0] == "W" and key[2] in ("sp", "engine"):
            width_complete &= curve_complete
        stable &= best not in (0, len(ys) - 1)
        stable &= all(
            math.isfinite(ys[index])
            for index in range(max(0, best - 1), min(len(ys), best + 2))
        )
        if not math.isfinite(ys[best]):
            continue
        if key[0] == "W":
            optima[(key[1], key[2], key[3])] = analyze.parabola_optimum(xs, ys)
    gate21 = "MISSING"
    if all(
        (arch, arm, width) in optima
        for arch in ("llama", "deepseek")
        for arm in ("sp", "engine")
        for width in sweep.PROTOCOL["widths"]
    ):
        passed = True
        for arch in ("llama", "deepseek"):
            engine = [
                optima[(arch, "engine", width)] for width in sweep.PROTOCOL["widths"]
            ]
            sp = [optima[(arch, "sp", width)] for width in sweep.PROTOCOL["widths"]]
            passed &= max(engine) - min(engine) <= 0.75
            passed &= abs(analyze.drift_slope(sweep.PROTOCOL["widths"], engine)) <= 0.25
            passed &= analyze.drift_slope(sweep.PROTOCOL["widths"], sp) < 0
        gate21 = (
            "FAIL"
            if duplicate
            else (
                "PASS" if passed and width_complete else "MISSING" if not width_complete else "FAIL"
            )
        )
    targets = {}
    for row in runs:
        if row.get("stage") == "T" and row.get("test_loss") is not None:
            key = (
                row["arch"],
                row["arm"],
                row.get("transfer_source"),
                row.get("engine_hold_betas", False),
            )
            targets.setdefault(key, []).append(float(row["test_loss"]))
    transfer = "MISSING"
    beta = "MISSING"
    if all(
        (arch, arm, None, False) in targets
        and len(targets[(arch, arm, None, False)]) == 3
        for arch in ("llama", "deepseek")
        for arm in ("sp", "engine")
    ):
        transfer = (
            "PASS"
            if all(
                analyze.claim_verdict(
                    targets[(arch, "engine", None, False)],
                    targets[(arch, "sp", None, False)],
                )["matches"]
                for arch in ("llama", "deepseek")
            )
            else "FAIL"
        )
    if all(
        (arch, "engine", None, True) in targets
        and (arch, "engine", None, False) in targets
        for arch in ("llama", "deepseek")
    ):
        beta = "PASS"
    parity_rows = [row for row in runs if row.get("stage") == "parity"]
    reference = root / "gpt2_reference.json"
    parity = "MISSING"
    if parity_rows and reference.exists():
        ref = json.loads(reference.read_text())["test_loss"]
        parity = (
            "PASS"
            if len(parity_rows) == 1
            and analyze.measured_loss(parity_rows[0], "test_loss") < ref
            else "FAIL"
        )
    landscape_keys = set(curves)
    required = []
    for arch in ("llama", "deepseek"):
        for arm in ("sp", "mup", "engine"):
            required.extend(
                ("W", arch, arm, width) for width in sweep.PROTOCOL["widths"]
            )
            required.extend(
                ("L", arch, arm, depth) for depth in sweep.PROTOCOL["depths"][arch]
            )
            required.append(("P", arch, arm, None))
        for arm in ("sp", "engine"):
            required.extend(("D", arch, arm, factor) for factor in (0.25, 1.0, 4.0))
        required.append(("T", arch, "sp", None))
        for gauge in ("mup", "unit"):
            required.append(("X-global", arch, gauge, None))
            required.extend(("X-role", arch, gauge, role) for role in ("in", "hidden", "write", "out", "vector"))
    required.extend(("X-retuned", "deepseek", gauge, None) for gauge in ("mup", "unit"))

    def present(item):
        kind, arch, value, detail = item
        if kind in ("W", "L"):
            index = 3 if kind == "W" else 4
            return any(key[0] == kind and key[1] == arch and key[2] == value and key[index] == detail for key in landscape_keys)
        if kind in ("P", "T"):
            return any(key[0] == kind and key[1] == arch and key[2] == value for key in landscape_keys)
        if kind == "D":
            return any(key[0] == "D" and key[1] == arch and key[2] == value and key[11] == detail for key in landscape_keys)
        if kind == "X-global":
            return any(key[0] == "X" and key[1] == arch and key[7] == value and not key[8] and not key[10] for key in landscape_keys)
        if kind == "X-role":
            return any(key[0] == "X" and key[1] == arch and key[7] == value and key[8] == detail for key in landscape_keys)
        return any(key[0] == "X" and key[1] == arch and key[7] == value and key[10] == "llama-retuned" for key in landscape_keys)

    coverage = all(present(item) for item in required)
    stability = (
        "MISSING"
        if not checked_curves or not complete or not coverage
        else "PASS" if stable and not duplicate else "FAIL"
    )
    return [
        (
            "2.1 engine optimum fixed",
            "range <= 0.75; |slope| <= 0.25; SP slope < 0",
            gate21,
        ),
        ("2.2 parity", "parity test loss below GPT-2 reference", parity),
        ("2.3 transfer", "Engine within larger three-seed range", transfer),
        ("2.4 beta control", "control gap reported", beta),
        ("2.5 stability", "finite neighbour seeds and interior minima", stability),
    ]


def gate_rows(stage, root):
    root = Path(root)
    runs = analyze.load_runs(root)
    failed = [row for row in runs if row.get("finished") is not True]
    if stage == "1a":
        coords = []
        for arch in ("llama", "deepseek"):
            path = root / "coord" / f"{arch}.json"
            coords.append(json.loads(path.read_text()) if path.exists() else None)
        coord_status = (
            "MISSING"
            if any(row is None for row in coords)
            else (
                "PASS"
                if all(
                    row.get("passed") is True
                    and row.get("conformance_failures") == []
                    and row.get("criteria")
                    and all(item.get("passed") is True for item in row["criteria"])
                    for row in coords
                )
                else "FAIL"
            )
        )
        tiny = [
            row
            for row in runs
            if row.get("stage") == "smoke" and row.get("width") in (128, 256, 512)
        ]
        resume_status, resume_detail = _resume_status(runs)
        expected = sweep.generate("small", "smoke", "tiny", root / "absent")
        actual_names = {row.get("name") for row in tiny if row.get("finished") is True}
        expected_names = {row["name"] for row in expected}
        duplicate = len(tiny) != len(
            {(row.get("name"), row.get("seed")) for row in tiny}
        )
        plots = all(
            any((root / "analysis" / "small").glob(f"landscape-smoke-{arch}-*.png"))
            for arch in ("llama", "deepseek")
        )
        tiny_status = (
            "FAIL"
            if duplicate
            else "PASS" if actual_names == expected_names and plots else "MISSING"
        )
        return [
            ("1a.1 coordinates", "all slopes satisfy arm criteria", coord_status),
            (
                "1a.2 tiny landscape",
                "exact planned run matrix and both plots",
                tiny_status,
            ),
            (
                "1a.3 GPU resume",
                resume_detail,
                resume_status,
            ),
        ], failed
    if stage == "1b":
        env = root / "check_env.json"
        return [
            (
                "1b.1 environment",
                "all environment probes",
                _environment(env),
            ),
            (
                "1b.2 throughput",
                "all planned W/L/T shapes, 60 steps",
                _throughput(runs),
            ),
            ("1b.3 requeue", "checkpoint, requeue, resume", _requeue(runs)),
            (
                "1b.4 data order",
                "rank hashes equal global slices",
                _data_order(runs),
            ),
        ], failed
    if stage in ("2", "3"):
        return _stage2(runs, root), failed
    raise ValueError(f"unknown stage {stage}")


def collect(stage, root):
    root = Path(root)
    output = root / "collect" / stage
    if output.exists():
        shutil.rmtree(output)
    output.mkdir(parents=True)
    rows, failed = gate_rows(stage, root)
    lines = [f"# Stage {stage}", "", "| gate | criterion | status |", "|---|---|---|"]
    lines.extend(
        f"| {gate} | {criterion} | **{status}** |" for gate, criterion, status in rows
    )
    if stage == "1b":
        benches = [row for row in analyze.load_runs(root) if row.get("bench") is True]
        calibration_status, selected = _bench_calibration(benches)
        if calibration_status == "PASS":
            calibration = root / "calibration"
            calibration.mkdir(parents=True, exist_ok=True)
            (calibration / "micro.json").write_text(
                json.dumps(
                    {key: row["micro_seqs"] for key, row in sorted(selected.items())},
                    indent=2,
                    sort_keys=True,
                ) + "\n"
            )
        if benches:
            lines.extend((
                "", "## Throughput shapes", "",
                "| shape | tokens/s | MFU | max memory (GB) | estimated run GPU-hours |",
                "|---|---:|---:|---:|---:|",
            ))
            for row in sorted(selected.values(), key=lambda item: (item["arch"], item["width"], item["depth"])):
                memory = row.get("max_mem_gb")
                flag = " ⚠ above 90 GB" if memory is not None and memory > 90 else ""
                rate = row.get("tokens_per_s")
                planned = sweep.base_config(
                    "small", row["planned_stage"], row["arch"], "engine",
                    row["width"], row["depth"], row["log2_lr"], row["seed"],
                )
                gpu_hours = planned["tokens"] * planned["nodes"] * 4 / rate / 3600 if rate else "missing"
                lines.append(
                    f"| {row['arch']} d{row['width']} L{row['depth']} micro {row['micro_seqs']} | "
                    f"{rate or 'missing'} | {row.get('mfu', 'missing')} | "
                    f"{memory if memory is not None else 'null'}{flag} | {gpu_hours} |"
                )
    if failed:
        lines.extend(("", "## Failed runs"))
        for row in failed:
            lines.append(f"- `{row.get('name', 'unknown')}`")
    (output / "summary.md").write_text("\n".join(lines) + "\n")
    analyze.plot_landscapes(analyze.load_runs(root), output)
    archive = root / "collect" / f"{stage}.tar.gz"
    with tarfile.open(archive, "w:gz") as stream:
        stream.add(output, arcname=stage)
    return output


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=("1a", "1b", "2", "3"), required=True)
    parser.add_argument("--root", default=None)
    args = parser.parse_args(argv)
    root = args.root or Path(__file__).parents[2] / "results" / "release"
    print(collect(args.stage, root))


if __name__ == "__main__":
    main()
