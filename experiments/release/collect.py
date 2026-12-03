"""Collect one validation stage into a portable report."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import shutil
import sys
import tarfile

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # this checkout, not the editable install
from . import analyze, gates
from experiments import verdicts
from tensor_engine.assumptions import GAUSSIAN_DRIFT_SEEDS
from tensor_engine.checks import Passed, Record
from . import sweep
from .coord import (ARCHS, ARMS, LOOKS, QUANTITIES, UNSOUND_REPORTED, WIDTHS, arms_stated, look_schedule, on_gpu,
                    unstated_arms)
from .data import Order
from .train import NO_EDITS, digest, next_logged


# The deterministic fields of a record; seconds, tokens_per_s and max_mem_gb depend on the machine, not the run.
RESUME_KEYS = ("kind", "step", "split", "tokens", "loss", "indexer_loss", "lr_scale", "grad_norm", "clipped")


def _resume_records(run) -> list[dict]:
    return [
        {key: event[key] for key in RESUME_KEYS if key in event}
        for event in gates.log_events(run)
        if event.get("kind") in ("train", "eval")
    ]


def _resume_status(runs, root) -> Record:
    by_name = {row.get("name"): row for row in runs}
    pairs = {}
    for config in sweep.diagnostic_phase(root, "gpuresume"):
        pairs.setdefault((config["arch"], "det" if config["deterministic"] else "bf16"), {})[
            "stop" if config["stop_at_step"] else "full"] = by_name.get(config["name"])
    for arch in ("llama", "deepseek"):
        for mode in ("det", "bf16"):
            full, stopped = pairs[arch, mode]["full"], pairs[arch, mode]["stop"]
            if full is None or stopped is None:
                return "MISSING", f"missing {arch} {mode} pair"
            left, right = _resume_records(full), _resume_records(stopped)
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


def _environment(path) -> Record:
    if not path.exists():
        return "MISSING"
    payload = json.loads(path.read_text())
    required = (
        payload.get("passed") is True
        and payload.get("world", 0) >= 8
        and payload.get("nodes", 0) >= 2
        and isinstance(payload.get("gpus_per_node"), list)
        and len(payload["gpus_per_node"]) == payload.get("nodes")
        and all(count == sweep.GPUS_PER_NODE for count in payload["gpus_per_node"])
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


def _resumed_exactly(events, stop_index, steps) -> Passed:
    """The stop checkpoint at ``events[stop_index]`` was followed by a restart of the same Slurm job, one restart later,
    that resumed from the stop step and logged its first record at the next logged step."""
    stop = events[stop_index]["step"]
    starts = [index for index, event in enumerate(events) if event.get("kind") == "start"]
    before = [index for index in starts if index < stop_index]
    after = [index for index in starts if index > stop_index]
    if not before or not after:
        return False
    first, resumed = events[before[-1]], events[after[0]]
    count = first.get("slurm_restart_count")
    same_job = resumed.get("slurm_job_id") is not None and all(
        resumed.get(key) == first.get(key)
        for key in ("slurm_job_id", "slurm_array_job_id", "slurm_array_task_id")
    )
    if not same_job or count is None or resumed.get("slurm_restart_count") != count + 1:
        return False
    if resumed.get("resumed_from") != stop:
        return False
    trains = [event for event in events[after[0]:] if event.get("kind") == "train"]
    return bool(trains) and trains[0].get("step") == next_logged(stop, steps)


def _requeue(runs, root) -> Record:
    names = {c["name"] for c in sweep.diagnostic_phase(root, "requeue")}
    rows = [row for row in runs if row.get("name") in names]
    if not rows:
        return "MISSING"
    if len(rows) != 1 or rows[0].get("finished") is not True:
        return "FAIL"
    row = rows[0]
    events = gates.log_events(row)
    stops = [
        index for index, event in enumerate(events)
        if event.get("kind") == "ckpt" and event.get("reason") == "stop"
    ]
    trains = [event for event in events if event.get("kind") == "train"]
    steps = [event.get("step") for event in trains]
    consistent = all(
        event.get("tokens") == event["step"] * row["batch_seqs"] * row["seq"] for event in trains
    )
    advancing = all(a < b for a, b in zip(steps, steps[1:]))
    resumed = all(_resumed_exactly(events, index, row["steps"]) for index in stops)
    return "PASS" if stops and consistent and advancing and resumed else "FAIL"


def _bench_calibration(runs, root) -> Record:
    """(status, {shape: the selected benchmark run}, detail) from the registered benchmark runs only
    (`sweep.bench_configs`, by content name)."""
    expected_rows = sweep.bench_configs(root)
    names = {row["name"] for row in expected_rows}
    bench = [row for row in runs if row.get("name") in names]
    if not bench:
        return "MISSING", {}, ""
    if {row["name"] for row in bench} != names:
        return "FAIL", {}, ""
    unmeasured = sorted(    # None: a job resumed in its last steps measured none; 1b.2 cannot compare its micro-batch
        row["name"] for row in bench
        if row.get("finished") is True and not ((row.get("tokens_per_s") or 0) > 0 and (row.get("mfu") or 0) > 0)
    )
    if unmeasured:
        return "FAIL", {}, "no throughput measured for " + ", ".join(unmeasured)
    selected = {}
    for key in {sweep.shape_key(row) for row in expected_rows}:
        candidates = [
            row for row in bench
            if sweep.shape_key(row) == key
            and row.get("finished") is True
            and row.get("steps", 0) >= 60
            and row.get("max_mem_gb") is not None
            and row["max_mem_gb"] <= 88
        ]
        if not candidates:
            return "FAIL", {}, ""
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
                return "FAIL", {}, ""
            micro = max(micros)
            sparse, dense = pairs[(micro, False)], pairs[(micro, True)]
            selected[key] = {
                **sparse,
                "sparse_tokens_per_s": sparse["tokens_per_s"],
                "dense_tokens_per_s": dense["tokens_per_s"],
            }
        else:
            selected[key] = max(candidates, key=lambda row: row["micro_seqs"])
    return "PASS", selected, ""


def _data_order(runs, root) -> Record:
    names = {c["name"] for c in sweep.diagnostic_phase(root, "requeue")}
    probes = [row for row in runs if row.get("name") in names]
    if len(probes) != 1:
        return "MISSING"
    row = probes[0]
    events = gates.log_events(row)
    starts = [event for event in events if event.get("kind") == "start"]
    records = [event for event in events if event.get("kind") == "data"]
    if not starts or {event.get("step") for event in records} != {0, 1, 2}:
        return "FAIL"
    start = starts[0]
    valid = start.get("world") == 8 and len(start.get("hosts", ())) == 2
    order = Order(start.get("order_windows", 0), row["seed"])
    for event in records:
        indices = order.global_batch(event["step"], row["batch_seqs"])
        expected = [digest(Order.rank_slice(indices, rank, 8)) for rank in range(8)]
        valid &= event.get("indices") == indices.tolist()
        valid &= event.get("ranks") == expected
    return "PASS" if valid else "FAIL"


def _arm21(runs, arch, arm) -> Record:
    """One arm's absolute drift-slope decision as (status, note, its `analyze.drift_walk`), which gates nothing:
    `coupled_optimum`'s power Monte Carlo of the per-arm bounds `verdicts.drift_difference` combines. The walk over the
    registered looks (`verdicts.DRIFT_LOOKS`; per look the compared seeds on each W width's seed-1 block, a compared seed's divergence
    there a missing loss, a complete width whose seed-mean interpolant has no interior minimum failing); the Engine's
    drift slope shown within ±τ, SP's below 0 (per-width t and sign argmin reaches and the joint t over widths, a test
    reading a missing loss by certified signs, exact, PROTOCOL 2.1)."""
    walk = analyze.drift_walk(runs, arch, arm)
    looks = f"look {walk.look} of {len(verdicts.DRIFT_LOOKS)} ({verdicts.DRIFT_LOOKS[walk.look]} seeds)"
    if walk.status == "MISSING":
        return "MISSING", f"{walk.reason} ({looks})", walk
    if walk.found is None:
        return "FAIL", f"{walk.reason} ({looks})", walk
    low, high = walk.found["bounds"]
    slope = "undetermined" if walk.found["slope"] is None else f"{walk.found['slope']:+.3g}"
    note = f"{arch} {arm}: {looks}, slope {slope} in [{low:+.3g}, {high:+.3g}]"
    note += f", τ {analyze.drift_tolerance(arch):.3g}" if arm == "engine" else ""
    diverged = not all(math.isfinite(loss) for _, table in walk.curves for row in table for loss in row)
    note += " (a compared run diverged: the tests reading its loss use certified signs)" if diverged else ""
    note += f"; {walk.reason}" if walk.reason else ""
    note += f"; level resting on {GAUSSIAN_DRIFT_SEEDS.name} (`assumptions.GAUSSIAN_DRIFT_SEEDS`)"
    return walk.status, note, walk


CRITERIA = {    # each Stage 2 gate's title and criterion; its inputs and prerequisites are `gates.GATES`
    "2.1": ("width transfer",
            "both parts: the Engine's jointly finished mean regret of carrying the proxy width's seed-1 lr below Δ at every wider "
            "W width with no carried divergence (paired t against each rival of seed 1's block, intersection-union, "
            f"one-sided 0.05; W seeds 2..n + 1 at the registered looks n = {verdicts.DRIFT_LOOKS}, look k spending "
            "2^-(k+1)), and step conformance; the slopes reported, not tested (PROTOCOL 2.1)"),
    "2.2": ("parity", "the registered parity run's test loss below GPT-2 reference's on the same test windows"),
    "2.3": ("transfer", "Engine not worse than tuned SP nor, in small and medium, the retuned Engine by Δ (paired "
            "one-sided t, the n confirmation seeds, disjoint from P's; level 0.05 given Δ, ≤ 0.10 with Δ's bound); Δ and n per architecture from P"),
    "2.4": ("beta control", "the β control better than the Engine (Engine not non-inferior to it by Δ) is flagged to "
            "the user before MEDIUM"),
    "2.5": ("stability", "every registered curve at its registered points: finite neighbour seeds, interior minima"),
}


def _stage2(runs, root, variant) -> Record:
    """The rows of the gates ``variant``'s stage decides, rendered from their `gates.Verdict`s alone."""
    found = gates.verdicts_of(variant, runs, root)
    return [(f"{number} {CRITERIA[number][0]}", CRITERIA[number][1] + verdict.text(), verdict.status)
            for number, verdict in found.items()]


def _present(item, landscape_keys) -> Passed:
    """Whether a curve of the required ``item`` (kind, arch, arm or None, its width, depth, factor or role) is among
    ``landscape_keys`` (`_stage2`'s curve keys)."""
    kind, arch, value, detail = item
    if kind in ("W", "L"):
        index = 3 if kind == "W" else 4
        return any(key[0] == kind and key[1] == arch and key[2] == value and key[index] == detail for key in landscape_keys)
    if kind in ("P", "T"):
        return any(key[0] == kind and key[1] == arch and key[2] == value for key in landscape_keys)
    if kind == "D":
        return any(key[0] == "D" and key[1] == arch and key[2] == value and key[10] == detail for key in landscape_keys)
    if kind == "X-role":
        return any(key[0] == "X" and key[1] == arch and key[7] == detail for key in landscape_keys)
    return any(key[0] == "X" and key[1] == arch and key[9] == "llama-retuned" for key in landscape_keys)


def _tiny_runs(runs, root) -> tuple[list[dict], set[str]]:
    """The planned tiny-landscape runs; the gpuresume pairs share their stage and widths but are not landscapes."""
    planned = {row["name"] for row in sweep.diagnostic_phase(root, "tiny")}
    return [row for row in runs if row.get("name") in planned], planned


STAGE_VARIANTS = {stage.collect: variant for variant, stage in gates.STAGES.items()}


def coord_passed(result) -> Passed:
    """A coord JSON passes only with a passing row (or one an `UNSOUND_REPORTED` arm reports) for every arm, quantity
    and gated tensor: an incomplete file is a failed run (coord does not rerun over an existing output), not a missing
    one."""
    rows = result.get("criteria", [])
    gated = result.get("gated")
    gated = {arm: tensors for arm, tensors in (gated.items() if isinstance(gated, dict) else ())
             if isinstance(tensors, list) and all(isinstance(tensor, str) for tensor in tensors)}
    covered = {(row.get("arm"), row.get("quantity"), row.get("tensor")) for row in rows}
    required = {(arm, quantity, tensor) for arm in ARMS for quantity in QUANTITIES for tensor in gated.get(arm, ())}
    return (result.get("passed") is True and result.get("conformance_failures") == []
            and result.get("conformance_underpowered") == []
            and all(gated.get(arm) for arm in ARMS) and covered >= required
            and all(row.get("passed") is True or (row.get("reported") is True and row.get("arm") in UNSOUND_REPORTED)
                    for row in rows))


def _coord_result(directory, arch) -> Record:
    """``arch``'s coord JSON, None while its chain has not finished, or a failed result with its ``reason``: one not
    run from a committed checkout without uncommitted edits (`train.git_edits` of an empty diff), at ``arch``'s
    registered looks (`coord.LOOKS`) and widths (`coord.WIDTHS`), not the registered gate on a GPU (PROTOCOL 1a.1
    never uses a CPU number), or stating nothing for some gated arm (`coord.unstated_arms`)."""
    path = directory / f"{arch}.json"
    if not path.exists():
        return None
    result = json.loads(path.read_text())
    if result.get("commit") is None or result.get("edits") != NO_EDITS:
        return {"passed": False, "reason": f"{arch}: run from commit {result.get('commit')} with uncommitted edits "
                                           f"{result.get('edits')}, not a committed checkout"}
    schedule = look_schedule(*LOOKS[arch])
    if result.get("schedule") != schedule:
        return {"passed": False, "reason": f"{arch}: run at looks {result.get('schedule')}, not its registered "
                                           f"{schedule}"}
    if result["widths"] != list(WIDTHS[arch]):
        return {"passed": False, "reason": f"{arch}: run at widths {result['widths']}, not its registered "
                                           f"{list(WIDTHS[arch])}"}
    device = result.get("device")
    if result.get("kind") != "gate" or device is None or not on_gpu(device):
        return {"passed": False, "reason": f"{arch}: not the gate on a GPU (kind {result.get('kind')}, device "
                                           f"{device})"}
    if unstated := unstated_arms(result):
        return {"passed": False, "reason": f"{arch}: its result states nothing for its gated arms {unstated} "
                                           "(`coord.arm_stated`), so what their pass rests on is unknown"}
    return result


def gate_rows(stage, root, runs, output) -> Record:
    """The gate table for ``stage``; ``output`` holds the plots written before gating."""
    root = Path(root)
    failed = [row for row in runs if row.get("finished") is not True and row.get("diverged") is None]
    if stage == "1a":
        coords = [_coord_result(root / "coord", arch) for arch in ARCHS]
        coord_status = (
            "MISSING"
            if any(row is None for row in coords)
            else (
                "PASS" if all(coord_passed(row) for row in coords) else "FAIL"
            )
        )
        tiny, planned = _tiny_runs(runs, root)
        resume_status, resume_detail = _resume_status(runs, root)
        # a diverged run is a result (loss = infinity), not a missing one
        present = {
            row["name"] for row in tiny
            if row.get("finished") is True or row.get("diverged") is not None
        }
        duplicate = len(tiny) != len(
            {(row.get("name"), row.get("seed")) for row in tiny}
        )
        plots = all(
            any(Path(output).glob(f"landscape-smoke-{arch}-*.png"))
            for arch in ("llama", "deepseek")
        )
        tiny_status = (
            "FAIL"
            if duplicate
            else "PASS" if present == planned and plots else "MISSING"
        )
        return [
            (
                "1a.1 coordinates",
                "on a GPU at the registered widths and each model's registered sequential looks: measured slopes "
                "within ±0.15 of the engine's derived exponents, one-sided where crossovers along width lower "
                "(≤ e + 0.15) or raise (≥ e − 0.15) them, with the law they declare fitting the seeds, its leading term "
                "significantly positive and its n^-0.3 decay excluded; engine module_conformance within 0.4 on both "
                "models; undetermined: "
                + "; ".join(
                    f"{row['arch']} {item['arm']} {item['quantity']} {item['tensor']} ({item['undetermined']})"
                    for row in coords
                    if row is not None
                    for item in row.get("criteria", [])
                    if item.get("undetermined")
                )
                + "".join(f"; {row['reason']}" for row in coords if row is not None and "reason" in row)
                # a pass resting on an arm's premise says so (`coord.arm_stated`)
                + "".join(arms_stated({f"{row['arch']} {arm}": names
                                       for arm, names in row["arms_stated"].items()})
                          for row in coords if row is not None and "reason" not in row),
                coord_status,
            ),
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
        throughput, _, throughput_detail = _bench_calibration(runs, root)
        return [
            (
                "1b.1 environment",
                "all environment probes",
                _environment(env),
            ),
            (
                "1b.2 throughput",
                "all planned W/L/T shapes, 60 steps" + (f"; {throughput_detail}" if throughput_detail else ""),
                throughput,
            ),
            ("1b.3 requeue", "checkpoint, requeue, resume", _requeue(runs, root)),
            (
                "1b.4 data order",
                "rank hashes equal global slices",
                _data_order(runs, root),
            ),
        ], failed
    if stage in ("2", "3"):
        return _stage2(runs, root, STAGE_VARIANTS[stage]), failed
    raise ValueError(f"unknown stage {stage}")


def collect(stage, root) -> Path:
    root = Path(root)
    output = root / "collect" / stage
    if output.exists():
        shutil.rmtree(output)
    output.mkdir(parents=True)
    bench = [c["name"] for c in sweep.bench_configs(root)]

    def recorded() -> str:    # the hash the persisted verdicts or calibration record ("" for none)
        if stage in STAGE_VARIANTS:
            return gates.stage_inputs(root, STAGE_VARIANTS[stage])
        return sweep.inputs_hash(root, bench) if stage == "1b" else ""

    inputs = recorded()    # before reading the runs, and checked after
    runs = gates.stage_runs(root, STAGE_VARIANTS[stage]) if stage in STAGE_VARIANTS else analyze.load_runs(root)
    if stage == "1a" or stage in STAGE_VARIANTS:    # registered runs only
        analyze.plot_landscapes(_tiny_runs(runs, root)[0] if stage == "1a"
                                else sweep.registered_runs(runs, STAGE_VARIANTS[stage]), output)
    rows, failed = gate_rows(stage, root, runs, output)
    if inputs != recorded():
        raise RuntimeError(f"runs changed while collecting Stage {stage}: rerun collect --stage {stage}")
    lines = [f"# Stage {stage}", "", "| gate | criterion | status |", "|---|---|---|"]
    lines.extend(gates.row(gate, criterion, status) for gate, criterion, status in rows)
    if stage in STAGE_VARIANTS:    # what a later stage's launch reads (`gates.launch`), not the summary's text
        (output / gates.VERDICTS).write_text(json.dumps(
            {"inputs": inputs,
             "gates": {gate.split()[0]: {"status": status, "row": gates.row(gate, criterion, status)}
                       for gate, criterion, status in rows}}, indent=1) + "\n")
    if stage == "1b":
        env = root / "check_env.json"
        traces = json.loads(env.read_text()).get("trace", {}) if env.exists() else {}
        if traces:    # reported, not gated
            lines.extend(("", "## Engine trace at release sizes", "",
                          "| arch | seconds | cumulative peak RSS (GiB) | lint findings |", "|---|---:|---:|---:|"))
            lines.extend(f"| {arch} | {item.get('seconds')} | {item.get('cumulative_peak_rss_gib')} | {item.get('lint_findings')} |"
                         for arch, item in sorted(traces.items()))
        benches = [row for row in runs if row.get("name") in bench]
        calibration_status, selected, _ = _bench_calibration(benches, root)
        if calibration_status == "PASS":    # with the hash of the benchmark runs it reads (`sweep.calibration`)
            calibration = root / "calibration"
            calibration.mkdir(parents=True, exist_ok=True)
            (calibration / "micro.json").write_text(json.dumps(
                {"inputs": inputs,
                 "shapes": {key: row["micro_seqs"] for key, row in sorted(selected.items())}},
                indent=2, sort_keys=True) + "\n")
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
                gpu_hours = planned["tokens"] * planned["nodes"] * sweep.GPUS_PER_NODE / rate / 3600 if rate else "missing"
                lines.append(
                    f"| {row['arch']} d{row['width']} L{row['depth']} micro {row['micro_seqs']} | "
                    f"{rate or 'missing'} | {row.get('mfu', 'missing')} | "
                    f"{memory if memory is not None else 'null'}{flag} | {gpu_hours} |"
                )
    diverged = [row for row in runs if row.get("diverged") is not None]
    if diverged:
        lines.extend(("", "## Diverged runs (loss = inf)"))
        lines.extend(f"- `{row['name']}` at step {row['diverged']}" for row in diverged)
    if failed:
        lines.extend(("", "## Failed runs"))
        for row in failed:
            lines.append(f"- `{row.get('name', 'unknown')}`")
    (output / "summary.md").write_text("\n".join(lines) + "\n")
    archive = root / "collect" / f"{stage}.tar.gz"
    with tarfile.open(archive, "w:gz") as stream:
        stream.add(output, arcname=stage)
    return output


def main(argv=None) -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=("1a", "1b", "2", "3"), required=True)
    parser.add_argument("--root", default=None)
    args = parser.parse_args(argv)
    root = args.root or Path(__file__).parents[2] / "results" / "release"
    print(collect(args.stage, root))


if __name__ == "__main__":
    main()
