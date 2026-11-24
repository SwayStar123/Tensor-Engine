"""Collect one validation stage into a portable report."""

from __future__ import annotations

import argparse
from collections import defaultdict
import json
import math
from pathlib import Path
import shutil
import sys
import tarfile

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # this checkout, not the editable install
from . import analyze
from experiments import verdicts
from tensor_engine.assumptions import GAUSSIAN_DRIFT_SEEDS
from . import sweep
from .arms import TUNED_ROLES
from .coord import ARCHS, ARMS, LOOKS, QUANTITIES, UNSOUND_REPORTED, WIDTHS, look_schedule, on_gpu
from .data import Order
from .train import NO_EDITS, digest, next_logged


def _log(row):
    path = row.get("path")
    log = Path(path) / "log.jsonl" if path else None
    if not log or not log.exists():
        return []
    return [json.loads(line) for line in log.read_text().splitlines() if line.strip()]


# The deterministic fields of a record; seconds, tokens_per_s and max_mem_gb depend on the machine, not the run.
RESUME_KEYS = ("kind", "step", "split", "tokens", "loss", "indexer_loss", "lr_scale", "grad_norm", "clipped")


def _resume_records(run):
    return [
        {key: event[key] for key in RESUME_KEYS if key in event}
        for event in _log(run)
        if event.get("kind") in ("train", "eval")
    ]


def _resume_status(runs):
    by_name = {row.get("name"): row for row in runs}
    for arch in ("llama", "deepseek"):
        for mode in ("det", "bf16"):
            full = by_name.get(f"gpuresume-{arch}-{mode}-full")
            stopped = by_name.get(f"gpuresume-{arch}-{mode}-stop")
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


def _resumed_exactly(events, stop_index, steps):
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


def _requeue(runs):
    rows = [row for row in runs if row.get("name") == "requeue-llama"]
    if not rows:
        return "MISSING"
    if len(rows) != 1 or rows[0].get("finished") is not True:
        return "FAIL"
    row = rows[0]
    events = _log(row)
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


BENCH_VARIANTS = ("small", "medium")    # Stage 1b calibrates the pilot's and MEDIUM's shapes in one submission


def _bench_calibration(runs):
    bench = [row for row in runs if row.get("bench") is True]
    if not bench:
        return "MISSING", {}, ""
    expected_rows = list({
        row["name"]: row
        for variant in BENCH_VARIANTS
        for row in sweep.generate(variant, "1b", "bench", Path("/nonexistent"))
    }.values())
    expected = {(sweep.shape_key(row), row["micro_seqs"]) for row in expected_rows}
    actual = {(sweep.shape_key(row), row.get("micro_seqs")) for row in bench}
    if actual != expected:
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
        expected = [digest(Order.rank_slice(indices, rank, 8)) for rank in range(8)]
        valid &= event.get("indices") == indices.tolist()
        valid &= event.get("ranks") == expected
    return "PASS" if valid else "FAIL"


def _parity(parity_rows, reference):
    """Gate 2.2: the parity run's test loss below the GPT-2 reference, on the same number of test tokens."""
    if len(parity_rows) != 1:
        return "FAIL", f"; {len(parity_rows)} parity runs"
    tests = [e for e in _log(parity_rows[0]) if e.get("kind") == "eval" and e.get("split") == "test"]
    if not tests:
        return "FAIL", "; the parity log has no test eval record"
    if tests[-1]["tokens"] != reference["tokens"]:
        return "FAIL", f"; parity evaluated {tests[-1]['tokens']} test tokens, the reference {reference['tokens']}"
    return ("PASS" if analyze.measured_loss(parity_rows[0], "test_loss") < reference["test_loss"] else "FAIL"), ""


def _combine(statuses, bad):
    """One gate from its per-architecture statuses: FAIL beats MISSING beats ``bad`` beats PASS."""
    for status in ("FAIL", "MISSING", bad):
        if status in statuses:
            return status
    return "PASS"


def _target_gates(runs):
    """Gates 2.3 and 2.4 as ((status, detail), (status, detail)): the paired tests at each architecture's Δ and seed
    count n, on seeds 2..n + 1; 2.3 needs the Engine not worse than both tuned SP and the retuned Engine. An architecture
    whose P data leave Δ or n undetermined, or a target arm with two runs of one seed, fails both; one still missing P
    runs for them, or a compared arm's seeds, is missing."""
    try:
        targets = {arch: analyze.target_losses(runs, arch) for arch in ("llama", "deepseek")}
    except ValueError as error:
        return ("FAIL", f"; {error}"), ("FAIL", f"; {error}")
    no_baseline = any(    # every seed-1 point of a target grid reported, all diverged: no baseline (FAIL, not a vacuous pass)
        not targets[arch][label]
        and len({
            row["log2_lr"] for row in runs
            if row.get("stage") == "T" and row["arch"] == arch and row["seed"] == 1
            and analyze.target_arm(row) == arm and row.get("diverged") is not None
        }) == sweep.TARGET_GRID_POINTS
        for arch in targets for label, arm in analyze.TARGET_GRIDS.items()
    )
    transfer, beta = [], []
    details = {"transfer": [], "beta": []}
    for arch, arms in targets.items():
        try:
            design = analyze.arch_design(runs, arch)
            delta, count = design["delta"], design["seeds"]
        except analyze.Pending as error:
            transfer.append("MISSING")
            beta.append("MISSING")
            for notes in details.values():
                notes.append(str(error))
            continue
        except ValueError as error:
            transfer.append("FAIL")
            beta.append("FAIL")
            for notes in details.values():
                notes.append(str(error))
            continue
        engine, sp, retuned, control = (analyze.compared_seeds(arms[label], count)
                                        for label in ("engine", "tuned sp", "retuned engine", "beta control"))
        for gate, statuses, reference, name, failure in (
            ("transfer", transfer, sp, "tuned SP", "FAIL"), ("transfer", transfer, retuned, "retuned Engine", "FAIL"),
            ("beta", beta, control, "β control", "FLAG")
        ):
            if engine is None or reference is None:
                statuses.append("MISSING")
                details[gate].append(f"{arch} Engine vs {name}, seeds 2..{count + 1}: missing")
                continue
            statuses.append("PASS" if verdicts.non_inferior(engine, reference, delta) else failure)
            details[gate].append(f"{arch} Engine vs {name}, seeds 2..{count + 1}: {analyze.paired_report(engine, reference, delta)}")
    notes = {gate: "".join(f"; {note}" for note in items) for gate, items in details.items()}
    return (
        ("FAIL" if no_baseline else _combine(transfer, "FAIL"), notes["transfer"]),
        (_combine(beta, "FLAG"), notes["beta"]),
    )


def _arm21(runs, arch, arm):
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


def _regret21(runs, arch):
    """The Engine's gate-2.1 decision as (status, note): `analyze.regret_walk`; its transfer tolerance (the slope against
    ±τ, `analyze.drift_report` at the deciding look) reported, its width drift undetermined, not tested."""
    walk = analyze.regret_walk(runs, arch)
    looks = f"look {walk.look} of {len(verdicts.DRIFT_LOOKS)} ({verdicts.DRIFT_LOOKS[walk.look]} seeds)"
    if walk.found is None:
        return walk.status, f"{arch} engine regret: {walk.reason} ({looks})"
    widths = ", ".join(f"d{width} {bound:+.3g}" for width, bound in zip(analyze.target_widths(arch), walk.found["bounds"]))
    outside = ", ".join(f"d{width} {lrs}" for width, lrs in zip(analyze.target_widths(arch), walk.found["excluded"]) if lrs)
    note = (f"{arch} engine regret of log2 lr {walk.carried:g}: {looks}, upper bounds {widths} vs Δ "
            f"{walk.found['delta']:.4g}; carried divergence rate < {walk.found['divergence']:.3g} per width if passed"
            f"; seed-1 lrs outside the rival block: {outside or 'none'}")
    note += f"; {walk.reason}" if walk.reason else ""
    try:
        drift = analyze.drift_report(runs, arch, "engine", walk.look)
    except ValueError as error:    # Pending among them: a report only
        return walk.status, f"{note}; transfer tolerance (reported): {error}"
    slope = "undetermined" if drift["slope"] is None else f"{drift['slope']:+.3g}"
    low, high = drift["bounds"]
    return walk.status, (f"{note}; transfer tolerance (reported): {slope} in [{low:+.3g}, {high:+.3g}], within "
                         f"±τ {analyze.drift_tolerance(arch):.3g} {'shown' if drift['fixed'] else 'not shown'}")


def _slopes21(runs, arch):
    """Gate 2.1's reported slope lines (no verdict): SP's θ against 0 and SP's minus the Engine's, at look 0."""
    try:
        sp, difference = analyze.slope_lines(runs, arch)
    except ValueError as error:    # Pending among them: a report only
        return f"{arch} slopes (reported): {error}"
    lines = [f"{arch} {name} (reported): {'undetermined' if record['slope'] is None else format(record['slope'], '+.3g')} "
             f"in [{record['bounds'][0]:+.3g}, {record['bounds'][1]:+.3g}], below 0 {'shown' if record['falls'] else 'not shown'}"
             for name, record in (("sp slope", sp), ("sp − engine slope", difference))]
    return "; ".join(lines)


STEP_PENDING = ("gate 2.1's step-conformance executor (the change across updates 1, 8, 16, 32 on both release models) "
                "and its finite-size prediction (PR #418) are not built: PROTOCOL \"Gate 2.1, step conformance\", todo")
"""Why gate 2.1's step part cannot be read: it reads MISSING, and `advance.sh` launches no stage while this is set."""


def _regret_gate(runs):
    """Gate 2.1's regret part as (status, notes): `_regret21` per architecture, FAIL beating MISSING."""
    decided = [_regret21(runs, arch) for arch in ("llama", "deepseek")]
    return _combine([status for status, _ in decided], "FAIL"), [note for _, note in decided]


def _gate21(runs):
    """Gate 2.1 as (status, detail): the regret part and the step part (MISSING while `STEP_PENDING`), never a pass on
    one alone; the slope lines reported."""
    regret, notes = _regret_gate(runs)
    notes += [_slopes21(runs, arch) for arch in ("llama", "deepseek")] + [f"step conformance: {STEP_PENDING}"]
    return _combine([regret, "MISSING"], "FAIL"), "".join(f"; {note}" for note in notes)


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
            row["tokens"], row["batch_seqs"], scan_role, role_lr, row.get("transfer_source", ""),
            row.get("duration_factor", 1.0),
        )
        curves.setdefault(key, []).append(row)
    try:
        compared = range(2, analyze.arch_seed_count(runs, "deepseek") + 2)
    except ValueError:    # no seed count yet (Pending or undetermined): DeepSeek's one-lr curves cannot be complete
        compared = ()
    stable = True
    complete = True
    checked_curves = 0
    for key, values in curves.items():

        def coordinate(row):
            return math.log2(row["role_lr"][key[7]]) if key[7] else row["log2_lr"]

        by_lr = {}
        for row in values:
            by_lr.setdefault(coordinate(row), []).append(analyze.measured_loss(row))
        xs = sorted(by_lr)
        stage, source = key[0], key[9]
        seeds = defaultdict(set)
        for row in values:
            seeds[row["seed"]].add(coordinate(row))
        if stage == "X" and source in ("own", "llama-zero"):    # one lr, at Llama's three seeds or DeepSeek's compared seeds
            needed = sweep.PROTOCOL["seeds"] if key[1] == "llama" else compared
            complete &= bool(needed) and all(seeds[seed] == set(xs) for seed in needed)
            continue
        if len(xs) < 3:
            continue
        checked_curves += 1
        ys = [float(sum(losses) / len(losses)) for losses in map(by_lr.get, xs)]
        try:
            anchor = analyze.best_lr(values, coordinate)
        except ValueError:    # every seed-1 run diverged: no finite minimum
            stable = False
            continue
        if anchor is None:    # no seed-1 run yet
            complete = False
            continue
        best = xs.index(anchor)    # checked around the best seed-1 point, where the generator ran seeds 2 and 3
        neighbour_lrs = set(xs[max(0, best - 1) : min(len(xs), best + 2)])
        if stage in ("W", "L", "D", "P"):
            curve_complete = all(seeds[seed] >= neighbour_lrs for seed in (1, 2, 3))
        elif stage == "T" or source == "llama-retuned":    # seeds 2 and 3 at the best point: tuned SP, retuned transfer
            curve_complete = seeds[1] >= set(xs) and all(xs[best] in seeds[seed] for seed in (2, 3))
        else:
            curve_complete = seeds[1] >= set(xs)
        complete &= curve_complete
        stable &= best not in (0, len(ys) - 1)
        stable &= all(
            math.isfinite(ys[index])
            for index in range(max(0, best - 1), min(len(ys), best + 2))
        )
        stable &= analyze.interior_minimum(ys) is not None    # also required of the seed-averaged curve
    gate21, gate21_detail = _gate21(runs)
    (transfer, transfer_detail), (beta, beta_detail) = _target_gates(runs)
    parity_rows = [row for row in runs if row.get("stage") == "parity"]
    reference = root / "gpt2_reference.json"
    parity, parity_detail = "MISSING", ""
    if parity_rows and reference.exists():
        parity, parity_detail = _parity(parity_rows, json.loads(reference.read_text()))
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
        required.extend(("X-role", arch, None, role) for role in TUNED_ROLES)
    required.append(("X-retuned", "deepseek", None, None))

    def present(item):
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

    coverage = all(present(item) for item in required)
    stability = (
        "MISSING"
        if not checked_curves or not complete or not coverage
        else "PASS" if stable and not duplicate else "FAIL"
    )
    return [
        (
            "2.1 width transfer",
            "both parts: the Engine's finite-loss regret of carrying the proxy width's seed-1 lr below Δ at every wider "
            "W width with no carried divergence (paired t against each rival of seed 1's block, intersection-union, "
            f"one-sided 0.05; seeds 2..n + 1 at the registered looks n = {verdicts.DRIFT_LOOKS}, look k spending "
            "2^-(k+1)), and step conformance; the slopes reported, not tested (PROTOCOL 2.1)" + gate21_detail,
            gate21,
        ),
        ("2.2 parity", "parity test loss below GPT-2 reference" + parity_detail, parity),
        (
            "2.3 transfer",
            "Engine not worse than tuned SP nor the retuned Engine by Δ (paired one-sided t, seeds 2..n + 1; level 0.05 given Δ, ≤ 0.10 with Δ's bound); Δ and n per architecture from P"
            + transfer_detail,
            transfer,
        ),
        (
            "2.4 beta control",
            "the β control better than the Engine (Engine not non-inferior to it by Δ) is flagged to the user before MEDIUM"
            + beta_detail,
            beta,
        ),
        ("2.5 stability", "finite neighbour seeds and interior minima", stability),
    ]


def _tiny_runs(runs, root):
    """The planned tiny-landscape runs; the gpuresume pairs share their stage and widths but are not landscapes."""
    planned = {row["name"] for row in sweep.generate("small", "smoke", "tiny", root / "absent")}
    return [row for row in runs if row.get("name") in planned], planned


STAGE_VARIANTS = {"2": "small", "3": "medium"}


def _coord_passed(result):
    """A coord JSON passes only with a passing row (or one an `UNSOUND_REPORTED` arm reports) for every arm, quantity
    and gated tensor: an incomplete file is a failed run (coord does not rerun over an existing output), not a missing
    one."""
    rows = result.get("criteria", [])
    gated = result.get("gated", {})
    covered = {(row.get("arm"), row.get("quantity"), row.get("tensor")) for row in rows}
    required = {(arm, quantity, tensor) for arm in ARMS for quantity in QUANTITIES for tensor in gated.get(arm, ())}
    return (result.get("passed") is True and result.get("conformance_failures") == []
            and result.get("conformance_underpowered") == []
            and all(gated.get(arm) for arm in ARMS) and covered >= required
            and all(row.get("passed") is True or (row.get("reported") is True and row.get("arm") in UNSOUND_REPORTED)
                    for row in rows))


def _coord_result(directory, arch):
    """``arch``'s coord JSON, None while its chain has not finished, or a failed result with its ``reason``: one not
    run from a committed checkout without uncommitted edits (`train.git_edits` of an empty diff), at ``arch``'s
    registered looks (`coord.LOOKS`) and widths (`coord.WIDTHS`), or not the registered gate on a GPU (PROTOCOL 1a.1
    never uses a CPU number)."""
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
    return result


def gate_rows(stage, root, runs, output):
    """The gate table for ``stage``; ``output`` holds the plots written before gating."""
    root = Path(root)
    failed = [row for row in runs if row.get("finished") is not True and row.get("diverged") is None]
    if stage == "1a":
        coords = [_coord_result(root / "coord", arch) for arch in ARCHS]
        coord_status = (
            "MISSING"
            if any(row is None for row in coords)
            else (
                "PASS" if all(_coord_passed(row) for row in coords) else "FAIL"
            )
        )
        tiny, planned = _tiny_runs(runs, root)
        resume_status, resume_detail = _resume_status(runs)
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
                + "".join(f"; {row['reason']}" for row in coords if row is not None and "reason" in row),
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
        throughput, _, throughput_detail = _bench_calibration(runs)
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
    runs = analyze.load_runs(root)
    if stage in STAGE_VARIANTS:    # the variants share the runs directory; the parity run is variant-independent
        runs = [row for row in runs if row["stage"] == "parity" or sweep.in_variant(STAGE_VARIANTS[stage], row)]
    analyze.plot_landscapes(_tiny_runs(runs, root)[0] if stage == "1a" else runs, output)
    rows, failed = gate_rows(stage, root, runs, output)
    lines = [f"# Stage {stage}", "", "| gate | criterion | status |", "|---|---|---|"]
    lines.extend(
        f"| {gate} | {criterion} | **{status}** |" for gate, criterion, status in rows
    )
    if stage == "1b":
        env = root / "check_env.json"
        traces = json.loads(env.read_text()).get("trace", {}) if env.exists() else {}
        if traces:    # reported, not gated
            lines.extend(("", "## Engine trace at release sizes", "",
                          "| arch | seconds | cumulative peak RSS (GiB) | lint findings |", "|---|---:|---:|---:|"))
            lines.extend(f"| {arch} | {item.get('seconds')} | {item.get('cumulative_peak_rss_gib')} | {item.get('lint_findings')} |"
                         for arch, item in sorted(traces.items()))
        benches = [row for row in runs if row.get("bench") is True]
        calibration_status, selected, _ = _bench_calibration(benches)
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


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=("1a", "1b", "2", "3"))
    parser.add_argument("--root", default=None)
    parser.add_argument("--step-pending", action="store_true", help="exit 1 with the reason while gate 2.1's step "
                        "part cannot be read (`advance.sh` refuses to launch then)")
    args = parser.parse_args(argv)
    if args.step_pending:
        sys.exit(f"no launch: {STEP_PENDING}")
    if args.stage is None:
        parser.error("--stage is required")
    root = args.root or Path(__file__).parents[2] / "results" / "release"
    print(collect(args.stage, root))


if __name__ == "__main__":
    main()
