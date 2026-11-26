"""experiments/hdit_jupiter: the registered large-size protocol, the single-run entry point on the CPU sweep's code
path, the stage driver against the schedule, the Slurm glue under a fake Slurm, and the budget table."""
from __future__ import annotations

import dataclasses
import json
import math
import os
import re
import shlex
import shutil
import signal
import stat
import subprocess
import sys
import tarfile
from pathlib import Path

import pytest

import experiments.hdit_transfer as ht
from experiments import hf_transfer as hf
from experiments.hdit_jupiter import budget, data, pin, probe, run, stage
from experiments.hdit_jupiter.config import JUPITER, RunConfig
from experiments.release.pack import commands
from tests.experiment_helpers import (SYNTHETIC, TOY, InlinePool, anchor_noise, landscape_train,  # noqa: F401
                                      synthetic_cifar, toy, toy_engine)

pytestmark = pytest.mark.usefixtures("one_thread")

ROOT = Path(__file__).parents[1]
BUNDLE = ROOT / "experiments" / "hdit_jupiter"
PROTOCOL_MD = BUNDLE / "PROTOCOL.md"
CPU = ht.Protocol()
REGISTERED_FIELDS = {"arm", "condition", "log2_lr", "seed", "steps", "val", "test", "diverged", "seconds", "code"}
PYTHON = "python"


# ---------------------------------------------------------------- protocol and config

def test_the_protocol_differs_from_the_cpu_registration_in_sizes_steps_batch_centre_and_device_only():
    differing = {f.name for f in dataclasses.fields(ht.Protocol) if getattr(JUPITER, f.name) != getattr(CPU, f.name)}
    assert differing == {"steps", "batch", "proxy", "centre", "device", "matmul", "sequential"}
    assert (JUPITER.device, JUPITER.matmul, JUPITER.sequential) == ("cuda", "high", True)
    wo, wm, lo, lm = JUPITER.proxy
    assert (wo, wm, lo, lm) == (256, 512, 4, 4) and JUPITER.steps >= 5000 and JUPITER.batch >= 32   # TP5's minimum
    assert ht.conditions(JUPITER, "w") == [(256, 512, 4, 4), (128, 256, 4, 4), (512, 1024, 4, 4), (1024, 2048, 4, 4)]
    assert ht.conditions(JUPITER, "wm_lo")[-1] == (256, 2048, 16, 4)
    assert ht.conditions(JUPITER, "l")[-1] == (256, 512, 16, 16)
    assert tuple(ht.SWEEPS) == JUPITER.sweeps


def test_a_config_round_trips_and_is_strict(tmp_path):
    point = ht.Point("engine", (128, 256, 4, 4), -21, 2)
    config = RunConfig.of(JUPITER, tmp_path / "out", "/data/cifar", point)
    config.dump(tmp_path / "c.json")
    again = RunConfig.load(tmp_path / "c.json")
    assert again == config and again.point == point and again.run_protocol == JUPITER
    assert again.name == ht.run_path(tmp_path / "out", point).stem == "o128_m256_do4_dm4_engine_k-21_s2"
    values = json.loads((tmp_path / "c.json").read_text())
    for broken, text in (({k: v for k, v in values.items() if k != "seed"}, "missing=\\['seed'\\]"),
                         ({**values, "extra": 1}, "unknown=\\['extra'\\]")):
        (tmp_path / "bad.json").write_text(json.dumps(broken))
        with pytest.raises(ValueError, match=text):
            RunConfig.load(tmp_path / "bad.json")


# ---------------------------------------------------------------- device plumbing and the engine's bases

def test_the_engine_traces_widths_at_the_proxy_and_depths_at_one():
    assert ht.engine_bases(JUPITER) == {"width_outer": 256, "width_mid": 512, "depth_outer": 1, "depth_mid": 1}
    assert ht.engine_bases(CPU) == dict(zip(ht.AXES, CPU.proxy))


@pytest.mark.parametrize("arm", ["sp", "mup", "engine"])
def test_make_arm_builds_the_groups_from_the_parameters_on_the_device(arm, toy, toy_engine):
    p = dataclasses.replace(TOY, device="meta")
    setup = ht.Setup(ht.trace_engine(TOY), toy.factors, toy.branches, toy.rules) if arm == "engine" else None
    net, optimizer = ht.make_arm(p, arm, (64, 128, 1, 1), -18.0, 1, setup)
    parameters = list(net.parameters())
    assert {q.device.type for q in parameters} == {"meta"}
    assert len(optimizer.param_groups) == len(parameters)
    assert all(g["params"][0] is q for g, q in zip(optimizer.param_groups, parameters))
    assert all(b.device.type == "meta" for b in net.buffers())


def test_evaluation_chunks_live_on_the_device_and_training_batches_are_moved_each_step(tmp_path):
    images = ht.load_cifar(synthetic_cifar(tmp_path), 10, 10)
    chunk = ht.eval_chunks(images, "val", hf.VAL_SEED, "meta")[0]
    assert {t.device.type for t in (*chunk[0], chunk[1])} == {"meta"}
    on_cpu = ht.eval_chunks(images, "val", hf.VAL_SEED, "cpu")[0]
    assert all(t.shape == m.shape for t, m in zip((*on_cpu[0], on_cpu[1]), (*chunk[0], chunk[1])))
    (noisy, c_noise), eps = ht.step_batch(images, 1, 0, 4)
    assert {t.device.type for t in (noisy, c_noise, eps)} == {"cpu"}          # drawn on the host, whatever the device


@pytest.mark.slow
def test_the_real_jupiter_protocol_derives_and_its_engine_lr_is_the_base_lr_at_the_proxy(monkeypatch):
    hdit_engine = ht.hdit_engine
    traced = None

    def capture_trace(bases):
        nonlocal traced
        traced, derivation, rules = hdit_engine(bases)
        return traced, derivation, rules

    with monkeypatch.context() as patch:
        patch.setattr(ht, "hdit_engine", capture_trace)
        derived = ht.derive_engine(JUPITER)
    assert "width_outer 256, width_mid 512, depth_outer 1, depth_mid 1" in derived.report.splitlines()[1]
    cpu = dataclasses.replace(JUPITER, device="cpu", matmul="highest")
    setup = ht.Setup(traced, derived.factors, derived.branches, derived.rules)
    net, at_proxy = ht.make_arm(cpu, "engine", JUPITER.proxy, -10.0, 1, setup)
    assert all(g["lr"] == pytest.approx(2.0 ** -10, rel=1e-12) for g in at_proxy.param_groups)    # tuned there
    del net, at_proxy
    _, at_base = ht.make_arm(cpu, "engine", (256, 512, 1, 1), -10.0, 1, setup)
    assert max(g["lr"] for g in at_base.param_groups) > 2.0 ** -10    # the trace's depth 1 is not the proxy's


# ---------------------------------------------------------------- the single-run entry point

@pytest.fixture
def prepared(tmp_path, toy, toy_engine, monkeypatch):
    """A results directory prepared for TOY, a synthetic CIFAR folder, and a `derive_engine` that returns `toy`."""
    derivations = []
    monkeypatch.setattr(ht, "derive_engine", lambda p: derivations.append(p) or toy)
    out = tmp_path / "out"
    stage.prepare(TOY, out, toy)
    return out, synthetic_cifar(tmp_path), derivations


def config_of(out, root, arm, k=-18, seed=1, cond=TOY.proxy):
    return RunConfig.of(TOY, out, root, ht.Point(arm, cond, k, seed))


def test_a_single_run_writes_the_cpu_sweeps_record_through_the_same_train(prepared, toy):
    out, root, derivations = prepared
    for arm in ("sp", "mup", "engine"):
        cond = TOY.proxy if arm == "sp" else (64, 128, 1, 1)
        config = config_of(out, root, arm, cond=cond)
        assert run.execute([config]) == 0
        record = json.loads(ht.run_path(out, config.point).read_text())
        expected = ht.train(TOY, config.point, root, toy.rules, toy.factors, toy.branches)
        assert set(record) == REGISTERED_FIELDS == set(expected)
        assert (record["val"], record["test"], record["diverged"]) == (expected["val"], expected["test"], False)
        assert record["code"] == expected["code"] and record["condition"] == list(cond)
    assert derivations == [TOY] and (out / "engine.txt").read_text() == toy.report     # only the engine run derived
    assert ht.load_runs(out, TOY)[("engine", 64, 128, 1, 1)][(-18, 1)]["steps"] == TOY.steps


def test_main_runs_a_config_file_as_dumped_and_compares_protocols_as_parsed_json(prepared, tmp_path):
    out, root, _ = prepared
    config = config_of(out, root, "sp")
    config.dump(tmp_path / "c.json")
    assert list(json.loads((tmp_path / "c.json").read_text())["protocol"]) == list(json.loads(
        (out / "protocol.json").read_text())) == [f.name for f in dataclasses.fields(ht.Protocol)]
    try:
        assert run.main([str(tmp_path / "c.json"), "--threads", "1"]) == 0
    finally:
        signal.signal(signal.SIGUSR1, signal.SIG_DFL)
    assert ht.run_path(out, config.point).exists()
    other = tmp_path / "other.json"
    dataclasses.replace(config, protocol={**config.protocol, "steps": 3}).dump(other)
    with pytest.raises(ValueError, match="protocol.json differs"):
        run.execute([RunConfig.load(other)])


def test_a_stopped_slot_requeues_and_the_rerun_skips_finished_runs(prepared, monkeypatch):
    out, root, _ = prepared
    configs = [config_of(out, root, "sp", seed=s) for s in (1, 2, 3)]
    finished = []
    real = ht.execute_job
    monkeypatch.setattr(ht, "execute_job", lambda job: finished.append(job[-2]) or real(job))
    assert run.execute(configs, stopped=lambda: len(finished) >= 1) == run.REQUEUE == 3
    assert [ht.run_path(out, c.point).exists() for c in configs] == [True, False, False]
    first = ht.run_path(out, configs[0].point).stat().st_mtime_ns
    assert run.execute(configs) == 0
    assert all(ht.run_path(out, c.point).exists() for c in configs) and finished == [c.point for c in configs]
    assert ht.run_path(out, configs[0].point).stat().st_mtime_ns == first
    assert run.execute(configs, stopped=lambda: True) == 0                  # nothing left: a stop does not requeue
    assert [e["remaining"] for e in stage.read_lines(out / run.STOPS)] == [2]
    assert [e["name"] for e in stage.read_lines(out / run.EXECUTIONS)] == [c.name for c in configs]


def test_every_job_carries_the_pinned_tree_and_the_workers_check_refuses_another(prepared, monkeypatch):
    out, root, _ = prepared
    jobs = []
    real = ht.execute_job
    monkeypatch.setattr(ht, "execute_job", lambda job: jobs.append(job) or real(job))
    run.execute([config_of(out, root, "sp")])
    assert [job[-1] for job in jobs] == [json.loads((out / "pin.json").read_text())["tree"]] == [ht.tree_hash()]
    with pytest.raises(RuntimeError, match="is not the driver's"):
        real((*jobs[0][:-1], "0" * 64))


def test_a_run_refuses_another_engine_tree_other_protocols_and_a_changed_protocol_file(prepared):
    out, root, _ = prepared
    pinned = json.loads((out / "pin.json").read_text())
    (out / "pin.json").write_text(json.dumps({**pinned, "tree": "f" * 40}))
    with pytest.raises(RuntimeError, match="not the pinned tree"):
        run.execute([config_of(out, root, "sp")])
    (out / "pin.json").write_text(json.dumps(pinned))
    other = dataclasses.replace(TOY, steps=3)
    with pytest.raises(ValueError, match="share their results directory, protocol and data"):
        run.execute([config_of(out, root, "sp"), RunConfig.of(other, out, root, ht.Point("sp", TOY.proxy, -18, 1))])
    with pytest.raises(ValueError, match="protocol.json differs"):
        run.execute([RunConfig.of(other, out, root, ht.Point("sp", TOY.proxy, -18, 1))])


# ---------------------------------------------------------------- the stage driver

def fill(out, p, points, train=landscape_train()):
    """Run files of the synthetic landscape (noise-free by default; SP's optimum falls with width) for the points."""
    for point in points:
        ht.write_atomic(ht.run_path(Path(out), point), json.dumps(train(p, point, "unused", {}, {}, {})))


def play(out, p):
    """Rounds against the synthetic landscape until the driver says done; the phases, in order."""
    phases = []
    while (plan := stage.next_round(out, "unused", PYTHON, 8))["state"] == "submit":
        phases.append(plan["phase"])
        fill(out, p, round_points(plan)[0])
        stage.commit(out, str(len(phases)))
    assert plan["state"] == "done"
    return phases


def round_points(plan):
    """The points of a round, read back from its task file's configs."""
    lines = Path(plan["tasks"]).read_text().splitlines()
    paths = [Path(path) for line in lines for path in line.split(" -m experiments.hdit_jupiter.run ")[1].split()]
    return [RunConfig.load(path).point for path in paths], lines


def test_prepare_writes_the_registered_files_once_and_refuses_a_changed_report(tmp_path):
    out = tmp_path / "out"
    stage.prepare(JUPITER, out, SYNTHETIC)
    stage.prepare(JUPITER, out, SYNTHETIC)
    assert json.loads((out / "protocol.json").read_text())["steps"] == 5000
    assert json.loads((out / "pin.json").read_text()) == pin.current()
    assert pin.current()["tree"] == ht.tree_hash() and re.fullmatch("[0-9a-f]{40}", pin.current()["commit"])
    assert ht.read_budget(out) == ht.Budget(None, (1, 2, 3), (1, 2, 3))            # the CPU budget rule is not used
    assert json.loads((out / "timing.json").read_text()) == {"time_scale": 1.0}
    assert ht.read_refused(out) == {}
    with pytest.raises(ValueError, match="engine.txt differs"):
        stage.prepare(JUPITER, out, ht.Derived({}, {}, {}, "another report\n"))
    with pytest.raises(ValueError, match="refused.json differs"):
        stage.prepare(JUPITER, out, SYNTHETIC._replace(refused={ht.target(JUPITER, "wo"): "synthetic refusal"}))
    with pytest.raises(ValueError, match="protocol.json differs"):
        stage.prepare(dataclasses.replace(JUPITER, steps=4000), out, SYNTHETIC)


def test_the_first_round_is_the_proxy_grids_with_a_config_per_run_and_a_task_line_per_slot(tmp_path):
    out = tmp_path / "out"
    stage.prepare(JUPITER, out, SYNTHETIC)
    plan = stage.next_round(out, "/data/cifar", PYTHON, 8)
    runs = ht.load_runs(out, JUPITER)
    expected = ht.proxy_points(runs, JUPITER)
    points, lines = round_points(plan)
    assert plan["state"] == "submit" and plan["elements"] == 1 and len(expected) == 14
    assert sorted(points) == sorted(expected) and len(set(points)) == len(points)
    assert len(lines) == 4 and all(line.startswith(f"{PYTHON} -m experiments.hdit_jupiter.run ") for line in lines)
    for point in points:
        config = RunConfig.load(out / "configs" / f"{ht.run_path(out, point).stem}.json")
        assert config.point == point and config.run_protocol == JUPITER and config.data == "/data/cifar"
    seconds = lambda pt: budget.run_seconds(JUPITER, pt.cond)  # noqa: E731
    slowest = max(sum(map(seconds, slot)) for slot in stage.assign(points, 4, seconds))
    assert plan["time"] == stage.hms(stage.SAFETY * slowest + stage.STARTUP_SECONDS)
    assert (out / "stage" / "pending.json").exists() and not (out / "stage" / "rounds.jsonl").exists()


def test_a_dry_run_writes_nothing_and_a_big_round_spreads_over_nodes_up_to_the_limit(tmp_path):
    out = tmp_path / "out"
    stage.prepare(JUPITER, out, SYNTHETIC)
    plan = stage.next_round(out, "/data", PYTHON, 8, dry_run=True)
    assert plan["state"] == "submit" and not (out / "configs").exists() and not (out / "stage").exists()
    cond = (1024, 2048, 4, 4)
    points = [ht.Point("engine", cond, k, 1) for k in range(-30, -30 + 64)]
    demand = -(-64 * budget.run_seconds(JUPITER, cond) // (stage.GPUS * stage.SLOT_SECONDS))
    assert demand == 4
    for limit, nodes in ((2, 2), (8, 4)):                      # the limit caps the nodes; no more than the work needs
        plan = stage.submit_round(JUPITER, out, "/data", points, "sweeps", PYTHON, limit, dry_run=True)
        assert plan["elements"] == nodes
    slots = stage.assign(points, 16, lambda pt: budget.run_seconds(JUPITER, pt.cond))
    assert sorted(pt for slot in slots for pt in slot) == sorted(points) and len(slots) == 16


def test_the_time_scale_sizes_nodes_and_limits_and_a_single_run_must_fit(tmp_path):
    out = tmp_path / "out"
    cond = (1024, 2048, 4, 4)
    points = [ht.Point("engine", cond, -20, s) for s in (1, 2, 3)]
    plain = stage.submit_round(JUPITER, out, "/data", points, "sweeps", PYTHON, 8, dry_run=True)
    slow = stage.submit_round(JUPITER, out, "/data", points, "sweeps", PYTHON, 8, scale=2.0, dry_run=True)
    expected = stage.SAFETY * budget.run_seconds(JUPITER, cond)
    assert plain["time"] == stage.hms(expected + stage.STARTUP_SECONDS)
    assert slow["time"] == stage.hms(2 * expected + stage.STARTUP_SECONDS)
    huge = stage.submit_round(JUPITER, out, "/data", points, "sweeps", PYTHON, 8, scale=10.0, dry_run=True)
    assert huge["state"] == "failed" and "single run" in huge["reason"]


@pytest.mark.parametrize("refuse_wo", [False, True])
def test_the_batch_wise_schedule_reaches_the_same_runs_as_the_cpu_sweeps_continuous_drive(tmp_path, monkeypatch,
                                                                                         refuse_wo):
    p = dataclasses.replace(CPU, sweeps=("wo", "lm"))
    refused = {cond: "synthetic refusal" for cond in ht.conditions(p, "wo")[1:]} if refuse_wo else {}
    derived = SYNTHETIC._replace(refused=refused)
    out = tmp_path / "rounds"
    stage.prepare(p, out, derived)
    phases = play(out, p)
    assert phases[0] == "proxy" and "sweeps" in phases and phases[-1] == "transfer"
    assert phases == sorted(phases, key=ht.PHASES.index)
    summary = ht.analyze(out)
    assert "load factor n/a" in ht.format_summary(summary)
    assert summary["overall"]["refused"] == (["wo"] if refuse_wo else [])
    runs = ht.load_runs(out, p)
    assert not any(("engine", *cond) in runs for cond in refused)                  # never scheduled
    assert all(("sp", *cond) in runs and ("mup", *cond) in runs for cond in refused)
    reference = tmp_path / "continuous"
    monkeypatch.setattr(ht, "train", landscape_train())
    ht.execute(InlinePool(), p, reference, "unused", derived)
    names = lambda d: sorted(f.name for f in (d / "runs").glob("*.json"))  # noqa: E731
    assert names(out) == names(reference) and len(names(out)) > 100
    val = lambda d, n: json.loads((d / "runs" / n).read_text())["val"]  # noqa: E731
    assert all(val(out, n) == val(reference, n) for n in names(out))


def test_the_transfer_phase_waits_for_the_accepted_seed_count_and_then_runs_n_seeds(tmp_path):
    p = dataclasses.replace(CPU, sweeps=("lm",), sequential=True)
    out = tmp_path / "out"
    stage.prepare(p, out, SYNTHETIC)
    train, phases = anchor_noise(landscape_train()), []
    while (plan := stage.next_round(out, "unused", PYTHON, 8))["state"] == "submit":
        phases.append(plan["phase"])
        fill(out, p, round_points(plan)[0], train)
        stage.commit(out, str(len(phases)))
    assert phases[0] == "proxy" and "looks" in phases and "transfer" not in phases
    d = ht.design(ht.load_runs(out, p), p)
    assert plan["state"] == "failed" and f"n = {d['seeds']} " in plan["reason"] and "ACCEPT_SEEDS" in plan["reason"]
    (out / "ACCEPT_SEEDS").write_text(f"{d['seeds'] + 1}\n")
    assert stage.next_round(out, "unused", PYTHON, 8)["state"] == "failed"         # another count is no acceptance
    (out / "ACCEPT_SEEDS").write_text(f"{d['seeds']}\n")
    plan = stage.next_round(out, "unused", PYTHON, 8)
    seeds = {pt.seed for pt in round_points(plan)[0]}
    assert plan["phase"] == "transfer" and d["seeds"] + 1 in seeds and seeds <= set(range(2, d["seeds"] + 2))


def test_a_run_that_never_produces_a_file_stops_the_driver_after_max_attempts(tmp_path):
    out = tmp_path / "out"
    stage.prepare(JUPITER, out, SYNTHETIC)
    for i in range(stage.MAX_ATTEMPTS):
        assert stage.next_round(out, "/data", PYTHON, 8)["state"] == "submit"
        stage.commit(out, str(i))
    plan = stage.next_round(out, "/data", PYTHON, 8)
    assert plan["state"] == "failed" and f"scheduled {stage.MAX_ATTEMPTS} times" in plan["reason"]
    first = ht.proxy_points(ht.load_runs(out, JUPITER), JUPITER)[0]
    assert ht.run_path(out, first).stem in plan["reason"]
    stage.reset(out)                                                       # after a fix: the history stays
    assert len(stage.log_entries(out)) == stage.MAX_ATTEMPTS + 1 and stage.attempts(out) == {}
    assert stage.next_round(out, "/data", PYTHON, 8)["state"] == "submit"


def test_a_round_enters_the_log_only_when_committed_and_numbers_never_repeat(tmp_path):
    out = tmp_path / "out"
    stage.prepare(JUPITER, out, SYNTHETIC)
    first = stage.next_round(out, "/data", PYTHON, 8)
    again = stage.next_round(out, "/data", PYTHON, 8)                       # the submission failed: nothing was logged
    assert first == again and stage.log_entries(out) == [] and first["tasks"].endswith("hdit-proxy-01.tasks")
    stage.commit(out, "77")
    [entry] = stage.log_entries(out)
    assert entry["job"] == "77" and entry["round"] == 1 and len(entry["runs"]) == 14
    assert not (out / "stage" / "pending.json").exists()
    assert stage.next_round(out, "/data", PYTHON, 8)["tasks"].endswith("hdit-proxy-02.tasks")


def test_the_driver_refuses_a_checkout_other_than_the_pinned_tree(tmp_path):
    out = tmp_path / "out"
    stage.prepare(JUPITER, out, SYNTHETIC)
    pinned = json.loads((out / "pin.json").read_text())
    (out / "pin.json").write_text(json.dumps({**pinned, "tree": "0" * 40}))
    with pytest.raises(RuntimeError, match="not the pinned tree"):
        stage.next_round(out, "/data", PYTHON, 8)


def test_smoke_runs_the_engine_at_the_proxy_and_every_target_at_the_proxys_grid_point():
    points = stage.smoke_points(JUPITER, {})
    assert {pt.arm for pt in points} == {"engine"}
    assert {pt.k for pt in points} == {hf.grid_index(JUPITER.centre)} == {-20}
    targets = (ht.target(JUPITER, sweep) for sweep in ht.SWEEPS)
    assert [pt.cond for pt in points] == list(dict.fromkeys([JUPITER.proxy, *targets]))
    assert len(points) == 10 and (1024, 2048, 4, 4) in [pt.cond for pt in points]
    refused = ht.target(JUPITER, "wo")
    swapped = stage.smoke_points(JUPITER, {refused: "synthetic refusal"})      # the target's other arms still run there
    assert swapped == [pt._replace(arm="sp") if pt.cond == refused else pt for pt in points]


def fake_smoke_dirs(root, peaks=None, parity=None, stops=1, executions=None):
    """A smoke directory tree as the jobs would leave it: probes, parity run files, the requeue slot's logs."""
    for name, p in (("probe", JUPITER), ("parity-gpu", stage.PARITY), ("parity-cpu", stage.PARITY),
                    ("requeue", stage.REQUEUE)):
        (root / name / "runs").mkdir(parents=True)
    (root / "probe" / "refused.json").write_text("[]")
    probe_points = stage.smoke_points(JUPITER, {})
    (root / "probe" / probe.PROBES).write_text("".join(json.dumps({
        "name": ht.run_path(root / "probe", pt).stem, "cond": list(pt.cond), "peak_gib": (peaks or {}).get(i, 30.0),
        "step_seconds": budget.step_seconds(JUPITER, pt.cond) * (2.5 if i == 3 else 1.0)} ) + "\n"
        for i, pt in enumerate(probe_points)))
    for name, delta in (("parity-gpu", parity if parity is not None else 1e-5), ("parity-cpu", 0.0)):
        for pt in stage.parity_points():
            record = {"val": 1.0 + delta, "test": 1.1 + delta}
            ht.run_path(root / name, pt).write_text(json.dumps(record))
    names = [ht.run_path(root / "requeue", pt).stem for pt in stage.requeue_points()]
    for pt in stage.requeue_points():
        ht.run_path(root / "requeue", pt).write_text("{}")
    (root / "requeue" / run.EXECUTIONS).write_text("".join(json.dumps({"name": n}) + "\n" for n in executions or names))
    (root / "requeue" / run.STOPS).write_text("".join(json.dumps({"remaining": 3}) + "\n" for _ in range(stops)))


def test_the_smoke_gates_pass_on_a_clean_tree_and_set_the_time_scale_from_the_slowest_probe(tmp_path):
    fake_smoke_dirs(tmp_path)
    report = stage.smoke_report(tmp_path)
    assert report["pass"] and report["time_scale"] == pytest.approx(2.5)
    assert report["memory"]["max_gib"] == 30.0 and report["requeue"] == {"stops": 1, "executions": 12, "pass": True}
    assert json.loads((tmp_path / "report.json").read_text()) == report


@pytest.mark.parametrize("change, gate", [
    ({"peaks": {2: 81.0}}, "memory"), ({"peaks": {2: None}}, "memory"),
    ({"parity": 2 * stage.PARITY_TOLERANCE}, "parity"), ({"parity": math.nan}, "parity"),
    ({"stops": 0}, "requeue"),                                                  # never signalled: the gate is not met
    ({"executions": ["a"] * 12}, "requeue"),                                    # a finished run was run again
])
def test_each_smoke_gate_fails_on_its_own_violation(tmp_path, change, gate):
    fake_smoke_dirs(tmp_path, **change)
    report = stage.smoke_report(tmp_path)
    assert not report["pass"] and not report[gate]["pass"]
    assert all(report[other]["pass"] for other in ("memory", "parity", "requeue") if other != gate)


def test_the_time_scale_is_at_least_one_and_init_refuses_without_passing_gates(tmp_path, monkeypatch):
    fake_smoke_dirs(tmp_path / "smoke")
    (tmp_path / "smoke" / "probe" / probe.PROBES).write_text("")
    assert stage.smoke_report(tmp_path / "smoke")["time_scale"] == 1.0
    with pytest.raises(RuntimeError, match="smoke gates did not all pass"):
        stage.init(tmp_path / "out", tmp_path / "smoke")
    fake_smoke_dirs(tmp_path / "ok")
    stage.smoke_report(tmp_path / "ok")
    monkeypatch.setattr(ht, "derive_engine", lambda p: SYNTHETIC)
    stage.init(tmp_path / "out", tmp_path / "ok")
    assert json.loads((tmp_path / "out" / "timing.json").read_text()) == {"time_scale": 2.5}
    assert hf.read_protocol(tmp_path / "out", ht.Protocol) == JUPITER


def test_smoke_prepares_probe_parity_and_requeue_directories_and_two_task_files(tmp_path, monkeypatch):
    monkeypatch.setattr(ht, "derive_engine", lambda p: SYNTHETIC)
    plan = stage.smoke(tmp_path, "/data", PYTHON)
    lines = Path(plan["tasks"]).read_text().splitlines()
    assert plan["elements"] == 2 and len(lines) == 6 and plan["requeue_time"] == stage.REQUEUE_LIMIT
    probes, [gpu, cpu] = lines[:4], lines[4:]
    assert all("hdit_jupiter.probe " in line for line in probes)
    assert all("hdit_jupiter.run " in line for line in (gpu, cpu))
    assert sum(line.count(".json") for line in probes) == 10
    gpu_p = RunConfig.load(shlex.split(gpu)[-1]).run_protocol
    cpu_p = RunConfig.load(shlex.split(cpu)[-1]).run_protocol
    assert (gpu_p.device, gpu_p.matmul, gpu_p.steps, gpu_p.proxy) == ("cuda", "highest", 30, CPU.proxy)
    assert cpu_p == dataclasses.replace(gpu_p, device="cpu") and cpu_p.batch == CPU.batch
    assert gpu.count(".json") == 2 and {pt.arm for pt in stage.parity_points()} == {"sp", "engine"}
    [requeue] = Path(plan["requeue_tasks"]).read_text().splitlines()
    assert requeue.count(".json") == 12 and RunConfig.load(shlex.split(requeue)[-1]).run_protocol == stage.REQUEUE
    for name in ("probe", "parity-gpu", "parity-cpu", "requeue"):
        assert pin.check(tmp_path / name) == ht.tree_hash()


def test_the_requeue_gate_is_met_by_a_stopped_slot_and_its_rerun_on_the_cpu(prepared, monkeypatch):
    out, root, _ = prepared
    monkeypatch.setattr(stage, "REQUEUE", TOY)
    monkeypatch.setattr(stage, "REQUEUE_RUNS", 4)
    points = stage.requeue_points()
    configs = [RunConfig.of(TOY, out, root, pt) for pt in points]
    assert run.execute(configs, stopped=lambda: len(list(out.glob("runs/*.json"))) >= 2) == run.REQUEUE
    assert run.execute(configs) == 0
    names = [e["name"] for e in stage.read_lines(out / run.EXECUTIONS)]
    assert sorted(names) == sorted(c.name for c in configs)
    assert [e["remaining"] for e in stage.read_lines(out / run.STOPS)] == [2]


def test_a_probe_measures_a_step_and_logs_it_without_writing_a_run_file(prepared):
    out, root, _ = prepared
    config = config_of(out, root, "sp")
    config.dump(out / "c.json")
    probe.main([str(out / "c.json"), "--threads", "1"])
    [entry] = stage.read_lines(out / probe.PROBES)
    assert entry["name"] == config.name and entry["cond"] == list(TOY.proxy) and entry["step_seconds"] > 0
    assert entry["peak_gib"] is None and not list(out.glob("runs/*.json"))


# ---------------------------------------------------------------- data staging

def synthetic_tarball(folder: Path) -> Path:
    source = folder / "src" / "cifar-10-batches-py"
    source.mkdir(parents=True)
    for name in data.BATCHES:
        (source / name).write_bytes(name.encode())
    tarball = folder / "cifar-10-python.tar.gz"
    with tarfile.open(tarball, "w:gz") as archive:
        archive.add(source, arcname="cifar-10-batches-py")
    return tarball


def test_data_staging_verifies_the_checksum_and_extracts_every_batch(tmp_path):
    tarball = synthetic_tarball(tmp_path)
    out = tmp_path / "staged"
    out.mkdir()
    shutil.copy(tarball, out)
    assert data.fetch(out, tarball.as_uri(), data.md5(tarball)) == out / "cifar-10-batches-py"
    assert sorted(p.name for p in (out / "cifar-10-batches-py").iterdir()) == sorted(data.BATCHES)
    with pytest.raises(ValueError, match="MD5"):
        data.fetch(out, tarball.as_uri(), "0" * 32)
    fresh = tmp_path / "downloaded"
    assert data.fetch(fresh, tarball.as_uri(), data.md5(tarball)).is_dir()          # download branch, a file:// URL


# ---------------------------------------------------------------- Slurm scripts

SCRIPTS = sorted((BUNDLE / "slurm").glob("*.sh"))


def test_the_slurm_scripts_parse_and_name_files_that_exist():
    assert {s.name for s in SCRIPTS} == {"env.sh", "stage_data.sh", "smoke.sh", "stage.sh", "analyze.sh"}
    bash = shutil.which("bash")
    assert bash, "bash is required to check the Slurm scripts"
    for script in SCRIPTS:
        done = subprocess.run([bash, "-n", str(script)], text=True, capture_output=True)
        assert done.returncode == 0, f"{script}: {done.stderr}"
        text = script.read_text()
        for path in re.findall(r"experiments/[\w/.\-]+\.(?:sh|sbatch)", text):
            assert (ROOT / path).is_file(), f"{script.name} names {path}"
        for module in re.findall(r"-m (experiments\.[\w.]+)", text):
            assert (ROOT / (module.replace(".", "/") + ".py")).is_file(), f"{script.name} runs {module}"


@pytest.fixture
def fake_slurm(tmp_path):
    """`module`, `scontrol`, `squeue`, `sbatch` stand-ins on PATH, a virtualenv directory whose python is this
    interpreter, and the environment the scripts need. sbatch logs its arguments and prints a job id, fails always if
    $FAKE_SBATCH_FAIL_ALL is set and on its $FAKE_SBATCH_FAIL_NTH-th call; squeue prints $FAKE_SQUEUE, or fails if
    $FAKE_SQUEUE_FAIL is set."""
    bin_dir, log, calls = tmp_path / "bin", tmp_path / "sbatch.log", tmp_path / "calls"
    bin_dir.mkdir()
    fails = f'[[ -n ${{FAKE_SBATCH_FAIL_ALL:-}} || $(wc -l <{calls}) == "${{FAKE_SBATCH_FAIL_NTH:-0}}" ]] && exit 1'
    sbatch = f'echo "$@" >>{log}\necho x >>{calls}\n{fails}\necho 4242'
    for name, body in {"module": "", "scontrol": "echo node0", "sbatch": sbatch,
                       "squeue": '[[ -n ${FAKE_SQUEUE_FAIL:-} ]] && exit 1\necho "${FAKE_SQUEUE:-}"'}.items():
        script = bin_dir / name
        script.write_text(f"#!/bin/bash\n{body}\n")
        script.chmod(script.stat().st_mode | stat.S_IEXEC)
    venv = tmp_path / "venv"
    (venv / "bin").mkdir(parents=True)
    (venv / "bin" / "python").symlink_to(sys.executable)
    env = {**os.environ, "PATH": f"{bin_dir}:{os.environ['PATH']}", "RELEASE_ROOT": str(tmp_path / "root"),
           "RELEASE_VENV": str(venv), "HDIT_OUT": str(tmp_path / "out"), "ACCOUNT": "acct", "USER": "someone"}
    return env, log


def stage_sh(env, *args, **extra):
    return subprocess.run(["bash", str(BUNDLE / "slurm" / "stage.sh"), *args], cwd=ROOT, env={**env, **extra},
                          text=True, capture_output=True)


def test_stage_sh_submits_the_round_as_an_array_commits_it_and_chains_a_follow_up(fake_slurm):
    env, log = fake_slurm
    out = Path(env["HDIT_OUT"])
    stage.prepare(JUPITER, out, SYNTHETIC)
    dry = stage_sh(env, "--dry-run")
    assert dry.returncode == 0 and "would submit" in dry.stdout and not log.exists(), dry.stderr
    done = stage_sh(env)
    assert done.returncode == 0, done.stderr
    submit, follow = log.read_text().splitlines()
    tasks = out / "stage" / "hdit-proxy-01.tasks"
    assert "--array=0-0 --time=" in submit and "--account=acct" in submit
    assert submit.endswith(f"experiments/release/slurm/pack.sbatch {tasks} 4")
    assert "--dependency=afterany:4242" in follow and "--partition=develbooster" in follow
    assert f"--output={out}/stage/follow-%j.log" in follow and "experiments/hdit_jupiter/slurm/stage.sh" in follow
    assert (out / "stage" / "last_job").read_text() == "4242\n"
    assert [e["job"] for e in stage.log_entries(out)] == ["4242"]
    assert len(tasks.read_text().splitlines()) == 4 and "-m experiments.hdit_jupiter.run " in tasks.read_text()
    assert stage_sh(env, "--bogus").returncode == 2


def test_a_failed_submission_is_not_a_round_and_a_failed_follow_up_is_reported(fake_slurm):
    env, log = fake_slurm
    out = Path(env["HDIT_OUT"])
    stage.prepare(JUPITER, out, SYNTHETIC)
    for _ in range(stage.MAX_ATTEMPTS + 1):                                # more failures than attempts allow
        assert stage_sh(env, FAKE_SBATCH_FAIL_ALL="1").returncode != 0
    assert stage.log_entries(out) == [] and not (out / "stage" / "STOPPED").exists()
    (log.parent / "calls").unlink()
    follow = stage_sh(env, FAKE_SBATCH_FAIL_NTH="2")                    # the array job is call 1, the follow-up call 2
    assert follow.returncode == 1 and "follow-up is not" in follow.stderr
    assert [e["round"] for e in stage.log_entries(out)] == [1]             # the array job is a round all the same


def test_stage_sh_does_not_submit_while_the_last_round_runs_and_stops_if_squeue_fails(fake_slurm):
    env, log = fake_slurm
    out = Path(env["HDIT_OUT"])
    stage.prepare(JUPITER, out, SYNTHETIC)
    assert stage_sh(env).returncode == 0
    log.unlink()
    running = stage_sh(env, FAKE_SQUEUE="17\n4242\n99")
    assert running.returncode == 0 and "still running" in running.stdout and not log.exists()
    broken = stage_sh(env, FAKE_SQUEUE_FAIL="1")
    assert broken.returncode == 1 and "squeue failed" in broken.stderr and not log.exists()
    ended = stage_sh(env, FAKE_SQUEUE="17")
    assert ended.returncode == 0 and "still running" not in ended.stdout and log.exists()


def test_stage_sh_reports_done_when_the_schedule_is_complete(fake_slurm):
    env, log = fake_slurm
    out = Path(env["HDIT_OUT"])
    p = dataclasses.replace(CPU, sweeps=("lm",))
    stage.prepare(p, out, SYNTHETIC)
    play(out, p)
    finished = stage_sh(env)
    assert finished.returncode == 0 and "analyze" in finished.stdout and (out / "stage" / "DONE").exists()
    assert not log.exists()


def test_stage_sh_stops_on_a_run_that_never_produced_a_file_and_reset_continues(fake_slurm):
    env, log = fake_slurm
    out = Path(env["HDIT_OUT"])
    stage.prepare(JUPITER, out, SYNTHETIC)
    for i in range(stage.MAX_ATTEMPTS):
        stage.next_round(out, "/data", PYTHON, 8)
        stage.commit(out, str(i))
    stuck = stage_sh(env)
    assert stuck.returncode == 1 and (out / "stage" / "STOPPED").exists() and not log.exists()
    again = stage_sh(env)
    assert again.returncode == 1 and f"scheduled {stage.MAX_ATTEMPTS} times" in again.stderr
    resumed = stage_sh(env, "--reset")
    assert resumed.returncode == 0, resumed.stderr
    assert log.exists() and not (out / "stage" / "STOPPED").exists() and len(stage.log_entries(out)) == 5


def test_the_task_lines_survive_pack_sbatchs_shell_with_spaces_in_every_path(tmp_path):
    """pack.sbatch runs `bash -c "exec $command"` on a task-file line: a python path and config paths with spaces
    must arrive as single arguments."""
    stub = tmp_path / "my venv" / "bin" / "python"
    stub.parent.mkdir(parents=True)
    seen = tmp_path / "argv.json"
    stub.write_text(f"#!{sys.executable}\nimport json, sys\nopen({str(seen)!r}, 'w').write(json.dumps(sys.argv[1:]))\n")
    stub.chmod(0o755)
    out = tmp_path / "out dir"
    points = [ht.Point("sp", TOY.proxy, k, 1) for k in (-19, -18)]
    [line] = stage.task_lines(TOY, out, "/data dir/cifar", [points], shlex.quote(str(stub)))
    tasks = tmp_path / "round.tasks"
    tasks.write_text(f"# header\n{line}\n")
    [(_, command)] = commands(tasks, 0, 4)
    subprocess.run(["bash", "-c", f"exec {command}"], check=True)
    argv = json.loads(seen.read_text())
    assert argv[:2] == ["-m", "experiments.hdit_jupiter.run"]
    assert [RunConfig.load(path).point for path in argv[2:]] == points
    assert all(" " in path for path in argv[2:]) and RunConfig.load(argv[2]).data == "/data dir/cifar"


# ---------------------------------------------------------------- the budget

def test_the_budget_table_in_protocol_md_is_the_functions_output():
    assert budget.format_table(budget.table()) in PROTOCOL_MD.read_text()


def test_the_budget_formula_on_a_hand_computed_condition():
    cond = (256, 512, 4, 4)
    outer = 2 * 256 * 13 * 256 ** 2 + 4 * 256 * 256 * 256                      # one layer of 256 tokens at width 256
    mid = 2 * 64 * 13 * 512 ** 2 + 4 * 64 * 64 * 512                           # one layer of 64 tokens at width 512
    forward = 2 * 4 * outer + 4 * mid + 2 * 2 * 256 * 12 * 256 + 2 * 2 * 64 * 4 * 256 * 512
    assert budget.forward_flops(cond) == forward
    activations = 4 * 35 * 128 * (2 * 4 * 256 * 256 + 4 * 64 * 512)
    parameters = 16 * (2 * 4 * 13 * 256 ** 2 + 4 * 13 * 512 ** 2 + 8 * 256 * 512)
    assert budget.memory_gib(JUPITER, cond) == pytest.approx((activations + parameters) / 2 ** 30)
    step = 3 * 128 * forward / (494e12 * 0.15) + 0.002 * 12
    assert budget.step_seconds(JUPITER, cond) == pytest.approx(step)
    assert budget.run_seconds(JUPITER, cond) == pytest.approx(5000 * step + 20)
    rows = {r["stage"]: r for r in budget.table()}
    assert rows["proxy"]["typical"] == pytest.approx(2 * 14 * budget.run_seconds(JUPITER, cond) / 3600)
    wo = [(128, 512, 4, 4), (512, 512, 4, 4), (1024, 512, 4, 4)]
    seconds = [budget.run_seconds(JUPITER, c) for c in wo]
    typical = 3 * (14 * sum(seconds) + 2 * seconds[-1]) / 3600
    assert rows["wo"]["typical"] == pytest.approx(typical)
    assert rows["wo"]["worst"] > rows["wo"]["typical"]


def test_the_sweeps_conditions_other_than_the_proxy_are_disjoint_so_the_rows_add_up():
    conds = [c for sweep in ht.SWEEPS for c in ht.conditions(JUPITER, sweep)[1:]]
    assert len(conds) == len(set(conds)) and JUPITER.proxy not in conds
