import hashlib
import json
import math
import os
import re
import shlex
import shutil
import signal
import sys
import threading
import time
import tarfile
from pathlib import Path
import pytest

from experiments import p06_jupiter as p06


@pytest.fixture(autouse=True)
def release_env(monkeypatch):
    monkeypatch.setenv("RELEASE_VENV", "/scratch/my venv")
    monkeypatch.delenv("RELEASE_CONTAINER", raising=False)


def test_task_lists_are_deterministic_and_unique(tmp_path):
    first, second = tmp_path / "first", tmp_path / "second"
    p06.write_tasks(first, p06.EXPERIMENTS)
    p06.write_tasks(second, p06.EXPERIMENTS)
    for name in p06.EXPERIMENTS:
        a = (first / f"p06_{name}.txt").read_text().splitlines()
        b = (second / f"p06_{name}.txt").read_text().splitlines()
        assert a == b
        assert len(a) == len(set(a)) == len(p06.MATRIX[name])
        assert a[0] == f"'/scratch/my venv/bin/python' -m experiments.p06_jupiter run {name} 0000"

    for name in ("hyperp", "rank"):
        for task in p06.MATRIX[name]:
            axis = task.args[task.args.index("--axis") + 1]
            assert ("--width" in task.args) == (axis == "depth")
            assert ("--depth" in task.args) == (axis == "width")


def _child(code, effect=None):
    """A subprocess.Popen stand-in that runs ``effect(command)`` and exits with ``code``."""
    def popen(command):
        if effect:
            effect(command)
        return type("Child", (), {"wait": lambda self: code, "terminate": lambda self: None})()
    return popen


def test_run_uses_own_shard_and_done_is_an_idempotence_marker(tmp_path, monkeypatch):
    monkeypatch.setenv("RELEASE_ROOT", str(tmp_path))
    calls = []
    def run(command):
        calls.append(command)
        from experiments.lora_gap import resolve
        from experiments.xarch_common import DEVICE, TASKS
        rows = [{"variant": spec["name"], "spec": {k: v for k, v in spec.items() if k != "name"},
                 "task": "lora", "method": spec["method"], "lr": spec.get("lr"), "width": 256,
                 "depth": 4, "seed": 0, "steps": 1000, "batch_size": TASKS["lora"].batch_size,
                 "device": DEVICE}
                for spec in resolve("baselines_wide")]
        (tmp_path / "p06/lora/0000.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
    monkeypatch.setattr(p06.subprocess, "Popen", _child(0, run))
    assert p06.run_task("lora", "0000") == 0
    assert calls[0][-2:] == ["--out", str(tmp_path / "p06/lora/0000.jsonl")]
    assert (tmp_path / "p06/lora/0000.done").is_file()
    assert p06.run_task("lora", "0000") == 0
    assert len(calls) == 1


def test_successful_empty_shard_is_not_marked_done(tmp_path, monkeypatch):
    monkeypatch.setenv("RELEASE_ROOT", str(tmp_path))
    def run(command):
        (tmp_path / "p06/lora/0000.jsonl").write_text("")
    monkeypatch.setattr(p06.subprocess, "Popen", _child(0, run))
    with pytest.raises(ValueError, match="shard is empty"):
        p06.run_task("lora", "0000")
    assert not (tmp_path / "p06/lora/0000.done").exists()


def test_shard_validation_rejects_missing_lr_and_variant_cells():
    frontier = p06.MATRIX["frontier"][0]
    lrs = [float(value) for value in p06._arg(frontier, "--lrs").split(",")]
    rows = [{"model": "deepseek_v4", "arm": "engine", "axis": "width", "value": 64,
             "seed": 0, "steps": 600, "log2_lr": lr} for lr in lrs[:-1]]
    with pytest.raises(ValueError, match="does not match task"):
        p06._validate_shard("frontier", frontier, rows)

    lora = p06.MATRIX["lora"][0]
    with pytest.raises(ValueError, match="does not match task"):
        p06._validate_shard("lora", lora,
                            [{"variant": "sp_lr-9.5", "width": 256, "seed": 0, "steps": 1000}])


def test_shard_validation_rejects_wrong_rank_and_mhc_configuration():
    from experiments.models.frontier import REPLICAS
    from experiments.sphere_step_rank import default_log_steps
    rank = p06.MATRIX["rank"][0]
    axis = p06._arg(rank, "--axis")
    value = int(p06._arg(rank, "--values"))
    fixed_axis = "depth" if axis == "width" else "width"
    row = {"task": p06._arg(rank, "--task"), "method": p06._arg(rank, "--methods"),
           axis: value, fixed_axis: int(p06._arg(rank, f"--{fixed_axis}")), "seed": 0,
           "steps": 2000, "lr": 999.0, "batch_size": 64,
           "log_steps": default_log_steps(2000)}
    with pytest.raises(ValueError, match="does not match task"):
        p06._validate_shard("rank", rank, [row])

    mhc = p06.MATRIX["mhc"][0]
    model = p06._arg(mhc, "--models")
    row = {"model": model, "arm": p06._arg(mhc, "--arms"), "depth": 1, "seed": 0,
           "steps": 600, "width": 999, "experts": 4, "batch": 8,
           "sequence_length": REPLICAS[model].seq, "log2_lr": -6, "null_draws": 1000}
    with pytest.raises(ValueError, match="does not match task"):
        p06._validate_shard("mhc", mhc, [row])


def test_shard_validation_rejects_wrong_lora_default():
    from experiments.lora_gap import resolve
    from experiments.xarch_common import DEVICE, TASKS
    task = p06.MATRIX["lora"][0]
    rows = []
    for spec in resolve(p06._arg(task, "--variants")):
        rows.append({"variant": spec["name"], "spec": {k: v for k, v in spec.items() if k != "name"},
                     "task": "lora", "method": spec["method"], "lr": spec.get("lr"), "width": 256,
                     "depth": 4, "seed": 0, "steps": 1000, "batch_size": TASKS["lora"].batch_size,
                     "device": DEVICE})
    rows[0]["batch_size"] = 999
    with pytest.raises(ValueError, match="does not match task"):
        p06._validate_shard("lora", task, rows)


def test_shard_validation_rejects_wrong_frontier_default():
    from experiments.frontier_transfer import DEFAULT_BATCH
    from experiments.models.frontier import REPLICAS
    task = p06.MATRIX["frontier"][0]
    rep = REPLICAS[p06._arg(task, "--model")]
    rows = _frontier_shard(task)
    assert p06._validate_shard("frontier", task, rows)
    rows[0]["batch"] = 999
    with pytest.raises(ValueError, match="does not match task"):
        p06._validate_shard("frontier", task, rows)


def _frontier_shard(task):
    from experiments.frontier_transfer import DEFAULT_BATCH, SIZE_AXES
    from experiments.models.frontier import REPLICAS
    rep = REPLICAS[p06._arg(task, "--model")]
    axis = p06._arg(task, "--axis")
    sizes = {**rep.defaults, axis: int(p06._arg(task, "--values"))}
    reference = {**{a: rep.defaults[a] for a in SIZE_AXES}, axis: int(p06._arg(task, "--reference"))}
    return [{"model": p06._arg(task, "--model"), "arm": p06._arg(task, "--arm"), "axis": axis,
             "value": int(p06._arg(task, "--values")), **sizes, "seed": int(p06._arg(task, "--seeds")),
             "steps": int(p06._arg(task, "--steps")), "log2_lr": float(lr), "batch": DEFAULT_BATCH,
             "reference": reference}
            for lr in p06._arg(task, "--lrs").split(",")]


def test_every_shard_of_a_sweep_names_the_sweep_tuning_build_and_validation_holds_it():
    """One --values entry per shard: the reference is the sweep's first size, never the shard's own."""
    for name in ("frontier", "hyperp"):
        sweeps = {}
        for task in p06.MATRIX[name]:
            identity = list(task.args)
            for flag in ("--values", "--seeds", "--reference"):
                del identity[identity.index(flag):identity.index(flag) + 2]
            sweeps.setdefault(tuple(identity), []).append(task)
        for tasks in sweeps.values():
            values = [int(p06._arg(task, "--values")) for task in tasks]
            assert {int(p06._arg(task, "--reference")) for task in tasks} == {values[0]}
            assert len(set(values)) > 1
    task = next(task for task in p06.MATRIX["frontier"] if p06._arg(task, "--values") != p06._arg(task, "--reference"))
    rows = _frontier_shard(task)
    assert p06._validate_shard("frontier", task, rows)
    for row in rows:
        row["reference"] = {**row["reference"], p06._arg(task, "--axis"): row["value"]}
    with pytest.raises(ValueError, match="does not match task"):
        p06._validate_shard("frontier", task, rows)


def test_shard_validation_rejects_off_grid_hyperp_extension():
    from experiments.xarch_common import TASKS
    from experiments.xarch_transfer import OFFSETS
    task = p06.MATRIX["hyperp"][0]
    task_name = p06._arg(task, "--task")
    method = p06._arg(task, "--methods")
    axis = p06._arg(task, "--axis")
    fixed_axis = "depth" if axis == "width" else "width"
    spacing = float(p06._arg(task, "--spacing"))
    centre = TASKS[task_name].centre[method]
    exponents = [centre + offset * spacing for offset in OFFSETS] + [centre + 99.25]
    rows = [{"task": task_name, "method": method, axis: int(p06._arg(task, "--values")),
             fixed_axis: int(p06._arg(task, f"--{fixed_axis}")), "seed": 0, "steps": 2000,
             "lr": 2.0 ** exponent, "batch_size": TASKS[task_name].batch_size, "wd": 0.0,
             "reference": _hyperp_reference(task)} for exponent in exponents]
    assert p06._validate_shard("hyperp", task, rows[:-1])
    with pytest.raises(ValueError, match="does not match task"):
        p06._validate_shard("hyperp", task, rows)


def _hyperp_reference(task):
    tuned, axis = int(p06._arg(task, "--reference")), p06._arg(task, "--axis")
    fixed = int(p06._arg(task, "--depth" if axis == "width" else "--width"))
    return [tuned, fixed] if axis == "width" else [fixed, tuned]


@pytest.mark.parametrize("field,bad", (("batch_size", 999), ("wd", 123), ("reference", [128, 4])))
def test_shard_validation_rejects_wrong_hyperp_defaults(field, bad):
    from experiments.xarch_common import TASKS
    from experiments.xarch_transfer import OFFSETS
    task = p06.MATRIX["hyperp"][0]
    task_name, method, axis = (p06._arg(task, flag) for flag in ("--task", "--methods", "--axis"))
    fixed_axis = "depth" if axis == "width" else "width"
    spacing = float(p06._arg(task, "--spacing"))
    centre = TASKS[task_name].centre[method]
    rows = [{"task": task_name, "method": method, axis: int(p06._arg(task, "--values")),
             fixed_axis: int(p06._arg(task, f"--{fixed_axis}")), "seed": 0, "steps": 2000,
             "lr": 2 ** (centre + offset * spacing), "batch_size": TASKS[task_name].batch_size, "wd": 0.0,
             "reference": _hyperp_reference(task)}
            for offset in OFFSETS]
    assert p06._validate_shard("hyperp", task, rows)
    rows[0][field] = bad
    with pytest.raises(ValueError, match="does not match task"):
        p06._validate_shard("hyperp", task, rows)


def test_collect_revalidates_done_shards(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("RELEASE_ROOT", str(tmp_path))
    folder = tmp_path / "p06/lora"
    folder.mkdir(parents=True)
    (folder / "0000.jsonl").write_text("")
    (folder / "0000.done").touch()
    monkeypatch.setattr(p06, "MATRIX", {**p06.MATRIX, "lora": p06.MATRIX["lora"][:1]})
    monkeypatch.setattr(p06, "_write_summary", lambda *args: None)
    p06.collect(("lora",))
    assert "lora: missing=- failed=0000" in capsys.readouterr().out


def test_run_propagates_failure_without_done(tmp_path, monkeypatch):
    monkeypatch.setenv("RELEASE_ROOT", str(tmp_path))
    monkeypatch.setattr(p06.subprocess, "Popen", _child(7))
    assert p06.run_task("rank", "0000") == 7
    assert not (tmp_path / "p06/rank/0000.done").exists()


def test_run_task_forwards_sigusr1_to_the_child_and_exits_with_the_requeue_code(tmp_path, monkeypatch):
    """pack.sbatch sends SIGUSR1 ahead of the time limit; a real child that appends a cell then sleeps must be stopped."""
    monkeypatch.setenv("RELEASE_ROOT", str(tmp_path))
    marker = tmp_path / "started"
    script = ("import pathlib, sys, time\n"
              "out = pathlib.Path(sys.argv[sys.argv.index('--out') + 1])\n"
              "out.write_text('{\"cell\": 1}\\n')\n"
              f"pathlib.Path({str(marker)!r}).touch()\n"
              "time.sleep(60)\n")
    real_popen = p06.subprocess.Popen
    children = []

    def popen(command):
        child = real_popen([sys.executable, "-c", script, *command[-2:]])
        children.append(child)
        return child
    monkeypatch.setattr(p06.subprocess, "Popen", popen)

    def signal_when_started():
        while not marker.exists():
            time.sleep(0.05)
        os.kill(os.getpid(), signal.SIGUSR1)
    threading.Thread(target=signal_when_started, daemon=True).start()
    before = signal.getsignal(signal.SIGUSR1)
    started = time.monotonic()
    assert p06.run_task("rank", "0000") == p06.REQUEUE_CODE == 3
    assert time.monotonic() - started < 30
    assert children[0].poll() is not None
    assert (tmp_path / "p06/rank/0000.jsonl").read_text() == '{"cell": 1}\n'    # the partial shard stays for the resume
    assert not (tmp_path / "p06/rank/0000.done").exists()
    assert signal.getsignal(signal.SIGUSR1) == before


def test_collect_merges_completed_shards_and_records_missing(tmp_path, monkeypatch):
    monkeypatch.setenv("RELEASE_ROOT", str(tmp_path))
    folder = tmp_path / "p06/lora"
    folder.mkdir(parents=True)
    record = _lora_rows()[0]
    record["variant"] = "hyperp_lr-3.5"
    record.update(task="lora", method="hyperp", spec={"method": "hyperp", "lr": -3.5}, lr=-3.5)
    from experiments.xarch_common import TASKS
    record["batch_size"] = TASKS["lora"].batch_size
    record["device"] = __import__("experiments.xarch_common", fromlist=["DEVICE"]).DEVICE
    record["depth"] = 4
    record["steps"] = 1000
    (folder / "0000.jsonl").write_text(json.dumps(record) + "\n")
    (folder / "0000.done").touch()
    task = p06._task("lora_gap", "--width", 256, "--depth", 4, "--steps", 1000,
                     "--variants", "hyperp_lr-3.5", "--seeds", 0)
    monkeypatch.setattr(p06, "MATRIX", {**p06.MATRIX, "lora": (task, p06.MATRIX["lora"][1])})
    monkeypatch.setattr(p06.subprocess, "run", lambda *args, **kwargs: type("R", (), {"returncode": 0})())
    p06.collect(("lora",))
    assert json.loads((tmp_path / "p06/summary/lora.jsonl").read_text()) == record
    assert "L1 INCOMPLETE missing 0001" in (tmp_path / "p06/summary/criteria.txt").read_text()


def _lora_rows(growth=2):
    rows = []
    for width in (256, 512, 1024):
        for seed in (0, 1):
            for k, val in ((1, 2), (2, 1), (4, 2)):
                for lr, penalty in ((.05, 1), (.1, 0), (.2, 1)):
                    rows.append({"width": width, "method": "hyperp", "spec": {"init_A": k}, "lr": lr,
                                 "seed": seed, "val_loss": val + penalty, "test_loss": val + penalty,
                                 "diag": {"A_growth": {"all": 1}}})
            for method, val in (("mup", 1), ("sp", 1.5)):
                for lr, penalty in ((.05, 1), (.1, 0), (.2, 1)):
                    rows.append({"width": width, "method": method, "spec": {}, "lr": lr, "seed": seed,
                                 "val_loss": val + penalty, "test_loss": val + penalty,
                                 "diag": {"A_growth": {"all": growth}}})
    return rows


def test_lora_criteria_use_real_losses_and_growth():
    passed = p06._lora(_lora_rows())
    assert any(line.startswith("L1 PASS") and "log2_k=1.000" in line for line in passed)
    failed = p06._lora(_lora_rows(16))
    assert any(line.startswith("L1 FAIL") and "log2_g=4.000" in line for line in failed)


@pytest.mark.parametrize("losses", ((1, 2, 3), (1, 1, 1), (1, 4, 9)))
def test_lora_radius_flags_make_l2_incomplete(losses):
    rows = _lora_rows()
    for row in rows:
        if row["method"] == "hyperp":
            row["val_loss"] = losses[(1, 2, 4).index(row["spec"]["init_A"])]
    assert any(line.startswith("L2 INCOMPLETE") and "flags=" in line for line in p06._lora(rows))


@pytest.mark.parametrize("losses, expected_flag", (((1, 1.2, 2), "edge"),
                                                    ((1, 2, 1), "flat"),
                                                    ((1, 4, 9), "extrapolated")))
def test_lora_unbracketed_radius_makes_l3_incomplete(losses, expected_flag):
    rows = _lora_rows()
    for row in rows:
        if row["method"] == "hyperp":
            row["val_loss"] = losses[(1, 2, 4).index(row["spec"]["init_A"])]
    output = p06._lora(rows)
    for width in (256, 512, 1024):
        line = next(line for line in output if line.startswith(f"L3 INCOMPLETE width={width} "))
        assert f"radius:{expected_flag}" in line


def test_lora_endpoint_radius_lr_makes_l3_incomplete():
    rows = _lora_rows()
    for row in rows:
        if row["method"] == "hyperp" and row["spec"]["init_A"] == 2:
            row["val_loss"] = {.05: 1, .1: 1.2, .2: 2}[row["lr"]]
    output = p06._lora(rows)
    for width in (256, 512, 1024):
        line = next(line for line in output if line.startswith(f"L3 INCOMPLETE width={width} "))
        assert "radius:-,radius_lr:edge" in line


def _set_radius_lr_losses(rows, radius, losses):
    for row in rows:
        if row["method"] == "hyperp" and row["spec"]["init_A"] == radius:
            row["val_loss"] = losses[(.05, .1, .2).index(row["lr"])]


def test_lora_nested_lr_flag_makes_l1_incomplete():
    rows = _lora_rows()
    _set_radius_lr_losses(rows, 2, (1, 4, 9))
    output = p06._lora(rows)
    for width in (256, 512, 1024):
        line = next(line for line in output if line.startswith(f"L1 INCOMPLETE width={width} "))
        assert "2.0: 'extrapolated'" in line


def test_lora_nested_lr_flag_makes_l2_incomplete():
    rows = _lora_rows()
    _set_radius_lr_losses(rows, 2, (1, 4, 9))
    line = next(line for line in p06._lora(rows) if line.startswith("L2 INCOMPLETE "))
    for width in (256, 512, 1024):
        assert f"{width}: {{1.0: '-', 2.0: 'extrapolated', 4.0: '-'}}" in line


def test_lora_noncontributing_nested_lr_flag_is_reported_but_does_not_gate():
    rows = _lora_rows()
    for row in list(rows):
        if row["method"] == "hyperp" and row["spec"]["init_A"] == 1:
            for radius, base in ((.5, 9), (8, 9)):
                rows.append({**row, "spec": {"init_A": radius}, "val_loss": base + row["val_loss"]})
    _set_radius_lr_losses(rows, .5, (9, 12, 17))
    output = p06._lora(rows)
    for width in (256, 512, 1024):
        line = next(line for line in output if line.startswith(f"L1 PASS width={width} "))
        assert "0.5: 'extrapolated'" in line
    l2 = next(line for line in output if line.startswith("L2 PASS "))
    for width in (256, 512, 1024):
        assert f"{width}: {{0.5: 'extrapolated'" in l2


# Synthetic quadratic loss landscapes whose optimum drifts by `slope` per doubling: inputs of the criteria's analyzer,
# not lr rules of the engine. The pinned means below are regression pins of its per-seed fit on them.
def _transfer_rows(method, slope):
    rows = []
    for size in (64, 128):
        centre = -4 + slope * (0 if size == 64 else 1)
        for seed in range(5):
            for exponent in (-5, -4, -3, -2):
                rows.append({"task": "vit", "axis": "width", "method": method, "steps": 2000,
                             "width": size, "seed": seed, "lr": 2 ** exponent, "reference": [64, 4],
                             "val_loss": 1 + (exponent - centre) ** 2, "test_loss": 1})
    return rows


def test_hyperp_criteria_use_per_seed_fits():
    passed = p06._hyper(_transfer_rows("hyperp", -.2) + _transfer_rows("hyperp_spectral", 0)
                        + _transfer_rows("mup", 0))
    assert any(line.startswith("H1 PASS") and "mean=-0.274" in line for line in passed)
    failed = p06._hyper(_transfer_rows("hyperp", .2))
    assert any(line.startswith("H1 INCONCLUSIVE") and "mean=0.193" in line for line in failed)


@pytest.mark.parametrize("surviving", (1, 4))
def test_hyperp_criteria_require_every_registered_seed(surviving):
    rows = _transfer_rows("hyperp", -.2)
    rows = [row for row in rows if row["seed"] < surviving]
    # Put the omitted seeds at a grid edge, so their fits are explicitly unbracketed.
    for seed in range(surviving, 5):
        for size in (64, 128):
            for exponent in (-5, -4, -3, -2):
                rows.append({"task": "vit", "axis": "width", "method": "hyperp", "steps": 2000,
                             "width": size, "seed": seed, "lr": 2 ** exponent, "reference": [64, 4],
                             "val_loss": exponent + 10, "test_loss": 1})
    result = p06._hyper(rows)
    assert result == [f"H1 INCOMPLETE vit/width missing seeds {list(range(surviving, 5))}"]


def test_collect_annotates_and_separates_real_xarch_records(tmp_path, monkeypatch):
    monkeypatch.setenv("RELEASE_ROOT", str(tmp_path))
    folder = tmp_path / "p06/hyperp"
    folder.mkdir(parents=True)
    tasks = []
    cases = (("vit", "width", (64, 128), 4, -.2),
             ("resnet", "depth", (2, 4), 64, .2))
    index = 0
    for task_name, axis, values, fixed, slope in cases:
        for source_value, value in zip((64, 128), values):
            fixed_arg = "--depth" if axis == "width" else "--width"
            tasks.append(p06._task("xarch_transfer", "--task", task_name, "--axis", axis,
                                   "--values", value, fixed_arg, fixed, "--steps", 2000,
                                   "--seeds", 0, "--methods", "hyperp"))
            raw = [row for row in _transfer_rows("hyperp", slope) if row["width"] == source_value]
            for row in raw:
                row.pop("task")
                row.pop("axis")
                if axis == "depth":
                    row["depth"] = value
            shard = folder / f"{p06.task_id(index)}.jsonl"
            shard.write_text("".join(json.dumps(row) + "\n" for row in raw))
            shard.with_suffix(".done").touch()
            index += 1
    monkeypatch.setattr(p06, "MATRIX", {**p06.MATRIX, "hyperp": tuple(tasks)})
    monkeypatch.setattr(p06, "_validate_shard", lambda name, task, rows: True)
    monkeypatch.setattr(p06.subprocess, "run",
                        lambda *args, **kwargs: type("R", (), {"returncode": 0})())

    p06.collect(("hyperp",))

    summary = tmp_path / "p06/summary"
    vit = [json.loads(line) for line in (summary / "hyperp_vit_width_2000.jsonl").read_text().splitlines()]
    resnet = [json.loads(line) for line in (summary / "hyperp_resnet_depth_2000.jsonl").read_text().splitlines()]
    assert {(row["task"], row["axis"], row["steps"], row["depth"]) for row in vit} == {
        ("vit", "width", 2000, 4)}
    assert {(row["task"], row["axis"], row["steps"], row["width"]) for row in resnet} == {
        ("resnet", "depth", 2000, 64)}
    criteria = (summary / "criteria.txt").read_text()
    assert "H1 PASS vit/width" in criteria
    assert "H1 INCONCLUSIVE resnet/depth" in criteria
    assert not (summary / "hyperp.jsonl").exists()


def _frontier_rows(engine_slope):
    rows = []
    for axis in ("width", "depth"):
        for arm in ("engine", "published"):
            slope = engine_slope if arm == "engine" else -1
            for value in (1, 2):
                centre = -4 + slope * math.log2(value)
                for seed in range(5):
                    for exponent in (-6, -5, -4, -3, -2):
                        loss = 1 + .01 * (exponent - centre) ** 2
                        rows.append({"axis": axis, "steps": 600, "arm": arm, "value": value,
                                     "seed": seed, "log2_lr": exponent, "val": loss, "test": loss,
                                     "reference": {axis: 1}})
    return rows


def test_frontier_criteria_use_fits_and_regret():
    assert any(line.startswith("F1 PASS") and abs(float(line.split("engine_drift=")[1].split()[0])) < 1e-9
               for line in p06._frontier(_frontier_rows(0)))
    assert any(line.startswith("F1 FAIL") and "engine_drift=1.000" in line
               for line in p06._frontier(_frontier_rows(1)))


def test_frontier_criteria_regret_from_the_recorded_tuning_build_and_refuse_mixed_builds():
    rows = _frontier_rows(0)
    for row in rows:
        if row["value"] == 2:
            row["val"] = row["test"] = 1 + .01 * (row["log2_lr"] + 5) ** 2    # optimum at -5 there, -4 at 1
    regrets_at = {}
    for tuned in (1, 2):
        for row in rows:
            row["reference"] = {row["axis"]: tuned}
        line = next(line for line in p06._frontier(rows) if line.startswith("F1 "))
        regrets_at[tuned] = json.loads(re.search(r"regrets=(\[[^]]*\])", line).group(1))
    assert regrets_at[1] == pytest.approx([0, .01]) and regrets_at[2] == pytest.approx([.01, 0])
    rows[0]["reference"] = {"width": 1}
    with pytest.raises(ValueError, match="different builds"):
        p06._frontier(rows)
    hyper = _transfer_rows("hyperp", -.2)
    hyper[0]["reference"] = [128, 4]
    with pytest.raises(ValueError, match="different builds"):
        p06._hyper(hyper)


def test_frontier_criteria_require_all_registered_seeds():
    result = p06._frontier([row for row in _frontier_rows(0) if row["seed"] != 4])
    assert all(line.startswith(("F1 INCOMPLETE", "F2 INCOMPLETE")) and "missing seeds [4]" in line
               for line in result)


def test_frontier_reports_published_flags_without_gating_engine_verdict():
    rows = _frontier_rows(0)
    baseline = {line.split()[0]: line.split()[1] for line in p06._frontier(rows)}
    for row in rows:
        if row["arm"] == "published":
            row["val"] = 2.0 ** -row["log2_lr"]
    result = p06._frontier(rows)
    for claim in ("F1", "F2"):
        line = next(line for line in result if line.startswith(f"{claim} "))
        assert line.split()[1] == baseline[claim] == "PASS"
        assert "published_drift=n/a" in line
        assert "published_flags={1: 'extrapolated', 2: 'extrapolated'}" in line


def _rank_rows(gap_slope):
    rows = []
    for value in (64, 128):
        for seed in range(5):
            gap = gap_slope * math.log2(value / 64)
            rows.append({"task": "vit", "axis": "width", "method": "hyperp", "value": value,
                         "seed": seed, "steps": 2000, "depth": 4,
                         "measurements": [{"parameter": "w", "step": 100,
                         "fan_in_grows": True, "fan_out_grows": True, "fan_in": value,
                         "fan_out": value, "r_eff": value / 2 ** gap, "rho": 2.0}]})
    return rows


def test_rank_criterion_uses_measurement_window():
    hyper = [{**row, "depth": 4} for row in _transfer_rows("hyperp", -.2)]
    assert p06._rank(_rank_rows(.4), hyper)[0].startswith("H2 PASS")
    assert p06._rank(_rank_rows(2), hyper)[0].startswith("H2 FAIL")


def test_rank_criterion_separates_horizons_and_requires_paired_registered_seeds():
    rank = _rank_rows(.4)
    conflicting = [{**row, "steps": 600,
                    "measurements": [{**row["measurements"][0], "r_eff": row["value"] / 4}]}
                   for row in rank]
    hyper = [{**row, "depth": 4} for row in _transfer_rows("hyperp", -.2)]
    assert p06._rank(rank + conflicting, hyper)[0].startswith("H2 PASS vit/width steps=2000")

    rank = [row for row in rank if row["seed"] != 0]
    # A different transfer seed is unbracketed, proving independently complete subsets cannot be pooled.
    for row in hyper:
        if row["seed"] == 1:
            row["val_loss"] = math.log2(row["lr"]) + 10
    result = p06._rank(rank, hyper)
    assert result[0].startswith("H2 INCOMPLETE vit/width steps=2000")
    assert "missing seeds [0]" in result[0]
    assert "missing seeds [1]" in result[0]


def test_rank_criterion_reports_empty_and_missing_measurement_cells():
    hyper = [{**row, "depth": 4} for row in _transfer_rows("hyperp", -.2)]
    empty = _rank_rows(.4)
    for row in empty:
        row["measurements"] = []
    assert "empty hidden family set" in p06._rank(empty, hyper)[0]

    missing = _rank_rows(.4)
    missing[0]["measurements"] = []
    line = p06._rank(missing, hyper)[0]
    assert line.startswith("H2 INCOMPLETE") and "missing measurements [(64, 0)]" in line


def _mhc_rows(power, random_power=0):
    rows = []
    for depth in (1, 2):
        for seed in range(5):
            statistic = {name: {"kappa": depth ** power} for name in ("dA", "dC", "dB", "stream", "logits")}
            control = {name: {"kappa": depth ** random_power} for name in statistic}
            rows.append({"arm": "engine", "steps": 600, "depth": depth, "sublayers": depth,
                         "seed": seed, "trained": statistic, "random_control": control})
    return rows


def test_mhc_criterion_uses_kappa_slopes_and_control():
    assert p06._mhc(_mhc_rows(1))[0].startswith("M1 VALID")
    assert p06._mhc(_mhc_rows(1, 1))[0].startswith("M1 INVALID")


def test_mhc_criterion_requires_every_registered_seed():
    result = p06._mhc([row for row in _mhc_rows(1) if row["seed"] != 4])
    assert all(line.startswith("M1 INCOMPLETE") and "missing seeds [4]" in line for line in result)


def test_environment_data_roots(monkeypatch, tmp_path):
    from experiments import xarch_common
    monkeypatch.setenv("TE_DATA", str(tmp_path / "data"))
    monkeypatch.setenv("TE_BASES", str(tmp_path / "bases"))
    monkeypatch.setenv("HF_HOME", str(tmp_path / "hf"))
    assert xarch_common.data_root() == tmp_path / "data"
    assert xarch_common.bases_root() == tmp_path / "bases"
    from experiments import tinystories
    shard = tmp_path / "hf/hub/datasets--roneneldan--TinyStories/snapshots/x/TinyStoriesV2-GPT4-valid.txt"
    shard.parent.mkdir(parents=True)
    shard.write_bytes(b"x")
    assert Path(tinystories.path()) == shard


def test_task_lines_use_the_release_interpreter(tmp_path, monkeypatch):
    monkeypatch.setenv("RELEASE_CONTAINER", "/scratch/release.sif")
    p06.write_tasks(tmp_path, ("rank",))
    line = (tmp_path / "p06_rank.txt").read_text().splitlines()[0]
    assert shlex.split(line)[:5] == ["apptainer", "exec", "--nv", "/scratch/release.sif",
                                     "/scratch/my venv/bin/python"]
    monkeypatch.delenv("RELEASE_VENV")
    with pytest.raises(RuntimeError, match="RELEASE_VENV is required"):
        p06.write_tasks(tmp_path, ("rank",))



def test_missing_release_root_names_the_variable(monkeypatch):
    monkeypatch.delenv("RELEASE_ROOT", raising=False)
    with pytest.raises(RuntimeError, match="RELEASE_ROOT is required"):
        p06.release_root()


def test_partial_hyperp_shard_is_not_valid():
    task = p06.MATRIX["hyperp"][0]
    spacing = float(p06._arg(task, "--spacing"))
    from experiments.xarch_common import TASKS
    from experiments.xarch_transfer import OFFSETS
    axis = task.args[task.args.index("--axis") + 1]
    fixed = "depth" if axis == "width" else "width"
    def row(offset):
        return {"task": p06._arg(task, "--task"), "method": p06._arg(task, "--methods"),
                axis: int(p06._arg(task, "--values")), fixed: int(p06._arg(task, f"--{fixed}")),
                "seed": int(p06._arg(task, "--seeds")), "steps": int(p06._arg(task, "--steps")),
                "lr": 2.0 ** (TASKS[p06._arg(task, "--task")].centre[p06._arg(task, "--methods")] + offset * spacing),
                "batch_size": TASKS[p06._arg(task, "--task")].batch_size, "wd": 0.0,
                "reference": _hyperp_reference(task)}
    assert p06._validate_shard("hyperp", task, [row(o) for o in OFFSETS])
    with pytest.raises(ValueError, match="does not match task"):
        p06._validate_shard("hyperp", task, [row(o) for o in OFFSETS[:-1]])


def _release_env(monkeypatch, root):
    monkeypatch.setenv("RELEASE_ROOT", str(root))
    for name, path in p06.staged_inputs(root).items():
        monkeypatch.setenv(name, str(path))


def _write_cifar(directory):
    directory.mkdir(parents=True)
    for name in p06.CIFAR_FILES:
        (directory / name).touch()


def _fake_cifar_archive(tmp_path):
    source = tmp_path / "src/cifar-10-batches-py"
    _write_cifar(source)
    archive = tmp_path / "cifar.tar.gz"
    with tarfile.open(archive, "w:gz") as tar:
        tar.add(source, arcname="cifar-10-batches-py")
    return archive


def _prefetch_with_archive(tmp_path, monkeypatch, archive):
    from experiments import tinystories, xarch_common as xc
    _release_env(monkeypatch, tmp_path / "root")
    monkeypatch.setattr(xc, "BASES", tmp_path / "root/p06/bases")
    monkeypatch.setattr(tinystories, "path", lambda: "present")
    monkeypatch.setattr(xc, "dataset", lambda name: None)
    downloads = []

    def urlretrieve(url):    # a fresh temporary copy per call, like the real one
        copy = tmp_path / f"download{len(downloads)}"
        shutil.copy(archive, copy)
        downloads.append(copy)
        return str(copy), None
    monkeypatch.setattr(p06.urllib.request, "urlretrieve", urlretrieve)
    xc.downloads = downloads
    return xc


def test_prefetch_treats_a_partially_extracted_cifar_as_absent_and_verifies_the_archive(tmp_path, monkeypatch):
    archive = _fake_cifar_archive(tmp_path)
    xc = _prefetch_with_archive(tmp_path, monkeypatch, archive)
    (xc.data_root() / "cifar-10-batches-py").mkdir(parents=True)
    (xc.data_root() / "cifar-10-batches-py/data_batch_1").touch()    # a killed extraction
    with pytest.raises(RuntimeError, match="expected c58f30108f718f92721af3b95e74349a"):
        p06.prefetch()
    monkeypatch.setattr(p06, "CIFAR_MD5", hashlib.md5(archive.read_bytes()).hexdigest())
    p06.prefetch()
    assert all((xc.data_root() / "cifar-10-batches-py" / name).is_file() for name in p06.CIFAR_FILES)
    assert len(xc.downloads) == 2 and not any(path.exists() for path in xc.downloads)    # temporary archives are removed


def test_prefetch_downloads_only_what_is_missing_and_reports_bases(tmp_path, monkeypatch, capsys):
    from experiments import tinystories, xarch_common as xc
    _release_env(monkeypatch, tmp_path)
    monkeypatch.setattr(xc, "BASES", tmp_path / "p06/bases")
    _write_cifar(tmp_path / "p06/data/cifar-10-batches-py")
    monkeypatch.setattr(tinystories, "path", lambda: "present")
    monkeypatch.setattr(xc, "dataset", lambda name: None)
    monkeypatch.setattr(p06.urllib.request, "urlretrieve", lambda url: pytest.fail("cifar re-downloaded"))
    assert p06.prefetch() == 1
    (hint,) = capsys.readouterr().out.splitlines()
    command, wrapped = hint.split(" --wrap ")
    assert command.endswith("sbatch --account=$ACCOUNT --partition=booster --gres=gpu:1 --time=12:00:00")    # a GPU node
    assert shlex.split(wrapped) == ["source experiments/release/slurm/env.sh && '/scratch/my venv/bin/python' "
                                    "-m experiments.xarch_pretrain --widths 256,512,1024 --depth 4"]
    (tmp_path / "p06/bases").mkdir()
    for width in (256, 512, 1024):
        (tmp_path / f"p06/bases/gpt_w{width}_d4.pt").touch()
    assert p06.prefetch() == 0


@pytest.mark.parametrize("name", ["HF_HOME", "TE_DATA", "TE_BASES"])
def test_prefetch_refuses_caches_outside_the_release_environment(tmp_path, monkeypatch, name):
    _release_env(monkeypatch, tmp_path)
    monkeypatch.setenv(name, str(tmp_path / "elsewhere"))
    monkeypatch.setattr(p06.urllib.request, "urlretrieve", lambda url: pytest.fail("downloaded into a stray cache"))
    with pytest.raises(RuntimeError, match=f"source experiments/release/slurm/env.sh first: {name}="):
        p06.prefetch()
    monkeypatch.delenv(name)
    with pytest.raises(RuntimeError, match=f"{name}=<unset>"):
        p06.prefetch()


def test_prefetch_hint_sources_the_release_environment(tmp_path, capsys):
    p06.write_tasks(tmp_path, ("rank",))
    assert capsys.readouterr().out.splitlines()[-1].endswith(
        "source experiments/release/slurm/env.sh && '/scratch/my venv/bin/python' -m experiments.p06_jupiter prefetch")


def test_printed_array_runs_at_most_the_node_cap_at_once(tmp_path, capsys):
    from experiments.release.sweep import MAX_NODES
    p06.write_tasks(tmp_path, ("rank",))
    (command,) = [line for line in capsys.readouterr().out.splitlines() if line.startswith("sbatch")]
    elements = math.ceil(len(p06.MATRIX["rank"]) / 4)    # pack.sbatch: 4 tasks per one-node element
    assert f" --array=0-{elements - 1}%{MAX_NODES} " in command


def test_printed_arrays_together_run_at_most_the_node_cap(tmp_path, capsys):
    from experiments.release.sweep import MAX_NODES
    p06.write_tasks(tmp_path, p06.EXPERIMENTS)
    commands = [line for line in capsys.readouterr().out.splitlines() if line.startswith("sbatch")]
    assert len(commands) == len(p06.EXPERIMENTS)
    throttles = [int(command.split(" --array=")[1].split()[0].split("%")[1]) for command in commands]
    assert min(throttles) >= 1 and sum(throttles) == MAX_NODES
    assert all(command.startswith('sbatch --account="$ACCOUNT" ') for command in commands)
