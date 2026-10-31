"""experiments/hdit_jupiter: the registered large-size protocol, the single-run entry point on the CPU sweep's code
path, the stage driver against the schedule, the Slurm glue under a fake Slurm, and the budget table."""
from __future__ import annotations

import dataclasses
import json
import os
import re
import shutil
import stat
import subprocess
import sys
import tarfile
from pathlib import Path

import pytest

import experiments.hdit_transfer as ht
from experiments import hf_transfer as hf
from experiments.hdit_jupiter import budget, data, run, stage
from experiments.hdit_jupiter.config import JUPITER, RunConfig
from tests.test_hdit_transfer import SYNTHETIC, TOY, landscape_train, synthetic_cifar, toy_bases

pytestmark = pytest.mark.usefixtures("one_thread")

ROOT = Path(__file__).parents[1]
BUNDLE = ROOT / "experiments" / "hdit_jupiter"
PROTOCOL_MD = BUNDLE / "PROTOCOL.md"
CPU = ht.Protocol()
REGISTERED_FIELDS = {"arm", "condition", "log2_lr", "seed", "steps", "val", "test", "diverged", "seconds", "code"}
PYTHON = "py -u"


# ---------------------------------------------------------------- protocol and config

def test_the_protocol_differs_from_the_cpu_registration_in_sizes_steps_batch_centre_and_device_only():
    differing = {f.name for f in dataclasses.fields(ht.Protocol) if getattr(JUPITER, f.name) != getattr(CPU, f.name)}
    assert differing == {"steps", "batch", "proxy", "centre", "device", "matmul"}
    assert (JUPITER.device, JUPITER.matmul) == ("cuda", "high")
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
    setup = ht.Setup(ht.trace_engine(TOY), toy.factors, toy.rules)
    net, optimizer = ht.make_arm(p, arm, (64, 128, 1, 1), -18.0, 1, setup if arm == "engine" else None)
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
def test_the_real_jupiter_protocol_derives_and_its_engine_proxy_carries_the_depth_ratio():
    derived = ht.derive_engine(JUPITER)
    assert "width_outer 256, width_mid 512, depth_outer 1, depth_mid 1" in derived.report.splitlines()[1]
    cpu = dataclasses.replace(JUPITER, device="cpu", matmul="highest")
    setup = ht.Setup(ht.trace_engine(cpu), derived.factors, derived.rules)
    _, at_proxy = ht.make_arm(cpu, "engine", JUPITER.proxy, -10.0, 1, setup)
    _, at_base = ht.make_arm(cpu, "engine", (256, 512, 1, 1), -10.0, 1, setup)
    assert {g["lr"] for g in at_base.param_groups} == {2.0 ** -10}                # depth ratio 1: the base values
    assert min(g["lr"] for g in at_proxy.param_groups) < 2.0 ** -10             # depth ratio 4 is not the identity


# ---------------------------------------------------------------- the single-run entry point

@pytest.fixture
def toy_engine(monkeypatch):
    """The engine traces the two width axes only (as test_hdit_transfer's toy: faster to derive)."""
    monkeypatch.setattr(ht, "engine_bases", toy_bases)


@pytest.fixture(scope="module")
def toy():
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(ht, "engine_bases", toy_bases)
        return ht.derive_engine(TOY)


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
        expected = ht.train(TOY, config.point, root, toy.rules, toy.factors)
        assert set(record) == REGISTERED_FIELDS == set(expected)
        assert (record["val"], record["test"], record["diverged"]) == (expected["val"], expected["test"], False)
        assert record["code"] == expected["code"] and record["condition"] == list(cond)
    assert derivations == [TOY] and (out / "engine.txt").read_text() == toy.report     # only the engine run derived
    assert ht.load_runs(out, TOY)[("engine", 64, 128, 1, 1)][(-18, 1)]["steps"] == TOY.steps


def test_a_stopped_slot_requeues_and_the_rerun_skips_finished_runs(prepared, monkeypatch):
    out, root, _ = prepared
    configs = [config_of(out, root, "sp", seed=s) for s in (1, 2, 3)]
    finished = []
    real = ht._execute
    monkeypatch.setattr(ht, "_execute", lambda job: finished.append(job[-2]) or real(job))
    assert run.execute(configs, stopped=lambda: len(finished) >= 1) == run.REQUEUE == 3
    assert [ht.run_path(out, c.point).exists() for c in configs] == [True, False, False]
    first = ht.run_path(out, configs[0].point).stat().st_mtime_ns
    assert run.execute(configs) == 0
    assert all(ht.run_path(out, c.point).exists() for c in configs) and finished == [c.point for c in configs]
    assert ht.run_path(out, configs[0].point).stat().st_mtime_ns == first
    assert run.execute(configs, stopped=lambda: True) == 0                  # nothing left: a stop does not requeue


def test_every_job_carries_the_pinned_tree_and_the_workers_check_refuses_another(prepared, monkeypatch):
    out, root, _ = prepared
    jobs = []
    real = ht._execute
    monkeypatch.setattr(ht, "_execute", lambda job: jobs.append(job) or real(job))
    run.execute([config_of(out, root, "sp")])
    assert [job[-1] for job in jobs] == [json.loads((out / "pin.json").read_text())["tree"]] == [ht.tree_hash()]
    with pytest.raises(RuntimeError, match="is not the driver's"):
        real((*jobs[0][:-1], "0" * 64))


def test_a_run_refuses_another_engine_tree_other_protocols_and_a_changed_protocol_file(prepared):
    out, root, _ = prepared
    pin = json.loads((out / "pin.json").read_text())
    (out / "pin.json").write_text(json.dumps({**pin, "tree": "f" * 40}))
    with pytest.raises(RuntimeError, match="not the pinned tree"):
        run.execute([config_of(out, root, "sp")])
    (out / "pin.json").write_text(json.dumps(pin))
    other = dataclasses.replace(TOY, steps=3)
    with pytest.raises(ValueError, match="share their results directory, protocol and data"):
        run.execute([config_of(out, root, "sp"), RunConfig.of(other, out, root, ht.Point("sp", TOY.proxy, -18, 1))])
    with pytest.raises(ValueError, match="protocol.json differs"):
        run.execute([RunConfig.of(other, out, root, ht.Point("sp", TOY.proxy, -18, 1))])


# ---------------------------------------------------------------- the stage driver

def fill(out, p, points):
    """Run files of the noise-free synthetic landscape (SP's optimum falls with width) for the given points."""
    train = landscape_train()
    for point in points:
        ht.write_atomic(ht.run_path(Path(out), point), json.dumps(train(p, point, "unused", {}, {})))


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
    pin = json.loads((out / "pin.json").read_text())
    assert pin["tree"] == ht.tree_hash() and re.fullmatch("[0-9a-f]{40}", pin["commit"])
    assert ht.read_budget(out) == ht.budget_for(1.0) and not ht.budget_for(1.0).mup_seeds[1:] == ()
    with pytest.raises(ValueError, match="engine.txt differs"):
        stage.prepare(JUPITER, out, ht.Derived({}, {}, "another report\n"))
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
    seconds = {pt: budget.run_seconds(JUPITER, pt.cond) for pt in points}
    assert plan["time"] == stage.hms(stage.SAFETY * max(
        sum(seconds[pt] for pt in slot) for slot in stage.assign(JUPITER, points, 4)) + stage.STARTUP_SECONDS)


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
    slots = stage.assign(JUPITER, points, 16)
    assert sorted(pt for slot in slots for pt in slot) == sorted(points) and len(slots) == 16


def test_the_batch_wise_schedule_reaches_the_same_runs_as_the_cpu_sweeps_continuous_drive(tmp_path, monkeypatch):
    p = dataclasses.replace(CPU, sweeps=("wo", "lm"))
    out = tmp_path / "rounds"
    stage.prepare(p, out, SYNTHETIC)
    phases = []
    while (plan := stage.next_round(out, "unused", PYTHON, 8))["state"] == "submit":
        phases.append(plan["phase"])
        points, _ = round_points(plan)
        fill(out, p, points)
    assert plan["state"] == "done" and phases[0] == "proxy" and "sweeps" in phases and phases[-1] == "transfer"
    assert phases == sorted(phases, key=["proxy", "sweeps", "transfer"].index)
    reference = tmp_path / "continuous"
    monkeypatch.setattr(ht, "train", landscape_train())
    from tests.test_hf_transfer import InlinePool
    ht.execute(InlinePool(), p, reference, "unused", SYNTHETIC)
    names = lambda d: sorted(f.name for f in (d / "runs").glob("*.json"))  # noqa: E731
    assert names(out) == names(reference) and len(names(out)) > 100
    val = lambda d, n: json.loads((d / "runs" / n).read_text())["val"]  # noqa: E731
    assert all(val(out, n) == val(reference, n) for n in names(out))


def test_a_run_that_never_produces_a_file_stops_the_driver_after_max_attempts(tmp_path):
    out = tmp_path / "out"
    stage.prepare(JUPITER, out, SYNTHETIC)
    for _ in range(stage.MAX_ATTEMPTS):
        assert stage.next_round(out, "/data", PYTHON, 8)["state"] == "submit"
    plan = stage.next_round(out, "/data", PYTHON, 8)
    assert plan["state"] == "failed" and f"scheduled {stage.MAX_ATTEMPTS} times" in plan["reason"]
    first = ht.proxy_points(ht.load_runs(out, JUPITER), JUPITER)[0]
    assert ht.run_path(out, first).stem in plan["reason"]


def test_the_driver_refuses_a_checkout_other_than_the_pinned_tree(tmp_path):
    out = tmp_path / "out"
    stage.prepare(JUPITER, out, SYNTHETIC)
    pin = json.loads((out / "pin.json").read_text())
    (out / "pin.json").write_text(json.dumps({**pin, "tree": "0" * 40}))
    with pytest.raises(RuntimeError, match="not the pinned tree"):
        stage.next_round(out, "/data", PYTHON, 8)


def test_smoke_runs_the_engine_at_the_proxy_and_every_target_at_the_proxys_grid_point():
    points = stage.smoke_points(JUPITER)
    assert {pt.arm for pt in points} == {"engine"}
    assert {pt.k for pt in points} == {hf.grid_index(JUPITER.centre)} == {-20}
    targets = (ht.target(JUPITER, sweep) for sweep in ht.SWEEPS)
    assert [pt.cond for pt in points] == list(dict.fromkeys([JUPITER.proxy, *targets]))
    assert len(points) == 10 and (1024, 2048, 4, 4) in [pt.cond for pt in points]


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
    """`module`, `scontrol`, `squeue`, `sbatch` stand-ins on PATH (sbatch logs its arguments and prints a job id), a
    virtualenv directory whose python is this interpreter, and the environment the scripts need."""
    bin_dir, log = tmp_path / "bin", tmp_path / "sbatch.log"
    bin_dir.mkdir()
    for name, body in {"module": "", "squeue": "", "scontrol": "echo node0",
                       "sbatch": f'echo "$@" >>{log}\necho 4242'}.items():
        script = bin_dir / name
        script.write_text(f"#!/bin/bash\n{body}\n")
        script.chmod(script.stat().st_mode | stat.S_IEXEC)
    venv = tmp_path / "venv"
    (venv / "bin").mkdir(parents=True)
    (venv / "bin" / "python").symlink_to(sys.executable)
    env = {**os.environ, "PATH": f"{bin_dir}:{os.environ['PATH']}", "RELEASE_ROOT": str(tmp_path / "root"),
           "RELEASE_VENV": str(venv), "HDIT_OUT": str(tmp_path / "out"), "ACCOUNT": "acct"}
    return env, log


def stage_sh(env, *args):
    return subprocess.run(["bash", str(BUNDLE / "slurm" / "stage.sh"), *args], cwd=ROOT, env=env, text=True,
                          capture_output=True)


def test_stage_sh_submits_the_round_as_an_array_and_chains_itself_after_it(tmp_path, fake_slurm):
    env, log = fake_slurm
    out = Path(env["HDIT_OUT"])
    stage.prepare(JUPITER, out, SYNTHETIC)
    dry = stage_sh(env, "--dry-run")
    assert dry.returncode == 0 and "would submit" in dry.stdout and not log.exists(), dry.stderr
    done = stage_sh(env)
    assert done.returncode == 0, done.stderr
    plan = stage.next_round(out, "/data", PYTHON, 8, dry_run=True)       # the round just submitted is round 1
    submit, follow = log.read_text().splitlines()
    tasks = out / "stage" / "hdit-proxy-01.tasks"
    assert f"--array=0-{plan['elements'] - 1} --time={plan['time']}" in submit
    assert submit.endswith(f"experiments/release/slurm/pack.sbatch {tasks} 4") and "--account=acct" in submit
    assert "--dependency=afterany:4242" in follow and "experiments/hdit_jupiter/slurm/stage.sh" in follow
    assert (out / "stage" / "last_job").read_text() == "4242\n"
    assert len(tasks.read_text().splitlines()) == 4 and "-m experiments.hdit_jupiter.run " in tasks.read_text()
    stopped = stage_sh(env, "--bogus")
    assert stopped.returncode == 2 and "unknown argument" in stopped.stderr


def test_stage_sh_reports_done_when_the_schedule_is_complete(fake_slurm):
    env, log = fake_slurm
    out = Path(env["HDIT_OUT"])
    p = dataclasses.replace(CPU, sweeps=("lm",))
    stage.prepare(p, out, SYNTHETIC)
    while (plan := stage.next_round(out, "unused", PYTHON, 8))["state"] == "submit":
        fill(out, p, round_points(plan)[0])
    finished = stage_sh(env)
    assert finished.returncode == 0 and "analyze" in finished.stdout and (out / "stage" / "DONE").exists()
    assert not log.exists()


def test_stage_sh_stops_for_good_on_a_run_that_never_produced_a_file(fake_slurm):
    env, log = fake_slurm
    out = Path(env["HDIT_OUT"])
    stage.prepare(JUPITER, out, SYNTHETIC)
    for _ in range(stage.MAX_ATTEMPTS):
        stage.next_round(out, "/data", PYTHON, 8)
    stuck = stage_sh(env)
    assert stuck.returncode == 1 and (out / "stage" / "STOPPED").exists() and not log.exists()
    again = stage_sh(env)
    assert again.returncode == 1 and f"scheduled {stage.MAX_ATTEMPTS} times" in again.stderr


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
