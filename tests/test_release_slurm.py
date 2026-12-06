"""CPU checks for release Slurm launch logic and environment probe wiring."""

from __future__ import annotations

import json
import os
import re
import shlex
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path

import pytest

from experiments.p06_jupiter import staged_inputs
from experiments.release import advance, analyze, check_env, gates, sweep, train
from experiments.release.config import RunConfig
from experiments.release.pack import commands, outcome
from tests.release_fixtures import planted_result, write_planted, write_run
from tests.test_release_tools import _stage2_fixture
from tests.test_release_train import TINY, _records, _tiny_config, _write_data, tiny_registry

pytestmark = pytest.mark.usefixtures(tiny_registry.__name__)    # the trainer admits the tiny configs `_tiny_config` built
ROOT = Path(__file__).parents[1]
SLURM = ROOT / "experiments" / "release" / "slurm"


def test_pack_selects_non_comment_commands_by_array_chunk(tmp_path):
    task_file = tmp_path / "tasks"
    task_file.write_text("# heading\nfirst --x 1\n\n second\nthird\nfourth\n")
    assert commands(task_file, 1, 2) == [(5, "third"), (6, "fourth")]
    assert commands(task_file, 2, 2) == []


@pytest.mark.parametrize(
    ("codes", "expected"),
    [([0, 0], "done"), ([0, 3], "requeue"), ([3, 7], "requeue"), ([0, 7], "failed")],
)
def test_pack_outcome_requeues_whenever_a_task_asked_to(codes, expected):
    assert outcome(codes) == expected


def test_all_release_shell_scripts_parse():
    bash = shutil.which("bash")
    if bash is None:
        pytest.skip("bash is unavailable")
    scripts = sorted((*SLURM.glob("*.sh"), *SLURM.glob("*.sbatch")))
    for script in scripts:
        result = subprocess.run([bash, "-n", script], text=True, capture_output=True)
        assert result.returncode == 0, f"{script}: {result.stderr}"


def test_run_requeue_target_handles_array_and_plain_jobs():
    bash = shutil.which("bash")
    if bash is None:
        pytest.skip("bash is unavailable")
    run_script = SLURM / "run.sbatch"
    array = subprocess.run(
        [bash, "-c", 'source "$1"; requeue_target', "test", run_script],
        env={"SLURM_ARRAY_JOB_ID": "81", "SLURM_ARRAY_TASK_ID": "6", "SLURM_JOB_ID": "99"},
        text=True,
        capture_output=True,
        check=True,
    )
    plain = subprocess.run(
        [bash, "-c", 'source "$1"; requeue_target', "test", run_script],
        env={"SLURM_JOB_ID": "99"},
        text=True,
        capture_output=True,
        check=True,
    )
    assert array.stdout == "81_6\n"
    assert plain.stdout == "99\n"


def test_trace_probe_uses_release_shapes_and_cached_engine(monkeypatch):
    seen = []
    traced = object()

    class Derivation:
        issues = ()

    derivation = Derivation()

    def fake_engine(config):
        seen.append(config)
        return traced, derivation, object()

    linted = []

    def fake_lint(graph, optimizer, *, training, derivation):
        linted.append((graph, optimizer, training, derivation))
        return ["dead parameter x"] if len(linted) == 2 else []

    monkeypatch.setattr(check_env.arms, "engine", fake_engine)
    monkeypatch.setattr(check_env.arms, "engine_training", lambda derivation: ("training", derivation))
    monkeypatch.setattr(check_env, "lint", fake_lint)
    llama = check_env._trace_arch("llama")
    deepseek = check_env._trace_arch("deepseek")
    assert (seen[0].width, seen[0].depth, seen[0].dims) == (1024, 16, {})
    assert (seen[1].width, seen[1].depth) == (1024, 4)
    assert seen[1].dims == check_env.DEEPSEEK_DIMS
    assert llama["issues"] == [] and llama["seconds"] >= 0
    assert deepseek["issues"] == [] and deepseek["seconds"] >= 0
    assert [(g, o, t) for g, o, t, _ in linted] == [(traced, check_env.ADAM, ("training", derivation))] * 2    # as the train test lints
    assert (llama["lint_findings"], deepseek["lint_findings"]) == (0, 1)
    assert deepseek["lint_messages"] == ["dead parameter x"]
    assert llama["cumulative_peak_rss_gib"] > 0


def test_slurm_jobs_resolve_repository_from_submit_directory():
    run = (SLURM / "run.sbatch").read_text()
    check = (SLURM / "check_env.sbatch").read_text()
    assert 'source "${SLURM_SUBMIT_DIR:?}/experiments/release/slurm/env.sh"' in run
    assert 'source "${SLURM_SUBMIT_DIR:?}/experiments/release/slurm/env.sh"' in check
    assert 'source "$(dirname "$0")/env.sh"' not in run + check


# ----- the scripts as bash runs them, with Slurm replaced by stubs --------------------------------------------------

def _script(path, text):
    path.write_text(text)
    path.chmod(0o755)
    return path


@pytest.fixture
def cluster(tmp_path):
    return _cluster(tmp_path)


def _cluster(tmp_path):
    """A stub Slurm: scontrol and sbatch log their calls, srun runs $SRUN_STUB, setsid is a pass-through."""
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    _script(bin_dir / "scontrol", '#!/bin/bash\necho "scontrol $*" >>"$STUB_LOG"\n[[ $1 == show ]] && echo node1\nexit 0\n')
    _script(
        bin_dir / "sbatch",
        '#!/bin/bash\necho "sbatch $PWD $*" >>"$STUB_LOG"\n'
        'for argument in "$@"; do [[ $argument == *.sbatch ]] && { [[ -f $argument ]] || exit 9; }; done\n'
        '[[ -n $STUB_SERIAL ]] && { grep -c "^sbatch" "$STUB_LOG"; exit 0; }\necho 4242\n',    # serial: the call's number
    )
    _script(bin_dir / "srun", '#!/bin/bash\nexec bash -c "$SRUN_STUB"\n')
    _script(bin_dir / "setsid", '#!/bin/bash\nexec "$@"\n')
    _script(bin_dir / "sleep", '#!/bin/bash\necho "sleep $*" >>"$STUB_LOG"\n')
    git = shutil.which("git")
    path = os.pathsep.join([str(bin_dir), str(Path(git).parent) if git else "", os.environ["PATH"]])
    log = tmp_path / "calls.log"
    return {"env": {**os.environ, "PATH": path, "STUB_LOG": str(log)}, "log": log}


def _calls(cluster):
    return cluster["log"].read_text().splitlines() if cluster["log"].exists() else []


def _fake_env_sh(submit_dir, root):
    """What the JSC env.sh provides, without modules: the repository, the root and the interpreter."""
    slurm = submit_dir / "experiments" / "release" / "slurm"
    slurm.mkdir(parents=True)
    for name in ("run.sbatch", "pack.sbatch", "requeue.sh"):
        shutil.copy(SLURM / name, slurm / name)
    # the interpreter, except that the GPU preflight (no GPU here) is logged and answers with $PREFLIGHT_EXIT, and that
    # the gates and the trainer admit the trainer checks' tiny configs ($TINY_NAMES, `test_release_train.TINY`)
    registry = submit_dir / "tiny_registry.py"
    registry.write_text(
        "import os, sys\nfrom experiments.release import gates, train\n"
        "names = set(os.environ.get('TINY_NAMES', '').split(':'))\n"
        "admits = lambda real: lambda config, root: None if config['name'] in names else real(config, root)\n"
        "gates.authorize, train.authorize = admits(gates.authorize), admits(train.authorize)\n"
        "module, arguments = sys.argv[1], sys.argv[2:]\n"
        "sys.exit(gates.main(arguments) if module == 'gates' else train.main(arguments[0]))\n"
    )
    python = _script(
        submit_dir / "release_python",
        f'#!/bin/bash\nif [[ $* == *experiments.release.check_env* ]]; then echo "$*" >>"$STUB_LOG.preflight"\n'
        f'    echo "PREFLIGHT FAIL: stub" >&2\n    exit "${{PREFLIGHT_EXIT:-0}}"\nfi\n'
        f'if [[ $1 == -m && ( $2 == experiments.release.gates || $2 == experiments.release.train ) ]]; then '
        f'module=${{2##*.}}; shift 2; '
        f'exec "{Path(sys.executable).as_posix()}" "{registry.as_posix()}" "$module" "$@"; fi\n'
        f'exec "{Path(sys.executable).as_posix()}" "$@"\n',
    )
    (slurm / "env.sh").write_text(
        f"REPO={ROOT.as_posix()}\nexport RELEASE_ROOT={root.as_posix()}\nexport PYTHONPATH={ROOT.as_posix()}\n"
        f'release_python=("{python.as_posix()}")\nMASTER_ADDR=node1\nMASTER_PORT=1\n'
    )
    return slurm


def _run_sbatch(cluster, tmp_path, script, args, **env):
    submit = tmp_path / "submit"
    slurm = _fake_env_sh(submit, tmp_path / "root")
    environment = {
        **cluster["env"], "SLURM_SUBMIT_DIR": str(submit), "SLURM_JOB_ID": "5", "SLURM_JOB_NUM_NODES": "1",
        "PYTHONIOENCODING": "utf-8", "TINY_NAMES": ":".join(sorted(TINY)), **env,
    }
    return subprocess.run(
        [shutil.which("bash"), str(slurm / script), *map(str, args)],
        env=environment, text=True, capture_output=True, cwd=tmp_path,
    )


def _run_list(tmp_path, name="demo", **changes):
    _, config = _tiny_config(tmp_path, name, **changes)    # complete: run.sbatch hands a finished run to the trainer
    task_list = tmp_path / "configs.list"
    task_list.write_text(f"{config.as_posix()}\n")
    return task_list, tmp_path / "root" / "runs" / name


@pytest.mark.parametrize(
    ("stub", "marker", "code", "requeued"),
    [
        ('touch "$RUN/REQUEUE"; exit 1', False, 0, True),     # torchrun turned the trainer's exit 3 into 1
        ("exit 1", False, 1, False),
        ("exit 3", False, 3, False),                          # only the marker asks for a requeue
        ("exit 0", True, 0, False),                           # a stale marker from an earlier attempt is not a request
    ],
)
def test_run_sbatch_requeues_on_the_trainers_marker_not_on_torchruns_exit_code(
    cluster, tmp_path, stub, marker, code, requeued
):
    task_list, run = _run_list(tmp_path)
    run.mkdir(parents=True)
    if marker:
        (run / "REQUEUE").touch()
    result = _run_sbatch(
        cluster, tmp_path, "run.sbatch", [task_list],
        SRUN_STUB=stub, RUN=run.as_posix(), SLURM_ARRAY_JOB_ID="81", SLURM_ARRAY_TASK_ID="0",
    )
    assert result.returncode == code, result.stderr
    assert ("scontrol requeue 81_0" in _calls(cluster)) is requeued
    assert not (run / "REQUEUE").exists()


def _refused_configs(root, case):
    """A config `authorize` refuses in ``root`` for ``case``, with what the refusal names."""
    if case == "pending":    # gate 2.1's step input is not built
        _calibrate(root)
        return sweep.generate("small", "W", "grid", root / "runs")[0], f"no launch: gate 2.1: {gates.STEP_PENDING}"
    if case == "uncalibrated":    # a micro-batch Stage 1b did not calibrate for its shape
        _calibrate(root)
        config = sweep.generate("small", "W", "grid", root / "runs")[0]
        return sweep.stamped({**config, "micro_seqs": 2 * config["micro_seqs"]}, root), "calibration/micro.json's for its shape"
    _stage2_fixture(root)    # P's seed counts and the targets, approved; no exploratory transfer qualified
    _calibrate(root)
    counts = sweep.seed_counts("small", root / "runs")
    (root / "ACCEPT_SEEDS").write_text("".join(f"{arch} {count}\n" for arch, count in counts.items()))
    config = sweep.base_config("small", "XT", "deepseek", "engine", *sweep._shape("XT", "deepseek", "small")[0], -8.0,
                               sweep.confirmation_seeds(1)[0])
    config = sweep.stamped(config, root)    # named and stamped as generated
    calibration = json.loads((root / "calibration" / "micro.json").read_text())
    calibration["shapes"][sweep.shape_key(config)] = config["micro_seqs"]
    (root / "calibration" / "micro.json").write_text(json.dumps(calibration))
    return config, "is no registered XT run"


@pytest.mark.parametrize("case", ["pending", "uncalibrated", "direct XT"])
def test_run_sbatch_refuses_an_unauthorized_run_before_any_side_effect(cluster_with_venv, tmp_path, monkeypatch, case):
    """The shipped run.sbatch and env.sh: `gates --authorize` refuses a config while a gate input is pending, at an
    uncalibrated micro-batch, or as an XT run no transfer qualified, before the run directory, the caches or srun
    (the stub srun would leave a marker)."""
    root = tmp_path / "root"
    monkeypatch.setenv("RELEASE_ROOT", str(root))
    if case != "pending":
        cluster_with_venv["env"]["CLEAR_PENDING"] = "1"
    config, reason = _refused_configs(root, case)
    path = tmp_path / "config.json"
    path.write_text(json.dumps(config))
    task_list = tmp_path / "configs.list"
    task_list.write_text(f"{path.as_posix()}\n")
    before = sorted(root.rglob("*"))
    marker = tmp_path / "srun-ran"
    result = subprocess.run(
        [shutil.which("bash"), str(SLURM / "run.sbatch"), str(task_list)], text=True, capture_output=True, cwd=tmp_path,
        env={**cluster_with_venv["env"], "SLURM_SUBMIT_DIR": str(ROOT), "SLURM_JOB_ID": "5", "SLURM_JOB_NUM_NODES": "2",
             "SRUN_STUB": f"touch {marker.as_posix()}"},
    )
    assert result.returncode == 1 and reason in result.stderr, result.stderr[-2000:]
    assert not marker.exists() and sorted(root.rglob("*")) == before    # no run directory, no cache


def test_sourcing_env_writes_nothing(cluster, tmp_path, module_stub):
    result = _source_env(cluster, tmp_path, module_stub, "set -eu", "true", SLURM_JOB_ID="5", SLURM_SUBMIT_DIR=str(ROOT))
    assert result.returncode == 0, result.stderr
    assert not (tmp_path / "root").exists()


def test_run_sbatch_reads_its_line_from_the_arrays_offset(cluster, tmp_path):
    task_list, run = _run_list(tmp_path)
    run.mkdir(parents=True)
    task_list.write_text(f"{tmp_path / 'first.json'}\n{tmp_path / 'second.json'}\n{task_list.read_text()}")    # no such configs
    result = _run_sbatch(
        cluster, tmp_path, "run.sbatch", [task_list, 2],
        SRUN_STUB='touch "$RUN/REQUEUE"; exit 1', RUN=run.as_posix(), SLURM_ARRAY_JOB_ID="81", SLURM_ARRAY_TASK_ID="0",
    )
    assert result.returncode == 0, result.stderr
    assert _calls(cluster) == ["scontrol requeue 81_0"]    # the third line's run, requeued as this array's element 0


def test_pack_runs_the_element_at_the_arrays_offset(cluster, tmp_path):
    markers = [tmp_path / f"ran{i}" for i in range(8)]
    task_list = tmp_path / "tasks"
    task_list.write_text("".join(f"bash -c 'touch {marker.as_posix()}'\n" for marker in markers))
    result = _run_sbatch(cluster, tmp_path, "pack.sbatch", [task_list, 4, 1], SLURM_ARRAY_TASK_ID="0")
    assert result.returncode == 0, result.stderr
    assert [marker.exists() for marker in markers] == [False] * 4 + [True] * 4


@pytest.mark.parametrize(("restarts", "requeued"), [("0", True), ("4", True), ("5", False), ("9", False)])
def test_run_sbatch_stops_requeueing_at_the_cap(cluster, tmp_path, restarts, requeued):
    task_list, run = _run_list(tmp_path)
    run.mkdir(parents=True)
    result = _run_sbatch(
        cluster, tmp_path, "run.sbatch", [task_list],
        SRUN_STUB='touch "$RUN/REQUEUE"; exit 1', RUN=run.as_posix(), SLURM_RESTART_COUNT=restarts,
    )
    assert ("scontrol requeue 5" in _calls(cluster)) is requeued
    assert result.returncode == (0 if requeued else 1)
    assert ("already requeued" in result.stderr and "(limit 5)" in result.stderr) is not requeued


@pytest.mark.parametrize(("restarts", "requeued"), [("4", True), ("5", False)])
def test_pack_stops_requeueing_at_the_cap(cluster, tmp_path, restarts, requeued):
    task_list = tmp_path / "tasks"
    task_list.write_text("bash -c 'exit 3'\n")
    result = _run_sbatch(cluster, tmp_path, "pack.sbatch", [task_list, 4], SLURM_RESTART_COUNT=restarts)
    assert ("scontrol requeue 5" in _calls(cluster)) is requeued
    assert result.returncode == (0 if requeued else 1)
    assert ("already requeued" in result.stderr) is not requeued


def test_requeue_cap_covers_the_longest_planned_run():
    from experiments.release import sweep

    arch, (width, depth) = "llama", sweep.PROTOCOL["variants"]["medium"]["targets"]["llama"]
    config = sweep.base_config("medium", "T", arch, "engine", width, depth, -8, 1)
    hours = (
        sweep._flops_per_token(arch, width, depth, config["seq"], config["vocab"], 0) * config["tokens"]
        / (4 * config["nodes"] * sweep.PROTOCOL["peak_flops"] * sweep._assumed_mfu(arch, width)) / 3600
    )
    cap = int(subprocess.run(
        [shutil.which("bash"), "-c", 'source "$1"; echo $RELEASE_MAX_REQUEUES', "test", SLURM / "requeue.sh"],
        text=True, capture_output=True, check=True,
    ).stdout)
    jobs_at_a_third_of_the_assumed_mfu = 3 * hours / 11.8
    assert cap + 1 >= jobs_at_a_third_of_the_assumed_mfu + 2    # two spare requeues for preemption and node failures


@pytest.mark.parametrize("ranks", [1, 4])    # 4: a release config, whose torchrun the finished path does not start
@pytest.mark.parametrize("finished", [True, False])
def test_run_sbatch_skips_a_completed_run_and_drops_only_a_finished_runs_checkpoint(cluster, tmp_path, finished, ranks):
    task_list, run = _run_list(tmp_path, ranks_per_node=ranks)
    (run / "ckpt" / "step_10").mkdir(parents=True)    # left by a kill between final.json and the pruning
    (run / "final.json").write_text(json.dumps({"diverged": None if finished else 3}))
    result = _run_sbatch(cluster, tmp_path, "run.sbatch", [task_list], SRUN_STUB="exit 9", RUN=run.as_posix())
    assert result.returncode == 0, result.stderr
    assert _calls(cluster) == []
    assert (run / "ckpt").exists() is not finished    # a diverged run keeps its checkpoint for inspection


def test_run_sbatch_prunes_a_bench_oom_final_json_like_the_trainer(cluster, tmp_path):
    task_list, run = _run_list(tmp_path)
    (run / "ckpt").mkdir(parents=True)
    (run / "final.json").write_text(json.dumps({"finished": False, "oom": True, "steps": 0}))    # no diverged field
    result = _run_sbatch(cluster, tmp_path, "run.sbatch", [task_list], SRUN_STUB="exit 9", RUN=run.as_posix())
    assert result.returncode == 0, result.stderr
    assert not (run / "ckpt").exists() and _calls(cluster) == []


def test_run_sbatch_fails_on_an_unreadable_final_json(cluster, tmp_path):
    task_list, run = _run_list(tmp_path)
    (run / "ckpt").mkdir(parents=True)
    (run / "final.json").write_text("{")
    result = _run_sbatch(cluster, tmp_path, "run.sbatch", [task_list], SRUN_STUB="exit 9", RUN=run.as_posix())
    assert result.returncode == 1 and "JSONDecodeError" in result.stderr
    assert (run / "ckpt").exists() and _calls(cluster) == []


@pytest.mark.parametrize("ranks", [1, 4])
def test_run_sbatch_starts_the_ranks_its_config_names(cluster, tmp_path, ranks):
    """Codex's case: torchrun started every GPU of the node whatever the config named, so a one-rank premise run met
    four ranks and its trainer refused the topology before publishing its evidence."""
    task_list, run = _run_list(tmp_path, ranks_per_node=ranks)
    _script(Path(cluster["env"]["PATH"].split(os.pathsep)[0]) / "srun", '#!/bin/bash\necho "srun $*" >>"$STUB_LOG"\n')
    result = _run_sbatch(cluster, tmp_path, "run.sbatch", [task_list], RUN=run.as_posix())
    assert result.returncode == 0, result.stderr
    [call] = [c for c in _calls(cluster) if c.startswith("srun")]
    assert f" --nproc_per_node={ranks} " in call, call


@pytest.mark.skipif(os.name == "nt", reason="SIGUSR1 is unavailable on Windows")
def test_usr1_to_the_batch_shell_checkpoints_requeues_and_the_rerun_finishes(cluster, tmp_path):
    """The real trainer behind the stub srun, through torchrun on CPU (one process, as on a one-GPU node)."""
    root = tmp_path / "root"
    _write_data(root, windows=1600)
    steps = 30
    cfg, config = _tiny_config(root, "usr1", tokens=steps * 8 * 128, eval_every=0)
    task_list = tmp_path / "configs.list"
    task_list.write_text(f"{config.as_posix()}\n")
    run = root / "runs" / cfg.name
    stub = (    # the stub interpreter (`_fake_env_sh`): its registry admits the tiny config
        f'exec "{Path(sys.executable).as_posix()}" -m torch.distributed.run --nproc_per_node=1 --standalone --no-python '
        f'"{(tmp_path / "submit" / "release_python").as_posix()}" -m experiments.release.train {config.as_posix()}'
    )

    def submit(restarts):
        environment = {**cluster["env"], "SLURM_SUBMIT_DIR": str(tmp_path / "submit"), "SLURM_JOB_ID": "5",
                       "SLURM_JOB_NUM_NODES": "1", "SLURM_RESTART_COUNT": restarts, "SRUN_STUB": stub,
                       "PYTHONIOENCODING": "utf-8", "TINY_NAMES": ":".join(sorted(TINY))}
        slurm = _fake_env_sh(tmp_path / "submit", root) if restarts == "0" else tmp_path / "submit/experiments/release/slurm"
        return subprocess.Popen(
            [shutil.which("bash"), str(slurm / "run.sbatch"), str(task_list)],
            env=environment, text=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE, cwd=tmp_path,
        )

    first = submit("0")
    log = run / "log.jsonl"
    deadline = time.monotonic() + 120
    while not (log.exists() and '"kind": "train"' in log.read_text()):
        if first.poll() is not None or time.monotonic() > deadline:
            first.kill()
            pytest.fail(f"the trainer never logged a step: {first.communicate()}")
        time.sleep(0.05)
    first.send_signal(signal.SIGUSR1)    # Slurm's B:USR1 reaches only the batch shell, which is in `wait`
    _, stderr = first.communicate(timeout=120)
    assert first.returncode == 0, stderr[-2000:]
    stopped = _records(root, cfg.name, "ckpt")[-1]
    assert stopped["reason"] == "stop" and 0 < stopped["step"] < steps
    assert _calls(cluster) == ["scontrol requeue 5"]
    assert not (run / "final.json").exists() and not (run / "REQUEUE").exists()

    second = submit("1")
    _, stderr = second.communicate(timeout=300)
    assert second.returncode == 0, stderr[-2000:]
    assert json.loads((run / "final.json").read_text())["steps"] == steps
    assert _calls(cluster) == ["scontrol requeue 5"]    # the rerun resumed and finished: no second requeue
    assert [(row["reason"], row["step"]) for row in _records(root, cfg.name, "ckpt")] == [
        ("stop", stopped["step"]), ("final", steps),
    ]


def _pack(cluster, tmp_path, commands, index=0, **env):
    task_list = tmp_path / "tasks"
    task_list.write_text("".join(f"{command}\n" for command in commands))
    result = _run_sbatch(cluster, tmp_path, "pack.sbatch", [task_list, 4], SLURM_ARRAY_TASK_ID=str(index), **env)
    failed = tmp_path / "root" / "logs" / "tasks" / "failed.txt"
    return result, failed.read_text().splitlines() if failed.exists() else []


def test_pack_requeues_a_stopped_task_even_when_a_sibling_failed(cluster, tmp_path):
    result, failed = _pack(cluster, tmp_path, ["bash -c 'exit 0'", "bash -c 'exit 3'", "bash -c 'exit 7'"])
    assert result.returncode == 0, result.stderr
    assert _calls(cluster) == ["scontrol requeue 5"]
    assert failed == ["3 exit 7"]    # the failure is recorded, not lost, and not mistaken for the stopped task


def test_pack_fails_without_a_requeue_when_only_failures_remain(cluster, tmp_path):
    result, failed = _pack(cluster, tmp_path, ["bash -c 'exit 0'", "bash -c 'exit 7'"])
    assert result.returncode == 1
    assert _calls(cluster) == []
    assert failed == ["2 exit 7"]


def test_pack_finishes_quietly_when_every_task_succeeds(cluster, tmp_path):
    result, failed = _pack(cluster, tmp_path, ["bash -c 'exit 0'", "bash -c 'exit 0'"])
    assert result.returncode == 0
    assert _calls(cluster) == [] and failed == []


def test_pack_errors_on_an_array_element_with_no_tasks(cluster, tmp_path):
    result, _ = _pack(cluster, tmp_path, ["bash -c 'exit 0'"], index=3)
    assert result.returncode == 1
    assert "no tasks for element 3" in result.stderr


def _sbatch_header(name):
    lines = (SLURM / name).read_text().splitlines()
    return dict(
        line.removeprefix("#SBATCH --").partition("=")[::2] for line in lines if line.startswith("#SBATCH --")
    )


def test_pack_takes_a_whole_node_like_run():
    pack, run = _sbatch_header("pack.sbatch"), _sbatch_header("run.sbatch")
    for key in ("ntasks-per-node", "cpus-per-task", "gres"):
        assert pack[key] == run[key]
    assert pack["cpus-per-task"] == "288"    # a booster node is 4 x 72 Grace cores and one task owns the node


def test_preprocess_runs_one_thread_per_tokenizer_worker():
    text = (SLURM / "preprocess.sbatch").read_text()
    assert "export TOKENIZERS_PARALLELISM=false RAYON_NUM_THREADS=1" in text
    assert text.index("export TOKENIZERS_PARALLELISM") < text.index("preprocess tokenize")
    assert '--workers "$(nproc)"' in text


@pytest.fixture
def module_stub(tmp_path):
    """Lmod as JSC ships it: `module load` reads variables it never set and puts the PyTorch module on PYTHONPATH."""
    path = tmp_path / "module.sh"
    path.write_text('module() { : "$LMOD_NEVER_SET"; export PYTHONPATH=/module/site; }\n')
    return path


def _source_env(cluster, tmp_path, module_stub, shell_options, report, **env):
    venv = tmp_path / "venv"
    (venv / "bin").mkdir(parents=True, exist_ok=True)
    return subprocess.run(
        [shutil.which("bash"), "-c", f"{shell_options}; source experiments/release/slurm/env.sh; {report}"],
        env={**cluster["env"], "BASH_ENV": str(module_stub), "RELEASE_ROOT": str(tmp_path / "root"),
             "RELEASE_VENV": str(venv), **env},
        text=True, capture_output=True, cwd=ROOT,
    )


def test_env_keeps_the_pythonpath_the_module_set_and_tolerates_nounset(cluster, tmp_path, module_stub):
    result = _source_env(
        cluster, tmp_path, module_stub, "set -euo pipefail",
        'echo "$PYTHONPATH"; [[ $- == *u* ]] && echo nounset-restored',
    )
    assert result.returncode == 0, result.stderr
    first, *rest = result.stdout.splitlines()
    assert first.endswith(":/module/site") and ROOT.name in first
    assert rest == ["nounset-restored"]


def test_env_leaves_nounset_off_when_the_caller_had_it_off(cluster, tmp_path, module_stub):
    result = _source_env(cluster, tmp_path, module_stub, "set -e", "[[ $- != *u* ]] && echo off")
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "off"


def test_env_gives_srun_the_cpus_of_the_job(cluster, tmp_path, module_stub):
    inside = _source_env(
        cluster, tmp_path, module_stub, "set -eu", 'echo "$SRUN_CPUS_PER_TASK"', SLURM_CPUS_PER_TASK="72"
    )
    outside = _source_env(cluster, tmp_path, module_stub, "set -eu", 'echo "${SRUN_CPUS_PER_TASK-unset}"')
    assert inside.stdout.strip() == "72", inside.stderr
    assert outside.stdout.strip() == "unset", outside.stderr


@pytest.fixture
def cluster_with_venv(cluster, tmp_path):
    return _with_venv(cluster, tmp_path)


@pytest.fixture
def launchable(cluster_with_venv):
    """The stub cluster with the gate table's not-yet-built inputs cleared: the stages may launch."""
    cluster_with_venv["env"]["CLEAR_PENDING"] = "1"
    return cluster_with_venv


def _with_venv(cluster, tmp_path):
    """The stub cluster plus a venv whose python is this interpreter, and a module stub that does nothing."""
    venv = tmp_path / "venv"
    (venv / "bin").mkdir(parents=True)
    # Windows python writes CRLF, which the scripts' readarray would keep: strip it as a Linux interpreter never adds it
    python = Path(sys.executable).as_posix()
    # with CLEAR_PENDING set (the `launchable` fixture), every release module runs real with the gate table's
    # not-yet-built inputs cleared; without it, as shipped
    clear = ("import dataclasses, runpy, sys, warnings; warnings.filterwarnings('ignore', category=RuntimeWarning, "
             "module='runpy'); from experiments.release import gates; gates.GATES = {k: "
             "dataclasses.replace(g, pending=None) for k, g in gates.GATES.items()}; module = sys.argv[1]; "
             "sys.argv = sys.argv[1:]; gates.main(sys.argv[1:]) if module == gates.__name__ else "
             "runpy.run_module(module, run_name='__main__', alter_sys=True)")
    _script(venv / "bin" / "python", "#!/bin/bash\n"
            f"if [[ $1 == -m && $2 == experiments.release.* && -n ${{CLEAR_PENDING:-}} ]]; then shift; "
            f"set -- -c \"{clear}\" \"$@\"; fi\n"
            f"\"{python}\" \"$@\" > >(sed 's/\\r$//')\nstatus=$?\nwait\nexit $status\n")
    quiet = tmp_path / "quiet.sh"
    quiet.write_text("module() { :; }\n")
    (tmp_path / "root" / "data").mkdir(parents=True)
    (tmp_path / "root" / "data" / "manifest.json").write_text('{"splits": {}}')    # tokenized, no shards
    cluster["env"].update(
        BASH_ENV=str(quiet), RELEASE_ROOT=str(tmp_path / "root"), RELEASE_VENV=str(venv), ACCOUNT="proj",
        PYTHONIOENCODING="utf-8",
    )
    return cluster


@pytest.mark.parametrize(
    "script",
    [["stage1a.sh"], ["stage1b.sh"], ["advance.sh", "--variant", "small"]],
)
def test_stage_scripts_submit_repository_relative_paths_from_any_subdirectory(cluster_with_venv, launchable, tmp_path, script):
    if script[0] == "advance.sh":
        _calibrate(tmp_path / "root")
    result = subprocess.run(
        [shutil.which("bash"), str(SLURM / script[0]), *script[1:]],
        env=cluster_with_venv["env"], text=True, capture_output=True, cwd=ROOT / "experiments",
    )
    assert result.returncode == 0, result.stderr[-2000:]    # the sbatch stub refuses a script path that does not exist
    calls = [line for line in _calls(cluster_with_venv) if line.startswith("sbatch")]
    assert [call for call in calls if "--array=" in call]
    assert _concurrent_nodes(calls) <= sweep.MAX_NODES


def _calibrate(root):
    """Stage 1b's calibration of every benchmarked shape (`sweep.bench_configs`), at its least benchmarked micro-batch
    (stage 1b takes the greatest that fits, the estimate; the least makes calibration change the runs)."""
    bench, shapes = sweep.bench_configs(root), {}
    for c in bench:
        key = sweep.shape_key(c)
        shapes[key] = min(c["micro_seqs"], shapes.get(key, c["micro_seqs"]))
    (root / "calibration").mkdir()
    (root / "calibration" / "micro.json").write_text(json.dumps(    # current: the benchmark runs as they are now
        {"inputs": sweep.inputs_hash(root, [c["name"] for c in bench]), "shapes": shapes}))


def _option(call, name, default):
    return next((word.split("=", 1)[1] for word in call.split() if word.startswith(f"--{name}=")), default)


def _listed(call):
    """The run names a run.sbatch array submits: its list's lines from its offset, one per array index."""
    *_, path, offset = call.split()
    count = int(_option(call, "array", None).split("%")[0].removeprefix("0-")) + 1
    return [Path(line).stem for line in Path(path).read_text().split()[int(offset):int(offset) + count]]


def _premises(call):
    """Whether ``call`` submits premise runs (`preflight.sh` premise_jobs: a list named by its content)."""
    return "/premises-" in call


def _phase_arrays(calls):
    return [call for call in calls if "--array=" in call and not _premises(call)]


def _concurrent_nodes(calls):
    """The most nodes one submission's GPU jobs hold at once: the sum of throttle * nodes over its arrays and jobs."""
    total = 0
    for call in calls:
        if "check_env.sbatch" in call or "afterany:" in call:    # the environment job runs first; afterany: after the rest
            continue
        array = _option(call, "array", None)
        assert array is None or "%" in array, call
        total += int(_option(call, "nodes", "1")) * (int(array.split("%")[1]) if array else 1)
    return total


@pytest.mark.parametrize(
    ("jobs", "expected"),
    [
        ([(1, 100), (4, 10), (2, 3)], [2, 1, 1]), ([(2, 1), (1, 2), (4, 5)], [1, 2, 1]), ([(1, 3)], [3]), ([(8, 5)], [1]),
        ([(1, 1), (1, 100)], [1, 7]), ([(1, 2), (1, 2)], [2, 2]), ([(1, 100), (1, 1), (1, 7), (1, 2)], [3, 1, 2, 2]),
    ],
)
def test_array_throttles_share_the_node_cap(jobs, expected, monkeypatch):
    monkeypatch.setattr(sweep, "MAX_NODES", 8)
    assert sweep.array_throttles(jobs) == expected


def _array_jobs(*pairs):
    function = (SLURM / "preflight.sh").read_text().split("\narray_jobs() {", 1)[1]
    return subprocess.run(
        [shutil.which("bash"), "-c", f"release_python=({shlex.quote(sys.executable)})\narray_jobs() {{{function}\n"
         f"array_jobs {' '.join(pairs)}"],
        cwd=ROOT, text=True, capture_output=True,
    )


def test_array_jobs_refuse_jobs_that_cannot_run_at_once():
    result = _array_jobs("4:3", f"{sweep.MAX_NODES}:1")
    assert result.returncode == 1 and result.stdout == ""
    assert result.stderr == f"array_jobs: jobs of 4:3 {sweep.MAX_NODES}:1 (nodes:elements) need more than MAX_NODES={sweep.MAX_NODES} nodes at once\n"


@pytest.mark.parametrize("elements", [1, 999, 1000, 1001, 1002, 2002, 2003, 5000])
@pytest.mark.parametrize("limit", [1, 7, 1000, 1001])
def test_an_over_size_array_is_split_into_the_fewest_within_the_limit_covering_each_element_once(elements, limit):
    chunks = sweep.array_chunks(elements, limit)
    assert len(chunks) == -(-elements // limit)
    assert all(1 <= count <= limit for _, count in chunks)
    assert max(count for _, count in chunks) - min(count for _, count in chunks) <= 1
    assert [element for offset, count in chunks for element in range(offset, offset + count)] == list(range(elements))


def test_array_jobs_split_each_list_within_max_array_size_and_share_the_node_cap():
    limit = sweep.MAX_ARRAY_SIZE
    result = _array_jobs(f"1:{2 * limit + 1}", "2:3")
    assert result.returncode == 0, result.stderr
    arrays = [line.split() for line in result.stdout.splitlines()]
    assert [(i, nodes, offset, count) for i, nodes, offset, count, _ in arrays] == [
        ("0", "1", str(offset), str(count)) for offset, count in sweep.array_chunks(2 * limit + 1)
    ] + [("1", "2", "0", "3")]
    assert len(arrays) == 4 and all(int(count) <= limit for _, _, _, count, _ in arrays)
    assert sum(int(nodes) * int(throttle.removeprefix("%")) for _, nodes, _, _, throttle in arrays) <= sweep.MAX_NODES


def test_advance_merges_a_phase_into_one_array_per_node_count(cluster_with_venv, launchable, tmp_path):
    _calibrate(tmp_path / "root")
    result, calls = _login(cluster_with_venv, ["advance.sh", "--variant", "small"])
    assert result.returncode == 0, result.stderr[-2000:]
    arrays = _phase_arrays(calls)
    nodes = [_option(call, "nodes", "1") for call in arrays]
    assert len(nodes) == len(set(nodes))
    premised = [call for call in calls if _premises(call)]    # the grid's engine runs read the premise runs first
    expected = {c["name"] for stage in ("W", "L", "D", "P")
                for c in sweep.generate("small", stage, "premises", tmp_path / "root" / "runs")}
    assert expected and sorted(name for call in premised for name in _listed(call)) == sorted(expected)
    assert all(_option(call, "dependency", "") == "afterany:" + ":".join(["4242"] * len(premised)) for call in arrays)
    grid = [c for stage in ("W", "L", "D", "P") for c in sweep.generate("small", stage, "grid", tmp_path / "root" / "runs")]
    assert sorted(set(nodes)) == sorted({str(c["nodes"]) for c in grid})
    listed = [name for call in arrays for name in _listed(call)]
    assert sorted(listed) == sorted(c["name"] for c in grid)    # every run once, in the array of its node count
    for call in arrays:
        assert len(_listed(call)) == len(Path(call.split()[-2]).read_text().split())    # the whole list: it fits
    assert _concurrent_nodes(calls) <= sweep.MAX_NODES
    assert "--dependency=afterany:" + ":".join(["4242"] * len(arrays)) in calls[-1]    # the follow-up


def test_advance_splits_a_phase_beyond_max_array_size_into_arrays_covering_each_run_once(cluster_with_venv, launchable, tmp_path):
    root = tmp_path / "root"
    _calibrate(root)
    for key in ("grid", "extend"):    # seed 1's landscapes done: the seeds phase is due
        (due,) = [due for due in advance.BASE if due.key == key]
        write_planted(root, advance.expected(due, "small", root))
    (seeds,) = [due for due in advance.BASE if due.key == "seeds"]
    expected = advance.expected(seeds, "small", root)
    assert len([c for c in expected if c["nodes"] == 1]) > sweep.MAX_ARRAY_SIZE    # gate 2.1's compared seeds
    result, calls = _login(cluster_with_venv, ["advance.sh", "--variant", "small"])
    assert result.returncode == 0, result.stderr[-2000:]
    arrays = _phase_arrays(calls)
    assert all(len(_listed(call)) <= sweep.MAX_ARRAY_SIZE for call in arrays)
    assert len([call for call in arrays if _option(call, "nodes", "1") == "1"]) == len(sweep.array_chunks(
        len([c for c in expected if c["nodes"] == 1])
    ))
    listed = [name for call in arrays for name in _listed(call)]
    assert sorted(listed) == sorted(c["name"] for c in expected)    # every run exactly once
    premised = [call for call in calls if _premises(call)]    # the phase's arrays run after these, at once
    assert _concurrent_nodes(premised) <= sweep.MAX_NODES
    assert _concurrent_nodes([re.sub(r" --dependency=\S+", "", call) for call in arrays]) <= sweep.MAX_NODES
    assert "--dependency=afterany:" + ":".join(["4242"] * len(arrays)) in calls[-1]    # the follow-up waits on every one


def test_advance_submits_gate_21s_due_later_look_through_the_sweep_cli(cluster_with_venv, launchable, tmp_path, monkeypatch):
    """The carried lr's test loss alternates ±0.5 over the compared seeds at the target widths: the Engine's regret is
    not shown at look 0, so look 1 is due. advance.sh generates it with the shipped sweep CLI (phase w-seeds) and
    submits exactly its runs."""
    root = tmp_path / "root"
    monkeypatch.setenv("RELEASE_ROOT", str(root))
    _calibrate(root)
    carried = {}
    while True:
        state, due, reason, _ = advance.decide(root, "small")
        assert state == "submit", reason
        if due.key.startswith("w-"):
            break
        if due.key == "seeds":
            rows = [row for row in sweep._results(root / "runs") if sweep.in_variant("small", row)]
            carried = {arch: analyze.carried_lr(rows, arch) for arch in sweep.ARCHS}
        for config in advance.expected(due, "small", root):
            result = planted_result(config)
            if (config["stage"] == "W" and config["arm"] == "engine" and config["seed"] > 1
                    and config["width"] in analyze.target_widths(config["arch"])
                    and config["log2_lr"] == carried.get(config["arch"])):
                result["test_loss"] += 0.5 * (-1) ** config["seed"]
            write_run(root, config, **result)
    assert due.key == "w-1" and due.phase == "w-seeds-1"
    expected = advance.expected(due, "small", root)
    assert expected
    result, calls = _login(cluster_with_venv, ["advance.sh", "--variant", "small"])
    assert result.returncode == 0, result.stderr[-2000:]
    listed = [name for call in _phase_arrays(calls) for name in _listed(call)]
    assert sorted(listed) == sorted(c["name"] for c in expected)


def _queue(cluster_with_venv, tmp_path, ids, elements=None):
    """squeue as the user's jobs: `%F` lists the array base ids, `%A` the per-element ids (`elements`, default the same)."""
    elements = ids if elements is None else elements
    bases, per_element = " ".join(ids), " ".join(elements)
    _script(
        tmp_path / "bin" / "squeue",
        f"#!/bin/bash\nif [[ $* == *'-o %F'* ]]; then printf '%s\\n' {bases}; else printf '%s\\n' {per_element}; fi\n",
    )
    cluster_with_venv["env"]["USER"] = "me"


def test_advance_while_the_phase_runs_arms_one_follow_up(cluster_with_venv, launchable, tmp_path):
    _calibrate(tmp_path / "root")
    log = tmp_path / "root" / "advance" / "log.jsonl"
    log.parent.mkdir()
    log.write_text(json.dumps({"kind": "phase", "variant": "small", "phase": "grid", "jobs": ["77"]}) + "\n")
    _queue(cluster_with_venv, tmp_path, ["77"])
    result, calls = _login(cluster_with_venv, ["advance.sh", "--variant", "small"])
    assert result.returncode == 0, result.stderr[-2000:]
    assert len(calls) == 1 and "--dependency=afterany:77" in calls[0] and "--wrap=" in calls[0]
    assert json.loads(log.read_text().splitlines()[-1]) == {"kind": "followup", "variant": "small", "phase": "grid", "jobs": ["4242"]}
    _queue(cluster_with_venv, tmp_path, ["77", "4242"])    # the follow-up just armed is queued: no second one
    result, again = _login(cluster_with_venv, ["advance.sh", "--variant", "small"])
    assert result.returncode == 0, result.stderr[-2000:]
    assert again == calls


def test_advance_retry_clears_stopped_and_resubmits_only_the_missing_runs(cluster_with_venv, launchable, tmp_path):
    root = tmp_path / "root"
    _calibrate(root)
    grid = [c for stage in ("W", "L", "D", "P") for c in sweep.generate("small", stage, "grid", root / "runs")]
    done = root / "runs" / grid[0]["name"]
    done.mkdir(parents=True)
    (done / "config.json").write_text(json.dumps(grid[0]))
    (done / "final.json").write_text(json.dumps({**grid[0], "config": grid[0], "finished": True, "val_loss": 1.0}))
    (root / "advance").mkdir()
    (root / "advance" / "log.jsonl").write_text(json.dumps({"kind": "phase", "variant": "small", "phase": "grid", "jobs": ["77"]}) + "\n")
    _queue(cluster_with_venv, tmp_path, [])
    result, calls = _login(cluster_with_venv, ["advance.sh", "--variant", "small"])
    assert result.returncode == 1 and calls == []
    assert "missing run" in (root / "advance" / "STOPPED").read_text()
    result, calls = _login(cluster_with_venv, ["advance.sh", "--variant", "small", "--retry"])
    assert result.returncode == 0, result.stderr[-2000:]
    assert not (root / "advance" / "STOPPED").exists()
    listed = [name for call in _phase_arrays(calls) for name in _listed(call)]
    assert sorted(listed) == sorted(c["name"] for c in grid[1:])


def _flaky_squeue(tmp_path, failures):
    """A squeue that fails its first `failures` calls with a slurmctld error, then lists no jobs."""
    counter = tmp_path / "squeue.count"
    _script(
        tmp_path / "bin" / "squeue",
        f'#!/bin/bash\ncount=$(cat "{counter}" 2>/dev/null || echo 0)\necho $((count + 1)) >"{counter}"\n'
        f'((count < {failures})) && {{ echo "slurm_load_jobs error: Socket timed out" >&2; exit 1; }}\nexit 0\n',
    )


def _with_log(tmp_path):
    log = tmp_path / "root" / "advance" / "log.jsonl"
    log.parent.mkdir(parents=True)
    log.write_text(json.dumps({"kind": "phase", "variant": "small", "phase": "grid", "jobs": ["77"]}) + "\n")
    _calibrate(tmp_path / "root")


def _sleeps(cluster):
    return [call for call in _calls(cluster) if call.startswith("sleep")]


def test_a_failing_follow_up_leaves_stopped_with_the_error(cluster_with_venv, launchable, tmp_path):
    _with_log(tmp_path)
    _flaky_squeue(tmp_path, 99)
    cluster_with_venv["env"].update(USER="me", SLURM_JOB_ID="31", SLURM_SUBMIT_DIR=str(ROOT))
    result, _ = _login(cluster_with_venv, ["advance.sh", "--variant", "small"])
    assert result.returncode == 1 and "squeue failed 3 times" in result.stderr    # the Slurm log keeps the message
    stopped = (tmp_path / "root" / "advance" / "STOPPED").read_text()
    assert "follow-up 31 exited with status 1" in stopped and "squeue failed 3 times" in stopped
    assert "squeue failed 3 times" in (tmp_path / "root" / "advance" / "follow-up-small.err").read_text()    # per variant
    assert _sleeps(cluster_with_venv) == ["sleep 30", "sleep 30"]


def test_a_transient_squeue_failure_recovers(cluster_with_venv, launchable, tmp_path):
    _with_log(tmp_path)
    _flaky_squeue(tmp_path, 2)
    cluster_with_venv["env"].update(USER="me", SLURM_JOB_ID="31", SLURM_SUBMIT_DIR=str(ROOT))
    result, _ = _login(cluster_with_venv, ["advance.sh", "--variant", "small"])
    assert "squeue failed" not in result.stderr
    assert _sleeps(cluster_with_venv) == ["sleep 30", "sleep 30"]
    assert "follow-up 31 exited" not in (tmp_path / "root" / "advance" / "STOPPED").read_text()    # only the planner's reason


def test_a_failure_outside_a_job_writes_nothing(cluster_with_venv, launchable, tmp_path):
    _with_log(tmp_path)
    _flaky_squeue(tmp_path, 99)
    cluster_with_venv["env"]["USER"] = "me"
    result, _ = _login(cluster_with_venv, ["advance.sh", "--variant", "small"])
    assert result.returncode == 1 and "squeue failed 3 times" in result.stderr
    assert not (tmp_path / "root" / "advance" / "STOPPED").exists()
    assert not list((tmp_path / "root" / "advance").glob("follow-up*.err"))


def _collected(root, flag="FLAG (beats Engine by 0.02)"):
    """Stage 2 collected as `collect` writes it, its 2.4 verdict ``flag``: the summary and the verdicts launch reads."""
    output = root / "collect" / "2"
    output.mkdir(parents=True, exist_ok=True)
    statuses = {**{f"2.{i}": "PASS" for i in (1, 2, 3, 5)}, "2.4": flag.split()[0]}
    rows = {number: gates.row(number, "beta control" if number == "2.4" else "a", flag if number == "2.4" else "PASS")
            for number in sorted(statuses)}
    (output / "summary.md").write_text("".join(f"{row}\n" for row in rows.values()))
    (output / gates.VERDICTS).write_text(json.dumps({
        "inputs": gates.stage_inputs(root, "small"),
        "gates": {number: {"status": statuses[number], "row": row} for number, row in rows.items()}}))
    return output / "summary.md"


def _approve(root):
    """GO_MEDIUM approving Stage 2's current verdicts (their inputs' hash)."""
    (root / "GO_MEDIUM").write_text(gates.stage_inputs(root, "small"))


@pytest.mark.parametrize(("accepted", "passes"), [(None, False), ("current", True), ("stale", False)])
def test_stage3_accepts_a_2_4_flag_only_for_the_row_that_was_reviewed(cluster_with_venv, launchable, tmp_path, accepted, passes):
    root = tmp_path / "root"
    summary = _collected(root)
    _approve(root)
    command = f"grep '^| 2\\.4 ' \"{summary}\" > \"{root}/ACCEPT_2.4\""
    if accepted:
        subprocess.run([shutil.which("bash"), "-c", command], check=True)
    if accepted == "stale":
        _collected(root, "FLAG (beats Engine by 0.05)")    # re-collected after the review
    result, _ = _login(cluster_with_venv, ["advance.sh", "--variant", "medium"])
    assert result.returncode == 1
    if passes:
        assert "Stage 3 requires every" not in result.stderr and "calibration/micro.json" in result.stderr
    else:
        assert command in result.stderr


def test_stage3_refuses_without_explicit_go(cluster_with_venv, tmp_path):
    _collected(tmp_path / "root", "PASS")
    result, submitted = _login(cluster_with_venv, ["stage3.sh"])
    assert result.returncode == 1 and submitted == []
    approve = gates.stage_inputs(tmp_path / "root", "small")
    assert (f"Stage 3 requires explicit approval of Stage 2's current verdicts: printf '{approve}' > "
            f"{tmp_path / 'root' / 'GO_MEDIUM'}") in result.stderr


def test_stage1b_holds_every_gpu_job_until_the_environment_passes(cluster_with_venv):
    cluster_with_venv["env"]["STUB_SERIAL"] = "1"    # each job's id is its submission's number
    result, submitted = _login(cluster_with_venv, ["stage1b.sh"])
    assert result.returncode == 0, result.stderr[-2000:]
    ids = {call: str(number) for number, call in enumerate(submitted, 1)}
    assert "check_env.sbatch" in submitted[0] and "--dependency" not in submitted[0]
    assert len(submitted) > 2
    for call in submitted[1:]:
        assert _option(call, "dependency", "").split(",")[0] == "afterok:1", call    # the environment job's id
        assert "--kill-on-invalid-dep=yes" in call.split(), call
    (requeue,) = [call for call in submitted[1:] if "--signal=B:USR1@300" in call]
    bench = _phase_arrays(submitted[1:])
    premised = [call for call in submitted if _premises(call)]
    for call in premised:    # each on its runs' nodes: a premise run splits its batch as its four-node target does
        *_, path, _ = call.split()
        listed = {json.loads(Path(line).read_text())["nodes"] for line in Path(path).read_text().split()}
        assert listed == {int(_option(call, "nodes", None))}, call
    counts = list(dict.fromkeys(int(_option(call, "nodes", None)) for call in premised))
    assert len(counts) > 1 and max(counts) > 1
    groups = [[call for call in premised if int(_option(call, "nodes", None)) == nodes] for nodes in counts]
    for earlier, later in zip(groups, groups[1:]):    # one node count after another: their nodes never add up
        assert all(_option(call, "dependency", "") == "afterok:1,afterany:" + ":".join(ids[c] for c in earlier)
                   for call in later), later
    assert all(_option(call, "dependency", "") == "afterok:1" for call in groups[0])
    assert _option(requeue, "dependency", "") == "afterok:1,afterany:" + ":".join(ids[call] for call in bench)


@pytest.mark.parametrize("preflight_exit", ["0", "1"])
def test_pack_checks_the_gpu_environment_before_any_task(cluster, tmp_path, preflight_exit):
    marker = tmp_path / "ran"
    result, _ = _pack(cluster, tmp_path, [f"bash -c 'touch {marker.as_posix()}'"], PREFLIGHT_EXIT=preflight_exit)
    assert Path(f"{cluster['log']}.preflight").read_text().split() == [
        "-m", "experiments.release.check_env", "--preflight", "env", "--gpu",
    ]
    assert marker.exists() is (preflight_exit == "0")
    assert result.returncode == int(preflight_exit)
    if preflight_exit == "1":
        assert "PREFLIGHT FAIL: stub" in result.stderr and "no task started" in result.stderr
    assert _calls(cluster) == []    # a failed environment is never requeued


def test_env_container_route_loads_no_module_and_keeps_only_the_repository_on_pythonpath(cluster, tmp_path, module_stub):
    modules = tmp_path / "modules.log"
    module_stub.write_text(f'module() {{ echo "$*" >>{modules.as_posix()}; export PYTHONPATH=/module/site; }}\n')
    container = _source_env(
        cluster, tmp_path, module_stub, "set -eu", 'echo "$PYTHONPATH|$PYTHONNOUSERSITE"', RELEASE_CONTAINER="/c/release.sif",
        PYTHONPATH="/host/site",
    )
    assert container.returncode == 0, container.stderr
    assert container.stdout.strip() == f"{ROOT}|1"
    assert "load" not in modules.read_text()
    modules.unlink()
    host = _source_env(cluster, tmp_path, module_stub, "set -eu", 'echo "$PYTHONPATH"')
    assert "load Stages/2026 GCC OpenMPI PyTorch" in modules.read_text()
    assert host.stdout.strip().endswith("/module/site")


def test_shell_scripts_are_checked_out_with_unix_line_endings():
    attributes = (ROOT / ".gitattributes").read_text().split("\n")
    assert "*.sh text eol=lf" in attributes and "*.sbatch text eol=lf" in attributes


def _login(cluster_with_venv, script, *, drop=(), remove=None):
    """A stage script run on the login node (Slurm stubbed); returns its result and what it submitted."""
    environment = {key: value for key, value in cluster_with_venv["env"].items() if key not in drop}
    if remove is not None:
        (Path(environment["RELEASE_ROOT"]) / remove).unlink()
    result = subprocess.run(
        [shutil.which("bash"), str(SLURM / script[0]), *script[1:]],
        env=environment, text=True, capture_output=True, cwd=ROOT,
    )
    return result, [line for line in _calls(cluster_with_venv) if line.startswith("sbatch")]


@pytest.mark.parametrize(
    ("script", "changes", "message"),
    [
        (["stage1a.sh"], {"drop": ["ACCOUNT"]}, "ACCOUNT is not set: export ACCOUNT="),
        (["stage1b.sh"], {"drop": ["ACCOUNT"]}, "ACCOUNT is not set: export ACCOUNT="),
        (["advance.sh", "--variant", "small"], {"drop": ["ACCOUNT"]}, "ACCOUNT is not set: export ACCOUNT="),
        (["stage1a.sh"], {"drop": ["RELEASE_ROOT"]}, "RELEASE_ROOT is not set: export RELEASE_ROOT="),
        (["stage1b.sh"], {"drop": ["RELEASE_VENV"]}, "RELEASE_VENV is not set: export RELEASE_VENV="),
        (["stage1a.sh"], {"remove": "data/manifest.json"}, "no tokenized data in"),
        (["stage1b.sh"], {"remove": "data/manifest.json"}, "no tokenized data in"),
        (["advance.sh", "--variant", "small"], {}, "calibration/micro.json: run bash experiments/release/slurm/stage1b.sh"),
        (["advance.sh", "--variant", "medium"], {}, "Stage 3 requires"),    # Stage 2 comes first
    ],
)
def test_stage_scripts_fail_before_submitting_with_the_fix(cluster_with_venv, launchable, script, changes, message):
    result, submitted = _login(cluster_with_venv, script, **changes)
    assert result.returncode != 0
    assert message in result.stderr
    assert submitted == []
    assert not (Path(cluster_with_venv["env"]["RELEASE_ROOT"]) / "configs").exists()    # nothing was generated either


@pytest.mark.parametrize("variant", ["small", "medium"])
def test_advance_refuses_to_launch_while_a_gate_input_is_pending(cluster_with_venv, tmp_path, variant):
    """The real gate table: while gate 2.1's step part is not built, neither stage launches."""
    _calibrate(tmp_path / "root")
    if variant == "medium":    # past Stage 3's own checks: every Stage 2 gate passed and approved
        _collected(tmp_path / "root", "PASS")
        _approve(tmp_path / "root")
    result, submitted = _login(cluster_with_venv, ["advance.sh", "--variant", variant])
    assert result.returncode != 0 and f"no launch: gate 2.1: {gates.STEP_PENDING}" in result.stderr
    assert submitted == [] and not (tmp_path / "root" / "configs").exists()


def test_stage_scripts_need_a_python_in_the_venv(cluster_with_venv):
    (Path(cluster_with_venv["env"]["RELEASE_VENV"]) / "bin" / "python").unlink()
    result, submitted = _login(cluster_with_venv, ["stage1a.sh"])
    assert result.returncode != 0 and "run bash experiments/release/slurm/setup_env.sh" in result.stderr
    assert submitted == []


def test_dry_runs_do_not_need_an_account(cluster_with_venv):
    result, submitted = _login(cluster_with_venv, ["stage1a.sh", "--dry-run"], drop=["ACCOUNT"])
    assert result.returncode == 0, result.stderr[-2000:]
    assert submitted == []


@pytest.mark.parametrize("script", ["run.sbatch", "pack.sbatch"])
def test_batch_jobs_name_a_missing_task_list(cluster, tmp_path, script):
    result = _run_sbatch(cluster, tmp_path, script, [tmp_path / "missing.list"])
    assert result.returncode == 1
    assert "task list not found" in result.stderr and "missing.list" in result.stderr


@pytest.mark.parametrize("script", ["run.sbatch", "pack.sbatch"])
def test_batch_jobs_stop_at_a_failing_env_sh(cluster, tmp_path, script):
    task_list, _ = _run_list(tmp_path)
    submit = tmp_path / "submit"
    slurm = _fake_env_sh(submit, tmp_path / "root")
    (slurm / "env.sh").write_text('echo "env broke" >&2\nreturn 1\n')
    result = subprocess.run(
        [shutil.which("bash"), str(slurm / script), str(task_list)], text=True, capture_output=True, cwd=tmp_path,
        env={**cluster["env"], "SLURM_SUBMIT_DIR": str(submit), "SLURM_JOB_ID": "5", "SLURM_JOB_NUM_NODES": "2"},
    )
    assert result.returncode == 1 and result.stderr.strip() == "env broke"
    assert _calls(cluster) == []


def test_compute_jobs_are_offline_and_the_login_node_is_not(cluster, tmp_path, module_stub):
    report = 'echo "${HF_HUB_OFFLINE-unset} ${TRANSFORMERS_OFFLINE-unset} ${HF_DATASETS_OFFLINE-unset}"'
    inside = _source_env(cluster, tmp_path, module_stub, "set -eu", report, SLURM_JOB_ID="5", SLURM_SUBMIT_DIR=str(ROOT))
    outside = _source_env(cluster, tmp_path, module_stub, "set -eu", report)
    assert inside.stdout.strip() == "1 1 1", inside.stderr
    assert outside.stdout.strip() == "unset unset unset", outside.stderr


def test_env_stages_the_p06_inputs_where_prefetch_fills_them(cluster, tmp_path, module_stub):
    report = 'echo "$HF_HOME|$TE_DATA|$TE_BASES"'
    expected = "|".join(str(path) for path in staged_inputs(tmp_path / "root").values())
    inside = _source_env(cluster, tmp_path, module_stub, "set -eu", report, SLURM_JOB_ID="5", SLURM_SUBMIT_DIR=str(ROOT),
                         HF_HOME="/opt/cache/huggingface", TE_DATA="/opt/data")
    outside = _source_env(cluster, tmp_path, module_stub, "set -eu", report)
    assert inside.stdout.strip() == outside.stdout.strip() == expected, inside.stderr + outside.stderr
    assert str(tmp_path / "root" / "data") not in expected    # the release token directory is never the P0.6 one


def _logged_phase(root, jobs):
    (root / "advance").mkdir(exist_ok=True)
    (root / "advance" / "log.jsonl").write_text(json.dumps({"kind": "phase", "variant": "small", "phase": "grid", "jobs": jobs}) + "\n")


def test_advance_matches_the_logged_array_base_id_not_the_running_elements(cluster_with_venv, launchable, tmp_path):
    root = tmp_path / "root"
    _calibrate(root)
    _logged_phase(root, ["77"])
    _queue(cluster_with_venv, tmp_path, ["77"], elements=["88", "89"])    # elements running, the base record gone from %A
    result, calls = _login(cluster_with_venv, ["advance.sh", "--variant", "small"])
    assert result.returncode == 0 and not (root / "advance" / "STOPPED").exists(), result.stderr[-2000:]
    assert len(calls) == 1 and "--dependency=afterany:77" in calls[0]


def test_advance_records_each_array_as_it_is_submitted(cluster_with_venv, launchable, tmp_path):
    root = tmp_path / "root"
    _calibrate(root)
    _script(
        tmp_path / "bin" / "sbatch",
        '#!/bin/bash\nn=$(($(grep "^sbatch" "$STUB_LOG" | grep -vc /premises-) + 1))\necho "sbatch $*" >>"$STUB_LOG"\n'
        '[[ $* != */premises-* ]] || { echo 4999; exit 0; }\n'
        '(($n < 2)) || { echo "sbatch: error" >&2; exit 1; }\necho 500$n\n',
    )
    result, calls = _login(cluster_with_venv, ["advance.sh", "--variant", "small"])
    assert result.returncode != 0 and len([call for call in calls if not _premises(call)]) == 2
    records = [json.loads(line) for line in (root / "advance" / "log.jsonl").read_text().splitlines()]
    assert records == [{"kind": "phase", "variant": "small", "phase": "grid", "jobs": ["5001"]}]


def test_advance_dry_run_failure_leaves_no_stopped_file(cluster_with_venv, tmp_path):
    root = tmp_path / "root"
    _calibrate(root)
    _logged_phase(root, ["77"])
    _queue(cluster_with_venv, tmp_path, [])
    result, calls = _login(cluster_with_venv, ["advance.sh", "--variant", "small", "--dry-run"])
    assert result.returncode == 1 and calls == [] and "missing run" in result.stdout
    assert not (root / "advance" / "STOPPED").exists()


def test_advance_aborts_when_squeue_fails(cluster_with_venv, launchable, tmp_path):
    root = tmp_path / "root"
    _calibrate(root)
    _logged_phase(root, ["77"])
    _script(tmp_path / "bin" / "squeue", "#!/bin/bash\nexit 1\n")
    cluster_with_venv["env"]["USER"] = "me"
    result, calls = _login(cluster_with_venv, ["advance.sh", "--variant", "small"])
    assert result.returncode == 1 and calls == []
    assert "squeue failed" in result.stderr and not (root / "advance" / "STOPPED").exists()


def test_advance_without_squeue_fails_naming_it_instead_of_stopping_on_a_missing_run(cluster_with_venv, launchable, tmp_path):
    root = tmp_path / "root"
    _calibrate(root)
    _logged_phase(root, ["77"])
    result, calls = _login(cluster_with_venv, ["advance.sh", "--variant", "small"])    # the stub cluster has no squeue
    assert result.returncode == 1 and calls == []
    assert "squeue is not on PATH" in result.stderr and not (root / "advance" / "STOPPED").exists()


def test_advance_follow_up_writes_stopped_with_the_failing_command(cluster_with_venv, launchable, tmp_path):
    root = tmp_path / "root"
    _calibrate(root)
    _logged_phase(root, ["77"])
    _script(tmp_path / "bin" / "squeue", "#!/bin/bash\nexit 0\n")
    _script(tmp_path / "bin" / "sbatch", "#!/bin/bash\nexit 3\n")    # re-arming the follow-up fails
    cluster_with_venv["env"].update(USER="me", SLURM_JOB_ID="900", SLURM_SUBMIT_DIR=str(ROOT))
    result, _ = _login(cluster_with_venv, ["advance.sh", "--variant", "small", "--retry"])
    assert result.returncode != 0
    stopped = (root / "advance" / "STOPPED").read_text()
    assert "follow-up 900 exited with status 3" in stopped and "sbatch" in stopped


@pytest.fixture(scope="module")
def stage1a_dry_run(tmp_path_factory):
    path = tmp_path_factory.mktemp("stage1a")
    cluster = _with_venv(_cluster(path), path)
    result, _ = _login(cluster, ["stage1a.sh", "--dry-run"])
    assert result.returncode == 0, result.stderr[-2000:]
    env = cluster["env"]
    tasks = Path(env["RELEASE_ROOT"]) / "configs" / "small" / "stage1a.tasks"
    return result.stdout, tasks, env


def test_stage1a_queues_one_coord_chain_per_model_and_no_bare_coord_run(stage1a_dry_run):
    _, task_file, env = stage1a_dry_run
    tasks = task_file.read_text().splitlines()
    python = shlex.quote(f"{env['RELEASE_VENV']}/bin/python")
    assert [task for task in tasks if "experiments.release.train" not in task] == [
        f"bash experiments/release/slurm/coord_chain.sh {arch} {env['RELEASE_ROOT']}/coord {python}"
        for arch in ("llama", "deepseek")]


def test_stage1a_trainers_run_the_topology_their_configs_name(stage1a_dry_run, monkeypatch):
    """pack.sbatch starts each stage1a trainer as one process on one node (no torchrun): every config it queues names
    that topology, so the trainer's check admits it."""
    _, task_file, _ = stage1a_dry_run
    tasks = task_file.read_text().splitlines()
    configs = [shlex.split(task)[-1] for task in tasks if "experiments.release.train" in task]
    assert configs
    monkeypatch.setenv("SLURM_JOB_NUM_NODES", "1")
    monkeypatch.delenv("LOCAL_WORLD_SIZE", raising=False)
    for config in configs:
        assert train.topology(RunConfig.load(config), 1) is None


def _chain(tmp_path, code):
    """coord_chain.sh llama on a stub python that logs its arguments, writes the --out file it is given and exits
    ``code``."""
    log = tmp_path / "python.log"
    stub = _script(tmp_path / "stub_python", "\n".join([
        "#!/bin/bash",
        f'echo "$*" >>{shlex.quote(str(log))}',
        "while (( $# )); do",
        '    [[ $1 == --out ]] && mkdir -p "$(dirname "$2")" && echo "{}" >"$2"',
        "    shift",
        "done",
        f"exit {code}",
        "",
    ]))
    result = subprocess.run(
        [shutil.which("bash"), str(SLURM / "coord_chain.sh"), "llama", str(tmp_path / "coord"), str(stub)],
        text=True, capture_output=True, cwd=ROOT,
    )
    return result, log.read_text().splitlines()


@pytest.mark.parametrize("code", [0, 1])
def test_coord_chain_runs_the_registered_gate_and_exits_with_its_status(tmp_path, code):
    result, calls = _chain(tmp_path, code)
    assert result.returncode == code, result.stderr
    assert calls == [f"-m experiments.release.coord --arch llama --gate --out {tmp_path / 'coord'}/llama.json"]


def _chain_task(tmp_path, stub_body, directory):
    """The stage1a task line for llama, started as pack.sbatch starts a task (`setsid bash -c "exec $command"`, its own
    process group), on a stub python made of ``stub_body``; (process, stub log)."""
    log = tmp_path / "python.log"
    stub = _script(tmp_path / "stub_python", "\n".join([
        "#!/bin/bash",
        f"{{ printf '%s|' \"$CHAIN_MARK\"; printf '[%s]' \"$@\"; echo; }} >>{shlex.quote(str(log))}",
        stub_body,
        'while (( $# )); do [[ $1 == --out ]] && mkdir -p "$(dirname "$2")" && echo "{}" >"$2"; shift; done',
        "",
    ]))
    prefix = f"env CHAIN_MARK=1 {shlex.quote(str(stub))}"
    command = f"bash experiments/release/slurm/coord_chain.sh llama {shlex.quote(str(directory))} {prefix}"
    process = subprocess.Popen([shutil.which("bash"), "-c", f"exec {command}"], text=True, cwd=ROOT,
                               stdout=subprocess.PIPE, stderr=subprocess.PIPE, start_new_session=True)
    return process, log


def test_coord_chain_passes_every_argument_intact_through_pack_sbatchs_exec_and_a_multi_word_prefix(tmp_path):
    directory = tmp_path / "a dir" / "coord"
    process, log = _chain_task(tmp_path, "", directory)
    _, stderr = process.communicate(timeout=60)
    assert process.returncode == 0, stderr
    assert log.read_text().splitlines() == [
        f"1|[-m][experiments.release.coord][--arch][llama][--gate][--out][{directory}/llama.json]"]


def test_coord_chain_exits_three_when_its_process_group_gets_usr1(tmp_path):
    """pack.sbatch's time-limit signal: the chain must report a requeue, not the stub's signal death."""
    process, log = _chain_task(tmp_path, "sleep 60", tmp_path / "coord")
    deadline = time.time() + 30
    while not log.exists() and time.time() < deadline:
        time.sleep(0.05)
    assert log.exists()
    os.killpg(process.pid, signal.SIGUSR1)
    process.communicate(timeout=30)
    assert process.returncode == 3
    assert len(log.read_text().splitlines()) == 1


def test_stage1a_tasks_are_each_packed_into_exactly_one_array_element(stage1a_dry_run):
    stdout, tasks, _ = stage1a_dry_run
    lines = [line for line in tasks.read_text().splitlines() if line.strip() and not line.startswith("#")]
    count, elements = (int(word) for word in re.search(r"(\d+) tasks in (\d+) array elements", stdout).groups())
    assert count == len(lines) and elements == -(-count // 4)
    packed = [command for index in range(elements) for _, command in commands(tasks, index, 4)]
    assert packed == lines
    assert commands(tasks, elements, 4) == []
    assert sum("coord_chain.sh" in command for command in packed) == 2
