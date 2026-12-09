"""CPU checks for release Slurm launch logic and environment probe wiring."""

from __future__ import annotations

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
from experiments.release import check_env, sweep, train
from experiments.release.config import RunConfig
from experiments.release.pack import commands, outcome
from tests.test_release_train import TINY, _tiny_config, tiny_registry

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


def test_sourcing_env_writes_nothing(cluster, tmp_path, module_stub):
    result = _source_env(cluster, tmp_path, module_stub, "set -eu", "true", SLURM_JOB_ID="5", SLURM_SUBMIT_DIR=str(ROOT))
    assert result.returncode == 0, result.stderr
    assert not (tmp_path / "root").exists()


def test_pack_runs_the_element_at_the_arrays_offset(cluster, tmp_path):
    markers = [tmp_path / f"ran{i}" for i in range(8)]
    task_list = tmp_path / "tasks"
    task_list.write_text("".join(f"bash -c 'touch {marker.as_posix()}'\n" for marker in markers))
    result = _run_sbatch(cluster, tmp_path, "pack.sbatch", [task_list, 4, 1], SLURM_ARRAY_TASK_ID="0")
    assert result.returncode == 0, result.stderr
    assert [marker.exists() for marker in markers] == [False] * 4 + [True] * 4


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
    ("jobs", "expected"),
    [
        ([(1, 100), (4, 10), (2, 3)], [2, 1, 1]), ([(2, 1), (1, 2), (4, 5)], [1, 2, 1]), ([(1, 3)], [3]), ([(8, 5)], [1]),
        ([(1, 1), (1, 100)], [1, 7]), ([(1, 2), (1, 2)], [2, 2]), ([(1, 100), (1, 1), (1, 7), (1, 2)], [3, 1, 2, 2]),
    ],
)
def test_array_throttles_share_the_node_cap(jobs, expected, monkeypatch):
    monkeypatch.setattr(sweep, "MAX_NODES", 8)
    assert sweep.array_throttles(jobs) == expected


@pytest.mark.parametrize("elements", [1, 999, 1000, 1001, 1002, 2002, 2003, 5000])
@pytest.mark.parametrize("limit", [1, 7, 1000, 1001])
def test_an_over_size_array_is_split_into_the_fewest_within_the_limit_covering_each_element_once(elements, limit):
    chunks = sweep.array_chunks(elements, limit)
    assert len(chunks) == -(-elements // limit)
    assert all(1 <= count <= limit for _, count in chunks)
    assert max(count for _, count in chunks) - min(count for _, count in chunks) <= 1
    assert [element for offset, count in chunks for element in range(offset, offset + count)] == list(range(elements))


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


def test_stage_scripts_need_a_python_in_the_venv(cluster_with_venv):
    (Path(cluster_with_venv["env"]["RELEASE_VENV"]) / "bin" / "python").unlink()
    result, submitted = _login(cluster_with_venv, ["stage1a.sh"])
    assert result.returncode != 0 and "run bash experiments/release/slurm/setup_env.sh" in result.stderr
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


@pytest.fixture(scope="module")
def stage1a_dry_run(tmp_path_factory):
    path = tmp_path_factory.mktemp("stage1a")
    cluster = _with_venv(_cluster(path), path)
    result, _ = _login(cluster, ["stage1a.sh", "--dry-run"])
    assert result.returncode == 0, result.stderr[-2000:]
    env = cluster["env"]
    tasks = Path(env["RELEASE_ROOT"]) / "configs" / "small" / "stage1a.tasks"
    return result.stdout, tasks, env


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
