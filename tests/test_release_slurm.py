"""CPU checks for release Slurm launch logic and environment probe wiring."""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import pytest

from experiments.release import check_env
from experiments.release.pack import commands, outcome

ROOT = Path(__file__).parents[1]
SLURM = ROOT / "experiments" / "release" / "slurm"


def test_pack_selects_non_comment_commands_by_array_chunk(tmp_path):
    task_file = tmp_path / "tasks"
    task_file.write_text("# heading\nfirst --x 1\n\n second\nthird\nfourth\n")
    assert commands(task_file, 1, 2) == [(5, "third"), (6, "fourth")]
    assert commands(task_file, 2, 2) == []


@pytest.mark.parametrize(
    ("codes", "expected"),
    [([0, 0], "done"), ([0, 3], "requeue"), ([3, 7], "failed")],
)
def test_pack_outcome_prioritizes_failure(codes, expected):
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

    class Derivation:
        issues = ()

    def fake_engine(config):
        seen.append(config)
        return object(), Derivation(), object()

    monkeypatch.setattr(check_env.arms, "_engine", fake_engine)
    llama = check_env._trace_arch("llama")
    deepseek = check_env._trace_arch("deepseek")
    assert (seen[0].width, seen[0].depth, seen[0].dims) == (1024, 16, {})
    assert (seen[1].width, seen[1].depth) == (1024, 4)
    assert seen[1].dims == check_env.DEEPSEEK_DIMS
    assert llama["issues"] == [] and llama["seconds"] >= 0
    assert deepseek["issues"] == [] and deepseek["seconds"] >= 0


def test_stage1b_submits_distributed_bench_and_requeue_jobs():
    script = (SLURM / "stage1b.sh").read_text()
    assert '--nodes="$nodes"' in script
    assert "experiments/release/slurm/run.sbatch \"$list\"" in script
    assert "--nodes=2 --time=00:20:00" in script
    assert "--signal=B:USR1@300" in script
    assert "smoke-requeue-n2.list" in script


def test_slurm_jobs_resolve_repository_from_submit_directory():
    run = (SLURM / "run.sbatch").read_text()
    check = (SLURM / "check_env.sbatch").read_text()
    assert 'source "${SLURM_SUBMIT_DIR:?}/experiments/release/slurm/env.sh"' in run
    assert 'source "${SLURM_SUBMIT_DIR:?}/experiments/release/slurm/env.sh"' in check
    assert 'source "$(dirname "$0")/env.sh"' not in run + check
