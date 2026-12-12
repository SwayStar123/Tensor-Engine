"""A run that selects a Lean test aborts without `lake` unless ``TE_REQUIRE_LEAN=0`` opts out: a box without Lean
never reports green."""
import os
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).parent.parent
LEAN_FILE = "tests/test_lean_differential_sinkhorn.py"     # any file of `requires_lean` tests


def collect(tmp_path, **env):
    path = str(Path(sys.executable).parent)
    assert shutil.which("lake", path=path) is None
    return subprocess.run([sys.executable, "-m", "pytest", "--collect-only", "-q", "-p", "no:cacheprovider",
                           f"--basetemp={tmp_path}", LEAN_FILE], cwd=ROOT, capture_output=True, text=True,
                          env={k: v for k, v in os.environ.items() if k != "TE_REQUIRE_LEAN"} | {"PATH": path} | env)


def test_a_lean_test_without_lake_aborts_the_run(tmp_path):
    done = collect(tmp_path)
    assert done.returncode == 4 and "`lake` is not on PATH" in done.stderr, done.stdout + done.stderr


def test_the_opt_out_skips_instead(tmp_path):
    done = collect(tmp_path, TE_REQUIRE_LEAN="0")
    assert done.returncode == 0, done.stdout + done.stderr
