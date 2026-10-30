"""Everything the tests need to run Lean: the `lake` subprocess helpers and the differential-test runner.

Skipping: a test (or module, as `pytestmark = requires_lean`) that calls lake carries `requires_lean`, which skips
it where the toolchain is not installed. `tests/conftest.py` derives the `lean` marker from it, so
`-m "not lean"` selects everything that does not need Lean.

Differential tests (`tests/test_lean_differential*.py`) run a `primcheck*` executable (the executable Lean ops
evaluated on Float) and compare its outputs with `tensor_engine.torch_ops`. Inputs and outputs cross the process
boundary bit-exactly (IEEE-754 binary64 bit patterns; protocol in `formal/PrimCheck/Parse.lean`). Usage:

    from tests.lean_runner import check, floats, randn, requires_lean, runner
    pytestmark = requires_lean

    @pytest.fixture(scope="module")
    def lean():
        return runner("primcheck_norm")

Building an executable is memoised per process (`build_exe`), so modules sharing an executable build it once.
"""
from __future__ import annotations

import contextlib
import functools
import os
import shutil
import struct
import subprocess
import tempfile
import time
from pathlib import Path

import pytest
import torch

FORMAL = Path(__file__).resolve().parent.parent / "formal"
TOL = 1e-12
LAKE = shutil.which("lake")
LEAN_SKIP_REASON = "Lean toolchain (lake) not installed"
requires_lean = pytest.mark.skipif(LAKE is None, reason=LEAN_SKIP_REASON)


@contextlib.contextmanager
def _build_lock():
    """xdist workers' `lake build`s share one tree and race on its object files, so one builds at a time; the lock is
    per test run, so a crashed run's lock blocks no later run."""
    run = os.environ.get("PYTEST_XDIST_TESTRUNUID")
    if run is None:
        yield
        return
    path = Path(tempfile.gettempdir()) / f"tensor-engine-lake-build-{run}.lock"
    while True:
        try:
            handle = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            break
        except FileExistsError:
            time.sleep(1)
    try:
        yield
    finally:
        os.close(handle)
        os.unlink(path)


def lake(*args: str, timeout: float | None = None) -> subprocess.CompletedProcess:
    """`lake <args>` in formal/ (text output)."""
    with _build_lock() if args[0] == "build" else contextlib.nullcontext():
        return subprocess.run([LAKE, *args], cwd=FORMAL, stdin=subprocess.DEVNULL, capture_output=True, text=True,
                              encoding="utf-8", timeout=timeout)


def lean_file(path: str | Path, *options: str) -> subprocess.CompletedProcess:
    """`lake env lean <options> <path>` in formal/: elaborate one file (path relative to formal/ or absolute)."""
    return lake("env", "lean", *options, str(path))


def run_lean_file(path: str | Path, input_text: str, timeout: float | None = None) -> subprocess.CompletedProcess:
    """Run a Lean file through ``lake env lean --run``, feeding text to its executable entry point."""
    return subprocess.run([LAKE, "env", "lean", "--run", str(path)], cwd=FORMAL, input=input_text,
                          capture_output=True, text=True, encoding="utf-8", timeout=timeout)


def failure(proc: subprocess.CompletedProcess) -> str:
    """The tails of a failed subprocess' output, for an assertion message."""
    return proc.stdout[-4000:] + proc.stderr[-4000:]


@functools.cache
def build_exe(exe_name: str) -> Path:
    """Build the lake executable `exe_name` (once per process) and return its path."""
    build = lake("build", exe_name)
    assert build.returncode == 0, failure(build)
    bin_dir = FORMAL / ".lake" / "build" / "bin"
    exe = bin_dir / f"{exe_name}.exe" if (bin_dir / f"{exe_name}.exe").exists() else bin_dir / exe_name
    assert exe.exists(), exe
    return exe


def run_exe(exe: Path, lines: list[str], timeout: float = 300) -> list[str]:
    """Feed `lines` to the executable (one query per line); one output line per query."""
    out = subprocess.run([str(exe)], input="\n".join(lines) + "\n", capture_output=True, text=True,
                         encoding="utf-8", timeout=timeout)
    assert out.returncode == 0, out.stderr
    answers = out.stdout.splitlines()
    assert len(answers) == len(lines), (len(answers), len(lines), out.stdout[-2000:])
    return answers


def floats(t) -> list[str]:
    """Tokens for a tensor (row-major) or a number: the decimal value of each float64's bit pattern."""
    values = t.reshape(-1).tolist() if isinstance(t, torch.Tensor) else [t]
    return [str(struct.unpack("<Q", struct.pack("<d", float(v)))[0]) for v in values]


def decode(line: str) -> torch.Tensor:
    return torch.tensor([struct.unpack("<d", struct.pack("<Q", int(b)))[0] for b in line.split()],
                        dtype=torch.float64)


@functools.cache
def runner(exe_name: str):
    """Build the executable and return run(cases) -> one flat output tensor per case (each case is its token
    list, op name first)."""
    exe = build_exe(exe_name)

    def run(cases: list[list[str]]) -> list[torch.Tensor]:
        lines = run_exe(exe, [" ".join(c) for c in cases], timeout=120)
        for line in lines:
            assert not line.startswith("error"), line
        return [decode(line) for line in lines]

    return run


def check(lean_out: list[torch.Tensor], refs: list[torch.Tensor], what: str, tol: float = TOL) -> None:
    """|lean - torch| <= tol * (1 + |torch|) elementwise, for every case."""
    worst = 0.0
    for i, (got, ref) in enumerate(zip(lean_out, refs, strict=True)):
        ref = ref.reshape(-1)
        assert got.shape == ref.shape, (what, i, got.shape, ref.shape)
        assert torch.isfinite(ref).all()
        err = ((got - ref).abs() / (1 + ref.abs())).max().item() if ref.numel() else 0.0
        assert err <= tol, f"{what} case {i}: Lean and torch_ops differ by {err:.3e} (> {tol})"
        worst = max(worst, err)
    print(f"{what}: {len(refs)} cases, max relative difference {worst:.2e}")


def randn(g, *shape, scale=1.0):
    return torch.randn(*shape, generator=g, dtype=torch.float64) * scale
