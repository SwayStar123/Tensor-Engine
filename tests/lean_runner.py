"""Everything the tests need to run Lean: the `lake` subprocess helpers and the differential-test runner.

A test (or module, as `pytestmark = requires_lean`) that calls lake carries `requires_lean`: where the toolchain is
not installed `tests/conftest.py` aborts the run, or skips the test under ``TE_REQUIRE_LEAN=0``.

Differential tests (`tests/test_lean_differential*.py`) run a `primcheck*` executable (the executable Lean ops
evaluated on Float) and compare its outputs with `tensor_engine.torch_ops`. Inputs and outputs cross the process
boundary bit-exactly (IEEE-754 binary64 bit patterns; protocol in `formal/PrimCheck/Parse.lean`). Usage:

    from tests.lean_runner import check, floats, lean, randn, requires_lean
    pytestmark = requires_lean
    PRIMCHECK = "primcheck_norm"

An executable is run by name (`execute`, `run_exe`) under the build lock, built first if it is missing: no run overlaps
a relink or `tools/lean_cache.py` emptying an unrecorded build (`primcheck_audit.coverage_build`), and an executable
another test's build removed is rebuilt, never run as gone.
"""
from __future__ import annotations

import contextlib
import functools
import json
import os
import re
import shutil
import struct
import subprocess
from pathlib import Path

import filelock
import pytest
import torch

FORMAL = Path(__file__).resolve().parent.parent / "formal"
TOL = 1e-12
LAKE = shutil.which("lake")
LEAN_SKIP_REASON = "Lean toolchain (lake) not installed"
requires_lean = pytest.mark.skipif(LAKE is None, reason=LEAN_SKIP_REASON)


def lean_required() -> bool:
    """Whether a missing `lake` aborts the run (the default) instead of skipping its Lean tests (`TE_REQUIRE_LEAN=0`)."""
    value = os.environ.get("TE_REQUIRE_LEAN", "1")
    if value not in ("0", "1"):
        raise pytest.UsageError(f"TE_REQUIRE_LEAN must be unset, 0 or 1, not {value!r}")
    return value == "1"


@functools.cache
def build_lock() -> filelock.FileLock:
    """The OS lock under `formal/.lake` (released if the process dies) held by every build of this checkout and every run
    of its executables: concurrent builds race on the tree's object files, and a build may remove an executable. One
    object per process, so a holder may take it again."""
    (FORMAL / ".lake").mkdir(exist_ok=True)
    return filelock.FileLock(FORMAL / ".lake" / "build.lock")


def lake(*args: str, timeout: float | None = None) -> subprocess.CompletedProcess:
    """`lake <args>` in formal/ (text output), a build under `build_lock`; `timeout` bounds the lock wait and the run
    each."""
    lock = build_lock().acquire(timeout=-1 if timeout is None else timeout) if args[0] == "build" \
        else contextlib.nullcontext()
    with lock:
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


# Lean's three standard axioms: `sorryAx` (an unfinished proof), `native_decide`'s (`Lean.ofReduceBool` or an auxiliary
# axiom) and any `axiom` declaration are outside them. A proof the tests accept depends on no others.
ALLOWED_AXIOMS = frozenset({"propext", "Classical.choice", "Quot.sound"})


def exe_path(exe_name: str) -> Path:
    bin_dir = FORMAL / ".lake" / "build" / "bin"
    return bin_dir / f"{exe_name}.exe" if os.name == "nt" else bin_dir / exe_name


_BUILT: set[str] = set()     # executables this process has built (`lake build` once: it brings a stale one up to date)


def execute(exe_name: str, text: str, timeout: float = 300) -> subprocess.CompletedProcess:
    """The lake executable ``exe_name`` run on ``text``, under `build_lock`: built first if this process has not built it
    or it is missing."""
    with build_lock():
        exe = exe_path(exe_name)
        if exe_name not in _BUILT or not exe.exists():
            build = lake("build", exe_name)
            assert build.returncode == 0 and exe.exists(), failure(build)
            _BUILT.add(exe_name)
        return subprocess.run([str(exe)], input=text, capture_output=True, text=True, encoding="utf-8",
                              timeout=timeout)


def run_exe(exe_name: str, lines: list[str], timeout: float = 300) -> list[str]:
    """Feed `lines` to the executable (one query per line); one output line per query."""
    out = execute(exe_name, "\n".join(lines) + "\n", timeout)
    assert out.returncode == 0, (out.returncode, out.stderr[-4000:])     # a negative code: killed by that signal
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
    """run(cases) -> one flat output tensor per case (each case is its token list, op name first)."""
    def run(cases: list[list[str]]) -> list[torch.Tensor]:
        queries = [" ".join(c) for c in cases]
        lines = run_exe(exe_name, queries, timeout=120)
        outs = []
        for query, line in zip(queries, lines, strict=True):
            assert not line.startswith("error"), line
            out = decode(line)
            out.primcheck_case = (exe_name, query, line)    # what `check` records once it has compared `out`
            outs.append(out)
        return outs

    return run


@pytest.fixture(scope="module")
def lean(request):
    return runner(request.module.PRIMCHECK)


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
    if directory := os.environ.get("TE_PRIMCHECK_CASES_DIR"):    # Coverage replays only checked outputs.
        for got in lean_out:
            if case := getattr(got, "primcheck_case", None):
                exe_name, query, answer = case
                with (Path(directory) / f"{exe_name}.jsonl").open("a", encoding="utf-8") as recorded:
                    recorded.write(json.dumps({"query": query, "answer": answer}) + "\n")


def primcheck_dispatch(source: str, function: str) -> dict[str, str]:
    """Name -> the term each `| "<name>" => pure (<term>)` arm of ``function`` in `formal/PrimCheck/<source>`
    evaluates (what a differential test compares with torch under that name), written entrywise as the claims state
    it: `reluVjp dy x` -> `Ops.reluVjp (dy i) (x i)`, `id x` -> `id (x i)`; a family's parameter (its
    `activations.Parameter.lean` binder) stays bare: `leakyRelu s x` -> `Ops.leakyRelu s (x i)`."""
    from tensor_engine.activations import ACTIVATIONS
    params = {a.parameter.lean for a in ACTIVATIONS.values() if a.parameter is not None}
    text = (FORMAL / "PrimCheck" / source).read_text(encoding="utf-8")
    body = text.split(f"\ndef {function} ", 1)[1].split("\n\n", 1)[0]
    out = {}
    for name, term in re.findall(r'\| "(\w+)" => pure \((.+)\)$', body, re.M):
        head, *args = term.split()
        entries = (a if a in params else f"({a} i)" for a in args)
        out[name] = " ".join([head if head == "id" else f"Ops.{head}", *entries])
    return out



def executed_activations(backward: bool = False) -> dict[str, str]:
    """Activation -> the Lean op `primcheck_elementwise` runs for it, forward or backward, families included
    (`primcheck_dispatch` of `activation` / `familyActivation`, or their `Vjp` forms)."""
    arms = ("activationVjp", "familyActivationVjp") if backward else ("activation", "familyActivation")
    return {name: term for arm in arms for name, term in primcheck_dispatch("Elementwise.lean", arm).items()}

def randn(g, *shape, scale=1.0):
    return torch.randn(*shape, generator=g, dtype=torch.float64) * scale
