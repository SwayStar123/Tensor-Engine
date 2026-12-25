"""Everything the tests need to run Lean: the `lake` subprocess helpers and the differential-test runner.

A test (or module, as `pytestmark = requires_lean`) that calls lake carries `requires_lean`: where the toolchain is
not installed `tests/conftest.py` aborts the run, or skips the test under ``TE_REQUIRE_LEAN=0``.

Differential tests (`tests/test_lean_differential*.py`) run a `primcheck*` executable (the executable Lean ops
evaluated on Float) and compare its outputs with `tensor_engine.torch_ops`. Inputs and outputs cross the process
boundary bit-exactly (IEEE-754 binary64 bit patterns; protocol in `formal/PrimCheck/Parse.lean`). Both sides
evaluate one real function in float64, so they agree to rounding: `check` holds each entry to the torch reference
program's derived bound (`tensor_engine.rounding_bound`, recorded by the `lean` fixture), taken once for each side
(premise: a Lean op rounds no worse than the reference program's steps). Usage:

    from tests.lean_runner import check, floats, lean, randn, requires_lean
    pytestmark = requires_lean
    PRIMCHECK = "primcheck_norm"

Building an executable is memoised per process (`build_exe`), so modules sharing an executable build it once.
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

from tensor_engine import rounding_bound

FORMAL = Path(__file__).resolve().parent.parent / "formal"
LAKE = shutil.which("lake")
LEAN_SKIP_REASON = "Lean toolchain (lake) not installed"
requires_lean = pytest.mark.skipif(LAKE is None, reason=LEAN_SKIP_REASON)


def lean_required() -> bool:
    """Whether a missing `lake` aborts the run (the default) instead of skipping its Lean tests (`TE_REQUIRE_LEAN=0`)."""
    value = os.environ.get("TE_REQUIRE_LEAN", "1")
    if value not in ("0", "1"):
        raise pytest.UsageError(f"TE_REQUIRE_LEAN must be unset, 0 or 1, not {value!r}")
    return value == "1"


def lake(*args: str, timeout: float | None = None) -> subprocess.CompletedProcess:
    """`lake <args>` in formal/ (text output); builds of one checkout are serialised (concurrent ones race on the tree's
    object files) by an OS lock under `formal/.lake`, released if the process dies; `timeout` bounds the lock wait and the run each."""
    if args[0] == "build":
        (FORMAL / ".lake").mkdir(exist_ok=True)
        lock = filelock.FileLock(FORMAL / ".lake" / "build.lock", timeout=-1 if timeout is None else timeout)
    else:
        lock = contextlib.nullcontext()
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


RECORDING: list[rounding_bound.Recording] = []      # the running test's (`lean`)


def floats(t) -> list[str]:
    """Tokens for a tensor (row-major) or a number: the decimal value of each float64's bit pattern. A computed
    tensor handed to Lean is data both sides read (`Recording.given`)."""
    if RECORDING and isinstance(t, torch.Tensor):
        with RECORDING[0].pause():
            RECORDING[0].given(t)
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
        queries = [" ".join(c) for c in cases]
        lines = run_exe(exe, queries, timeout=120)
        outs = []
        for query, line in zip(queries, lines, strict=True):
            assert not line.startswith("error"), line
            out = decode(line)
            out.primcheck_case = (exe_name, query, line)    # what `check` records once it has compared `out`
            outs.append(out)
        return outs

    return run


@pytest.fixture
def lean(request):
    """The module's primcheck runner; the test's torch calls are recorded, for `check`'s bounds."""
    with rounding_bound.Recording() as recording:
        RECORDING.append(recording)
        try:
            yield runner(request.module.PRIMCHECK)
        finally:
            RECORDING.clear()
            recording.close()


def decisions(lean_out: list[torch.Tensor], refs: list[torch.Tensor], programs=None) -> list[rounding_bound.Decision]:
    """Per case, Lean's output against its reference: each entry of the difference within the rounding bound of the
    recorded torch program (``programs``; default: the references themselves), counted for both sides."""
    compared = []
    for got, ref, program in zip(lean_out, refs, programs or refs, strict=True):
        assert got.shape == ref.reshape(-1).shape, (got.shape, ref.shape)
        assert torch.isfinite(ref).all()
        compared.append((got - ref.detach().reshape(-1), [rounding_bound.Values(RECORDING[0], program)] * 2))
    with RECORDING[0].pause():
        return rounding_bound.decide(compared)


def differs(got: torch.Tensor, ref: torch.Tensor) -> bool:
    """True: Lean's output is past rounding from the recorded ``ref`` (another function's value)."""
    return not decisions([got], [ref])[0].roundoff


def check(lean_out: list[torch.Tensor], refs: list[torch.Tensor], what: str, programs=None) -> None:
    """Every case's Lean output is within rounding of its reference (`decisions`)."""
    worst = 0.0
    for i, (got, ref, decision) in enumerate(zip(lean_out, refs, decisions(lean_out, refs, programs), strict=True)):
        err = (got - ref.detach().reshape(-1)).abs().max().item() if got.numel() else 0.0
        assert decision.roundoff, (f"{what} case {i}: Lean and torch_ops differ by {err:.3e}, {decision.ratio:.3g} "
                                   f"times the reference's {decision.form} rounding bound")
        worst = max(worst, err)
    print(f"{what}: {len(refs)} cases, max difference {worst:.2e}")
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
