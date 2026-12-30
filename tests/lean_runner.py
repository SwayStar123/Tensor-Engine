"""Everything the tests need to run Lean: the `lake` subprocess helpers and the differential-test runner.

A test (or module, as `pytestmark = requires_lean`) that calls lake carries `requires_lean`: where the toolchain is
not installed `tests/conftest.py` aborts the run, or skips the test under ``TE_REQUIRE_LEAN=0``.

Differential tests (`tests/test_lean_differential*.py`) run a `primcheck*` executable (the executable Lean ops
evaluated on Float) and compare its outputs with `tensor_engine.torch_ops`. Inputs and outputs cross the process
boundary bit-exactly (IEEE-754 binary64 bit patterns; protocol in `formal/PrimCheck/Parse.lean`). Usage:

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

FORMAL = Path(__file__).resolve().parent.parent / "formal"
TOL = 1e-12
LAKE = shutil.which("lake")
BUILD_LOCK = FORMAL / ".lake" / "build.lock"     # held by every build of this checkout (`lake`)
LEAN_SKIP_REASON = "Lean toolchain (lake) not installed"
requires_lean = pytest.mark.skipif(LAKE is None, reason=LEAN_SKIP_REASON)
LOCK_ENV = "TE_LEAN_LOCK"


def needs_lean(item) -> bool:
    return any(mark.kwargs.get("reason") == LEAN_SKIP_REASON for mark in item.iter_markers("skipif"))


class OneAtATime:
    """Each Lean item holds ``path``'s OS lock while it runs (its fixtures' builds included), in every process given the
    same path: whole-library checks of several trees at once thrash the page cache on `.olean`s. Held per item, never
    across a worker's wait for its next one; the item's own subprocesses do not inherit it (they would wait on it)."""

    def __init__(self, path: str):
        self.lock = filelock.FileLock(path)

    @pytest.hookimpl(wrapper=True)
    def pytest_runtest_protocol(self, item, nextitem):
        if not needs_lean(item):
            return (yield)
        with self.lock:
            path = os.environ.pop(LOCK_ENV)
            try:
                return (yield)
            finally:
                os.environ[LOCK_ENV] = path


def serialise_lean(config) -> None:
    """`OneAtATime` where ``TE_LEAN_LOCK`` names a lock file (`tools/train.py`'s reruns across trees)."""
    if path := os.environ.get(LOCK_ENV):
        config.pluginmanager.register(OneAtATime(path), "lean one at a time")


def lean_required() -> bool:
    """Whether a missing `lake` aborts the run (the default) instead of skipping its Lean tests (`TE_REQUIRE_LEAN=0`)."""
    value = os.environ.get("TE_REQUIRE_LEAN", "1")
    if value not in ("0", "1"):
        raise pytest.UsageError(f"TE_REQUIRE_LEAN must be unset, 0 or 1, not {value!r}")
    return value == "1"


def lake(*args: str, timeout: float | None = None, env: dict | None = None,
         input_text: str | None = None) -> subprocess.CompletedProcess:
    """`lake <args>` in formal/ (text output; ``env`` added to this process's, ``input_text`` on stdin); builds of one
    checkout are serialised (concurrent ones race on the tree's object files) by an OS lock under `formal/.lake`,
    released if the process dies; `timeout` bounds the lock wait and the run each."""
    if args[0] == "build":
        (FORMAL / ".lake").mkdir(exist_ok=True)
        lock = filelock.FileLock(BUILD_LOCK, timeout=-1 if timeout is None else timeout)
    else:
        lock = contextlib.nullcontext()
    with lock:
        return subprocess.run([LAKE, *args], cwd=FORMAL, capture_output=True, text=True, encoding="utf-8",
                              timeout=timeout, env=None if env is None else os.environ | env,
                              **({"stdin": subprocess.DEVNULL} if input_text is None else {"input": input_text}))


def project_imports(text: str) -> list[str]:
    """The modules a Lean source imports that have a source under formal/: Lean reads whatever object files of them the
    build holds (none: it fails), so they are built before it runs."""
    lines = re.findall(r"^(?:public\s+)?import\s+(?:all\s+)?([^\n]*?)\s*(?:--[^\n]*)?$", text, re.M)
    modules = [module for line in lines for module in line.split()]
    return [module for module in modules if (FORMAL / Path(*module.split("."))).with_suffix(".lean").is_file()]


_BUILT: set[str] = set()     # the modules `lean_file` built in this process (nothing in a run edits a Lean source)


def lean_file(path: str | Path, *options: str, env: dict | None = None, input_text: str | None = None,
              timeout: float | None = None) -> subprocess.CompletedProcess:
    """`lake env lean <options> <path>` in formal/ (path relative to formal/ or absolute), its `project_imports` built
    first (a failed build is returned); ``timeout`` bounds the run (a build under load is no failure)."""
    if imports := [module for module in project_imports((FORMAL / path).read_text(encoding="utf-8"))
                   if module not in _BUILT]:
        build = lake("build", *imports)
        if build.returncode:
            return build
        _BUILT.update(imports)
    return lake("env", "lean", *options, str(path), env=env, input_text=input_text, timeout=timeout)


def run_lean_file(path: str | Path, input_text: str, timeout: float | None = None) -> subprocess.CompletedProcess:
    """Run a Lean file through ``lake env lean --run`` (`lean_file`), feeding text to its executable entry point."""
    return lean_file(path, "--run", input_text=input_text, timeout=timeout)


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
    for got in lean_out:
        if case := getattr(got, "primcheck_case", None):
            record(*case)


def record(exe_name: str, query: str, answer: str) -> None:
    """Keep a query whose answer a test has checked: coverage replays only checked outputs."""
    if directory := os.environ.get("TE_PRIMCHECK_CASES_DIR"):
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
