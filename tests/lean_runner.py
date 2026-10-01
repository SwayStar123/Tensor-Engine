"""Shared by the differential tests (`tests/test_lean_differential*.py`): run a `primcheck*` executable (the
executable Lean ops evaluated on Float) and compare its outputs with `tensor_engine.torch_ops`.

Inputs and outputs cross the process boundary bit-exactly (IEEE-754 binary64 bit patterns; protocol in
`formal/PrimCheck/Parse.lean`). Usage in a test module:

    from tests.lean_runner import LAKE, check, floats, randn, runner
    pytestmark = pytest.mark.skipif(LAKE is None, reason="Lean toolchain (lake) not installed")

    @pytest.fixture(scope="module")
    def lean():
        return runner("primcheck_norm")
"""
from __future__ import annotations

import shutil
import struct
import subprocess
from pathlib import Path

import torch

FORMAL = Path(__file__).resolve().parent.parent / "formal"
TOL = 1e-12
LAKE = shutil.which("lake")


def floats(t) -> list[str]:
    """Tokens for a tensor (row-major) or a number: the decimal value of each float64's bit pattern."""
    values = t.reshape(-1).tolist() if isinstance(t, torch.Tensor) else [t]
    return [str(struct.unpack("<Q", struct.pack("<d", float(v)))[0]) for v in values]


def decode(line: str) -> torch.Tensor:
    return torch.tensor([struct.unpack("<d", struct.pack("<Q", int(b)))[0] for b in line.split()],
                        dtype=torch.float64)


def runner(exe_name: str):
    """Build the executable and return run(cases) -> one flat output tensor per case (each case is its token
    list, op name first)."""
    build = subprocess.run([LAKE, "build", exe_name], cwd=FORMAL, stdin=subprocess.DEVNULL, capture_output=True,
                           text=True, encoding="utf-8")
    assert build.returncode == 0, build.stdout[-4000:] + build.stderr[-4000:]
    bin_dir = FORMAL / ".lake" / "build" / "bin"
    exe = bin_dir / f"{exe_name}.exe" if (bin_dir / f"{exe_name}.exe").exists() else bin_dir / exe_name
    assert exe.exists(), exe

    def run(cases: list[list[str]]) -> list[torch.Tensor]:
        out = subprocess.run([str(exe)], input="\n".join(" ".join(c) for c in cases) + "\n",
                             capture_output=True, text=True, encoding="utf-8", timeout=120)
        assert out.returncode == 0, out.stderr
        lines = out.stdout.splitlines()
        assert len(lines) == len(cases), out.stdout[-2000:]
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
