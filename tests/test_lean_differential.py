"""Differential test: the executable Lean ops (formal/TensorEngine/Ops.lean, evaluated on Float by the
`primcheck` executable) against `tensor_engine.torch_ops` (float64), on random small inputs.

The claims in formal/TensorEngine/Generated.lean are proved about these Lean definitions (at ℝ), so this
test is what ties the proofs to the computation GraphModel executes: the torch side calls the
torch_ops functions themselves, never a reimplementation. Inputs and outputs cross the process
boundary bit-exactly (IEEE-754 binary64 bit patterns).

Tolerance: |lean - torch| <= TOL * (1 + |torch|) elementwise, TOL = 1e-12. Both sides evaluate the same
formula in the same order within each term, but torch sums in a different (vectorised / pairwise) order
and uses its own exp / pow / cos / sin, so results differ by rounding: with O(1) inputs and at most 16
terms per sum that is ~1e-15..1e-14. 1e-12 leaves margin while staying far below the semantic
differences the cases are built to expose (eps placement, causal mask, rotate-half layout, frequency
formula, transposition, flattening of multi-dim weights).
"""
import shutil
import struct
import subprocess
from pathlib import Path

import pytest
import torch

from tensor_engine import torch_ops

FORMAL = Path(__file__).resolve().parent.parent / "formal"
TOL = 1e-12
LAKE = shutil.which("lake")

pytestmark = pytest.mark.skipif(LAKE is None, reason="Lean toolchain (lake) not installed")


def floats(t) -> list[str]:
    """Tokens for a tensor (row-major) or a number: the decimal value of each float64's bit pattern."""
    values = t.reshape(-1).tolist() if isinstance(t, torch.Tensor) else [t]
    return [str(struct.unpack("<Q", struct.pack("<d", float(v)))[0]) for v in values]


def _decode(line: str) -> torch.Tensor:
    return torch.tensor([struct.unpack("<d", struct.pack("<Q", int(b)))[0] for b in line.split()],
                        dtype=torch.float64)


@pytest.fixture(scope="module")
def lean():
    build = subprocess.run([LAKE, "build", "primcheck"], cwd=FORMAL, stdin=subprocess.DEVNULL, capture_output=True,
                           text=True, encoding="utf-8")
    assert build.returncode == 0, build.stdout[-4000:] + build.stderr[-4000:]
    bin_dir = FORMAL / ".lake" / "build" / "bin"
    exe = bin_dir / "primcheck.exe" if (bin_dir / "primcheck.exe").exists() else bin_dir / "primcheck"
    assert exe.exists(), exe

    def run(cases: list[list[str]]) -> list[torch.Tensor]:
        """Each case is its token list (op name first); returns one flat output tensor per case."""
        out = subprocess.run([str(exe)], input="\n".join(" ".join(c) for c in cases) + "\n",
                             capture_output=True, text=True, encoding="utf-8", timeout=120)
        assert out.returncode == 0, out.stderr
        lines = out.stdout.splitlines()
        assert len(lines) == len(cases), out.stdout[-2000:]
        for line in lines:
            assert not line.startswith("error"), line
        return [_decode(line) for line in lines]

    return run


def _check(lean_out: list[torch.Tensor], refs: list[torch.Tensor], what: str) -> None:
    worst = 0.0
    for i, (got, ref) in enumerate(zip(lean_out, refs, strict=True)):
        ref = ref.reshape(-1)
        assert got.shape == ref.shape, (what, i, got.shape, ref.shape)
        assert torch.isfinite(ref).all()
        err = ((got - ref).abs() / (1 + ref.abs())).max().item()
        assert err <= TOL, f"{what} case {i}: Lean and torch_ops differ by {err:.3e} (> {TOL})"
        worst = max(worst, err)
    print(f"{what}: {len(refs)} cases, max relative difference {worst:.2e}")


def _randn(g, *shape, scale=1.0):
    return torch.randn(*shape, generator=g, dtype=torch.float64) * scale


def test_linear(lean):
    g = torch.Generator().manual_seed(0)
    cases, refs = [], []
    for m, n in [(1, 1), (3, 5), (8, 16), (16, 7)]:
        w, x, xt, k = _randn(g, m, n), _randn(g, n), _randn(g, m), _randn(g, 1).item()
        cases.append(["linear", str(m), str(n), *floats(k), *floats(w), *floats(x)])
        refs.append(torch_ops.linear(x.view(1, 1, n), w, 1, 1, k))
        cases.append(["linearT", str(m), str(n), *floats(k), *floats(w), *floats(xt)])
        refs.append(torch_ops.linear(xt.view(1, 1, m), w, 1, 1, k, transpose=True))
    # multi-dim weights (out dims (2, 3), in dims (4, 2)): torch_ops flattens them row-major
    w, x, xt = _randn(g, 2, 3, 4, 2), _randn(g, 4, 2), _randn(g, 2, 3)
    cases.append(["linear", "6", "8", *floats(0.5), *floats(w), *floats(x)])
    refs.append(torch_ops.linear(x.view(1, 1, 4, 2), w, 2, 2, 0.5))
    cases.append(["linearT", "6", "8", *floats(0.5), *floats(w), *floats(xt)])
    refs.append(torch_ops.linear(xt.view(1, 1, 2, 3), w, 2, 2, 0.5, transpose=True))
    _check(lean(cases), refs, "linear")


def test_rmsnorm(lean):
    g = torch.Generator().manual_seed(1)
    eps = 1e-12            # torch_ops.norm's default
    cases, refs, tiny = [], [], []
    # scale 1e-6: mean square ~ eps, so the eps term changes the output at O(1)
    for n, scale in [(1, 1.0), (4, 1.0), (16, 3.0), (8, 1e-6), (5, 1e-6)]:
        x, gain = _randn(g, n, scale=scale), _randn(g, n)
        cases.append(["rmsnorm", str(n), *floats(eps), "0", *floats(x)])
        refs.append(torch_ops.norm(x.view(1, 1, n), 1))
        cases.append(["rmsnorm", str(n), *floats(eps), "1", *floats(gain), *floats(x)])
        refs.append(torch_ops.norm(x.view(1, 1, n), 1, gain))
        if scale < 1e-3:
            tiny.append((len(cases) - 2, x))
    x, gain = _randn(g, 3, 4), _randn(g, 3, 4)            # normalised over two trailing dims
    cases.append(["rmsnorm", "12", *floats(eps), "1", *floats(gain), *floats(x)])
    refs.append(torch_ops.norm(x.view(1, 1, 3, 4), 2, gain))
    outs = lean(cases)
    _check(outs, refs, "rmsnorm")
    # the comparison can see the eps term: without it (or with eps outside the sqrt) the tiny cases differ
    for i, x in tiny:
        ms = x.pow(2).mean()
        assert (outs[i] - x / ms.sqrt()).abs().max() > 1e3 * TOL
        assert (outs[i] - x / (ms.sqrt() + eps)).abs().max() > 1e3 * TOL


def test_contract_softmax_attend(lean):
    g = torch.Generator().manual_seed(2)
    cases, refs = [], []
    for T, d, heads in [(1, 3, 1), (4, 8, 1), (7, 5, 2)]:
        q, k, v = _randn(g, 1, T, heads, d), _randn(g, 1, T, heads, d), _randn(g, 1, T, heads, d)
        factor = 1 / d
        scores = torch_ops.contract(q, k, 1, factor)                # (1, T, T, heads)
        probs = torch_ops.causal_softmax(scores)
        out = torch_ops.attend(probs, v)                            # (1, T, heads, d)
        for h in range(heads):
            cases.append(["contract", str(T), str(T), str(d), *floats(factor), *floats(q[0, :, h]),
                          *floats(k[0, :, h])])
            refs.append(scores[0, :, :, h])
            # softmax and attend get torch's own scores / weights, so each op is compared on its own
            s = scores[0, :, :, h] * 3                              # sharper rows, still finite
            cases.append(["softmax", str(T), *floats(s)])
            refs.append(torch_ops.causal_softmax(s.view(1, T, T))[0])
            cases.append(["attend", str(T), str(T), str(d), *floats(probs[0, :, :, h]), *floats(v[0, :, h])])
            refs.append(out[0, :, h])
    # rectangular attend (Tq != Tk) with general (non-normalised) weights
    p, v = _randn(g, 1, 3, 5), _randn(g, 1, 5, 4)
    cases.append(["attend", "3", "5", "4", *floats(p[0]), *floats(v[0])])
    refs.append(torch_ops.attend(p, v)[0])
    # large score gaps: the max shift matters numerically (exp(800) overflows without it)
    s = torch.tensor([[800.0, 0.0, 0.0], [800.0, -800.0, 0.0], [1.0, 2.0, 3.0]], dtype=torch.float64)
    cases.append(["softmax", "3", *floats(s)])
    refs.append(torch_ops.causal_softmax(s.view(1, 3, 3))[0])
    _check(lean(cases), refs, "contract/softmax/attend")


def test_rope(lean):
    g = torch.Generator().manual_seed(3)
    cases, refs = [], []
    for T, h, heads, base in [(1, 1, 1, 10000.0), (5, 2, 1, 10000.0), (8, 4, 2, 10000.0), (6, 3, 1, 100.0)]:
        x = _randn(g, 1, T, heads, 2 * h)
        y = torch_ops.rope(x, 1, base)
        for head in range(heads):
            cases.append(["rope", str(T), str(h), *floats(base), *floats(x[0, :, head])])
            refs.append(y[0, :, head])
    x = _randn(g, 1, 4, 6)                                        # no head dim (lead = 0)
    cases.append(["rope", "4", "3", *floats(10000.0), *floats(x[0])])
    refs.append(torch_ops.rope(x, 0))
    _check(lean(cases), refs, "rope")
