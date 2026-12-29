"""Differential test: the executable Lean ops (formal/TensorEngine/Ops.lean, evaluated on Float by the
`primcheck` executable; area ops: tests/test_lean_differential_<area>.py, helpers: tests/lean_runner.py) against `tensor_engine.torch_ops` (float64), on random small inputs.

The claims in formal/TensorEngine/Generated/<Area>.lean are proved about these Lean definitions (at ℝ), so this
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
from tensor_engine.primitives.softmax import causal_softmax
from tensor_engine.primitives.attend import attend

import torch

from tensor_engine import torch_ops
from tests.lean_runner import TOL, build_exe, floats, lean, requires_lean, run_exe
from tests.lean_runner import check as _check
from tests.lean_runner import randn as _randn

pytestmark = requires_lean
PRIMCHECK = "primcheck"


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
        refs.append(torch_ops.norm(x.view(1, 1, n), (-1,)))
        cases.append(["rmsnorm", str(n), *floats(eps), "1", *floats(gain), *floats(x)])
        refs.append(torch_ops.norm(x.view(1, 1, n), (-1,), gain))
        if scale < 1e-3:
            tiny.append((len(cases) - 2, x))
    x, gain = _randn(g, 3, 4), _randn(g, 3, 4)            # normalised over two trailing dims
    cases.append(["rmsnorm", "12", *floats(eps), "1", *floats(gain), *floats(x)])
    refs.append(torch_ops.norm(x.view(1, 1, 3, 4), (-2, -1), gain))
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
        probs = causal_softmax(scores)
        out = attend(probs, v)                            # (1, T, heads, d)
        for h in range(heads):
            cases.append(["contract", str(T), str(T), str(d), *floats(factor), *floats(q[0, :, h]),
                          *floats(k[0, :, h])])
            refs.append(scores[0, :, :, h])
            # softmax and attend get torch's own scores / weights, so each op is compared on its own
            s = scores[0, :, :, h] * 3                              # sharper rows, still finite
            cases.append(["softmax", str(T), *floats(s)])
            refs.append(causal_softmax(s.view(1, T, T))[0])
            cases.append(["attend", str(T), str(T), str(d), *floats(probs[0, :, :, h]), *floats(v[0, :, h])])
            refs.append(out[0, :, h])
    # rectangular attend (Tq != Tk) with general (non-normalised) weights
    p, v = _randn(g, 1, 3, 5), _randn(g, 1, 5, 4)
    cases.append(["attend", "3", "5", "4", *floats(p[0]), *floats(v[0])])
    refs.append(attend(p, v)[0])
    # large score gaps: the max shift matters numerically (exp(800) overflows without it)
    s = torch.tensor([[800.0, 0.0, 0.0], [800.0, -800.0, 0.0], [1.0, 2.0, 3.0]], dtype=torch.float64)
    cases.append(["softmax", "3", *floats(s)])
    refs.append(causal_softmax(s.view(1, 3, 3))[0])
    _check(lean(cases), refs, "contract/softmax/attend")


def test_rope(lean):
    g = torch.Generator().manual_seed(3)
    cases, refs = [], []

    def case(x, lead, h, base=10000.0, inverse=False, position_scale=1.0, frequencies=None):
        y = torch_ops.rope(x, lead, base, inverse, position_scale, frequencies)
        source = ["1", *floats(frequencies)] if frequencies is not None else ["0", *floats(base)]
        for head in range(x.shape[2] if lead else 1):
            rows = x[0, :, head] if lead else x[0]
            cases.append(["rope", str(x.shape[1]), str(h), *floats(position_scale), str(int(inverse)), *source,
                          *floats(rows)])
            refs.append(y[0, :, head] if lead else y[0])

    for T, h, heads, base in [(1, 1, 1, 10000.0), (5, 2, 1, 10000.0), (8, 4, 2, 10000.0), (6, 3, 1, 100.0)]:
        case(_randn(g, 1, T, heads, 2 * h), 1, h, base)
    case(_randn(g, 1, 4, 6), 0, 3)                                 # no head dim (lead = 0)
    # the executed variants: the transpose, a non-integer position scale, a frequency buffer, and all three
    case(_randn(g, 1, 6, 2, 6), 1, 3, inverse=True)
    case(_randn(g, 1, 7, 1, 4), 1, 2, base=500.0, position_scale=0.37)
    frequencies = _randn(g, 3).abs() * 2
    case(_randn(g, 1, 5, 2, 6), 1, 3, frequencies=frequencies)
    case(_randn(g, 1, 5, 1, 6), 1, 3, inverse=True, position_scale=2.5, frequencies=frequencies)
    # the edges: scale 0 does not rotate, and a long sequence rotates by large angles
    case(_randn(g, 1, 5, 1, 4), 1, 2, position_scale=0.0)
    case(_randn(g, 1, 1200, 1, 4), 1, 2, inverse=True, position_scale=1.3)
    _check(lean(cases), refs, "rope")


def test_concat_size(lean):
    """Observe the length outside the elementwise runner, where it also indexes concatParts' result type."""
    cases, refs = [], []
    for sizes in [(2, 0, 5, 1), (0, 0)]:
        cases.append(["concat_size", str(len(sizes)), *map(str, sizes)])
        refs.append(torch.tensor(torch.cat([torch.empty(n) for n in sizes]).numel()))
    _check(lean(cases), refs, "concat length", tol=0)

    # The binary64 wire must not silently round a natural length.
    limit = 2**53
    exact, overflow = run_exe(build_exe(PRIMCHECK), [f"concat_size 1 {limit}", f"concat_size 2 {limit} 1"])
    assert [exact] == floats(limit)
    assert overflow.startswith("error:")
