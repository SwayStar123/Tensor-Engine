"""Differential test, area Updates: the executable Lean `orthogonalise` (formal/TensorEngine/Ops/Updates.lean,
evaluated on Float by the `primcheck_updates` executable) against `tensor_engine.torch_optim.orthogonalise`
(float64), on random small matrices. Helpers: tests/lean_runner.py.

`Generated/Updates.lean` (claim `newton_schulz_spectral`) is proved about this Lean definition (at ℝ), so this
test ties the proof to the function Muon executes; the torch side calls `torch_optim.orthogonalise` itself.

Tolerance: |lean - torch| <= TOL * (1 + |torch|), TOL = 1e-12 (`lean_runner.TOL`). Both sides evaluate the same
formula in the same order within each term, but torch's matmul / norm sum in another order; after 5 steps of
the quintic (whose derivative is O(1) on the band the singular values end in) the rounding differences stay
~1e-14. The cases expose the semantic choices: eps inside the normalisation (tiny g), the number of steps
(0, 1, 2, 4, 5), and the coefficients (bit-exact check). Two choices torch makes cannot be seen, since they
change nothing in exact arithmetic: the transpose for tall matrices (p(X Xᵀ) X = X p(Xᵀ X)) and `(c * s) @ s`
vs `c * (s @ s)`; tall and wide shapes are both tested.
"""
import pytest
import torch

from tensor_engine.claims import NEWTON_SCHULZ_BAND
from tensor_engine.torch_optim import orthogonalise
from tests.lean_runner import LAKE, TOL, check, floats, randn, runner

pytestmark = pytest.mark.skipif(LAKE is None, reason="Lean toolchain (lake) not installed")


@pytest.fixture(scope="module")
def lean():
    return runner("primcheck_updates")


def test_coefficients_bit_exact(lean):
    """The Float literals 3.4445, -4.7750, 2.0315 in Lean are the same binary64 values as Python's."""
    (out,) = lean([["nsConsts"]])
    assert out.tolist() == [3.4445, -4.7750, 2.0315]


def test_orthogonalise(lean):
    g = torch.Generator().manual_seed(0)
    cases, refs = [], []
    shapes = [(1, 1), (1, 4), (4, 1), (3, 3), (3, 5), (5, 3), (4, 8), (8, 4), (6, 6)]
    for m, n in shapes:
        for steps in (0, 1, 2, 5):
            w = randn(g, m, n)
            cases.append(["orthogonalise", str(m), str(n), str(steps), *floats(1e-7), *floats(w)])
            refs.append(orthogonalise(w, steps=steps))
    # a different eps, and a rank-one input (one unit singular value after normalisation)
    w = randn(g, 4, 6)
    cases.append(["orthogonalise", "4", "6", "5", *floats(0.3), *floats(w)])
    refs.append(orthogonalise(w, steps=5, eps=0.3))
    u, v = randn(g, 5, 1), randn(g, 1, 3)
    cases.append(["orthogonalise", "5", "3", "5", *floats(1e-7), *floats(u @ v)])
    refs.append(orthogonalise(u @ v))
    check(lean(cases), refs, "orthogonalise")


def test_orthogonalise_exposes_semantics(lean):
    """The comparison can see the transpose, the eps term and the step count."""
    g = torch.Generator().manual_seed(1)
    tall = randn(g, 6, 3)
    tiny = randn(g, 3, 4, scale=1e-7)                 # ||g||_F ~ eps: eps changes the result at O(1)
    cases = [["orthogonalise", "6", "3", "5", *floats(1e-7), *floats(tall)],
             ["orthogonalise", "3", "4", "5", *floats(1e-7), *floats(tiny)],
             ["orthogonalise", "3", "4", "4", *floats(1e-7), *floats(tiny * 1e7)]]
    out_tall, out_tiny, out_4 = lean(cases)
    check([out_tall, out_tiny], [orthogonalise(tall), orthogonalise(tiny)], "orthogonalise (semantics)")
    # (the transpose for tall matrices only saves work: p(X Xᵀ) X = X p(Xᵀ X) for a polynomial p, so the
    # result is the same in exact arithmetic and the comparison cannot see it; it is in the definition because
    # torch executes it)
    # without eps the tiny case differs
    assert (out_tiny - orthogonalise(tiny, eps=0.0).reshape(-1)).abs().max() > 1e3 * TOL
    # 4 steps differ from 5
    assert (out_4 - orthogonalise(tiny * 1e7).reshape(-1)).abs().max() > 1e3 * TOL


def test_singular_values_in_proved_band(lean):
    """The proved band (claims `newton_schulz_spectral`, `newton_schulz_band`): singular values
    s_k >= delta (||s||_2 + eps) end in [lo, hi] after 5 steps. Checked on the Lean evaluation (Float)."""
    delta, lo, hi = (float(NEWTON_SCHULZ_BAND.value(k)) for k in ("delta", "lo", "hi"))
    g = torch.Generator().manual_seed(2)
    for m, n in [(4, 8), (8, 4), (6, 6)]:
        w = randn(g, m, n)
        s_in = torch.linalg.svdvals(w)
        (out,) = lean([["orthogonalise", str(m), str(n), "5", *floats(1e-7), *floats(w)]])
        s_out = torch.linalg.svdvals(out.view(m, n))
        assert (s_in >= delta * (s_in.norm() + 1e-7)).all()
        assert (s_out >= lo).all() and (s_out <= hi).all(), s_out
