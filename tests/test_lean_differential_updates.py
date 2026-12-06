"""Differential test, area Updates: the executable Lean ops (formal/TensorEngine/Ops/Updates.lean, evaluated on
Float by the `primcheck_updates` executable) against the shipped code (float64): `orthogonalise` against
`tensor_engine.torch_optim.orthogonalise` on random small matrices, `adamUpdate` against
`calculus.Elementwise().execute` on random gradient sequences. Helpers: tests/lean_runner.py.

`Generated/Updates.lean` (claim `newton_schulz_spectral`) is proved about the Lean `orthogonalise` (at ℝ), and
`OpsReal/Updates.lean` (`adamUpdate_eq`) about `adamUpdate`, so this test ties the proofs to the functions Muon
and Adam execute; the torch side calls the shipped functions themselves.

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

from tensor_engine.calculus import Elementwise
from tensor_engine.claims import NEWTON_SCHULZ_BAND
from tensor_engine.torch_optim import orthogonalise
from tests.lean_runner import TOL, check, floats, randn, lean, requires_lean

pytestmark = [requires_lean, pytest.mark.on_change("formal/TensorEngine/Ops/", "formal/PrimCheck/",
                                                   "formal/PrimCheck.lean", "tensor_engine/torch_ops.py",
                                                   "formal/TensorEngine/OpsReal/")]
PRIMCHECK = "primcheck_updates"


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


def test_orthogonalise_function_wrapper(lean):
    """Exercise the function wrapper itself as well as the stored implementation."""
    gen = torch.Generator().manual_seed(5)
    cases, refs = [], []
    for m, n in [(1, 1), (2, 3), (3, 2)]:
        for steps in (0, 1, 2):
            w = randn(gen, m, n)
            cases.append(["orthogonalise_fn", str(m), str(n), str(steps), *floats(0.3), *floats(w)])
            refs.append(orthogonalise(w, steps=steps, eps=0.3))
    check(lean(cases), refs, "orthogonalise function wrapper")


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


def adam_reference(grads, betas, eps):
    """The shipped `Elementwise().execute` run over the rows of grads (K steps, one state), one update per step."""
    state = {}
    return torch.stack([Elementwise().execute(g.clone(), state, t, betas, eps) for t, g in enumerate(grads, 1)])


def adam_lean_cases(grads, betas, eps):
    """One Lean case per coordinate (column of grads): the K-step update sequence of that coordinate."""
    return [["adam", str(len(grads)), *floats(betas[0]), *floats(betas[1]), *floats(eps), *floats(grads[:, c])]
            for c in range(grads.shape[1])]


def test_adam_update(lean):
    """Lean `adamUpdate` against `Elementwise().execute`: the same recurrence and bias corrections coordinate by
    coordinate, no summation on either side. Both evaluate `beta ** t` with libm's pow, so the corrections agree
    bitwise (including their 1/(1 - b^t) rounding amplification at b2 = 0.999); the sides differ only where torch
    may fuse `v + (1 - b2) g g` (an FMA), a few ulps (~1e-16) that the contracting recurrences do not amplify.
    TOL = 1e-12 is that, with margin."""
    g = torch.Generator().manual_seed(3)
    cases, refs = [], []
    for betas in [(0.9, 0.999), (0.5, 0.6), (0.0, 0.9), (0.9, 0.0)]:
        for eps in (1e-8, 0.3):
            for k in (1, 2, 5, 20):
                grads = randn(g, k, 3) * torch.tensor([1.0, 1e-3, 30.0], dtype=torch.float64)
                ref = adam_reference(grads, betas, eps)
                cases += adam_lean_cases(grads, betas, eps)
                refs += list(ref.T)
    check(lean(cases), refs, "adam")


def test_adam_exposes_semantics(lean):
    """The comparison can see the bias corrections (at eps -> 0 the first update is sign(g), the moments' running
    averages are not), eps, and the second-moment decay."""
    g = torch.Generator().manual_seed(4)
    grads = randn(g, 8, 1)
    betas = (0.9, 0.999)
    (first,) = lean([["adam", "1", *floats(betas[0]), *floats(betas[1]), *floats(1e-12), *floats(grads[0])]])
    check([first], [torch.sign(grads[0])], "adam (first step is the sign)", tol=1e-9)
    ref = adam_reference(grads, betas, 1e-8).reshape(-1)
    for other_betas, other_eps in [(betas, 0.3), ((0.9, 0.99), 1e-8), ((0.8, 0.999), 1e-8)]:
        (out,) = lean(adam_lean_cases(grads, other_betas, other_eps))
        assert (out - ref).abs().max() > 1e3 * TOL
