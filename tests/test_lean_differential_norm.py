"""Differential test for area Norm: the executable Lean ops (formal/TensorEngine/Ops/Norm.lean, evaluated on Float by
`primcheck_norm`, helpers: tests/lean_runner.py) against `tensor_engine.torch_ops.norm` (float64):

  * `l2norm` (+ gain): the forward of `torch_ops.norm(kind="l2")`;
  * `l2norm_clamp` / `l2norm_clamp_vjp` (+ gain): `torch_ops.norm(kind="l2", clamp=True)` and its backward, on both
    sides of the clamp's threshold and at it;
  * `layernorm` (+ gain): the forward of `torch_ops.norm(kind="layer")`;
  * `rmsnorm_vjp` / `l2norm_vjp` / `layernorm_vjp` (with and without gain): the backward maps, against `torch.autograd.grad` of
    `torch_ops.norm` itself w.r.t. x (the gradient the engine's graph executes), never a reimplementation.

The claims in Generated/Norm.lean are proved about these Lean definitions at ℝ, so this test ties them to the
computation GraphModel runs. Tolerance as in tests/test_lean_differential.py (summation-order rounding). The cases
include tiny inputs (mean square or sum of squares ~ eps = 1e-12, torch_ops' default), where the eps term changes
the result at O(1); n_over = 2 (normalised over two trailing dims, flattened); and a gradient direction that is
neither parallel nor orthogonal to x, so both terms of the backward formula matter.
BatchNorm and GroupNorm cases compare each statistic, with a gain on a nontrailing channel axis.
"""
import pytest
import torch

from tensor_engine import torch_ops
from tests.lean_runner import TOL, floats, lean, requires_lean
from tests.lean_runner import check as _check
from tests.lean_runner import randn as _randn

pytestmark = requires_lean
PRIMCHECK = "primcheck_norm"

EPS = 1e-12      # torch_ops.norm's default


def _grad(x, dy, n_over, gain, kind, eps=EPS, clamp=False):
    """torch autograd: the gradient w.r.t. x of <dy, norm(x)> (the executed backward)."""
    x = x.clone().requires_grad_(True)
    y = torch_ops.norm(x, tuple(range(-n_over, 0)), gain, eps, kind, clamp)
    (grad,) = torch.autograd.grad(y, x, grad_outputs=dy)
    return grad


# (n, input scale): scale 1e-6 puts the mean square (rms) / the sum of squares (l2, n = 1 here: ~n * scale^2)
# at the level of eps
SHAPES = [(1, 1.0), (4, 1.0), (16, 3.0), (8, 1e-6), (5, 1e-6), (3, 0.5e-6)]


def test_l2norm_forward(lean):
    gen = torch.Generator().manual_seed(20)
    cases, refs, tiny = [], [], []
    for n, scale in SHAPES:
        x, gain = _randn(gen, n, scale=scale), _randn(gen, n)
        cases.append(["l2norm", str(n), *floats(EPS), "0", *floats(x)])
        refs.append(torch_ops.norm(x.view(1, 1, n), (-1,), kind="l2"))
        cases.append(["l2norm", str(n), *floats(EPS), "1", *floats(gain), *floats(x)])
        refs.append(torch_ops.norm(x.view(1, 1, n), (-1,), gain, kind="l2"))
        if scale < 1e-3:
            tiny.append((len(cases) - 2, x))
    x, gain = _randn(gen, 3, 4), _randn(gen, 3, 4)            # normalised over two trailing dims
    cases.append(["l2norm", "12", *floats(EPS), "1", *floats(gain), *floats(x)])
    refs.append(torch_ops.norm(x.view(1, 1, 3, 4), (-2, -1), gain, kind="l2"))
    outs = lean(cases)
    _check(outs, refs, "l2norm")
    # the comparison can see the eps term and the l2 (sum, not mean) convention
    for i, x in tiny:
        ss = x.pow(2).sum()
        assert (outs[i] - x / ss.sqrt()).abs().max() > 1e3 * TOL
        assert (outs[i] - x / (ss.sqrt() + EPS)).abs().max() > 1e3 * TOL
    x = _randn(gen, 6)
    (rms_out,) = lean([["l2norm", "6", *floats(EPS), "0", *floats(x)]])
    assert (rms_out - x / x.pow(2).mean().sqrt()).abs().max() > 1e-3          # not an RMSNorm


def test_rmsnorm_backward(lean):
    gen = torch.Generator().manual_seed(21)
    cases, refs, tiny = [], [], []
    for n, scale in SHAPES:
        x, dy, gain = _randn(gen, n, scale=scale), _randn(gen, 1, 1, n), _randn(gen, n)
        cases.append(["rmsnorm_vjp", str(n), *floats(EPS), "0", *floats(dy), *floats(x)])
        refs.append(_grad(x.view(1, 1, n), dy, 1, None, "rms"))
        cases.append(["rmsnorm_vjp", str(n), *floats(EPS), "1", *floats(gain), *floats(dy), *floats(x)])
        refs.append(_grad(x.view(1, 1, n), dy, 1, gain, "rms"))
        if scale < 1e-3:
            tiny.append((len(cases) - 2, x, dy))
    x, dy, gain = _randn(gen, 3, 4), _randn(gen, 1, 1, 3, 4), _randn(gen, 3, 4)       # n_over = 2
    cases.append(["rmsnorm_vjp", "12", *floats(EPS), "1", *floats(gain), *floats(dy), *floats(x)])
    refs.append(_grad(x.view(1, 1, 3, 4), dy, 2, gain, "rms"))
    # a large eps (not torch_ops' default) so that ms / (ms + eps) is far from 1 at ordinary scale
    x, dy = _randn(gen, 7), _randn(gen, 1, 1, 7)
    cases.append(["rmsnorm_vjp", "7", *floats(0.5), "0", *floats(dy), *floats(x)])
    refs.append(_grad(x.view(1, 1, 7), dy, 1, None, "rms", eps=0.5))
    outs = lean(cases)
    _check(outs, refs, "rmsnorm backward")
    # the comparison can see eps inside the sqrt: without it the tiny cases differ at O(1)
    for i, x, dy in tiny:
        n = x.numel()
        ms = x.pow(2).mean()
        no_eps = dy[0, 0] / ms.sqrt() - x * (dy[0, 0] @ x) / (n * ms.sqrt() ** 3)
        assert (outs[i] - no_eps).abs().max() > 1e3 * TOL


def test_l2norm_backward(lean):
    gen = torch.Generator().manual_seed(22)
    cases, refs, tiny = [], [], []
    for n, scale in SHAPES:
        x, dy, gain = _randn(gen, n, scale=scale), _randn(gen, 1, 1, n), _randn(gen, n)
        cases.append(["l2norm_vjp", str(n), *floats(EPS), "0", *floats(dy), *floats(x)])
        refs.append(_grad(x.view(1, 1, n), dy, 1, None, "l2"))
        cases.append(["l2norm_vjp", str(n), *floats(EPS), "1", *floats(gain), *floats(dy), *floats(x)])
        refs.append(_grad(x.view(1, 1, n), dy, 1, gain, "l2"))
        if scale < 1e-3:
            tiny.append((len(cases) - 2, x, dy))
    x, dy, gain = _randn(gen, 3, 4), _randn(gen, 1, 1, 3, 4), _randn(gen, 3, 4)       # n_over = 2
    cases.append(["l2norm_vjp", "12", *floats(EPS), "1", *floats(gain), *floats(dy), *floats(x)])
    refs.append(_grad(x.view(1, 1, 3, 4), dy, 2, gain, "l2"))
    x, dy = _randn(gen, 7), _randn(gen, 1, 1, 7)
    cases.append(["l2norm_vjp", "7", *floats(0.5), "0", *floats(dy), *floats(x)])
    refs.append(_grad(x.view(1, 1, 7), dy, 1, None, "l2", eps=0.5))
    outs = lean(cases)
    _check(outs, refs, "l2norm backward")
    for i, x, dy in tiny:
        ss = x.pow(2).sum()
        no_eps = dy[0, 0] / ss.sqrt() - x * (dy[0, 0] @ x) / ss.sqrt() ** 3
        assert (outs[i] - no_eps).abs().max() > 1e3 * TOL


def test_l2norm_clamp(lean):
    """The clamped l2 norm and its backward below, above and at |x| = eps: torch's clamp_min passes no gradient at its
    threshold, so at the tie the executed backward is the floor's u / eps, as `l2normClampVjp` has it."""
    gen = torch.Generator().manual_seed(26)
    eps = 0.25
    tie = torch.tensor([0.25, 0.0], dtype=torch.float64)
    xs = [tie, torch.tensor([0.1, -0.05], dtype=torch.float64), _randn(gen, 5), _randn(gen, 5, scale=0.01),
          torch.zeros(3, dtype=torch.float64)]
    cases, refs = [], []
    for x in xs:
        n = x.numel()
        dy = _randn(gen, 1, 1, n)
        for gain in (None, _randn(gen, n)):
            weight = ["0"] if gain is None else ["1", *floats(gain)]
            cases.append(["l2norm_clamp", str(n), *floats(eps), *weight, *floats(x)])
            refs.append(torch_ops.norm(x.view(1, 1, n), (-1,), gain, eps, "l2", clamp=True))
            cases.append(["l2norm_clamp_vjp", str(n), *floats(eps), *weight, *floats(dy), *floats(x)])
            refs.append(_grad(x.view(1, 1, n), dy, 1, gain, "l2", eps, clamp=True))
    outs = lean(cases)
    _check(outs, refs, "clamped l2norm")
    # the comparison can see the tie's convention: the sphere's backward there differs at O(1)
    dy = torch.tensor([1.0, 1.0], dtype=torch.float64)
    (at_tie,) = lean([["l2norm_clamp_vjp", "2", *floats(eps), "0", *floats(dy), *floats(tie)]])
    sphere = (dy - tie * (dy @ tie) / eps ** 2) / eps
    assert (at_tie - dy / eps).abs().max() < TOL and (at_tie - sphere).abs().max() > 1


def test_layernorm_forward(lean):
    gen = torch.Generator().manual_seed(23)
    cases, refs = [], []
    for n, scale in SHAPES:
        x, gain = _randn(gen, n, scale=scale), _randn(gen, n)
        cases.append(["layernorm", str(n), *floats(EPS), "0", *floats(x)])
        refs.append(torch_ops.norm(x.view(1, 1, n), (-1,), kind="layer"))
        cases.append(["layernorm", str(n), *floats(EPS), "1", *floats(gain), *floats(x)])
        refs.append(torch_ops.norm(x.view(1, 1, n), (-1,), gain, kind="layer"))
    x, gain = _randn(gen, 3, 4), _randn(gen, 3, 4)            # normalised over two trailing dims
    cases.append(["layernorm", "12", *floats(EPS), "1", *floats(gain), *floats(x)])
    refs.append(torch_ops.norm(x.view(1, 1, 3, 4), (-2, -1), gain, kind="layer"))
    x = _randn(gen, 7)
    cases.append(["layernorm", "7", *floats(0.5), "0", *floats(x)])
    refs.append(torch_ops.norm(x.view(1, 1, 7), (-1,), eps=0.5, kind="layer"))
    outs = lean(cases)
    _check(outs, refs, "layernorm")
    # the comparison can see the centring: an uncentred RMSNorm of the same input differs at O(1)
    assert (outs[-1] - torch_ops.norm(x.view(1, 1, 7), (-1,), eps=0.5)[0, 0]).abs().max() > 1e-3


def test_layernorm_backward(lean):
    gen = torch.Generator().manual_seed(24)
    cases, refs, tiny = [], [], []
    for n, scale in SHAPES:
        # an offset mean, so the centring changes the input at O(1) relative to its centred part
        x, dy, gain = _randn(gen, n, scale=scale) + 3 * scale, _randn(gen, 1, 1, n), _randn(gen, n)
        cases.append(["layernorm_vjp", str(n), *floats(EPS), "0", *floats(dy), *floats(x)])
        refs.append(_grad(x.view(1, 1, n), dy, 1, None, "layer"))
        cases.append(["layernorm_vjp", str(n), *floats(EPS), "1", *floats(gain), *floats(dy), *floats(x)])
        refs.append(_grad(x.view(1, 1, n), dy, 1, gain, "layer"))
        if scale < 1e-3:
            tiny.append((len(cases) - 2, x, dy))
    x, dy, gain = _randn(gen, 3, 4), _randn(gen, 1, 1, 3, 4), _randn(gen, 3, 4)       # n_over = 2
    cases.append(["layernorm_vjp", "12", *floats(EPS), "1", *floats(gain), *floats(dy), *floats(x)])
    refs.append(_grad(x.view(1, 1, 3, 4), dy, 2, gain, "layer"))
    x, dy = _randn(gen, 7), _randn(gen, 1, 1, 7)
    cases.append(["layernorm_vjp", "7", *floats(0.5), "0", *floats(dy), *floats(x)])
    refs.append(_grad(x.view(1, 1, 7), dy, 1, None, "layer", eps=0.5))
    generic = len(cases) - 1
    const = torch.full((1, 1, 7), 1.7, dtype=torch.float64)         # a cotangent constant over the entries
    cases.append(["layernorm_vjp", "7", *floats(EPS), "0", *floats(const), *floats(x)])
    refs.append(_grad(x.view(1, 1, 7), const, 1, None, "layer"))
    outs = lean(cases)
    _check(outs, refs, "layernorm backward")
    assert outs[-1].abs().max() < TOL                               # annihilated: dx = 0
    # the comparison can see the centring: the RMS backward at the same point differs at O(1)
    (rms_dx,) = lean([["rmsnorm_vjp", "7", *floats(0.5), "0", *floats(dy), *floats(x)]])
    assert (outs[generic] - rms_dx).abs().max() > 1e-3
    # and eps inside the sqrt: without it the tiny cases differ at O(1)
    for i, x, dy in tiny:
        z = x - x.mean()
        n = z.numel()
        ms = z.pow(2).mean()
        no_eps = dy[0, 0] / ms.sqrt() - z * (dy[0, 0] @ z) / (n * ms.sqrt() ** 3)
        assert (outs[i] - (no_eps - no_eps.mean())).abs().max() > 1e3 * TOL


@pytest.mark.parametrize("layout", ["batch", "group"])
@pytest.mark.parametrize("with_gain", [False, True])
@pytest.mark.parametrize("scale", [1.0, 1e-6])
def test_centred_norm_channel_and_group_statistics(lean, layout, with_gain, scale):
    """Compare each BatchNorm/GroupNorm statistic with Lean, including the channel gain's placement in the VJP."""
    gen = torch.Generator().manual_seed(25)
    x = (_randn(gen, 2, 4, 3) + 3) * scale
    x.requires_grad_(True)
    dy = _randn(gen, 2, 4, 3)
    gain = _randn(gen, 4) if with_gain else None
    dims, split = ((0, 2), None) if layout == "batch" else ((1, 2), (1, 2))
    y = torch_ops.norm(x, dims, gain, kind="layer", channel_axis=1, split=split)
    (dx,) = torch.autograd.grad(y, x, grad_outputs=dy)

    def statistics(t):
        # BatchNorm: one row per channel; GroupNorm: one row per (example, group).
        return t.permute(1, 0, 2).reshape(4, 6) if layout == "batch" else t.reshape(2, 2, 2, 3).reshape(4, 6)

    gains = statistics(gain.view(1, 4, 1).expand_as(x)) if with_gain else [None] * 4
    cases, refs = [], []
    for xi, ui, wi, yi, dxi in zip(statistics(x), statistics(dy), gains, statistics(y), statistics(dx), strict=True):
        weight = ["0"] if wi is None else ["1", *floats(wi)]
        cases.append(["layernorm", "6", *floats(EPS), *weight, *floats(xi)])
        refs.append(yi)
        cases.append(["layernorm_vjp", "6", *floats(EPS), *weight, *floats(ui), *floats(xi)])
        refs.append(dxi)
    _check(lean(cases), refs, f"{layout} norm statistics")
    # Omitting the batch reduction or the group split changes the operation at O(1).
    wrong_dims = (2,) if layout == "batch" else dims
    wrong = torch_ops.norm(x, wrong_dims, None if gain is None else gain.view(1, 4, 1), kind="layer")
    assert (y - wrong).abs().max() > 1e3 * TOL
