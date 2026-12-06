"""The primitives' computations as pure torch functions, and what the executor shares across primitives.

The torch computations the primitives run (`Primitive.run`), with no model state, so differential tests can
evaluate exactly the same code
against an independent reference (e.g. the executable Lean definitions in `formal/`), so the formalized and
the executed computation are the same functions. How `GraphModel` runs each op kind, initialises its parameter,
predicts its init RMS and its base constants is the execution half of its primitive (`tensor_engine.primitives`),
which calls these functions.
Layouts: activations are ``(batch, positions, *dims)`` and weights are ``(*out_dims, *in_dims)``.
"""
from __future__ import annotations

import math
from fractions import Fraction
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from typing import Callable, Mapping

import torch
import torch.nn.functional as F

from .activations import function, resolve, torch_functions
from .errors import UnsupportedMeasurementError
from .primitives.rope import ROPE_BASE
from .exponents import Mono, is_mono
from .graph import DENSE, ONE_HOT, POSITION_INDEX, CountExpr, Dim, Op, Tensor, count_value
from .init_law import InitLaw
from .primitives.base import Moments

ACTIVATIONS = torch_functions()      # name -> executed function (`activations.ACTIVATIONS`)


def delta_rule(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, decay: torch.Tensor | None = None,
               beta: torch.Tensor | None = None, erase: bool = True) -> torch.Tensor:
    """The gated delta-rule scan, computed in its inputs' promoted dtype, at least float32 (the recurrent state)."""
    B, T, dk, dv = q.shape[0], q.shape[1], q.shape[-1], v.shape[-1]
    lead = tuple(q.shape[2:-1])
    H = math.prod(lead)
    dtype = torch.float32
    for x in (q, k, v, decay, beta):
        dtype = dtype if x is None else torch.promote_types(dtype, x.dtype)
    qf, kf = q.reshape(B, T, H, dk).to(dtype), k.reshape(B, T, H, dk).to(dtype)
    vf = v.reshape(B, T, H, dv).to(dtype)
    af = None if decay is None else decay.reshape(B, T, H, -1).to(dtype)
    bf = None if beta is None else beta.reshape(B, T, H, 1, 1).to(dtype)
    state = torch.zeros(B, H, dk, dv, dtype=dtype, device=q.device)
    outs = []
    for t in range(T):
        if af is not None:
            state = af[:, t].unsqueeze(-1) * state
        write = kf[:, t].unsqueeze(-1)
        if bf is not None:
            write = bf[:, t] * write
        if erase:
            state = state - write * torch.einsum("bhk,bhkv->bhv", kf[:, t], state).unsqueeze(-2)
        state = state + write * vf[:, t].unsqueeze(-2)
        outs.append(torch.einsum("bhk,bhkv->bhv", qf[:, t], state))
    return torch.stack(outs, 1).reshape(B, T, *lead, dv).to(v.dtype)


def sinkhorn(logits: torch.Tensor, iters: int = 20, eps: float = 1e-6) -> torch.Tensor:
    """Project square logits by alternating row and column normalisations."""
    x = logits.softmax(dim=-1) + eps
    x = x / (x.sum(dim=-2, keepdim=True) + eps)
    for _ in range(iters - 1):
        x = x / (x.sum(dim=-1, keepdim=True) + eps)
        x = x / (x.sum(dim=-2, keepdim=True) + eps)
    return x


def linear(x: torch.Tensor, w: torch.Tensor, n_out: int, n_in: int, factor: float = 1.0,
           transpose: bool = False) -> torch.Tensor:
    """y = factor * W x over the trailing ``n_in`` dims of x (``transpose``: W^T x over ``n_out``)."""
    matrix = w.flatten(n_out).flatten(0, n_out - 1) if n_out > 1 else w.flatten(1)   # (out, in)
    if transpose:
        flat = x.flatten(-n_out) if n_out > 1 else x
        y = flat @ matrix
        out = y.unflatten(-1, w.shape[n_out:]) if n_in > 1 else y
    else:
        flat = x.flatten(-n_in) if n_in > 1 else x
        y = flat @ matrix.T
        out = y.unflatten(-1, w.shape[:n_out]) if n_out > 1 else y
    return out * factor


def lookup(ids: torch.Tensor, w: torch.Tensor, n_out: int, factor: float = 1.0, transpose: bool = False) -> torch.Tensor:
    """`linear` of the one-hot of ``ids`` over w's one summed dim, as a row gather: exact up to the sign of a zero, as a
    one-hot row's product sums one term (the others are exact zeros)."""
    matrix = w.flatten(n_out).flatten(0, n_out - 1) if n_out > 1 else w.flatten(1)   # (out, in)
    kept = w.shape[n_out:] if transpose else w.shape[:n_out]
    y = (matrix if transpose else matrix.T)[ids]
    return (y.unflatten(-1, kept) if len(kept) > 1 else y) * factor


def _pre_padded(x: torch.Tensor, padding, padding_mode: str, pre_padding) -> tuple[torch.Tensor, object]:
    """``x`` pre-padded by a non-zeros ``padding_mode`` (its padding then 0), else ``x`` and ``padding`` as given."""
    if padding_mode == "zeros":
        return x, padding
    if pre_padding is None:
        raise ValueError(f"convolution padding mode {padding_mode!r} requires explicit pre-padding")
    return F.pad(x, pre_padding, mode=padding_mode), 0


def convolution(x: torch.Tensor, w: torch.Tensor, factor: float, kernel_size: tuple[int, ...],
                stride: int | tuple[int, ...] = 1, padding: int | tuple[int, ...] | str = 0,
                dilation: int | tuple[int, ...] = 1, groups: int = 1,
                padding_mode: str = "zeros", pre_padding: tuple[int, ...] | None = None) -> torch.Tensor:
    """Execute an N-D convolution (N = len(kernel_size)) whose engine weight has a flattened kernel dimension."""
    weight = w.reshape(-1, w.shape[-2], *kernel_size)
    x, padding = _pre_padded(x, padding, padding_mode, pre_padding)
    convolve = getattr(F, f"conv{len(kernel_size)}d")
    return convolve(x, weight, stride=stride, padding=padding, dilation=dilation, groups=groups) * factor


def convolution_patches(x: torch.Tensor, kernel_size: tuple[int, ...], stride: int | tuple[int, ...] = 1,
                        padding: int | tuple[int, ...] | str = 0, dilation: int | tuple[int, ...] = 1, groups: int = 1,
                        padding_mode: str = "zeros",
                        pre_padding: tuple[int, ...] | None = None) -> torch.Tensor | str:
    """`convolution`'s input ``x`` (batch, channels, *space) as the rows its weight gradient sums, float64 (rows,
    groups, channels per group x taps): per output position and group, its padded, strided, dilated patch; or why
    not (a string padding other than "valid", channels not split by ``groups``)."""
    rank = len(kernel_size)
    x, padding = _pre_padded(x.detach().double(), padding, padding_mode, pre_padding)
    if isinstance(padding, str) and padding != "valid":
        return f"padding {padding!r} is not read"
    if x.shape[1] % groups:
        return f"{x.shape[1]} channels do not split into {groups} groups"
    stride, dilation = ((v,) * rank if isinstance(v, int) else tuple(v) for v in (stride, dilation))
    if padding not in ("valid", 0):
        pads = (padding,) * rank if isinstance(padding, int) else tuple(padding)
        x = F.pad(x, [p for pad in reversed(pads) for p in (pad, pad)])
    for axis, (k, s, d) in enumerate(zip(kernel_size, stride, dilation)):      # windows of k taps d apart
        x = x.unfold(2 + axis, d * (k - 1) + 1, s)[..., ::d]
    # (batch, channels, *positions, *taps) -> (rows, groups, channels per group x taps)
    return x.movedim(1, 1 + rank).reshape(-1, groups, x.shape[1] // groups * math.prod(kernel_size))


class _Embedding(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, w, factor, padding_idx, scale_grad_by_freq, transpose):
        matrix = w.T if transpose else w
        ctx.save_for_backward(x, matrix)
        ctx.factor, ctx.padding_idx, ctx.scale_grad_by_freq, ctx.transpose = (
            factor, padding_idx, scale_grad_by_freq, transpose)
        return (x @ matrix.T) * factor

    @staticmethod
    def backward(ctx, grad):
        x, matrix = ctx.saved_tensors
        weighted = x
        if ctx.scale_grad_by_freq:
            counts = x.sum(tuple(range(x.ndim - 1)), keepdim=True).clamp_min(1)
            weighted = x / counts
        grad_matrix = torch.einsum("...o,...i->oi", grad, weighted) * ctx.factor
        if ctx.padding_idx is not None:
            grad_matrix[:, ctx.padding_idx] = 0
        grad_w = grad_matrix.T if ctx.transpose else grad_matrix
        return grad @ matrix * ctx.factor, grad_w, None, None, None, None


def embedding(x: torch.Tensor, w: torch.Tensor, factor: float = 1.0, padding_idx: int | None = None,
              scale_grad_by_freq: bool = False, transpose: bool = False) -> torch.Tensor:
    """Dense one-hot embedding with PyTorch's padding and repeated-token gradient semantics."""
    return _Embedding.apply(x, w, factor, padding_idx, scale_grad_by_freq, transpose)


def renorm_columns_(stored: torch.Tensor, columns: torch.Tensor, multiplier: float, radius: float, p: float,
                    axis: int = -1) -> None:
    """torch's ``embedding_renorm_`` of the masked columns of ``multiplier * stored`` (a column: an index of stored
    ``axis``), in place on ``stored`` and outside autograd (the gradient sees the renormalised values)."""
    with torch.no_grad():
        matrix = stored.movedim(axis, -1)
        norms = abs(multiplier) * torch.linalg.vector_norm(matrix.reshape(-1, matrix.shape[-1]), p, dim=0)
        scale = torch.where(norms > radius, radius / (norms + 1e-7), torch.ones_like(norms))
        scale = torch.where(columns, scale, torch.ones_like(scale))
        matrix.mul_(scale)


def grouped(x: torch.Tensor, w: torch.Tensor, n_group: int, n_out: int, n_in: int, batched: bool,
            factor: float = 1.0) -> torch.Tensor:
    """A stack of independent matrices w (*group, *out, *in): y[..., g, o] = sum_i w[g, o, i] x[..., g, i] (batched:
    x's ``n_group`` dims just before its ``n_in`` feature dims) or x[..., i] (broadcast), times the fused factor.
    Output (..., *group, *out)."""
    group, out = w.shape[:n_group], w.shape[n_group:n_group + n_out]
    matrix = w.reshape(group.numel(), out.numel(), -1)                       # (G, O, I)
    if batched:
        flat = x.reshape(*x.shape[:x.dim() - n_group - n_in], group.numel(), -1)    # (..., G, I)
        y = torch.einsum("...gi,goi->...go", flat, matrix)
    else:
        flat = x.reshape(*x.shape[:x.dim() - n_in], -1)                     # (..., I)
        y = torch.einsum("...i,goi->...go", flat, matrix)
    return y.reshape(*y.shape[:-2], *group, *out) * factor


_chooser: ContextVar = ContextVar("selection_chooser", default=None)


@contextmanager
def selection_chooser(choose):
    """Within the block every top-k selection is ``choose(draw)`` (``draw()`` ranks afresh), e.g. a cache."""
    token = _chooser.set(choose)
    try:
        yield
    finally:
        _chooser.reset(token)


def select(draw):
    """A top-k selection the engine's rules hold fixed over a step (the `selection_chooser`'s, else ``draw()``)."""
    choose = _chooser.get()
    return draw() if choose is None else choose(draw)


def route(scores: torch.Tensor, values: torch.Tensor, k: int, normalize: bool = True, scale: float = 1.0,
          bias: torch.Tensor | None = None, index: torch.Tensor | None = None, eps: float = 0.0) -> torch.Tensor:
    """Top-k routing: scores (..., N), values (..., N, *d). Per position the k members with the largest
    ``scores + bias`` (the bias, if any, changes the selection only and gets no gradient); their weights are the
    scores (over ``eps`` plus their sum if ``normalize``) times ``scale``; out (..., *d) = sum of weight x value."""
    lead = scores.dim() - 1
    flat = values.reshape(*values.shape[:lead + 1], -1)                      # (..., N, D)
    if index is None:
        biased = scores if bias is None else scores + bias.detach()
        index = select(lambda: biased.detach().topk(k, dim=-1).indices)      # (..., k)
    elif index.shape != scores.shape[:-1] + (k,):
        raise ValueError(f"route: selection has shape {tuple(index.shape)}, expected {scores.shape[:-1] + (k,)}")
    weights = scores.gather(-1, index)
    if normalize:
        total = weights.sum(-1, keepdim=True)
        weights = weights / (total + eps if eps else total)
    chosen = flat.gather(lead, index.unsqueeze(-1).expand(*index.shape, flat.shape[-1]))   # (..., k, D)
    out = (weights.unsqueeze(-1) * chosen).sum(lead) * scale
    return out.reshape(*out.shape[:-1], *values.shape[lead + 1:])


def bias(x: torch.Tensor, b: torch.Tensor, axis: int | None = None) -> torch.Tensor:
    if axis is None:
        return x + b
    shape = [1] * x.dim()
    shape[axis] = b.numel()
    return x + b.reshape(shape)


def indexed_bias(x: torch.Tensor, b: torch.Tensor, index) -> torch.Tensor:
    """Scores (B, Tq, Tk, *x dims) plus row ``index[q][k]`` of the table ``b`` (rows, *a suffix of the x dims), shared
    along the other dims; -1 adds nothing."""
    index = torch.as_tensor(index, dtype=torch.long, device=x.device)
    if tuple(index.shape) != tuple(x.shape[1:3]):
        raise ValueError(f"an index table of shape {tuple(index.shape)} for (query, key) extents {tuple(x.shape[1:3])}")
    rows = torch.cat([b, b.new_zeros((1, *b.shape[1:]))])    # row -1: the zero row
    shared = (1,) * (x.dim() - 3 - (b.dim() - 1))
    return x + rows[index].reshape(*index.shape, *shared, *b.shape[1:])


def mix_streams(mixing: torch.Tensor, stream: torch.Tensor) -> torch.Tensor:
    """Mix source streams into targets: ``out[..., k, :] = sum_j mixing[..., j, k] * stream[..., j, :]``."""
    lead = mixing.dim() - 2
    extra = stream.dim() - lead - 1
    return (mixing.reshape(*mixing.shape, *([1] * extra)) * stream.unsqueeze(lead + 1)).sum(lead)


def write_streams(write: torch.Tensor, branch: torch.Tensor) -> torch.Tensor:
    """Write one branch into every stream, weighted by the stream coefficients."""
    lead = write.dim() - 1
    return write.reshape(*write.shape, *([1] * (branch.dim() - lead))) * branch.unsqueeze(lead)


def hyper_update(stream: torch.Tensor, mixing: torch.Tensor, write: torch.Tensor, branch: torch.Tensor,
                 factor: float = 1.0) -> torch.Tensor:
    """Apply source-to-target stream mixing and add a weighted branch write."""
    return mix_streams(mixing, stream) + factor * write_streams(write, branch)


def hyper_residual(stream: torch.Tensor, mixing: torch.Tensor, write: torch.Tensor,
                   branch: torch.Tensor) -> torch.Tensor:
    """Apply ``hyper_update`` with unit branch factor."""
    return hyper_update(stream, mixing, write, branch)


def act(x: torch.Tensor, fn: str) -> torch.Tensor:
    """The registry activation ``fn`` (a family member's key: `activations.key`)."""
    return function(ACTIVATIONS, fn, lambda activation: resolve(activation.torch))(x)


def per_group(x: torch.Tensor, dims: tuple[int, ...], split: tuple[int, int] | None, reduce) -> torch.Tensor:
    """``reduce(grouped, axes)`` with the ``split`` axis (axis, groups) of ``x`` unflattened into (groups, rest) and
    ``dims`` shifted to match, the result flattened back (no split: ``reduce(x, dims)``)."""
    if split is None:
        return reduce(x, dims)
    axis, groups = split[0] % x.dim(), split[1]
    grouped = x.unflatten(axis, (groups, -1))
    return reduce(grouped, tuple(d + (d >= axis) for d in (d % x.dim() for d in dims))).flatten(axis, axis + 1)


def channel_gain(w: torch.Tensor, channel: int, rank: int) -> torch.Tensor:
    """``w`` laid along axis ``channel`` of a rank-``rank`` tensor."""
    return w.reshape([w.numel() if k == channel % rank else 1 for k in range(rank)])


def norm(x: torch.Tensor, dims: tuple[int, ...], gain: torch.Tensor | None = None, eps: float = 1e-12,
         kind: str = "rms", clamp: bool = False, channel_axis: int | None = None,
         split: tuple[int, int] | None = None) -> torch.Tensor:
    """Normalise over ``dims``, optionally times a gain along the trailing dims: "rms" (RMSNorm, entries of size 1),
    "layer" (centred first) or "l2" (unit L2 norm, entries of size D^-1/2). ``clamp``: the l2 norm is clamped below at
    ``eps`` (``F.normalize``) instead of ``eps`` added to its square; a norm equal to ``eps`` is clamped (``clamp_min``
    passes no gradient at its threshold). ``channel_axis``: the gain lies along that axis;
    one not in ``dims`` is BatchNorm's (a layer norm over every other axis). ``split``: (axis, groups), the entries of
    that reduced axis in ``groups`` contiguous groups, one statistic each (GroupNorm)."""
    dims = tuple(sorted(axis % x.dim() for axis in dims))
    channel = None if channel_axis is None else channel_axis % x.dim()
    if channel is not None and channel not in dims:      # BatchNorm: torch's own kernel
        if kind != "layer" or split is not None or dims != tuple(k for k in range(x.dim()) if k != channel):
            raise ValueError(f"an unreduced channel axis is an ungrouped layer norm's over every other axis, not a "
                             f"{kind} norm over {dims} split {split}")
        return F.batch_norm(x.movedim(channel, 1), None, None, gain, None, True, 0.0, eps).movedim(1, channel)
    if channel is not None and gain is not None:
        gain = channel_gain(gain, channel, x.dim())
    if split is not None:
        axis, groups = split[0] % x.dim(), split[1]
        if axis not in dims or x.shape[axis] % groups:
            raise ValueError(f"{groups} groups of axis {axis} (size {x.shape[axis]}) of a norm over {dims}")
        out = per_group(x, dims, split, lambda grouped, axes: norm(grouped, axes, eps=eps, kind=kind, clamp=clamp))
        return out if gain is None else out * gain
    if kind == "layer":
        x = x - x.mean(dims, keepdim=True)
    if kind == "l2":
        if clamp:       # `F.normalize`'s form: its norm has a finite gradient at zero
            out = x / torch.linalg.vector_norm(x, dim=dims, keepdim=True).clamp_min(eps)
        else:
            out = x * torch.rsqrt(x.pow(2).sum(dims, keepdim=True) + eps)
    else:
        out = x * torch.rsqrt(x.pow(2).mean(dims, keepdim=True) + eps)
    return out if gain is None else out * gain


def gain(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    return x * w            # w varies along a suffix of x's dims


def contract(q: torch.Tensor, k: torch.Tensor, n_over: int, factor: float = 1.0) -> torch.Tensor:
    """Scores: (B, Tq, *lead, d) x (B, Tk, *lead, d) -> (B, Tq, Tk, *lead), times the fused factor."""
    q = q.flatten(-n_over) if n_over > 1 else q
    k = k.flatten(-n_over) if n_over > 1 else k
    return torch.einsum("bq...d,bk...d->bqk...", q, k) * factor


def residual(x: torch.Tensor, branch: torch.Tensor, factor: float = 1.0) -> torch.Tensor:
    return x + factor * branch


NORMALIZED_EPS = 1e-12      # `normalized_residual`'s renormalisation


def interpolated(x: torch.Tensor, branch: torch.Tensor, step: torch.Tensor, factor: float = 1.0) -> torch.Tensor:
    """nGPT's h = x + factor * step * (branch - x), which `normalized_residual` renormalises."""
    return x + factor * step * (branch - x)


def normalized_residual(x: torch.Tensor, branch: torch.Tensor, step: torch.Tensor, factor: float = 1.0,
                        eps: float | None = None, n_over: int = 1) -> torch.Tensor:
    """nGPT: h = x + factor * step * (branch - x), renormalised (RMS over the trailing ``n_over`` dims: all
    of the stream's feature dims); ``eps`` None: `NORMALIZED_EPS` as it is at the call."""
    h = interpolated(x, branch, step, factor)
    eps = NORMALIZED_EPS if eps is None else eps
    return h * torch.rsqrt(h.pow(2).mean(tuple(range(-n_over, 0)), keepdim=True) + eps)


def dropout(x: torch.Tensor, p: float, per_example: bool = False) -> torch.Tensor:
    """Inverted dropout m x / (1 - p) with a fresh mask: per coordinate, or one value per example (dim 0) shared over
    its positions and features (drop-path)."""
    if p == 0:
        return x
    if not per_example:
        return torch.nn.functional.dropout(x, p, training=True)
    # drawn as timm's drop_path and torchvision's stochastic_depth draw it, so a module using them replays exactly
    return x * x.new_empty((x.shape[0],) + (1,) * (x.dim() - 1)).bernoulli_(1 - p).div_(1 - p)


def rope(x: torch.Tensor, lead: int, base: float = ROPE_BASE, inverse: bool = False,
         position_scale: float = 1, frequencies: torch.Tensor | None = None) -> torch.Tensor:
    """Rotate-half RoPE over the last dim of x (B, T, *heads, d); ``lead`` is the number of dims between
    T and the last and ``position_scale`` spaces positions uniformly. ``frequencies`` (d/2 of them, e.g. a module's
    inverse-frequency buffer) replace base^(-2i/d)."""
    T, d = x.shape[1], x.shape[-1]
    if isinstance(d, int) and d % 2:
        raise ValueError(f"rope: rotary feature dimension must be even, got {d}")
    angles = rope_angles(T, d, base, position_scale, x.dtype, x.device, frequencies)
    cos, sin = angles.cos(), angles.sin()
    shape = (1, T) + (1,) * lead + (d // 2,)
    cos, sin = cos.view(shape), sin.view(shape)
    x1, x2 = x[..., : d // 2], x[..., d // 2:]
    if inverse:
        return torch.cat([x1 * cos + x2 * sin, -x1 * sin + x2 * cos], dim=-1)
    return torch.cat([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1)


def rope_angles(T: int, d: int, base: float = ROPE_BASE, position_scale: float = 1, dtype=torch.float64,
                device=None, frequencies: torch.Tensor | None = None) -> torch.Tensor:
    """The rotation angle of each position and feature pair (i, i + d/2), (T, d/2)."""
    inv = base ** (-torch.arange(0, d, 2, device=device, dtype=dtype) / d) if frequencies is None else \
        frequencies.to(device=device, dtype=dtype)
    return (torch.arange(T, device=device, dtype=dtype) * position_scale)[:, None] * inv[None]


# ===== what the executor shares across primitives =======================================================
# How each op kind runs, initialises its parameter, predicts its init RMS and its base constants is its primitive's
# execution half (`tensor_engine.primitives`); this module holds the torch computations they call, the context they
# run in and the graph inputs' encodings.


class _Undeclared(ValueError):
    """A count with no declared reference extent (`Context.check_extent` refuses it)."""


@dataclass
class Context:
    """What an op's execution needs besides its inputs and parameter, at the model's current shape.
    Model quantities are callables of the op (not every op has a factor or an init scale)."""
    size: Callable[[Dim], int]                    # a dim's size at the current shape
    base_size: Callable[[Dim], float]             # a dim's size at the base shape (real for a growing dim of the limit)
    factor: Callable[[Op], float]                 # the op's fused multiplier (fixed, or derived x its base value)
    init_scale: Callable[[Op], float | None]      # its parameter's init scale from the rules (None: zero init)
    multiplier: Callable[[Op], float]             # its parameter's forward multiplier
    base_residuals: Callable[[Op], int]           # residual ops of the op's stream at the base shape
    base_std: Mapping[str, float]                 # per-parameter base init std overrides
    unit: bool = False                            # unit scaling: stored weights start at unit entries
    seq_len: int | None = None                    # positions (init-RMS prediction)
    batch: int | None = None                      # sequences (init-RMS prediction of a batch reduction)
    ratios: Mapping[str, float] = field(default_factory=dict)      # axis -> current / base (`Shape.ratios`)
    position_extents: Mapping[tuple[str, int], tuple[int, Mono | None]] = field(default_factory=dict)  # `Graph`'s
    notes: dict = field(default_factory=dict)     # what an op hands its consumers in one prediction pass
    moments: Mapping | None = None                # each tensor's moments so far in a prediction pass (its state)
    stated: dict = field(default_factory=dict)    # the assumptions the rules of one prediction pass applied (`state`)
    init_op: Callable[[Op], Op] | None = None     # the use a parameter is initialised at (None: the op itself)
    training: bool = True                         # training mode (random ops such as dropout draw their masks)
    dtype: torch.dtype = torch.float32            # execution and init-moment prediction dtype
    runtime_size: Callable[[str, int], int] | None = None  # source input axis extent during execution
    constant: Callable[[Op, str], float] | None = None     # transferred numeric op attribute
    buffer: Callable[[str], torch.Tensor] | None = None     # fixed graph buffer at the current build
    init_law: InitLaw = InitLaw.GAUSSIAN          # how random parameters are drawn (`init_law`)
    factor_scale: Callable[[Op], Mono] | None = None  # how `factor` grows (`lipschitz.factor`)
    forward_scale: Callable[[str], Mono | None] | None = None  # how a tensor's init RMS grows (`GraphModel.forward_scale`)
    init_growth: Callable[[str], Mono | None] | None = None  # the same, no grown part read (`GraphModel.init_growth`)
    guard_shape_counts: bool = True                  # off for the frontend's unscaled execution comparison
    base_seq: int | None = None
    base_batch: int | None = None
    sign_symmetric: Callable[[Tensor], bool] | None = None   # a tensor's law at init derived invariant under negation
    draws: Callable | None = None                 # the graph's init provenance (None: nothing is certified)

    def state(self, assumption) -> None:
        """Record an assumption a prediction rule applied (`GraphModel.init_stated`)."""
        self.stated[assumption] = None

    def numel(self, dims) -> int:
        return math.prod(self.size(d) for d in dims)

    def check_extent(self, op, axis, expr, actual: int) -> None:
        """Check an executed axis whose reference count a shape rule reads."""
        if not self.guard_shape_counts:
            return
        expected = self._declared_extent(op, axis, expr)
        if expected <= 0:
            raise ValueError(f"{op.output.name}: {axis} has nonpositive declared extent {expected}")
        if actual != expected:
            raise ValueError(f"{op.output.name}: {axis} has extent {actual}, expected {expected}")

    def declared_extent(self, op, axis, expr, reference: bool = False) -> int | None:
        """``expr`` at this shape (``reference``: at the reference build, every ratio 1) where every count it reads is
        declared; else None."""
        try:
            return self._declared_extent(op, axis, expr, reference)
        except _Undeclared:
            return None

    def _declared_extent(self, op, axis, expr, reference: bool = False) -> int:
        """Evaluate a build count (``reference``: at the reference build). Bare growing axes use a unit reference when
        none was supplied."""
        graph = op.graph

        def check_base(base):
            if base is not None and base <= 0:
                raise ValueError(f"{op.output.name}: {axis} has nonpositive reference extent {base}")

        def scaled(scale, base):
            check_base(base)
            ratios = {axis: 1 if reference else self.ratios.get(axis, 1) for axis in scale.axes}
            return scale.count(ratios, 1 if base is None else base)

        def leaf(value):
            if isinstance(value, Dim):
                check_base(self.base_size(value))
                return self.base_size(value) if reference else self.size(value)
            if value == "batch" and (self.base_batch is not None or graph.batch.axes & self.ratios.keys()):
                return scaled(graph.batch, self.base_batch)
            if value is None:
                value = graph.seq
            if is_mono(value) and (self.base_seq is not None or value.powers):
                return scaled(value, self.base_seq)
            if isinstance(value, tuple) and value[1:] in self.position_extents:
                base, scale = self.position_extents[value[1:]]
                check_base(base)
                if scale is not None:
                    return base if reference else self.position_count(value)
                if reference or all(ratio == 1 for ratio in self.ratios.values()):
                    return base
            raise _Undeclared(f"{op.output.name}: {axis} has no declared reference extent")

        return count_value(expr, leaf)

    def distinct(self, t: Tensor, axes, free: tuple[int, ...] = ()) -> bool:
        """Whether ``t``'s entries at coordinates differing along its feature ``axes`` (whatever they are along
        ``free``) are certified to read distinct init draws (`provenance.repeated`): independent along them."""
        from .provenance import repeated
        return self.draws is not None and not repeated(t, axes, self.draws(), free)

    def copies(self, t: Tensor, axes) -> bool:
        """Whether ``t``'s entries along its feature ``axes`` are certified copies of one (`provenance.copies`)."""
        from .provenance import copies
        return self.draws is not None and copies(t, axes, self.draws())

    def fresh(self, op: Op) -> bool:
        """Whether ``op``'s parameter is certified a draw none of its inputs reads (`provenance.reads_own_draw`)."""
        from .provenance import reads_own_draw
        return self.draws is not None and not reads_own_draw(op, self.draws())

    def disjoint(self, a: Tensor, b: Tensor) -> bool:
        """Whether ``a`` and ``b`` are certified to read no common init draw (`provenance.common`): independent."""
        from .provenance import common
        return self.draws is not None and not common(a, b, self.draws())

    def position_count(self, expr: CountExpr) -> int:
        """The exact count ``expr`` (`graph.Count`) at this shape: a graph input's axis is its traced base extent
        scaled to the current ratios (as `Shape.size`; an extent of no power-law scale is known at the base only)."""
        def leaf(expr):
            if isinstance(expr, Dim):
                return self.size(expr)
            if expr is None or expr == "batch":
                count = self.seq_len if expr is None else self.batch
                if count is None:
                    raise ValueError(f"a count of the {'positions' if expr is None else 'batch'} needs its size")
                return count
            if expr[1:] not in self.position_extents:
                raise ValueError(f"position count requires concrete extent for input {expr[1]!r} axis {expr[2]}")
            base, scale = self.position_extents[expr[1:]]
            if scale is None:
                if any(ratio != 1 for ratio in self.ratios.values()):
                    raise UnsupportedMeasurementError(f"input {expr[1]!r} axis {expr[2]}: its traced extents are not a "
                                                      "power law of the scaling axes, so its count is known at the "
                                                      "base shape only")
                return base
            missing = sorted(set(scale.axes) - set(self.ratios))
            if missing:
                raise ValueError(f"input {expr[1]!r} axis {expr[2]}: its count needs the ratio of axis {missing[0]!r}")
            return max(1, scale.count(self.ratios, base))
        return count_value(expr, leaf)

    def input_extents(self, name: str) -> list[int]:
        """The counts at this shape of graph input ``name``'s recorded position axes (`position_count`; none for an input
        of a hand-built graph)."""
        return [self.position_count(("input", name, k)) for input_name, k in self.position_extents if input_name == name]

    def numeric(self, op: Op, attribute: str) -> float:
        return op.attrs[attribute] if self.constant is None else self.constant(op, attribute)


# ----- graph inputs ---------------------------------------------------------------------------------------------

@dataclass(frozen=True)
class Encoding:
    """How a graph input with this encoding (`Graph.input`) is executed. ``build(tokens, size)``: its value from
    the token ids (None: it must be given to `GraphModel.forward`). ``moments(size, input_rho)``: its init
    `Moments`. Which encodings a linear map reads by column lookup: `param_geometry.LOOKUP_ENCODINGS`. ``from_ids``:
    ``build`` reads the ids' values (not only their shape)."""
    build: Callable | None
    moments: Callable[[int, float | None], Moments]
    from_ids: bool = False
    # probability that two uses in different sequences hold the identical input (given the input's size and the
    # sequence length): a token id repeats with chance 1/size, a position index at the same position of two sequences
    identical_across: Callable[[int, int], float] = lambda size, seq_len: 0.0
    # the indices a sequence of seq_len uses holds, when the encoding fixes them (None: the data does): its least size
    indices: Callable[[int], int | None] = lambda seq_len: None
    # the ids an executed value holds, flattened (``build``'s inverse; None: it reads none)
    ids: Callable[[torch.Tensor], torch.Tensor] | None = None


def token_range(t, size_of: Callable) -> int:
    """How many token ids a draw for lookup input ``t`` covers (``size_of``: a dim's size): its table's rows, or for
    computed ids (`graph.IdMap`) their tokens' domain."""
    return size_of(t.dims[0] if t.ids is None else t.ids.domain)


def shared_range(ranges: list[int]) -> int:
    """The range one token draw covers for inputs of these token ``ranges``: the largest, each read folded to its own
    (`input_ids`), uniform only where every range divides it (else refused)."""
    largest = max(ranges, default=1)
    if any(largest % r for r in ranges):
        raise ValueError(f"one token draw over {largest} ids folds unevenly to the ranges {sorted(set(ranges))}")
    return largest


def token_grid(domain: int, positions: int, dtype, span: int = 0, time_first: bool = False):
    """Chunks of (batch, positions) token ids below ``domain`` in ``dtype`` (``time_first``: as (positions, batch)):
    each id at every one of ``positions``, or (``span``) every tuple over ``span`` positions; the one grid trace
    enumeration and the runtime law replay a map on."""
    grid = (torch.cartesian_prod(*[torch.arange(domain)] * span).reshape(-1, span) if span else
            torch.arange(domain)[:, None].expand(domain, positions))
    chunk = max(1, 2 ** 22 // grid.shape[1])
    for start in range(0, len(grid), chunk):
        part = grid[start:start + chunk].to(dtype)
        yield (part.T if time_first else part).contiguous()


def replayed(m, tokens: torch.Tensor, time_first: bool) -> torch.Tensor:
    """Map ``m`` on a `token_grid` chunk, its output as (batch, positions)."""
    out = m(tokens)
    return out.T if time_first else out


_REPLAYED: dict = {}        # (map, domain, table) -> the count a map replayed at an untraced size reaches


def _map(t, size_of: Callable):
    """``t``'s map at the current sizes; at an untraced size, refused where the rows it reaches depart from its count's
    law (`graph.IdMap.count`: exact at the traced builds only)."""
    ids, below, rows = t.ids, token_range(t, size_of), size_of(t.dims[0])
    found = ids.at(below, rows)
    if (below, rows) in ids.traced or (found, below, rows) in _REPLAYED:
        return found
    reached = set()
    for tokens in token_grid(below, ids.positions, ids.dtype, time_first=ids.time_first):
        reached.update(found(tokens).unique().tolist())
    ratio = {axis: Fraction(e) / Fraction(ids.domain.size.get(axis)) for axis, e in ids.count.powers}
    if any(not ids.domain.size.get(axis) for axis, _ in ids.count.powers) or len(set(ratio.values())) > 1 or \
            len(reached) != ids.offset + round((ids.rows - ids.offset) * (below / ids.domain.base_size)
                                               ** float(next(iter(ratio.values()), 0))):
        raise ValueError(f"input {t.name!r}: its map reaches {len(reached)} rows at {below} token ids, off its count's "
                         f"law {ids.count} (read at the traced builds)")
    _REPLAYED[found, below, rows] = len(reached)
    return found


def input_ids(t, tokens: torch.Tensor, size_of: Callable, fold: bool = False) -> torch.Tensor:
    """The rows lookup input ``t`` reads at token ids ``tokens`` (below `token_range`, or ``fold``: a draw over a
    larger range read modulo its own, uniform where its range divides the draw's): the tokens, or their map's rows,
    each checked to lie in its table; an input not built from ids reads none (`Encoding.from_ids`)."""
    if not ENCODINGS[t.encoding].from_ids:
        return tokens
    below, rows = token_range(t, size_of), size_of(t.dims[0])
    tokens = tokens % below if fold else tokens
    if tokens.numel() and (int(tokens.min()) < 0 or int(tokens.max()) >= below):
        raise ValueError(f"input {t.name!r} reads token ids below {below}, not "
                         f"{int(tokens.min())}..{int(tokens.max())}")
    found = tokens if t.ids is None else _map(t, size_of)(tokens.to(t.ids.dtype)).long()
    if found.numel() and (int(found.min()) < 0 or int(found.max()) >= rows):
        raise ValueError(f"input {t.name!r}: its map reads rows {int(found.min())}..{int(found.max())} of {rows}")
    return found


def id_reads(t, size_of: Callable, probs=None, positions: int | None = None) -> tuple[torch.Tensor, dict[int, int]]:
    """(the probability of each of lookup input ``t``'s rows at a position its map reads a token at: its tokens uniform
    or by ``probs``; {row: the positions per sequence reading it whatever the tokens (a pad id)}), at ``positions`` per
    sequence (default: its traced length)."""
    below, rows = token_range(t, size_of), size_of(t.dims[0])
    weights = torch.full((below,), 1.0 / below, dtype=torch.float64) if probs is None else \
        torch.as_tensor(probs, dtype=torch.float64)
    if len(weights) != below:
        raise ValueError(f"input {t.name!r}: a token law of {len(weights)} entries for {below} token ids")
    if t.ids is None:
        return weights, {}
    def outs():
        for tokens in token_grid(below, positions or t.ids.positions, t.ids.dtype, time_first=t.ids.time_first):
            found = input_ids(t, tokens, size_of)
            yield found.T if t.ids.time_first else found
    low = high = None                                               # pass 1: a position read alike by every token
    for out in outs():
        low = out.min(0).values if low is None else torch.minimum(low, out.min(0).values)
        high = out.max(0).values if high is None else torch.maximum(high, out.max(0).values)
    fixed = low == high
    law, start = torch.zeros(rows, dtype=torch.float64), 0
    for out in outs():                                              # pass 2: the law at the other positions
        steady = out[:, ~fixed]
        law.index_add_(0, steady.flatten(), weights[start:start + len(out)].repeat_interleave(steady.shape[1]))
        start += len(out)
    pads = torch.bincount(low[fixed], minlength=rows)
    return law / max(1, int((~fixed).sum())), {int(r): int(c) for r, c in enumerate(pads.tolist()) if c}


def id_law(t, size_of: Callable, probs=None, positions: int | None = None) -> torch.Tensor:
    """The probability of each of lookup input ``t``'s rows at a random one of ``positions`` (default: its traced
    length) positions: `id_reads`' law at the token positions, a fixed read at its share."""
    law, pads = id_reads(t, size_of, probs, positions)
    if t.ids is None:
        return law
    total = positions or t.ids.positions
    fixed = sum(pads.values())
    out = law * (total - fixed)
    for row, count in pads.items():
        out[row] += count
    return out / total


def _one_hot_ids(x: torch.Tensor) -> torch.Tensor:
    if not (((x == 0) | (x == 1)).all() and (x.sum(-1) == 1).all()):
        raise UnsupportedMeasurementError("the executed one-hot input is not one-hot")
    return x.argmax(-1).flatten()


def _position_ids(tokens: torch.Tensor, size: int) -> torch.Tensor:
    ids = torch.arange(tokens.shape[-1], device=tokens.device).expand_as(tokens)
    return F.one_hot(ids, size).to(torch.get_default_dtype())


ENCODINGS: dict[str, Encoding] = {
    # random tokens: two positions hold the same token with chance 1/size, unless given
    ONE_HOT: Encoding(lambda tokens, size: F.one_hot(tokens, size).to(torch.get_default_dtype()),
                      lambda size, input_rho: (1.0, 1.0 / size if input_rho is None else input_rho),
                      from_ids=True, identical_across=lambda size, seq_len: 1.0 / size, ids=_one_hot_ids),
    # different positions never share an index
    POSITION_INDEX: Encoding(_position_ids, lambda size, input_rho: (1.0, 0.0),
                             identical_across=lambda size, seq_len: 1.0 / min(seq_len, size),
                             indices=lambda seq_len: seq_len),
    # assumed unit RMS, independent and zero-mean across positions
    DENSE: Encoding(None, lambda size, input_rho: (1.0, 0.0)),
}
