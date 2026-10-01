"""The primitives' computations as pure torch functions, and the execution registry (what `GraphModel` runs).

One function per op kind, with no model state, and differential tests can evaluate exactly the same code
against an independent reference (e.g. the executable Lean definitions in `formal/`), so the formalized and
the executed computation are the same functions. `EXECUTIONS` (end of the module) holds, per op kind, how
`GraphModel` runs it, initialises its parameter, predicts its init RMS, and its base constants.
Layouts: activations are (batch, positions, *dims); weights (*out_dims, *in_dims); attention scores
(batch, queries, keys, *lead).
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Callable, Mapping

import torch
import torch.nn.functional as F

from .activations import torch_functions
from .graph import Dim, Op

ACTIVATIONS = torch_functions()      # name -> executed function (`activations.ACTIVATIONS`)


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


def bias(x: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    return x + b


def act(x: torch.Tensor, fn: str) -> torch.Tensor:
    return ACTIVATIONS[fn](x)


def norm(x: torch.Tensor, n_over: int, gain: torch.Tensor | None = None, eps: float = 1e-12,
         kind: str = "rms") -> torch.Tensor:
    """Normalise over the trailing ``n_over`` dims, optionally times a gain: "rms" (RMSNorm, entries of
    size 1) or "l2" (unit L2 norm, entries of size D^-1/2, as F.normalize / cosine-similarity attention)."""
    dims = tuple(range(-n_over, 0))
    if kind == "l2":
        out = x * torch.rsqrt(x.pow(2).sum(dims, keepdim=True) + eps)
        return out if gain is None else out * gain
    out = x * torch.rsqrt(x.pow(2).mean(dims, keepdim=True) + eps)
    return out if gain is None else out * gain


def gain(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    return x * w            # w varies along a suffix of x's dims


def contract(q: torch.Tensor, k: torch.Tensor, n_over: int, factor: float = 1.0) -> torch.Tensor:
    """Scores: (B, Tq, *lead, d) x (B, Tk, *lead, d) -> (B, Tq, Tk, *lead), times the fused factor."""
    q = q.flatten(-n_over) if n_over > 1 else q
    k = k.flatten(-n_over) if n_over > 1 else k
    return torch.einsum("bq...d,bk...d->bqk...", q, k) * factor


def causal_softmax(scores: torch.Tensor) -> torch.Tensor:
    """Softmax over keys (dim 2), each query attending to itself and earlier positions."""
    T = scores.shape[1]
    mask = torch.ones(T, T, dtype=torch.bool, device=scores.device).tril()
    mask = mask.view(1, T, T, *([1] * (scores.dim() - 3)))
    return torch.softmax(scores.masked_fill(~mask, float("-inf")), dim=2)


def softmax(scores: torch.Tensor, mask: str = "causal") -> torch.Tensor:
    """Softmax over keys (dim 2) with a `Graph.softmax` mask: "causal" (`causal_softmax`) or "none"."""
    if mask == "causal":
        return causal_softmax(scores)
    if mask == "none":
        return torch.softmax(scores, dim=2)
    raise ValueError(f"unknown softmax mask {mask!r}")


def attend(p: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """Weighted average of values: p (B, Tq, Tk, *lead), v (B, Tk, *lead, *rest) -> (B, Tq, *lead, *rest)."""
    extra = v.dim() - (p.dim() - 1)
    p = p.reshape(*p.shape, *([1] * extra))
    return (p * v.unsqueeze(1)).sum(2)


def residual(x: torch.Tensor, branch: torch.Tensor, factor: float = 1.0) -> torch.Tensor:
    return x + factor * branch


def normalized_residual(x: torch.Tensor, branch: torch.Tensor, step: torch.Tensor, factor: float = 1.0,
                        eps: float = 1e-12, n_over: int = 1) -> torch.Tensor:
    """nGPT: h = x + factor * step * (branch - x), renormalised (RMS over the trailing ``n_over`` dims: all
    of the stream's feature dims)."""
    h = x + factor * step * (branch - x)
    return h * torch.rsqrt(h.pow(2).mean(tuple(range(-n_over, 0)), keepdim=True) + eps)


def rope(x: torch.Tensor, lead: int, base: float = 10000.0) -> torch.Tensor:
    """Rotate-half RoPE over the last dim of x (B, T, *heads, d); ``lead`` = number of dims between
    T and the last."""
    T, d = x.shape[1], x.shape[-1]
    inv = base ** (-torch.arange(0, d, 2, device=x.device, dtype=x.dtype) / d)
    angles = torch.arange(T, device=x.device, dtype=x.dtype)[:, None] * inv[None]      # (T, d/2)
    cos, sin = angles.cos(), angles.sin()
    shape = (1, T) + (1,) * lead + (d // 2,)
    cos, sin = cos.view(shape), sin.view(shape)
    x1, x2 = x[..., : d // 2], x[..., d // 2:]
    return torch.cat([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1)


# ===== the execution registry ===========================================================================
# One `Execution` per op kind: the executor half of that kind's primitive (the derivation half is its rule in
# `rules.py`). `GraphModel` (run, init, init-RMS prediction, base constants) and `roles` (which inputs'
# coordinates an output carries) read a kind's behaviour only from here.

Moments = tuple[float, float]       # (RMS, cross-position correlation rho) of a tensor at init (`constants.py`)


@dataclass
class Context:
    """What an op's execution needs besides its inputs and parameter, at the model's current shape.
    Model quantities are callables of the op (not every op has a factor or an init scale)."""
    size: Callable[[Dim], int]                    # a dim's size at the current shape
    base_size: Callable[[Dim], int]               # a dim's size at the base shape
    factor: Callable[[Op], float]                 # the op's fused multiplier (fixed, or derived x its base value)
    init_scale: Callable[[Op], float | None]      # its parameter's init scale from the rules (None: zero init)
    multiplier: Callable[[Op], float]             # its parameter's forward multiplier
    base_residuals: Callable[[Op], int]           # residual ops of the op's stream at the base shape
    base_std: Mapping[str, float]                 # per-parameter base init std overrides
    unit: bool = False                            # unit scaling: stored weights start at unit entries
    seq_len: int | None = None                    # positions (init-RMS prediction)
    notes: dict = field(default_factory=dict)     # what an op hands its consumers in one prediction pass

    def numel(self, dims) -> int:
        return math.prod(self.size(d) for d in dims)


def _unit_gain(op: Op, ctx: Context) -> float:
    return 1.0


def _same_factor(op: Op, value: float, ctx: Context) -> float:
    return value


def _all_inputs(op: Op) -> tuple:
    return op.inputs


def _no_inputs(op: Op) -> tuple:
    return ()


def _random_init(op: Op, shape: list[int], scale: float, ctx: Context) -> torch.Tensor:
    """Gaussian entries: std = the base std (1 for unit scaling, else the op's base gain) x the rule's scale."""
    std = ctx.base_std.get(op.param.name, 1.0 if ctx.unit else execution(op).base_gain(op, ctx))
    return torch.randn(shape) * std * scale


def _ones_init(op: Op, shape: list[int], scale: float, ctx: Context) -> torch.Tensor:
    return torch.ones(shape) * scale        # gains start at their scale


def _zeros_init(op: Op, shape: list[int], scale: float, ctx: Context) -> torch.Tensor:
    return torch.zeros(shape)


def _bias_init(op: Op, shape: list[int], scale: float, ctx: Context) -> torch.Tensor:
    """Zero, as in practice, unless the graph declares the bias randomly initialised (zero_init=False)."""
    return torch.zeros(shape) if op.param.zero_init else _random_init(op, shape, scale, ctx)


@dataclass(frozen=True)
class Execution:
    """How one op kind executes.

    ``run(op, xs, w, ctx)``: the output from the input values and the parameter as used (multiplier x stored;
    None without one); None: not executed (NotImplementedError). ``predict(op, xs, ctx)``: the output's
    `Moments` at init from the inputs' (None: no prediction). ``init(op, shape, scale, ctx)``: the stored
    parameter at init, ``scale`` being its rule's init scale. ``base_gain(op, ctx)``: the base constant that
    makes the output O(1) for O(1) weights (e.g. a CLT 1/sqrt(base fan-in)): the base std of a random init,
    and unit scaling's forward multiplier. ``base_factor(op, value, ctx)``: a derived factor's value from its
    value relative to the base shape. ``carried(op)``: the inputs whose feature coordinates the output
    carries (elementwise, per-coordinate and regrouping ops, sums, attention's mixing of values; a linear map
    or a contraction starts a new space). ``unit_constant``: unit scaling divides the output by its
    predicted init RMS (`GraphModel.unit_op_scales`)."""
    run: Callable | None = None
    predict: Callable | None = None
    init: Callable = _random_init
    base_gain: Callable[[Op, Context], float] = _unit_gain
    base_factor: Callable[[Op, float, Context], float] = _same_factor
    carried: Callable[[Op], tuple] = _all_inputs
    unit_constant: bool = False


def _mix(a: Moments, b: Moments) -> Moments:
    """Sum of two independent tensors: RMS and correlation combine by power."""
    (ra, pa), (rb, pb) = a, b
    power = ra * ra + rb * rb
    return math.sqrt(power), ((ra * ra * pa + rb * rb * pb) / power if power > 0 else 0.0)


def _same(op: Op, xs, ctx: Context) -> Moments:
    return xs[0]


# ----- graph inputs ---------------------------------------------------------------------------------------------

@dataclass(frozen=True)
class Encoding:
    """How a graph input with this encoding (`Graph.input`) is executed. ``build(tokens, size)``: its value from
    the token ids (None: it must be given to `GraphModel.forward`). ``moments(size, input_rho)``: its init
    `Moments`. ``selects``: it is one-hot, so a linear map of it selects one weight column (base gain 1)
    instead of summing over its fan-in (CLT)."""
    build: Callable | None
    moments: Callable[[int, float | None], Moments]
    selects: bool


def _position_ids(tokens: torch.Tensor, size: int) -> torch.Tensor:
    ids = torch.arange(tokens.shape[1], device=tokens.device).expand_as(tokens)
    return F.one_hot(ids, size).float()


ENCODINGS: dict[str, Encoding] = {
    # random tokens: two positions hold the same token with chance 1/size, unless given
    "one_hot": Encoding(lambda tokens, size: F.one_hot(tokens, size).float(),
                        lambda size, input_rho: (1.0, 1.0 / size if input_rho is None else input_rho), True),
    # different positions never share an index
    "position_index": Encoding(_position_ids, lambda size, input_rho: (1.0, 0.0), True),
    # assumed unit RMS, independent and zero-mean across positions
    "dense": Encoding(None, lambda size, input_rho: (1.0, 0.0), False),
}


def selects_column(x) -> bool:
    """Whether a linear map of ``x`` selects one weight column: x is a one-hot graph input."""
    return x.producer is None and ENCODINGS[x.encoding].selects


# ----- linear ------------------------------------------------------------------------------------------------

def _linear_gain(op: Op, ctx: Context) -> float:
    """1/sqrt(base fan-in) for dense inputs (CLT), 1 for one-hot graph inputs (token / position ids select one
    column)."""
    if op.inputs and selects_column(op.inputs[0]):
        return 1.0
    return 1 / math.sqrt(math.prod(ctx.base_size(d) for d in op.param.in_dims))


def weight_std(op: Op, ctx: Context) -> float:
    """Entry std of an op's effective weight (multiplier x stored) at init, from the rules."""
    scale = ctx.init_scale(op)
    if scale is None:
        return 0.0
    base = ctx.base_std.get(op.param.name, 1.0 if ctx.unit else execution(op).base_gain(op, ctx))
    return base * scale * ctx.multiplier(op)


def _linear_run(op: Op, xs, w, ctx: Context) -> torch.Tensor:
    return linear(xs[0], w, len(op.param.out_dims), len(op.param.in_dims), ctx.factor(op),
                  transpose=bool(op.attrs.get("transpose")))


def _linear_predict(op: Op, xs, ctx: Context) -> Moments:
    x, rho = xs[0]
    fan_in = ctx.numel(op.param.out_dims if op.attrs.get("transpose") else op.param.in_dims)
    one_hot = selects_column(op.inputs[0])
    return weight_std(op, ctx) * (1.0 if one_hot else x * math.sqrt(fan_in)) * ctx.factor(op), rho


# ----- per-coordinate ops --------------------------------------------------------------------------------------

def _feature_statistics(op: Op) -> None:
    """The executor normalises each position over features; a norm with other statistics (BatchNorm's batch x
    positions, `Graph.norm(stats=...)`) is not executed rather than run as the wrong normalisation."""
    if op.attrs.get("stats", "features") != "features":
        raise NotImplementedError(f"norm {op.output.name} with {op.attrs['stats']} statistics")


def _norm_run(op: Op, xs, w, ctx: Context) -> torch.Tensor:
    _feature_statistics(op)
    return norm(xs[0], len(op.attrs["over"]), w, kind=op.attrs.get("norm_kind", "rms"))


def _norm_predict(op: Op, xs, ctx: Context) -> Moments:
    _feature_statistics(op)
    return (ctx.init_scale(op) if op.param is not None else 1.0), xs[0][1]


def _gain_predict(op: Op, xs, ctx: Context) -> Moments:
    return xs[0][0] * ctx.init_scale(op), xs[0][1]


def _act_predict(op: Op, xs, ctx: Context) -> Moments:
    from .constants import act_corr, act_rms
    x, rho = xs[0]
    return act_rms(op.attrs["fn"], x), act_corr(op.attrs["fn"], x, rho)


def _mul_predict(op: Op, xs, ctx: Context) -> Moments:
    (x, rho), (y, sigma) = xs
    return x * y, rho * sigma


def _scale_predict(op: Op, xs, ctx: Context) -> Moments:
    return xs[0][0] * ctx.factor(op), xs[0][1]


def _reshape_run(op: Op, xs, w, ctx: Context) -> torch.Tensor:
    return xs[0].reshape(*xs[0].shape[:2], *[ctx.size(d) for d in op.output.dims])


def _rope_run(op: Op, xs, w, ctx: Context) -> torch.Tensor:
    return rope(xs[0], len(op.output.dims) - 1)          # feature dims between the positions and the last


# ----- attention ---------------------------------------------------------------------------------------------

def _contract_base_factor(op: Op, value: float, ctx: Context) -> float:
    """Unit scaling's base value: 1/sqrt(size summed over), so a product of unit entries stays unit (CLT)."""
    return value / math.sqrt(math.prod(ctx.base_size(d) for d in op.attrs["over"]))


def _contract_predict(op: Op, xs, ctx: Context) -> Moments:
    return xs[0][0] * xs[1][0] * math.sqrt(ctx.numel(op.attrs["over"])) * ctx.factor(op), 0.0


def _softmax_mask(op: Op) -> str:
    return op.attrs.get("mask", "causal")


def _softmax_predict(op: Op, xs, ctx: Context) -> Moments:
    # the score RMS and the mask, for the attend that reads these probabilities
    ctx.notes[op.output] = (xs[0][0], _softmax_mask(op))
    return float("nan"), 0.0                 # probabilities: not a unit-scale tensor


def _attend_predict(op: Op, xs, ctx: Context) -> Moments:
    from .constants import attend_out
    score_rms, mask = ctx.notes[op.inputs[0]]
    return attend_out(ctx.seq_len, score_rms, xs[1][0], xs[1][1], mask=mask)


# ----- residual stream ------------------------------------------------------------------------------------------

def _residual_run(op: Op, xs, w, ctx: Context) -> torch.Tensor:
    if op.attrs.get("normalized"):
        return normalized_residual(xs[0], xs[1], w, ctx.factor(op), n_over=len(op.output.dims))
    return residual(xs[0], xs[1], ctx.factor(op))


def _residual_predict(op: Op, xs, ctx: Context) -> Moments:
    out = _mix(xs[0], (ctx.factor(op) * xs[1][0], xs[1][1]))
    return (1.0, out[1]) if op.attrs.get("normalized") else out


def _step_init(op: Op, shape: list[int], scale: float, ctx: Context) -> torch.Tensor:
    """A normalised residual's step (nGPT's alpha, its only parameter). Its base value is a convention for the
    base constant, not derived: at the base shape the steps of all the residual ops along the stream sum to
    ~1, as for nGPT's alpha ~ 1/n_layers."""
    base = ctx.base_std.get(op.param.name, 1 / ctx.base_residuals(op))
    return torch.ones(shape) * base * scale


EXECUTIONS: dict[str, Execution] = {
    "linear": Execution(_linear_run, _linear_predict, base_gain=_linear_gain, carried=_no_inputs),
    "bias": Execution(lambda op, xs, w, ctx: bias(xs[0], w), _same, init=_bias_init),
    "act": Execution(lambda op, xs, w, ctx: act(xs[0], op.attrs["fn"]), _act_predict, unit_constant=True),
    "norm": Execution(_norm_run, _norm_predict, init=_ones_init),
    "gain": Execution(lambda op, xs, w, ctx: gain(xs[0], w), _gain_predict, init=_ones_init),
    "add": Execution(lambda op, xs, w, ctx: xs[0] + xs[1], lambda op, xs, ctx: _mix(xs[0], xs[1])),
    "mul": Execution(lambda op, xs, w, ctx: xs[0] * xs[1], _mul_predict),
    "scale": Execution(lambda op, xs, w, ctx: xs[0] * ctx.factor(op), _scale_predict),
    "reshape": Execution(_reshape_run, _same),
    "rope": Execution(_rope_run, lambda op, xs, ctx: (xs[0][0], 0.0)),   # a different rotation at every position
    "contract": Execution(lambda op, xs, w, ctx: contract(xs[0], xs[1], len(op.attrs["over"]), ctx.factor(op)),
                          _contract_predict, base_factor=_contract_base_factor, carried=_no_inputs),
    "softmax": Execution(lambda op, xs, w, ctx: softmax(xs[0], _softmax_mask(op)), _softmax_predict,
                         carried=_no_inputs),
    "attend": Execution(lambda op, xs, w, ctx: attend(*xs), _attend_predict, carried=lambda op: op.inputs[1:],
                        unit_constant=True),
    "stream": Execution(lambda op, xs, w, ctx: xs[0], _same),
    "residual": Execution(_residual_run, _residual_predict, init=_step_init),
    # defined by the graph, not executed (yet)
    "expand": Execution(predict=_same),
    "offset": Execution(),
    "concat": Execution(),
    "lerp": Execution(),
}
UNSUPPORTED = Execution(carried=_no_inputs)


def execution(op: Op) -> Execution:
    """The registry entry of an op's kind."""
    return EXECUTIONS.get(op.kind, UNSUPPORTED)


def carried(op: Op) -> tuple:
    """The inputs whose feature coordinates ``op``'s output carries (`Execution.carried`)."""
    return execution(op).carried(op)


def run(op: Op, xs: list[torch.Tensor], w: torch.Tensor | None, ctx: Context) -> torch.Tensor:
    entry = execution(op)
    if entry.run is None:
        raise NotImplementedError(op.kind)
    return entry.run(op, xs, w, ctx)


def predict(op: Op, xs: list[Moments], ctx: Context) -> Moments:
    entry = execution(op)
    if entry.predict is None:
        raise NotImplementedError(op.kind)
    return entry.predict(op, xs, ctx)
