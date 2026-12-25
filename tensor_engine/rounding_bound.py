"""A derived rounding bound for the scalars of a recorded torch program: what two evaluations of one function may
differ by, computed at the evaluated point instead of chosen by hand.

To first order a scalar s of a program carries the error e(s) = sum_k a_k delta_k over its recorded ops, a_k = ds/dv_k
(one reverse pass) and |delta_k| <= u c_k m_k: the unit roundoff u of the op's dtype, its count c_k and local magnitude
m_k by class (`TABLE`). Two bounds follow, per scalar:

  * deterministic: tau_det = sum_k u c_k |a_k| m_k (no error model);
  * probabilistic: tau_prob = lambda sqrt(sum_k u^2 c_k a_k^2 m_k^2), lambda = sqrt(2 ln(2 N / FALSE_REFUSAL)) over
    the N scalars decided together (Azuma-Hoeffding: exact for stochastic rounding, `MEAN_INDEPENDENT_ROUNDING` for
    round-to-nearest).

`decide` accepts a difference iff it is within the smaller of the two, both sides' bounds combined, and names the form.
A gradient entry g_j = ds/dtheta_j is a scalar of the program extended by its backward pass (`Gradient`):
its forward ops are weighted by dg_j/dv_k, its backward ops (each op's vector-Jacobian product and each fan-out sum,
same classes) by the tangent dv_k/dtheta_j, both from one reverse pass through the differentiated backward.
Recording changes no bit of a value; a gradient taken under it is torch's differentiable pass, whose kernels can
round differently from the plain pass's (silu), within the bound. A rounding into the subnormal range counts its
absolute error (`_gradual`).

Premises (stated, not checked): `LIBRARY_ULPS` (each elementwise library kernel's documented error); a composite kernel
is no less accurate than its reference program (`REFERENCES`), nor an entrywise kernel's backward than torch's own
decomposition of its derivative (`Elementwise.backward`). Second-order terms and discrete decisions (a tie broken
differently) are outside the bound; where it is vacuous (as large as the values of its comparison) `decide`
accepts nothing. A function outside `TABLE` (a decomposition, a sort) refuses every scalar it reaches (`Refusal`).
"""
from __future__ import annotations

import contextlib
import math
import sys
from dataclasses import dataclass, field
from typing import Any, Callable

import torch
import torch.nn.functional as F
from scipy.stats import chi2
from torch._decomp import core_aten_decompositions
from torch.fx.experimental.proxy_tensor import make_fx
from torch.overrides import TorchFunctionMode
from torch.utils._pytree import tree_flatten, tree_leaves, tree_unflatten

FALSE_REFUSAL = 1e-6        # the chance one `decide` call refuses roundoff, and that its sketch screen passes a
                            # difference the exact pass would refuse
MEAN_INDEPENDENT_ROUNDING = ("each rounding error has mean zero given the earlier ones (exact for stochastic "
                             "rounding; a premise for round-to-nearest)")
# the documented error of each elementwise library kernel, in ulps (glibc's and SLEEF's tables; a premise)
LIBRARY_ULPS = {"exp": 1, "log": 1, "log1p": 1, "expm1": 1, "tanh": 2, "erf": 1, "sin": 1, "cos": 1, "pow": 1}
SKETCHES = (2, 64)          # sketch passes: in the first round (doubling after), at most


class Refusal(Exception):
    """No bound: a scalar depends on a function outside the class table, or on a value the recording cannot follow."""


def _floating(value) -> bool:
    return isinstance(value, torch.Tensor) and value.is_floating_point()


def _unit(tensor: torch.Tensor) -> float:
    return torch.finfo(tensor.dtype).eps / 2


_SENSITIVE = False      # whether a reverse pass reads sensitivities (crossing `_Sever`) or the program's own gradient


class _Sever(torch.autograd.Function):
    """`detach` to the program's gradient, the identity to a sensitivity pass (a detached value's error still moves
    what reads it)."""
    generate_vmap_rule = True

    @staticmethod
    def forward(ctx, value):
        return value.clone()

    @staticmethod
    def backward(ctx, grad):
        return grad if _SENSITIVE else None


@contextlib.contextmanager
def _sensitive():
    global _SENSITIVE
    before, _SENSITIVE = _SENSITIVE, True
    try:
        yield
    finally:
        _SENSITIVE = before


@dataclass
class Call:
    """One recorded function call: its float tensor operands as it read them, and its float tensor results."""
    name: str
    kind: "Kind"
    func: Callable
    args: tuple
    kwargs: dict
    operands: list[torch.Tensor]
    operand_slots: list[int | None]
    outs: list[torch.Tensor] = field(default_factory=list)
    out_slots: list[int | None] = field(default_factory=list)
    reflected: bool = False
    differentiable: list = field(default_factory=list)      # per operand, whether it carried a gradient
    given: bool = False     # data handed to the other evaluation as is: its own rounding is no difference
    aux: "Recording | None" = None      # a composite's reference program, recorded on stand-ins of its operands
    reference: torch.Tensor | None = None
    stand_ins: list = field(default_factory=list)       # per operand, its stand-in in `aux` (None: a constant)
    _weights: Any = None

    def detached(self) -> tuple:
        """The call's arguments, its tensors detached: (args, kwargs)."""
        leaves, spec = tree_flatten((self.args, self.kwargs))
        return tree_unflatten([leaf.detach() if isinstance(leaf, torch.Tensor) else leaf for leaf in leaves], spec)

    def rerun(self, operands, numbers: Callable | None = None) -> list[torch.Tensor]:
        """The call on other operands (in the tree order of `operands`); ``numbers`` maps its positional numbers."""
        leaves, spec = tree_flatten((self.args, self.kwargs))
        replaced, top = iter(operands), {id(a) for a in self.args}
        leaves = [next(replaced) if _floating(leaf) else numbers(leaf) if numbers is not None and id(leaf) in top
                  and isinstance(leaf, (int, float)) and not isinstance(leaf, bool) else leaf for leaf in leaves]
        args, kwargs = tree_unflatten(leaves, spec)
        result = self.func(*args, **kwargs)
        return [args[0]] if self.name == "setitem" else [value for value in tree_leaves(result) if _floating(value)]

    def vjp(self, operands, seeds, numbers: Callable | None = None) -> list[torch.Tensor]:
        """The call's vector-Jacobian product at ``operands`` on ``seeds`` (one per result), zero where unused."""
        leaves = [operand.detach().clone().requires_grad_() for operand in operands]
        with torch.enable_grad():
            outs = self.rerun([leaf.clone() for leaf in leaves], numbers)
        pairs = [(out, seed) for out, seed in zip(outs, seeds, strict=True) if out.requires_grad]
        grads = torch.autograd.grad([out for out, _ in pairs], leaves, [seed for _, seed in pairs],
                                    allow_unused=True) if pairs else [None] * len(leaves)
        return [torch.zeros_like(leaf) if grad is None else grad for leaf, grad in zip(leaves, grads)]

    def weights(self):
        """(u c m, u^2 c m^2) of the call's result, None for an exact one."""
        if self.given:
            return None
        if self._weights is None:
            found = self.kind.forward(self)
            unit = _unit(self.outs[0])
            self._weights = False if found is None else (unit * found[0], unit * unit * found[1])
        return self._weights or None


class Kind:
    """A class of the table: the count and magnitude of a call's own rounding, forward (`forward`: (c m, c m^2) of its
    one result, None when exact) and in its backward (`backward`: per operand (c m, c m^2, m), m bounding the
    contribution's size)."""
    known = True

    def forward(self, call: Call):
        return None

    def backward(self, call: Call, adjoints: list[torch.Tensor]):
        """Unit coefficients: a contribution sums N = |vjp(1)| adjoint entries, exact but for its N - 1 additions."""
        ones = [torch.ones_like(adjoint) for adjoint in adjoints]
        sizes = call.vjp(call.operands, [adjoint.abs() for adjoint in adjoints])
        counts = call.vjp(call.operands, ones)
        return [_summed(count.abs() - 1, size.abs()) for count, size in zip(counts, sizes)]


def _gradual(size: torch.Tensor) -> torch.Tensor:
    """m of a rounding that may underflow: below the normal range the error is half the subnormal spacing, u 2 tiny."""
    return size.abs().clamp_min(2 * torch.finfo(size.dtype).tiny)


def _summed(count: torch.Tensor, size: torch.Tensor):
    count = count.clamp_min(0)
    return count * size, count * size * size, size


class Exact(Kind):
    """Data movement, selection and sign flips: error free forward; a backward that only accumulates."""


class View(Exact):
    """A rearrangement reading each entry once: its backward is exact too."""

    def backward(self, call, adjoints):
        return [None] * len(call.operands)


class Reduction(Kind):
    """A unit-coefficient sum of n terms: m = sum |x_i|, c = n - 1."""

    def forward(self, call):
        if "alpha" in call.kwargs:
            raise Refusal(f"{call.name} with alpha")
        count = call.rerun([torch.ones_like(x) for x in call.operands])[0].abs()
        size = call.rerun([x.detach().abs() for x in call.operands])[0].abs()
        return _summed(count - 1, size)[:2]


class SignedSum(Kind):
    """a +- alpha b, each step correctly rounded: m = |a| + |alpha b|, c = 1 and one more for a product by alpha."""

    def terms(self, call):
        """(|a|, |alpha b|, |alpha|) at the operands as the call read them."""
        read = iter(call.operands)
        a, b = (next(read).detach().abs() if _floating(value) else abs(value) for value in call.args[:2])
        alpha = abs(call.kwargs.get("alpha", 1))
        return a, alpha * b, alpha

    def forward(self, call):
        a, b, alpha = self.terms(call)
        size, count = torch.add(a, b).to(call.outs[0].dtype), 1 + (alpha != 1)
        return count * size, count * size * size

    def backward(self, call, adjoints):
        alpha = self.terms(call)[2]
        scales = [alpha if place and alpha else 1 for place, value in enumerate(call.args[:2]) if _floating(value)]
        sizes = call.vjp(call.operands, [adjoint.abs() for adjoint in adjoints])
        counts = call.vjp(call.operands, [torch.ones_like(adjoint) for adjoint in adjoints])
        return [_summed(count.abs() / scale - 1 + (scale != 1), size.abs())
                for count, size, scale in zip(counts, sizes, scales, strict=True)]


class Fused(Kind):
    """t + value (a b) or t + value (a / b) (``divides``): three roundings of |t| + |value| |a op b|; each backward
    product's roundings."""

    def __init__(self, divides: bool):
        self.divides = divides

    def parts(self, call):
        t, a, b = (operand.detach() for operand in call.operands)
        return t, a, b, abs(call.kwargs.get("value", 1))

    def forward(self, call):
        t, a, b, value = self.parts(call)
        size = t.abs() + value * (a / b if self.divides else a * b).abs()
        return 3 * size, 3 * size * size

    def backward(self, call, adjoints):
        t, a, b, value = self.parts(call)
        adjoint = adjoints[0].abs()
        errors = [0 * adjoint, 2 * value * adjoint * (1 / b if self.divides else b).abs(),
                  value * adjoint * (4 * (a / (b * b)).abs() if self.divides else 2 * a.abs())]
        found = []
        for position, (operand, error) in enumerate(zip(call.operands, errors)):
            error = torch.where(adjoint == 0, 0, error)
            size = error.sum_to_size(operand.shape) * torch.ones_like(error).sum_to_size(operand.shape)
            found.append((size, size * size, size if position else adjoint.sum_to_size(operand.shape)))
        return found


class Contraction(Kind):
    """A multilinear form of inner length n in any order: m = the form on absolute values, c = n (n = 1: a product);
    each backward contribution is the form's own vector-Jacobian product, bounded likewise."""

    @staticmethod
    def factors(call):
        """What a product's number factor becomes in the size and count passes (other calls' numbers are settings)."""
        return (abs, lambda number: 1) if call.name == "mul" else (None, None)

    def forward(self, call):
        sized, counted = self.factors(call)
        count = call.rerun([torch.ones_like(x) for x in call.operands], counted)[0].abs()
        size = _gradual(call.rerun([x.detach().abs() for x in call.operands], sized)[0])
        return count * size, count * size * size

    def backward(self, call, adjoints):
        sized, counted = self.factors(call)
        ones = [torch.ones_like(adjoint) for adjoint in adjoints]
        sizes = call.vjp([x.abs() for x in call.operands], [adjoint.abs() for adjoint in adjoints], sized)
        counts = call.vjp([torch.ones_like(x) for x in call.operands], ones, counted)
        return [(count.abs() * _gradual(size), count.abs() * _gradual(size) ** 2, size.abs())
                for count, size in zip(counts, sizes)]


class _Formula(torch.fx.Interpreter):
    """A traced backward run on a recording, but for its first ``kernel`` calls: the forward kernel, whose result the
    backward reads as given."""

    def __init__(self, module, kernel: int, recording: "Recording"):
        super().__init__(module)
        self.kernel, self.recording = kernel, recording

    def call_function(self, target, args, kwargs):
        self.kernel -= 1
        return target(*args, **kwargs) if self.kernel >= 0 else self.recording.__torch_function__(target, (), args, kwargs)


FORMULAS: dict = {}     # (kernel, shape, its other arguments) -> its traced backward and the kernel's calls in it


class Elementwise(Kind):
    """An entrywise kernel within ``count`` roundings of its result: m = |v|. Its backward is bounded as the program
    torch's own derivative of it decomposes into (`core_aten_decompositions`), run forward on a recording of its own."""

    def __init__(self, count: float):
        self.count = count

    def forward(self, call):
        size = self.count * _gradual(call.outs[0].detach())
        return size, size * size

    def backward(self, call, adjoints):
        adjoint, unit = adjoints[0].detach(), _unit(call.outs[0])
        operands = [operand.detach().expand(adjoint.shape) for operand in call.operands]

        def forward(*values):
            return call.rerun([value.clone() for value in values])[0]       # on copies: an in-place kernel

        def backward(seed, *values):
            leaves = [value.requires_grad_() for value in values]
            return torch.autograd.grad(forward(*leaves), leaves, seed, allow_unused=True)

        leaves, spec = tree_flatten((call.args, call.kwargs))
        key = (call.func, adjoint.shape, repr(spec), *((leaf.dtype,) if isinstance(leaf, torch.Tensor)
                                           else leaf for leaf in leaves))
        if key not in FORMULAS or any(isinstance(leaf, torch.Tensor) and not _floating(leaf) for leaf in leaves):
            table = core_aten_decompositions()
            traced = make_fx(backward, table)(adjoint, *[operand.clone() for operand in operands])
            kernel = sum(node.op == "call_function" for node in make_fx(forward, table)(*operands).graph.nodes)
            FORMULAS[key] = traced, kernel
        traced, kernel = FORMULAS[key]
        formula, found = Recording(), []
        with torch.enable_grad():
            grads = _Formula(traced, kernel, formula).run(adjoint, *operands)
            for operand, grad in zip(call.operands, grads, strict=True):
                if grad is None:
                    found.append((0.0, 0.0, torch.zeros_like(operand)))
                    continue
                w1, w2 = formula.entry_terms(grad)
                # a zero adjoint contributes nothing, whatever its formula (1 / 0)
                w1, w2, size = (torch.where(adjoint == 0, 0, value).sum_to_size(operand.shape)
                                for value in (w1 / unit, w2 / (unit * unit), grad.detach().abs()))
                fan = _summed(torch.ones_like(adjoint).sum_to_size(operand.shape) - 1, size)
                found.append((w1 + fan[0], w2 + fan[1], size))
        formula.close()
        return found


class Mean(Kind):
    """A sum of n terms divided by n: m = mean |x_i|, c = n; each backward contribution is one quotient."""

    @staticmethod
    def count(call) -> float:
        return call.operands[0].numel() / max(call.outs[0].numel(), 1)

    def forward(self, call):
        size = call.rerun([x.detach().abs() for x in call.operands])[0].abs()
        count = self.count(call)
        return count * size, count * size * size

    def backward(self, call, adjoints):
        sizes = call.vjp(call.operands, [adjoint.abs() for adjoint in adjoints])
        return [(size.abs(), size * size, size.abs()) for size in sizes]


class AdaptiveMean(Mean):
    """An adaptive average pool: a window holds at most ceil(in / out) + 1 entries a dimension."""

    @staticmethod
    def count(call) -> float:
        return math.prod(-(-size // out) + (size % out != 0)
                         for size, out in zip(call.operands[0].shape, call.outs[0].shape, strict=True))


class Dropout(Kind):
    """A mask times 1 / (1 - p): one rounding forward (m = |v|) and per backward contribution."""

    def forward(self, call):
        size = call.outs[0].detach().abs()
        return size, size * size

    def backward(self, call, adjoints):
        p = call.args[1] if len(call.args) > 1 else call.kwargs.get("p", 0.5)
        size = adjoints[0].abs() / (1 - p)
        return [(size, size * size, size)]


class Cast(Exact):
    """A dtype change: one rounding when it narrows."""

    def forward(self, call):
        out = call.outs[0]
        if not call.operands or torch.finfo(call.operands[0].dtype).eps >= torch.finfo(out.dtype).eps:
            return None
        size = out.detach().abs()
        return size, size * size


class Unknown(Kind):
    """A function outside the table."""
    known = False


class Composite(Kind):
    """A kernel bounded as its reference program (`REFERENCES`), forward and backward, under the no-less-accurate
    premise: the program is recorded beside the call (`Call.aux`) and never supplies a value. A random kernel's
    program makes the kernel's draws in its order (both start from one generator state)."""

    def __init__(self, reference: Callable):
        self.reference = reference


def _lib(name: str) -> float:
    return 2.0 * LIBRARY_ULPS[name]     # an ulp is at most two unit roundoffs of the value


def _softmax(x, dim=-1, dtype=None, **unused):
    weights = torch.exp(x - x.amax(dim, keepdim=True))
    return weights / weights.sum(dim, keepdim=True)


def _log_softmax(x, dim=-1, dtype=None, **unused):
    shifted = x - x.amax(dim, keepdim=True)
    return shifted - torch.log(torch.exp(shifted).sum(dim, keepdim=True))


def _rms_norm(x, normalized_shape, weight=None, eps=None):
    dims = tuple(range(-len(normalized_shape), 0))
    scaled = x * torch.rsqrt((x * x).mean(dims, keepdim=True) + (torch.finfo(x.dtype).eps if eps is None else eps))
    return scaled if weight is None else scaled * weight


def _layer_norm(x, normalized_shape, weight=None, bias=None, eps=1e-5):
    dims = tuple(range(-len(normalized_shape), 0))
    centred = x - x.mean(dims, keepdim=True)
    out = centred / torch.sqrt((centred * centred).mean(dims, keepdim=True) + eps)
    out = out if weight is None else out * weight
    return out if bias is None else out + bias


def _vector_norm(x, ord=2, dim=None, keepdim=False, **unused):
    if math.isinf(ord):
        extreme = torch.amax if ord > 0 else torch.amin
        return extreme(x.abs()) if dim is None else extreme(x.abs(), dim, keepdim)
    powers = x * x if ord == 2 else x.abs().pow(ord)
    total = powers.sum() if dim is None else powers.sum(dim, keepdim=keepdim)
    return torch.sqrt(total) if ord == 2 else total.pow(1 / ord)


def _norm(x, p="fro", dim=None, keepdim=False, dtype=None):
    return _vector_norm(x, 2 if p in ("fro", None) else p, dim, keepdim)


def _normalize(x, p=2.0, dim=1, eps=1e-12, **unused):
    return x / _vector_norm(x, p, dim, keepdim=True).clamp_min(eps).expand_as(x)


def _silu(x, inplace=False):
    return x * torch.sigmoid(x)


def _gelu(x, approximate="none"):
    if approximate == "tanh":
        return 0.5 * x * (1 + torch.tanh(math.sqrt(2 / math.pi) * (x + 0.044715 * x * x * x)))
    return x * 0.5 * (1 + torch.erf(x / math.sqrt(2)))


def _softplus(x, beta=1.0, threshold=20.0):
    return torch.where(x * beta > threshold, x, torch.log1p(torch.exp(x * beta)) / beta)


def _attention(query, key, value, attn_mask=None, dropout_p=0.0, is_causal=False, scale=None, enable_gqa=False):
    if enable_gqa:
        key = key.repeat_interleave(query.shape[-3] // key.shape[-3], -3)
        value = value.repeat_interleave(query.shape[-3] // value.shape[-3], -3)
    scores = torch.matmul(query, key.transpose(-2, -1)) * (1 / math.sqrt(query.shape[-1]) if scale is None else scale)
    if is_causal:
        hidden = torch.ones(scores.shape[-2:], dtype=torch.bool, device=scores.device).triu(1)
        scores = scores.masked_fill(hidden, -math.inf)
    if attn_mask is not None:
        attn_mask = attn_mask.reshape(attn_mask.shape[max(attn_mask.dim() - scores.dim(), 0):])     # unit leading axes
        scores = scores.masked_fill(~attn_mask, -math.inf) if attn_mask.dtype == torch.bool else scores + attn_mask
    return torch.matmul(torch.dropout(_softmax(scores, -1), dropout_p, True), value)


def _cross_entropy(logits, target, weight=None, size_average=None, ignore_index=-100, reduce=None, reduction="mean",
                   label_smoothing=0.0):
    if weight is not None or label_smoothing or target.is_floating_point() or (target == ignore_index).any():
        raise Refusal("cross_entropy with weights, smoothing, soft or ignored targets")
    picked = -_log_softmax(logits, 1).gather(1, target.unsqueeze(1)).squeeze(1)
    return picked.mean() if reduction == "mean" else picked.sum() if reduction == "sum" else picked


def _mse_loss(x, target, size_average=None, reduce=None, reduction="mean", weight=None):
    if weight is not None:
        raise Refusal("mse_loss with weights")
    squares = (x - target) * (x - target)
    return squares.mean() if reduction == "mean" else squares.sum() if reduction == "sum" else squares


def _log_sigmoid(x):
    return -_softplus(-x)


def _var(x, dim=None, unbiased=True, keepdim=False, correction=None):
    dims = tuple(range(x.dim())) if dim is None else dim
    centred = x - x.mean(dims, keepdim=True)
    count = centred.numel() // (centred * centred).sum(dims).numel()
    return (centred * centred).sum(dims, keepdim) / (count - (unbiased if correction is None else correction))


def _baddbmm(x, left, right, beta=1, alpha=1):
    return beta * x + alpha * torch.bmm(left, right)


def _leaky_relu(x, negative_slope=0.01, inplace=False):
    return torch.where(x > 0, x, x * negative_slope)


def _hardsigmoid(x, inplace=False):
    return F.relu6(x + 3) / 6


def _hardswish(x, inplace=False):
    return x * (F.relu6(x + 3) / 6)


def _lerp(start, end, weight):
    return start + weight * (end - start)


def _standardised(x, dims, eps):
    centred = x - x.mean(dims, keepdim=True)
    return centred / torch.sqrt((centred * centred).mean(dims, keepdim=True) + eps)


def _per_channel(x, out, weight, bias):
    shape = (1, -1) + (1,) * (x.dim() - 2)
    out = out if weight is None else out * weight.reshape(shape)
    return out if bias is None else out + bias.reshape(shape)


def _batch_norm(x, running_mean=None, running_var=None, weight=None, bias=None, training=False, momentum=0.1,
                eps=1e-5):
    shape = (1, -1) + (1,) * (x.dim() - 2)
    if training:
        out = _standardised(x, (0, *range(2, x.dim())), eps)
    else:
        out = (x - running_mean.reshape(shape)) / torch.sqrt(running_var.reshape(shape) + eps)
    return _per_channel(x, out, weight, bias)


def _group_norm(x, num_groups, weight=None, bias=None, eps=1e-5):
    out = _standardised(x.reshape(x.shape[0], num_groups, -1), -1, eps).reshape(x.shape)
    return _per_channel(x, out, weight, bias)


def _embedding_renorm(input, weight, padding_idx=None, max_norm=None, norm_type=2.0, scale_grad_by_freq=False,
                      sparse=False):
    """What `F.embedding` leaves in ``weight`` (its looked-up rows renormalised), None when it leaves it alone."""
    if max_norm is None:
        return None
    rows = torch.unique(input)
    norms = torch.linalg.vector_norm(weight[rows], norm_type, -1, keepdim=True)
    scale = torch.where(norms > max_norm, max_norm / (norms + 1e-7), torch.ones_like(norms))
    return weight.index_copy(0, rows, weight[rows] * scale)


def _copy(target, source, non_blocking=False):
    return source.to(target.dtype).expand_as(target)


WRITES = {"embedding": (1, _embedding_renorm)}      # a kernel writing an operand outside autograd: (operand, value)
OUT_OF_PLACE = {"copy_": _copy}                     # an in-place op whose value another program computes

REFERENCES = {
    "norm": _norm, "square": lambda x: x * x, "leaky_relu": _leaky_relu, "log_sigmoid": _log_sigmoid, "var": _var,
    "baddbmm": _baddbmm, "hardsigmoid": _hardsigmoid, "hardswish": _hardswish, "lerp": _lerp,
    "batch_norm": _batch_norm, "group_norm": _group_norm,
    "softmax": _softmax, "log_softmax": _log_softmax, "rms_norm": _rms_norm, "layer_norm": _layer_norm,
    "normalize": _normalize,
    "silu": _silu, "gelu": _gelu, "softplus": _softplus, "scaled_dot_product_attention": _attention,
    "cross_entropy": _cross_entropy, "mse_loss": _mse_loss, "linalg_vector_norm": _vector_norm,
}

VIEWS = ("reshape view view_as reshape_as transpose permute unsqueeze squeeze flatten unflatten T mT t contiguous "
         "unbind movedim swapaxes chunk split narrow select diagonal clone detach_ flip roll "
         "broadcast_to alias").split()
EXACT = ("getitem expand expand_as gather index_select cat stack pad where minimum maximum clamp clamp_min clamp_max "
         "relu abs neg masked_fill index_copy unique tril triu topk amax amin max min embedding one_hot repeat "
         "repeat_interleave nextafter tensor zeros ones zeros_like ones_like full full_like empty eye arange rand "
         "randn rand_like randn_like bernoulli as_tensor relu6 hardtanh scatter take_along_dim unfold tile sign "
         "copysign setitem copy_ fill_ zero_ masked_fill_ normal_ uniform_ max_pool1d max_pool2d max_pool3d "
         "adaptive_max_pool1d adaptive_max_pool2d adaptive_max_pool3d new_zeros new_ones new_full new_empty "
         "new_tensor").split()
CASTS = "to float double half type type_as".split()
CONTRACTIONS = "mul matmul mm bmm mv dot einsum linear bilinear tensordot outer conv1d conv2d conv3d".split()

TABLE: dict[str, Kind] = {
    **{name: View() for name in VIEWS}, **{name: Exact() for name in EXACT}, **{name: Cast() for name in CASTS},
    **{name: Contraction() for name in CONTRACTIONS}, **{name: Composite(fn) for name, fn in REFERENCES.items()},
    "add": SignedSum(), "sub": SignedSum(), "rsub": SignedSum(), "sum": Reduction(), "cumsum": Reduction(),
    "index_add": Reduction(), "scatter_add": Reduction(),
    "mean": Mean(), **{f"adaptive_avg_pool{rank}d": AdaptiveMean() for rank in (1, 2, 3)}, "dropout": Dropout(), "linspace": Elementwise(2), "addcmul": Fused(False),
    "addcdiv": Fused(True),
    # 1 / (1 + exp(-x)) and 1 / sqrt(x): their steps' roundings
    "sigmoid": Elementwise(2 + _lib("exp")), "rsqrt": Elementwise(2),
    # correctly rounded: one rounding
    "div": Elementwise(1), "sqrt": Elementwise(1), "reciprocal": Elementwise(1),
    **{name: Elementwise(_lib(name)) for name in LIBRARY_ULPS},
}

DUNDERS = {"add": "add", "radd": "add", "iadd": "add_", "sub": "sub", "rsub": "rsub", "isub": "sub_", "mul": "mul",
           "rmul": "mul", "imul": "mul_", "truediv": "div", "rtruediv": "div", "rdiv": "div", "div": "div",
           "itruediv": "div_", "pow": "pow",
           "rpow": "pow", "neg": "neg", "matmul": "matmul", "rmatmul": "matmul", "getitem": "getitem",
           "setitem": "setitem", "abs": "abs"}
REFLECTED = ("__rtruediv__", "__rdiv__", "__rpow__")


def op_name(func) -> str:
    """The table name of a torch function: its own name, a dunder's operator, a property's attribute."""
    if isinstance(func, torch._ops.OpOverload):
        return func._schema.name.rpartition("::")[2]        # a traced formula's aten op
    name = getattr(func, "__name__", repr(func))
    if name == "__get__":
        return getattr(func.__self__, "__name__", name)
    if name.startswith("__") and name.endswith("__"):
        return DUNDERS.get(name[2:-2], name)
    return name


@dataclass
class _Slot:
    """A recorded result that carries a gradient: where a reverse pass reads its adjoint."""
    call: Call
    position: int
    tensor: torch.Tensor


class _Primary:
    """The program's own backward, kept differentiable: each adjoint, and (``tangents``) a zero added to it whose
    gradient is the tangent of its value: the sensitivity of a gradient entry to that adjoint's error."""

    def __init__(self, tangents: bool):
        self.tangents, self.adjoints, self.zero = tangents, {}, {}

    def visit(self, slot: int, grad: torch.Tensor | None):
        if grad is None:
            return None     # past a `_Sever`: no part of the program's gradient
        self.adjoints[slot] = grad
        if not self.tangents:
            return None
        self.zero[slot] = torch.full_like(grad, -0.0).requires_grad_()      # -0.0: adding it changes no bit
        return grad + self.zero[slot]


class _Sensitivity:
    def __init__(self):
        self.found = {}

    def visit(self, slot: int, grad: torch.Tensor | None):
        if grad is not None:        # None: the pass reached the slot with no gradient
            self.found[slot] = self.found[slot] + grad if slot in self.found else grad      # one term per pass
        return None


def _weighted(a: torch.Tensor, w1: torch.Tensor, w2: torch.Tensor) -> tuple[float, float]:
    """(sum |a| w1, sum a^2 w2); an entry of zero sensitivity adds nothing, whatever its weight (an infinite value's)"""
    a = a.detach().to(w1.dtype)
    live = a != 0
    det, var = float(torch.where(live, a.abs() * w1, 0).sum()), float(torch.where(live, a * a * w2, 0).sum())
    if not torch.isfinite(a).all() or not math.isfinite(det + var):
        raise Refusal("a sensitivity or a rounding term that is not finite")
    return det, var


@contextlib.contextmanager
def _derived():
    """A reverse pass through the program's backward: refused where torch has no derivative of a kernel's."""
    try:
        yield
    except RuntimeError as error:
        missing = "derivative for" in str(error)     # torch's words for a backward with no derivative
        raise Refusal(f"a kernel's backward is not differentiable ({error})") if missing else error


@contextlib.contextmanager
def _bodies():
    """`torch.nn.functional`'s Python functions run their bodies under a recording, not their dispatch to it."""
    kept = (F.has_torch_function, F.has_torch_function_unary, F.has_torch_function_variadic)
    try:
        F.has_torch_function = F.has_torch_function_unary = F.has_torch_function_variadic = lambda *tensors: False
        yield
    finally:
        F.has_torch_function, F.has_torch_function_unary, F.has_torch_function_variadic = kept


class Recording(TorchFunctionMode):
    """Records every torch function a program calls under it; every value is bit for bit the unrecorded one. `Values`
    bounds a value's entries, `Gradient` adds a backward pass to the program."""

    def __init__(self):
        super().__init__()
        self.calls: list[Call] = []
        self.slots: list[_Slot] = []
        self.slot_of: dict[int, tuple[int, int]] = {}       # a result object's slot, at the version it was made
        self.leaves: dict[int, torch.Tensor] = {}
        self.gradients: list[Gradient] = []
        self.gradient_of: dict[int, tuple[Gradient, int]] = {}      # a `Gradient` output -> its target
        self.handles: list = []
        self.untracked: list[str] = []      # rounded in place outside autograd where no bound follows it
        self.rooted: dict[int, tuple] = {}      # a gradient-free view -> (itself, the leaf it views, their entries)
        self.written: dict[int, tuple] = {}     # a leaf written outside autograd -> (itself, entries, modelled value)
        self.active = None
        self.paused = 0

    @contextlib.contextmanager
    def pause(self):
        self.paused += 1
        try:
            yield
        finally:
            self.paused -= 1

    def close(self) -> None:
        """Drop the hooks (the recorded tensors keep no reference to the recording after it)."""
        for handle in self.handles:
            handle.remove()
        self.handles.clear()
        for call in self.calls:
            if call.aux is not None:
                call.aux.close()

    def __torch_function__(self, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        if self.paused:
            return func(*args, **kwargs)
        if func is torch.autograd.grad:
            return self.user_gradient(*args, **kwargs)
        name = op_name(func)
        if name == "retain_grad":
            return None     # not kept: every pass of the recording would accumulate into it
        if name in ("__deepcopy__", "_set_grad_enabled"):
            return func(*args, **kwargs)        # torch's own copy of a leaf (a new leaf); the program's grad mode
        operands = [value for value in tree_leaves((args, kwargs)) if _floating(value)]
        for operand in operands:
            if operand.is_leaf and operand.requires_grad:
                self.leaves[id(operand)] = operand
        if name in ("detach", "data") and args[0].is_leaf and args[0].requires_grad:
            alias = func(*args, **kwargs)       # the leaf's own data: a write to it is a write to the leaf
            self.rooted[id(alias)] = (alias, self.entries(args[0]))
            return alias
        if name in ("detach", "data") or name == "requires_grad_" and not (args[1:] or [True])[0]:
            return self.sever(args[0]) if args[0].requires_grad and not args[0].is_leaf or name != "requires_grad_" \
                and args[0].requires_grad else func(*args, **kwargs)
        if name == "requires_grad_" or torch._C._functorch.peek_interpreter_stack() is not None:
            return func(*args, **kwargs)        # under a function transform nothing is recorded
        if name in WRITES and (model := self.reentered(WRITES[name][1], args, kwargs)) is not None:
            self.write(name, args[WRITES[name][0]], model)
        elif name.endswith("_") and operands and (not torch.is_grad_enabled() or id(args[0]) in self.rooted):
            twin = OUT_OF_PLACE.get(name) or (func if name[:-1] in TABLE else None)     # on a copy: out of place
            sources = [value for value in operands if value is not args[0]]
            if twin is not None and (sources or name not in TABLE):
                stood = args[0].detach().clone()
                self.write(name, args[0], self.reentered(twin, (stood, *args[1:]), kwargs))
                return func(*args, **kwargs)
        inplace = name.endswith("_") and name not in TABLE
        kind = TABLE.get(name.rstrip("_") if inplace else name, Unknown())
        derived = any(operand.requires_grad and not operand.is_leaf for operand in operands)
        forced = not torch.is_grad_enabled() and not inplace and name != "setitem" and (
            derived or not isinstance(kind, View))      # a gradient-free view of data stays one: writes reach the data
        if not kind.known and getattr(func, "__module__", None) == F.__name__ and hasattr(func, "__code__"):
            with self, _bodies():       # no class of its own: its body's calls are recorded
                return func(*args, **kwargs)
        if name.endswith("_") and type(kind) is Exact and torch.is_grad_enabled() and operands and \
                operands[0] is args[0] and args[0]._base is not None:
            return self.through(name, func, args, kwargs, operands)
        call = Call(name, kind, func, args, kwargs, operands, [self.slot_at(operand) for operand in operands],
                    reflected=func.__name__ in REFLECTED, differentiable=[o.requires_grad for o in operands])
        if isinstance(kind, Composite):
            self.model(call, inplace)
        if inplace and operands:
            call.operands = [operands[0].detach().clone(), *operands[1:]]
        with torch.enable_grad() if forced else contextlib.nullcontext():
            if isinstance(kind, View) and not forced and not torch.is_grad_enabled():
                args_, kwargs_ = call.detached()
                result = func(*args_, **kwargs_)        # a plain alias: read later with gradients on
            else:
                result = func(*args, **kwargs)
            leaves, spec = tree_flatten(result)
            if not any(_floating(leaf) for leaf in leaves) and name != "setitem":
                return result
            if isinstance(kind, View) and len(operands) == 1:
                self.root(call, leaves)
            if any(leaf is operand for leaf in leaves for operand in tree_leaves((args, kwargs))) and \
                    not name.endswith("_"):
                return result       # the operand itself (a no-op cast, `requires_grad_`)
            self.calls.append(call)
            call.outs = [args[0]] if name == "setitem" else [leaf for leaf in leaves if _floating(leaf)]
            rounded = not isinstance(call.kind, Exact) or isinstance(call.kind, Cast) and call.weights() is not None
            for position, out in enumerate(call.outs):
                if not out.requires_grad and rounded:
                    out = call.outs[position] = self.seeded(call, out, inplace)
                call.out_slots.append(self.slot(call, position, out) if out.requires_grad else None)
            if name == "setitem":
                return result
            outs = iter(call.outs)
            leaves = [next(outs) if _floating(leaf) else leaf for leaf in leaves]
            if forced:
                leaves = [self.sever(leaf) if _floating(leaf) and leaf.requires_grad else leaf for leaf in leaves]
            return tree_unflatten(leaves, spec)

    def through(self, name: str, func, args, kwargs, operands):
        """An exact write into a view, recorded as its base rewritten: what reads the base reads the write."""
        view, base = args[0], args[0]._base
        before, differentiable = base.detach().clone(), [base.requires_grad, *(o.requires_grad for o in operands[1:])]
        slots = [self.slot_at(base), *(self.slot_at(operand) for operand in operands[1:])]
        shape, strides, offset = view.shape, view.stride(), view.storage_offset()

        def rewritten(held, *rest, **named):
            held = held.clone()
            func(torch.as_strided(held, shape, strides, offset), *rest, **named)
            return held

        result = func(*args, **kwargs)
        if base.requires_grad and before.stride() == base.stride():
            call = Call(name, Exact(), rewritten, (before, *args[1:]), kwargs, [before, *operands[1:]], slots, [base],
                        differentiable=differentiable)
            self.calls.append(call)
            call.out_slots.append(self.slot(call, 0, base))
        return result

    def reentered(self, program: Callable, args, kwargs):
        """``program`` recorded here, on values whose rounding counts (gradients on)."""
        with torch.enable_grad(), self:
            return program(*args, **kwargs)

    def entries(self, value: torch.Tensor) -> tuple | None:
        """(the leaf ``value`` is or views gradient-free, its entries' places in the leaf), None for any other."""
        if value.is_leaf and value.requires_grad:
            return value, torch.arange(value.numel(), device=value.device).reshape(value.shape)
        return self.rooted.get(id(value), (None, None))[1]

    def root(self, call: Call, leaves: list) -> None:
        found = self.entries(call.operands[0])
        if found is not None:
            leaf, places = found
            for view, moved in zip(leaves, call.rerun([places.double()])):
                if not view.requires_grad:
                    self.rooted[id(view)] = (view, (leaf, moved.long()))

    def write(self, name: str, target: torch.Tensor, model: torch.Tensor) -> None:
        """``target`` is about to be written outside autograd with (a bound's model of) ``model``: a leaf's readers
        then carry the model's error; a write no bound follows is `untracked`."""
        if not model.requires_grad:
            return      # exact data
        found = self.entries(target)
        if found is None or id(found[0]) in self.written:
            self.untracked.append(name)
            return
        leaf, places = found
        self.leaves[id(leaf)] = leaf
        self.written[id(leaf)] = (leaf, places.expand(model.shape), model)

    def state(self, leaf: torch.Tensor) -> "Values":
        """A leaf's entries as the program left them: exact data, but where a write outside autograd put a rounded
        value."""
        if id(leaf) not in self.written:
            return Values(self, leaf.detach())
        _, places, model = self.written[id(leaf)]
        with torch.enable_grad(), self.pause():
            flat = leaf.detach().reshape(-1).index_put((places.reshape(-1),), model.reshape(-1).to(leaf.dtype))
        return Values(self, flat)

    def slot(self, call: Call, position: int, out: torch.Tensor) -> int:
        index = len(self.slots)
        self.slot_of[id(out)] = (index, out._version)
        self.handles.append(out.register_hook(lambda grad: self.visit(index, grad)))
        self.slots.append(_Slot(call, position, out))
        return index

    def model(self, call: Call, inplace: bool) -> None:
        """Record a composite call's reference program on stand-ins of its operands (detached: their own leaves)."""
        if inplace:
            call.kind = Unknown()
            return
        leaves, spec = tree_flatten((call.args, call.kwargs))
        stood = []
        for leaf in leaves:
            if isinstance(leaf, torch.Tensor):
                leaf = leaf.detach().requires_grad_(leaf.is_floating_point() and leaf.requires_grad)
                if leaf.is_floating_point():
                    call.stand_ins.append(leaf if leaf.requires_grad else None)
            stood.append(leaf)
        args, kwargs = tree_unflatten(stood, spec)
        if "input" in kwargs:       # torch's name of the first operand
            args = (kwargs.pop("input"), *args)
        call.aux, drawn = Recording(), torch.random.get_rng_state()
        try:
            with torch.enable_grad(), call.aux:
                call.reference = call.kind.reference(*args, **kwargs)
        except Refusal as refusal:
            call.name, call.kind = f"{call.name} ({refusal})", Unknown()
        torch.random.set_rng_state(drawn)       # the kernel then draws what its reference drew

    def seeded(self, call: Call, out: torch.Tensor, inplace: bool) -> torch.Tensor:
        """A rounded constant given a graph (a -0.0 leaf added: no bit changes), so a reverse pass reaches it."""
        if not torch.is_grad_enabled():
            self.untracked.append(call.name)
            return out
        seed = torch.full((), -0.0, dtype=out.dtype, device=out.device, requires_grad=True)
        self.leaves[id(seed)] = seed
        return out.add_(seed) if inplace else out + seed

    def given(self, value: torch.Tensor) -> None:
        """Declare ``value`` data both evaluations read: the rounding of everything it was computed from is theirs
        alike, and leaves every bound."""
        if value.requires_grad:
            for slot in self.sensitivities(value, (), torch.ones_like(value))[0]:
                self.slots[slot].call.given = True

    def slot_at(self, operand: torch.Tensor) -> int | None:
        """The slot an operand's adjoint is read at: None for a leaf or a constant."""
        if not operand.requires_grad or operand.is_leaf:
            return None
        slot, version = self.slot_of.get(id(operand), (None, None))
        if slot is None or version != operand._version:
            call = Call("a value from outside the recording", Unknown(), None, (), {}, [], [], [operand])
            self.calls.append(call)
            slot = self.slot(call, 0, operand)
            call.out_slots.append(slot)
        return slot

    def sever(self, value: torch.Tensor) -> torch.Tensor:
        slot = self.slot_at(value)
        with torch.enable_grad():
            severed = _Sever.apply(value)
        if slot is not None:
            self.slot_of[id(severed)] = (slot, severed._version)
        return severed

    def visit(self, slot: int, grad: torch.Tensor):
        return None if self.active is None else self.active.visit(slot, grad)

    @contextlib.contextmanager
    def reading(self, reader, sensitive: bool):
        self.active = reader
        try:
            with self.pause(), _derived(), _sensitive() if sensitive else contextlib.nullcontext():
                yield
        finally:
            self.active = None

    def sensitivities(self, outputs, also=(), grad_outputs=None) -> tuple[dict, list]:
        """d<outputs, grad_outputs>/dv at every slot it reaches, and its gradients by ``also``."""
        reader, inputs = _Sensitivity(), list(self.leaves.values())
        if not inputs and not also:
            return {}, []
        with self.reading(reader, True), torch.enable_grad():
            grads = torch.autograd.grad(outputs, inputs + list(also), grad_outputs, allow_unused=True,
                                        retain_graph=True)
            for leaf, grad in zip(inputs, grads):       # what reads a written leaf reads the write's error
                if grad is not None and id(leaf) in self.written:
                    _, places, model = self.written[id(leaf)]
                    torch.autograd.grad(model, inputs, grad.reshape(-1)[places].to(model.dtype), allow_unused=True,
                                        retain_graph=True)
        return reader.found, grads[len(inputs):]

    def read(self, slot: int, a: torch.Tensor, composites: bool) -> Call | None:
        """The call whose result a pass read at sensitivity ``a`` (None: it adds no error), refusing one of no class
        (a composite, unless ``composites``)."""
        call = self.slots[slot].call
        if call.given:
            return None
        if call.kind.known and (composites or call.aux is None):
            return call
        if torch.count_nonzero(a):
            raise Refusal(f"no rounding class for {call.name}")
        return None

    def entry_terms(self, value: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Per entry of an entrywise program's ``value``, (sum |a| u c m, sum a^2 u^2 c m^2) over its ops: one pass,
        each op's result having the value's shape (an entry then reads one entry of each)."""
        det, var = torch.zeros_like(value), torch.zeros_like(value)
        if value.requires_grad:
            for slot, a in self.sensitivities(value, (), torch.ones_like(value))[0].items():
                call = self.read(slot, a, False)
                weights = None if call is None else call.weights()
                if weights is not None:
                    det, var = det + a.abs() * weights[0], var + a * a * weights[1]
        return det.detach(), var.detach()

    def forward_terms(self, sensitivities: dict) -> tuple[float, float]:
        """(sum |a| u c m, sum a^2 u^2 c m^2) over the recorded ops at their sensitivities a; a composite's are its
        reference program's, at its result's sensitivity pulled back through it."""
        if self.untracked:
            raise Refusal(f"{self.untracked[0]} wrote a value outside autograd that no bound follows")
        det = var = 0.0
        for slot, a in sensitivities.items():
            call = self.read(slot, a, True)
            if call is None:
                continue
            if call.aux is not None:
                found = (0.0, 0.0)
                if call.reference.requires_grad:
                    seed = a.detach().to(call.reference.dtype)
                    found = call.aux.forward_terms(call.aux.sensitivities(call.reference, (), seed)[0])
            else:
                weights = call.weights()
                found = (0.0, 0.0) if weights is None else _weighted(a, *weights)
            det, var = det + found[0], var + found[1]
        return det, var

    def user_gradient(self, outputs, inputs, grad_outputs=None, retain_graph=None, create_graph=False,
                      allow_unused=None, **unused):
        """`torch.autograd.grad` called under the recording: the same values, carrying the graph that bounds them."""
        single = isinstance(inputs, torch.Tensor)
        outputs = [outputs] if isinstance(outputs, torch.Tensor) else list(outputs)
        grad_outputs = [grad_outputs] if isinstance(grad_outputs, torch.Tensor) else grad_outputs
        found = Gradient(self, outputs, [inputs] if single else list(inputs), grad_outputs).outputs
        if not allow_unused and any(grad is None for grad in found):
            raise RuntimeError("One of the differentiated Tensors appears to not have been used in the graph")
        return tuple(found)


class Values:
    """The entries of one value of a recording (a program's result or a `Gradient`'s), as scalars `decide` bounds."""

    def __init__(self, recording: Recording, value: torch.Tensor):
        self.recording, self.value = recording, value
        self.size = value.numel()
        self.gradient, self.target = recording.gradient_of.get(id(value), (None, None))

    def zeros(self):
        return torch.zeros(self.size, dtype=torch.float64)

    def floor(self):
        """The value's own last op's term: below every entry's bound."""
        if self.gradient is not None:
            weights = self.gradient.fields().get(("leaf", self.target))
        else:
            slot = self.recording.slot_of.get(id(self.value), (None,))[0] if self.value.requires_grad else None
            call = None if slot is None else self.recording.slots[slot].call
            weights = None if call is None or call.aux is not None or not call.kind.known else call.weights()
        if weights is None:
            return self.zeros(), self.zeros()
        return weights[0].reshape(-1).double(), weights[1].reshape(-1).double()

    def bound(self, entry: int) -> tuple[float, float]:
        """(sum u c |a| m, sum u^2 c a^2 m^2) of one entry, over the forward ops and every gradient's backward ops."""
        if not self.value.requires_grad:
            return 0.0, 0.0
        recording = self.recording
        zeros = [(gradient, key, zero) for gradient in recording.gradients for key, zero in gradient.zero.items()]
        with torch.enable_grad(), recording.pause():
            scalar = self.value.reshape(-1)[entry]
        found, tangents = recording.sensitivities(scalar, [zero for *_, zero in zeros])
        det, var = recording.forward_terms(found)
        for gradient in recording.gradients:
            moved = gradient.backward_terms({key: tangent for (owner, key, _), tangent in zip(zeros, tangents)
                                             if owner is gradient and tangent is not None})
            det, var = det + moved[0], var + moved[1]
        return det, var

    def sketches(self, start: int, stop: int) -> torch.Tensor:
        """Draws ``start`` to ``stop`` (one a row) per entry of a centred normal whose variance is at most the entry's
        probabilistic sum (a gradient's draws are made for all its targets at once)."""
        if self.gradient is not None:
            return self.gradient.sketches(start, stop)[self.target]
        return _chunked(self.recording, start, stop, self.draw)

    def draw(self, generator: torch.Generator, count: int) -> torch.Tensor:
        if not self.value.requires_grad:
            return torch.zeros(count, self.size, dtype=torch.float64)
        recording = self.recording
        with torch.enable_grad():
            by, reader = torch.zeros_like(self.value, requires_grad=True), _Primary(False)
            zeros = [(gradient, key, zero) for gradient in recording.gradients for key, zero in gradient.zero.items()]
            with recording.reading(reader, True):
                tangents = torch.autograd.grad((self.value * by).sum(), list(recording.leaves.values())
                                               + [zero for *_, zero in zeros], create_graph=True,
                                               allow_unused=True)[len(recording.leaves):]
            noised = _sketched(recording, reader.adjoints, generator, count)
            for gradient in recording.gradients:
                gradient.noised(noised, {key: tangent for (owner, key, _), tangent in zip(zeros, tangents)
                                         if owner is gradient and tangent is not None}, generator, count)
            with recording.pause():
                (sample,) = _each(noised, [by])
        return torch.zeros(count, self.size, dtype=torch.float64) if sample is None else \
            sample.reshape(count, -1).double()


SKETCHED_AT_ONCE = 2 ** 26      # entries of noise held at once: draws are made in chunks of this many


def _chunked(recording: "Recording", start: int, stop: int, draw: Callable):
    """``draw(generator, count)`` over draws ``start`` to ``stop`` in chunks the noise of whose recorded values fits
    `SKETCHED_AT_ONCE`, each chunk seeded by its first draw's number; tensors (or lists of them) joined by rows."""
    held = sum(slot.tensor.numel() for slot in recording.slots) or 1
    step = max(1, min(stop - start, SKETCHED_AT_ONCE // held))
    chunks = [draw(torch.Generator().manual_seed(first), min(step, stop - first)) for first in range(start, stop, step)]
    if isinstance(chunks[0], torch.Tensor):
        return torch.cat(chunks)
    return [torch.cat(parts) for parts in zip(*chunks)]


def _each(noised: list, inputs: list) -> list:
    """Per draw (a row each), the gradients by ``inputs`` of sum <value, its draw> over ``noised``'s (value, draws),
    in one batched pass."""
    if not noised:
        return [None] * len(inputs)
    with _derived():
        return torch.autograd.grad([value for value, _ in noised], inputs, [draws for _, draws in noised],
                                   allow_unused=True, retain_graph=True, is_grads_batched=True)


def _noised(noised: list, value, deviation: torch.Tensor, generator: torch.Generator | None, count: int) -> None:
    """Adds (value, draws) to ``noised``, a term <value, z deviation> per draw, z standard normal (``generator``
    None: ``deviation`` holds the draws, one a row)."""
    if value is None or not value.requires_grad:
        return
    if generator is not None:
        deviation = deviation.double() * torch.randn((count, *deviation.shape), generator=generator,
                                                     dtype=torch.float64)
    noised.append((value, torch.nan_to_num(deviation.reshape(count, *value.shape), posinf=0.0).to(value)))


def _sketched(recording: Recording, adjoints: dict, generator: torch.Generator, count: int):
    """Per draw, sum_k <adjoint_k, z_k u sqrt(c_k) m_k> over the known recorded ops (a composite's draw: its
    reference's)."""
    noised: list = []
    for slot, adjoint in adjoints.items():
        call = recording.slots[slot].call
        if call.aux is not None and call.kind.known:
            _noised(noised, adjoint, Values(call.aux, call.reference).draw(generator, count), None, count)
        elif call.kind.known and call.weights() is not None:
            _noised(noised, adjoint, call.weights()[1].sqrt(), generator, count)
    return noised


class Gradient:
    """The gradients of a recorded program's ``outputs`` (on ``grad_outputs``) by ``targets``: `outputs`, the values
    autograd returns, carrying the graph of their own backward; `fields`, the rounding of that backward per adjoint
    (each contribution summed into it and the fan-out sum itself). A composite's backward is its reference
    program's (`composites`: its `Gradient` in the call's own recording)."""

    def __init__(self, recording: Recording, outputs, targets: list[torch.Tensor], grad_outputs=None):
        self.recording, self.targets = recording, targets
        self.index = {id(target): index for index, target in enumerate(targets)}
        self.primary = _Primary(True)
        outputs = [outputs] if isinstance(outputs, torch.Tensor) else list(outputs)
        grad_outputs = [None] * len(outputs) if grad_outputs is None else \
            [grad_outputs] if isinstance(grad_outputs, torch.Tensor) else list(grad_outputs)
        pairs = [(output, seed) for output, seed in zip(outputs, grad_outputs, strict=True) if output.requires_grad]
        self.of = [output for output, _ in pairs]
        earlier = [zero for gradient in recording.gradients for zero in gradient.zero.values()]
        grads = [None] * (len(targets) + len(earlier))
        if pairs and targets:
            with recording.reading(self.primary, False), torch.enable_grad():
                grads = torch.autograd.grad([output for output, _ in pairs], targets + earlier,
                                            None if pairs[0][1] is None else [seed for _, seed in pairs],
                                            create_graph=True, allow_unused=True)
        if any(grad is not None for grad in grads[len(targets):]):
            raise Refusal("a gradient of a recorded gradient")
        self.zero = dict(self.primary.zero)        # key -> the zero added to that adjoint
        self.outputs = []
        with recording.pause(), torch.enable_grad():
            for index, grad in enumerate(grads[:len(targets)]):
                if grad is not None:
                    grad = grad.to_dense() if grad.is_sparse else grad
                    self.zero["leaf", index] = torch.full_like(grad, -0.0).requires_grad_()
                    grad = grad + self.zero["leaf", index]
                    recording.gradient_of[id(grad)] = (self, index)
                    call = Call("gradient", View(), None, (), {}, [], [], [grad])
                    recording.calls.append(call)
                    call.out_slots.append(recording.slot(call, 0, grad))
                self.outputs.append(grad)
        self.composites: list[tuple[Call, Gradient]] = []
        self._fields = None
        self.drawn: dict[tuple[int, int], list[torch.Tensor]] = {}      # `sketches` made, by range
        recording.gradients.append(self)

    def key(self, call: Call, position: int):
        """Where a call's contribution to its ``position``-th operand is summed: a slot, a target, or nowhere."""
        if not call.differentiable[position]:
            return None
        slot = call.operand_slots[position]
        if slot is not None:
            return slot
        index = self.index.get(id(call.operands[position]))
        return None if index is None else ("leaf", index)

    def fields(self) -> dict:
        """key -> (u c m, u^2 c m^2) of the adjoint at a slot (key: its index) or a target (key: ("leaf", index))."""
        if self._fields is not None:
            return self._fields
        recording, adjoints = self.recording, self.primary.adjoints
        sums: dict = {}
        with recording.pause():
            for call in recording.calls:
                given = [adjoints.get(slot) if slot is not None else None for slot in call.out_slots]
                if all(adjoint is None for adjoint in given):
                    continue
                if not call.kind.known:
                    raise Refusal(f"no rounding class for {call.name}")
                given = [torch.zeros_like(out) if adjoint is None else adjoint.detach()
                         for out, adjoint in zip(call.outs, given)]
                unit = _unit(call.outs[0])
                keys = [self.key(call, position) for position in range(len(call.operands))]
                if all(key is None for key in keys):
                    continue
                if call.aux is not None:
                    stood = [stand for stand in call.stand_ins if stand is not None]
                    modelled = Gradient(call.aux, call.reference, stood, given[0].to(call.reference.dtype))
                    self.composites.append((call, modelled))
                    sizes = iter(modelled.outputs)
                    found = [None if stand is None else next(sizes) for stand in call.stand_ins]
                    found = [None if size is None else (0.0, 0.0, size.detach().abs()) for size in found]
                    exact = [torch.zeros_like(operand) for operand in call.operands]
                else:
                    found, exact = call.kind.backward(call, given), None
                for position, key in enumerate(keys):
                    if key is None:
                        continue
                    entry = sums.setdefault(key, [0.0, 0.0, 0.0, -1])
                    if found[position] is not None:
                        w1, w2, size = found[position]
                        entry[0] = entry[0] + unit * w1
                        entry[1] = entry[1] + unit * unit * w2
                    else:       # an exact contribution: its size still enters the fan-out sum
                        exact = exact or call.vjp(call.operands, [adjoint.abs() for adjoint in given])
                        size = exact[position].abs()
                    entry[2] = entry[2] + unit * size
                    entry[3] += 1
        self._fields = {key: (w1 + fan * size, w2 + fan * size * size) for key, (w1, w2, size, fan) in sums.items()
                        if isinstance(size, torch.Tensor)}
        return self._fields

    def stood(self, call: Call, modelled: "Gradient") -> list[tuple]:
        """A composite call's (operand, key, its reference gradient's output) per differentiated operand."""
        outputs = iter(modelled.outputs)
        found = []
        for position, stand in enumerate(call.stand_ins):
            if stand is not None:
                found.append((call.operands[position], self.key(call, position), next(outputs)))
        return [(operand, key, output) for operand, key, output in found if key is not None and output is not None]

    def backward_terms(self, tangents: dict) -> tuple[float, float]:
        """(sum |t| u c m, sum t^2 u^2 c m^2) over this backward's ops, at the tangents t of the adjoints they are
        summed into (by key); a composite's, at its operands' tangents carried into its reference's backward."""
        det = var = 0.0
        if not tangents:
            return det, var
        for key, weights in self.fields().items():
            if tangents.get(key) is not None:
                found = _weighted(tangents[key], *weights)
                det, var = det + found[0], var + found[1]
        for call, modelled in self.composites:
            pairs = [(output, tangents[key].detach().to(output.dtype)) for _, key, output in self.stood(call, modelled)
                     if tangents.get(key) is not None]
            if not pairs:
                continue
            zeros = list(modelled.zero.items())
            with call.aux.pause(), torch.enable_grad(), _derived():
                moved = torch.autograd.grad([output for output, _ in pairs], [zero for _, zero in zeros],
                                            [tangent for _, tangent in pairs], allow_unused=True, retain_graph=True)
            found = modelled.backward_terms({key: tangent for (key, _), tangent in zip(zeros, moved)
                                             if tangent is not None})
            det, var = det + found[0], var + found[1]
        return det, var

    def noised(self, noised: list, values: dict, generator: torch.Generator, count: int,
               direct: dict | None = None) -> None:
        """Adds to ``noised`` this backward's draws against ``values`` (by key): <value, z u sqrt(c) m> over the
        fields and, per composite, <its operand's value, its reference backward's draw> (``direct``: the draws of
        the contributions a target reads directly, by its index)."""
        for key, (_, w2) in self.fields().items():
            _noised(noised, values.get(key), w2.sqrt(), generator, count)
        for call, modelled in self.composites:
            draws = dict(zip(map(id, modelled.targets), modelled.draw(generator, count)))
            for position, stand in enumerate(call.stand_ins):
                key = None if stand is None else self.key(call, position)
                if isinstance(key, tuple) and direct is not None:
                    direct[key[1]] = direct.get(key[1], 0.0) + draws[id(stand)]
                elif key is not None:
                    _noised(noised, values.get(key), draws[id(stand)], None, count)

    def draw(self, generator: torch.Generator, count: int) -> list[torch.Tensor]:
        """Per target, ``count`` draws (rows) of its gradient's rounding: the gradient by the targets of
        sum <adjoint, z u sqrt(c) m> over the forward ops plus `noised` against the values the adjoints belong to
        (second derivatives are symmetric), and the target's own field's draw."""
        recording, fields = self.recording, self.fields()
        values = {key: recording.slots[key].tensor for key in self.zero if not isinstance(key, tuple)}
        direct: dict = {}
        with recording.pause(), torch.enable_grad():
            noised = _sketched(recording, self.primary.adjoints, generator, count)
            self.noised(noised, values, generator, count, direct)
            moved = _each(noised, self.targets)
        draws = []
        for index, (target, sample) in enumerate(zip(self.targets, moved)):
            sample = torch.zeros(count, target.numel(), dtype=torch.float64) if sample is None else \
                sample.reshape(count, -1).double()
            if ("leaf", index) in fields:
                sample = sample + fields["leaf", index][1].reshape(-1).double().sqrt() * torch.randn(
                    (count, target.numel()), generator=generator, dtype=torch.float64)
            draws.append(sample + direct.get(index, 0.0))
        return draws

    def sketches(self, start: int, stop: int) -> list[torch.Tensor]:
        if (start, stop) not in self.drawn:
            self.drawn[start, stop] = _chunked(self.recording, start, stop, self.draw)
        return self.drawn[start, stop]


@dataclass
class Decision:
    """`decide`'s verdict. ``within``: per entry, whether the difference is within the bound (False: refused, or left
    undecided once another entry of the call was refused)."""
    within: torch.Tensor
    form: str               # what decided the last entries: exact, last op, sketch, deterministic, probabilistic,
                            # vacuous (a refusal)
    ratio: float            # the largest difference over its bound, among the entries bounded by their own pass
    bounded: int            # entries decided by their own reverse pass

    @property
    def roundoff(self) -> bool:
        """True: every entry is within its bound."""
        return bool(self.within.all())


def scale(scalars: int) -> float:
    """lambda: the probabilistic form's width for ``scalars`` decided together at `FALSE_REFUSAL`."""
    return math.sqrt(2 * math.log(2 * scalars / FALSE_REFUSAL))


def tolerance(det: float, var: float, scalars: int) -> tuple[float, str]:
    """min(tau_det, tau_prob) and the form attaining it."""
    prob = scale(scalars) * math.sqrt(var)
    underflowed = var < sys.float_info.min      # squares lost below the normal range: only the sum stands
    return (det, "deterministic") if det <= prob or underflowed else (prob, "probabilistic")


def _magnitude(*values: torch.Tensor) -> float:
    """The largest finite |entry| (0.0: none)."""
    finite = [value.detach()[torch.isfinite(value)] for value in values]
    return max((float(entries.abs().max()) for entries in finite if entries.numel()), default=0.0)


def decide(comparisons: list[tuple[torch.Tensor, list]], scalars: int | None = None) -> list[Decision]:
    """Per comparison (a difference of two evaluations of one function, and the `Values` of each side), whether each
    entry is within the sides' combined bound, deciding cheaply first: an exact zero; the sides' last ops' terms
    (below the bound); normal sketches of the probabilistic sum, shared by every comparison, whose chi-square lower
    limit is below the bound but for `FALSE_REFUSAL` (while a doubled round costs fewer passes than the entries
    left); then each remaining entry by its own reverse pass. A bound that is vacuous (not below the largest value
    its own comparison holds, or not finite) accepts nothing: there rounding explains any difference, so the
    comparison has no power. ``scalars``: how many are decided together (default:
    these)."""
    flats = [difference.detach().reshape(-1).double().abs() for difference, _ in comparisons]
    scalars = scalars or max(sum(flat.numel() for flat in flats), 1)
    width = scale(scalars)
    # a bound as large as its comparison's values tells none from zero: vacuous. A gradient, which may be annihilated,
    # is judged with its `Gradient`'s other targets compared here and the outputs it differentiates
    wider: dict[int, float] = {}
    for _, sides in comparisons:
        for side in sides:
            if side.gradient is not None:
                key = id(side.gradient)
                wider[key] = max(wider.get(key, _magnitude(*side.gradient.of)), _magnitude(side.value))
    largest = [max([_magnitude(*(side.value for side in sides)),
                    *(wider[id(side.gradient)] for side in sides if side.gradient is not None)])
               for _, sides in comparisons]
    found = [Decision(flat == 0, "exact", 0.0, 0) for flat in flats]
    left = []       # per comparison, the entries not yet decided
    for flat, (_, sides), decision, own in zip(flats, comparisons, found, largest):
        pending = ~decision.within & torch.isfinite(flat)
        if pending.any():
            floors = [side.floor() for side in sides]
            det, var = sum(floor[0] for floor in floors), sum(floor[1] for floor in floors)
            floor = torch.minimum(det, width * var.sqrt())
            decision.within |= pending & (flat <= floor) & (floor < own)
            decision.form = "last op"
        left.append(pending & ~decision.within)

    def bounded(index: int, entry: int) -> bool:
        flat, sides, decision = flats[index], comparisons[index][1], found[index]
        bounds = [side.bound(entry) for side in sides]
        tau, form = tolerance(sum(b[0] for b in bounds), sum(b[1] for b in bounds), scalars)
        decision.bounded += 1
        decision.within[entry] = float(flat[entry]) <= tau < largest[index]
        left[index][entry] = False
        ratio = float(flat[entry]) / tau if tau else math.inf
        if not tau < largest[index]:
            decision.ratio, decision.form = ratio, "vacuous"
        elif ratio >= decision.ratio:
            decision.ratio, decision.form = ratio, form
        return bool(decision.within[entry])

    # one refusal settles the call (the entries left stay undecided, not within): the largest difference left first
    first = max((index for index, pending in enumerate(left) if pending.any()),
                key=lambda index: float(flats[index][left[index]].max()), default=None)
    if first is not None and not bounded(first, int(torch.where(left[first], flats[first], -1).argmax())):
        return found
    squares, drawn = [torch.zeros_like(flat) for flat in flats], 0
    while drawn < SKETCHES[1] and sum(int(pending.sum()) for pending in left) > max(drawn, SKETCHES[0]):
        numbers = range(drawn, max(2 * drawn, SKETCHES[0]))
        drawn = numbers.stop
        limit, low = chi2.isf(FALSE_REFUSAL / scalars, drawn), chi2.ppf(FALSE_REFUSAL / scalars, drawn)
        for index, (flat, (_, sides)) in enumerate(zip(flats, comparisons)):
            if left[index].any():
                for side in sides:      # squares summed: any dependence between the sides only narrows their law
                    squares[index] += (side.sketches(numbers.start, numbers.stop) ** 2).sum(0)
                passed = left[index] & (flat <= (squares[index] / limit).sqrt()) & (
                    width * (squares[index] / low).sqrt() < largest[index])        # its upper limit: not vacuous
                found[index].within |= passed
                found[index].form = "sketch"
                left[index] &= ~passed
    for index, (flat, square) in enumerate(zip(flats, squares)):
        entries = torch.nonzero(left[index]).flatten()
        suspicion = flat[entries] / square[entries].sqrt() if drawn else flat[entries]      # nan (0 / 0) sorts first
        for entry in entries[torch.argsort(suspicion, descending=True)].tolist():
            if not bounded(index, entry):
                return found
    return found
