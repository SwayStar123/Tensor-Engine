"""Structural facts read off an op's executable definition, not declared per primitive.

An abstract interpreter (docs/research/structural_facts.md): the executor's per-op closure (`Primitive.run` on the
parameter as used) and its autograd backward execute on float64 tensors at a generic point while a dispatch mode
interprets every ATen call in the domain *fixed / varies* per entry. A fixed entry is the executed float at every point
of the probe's region (the leaves' fixed entries held, the others free). The knowledge is one table of ATen op classes
(`_rule`), shared by every primitive. A queried entry is *zero* (fixed at 0: proved, given the table), *nonzero* (fixed
and nonzero, or a witness: at some generic point its value exceeds `MARGIN` times the largest magnitude the computation
reached, far above the rounding residue a cancellation leaves) or open (neither, never read as either). A zero of
a product with a fixed zero is exact in IEEE arithmetic while every value is finite (`assumptions.ZERO_PRODUCTS`); one
through a result fixed by a cancellation (x / x) is the derivative's, which the executed backward may leave as a
rounding residue (`assumptions.EXACT_CANCELLATION`).
"""
from __future__ import annotations

import itertools
from dataclasses import dataclass

import torch
from torch.overrides import TorchFunctionMode
from torch.utils._python_dispatch import TorchDispatchMode
from torch.utils._pytree import tree_flatten, tree_map

MARGIN = 1e-8       # a witness's least |value| over the computation's largest magnitude (float64 rounding: 2^-52)
SEEDS = 16          # generic points tried for a witness: a piecewise map (a ReLU's gate) is zero on part of the space

aten = torch.ops.aten

# Python-level reads of a tensor's values: a branch on one follows a single point, not the function
ESCAPES = {torch.Tensor.tolist, torch.Tensor.numpy, torch.Tensor.item, torch.Tensor.__bool__, torch.Tensor.__int__,
           torch.Tensor.__float__, torch.Tensor.__index__, torch.Tensor.__array__, torch.equal, torch.allclose,
           torch.is_nonzero, torch.Tensor.equal, torch.Tensor.allclose, torch.Tensor.is_nonzero}


class ValueDependent(Exception):
    """The definition reads a varying value in Python, or makes a shape of one: no single run is the function."""


@dataclass(frozen=True)
class Verdict:
    """Per entry of one queried tensor: ``zero`` (proved), ``nonzero`` (witnessed); neither: open."""
    zero: torch.Tensor
    nonzero: torch.Tensor

    @property
    def open(self) -> torch.Tensor:
        return ~(self.zero | self.nonzero)


def _key(t: torch.Tensor) -> tuple:
    """A tensor's identity as storage and geometry (an autograd-saved copy of a tracked tensor shares it)."""
    return t.untyped_storage().data_ptr(), t.storage_offset(), tuple(t.shape), t.stride(), t.dtype


def _bytes(t: torch.Tensor) -> torch.Tensor:
    """The storage byte offsets of each entry of ``t`` (shape (*t.shape, element size))."""
    size = t.element_size()
    start = torch.arange(t.untyped_storage().nbytes() // size).as_strided(t.shape, t.stride(), t.storage_offset())
    return start.unsqueeze(-1) * size + torch.arange(size)


class _Interpreter(TorchDispatchMode):
    """Carries `varies` per byte of every storage the definition writes (`_rule`), so views and writes through them
    stay exact, holding every tensor so no storage is reused. A storage never seen existed before the leaves (a buffer,
    a table the definition closes over) and every value read leaving the dispatcher is refused (`_Guard`), so it is a
    constant: fixed. ``numbers``: value numbers; two tensors of one number are equal entry by entry."""

    def __init__(self):
        super().__init__()
        self.storages: dict[int, torch.Tensor] = {}
        self.held: list[torch.Tensor] = []
        self.numbers: dict[tuple, int] = {}
        self.fresh = itertools.count(-1, -1)    # computed values' numbers (the leaves' are their indices)
        self.scale = 0.0        # the largest finite magnitude any computed value reached

    def mask(self, t: torch.Tensor) -> torch.Tensor:
        found = self.storages.get(t.untyped_storage().data_ptr())
        if found is None or not t.numel():
            return torch.zeros(t.shape, dtype=torch.bool)
        return found[_bytes(t)].any(-1)

    def set(self, t: torch.Tensor, varies: torch.Tensor) -> None:
        if not t.numel():
            return
        storage = t.untyped_storage()
        found = self.storages.setdefault(storage.data_ptr(), torch.zeros(storage.nbytes(), dtype=torch.bool))
        found[_bytes(t)] = varies.expand(t.shape).unsqueeze(-1)
        self.held.append(t)

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        operands = [a for a in tree_flatten((args, kwargs))[0] if isinstance(a, torch.Tensor)]
        varying = any(self.mask(t).any() for t in operands)
        if varying and (func is aten._local_scalar_dense.default or _shaped(self, func, operands)):
            raise ValueDependent(f"{func} reads a varying value")
        before = list(args)
        for i, (a, arg) in enumerate(zip(args, func._schema.arguments)):
            if isinstance(a, torch.Tensor) and arg.alias_info is not None and arg.alias_info.is_write:
                if i == 0:                      # an in-place op: its rule reads the operand it overwrites
                    before[0] = a.clone()
                    self.set(before[0], self.mask(a))
                ptr = a.untyped_storage().data_ptr()    # every view of the written storage loses its value number
                self.numbers = {key: n for key, n in self.numbers.items() if key[0] != ptr}
        out = func(*args, **kwargs)
        if varying and any(not isinstance(o, torch.Tensor) for o in tree_flatten(out)[0] if o is not None):
            raise ValueDependent(f"{func} returns a Python value of a varying tensor")
        if torch.Tag.nondeterministic_seeded in func.tags:
            masks = _every(out, True)
        elif not varying or (func in (aten.sub.Tensor, aten.div.Tensor) and kwargs.get("alpha", 1) == 1
                             and _same(self, *before[:2])):
            masks = _every(out, False)          # x - x = 0 and x / x = 1 for finite nonzero x
        else:
            masks = _rule(self, func, before, kwargs, out)
        for o, m in zip(tree_flatten(out)[0], tree_flatten(masks)[0]):
            if isinstance(o, torch.Tensor):
                self.set(o, m)
                finite = o.detach()[o.detach().isfinite()] if o.is_floating_point() else o.new_zeros(0)
                if finite.numel():
                    self.scale = max(self.scale, float(finite.abs().max()))
        for o in tree_flatten(out)[0]:
            if isinstance(o, torch.Tensor):     # a fresh value, or an exact copy's
                copy = (func.overloadpacket in COPIES and o.shape == before[0].shape and o.dtype == before[0].dtype
                        and _key(before[0]) in self.numbers)
                self.numbers[_key(o)] = self.numbers[_key(before[0])] if copy else next(self.fresh)
        return out


def _shaped(ip: _Interpreter, func, operands: list) -> bool:
    """Whether a varying value sets an output shape: an index or mask operand that varies, or any varying operand of an
    op without one (`nonzero`, `unique`)."""
    if not {torch.Tag.dynamic_output_shape, torch.Tag.data_dependent_output} & set(func.tags):
        return False
    indices = [t for t in operands if not t.is_floating_point()]
    return any(ip.mask(t).any() for t in indices or operands)


class _Guard(TorchFunctionMode):
    """Refuses a Python read of a varying value (`ESCAPES`): those leave the dispatcher, so `_Interpreter` never sees
    them. With ``cut``, a result's fixed entries pass no gradient back: constant on the region, they have zero
    derivative in every varying leaf entry (`gradients` reads the varying entries' gradients from that pass only)."""

    def __init__(self, ip: _Interpreter, cut: bool):
        super().__init__()
        self.ip, self.cut = ip, cut

    def __torch_function__(self, func, types, args=(), kwargs=None):
        if func in ESCAPES and any(isinstance(a, torch.Tensor) and self.ip.mask(a).any()
                                   for a in tree_flatten((args, kwargs or {}))[0]):
            raise ValueDependent(f"{getattr(func, '__name__', func)} reads a varying value")
        out = func(*args, **(kwargs or {}))
        if self.cut:
            for o in tree_flatten(out)[0]:
                if isinstance(o, torch.Tensor) and o.requires_grad and o.grad_fn is not None:
                    keep = self.ip.mask(o)
                    if not keep.all():
                        o.register_hook(lambda g, keep=keep.to(o.dtype): g * keep)
        return out


def _same(ip: _Interpreter, a, b) -> bool:
    """Whether ``a`` and ``b`` are tensors of one value number."""
    if not (isinstance(a, torch.Tensor) and isinstance(b, torch.Tensor) and a.shape == b.shape):
        return False
    number = ip.numbers.get(_key(a))
    return number is not None and number == ip.numbers.get(_key(b))


def _indicator(ip: _Interpreter, a):
    """A floating operand as the float64 indicator of its varying entries (an index or scalar unchanged)."""
    if isinstance(a, torch.Tensor) and a.is_floating_point():
        return ip.mask(a).to(torch.float64)
    return a


def _nonzero(ip: _Interpreter, a: torch.Tensor) -> torch.Tensor:
    """Entries not fixed at 0."""
    return ip.mask(a) | (a != 0)


def _every(out, value: bool):
    return tree_map(lambda o: torch.full(o.shape, value, dtype=torch.bool) if isinstance(o, torch.Tensor) else o, out)


def _set(out):
    return tree_map(lambda o: o != 0 if isinstance(o, torch.Tensor) else o, out)


def _union(a, b):
    return tree_map(lambda x, y: x | y if isinstance(x, torch.Tensor) else x, a, b)


# each output entry a copy of operand entries at fixed indices, a sum of such copies, or an inserted constant
TRANSPORT = {aten.view, aten._unsafe_view, aten.reshape, aten.permute, aten.transpose, aten.t, aten.expand,
             aten.squeeze, aten.unsqueeze, aten.slice, aten.select, aten.cat, aten.stack, aten.clone, aten.alias,
             aten._to_copy, aten.detach, aten.lift_fresh_copy, aten.flip, aten.roll, aten.repeat, aten.index_select,
             aten.gather, aten.scatter_add, aten.scatter, aten.index, aten.index_put, aten.slice_backward,
             aten.select_backward, aten.tril, aten.triu, aten.unfold, aten.as_strided, aten.split,
             aten.split_with_sizes, aten.unbind, aten.diagonal, aten.narrow, aten.copy, aten.sum, aten.mean,
             aten.constant_pad_nd, aten.diag_embed, aten.unfold_backward, aten.index_add, aten.embedding,
             aten.embedding_dense_backward, aten.cumsum, aten.expand_copy, aten.permute_copy, aten.view_copy,
             aten.unsqueeze_copy, aten.squeeze_copy, aten.t_copy, aten.transpose_copy, aten.flatten,
             aten.avg_pool1d, aten.avg_pool2d, aten.avg_pool2d_backward, aten.avg_pool3d, aten.avg_pool3d_backward,
             aten._adaptive_avg_pool2d, aten._adaptive_avg_pool2d_backward, aten.im2col, aten.col2im,
             aten.upsample_nearest2d, aten.upsample_nearest2d_backward, aten.reflection_pad1d, aten.reflection_pad2d,
             aten.replication_pad1d, aten.replication_pad2d, aten.reflection_pad1d_backward,
             aten.reflection_pad2d_backward, aten.replication_pad1d_backward, aten.replication_pad2d_backward}
LOGICAL = {aten.bitwise_and: True, aten.logical_and: True, aten.bitwise_or: False, aten.logical_or: False}   # an and?
# each output entry equal to its operand's (the value number passes when the shape does)
COPIES = {aten.clone, aten.alias, aten.detach, aten._to_copy, aten.view, aten._unsafe_view, aten.reshape, aten.expand,
          aten.sum, aten.mean}
# each output a sum of products of one entry per floating operand it reads
MULTILINEAR = {aten.mul, aten.mm, aten.bmm, aten.matmul, aten.dot, aten.mv, aten.convolution_backward}
# per op whose integer index may vary: (the index argument, the number of values an index entry can take)
INDEXED = {aten.gather: (2, lambda a: a[0].shape[a[1]]), aten.scatter_add: (2, lambda a: a[0].shape[a[1]]),
           aten.index_select: (2, lambda a: a[0].shape[a[1]]),
           aten.embedding: (1, lambda a: a[0].shape[0]), aten.embedding_dense_backward: (1, lambda a: a[2])}
REDUCTIONS = {aten.max, aten.min, aten.amax, aten.amin, aten.logsumexp, aten.prod, aten.var, aten.std, aten.norm, aten.linalg_vector_norm}
SELECTIONS = {aten.topk, aten.sort, aten.kthvalue, aten.argsort}
# elementwise maps ATen does not tag pointwise
POINTWISE = {aten.hardswish, aten.log_sigmoid_forward}
SHAPE_ONLY = {aten.zeros_like, aten.ones_like, aten.full_like, aten.new_zeros, aten.new_ones, aten.new_full}
# elementwise activation VJPs ATen does not tag pointwise (each linear in its first operand, ``grad_output``)
POINTWISE_VJPS = {aten.elu_backward, aten.hardsigmoid_backward, aten.hardswish_backward, aten.hardtanh_backward,
                  aten.leaky_relu_backward, aten.log_sigmoid_backward, aten.mish_backward, aten.softplus_backward}


def _rule(ip: _Interpreter, func, args, kwargs, out):
    """The outputs' `varies` masks by the class of ``func``: a sound over-approximation (an entry it calls fixed is
    constant on the region); an unlisted op is opaque (every entry varies)."""
    packet = func.overloadpacket
    name = packet.__name__
    if name.endswith("_") and hasattr(aten, name[:-1]):    # an in-place op: its out-of-place rule on the old value
        packet = getattr(aten, name[:-1])
    if packet is aten.fill:             # every entry is the fill value
        return ip.mask(args[1]).expand(out.shape) if isinstance(args[1], torch.Tensor) else _every(out, False)
    if packet in (aten.max, aten.min) and _arg(func, args, kwargs, "dim") is not None:
        packet = aten.topk              # (values, indices) along a dim: a selection
    if packet in (aten.max_pool2d_with_indices, aten.max_pool2d_with_indices_backward):
        return _max_pool(ip, func, args, out)
    if packet in TRANSPORT:
        if any(isinstance(a, torch.Tensor) and not a.is_floating_point() and ip.mask(a).any()
               for a in tree_flatten((args, kwargs))[0]):
            return _moved(ip, func, packet, args, kwargs, out)
        lifted = tree_map(lambda a: _indicator(ip, a), list(args))
        if packet is aten.constant_pad_nd and len(lifted) > 2:
            lifted[2] = 0.0             # the padding is a constant
        return _set(func(*lifted, **{k: _indicator(ip, v) for k, v in kwargs.items()}))
    if packet in MULTILINEAR:
        return _multilinear(ip, func, args, kwargs)
    if packet is aten.convolution:      # multilinear in (input, weight), plus the bias
        varies = _multilinear(ip, func, [*args[:2], None, *args[3:]], kwargs)
        return varies if args[2] is None else varies | ip.mask(args[2]).reshape(-1, *[1] * (out.dim() - 2))
    if packet in LOGICAL and all(isinstance(a, torch.Tensor) and a.dtype == torch.bool for a in args[:2]):
        a, b = args[:2]                 # a fixed false operand absorbs an and, a fixed true one an or
        absorbing = (lambda t: ~t.bool()) if LOGICAL[packet] else (lambda t: t.bool())
        held = (~ip.mask(a) & absorbing(a)) | (~ip.mask(b) & absorbing(b))
        return ((ip.mask(a) | ip.mask(b)) & ~held).expand(out.shape)
    if packet is aten.div:              # the numerator's fixed zeros stay 0 (a finite divisor)
        a, b = args[0], args[1]
        b_varies = ip.mask(b) if isinstance(b, torch.Tensor) else torch.zeros((), dtype=torch.bool)
        return (ip.mask(a) | (_nonzero(ip, a) & b_varies)).expand(out.shape)
    if packet in (aten.where, aten.masked_fill):    # a fixed condition selects; a varying one between two equal constants
        cond, a, b = (args[0], args[1], args[2]) if packet is aten.where else (args[1], args[2], args[0])
        pick = lambda v: ip.mask(v) if isinstance(v, torch.Tensor) else torch.zeros((), dtype=torch.bool)
        equal = ~pick(a) & ~pick(b) & (torch.as_tensor(a) == torch.as_tensor(b))
        return (torch.where(cond, pick(a), pick(b)) | (ip.mask(cond) & ~equal)).expand(out.shape)
    if packet is aten._softmax:
        return _softmax(ip, args[0], args[1])
    if packet is aten._softmax_backward_data:
        return _softmax_backward(ip, args[0], args[1], args[2])
    if packet in POINTWISE_VJPS or (torch.Tag.pointwise in func.tags and func.__name__.split(".")[0].endswith("_backward")
                                    and func._schema.arguments[0].name == "grad_output"):
        # a pointwise VJP: grad_output times a coefficient, exact where the other operands are fixed
        rest = torch.zeros(out.shape, dtype=torch.bool)
        for a in args[1:]:
            if isinstance(a, torch.Tensor):
                rest = rest | ip.mask(a)
        coefficient = func(torch.ones_like(args[0]), *args[1:], **kwargs) != 0
        return (ip.mask(args[0]) & (coefficient | rest)) | (_nonzero(ip, args[0]) & rest)
    if torch.Tag.pointwise in func.tags or packet in POINTWISE:
        varies = torch.zeros(out.shape, dtype=torch.bool)
        for a in tree_flatten((args, kwargs))[0]:
            if isinstance(a, torch.Tensor):
                varies = varies | ip.mask(a)
        return varies
    if packet is aten.cumprod:          # a prefix product: fixed at 0 from a fixed zero on
        dim = args[1]
        return (ip.mask(args[0]).cumsum(dim) > 0) & ~((~_nonzero(ip, args[0])).cumsum(dim) > 0)
    if packet in SHAPE_ONLY:
        return torch.zeros(out.shape, dtype=torch.bool)
    if packet in REDUCTIONS or packet in SELECTIONS:    # an entry reads every entry of its row (or all)
        dims = _arg(func, args, kwargs, "dim")
        dims = () if dims is None else (dims,) if isinstance(dims, int) else tuple(dims)
        row = ip.mask(args[0]).any(dims, keepdim=True) if dims else ip.mask(args[0]).any()

        def shaped(o):
            return row.expand(o.shape) if o.dim() == row.dim() else row.squeeze(dims).expand(o.shape)
        return tree_map(lambda o: shaped(o) if isinstance(o, torch.Tensor) else o, out)
    return _every(out, True)


def _arg(func, args, kwargs, name: str):
    """The argument ``name`` of a call by its schema (None: absent or defaulted to None)."""
    for i, arg in enumerate(func._schema.arguments):
        if arg.name == name:
            return args[i] if i < len(args) else kwargs.get(name, arg.default_value)
    return None


def _max_pool(ip: _Interpreter, func, args, out):
    """A max over each window selects one entry: an output varies where its window reads a varying entry; the backward
    sends each window's gradient to an entry the selection picks, any of the window's."""
    if func.overloadpacket is aten.max_pool2d_with_indices:
        values, _ = func(ip.mask(args[0]).to(torch.float64), *args[1:])
        return values != 0, values != 0
    grad, x, kernel, stride, padding, dilation, ceil = args[:7]
    if any(d != 1 for d in dilation):
        return _every(out, True)
    lifted = (ip.mask(grad) | (_nonzero(ip, grad) & ip.mask(x).any())).to(torch.float64)
    return aten.avg_pool2d_backward(lifted, x.to(torch.float64), kernel, stride, padding, ceil, True, None) != 0


def _multilinear(ip: _Interpreter, func, args, kwargs):
    """A term varies iff one factor varies and no other is fixed at 0: the op on (varies of one operand, not-fixed-zero
    of the others), united over the operands."""
    tensors = [i for i, a in enumerate(args) if isinstance(a, torch.Tensor)]
    varies = None
    for i in tensors:
        lifted = list(args)
        for j in tensors:
            lifted[j] = (ip.mask(args[j]) if j == i else _nonzero(ip, args[j])).to(torch.float64)
        term = _set(func(*lifted, **kwargs))
        varies = term if varies is None else _union(varies, term)
    return varies


def _moved(ip: _Interpreter, func, packet, args, kwargs, out):
    """A transport whose index varies. Each varying index entry may take any value. In an additive op each output entry
    reads one index entry or receives each source entry by its own, so the union over constant fillings of the varying
    entries covers every assignment; an entry is fixed only if every source it may read is fixed at 0. An overwriting
    `scatter` (the last writer wins) is read as its additive union of writers, beside the entries kept or replaced."""
    if packet is aten.scatter:
        return _overwritten(ip, args, out)
    if packet not in INDEXED:
        return _every(out, True)
    at, values = INDEXED[packet]
    varies = _every(out, False)
    lifted = [_nonzero(ip, a).to(torch.float64) if isinstance(a, torch.Tensor) and a.is_floating_point() else a
              for a in args]
    for v in range(values(args)):
        lifted[at] = torch.where(ip.mask(args[at]), v, args[at])
        varies = _union(varies, _set(func(*lifted, **kwargs)))
    return varies


def _overwritten(ip: _Interpreter, args, out) -> torch.Tensor:
    """`scatter(self, dim, index, src or value)` with a varying index: an entry varies if it may receive a source not
    fixed at 0, or may be overwritten while its own value varies or is nonzero (or differs from a written constant)."""
    target, dim, index, src = args[:4]
    reached = torch.zeros(target.shape, dtype=torch.float64)
    written = torch.zeros(target.shape, dtype=torch.float64)
    ones = torch.ones(index.shape, dtype=torch.float64)
    sources = _nonzero(ip, src).to(torch.float64) if isinstance(src, torch.Tensor) else None
    for v in range(target.shape[dim]):
        moved = torch.where(ip.mask(index), v, index)
        written = written.scatter_add(dim, moved, ones)
        if sources is not None:
            reached = reached.scatter_add(dim, moved, sources)
    kept = ip.mask(target) | (target != 0) if sources is not None else ip.mask(target) | (target != src)
    return ip.mask(target) | (reached != 0) | ((written != 0) & kept)


def _softmax(ip: _Interpreter, x: torch.Tensor, dim: int) -> torch.Tensor:
    """A row varies unless every entry is fixed; a fixed -inf maps to an exact 0, and a row with one entry that is not
    a fixed -inf maps to the constant one-hot (exp(0) / exp(0))."""
    masked = ~ip.mask(x) & (x == float("-inf"))
    lone = (~masked).sum(dim, keepdim=True) == 1
    return ip.mask(x).any(dim, keepdim=True) & ~masked & ~lone


def _softmax_backward(ip: _Interpreter, g: torch.Tensor, p: torch.Tensor, dim: int) -> torch.Tensor:
    """p_k g_k - p_k sum_j g_j p_j: 0 where p is fixed at 0, and on a row whose p is a fixed one-hot (g_k - g_k)."""
    p_varies = ip.mask(p)
    one_hot = ~p_varies.any(dim, keepdim=True) & ((p != 0).sum(dim, keepdim=True) == 1) & (p.sum(dim, keepdim=True) == 1)
    term = ip.mask(g) | (p_varies & _nonzero(ip, g))      # g_k p_k varies, given p_k not fixed at 0
    return _nonzero(ip, p) & ~one_hot & (term | (term & _nonzero(ip, p)).any(dim, keepdim=True))


def generic(shape, fixed: torch.Tensor | None, seed: int) -> tuple[torch.Tensor, torch.Tensor]:
    """A generic point of a leaf: standard normal where it varies, its constant where ``fixed`` (float64, NaN:
    varies; None: varies everywhere) holds one. Returns (value, varies)."""
    value = torch.randn(shape, dtype=torch.float64, generator=torch.Generator().manual_seed(seed))
    if fixed is None:
        return value, torch.ones(shape, dtype=torch.bool)
    varies = fixed.isnan()
    return torch.where(varies, value, fixed), varies


def gradients(run, inputs: list, param, demanded: torch.Tensor, same=lambda i, j: False
              ) -> tuple[list[Verdict], Verdict | None]:
    """The VJP of ``run`` (inputs, parameter -> output) at generic points: per input and for the parameter, which
    gradient entries are zero and which nonzero. ``inputs``: per input (shape, structural constants: float64, NaN where
    it varies; None: varies everywhere); ``param``: (shape, constants) or None; ``demanded``: the output entries whose
    gradient is read (the cotangent varies there and is fixed at 0 elsewhere); ``same(i, j)``: inputs i and j are one
    executed tensor (equal leaves, one value number). A varying leaf entry's gradient is read from a pass where fixed
    results pass none back (`_Guard`); a fixed entry's, and every one where two leaves are equal (a result constant on
    that thinner region may still move with one leaf alone), from a plain one."""
    specs = [*inputs, *([param] if param is not None else [])]
    numbers = [next(j for j in range(i + 1) if j == i or same(j, i)) for i in range(len(inputs))]
    varies = [generic(shape, fixed, 0)[1] for shape, fixed in specs]
    found = None
    related = len(set(numbers)) < len(numbers)
    for seed in range(SEEDS):
        point = _vjp(run, specs, numbers, param is not None, demanded, 1000 * seed, not related)
        if not related and not all(v.all() for v in varies):
            plain = _vjp(run, specs, numbers, param is not None, demanded, 1000 * seed, False)
            point = [Verdict(torch.where(v, a.zero, b.zero), torch.where(v, a.nonzero, b.nonzero))
                     for v, a, b in zip(varies, point, plain)]
        found = point if found is None else [Verdict(a.zero | b.zero, a.nonzero | b.nonzero)
                                             for a, b in zip(found, point)]
        if not any(v.open.any() for v in found):
            break
    if any((v.zero & v.nonzero).any() for v in found):
        raise AssertionError("structural: an entry both proved zero and witnessed nonzero (an unsound table rule)")
    return found[:len(inputs)], found[len(inputs)] if param is not None else None


def _vjp(run, specs: list, numbers: list[int], has_param: bool, demanded: torch.Tensor, seed: int,
         cut: bool) -> list[Verdict]:
    ip = _Interpreter()
    leaves = []
    for k, (shape, fixed) in enumerate(specs):
        value, varies = generic(shape, fixed, seed + (numbers[k] if k < len(numbers) else k))
        leaves.append(value.requires_grad_())
        ip.set(leaves[-1], varies)
        if k < len(numbers):
            ip.numbers[_key(leaves[-1])] = numbers[k]
    n_inputs = len(numbers)
    with _Guard(ip, cut), ip:
        out = run(leaves[:n_inputs], leaves[n_inputs] if has_param else None)
        live = demanded.expand(out.shape)
        g, g_varies = generic(out.shape, torch.where(live, float("nan"), 0.0), seed + 101)
        ip.set(g, g_varies)
        # a VJP is linear in its cotangent: none varying, every gradient is 0
        grads = (torch.autograd.grad(out, leaves, g, allow_unused=True) if out.requires_grad and live.any()
                 else [None] * len(leaves))
    found = []
    for grad, leaf in zip(grads, leaves):
        if grad is None:            # no autograd path: an exact zero
            found.append(Verdict(torch.ones(leaf.shape, dtype=torch.bool), torch.zeros(leaf.shape, dtype=torch.bool)))
            continue
        varies, value = ip.mask(grad), grad.detach()
        fixed = ~varies & (value == 0)
        witnessed = varies & value.isfinite() & (value.abs() > MARGIN * ip.scale)
        found.append(Verdict(fixed, (~varies & value.isfinite() & (value != 0)) | witnessed))
    return found
