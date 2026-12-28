"""Structural facts read off an op's executable definition, not declared per primitive (design:
docs/research/structural_facts.md).

The executor's per-op closure and its autograd backward run on float64 tensors at generic points while a dispatch mode
interprets every ATen call in the domain *fixed / varies* per entry (`_rule`: one table of ATen op classes) and a
function mode stands for autograd (`_Guard`). A queried gradient entry is *zero* (proved, given the table; exact in IEEE
while every value is finite, `assumptions.ZERO_PRODUCTS`), *cancelled* (zero only because a result a cancellation
fixed passes no gradient: the derivative's zero, which autograd may leave as a residue, `EXACT_CANCELLATION`),
*nonzero* (a witness above `MARGIN`) or open.
"""
from __future__ import annotations

import itertools
import math
from dataclasses import dataclass, replace

import torch
from torch.overrides import TorchFunctionMode
from torch.utils._python_dispatch import TorchDispatchMode, _disable_current_modes
from torch.utils._pytree import tree_flatten, tree_map

MARGIN = 1e-8       # a witness's least |value| over the computation's largest magnitude; a cancellation's float64
# residue sits below 1e-15 of it at probe sizes (`test_the_witness_margin_sits_far_above_a_cancellation_residue`)
RESIDUE_TERMS = 1e4     # a cancellation's residue: at most this many unit roundoffs of the largest magnitude
SEEDS = 16          # generic points tried for a witness: a piecewise map (a ReLU's gate) is zero on part of the space

aten = torch.ops.aten
MARKS = ("lost", "cut")     # `_Interpreter`'s marks of fixed entries

# writes an ATen schema does not declare (its alias annotations name every other one)
UNDECLARED_WRITES = {aten.native_batch_norm: ("running_mean", "running_var"),
                     aten.cudnn_batch_norm: ("running_mean", "running_var"),
                     aten.miopen_batch_norm: ("running_mean", "running_var")}
# fresh memory of any value (a growing resize, another storage set): it varies, as a seeded draw does
UNINITIALISED = {aten.empty, aten.empty_like, aten.empty_strided, aten.empty_permuted, aten.new_empty,
                 aten.new_empty_strided, aten.resize_, aten.set_}
# Python-level reads of a tensor's values: a branch on one follows a single point, not the function (values leaving
# through any other channel, e.g. raw memory, are outside the interpreter: an executable definition reads them by
# torch calls only)
ESCAPES = {torch.Tensor.tolist, torch.Tensor.numpy, torch.Tensor.item, torch.Tensor.__bool__, torch.Tensor.__int__,
           torch.Tensor.__float__, torch.Tensor.__index__, torch.Tensor.__array__, torch.equal, torch.allclose,
           torch.is_nonzero, torch.Tensor.equal, torch.Tensor.allclose, torch.Tensor.is_nonzero, torch.Tensor.__repr__,
           torch.Tensor.__format__, torch.Tensor.__reduce_ex__, torch.Tensor.__deepcopy__, torch.Tensor.__dlpack__}


class Refused(Exception):
    """The definition is not one the interpreter reads: a reader then takes every entry as live."""


def _storage(t: torch.Tensor):
    """``t``'s storage; refused for a tensor without one of its own (sparse, nested, a functorch wrapper): no byte to
    mark."""
    try:
        return t.untyped_storage()
    except (NotImplementedError, RuntimeError) as error:
        raise Refused(f"a tensor without a storage: {error}") from None


@dataclass(frozen=True)
class Verdict:
    """Per entry of one queried tensor: ``zero`` (proved), ``cancelled`` (proved by a cancellation), ``nonzero``
    (witnessed); none: open."""
    zero: torch.Tensor
    cancelled: torch.Tensor
    nonzero: torch.Tensor

    @property
    def open(self) -> torch.Tensor:
        return ~(self.zero | self.cancelled | self.nonzero)


def _cells(t: torch.Tensor, cell: int) -> torch.Tensor:
    """The storage cells (``cell`` bytes each, dividing the element size) of each entry of ``t``: (*t.shape, cells)."""
    per, offset = t.element_size() // cell, t.storage_offset()
    if type(t) is torch.Tensor and t.is_contiguous():
        return torch.arange(offset * per, (offset + t.numel()) * per).view(*t.shape, per)
    start = torch.tensor(offset)
    for k, (size, stride) in enumerate(zip(t.shape, t.stride())):  # offset + sum_k i_k stride_k, in elements
        start = start + (torch.arange(size) * stride).view(size, *[1] * (t.dim() - k - 1))
    if per == 1:
        return start.unsqueeze(-1)
    return start.unsqueeze(-1) * per + torch.arange(per)


def _entry(table: dict, t: torch.Tensor, create: bool) -> list | None:
    """``t``'s storage's [cell size, cell flags] in ``table``: cells of its first element size, refined to a smaller one
    when the storage is read as another dtype (a byte pun); None: none and not ``create``."""
    storage, size = _storage(t), t.element_size()
    found = table.get(storage.data_ptr())
    if found is None:
        if not create:
            return None
        found = table[storage.data_ptr()] = [size, torch.zeros(storage.nbytes() // size, dtype=torch.bool)]
    if size % found[0]:                 # a cell must divide every element size the storage is read with
        found[:] = [math.gcd(found[0], size), found[1].repeat_interleave(found[0] // math.gcd(found[0], size))]
    return found


@dataclass(frozen=True)
class _Tie:
    """A tensor's entries tied to entries of a varying index (``base``: its id, ``size`` entries, held in storage
    ``origin``): entry e to index entry ``at[e]``, and exactly 0 while that index entry selects a member m with
    ``zero[at[e], m]`` (None: none). ``storage``: the tied tensor's own."""
    base: int
    at: torch.Tensor
    zero: torch.Tensor | None
    size: int
    storage: int
    origin: int


class _Interpreter(TorchDispatchMode):
    """Carries `varies` per storage cell (an element, or a byte where a storage is read as two dtypes) of every storage
    the definition writes (`_rule`), so views and writes through them stay exact, holding every tensor so no storage
    is reused and no id is reused. Beside it, two marks of fixed entries (`MARKS`): ``lost``, fixed through a
    cancellation (exact in floats: x - x is 0), and ``cut``, fixed through a cut of a lost entry (`_Guard`: the
    derivative's zero, which autograd's backward may leave as a residue). A storage never seen existed before the
    leaves (a buffer, a table the definition closes over) and every value read leaving the dispatcher is refused
    (`_Guard`), so it is a constant: fixed. ``numbers``: per tensor id, its value number and storage; two tensors of
    one number are equal entry by entry. ``ties``: per tensor id, how its entries tie to a varying index (`_tie`).
    ``widened``: the mark `mask` reads as varying (the rules then say which fixed results rest on it)."""

    def __init__(self):
        super().__init__()
        self.storages: dict[int, torch.Tensor] = {}
        self.marks: dict[str, dict[int, torch.Tensor]] = {mark: {} for mark in MARKS}
        self.held: list = []
        self.numbers: dict[int, tuple[int, int]] = {}
        self.ties: dict[int, _Tie] = {}
        self.bases = itertools.count()
        self.fresh = itertools.count(-1, -1)    # computed values' numbers (the leaves' are their indices)
        self.scale = 0.0        # the largest finite magnitude any computed value reached
        self.widened: str | None = None
        self.tracked: set[int] = set()  # the storages of tensors autograd tracks (leaves, results requiring grad)
        self.coarsest = torch.finfo(torch.float64).eps   # the coarsest rounding of a varying computed value

    def _read(self, table: dict, t: torch.Tensor) -> torch.Tensor:
        found = _entry(table, t, False) if t.numel() else None
        if found is None:
            return torch.zeros(t.shape, dtype=torch.bool)
        return found[1][_cells(t, found[0])].any(-1)

    def mask(self, t: torch.Tensor) -> torch.Tensor:
        varies = self._read(self.storages, t)
        return varies | self.marked(self.widened, t) if self.widened else varies

    def marked(self, mark: str, t: torch.Tensor) -> torch.Tensor:
        return self._read(self.marks[mark], t)

    def set(self, t: torch.Tensor, varies: torch.Tensor, **marks: torch.Tensor) -> None:
        if not t.numel():
            return
        for table, value in ((self.storages, varies), *((self.marks[m], marks.get(m)) for m in MARKS)):
            # a mark table holds only storages some mark reached
            found = _entry(table, t, table is self.storages or value is not None and bool(value.any()))
            if found is not None:
                found[1][_cells(t, found[0])] = False if value is None else value.expand(t.shape).unsqueeze(-1)
        self.held += [t, _storage(t)]      # a storage outlives a later set_ of its tensor

    def number(self, t) -> int | None:
        found = self.numbers.get(id(t)) if isinstance(t, torch.Tensor) else None
        return None if found is None else found[0]

    def name(self, t: torch.Tensor, number: int | None = None) -> None:
        """Give ``t`` the value number ``number`` (None: a fresh one)."""
        self.numbers[id(t)] = (next(self.fresh) if number is None else number, _storage(t).data_ptr())
        self.held += [t, _storage(t)]      # a storage outlives a later set_ of its tensor

    def opaque(self, t: torch.Tensor) -> None:
        """``t`` varies everywhere and has its own value number."""
        self.set(t, torch.ones(t.shape, dtype=torch.bool))
        self.name(t)

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        operands = [a for a in tree_flatten((args, kwargs))[0] if isinstance(a, torch.Tensor)]
        varying = any(self.mask(t).any() for t in operands)
        if varying and (func is aten._local_scalar_dense.default or _shaped(self, func, operands)):
            raise Refused(f"{func} reads a varying value")
        before, unrecorded, written = list(args), [], []
        for i, arg in enumerate(func._schema.arguments):    # declared writes: in place, or to an ``out=`` keyword
            if arg.alias_info is None or not arg.alias_info.is_write:
                continue
            value = args[i] if i < len(args) else kwargs.get(arg.name)
            for a in [t for t in tree_flatten(value)[0] if isinstance(t, torch.Tensor)]:
                written.append(a)
                if i == 0 and value is a:      # an in-place op: its rule reads the operand it overwrites
                    before[0] = a.clone()
                    self.set(before[0], self.mask(a), **{m: self.marked(m, a) for m in MARKS})
                ptr = _storage(a).data_ptr()    # every view of the written storage loses its value number
                if ptr in self.tracked and (not torch.is_grad_enabled() or not a.requires_grad):
                    unrecorded.append(a)        # autograd's graph keeps the values this write replaces
                self.numbers = {key: n for key, n in self.numbers.items() if n[1] != ptr}
                self.ties = {key: t for key, t in self.ties.items() if ptr not in (t.storage, t.origin)}
        out = func(*args, **kwargs)
        flat = tree_flatten(out)[0]
        outs = [o for o in flat if isinstance(o, torch.Tensor)]
        if any(t.is_nested for t in outs):
            raise Refused(f"{func} returns a nested tensor: no strided entries to mark")
        written += [a for name in UNDECLARED_WRITES.get(func.overloadpacket, ())
                    if isinstance(a := _arg(func, args, kwargs, name), torch.Tensor)]
        if varying and any(not isinstance(o, torch.Tensor) for o in flat if o is not None):
            raise Refused(f"{func} returns a Python value of a varying tensor")
        seeded = torch.Tag.nondeterministic_seeded in func.tags or func.overloadpacket in UNINITIALISED
        cancels = (func in (aten.sub.Tensor, aten.div.Tensor) and kwargs.get("alpha", 1) == 1
                   and _same(self, *before[:2]))        # x - x = 0 and x / x = 1 for finite nonzero x
        bits = func is aten.view.dtype and args[0].is_floating_point()     # a bitcast reads even fixed zeros' signs
        if seeded or cancels or not (varying or bits):
            masks = _every(out, seeded)
        else:
            masks = _rule(self, func, before, kwargs, out)
        marks = {}
        for mark in MARKS:                      # the fixed entries that vary once the marked operand entries do
            if mark == "lost" and cancels:
                marks[mark] = _every(out, True)
            elif not seeded and any(self.marked(mark, t).any() for t in operands):
                self.widened = mark
                try:
                    wide = _rule(self, func, before, kwargs, out)
                finally:
                    self.widened = None
                marks[mark] = tree_map(lambda w, m: w & ~m if isinstance(w, torch.Tensor) else w, wide, masks)
        flat_masks = tree_flatten(masks)[0]
        flat_marks = {m: tree_flatten(v)[0] for m, v in marks.items()}
        for i, o in enumerate(flat):
            if isinstance(o, torch.Tensor):
                self.set(o, flat_masks[i], **{m: v[i] for m, v in flat_marks.items()})
                finite = o.detach()[o.detach().isfinite()] if o.is_floating_point() else o.new_zeros(0)
                if finite.numel():
                    self.scale = max(self.scale, float(finite.abs().max()))
                if o.is_floating_point() and self.mask(o).any():
                    self.coarsest = max(self.coarsest, torch.finfo(o.dtype).eps)
        for o in outs:     # a fresh value, or an exact copy's
            copy = (func.overloadpacket in COPIES and o.shape == before[0].shape and o.dtype == before[0].dtype)
            self.name(o, self.number(before[0]) if copy else None)
            tie = _tie(self, func, before, kwargs, o) if o is out else _base(self, o)
            if tie is not None:
                self.ties[id(o)] = tie
        for a in written:               # a write the op does not return (running statistics, a foreach list): any value
            if not any(a is o for o in outs):
                self.opaque(a)
        for a in unrecorded:            # a write autograd does not record: the forward's values leave its graph
            self.opaque(a)
        return out


def _shaped(ip: _Interpreter, func, operands: list) -> bool:
    """Whether a varying value sets an output shape: an index or mask operand that varies, or any varying operand of an
    op without one (`nonzero`, `unique`)."""
    if not {torch.Tag.dynamic_output_shape, torch.Tag.data_dependent_output} & set(func.tags):
        return False
    indices = [t for t in operands if not t.is_floating_point()]
    return any(ip.mask(t).any() for t in indices or operands)


class _Guard(TorchFunctionMode):
    """The autograd layer. Refuses a Python read of a varying value (`ESCAPES`): those leave the dispatcher, so
    `_Interpreter` never sees them. Gives a result with no autograd path back to an operand that requires grad its own
    value number, and makes a custom `autograd.Function`'s output opaque when it is read (`custom`). With ``cut``, a
    result's fixed entries pass no gradient back: constant on the region, they have zero derivative in every varying
    leaf entry (`gradients` reads the varying entries' gradients from that pass only); one fixed through a cancellation
    passes a cut-marked zero."""

    def __init__(self, ip: _Interpreter, cut: bool):
        super().__init__()
        self.ip, self.cut = ip, cut
        self.seen: set[int] = set()

    def __torch_function__(self, func, types, args=(), kwargs=None):
        operands = [a for a in tree_flatten((args, kwargs or {}))[0] if isinstance(a, torch.Tensor)]
        for a in operands:
            self.custom(a)
        if func in ESCAPES:
            with _disable_current_modes():      # the bookkeeping is not part of the definition
                if any(self.ip.mask(a).any() for a in operands):
                    raise Refused(f"{getattr(func, '__name__', func)} reads a varying value")
        if func in DERIVATIVES and not kwargs and torch.is_grad_enabled() and args[0].requires_grad and args[0].dim():
            out = DERIVATIVES[func].apply(*args)
        else:
            out = func(*args, **(kwargs or {}))
        with _disable_current_modes():
            self.unrecorded(func, args)
            self.after(out, operands)
        return out

    def unrecorded(self, func, args) -> None:
        """A write autograd does not record (in place with grad off, a ``.data`` assignment) or a hook on a gradient:
        autograd's graph no longer follows the tensor's values, so it is opaque."""
        target = args[0] if args and isinstance(args[0], torch.Tensor) else None
        if target is None or not target.requires_grad:
            return
        # the data setter arrives as a method-wrapper: equal to it, not it
        if (func == torch.Tensor.data.__set__ or func is torch.Tensor.register_hook
                or _writes(func) and not torch.is_grad_enabled()):
            self.ip.opaque(target)

    def after(self, out, operands: list) -> None:
        tracked = any(a.requires_grad for a in operands)
        for o in tree_flatten(out)[0]:
            if not isinstance(o, torch.Tensor):
                continue
            if tracked and o.grad_fn is None and not any(o is a for a in operands):
                self.ip.name(o)         # autograd has no path back to the operands (a view under no_grad included)
            if o.requires_grad:
                self.ip.tracked.add(_storage(o).data_ptr())
            if self.cut and o.requires_grad and o.grad_fn is not None:
                keep = self.ip.mask(o)
                if not keep.all():
                    factor = keep.to(o.dtype)
                    self.ip.set(factor, torch.zeros(o.shape, dtype=torch.bool), cut=self.ip.marked("lost", o) & ~keep)
                    o.register_hook(lambda g, factor=factor: g * factor)

    def custom(self, t: torch.Tensor) -> None:
        """A custom `autograd.Function`'s output varies everywhere: its backward need not be its derivative."""
        if (id(t) not in self.seen and isinstance(t.grad_fn, torch.autograd.function.BackwardCFunction)
                and type(t.grad_fn) not in SUPPLIED):
            self.seen.add(id(t))
            with _disable_current_modes():
                self.ip.opaque(t)


def _writes(func) -> bool:
    """Whether ``func`` writes its first operand in place."""
    if isinstance(func, torch._ops.OpOverload):
        first = func._schema.arguments[:1]
        return bool(first) and first[0].alias_info is not None and first[0].alias_info.is_write
    name = getattr(func, "__name__", "")
    return name.endswith("_") and not name.startswith("_") or name in INPLACE_OPERATORS


INPLACE_OPERATORS = {f"__i{op}__" for op in ("add", "sub", "mul", "truediv", "floordiv", "mod", "pow", "matmul", "and",
                                             "or", "xor", "lshift", "rshift")}


class _Cumprod(torch.autograd.Function):
    """cumprod with its derivative written without division: d out_j / d x_i = E_i R_ij for j >= i, E the exclusive
    prefix product and R_ij the product over (i, j]. ATen's backward branches on the input's zeros (a value read the
    domain does not follow); this one's zeros follow the forward rule's (past a fixed zero, E is fixed at 0)."""

    @staticmethod
    def forward(ctx, x, dim):
        ctx.save_for_backward(x)
        ctx.dim = dim
        return x.cumprod(dim)

    @staticmethod
    def backward(ctx, g):
        x, = ctx.saved_tensors
        x, g = x.movedim(ctx.dim, -1), g.movedim(ctx.dim, -1)
        n = x.shape[-1]
        exclusive = torch.cat([torch.ones_like(x[..., :1]), x[..., :-1]], -1).cumprod(-1)
        at = torch.arange(n)
        between = torch.where(at > at[:, None], x.unsqueeze(-2), 1.0).cumprod(-1)     # [..., i, j]: over (i, j]
        reached = (at >= at[:, None]).to(x.dtype)
        return (exclusive * (g.unsqueeze(-2) * between * reached).sum(-1)).movedim(-1, ctx.dim), None


# derivatives the interpreter supplies where ATen's backward is a composite that branches on values (same derivative)
DERIVATIVES = {torch.cumprod: _Cumprod, torch.Tensor.cumprod: _Cumprod}
SUPPLIED = {f._backward_cls for f in DERIVATIVES.values()}


def _same(ip: _Interpreter, a, b) -> bool:
    """Whether ``a`` and ``b`` are tensors of one value number."""
    if not (isinstance(a, torch.Tensor) and isinstance(b, torch.Tensor) and a.shape == b.shape):
        return False
    number = ip.number(a)
    return number is not None and number == ip.number(b)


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
             aten.select_backward, aten.tril, aten.triu, aten.unfold, aten.split,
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
COPIES = {aten.clone, aten.alias, aten._to_copy, aten.view, aten._unsafe_view, aten.reshape, aten.expand,
          aten.sum, aten.mean}
# each output a sum of products of one entry per floating operand it reads
MULTILINEAR = {aten.mul, aten.mm, aten.bmm, aten.matmul, aten.dot, aten.mv, aten.convolution_backward}
# per op whose integer index may vary: (the index argument, the number of values an index entry can take)
INDEXED = {aten.gather: (2, lambda a: a[0].shape[a[1]]), aten.scatter_add: (2, lambda a: a[0].shape[a[1]]),
           aten.index_select: (2, lambda a: a[0].shape[a[1]]),
           aten.embedding: (1, lambda a: a[0].shape[0]), aten.embedding_dense_backward: (1, lambda a: a[2])}
REDUCTIONS = {aten.max, aten.min, aten.amax, aten.amin, aten.logsumexp, aten.prod, aten.var, aten.std, aten.norm,
              aten.linalg_vector_norm}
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
    if func is aten.view.dtype and args[0].is_floating_point():
        # read as bits, a fixed zero varies: its sign follows the operands that made it (x * 0 is -0.0 or 0.0)
        source = args[0]
        ip.set(source, ip.mask(source) | (source == 0), **{m: ip.marked(m, source) for m in MARKS})
        return ip.mask(out)
    if packet in TRANSPORT:
        if any(isinstance(a, torch.Tensor) and not a.is_floating_point() and ip.mask(a).any()
               for a in tree_flatten((args, kwargs))[0]):
            return _moved(ip, func, packet, args, kwargs, out)
        lifted = tree_map(lambda a: _indicator(ip, a), list(args))
        if packet is aten.constant_pad_nd and len(lifted) > 2:
            lifted[2] = 0.0             # the padding is a constant
        # on 0/1 indicators every coefficient must be positive: a scale (index_add's alpha) keeps or drops a source
        return _set(func(*lifted, **{k: 1 if k == "alpha" else _indicator(ip, v) for k, v in kwargs.items()}))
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
    if packet in (aten.where, aten.masked_fill):    # a fixed condition selects; a varying one, between equal constants
        cond, a, b = (args[0], args[1], args[2]) if packet is aten.where else (args[1], args[2], args[0])

        def pick(v):
            return ip.mask(v) if isinstance(v, torch.Tensor) else torch.zeros((), dtype=torch.bool)
        equal = ~pick(a) & ~pick(b) & (torch.as_tensor(a) == torch.as_tensor(b))
        return (torch.where(cond, pick(a), pick(b)) | (ip.mask(cond) & ~equal)).expand(out.shape)
    if packet is aten._softmax:
        return _softmax(ip, args[0], args[1])
    if packet is aten._softmax_backward_data:
        return _softmax_backward(ip, args[0], args[1], args[2])
    named = packet in POINTWISE_VJPS or (torch.Tag.pointwise in func.tags
                                         and func.__name__.split(".")[0].endswith("_backward")
                                         and func._schema.arguments[0].name == "grad_output")
    # doubling is exact in floats: a map linear in grad_output doubles its output exactly (the name is no proof)
    if named and torch.equal(func(2 * args[0], *args[1:], **kwargs), 2 * out):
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


# each output entry one operand entry, rearranged (the tie's ``at`` rearranged alike) or kept in place
REARRANGED = {aten.view, aten._unsafe_view, aten.reshape, aten.permute, aten.transpose, aten.t, aten.expand,
              aten.squeeze, aten.unsqueeze, aten.slice, aten.select}
KEPT = {aten.clone, aten.alias, aten.detach, aten._to_copy}


def _tie(ip: _Interpreter, func, args, kwargs, out: torch.Tensor) -> _Tie | None:
    """``out``'s tie to a varying index. A gather by a tied index ties each entry to its index entry, exactly 0 where it
    selects a member fixed at 0; a rearrangement keeps the tie; a product keeps a factor's (a finite factor times 0),
    a quotient its numerator's, a sum one constant along the summed dims. A varying index is its own base (`_base`)."""
    packet = func.overloadpacket
    ties = [ip.ties.get(id(a)) if isinstance(a, torch.Tensor) else None for a in args]
    first, ptr = ties[0] if ties else None, _storage(out).data_ptr()
    if first is not None and packet in REARRANGED:
        # a view indexes row-major whatever the strides: the contiguous ``at`` takes it as the operand did
        return replace(first, at=func(first.at.contiguous(), *args[1:], **kwargs), storage=ptr)
    if first is not None and packet in KEPT and out.shape == args[0].shape:
        return replace(first, storage=ptr)
    if packet in (aten.mul, aten.div):
        found = [t for t in ties[:1 if packet is aten.div else 2] if t is not None and t.zero is not None]
        if found:
            tie, zero = found[0], found[0].zero
            for other in found[1:]:
                if other.base == tie.base and torch.equal(other.at.expand(out.shape), tie.at.expand(out.shape)):
                    zero = zero | other.zero
            return replace(tie, at=tie.at.expand(out.shape), zero=zero, storage=ptr)
    if first is not None and first.zero is not None and packet is aten.sum:
        dims = _arg(func, args, kwargs, "dim")
        dims = tuple(range(first.at.dim())) if not dims else (dims,) if isinstance(dims, int) else tuple(dims)
        if (first.at.amin(dims, keepdim=True) == first.at.amax(dims, keepdim=True)).all():
            return replace(first, at=first.at.amax(dims, keepdim=bool(_arg(func, args, kwargs, "keepdim"))),
                           storage=ptr)
    if packet is aten.gather and ties[2] is not None and ip.mask(args[2]).any():
        src, dim, index, tie = args[0], args[1], args[2], ties[2]
        fixed = (~_nonzero(ip, src)).to(torch.uint8)
        zero = torch.stack([torch.ones(tie.size, dtype=torch.uint8).scatter_reduce(
            0, tie.at.flatten(), fixed.gather(dim, torch.full_like(index, m)).flatten(), "amin")
            for m in range(src.shape[dim])], -1).bool()
        return replace(tie, zero=zero, storage=ptr)
    return _base(ip, out)


def _base(ip: _Interpreter, out) -> _Tie | None:
    """A varying integer tensor (an index a selection made) ties each entry to itself."""
    index = isinstance(out, torch.Tensor) and not out.is_floating_point() and out.dtype != torch.bool
    if not index or not ip.mask(out).any():
        return None
    ptr = _storage(out).data_ptr()
    return _Tie(next(ip.bases), torch.arange(out.numel()).view(out.shape), None, out.numel(), ptr, ptr)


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
    # a scatter of entries tied to its own index: an entry sends nothing to a member it is exactly 0 at
    tie, by = (ip.ties.get(id(args[3])), ip.ties.get(id(args[at]))) if packet is aten.scatter_add else (None, None)
    tied = (tie is not None and tie.zero is not None and by is not None and tie.base == by.base
            and tie.at.shape == by.at.shape and torch.equal(tie.at, by.at))
    for v in range(values(args)):
        lifted[at] = torch.where(ip.mask(args[at]), v, args[at])
        if tied:
            lifted[3] = (_nonzero(ip, args[3]) & ~tie.zero[tie.at, lifted[at]]).to(torch.float64)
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
    for v in range(target.shape[dim] if target.dim() else 1):        # a 0-d target: one entry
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
    one_hot = (~p_varies.any(dim, keepdim=True) & ((p != 0).sum(dim, keepdim=True) == 1)
               & (p.sum(dim, keepdim=True) == 1))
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


def gradients(run, inputs: list, param, demanded: torch.Tensor, same=lambda i, j: False, seeds: int = SEEDS
              ) -> tuple[list[Verdict], Verdict | None]:
    """The VJP of ``run`` (inputs, parameter -> output) at generic points: per input and for the parameter, which
    gradient entries are zero, cancelled and nonzero. ``inputs``: per input (shape, structural constants: float64, NaN
    where it varies; None: varies everywhere); ``param``: (shape, constants) or None; ``demanded``: the output entries
    whose gradient is read (the cotangent varies there and is fixed at 0 elsewhere); ``same(i, j)``: inputs i and j are
    one executed tensor (equal leaves, one value number). A varying leaf entry's gradient is read from a pass where
    fixed results pass none back (`_Guard`); a fixed entry's, and every one where two leaves are equal (a result
    constant on that thinner region may still move with one leaf alone), from a plain one. A zero the first pass
    claims that the plain one (autograd as executed) witnesses nonzero refuses the definition. A zero holds on the
    whole region, so one point proves it; ``seeds``: the points tried for witnesses."""
    specs = [*inputs, *([param] if param is not None else [])]
    numbers = [next(j for j in range(i + 1) if j == i or same(j, i)) for i in range(len(inputs))]
    varies = [generic(shape, fixed, 0)[1] for shape, fixed in specs]
    found = None
    related = len(set(numbers)) < len(numbers)
    for seed in range(seeds):
        point = _vjp(run, specs, numbers, param is not None, demanded, 1000 * seed, not related)
        claimed = any((v & (a.zero | a.cancelled)).any() for v, a in zip(varies, point))
        if not related and (claimed or not all(v.all() for v in varies)):
            plain = _vjp(run, specs, numbers, param is not None, demanded, 1000 * seed, False)
            if any((v & (a.zero | a.cancelled) & b.nonzero).any() for v, a, b in zip(varies, point, plain)):
                raise Refused("autograd's executed backward is not the derivative of the forward's values (a "
                              "gradient hook added after the fact?)")
            point = [Verdict(*(torch.where(v, x, y) for x, y in zip(_fields(a), _fields(b))))
                     for v, a, b in zip(varies, point, plain)]
        found = point if found is None else [Verdict(*(x | y for x, y in zip(_fields(a), _fields(b))))
                                             for a, b in zip(found, point)]
        if not any(v.open.any() for v in found):
            break
    if any(((v.zero | v.cancelled) & v.nonzero).any() | (v.zero & v.cancelled).any() for v in found):
        raise AssertionError("structural: an entry given two verdicts (an unsound table rule)")
    return found[:len(inputs)], found[len(inputs)] if param is not None else None


def reads(run, inputs: list, param_shape: tuple | None, entries: list) -> torch.Tensor:
    """The output entries the forward of ``run`` varies with, given which entries of each operand vary (``entries``:
    per operand, the inputs, ``inputs`` as for `gradients`, then the parameter; None: none), the rest held at a generic
    point: a read, whatever the backward does. No `_Guard`: it would make a custom `autograd.Function`'s output vary
    everywhere."""
    ip = _Interpreter()
    operands = [*inputs, *([] if param_shape is None else [(param_shape, None)])]
    leaves = [generic(shape, fixed, k)[0] for k, (shape, fixed) in enumerate(operands)]
    for leaf, varies in zip(leaves, entries):
        ip.set(leaf, torch.zeros(leaf.shape, dtype=torch.bool) if varies is None else varies)
    with torch.no_grad(), ip:
        y = run(leaves[:len(inputs)], None if param_shape is None else leaves[-1])
    return ip.mask(y)


def _fields(v: Verdict) -> tuple:
    return v.zero, v.cancelled, v.nonzero


def _vjp(run, specs: list, numbers: list[int], has_param: bool, demanded: torch.Tensor, seed: int,
         cut: bool) -> list[Verdict]:
    ip = _Interpreter()
    leaves = []
    for k, (shape, fixed) in enumerate(specs):
        value, varies = generic(shape, fixed, seed + (numbers[k] if k < len(numbers) else k))
        leaves.append(value.requires_grad_())
        ip.set(leaves[-1], varies)
        ip.name(leaves[-1], numbers[k] if k < len(numbers) else None)
        ip.tracked.add(_storage(leaves[-1]).data_ptr())
    n_inputs = len(numbers)
    guard = _Guard(ip, cut)
    with guard, ip:
        out = run(leaves[:n_inputs], leaves[n_inputs] if has_param else None)
        guard.custom(out)
        if out.is_complex():
            raise Refused("a complex output: its cotangent is not a real generic point")
        live = demanded.expand(out.shape)
        g, g_varies = generic(out.shape, torch.where(live, float("nan"), 0.0), seed + 101)
        ip.set(g, g_varies)
        # a VJP is linear in its cotangent: none varying, every gradient is 0
        try:
            grads = (torch.autograd.grad(out, leaves, g, allow_unused=True) if out.requires_grad and live.any()
                     else [None] * len(leaves))
        except RuntimeError as error:       # autograd itself takes no gradient here (a reentrant checkpoint)
            raise Refused(f"autograd refuses the gradient: {error}") from None
    found = []
    for grad, leaf in zip(grads, leaves):
        none = torch.zeros(leaf.shape, dtype=torch.bool)
        if grad is None:            # no autograd path: an exact zero
            found.append(Verdict(~none, none, none))
            continue
        varies, cut, value = ip.mask(grad), ip.marked("cut", grad), grad.detach()
        fixed = ~varies & (value == 0)
        # a witness clears the rounding of the coarsest dtype the computation reached
        floor = max(MARGIN, RESIDUE_TERMS * ip.coarsest) * ip.scale
        witnessed = varies & value.isfinite() & (value.abs() > floor)
        found.append(Verdict(fixed & ~cut, fixed & cut, (~varies & value.isfinite() & (value != 0)) | witnessed))
    return found
