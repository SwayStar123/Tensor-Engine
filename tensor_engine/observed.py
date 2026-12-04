"""The values a module's own eager forward gives nodes of its FX trace, each taken once at a call the trace keeps as a
node (a leaf module's, by hooks; an engine function's, patched where autowrap patches it): the call making it, else its
first consumer.

One rule: a node is read only if every path from the value taken to an operand the forward computes on is known by
construction. Each step is the very object passed on, or an op call of the table, logged per call with the call that
made each tensor: an exact copy or view (`COPIES`, `VIEWS`, an aten op's schema alias), one declared cast, or a read at
a known dtype (`OWN`, `PROMOTED`, pointwise ops, `INTO`). Anything else leaves it unread: an op outside the table, a
kernel rounding inside (TF32, BF16: `_reduced`), a tensor with no storage of its own, a value written in place or read
two ways, a cast chain changing it more than once (`_effect`), a hook delivering anything but its caller's object or a
chain of whole views and copies made of it (`_made_of`), or the forward's calls at a site its value passes through
differing from the trace's (in order, with arguments, layouts and producing calls); and every value, where modules run
on another thread or memory is handed out of dispatch or replaced (`ESCAPES`). Assumed, not seen: the forward's ops
run on the observing thread with dispatch modes enabled; with torch functions disabled its escapes and call sites are
not seen; storages move only through `torch.UntypedStorage`'s methods; and no memory handed out before it or through
``to_dlpack``, a raw pointer or a kernel called on one, is written during it."""
from __future__ import annotations

import functools
import math
import os
import re
import sys
import threading
import types
import weakref
from collections import Counter
from collections.abc import Collection, Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass, field
from numbers import Number

import torch
from torch import fx
from torch._prims_common import ELEMENTWISE_TYPE_PROMOTION_KIND, elementwise_dtypes
from torch.utils import _pytree as pytree
from torch.overrides import TorchFunctionMode
from torch.utils._python_dispatch import TorchDispatchMode, is_traceable_wrapper_subclass
from torch.utils.weak import WeakTensorKeyDictionary

from .frontend import _leaf_functions, _state_restored

# frames of no user call site: torch's own, the tracer's and the observer's
_SKIPPED = (os.path.dirname(torch.__file__) + os.sep, os.path.join(os.path.dirname(__file__), "frontend.py"), __file__)
_FRAME = re.compile(r'File "(.+)", line (\d+)')


def _scope(node: fx.Node) -> str:
    """The path of the module whose forward made ``node``'s call ('': the root's)."""
    stack = node.meta.get("nn_module_stack")
    return next(reversed(stack.values()))[0] if stack else ""


def _key(node: fx.Node, functions: Collection) -> tuple | None:
    """What tells ``node``'s call in an eager forward (a leaf module's path; an engine function of ``functions`` and
    the path calling it), None for a call no observer sees."""
    if node.op == "call_module":
        return "module", node.target
    if node.op == "call_function" and node.target in functions:
        return "function", _scope(node), node.target
    return None


def _traced_site(node: fx.Node) -> tuple | None:
    """The (file, line) of the innermost user frame making ``node``'s call, from its recorded stack trace."""
    frames = [(path, int(line)) for path, line in _FRAME.findall(node.meta.get("stack_trace") or "")
              if not path.startswith(_SKIPPED)]
    return frames[-1] if frames else None


def _calling_site() -> tuple | None:
    """The (file, line) of the innermost user frame of the running call."""
    frame = sys._getframe(1)
    while frame is not None and frame.f_code.co_filename.startswith(_SKIPPED):
        frame = frame.f_back
    return None if frame is None else (frame.f_code.co_filename, frame.f_lineno)


def _bound(module: torch.nn.Module) -> list[tuple[dict, str, types.FunctionType]]:
    """Each (namespace, name, function) binding an engine leaf function (`frontend._leaf_functions`) in the globals of
    a forward of ``module``'s modules: where the trace's autowrap patches it, so where an observer can."""
    leaves = _leaf_functions()
    namespaces = {id(g): g for m in module.modules() if (g := getattr(type(m).forward, "__globals__", None)) is not None}
    return [(g, name, fn) for g in namespaces.values() for name, fn in list(g.items())
            if isinstance(fn, types.FunctionType) and fn in leaves]


@dataclass(frozen=True)
class Observation:
    """Where an eager forward of ``module`` gives each node read its value: ``points`` maps (key, order) to the nodes
    taken there and their slots (an argument's index; None: the output), ``sites`` each point's call site, ``counts``
    each key's calls in the trace, ``unread`` why a node read has no point."""
    module: torch.nn.Module
    points: Mapping[tuple, list]
    sites: Mapping[tuple, tuple]
    counts: Mapping[tuple, int]
    unread: Mapping[str, str]
    made: Mapping[tuple, list]          # call site -> the trace's calls there, in order (`_Calls`)
    passes: Mapping[str, set]           # node -> the call sites its value passes through
    executors: Collection[str]          # modules whose forward runs other code than the trace's


ESCAPES = {torch.Tensor.numpy: "numpy", torch.Tensor.__array__: "__array__", torch.Tensor.__dlpack__: "__dlpack__",
           torch.Tensor.__cuda_array_interface__.__get__: "__cuda_array_interface__",
           torch.Tensor.data.__set__: ".data ="}
"""Torch functions handing a tensor's memory to code outside dispatch, or giving it other memory: their names."""


class _Calls(TorchFunctionMode):
    """Within it, each torch function or method the code calls outside an observed call or another's hook
    (``inside``: how many are running), by its node of the trace being run (``node``), else its call site, in order:
    the function and its arguments flattened (sequences, mappings, slices opened), each tensor as its shape, strides
    and the call made it (a logged call by key and index, an observed call by its point, `mark`; None: neither); and,
    anywhere, the `ESCAPES` called (``escaped``) and the threads module hooks ran on (``threads``)."""

    def __init__(self) -> None:
        super().__init__()
        self.made: dict[object, list] = {}
        self.inside = 0
        self.node: str | None = None
        self.by = WeakTensorKeyDictionary()
        self.escaped: set[str] = set()
        self.threads = {threading.get_ident()}

    def leaves(self, value) -> list:
        if isinstance(value, (list, tuple)):
            return [leaf for item in value for leaf in self.leaves(item)]
        if isinstance(value, dict):
            return [leaf for key in sorted(value, key=str) for leaf in (key, *self.leaves(value[key]))]
        if isinstance(value, slice):
            return self.leaves((value.start, value.stop, value.step))
        if isinstance(value, torch.Tensor):
            layout = tuple(value.stride()) if value.layout == torch.strided else str(value.layout)
            return [("tensor", tuple(value.shape), layout, self.by.get(value))]
        return [value]

    def __torch_function__(self, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        if func in ESCAPES:
            self.escaped.add(ESCAPES[func])
        leaves = None if self.inside else self.leaves((args, kwargs))    # as passed: an in-place call relays them
        out = func(*args, **kwargs)
        if leaves is not None:
            calls = self.made.setdefault(key := self.node or _calling_site(), [])
            calls.append((func, leaves))
            for r in pytree.tree_leaves(out):
                if isinstance(r, torch.Tensor):
                    self.by[r] = (key, len(calls) - 1)
        return out

    def mark(self, out, point) -> None:
        """``out`` as made by the observed call at ``point``."""
        for r in pytree.tree_leaves(out):
            if isinstance(r, torch.Tensor):
                self.by[r] = ("call", point)


def _at_sites(made: dict, site_of) -> dict[tuple, list]:
    """``made`` (`_Calls.made`) per call site (``site_of`` a key's; keys of one site in their order), each tensor by
    the call made it: an observed call's point, a logged call's site and index there (None: neither)."""
    offsets, found = {}, {}
    for key, calls in made.items():
        offsets[key] = (site := site_of(key), len(found.setdefault(site, [])))
        found[site] += calls

    def producer(by):
        if by is None or by[0] == "call":
            return by
        site, start = offsets.get(by[0], (None, 0))
        return None if site is None else (site, start + by[1])

    def lineage(leaf):
        is_tensor = isinstance(leaf, tuple) and len(leaf) == 4 and leaf[0] == "tensor"
        return (*leaf[:3], producer(leaf[3])) if is_tensor else leaf
    return {site: [(func, [lineage(leaf) for leaf in leaves]) for func, leaves in calls]
            for site, calls in found.items()}


def _traced_calls(module: torch.nn.Module, raw: fx.GraphModule, inputs: tuple, points: Mapping[str, tuple]
                  ) -> dict[str, list]:
    """Each node's torch calls when ``raw`` runs on ``inputs`` (`_Calls.made`; ``module``'s state kept), a node of
    ``points`` (an observed call's) making its value."""
    calls = _Calls()

    class Run(fx.Interpreter):
        def run_node(self, node):
            calls.node = node.name
            out = super().run_node(node)
            if node.name in points:
                calls.mark(out, points[node.name])
            return out
    with torch.no_grad(), _state_restored(module), calls:
        Run(raw).run(*inputs)
    return calls.made


def observation(module: torch.nn.Module, raw: fx.GraphModule, nodes: Collection[str], inputs: tuple,
                executors: Collection[str] = ()) -> Observation:
    """The `Observation` of ``nodes`` on ``module``'s eager forward by ``raw`` (``module``'s trace on the forward's own
    ``inputs`` before the canonical rewrites, with stack traces; a node they keep keeps its value,
    `frontend.canonical_graph`): each taken at the call making it, else at its first consumer taking it positionally,
    with the call sites its value passes through, where the forward's torch calls must be the trace's, arguments
    included (`_traced_calls`); inside ``executors`` (modules whose forward runs other code than the trace's, checked
    to compute the traced function: a sparse executor of a dense path) only their calls count."""
    functions = {fn for _, _, fn in _bound(module)}
    order, counts, sites = {}, Counter(), {}
    for node in raw.graph.nodes:
        if (key := _key(node, functions)) is not None:
            order[node.name] = (key, counts[key])
            sites[key, counts[key]] = _traced_site(node)
            counts[key] += 1
    repeated = {key for key in counts if len({sites[key, k] for k in range(counts[key])}) < counts[key]}
    traced, through = _traced_calls(module, raw, inputs, order), {}
    for node in raw.graph.nodes:
        if node.name in traced and node.name not in order and not _within(node, executors):
            through[node.name] = _traced_site(node)
    made = _at_sites({name: traced[name] for name in through}, through.get)
    found = {n.name: n for n in raw.graph.nodes}
    points, unread, passes = {}, {}, {}

    def refuse(name: str, why: str) -> None:
        unread[name] = f"{name}: {why}"
    for name in sorted(nodes):
        node = found.get(name)
        if node is None:
            refuse(name, "the trace's rewrites made it, so no call of the forward gives it")
            continue
        users = ((order[user.name], user.args.index(node)) for user in node.users
                 if user.name in order and node in user.args)
        taken = (order[node.name], None) if node.name in order else next(users, None)
        calls = {through[a] for a in _ancestry(node) if a in through}
        if taken is None:
            refuse(name, "no call the trace keeps as a node (a leaf module's or an engine function's) makes it or takes "
                         "it as a positional argument, so no observer sees its value")
        elif (point := taken[0])[0] in repeated or sites[point] is None:
            refuse(name, f"the trace's calls of {_named(point[0])} share a call site or record none, so which eager "
                         "call is the traced one is not told")
        elif None in calls:
            refuse(name, "a torch call its value passes through records no call site, so the forward's is not told")
        else:
            points.setdefault(point, []).append((name, taken[1]))
            passes[name] = calls
    return Observation(module, points, sites, dict(counts), unread, made, passes, frozenset(executors))


def _within(node: fx.Node, modules: Collection[str]) -> bool:
    """Whether ``node``'s call is made inside one of ``modules``' forwards."""
    stack = node.meta.get("nn_module_stack") or {}
    return any(path in modules for path, _ in stack.values())


def _ancestry(node: fx.Node) -> list[str]:
    """``node`` and every node its value is computed from."""
    seen, stack = {node.name}, [node]
    while stack:
        for source in stack.pop().all_input_nodes:
            if source.name not in seen:
                seen.add(source.name)
                stack.append(source)
    return sorted(seen)


def _named(key: tuple) -> str:
    return key[1] if key[0] == "module" else f"{key[2].__name__} in {key[1] or 'the root'}"


@functools.cache
def _specials(dtype: torch.dtype) -> tuple[bool, ...]:
    """Which of inf, -inf and -0 floating ``dtype`` holds."""
    values = torch.tensor([math.inf, -math.inf, -0.0])
    back = values.to(dtype).float()
    return tuple(((back == values) & (back.signbit() == values.signbit())).tolist())


def _narrower(source: torch.dtype, target: torch.dtype) -> bool:
    """Whether a cast from floating ``source`` to floating ``target`` rounds, overflows, underflows or drops a special
    value (a widening cast is exact)."""
    if not (source.is_floating_point and target.is_floating_point):
        return False
    wide, narrow = torch.finfo(source), torch.finfo(target)
    return (narrow.eps > wide.eps or narrow.max < wide.max
            or narrow.smallest_normal * narrow.eps > wide.smallest_normal * wide.eps    # the least subnormal
            or any(a and not b for a, b in zip(_specials(source), _specials(target))))


WRITTEN = "written in place"
LOSSY = "changed past one floating rounding"    # a cast losing values otherwise (to an integer, say), or two


def _rounding(source: torch.dtype, target: torch.dtype):
    """How a cast from ``source`` to ``target`` changes values: None, exactly kept; ``target``, a floating rounding
    (`_narrower`); `LOSSY`, any other change."""
    if source == target or source == torch.bool:
        return None
    if target.is_complex:
        found = _rounding(source.to_real(), target.to_real())
        return None if found is None else LOSSY
    if source.is_complex or target == torch.bool:
        return LOSSY
    if source.is_floating_point:
        return (target if _narrower(source, target) else None) if target.is_floating_point else LOSSY
    span = torch.iinfo(source)
    if target.is_floating_point:
        steps = torch.finfo(target)
        fits = max(-span.min, span.max) <= min(2 / steps.eps, steps.max)    # integers exact up to 2^precision
    else:
        fits = torch.iinfo(target).min <= span.min and span.max <= torch.iinfo(target).max
    return None if fits else LOSSY


def _view(x: torch.Tensor) -> tuple:
    """Which of its storage's elements ``x`` is, in which order, negated or conjugated."""
    return x.storage_offset(), tuple(x.shape), tuple(x.stride()), x.is_neg(), x.is_conj()


def _storage(x: torch.Tensor) -> tuple | None:
    """(device, storage address) of ``x``; None: a wrapper subclass (DTensor's kind), with no storage of its own."""
    return None if is_traceable_wrapper_subclass(x) else (x.device, x.untyped_storage().data_ptr())


_aten = torch.ops.aten
COPIES = {_aten._to_copy.default: "self", _aten.clone.default: "self", _aten.copy.default: "src",
          _aten.copy_.default: "src", _aten.lift_fresh_copy.default: "self"}
"""Ops whose one result is an operand's values element for element, cast to the result's dtype: that operand's name."""
VIEWS = {_aten._unsafe_view.default, _aten.unsafe_split.Tensor,
         _aten.unsafe_split_with_sizes.default}    # views of ``self`` their schema does not declare
WHOLE = {_aten.alias.default, _aten.detach.default, _aten.lift_fresh.default, _aten.view.default}
"""Views that are all of their operand, as it is, where they keep its shape (``view_as``'s; an autograd function's of
an input it returns, as FSDP's)."""
CHANGED = {_aten._neg_view.default, _aten._conj.default, _aten.view.dtype}
"""Views whose elements are not their operand's values: negated, conjugated, or its bits read as another dtype (as
complex pairs of its own real dtype excepted, a view as ``view_as_complex``'s)."""
OWN = {_aten.mm.default, _aten.bmm.default, _aten.addmm.default, _aten.baddbmm.default, _aten.mv.default,
       _aten.addmv.default, _aten.dot.default, _aten.convolution.default, _aten._softmax.default,
       _aten._log_softmax.default, _aten.native_layer_norm.default, _aten.native_group_norm.default,
       _aten._fused_rms_norm.default, _aten._scaled_dot_product_flash_attention.default,
       _aten._scaled_dot_product_flash_attention_for_cpu.default, _aten.sum.default, _aten.sum.dim_IntList,
       _aten.mean.default, _aten.mean.dim, _aten.prod.default, _aten.prod.dim_int, _aten.amax.default,
       _aten.amin.default, _aten.max.default, _aten.max.dim, _aten.min.default, _aten.min.dim, _aten.argmax.default,
       _aten.argmin.default, _aten.var.correction, _aten.var_mean.correction, _aten.std.correction,
       _aten.linalg_vector_norm.default, _aten.cumsum.default, _aten.cumprod.default, _aten.topk.default,
       _aten.sort.default, _aten.sort.stable, _aten.any.default, _aten.any.dim, _aten.all.default, _aten.all.dim,
       _aten.nonzero.default, _aten.gather.default, _aten.index_select.default, _aten.index.Tensor,
       _aten.embedding.default, _aten.scatter.value, _aten._local_scalar_dense.default, _aten.native_batch_norm.default,
       _aten._native_batch_norm_legit.default, _aten._native_batch_norm_legit.no_stats,
       _aten._native_batch_norm_legit_no_training.default, _aten.nll_loss_forward.default,
       _aten.constant_pad_nd.default, _aten.flip.default, _aten.roll.default, _aten.repeat.default, _aten.tril.default,
       _aten.triu.default, _aten.native_dropout.default, _aten.polar.default, _aten.complex.default}
"""Ops reading each operand at its own dtype, or at the one their ``dtype`` argument declares."""
PROMOTED = {_aten.cat.default, _aten.stack.default}
"""Ops reading their operands at their promoted dtype, as pointwise ops (`torch.Tag.pointwise`) do."""
INTO = {_aten.index_put.default: "values", _aten.index_put_.default: "values", _aten.scatter.src: "src",
        _aten.scatter_.src: "src", _aten.scatter_add.default: "src", _aten.scatter_add_.default: "src",
        _aten.index_copy.default: "source", _aten.index_copy_.default: "source", _aten.index_add.default: "source",
        _aten.index_add_.default: "source", _aten.masked_scatter.default: "source",
        _aten.masked_scatter_.default: "source", _aten.slice_scatter.default: "src",
        _aten.select_scatter.default: "src", _aten.diagonal_scatter.default: "src", _aten.masked_fill.Tensor: "value"}
"""Ops casting one operand (its name) to ``self``'s dtype, reading the rest at their own."""
UNDECLARED = {_aten.native_batch_norm.default: ("training", {"running_mean", "running_var"})}
"""Ops writing operands (their names) their schema does not declare, where a flag argument (its name) is set."""
UNREAD = {_aten.zeros_like.default, _aten.ones_like.default, _aten.empty_like.default, _aten.full_like.default,
          _aten.new_zeros.default, _aten.new_ones.default, _aten.new_empty.default, _aten.new_full.default}
"""Ops reading no operand's values."""


def _arguments(func, args, kwargs) -> dict:
    return {**{spec.name: x for spec, x in zip(func._schema.arguments, args)}, **kwargs}


def _declared(func, args, kwargs) -> torch.dtype | None:
    """The dtype ``func``'s ``dtype`` or ``out_dtype`` argument declares (None: none)."""
    given = _arguments(func, args, kwargs)
    return next((x for name in ("dtype", "out_dtype") if isinstance(x := given.get(name), torch.dtype)), None)


def _promoted(x: torch.Tensor, args, kwargs, results) -> tuple | str:
    """The cast reading ``x`` at its op's common dtype by type promotion over its tensor and number arguments: an
    integer's cast to it (to the default float where an integer op gives floats: true division, say); a float's none
    where promotion keeps it (else not known: a zero-dim operand promoted to a dimensioned one's narrower dtype)."""
    operands = [a for a in pytree.tree_leaves((args, kwargs)) if isinstance(a, (torch.Tensor, Number))
                and not isinstance(a, bool)]
    _, common = elementwise_dtypes(*operands, type_promotion_kind=ELEMENTWISE_TYPE_PROMOTION_KIND.DEFAULT)
    if x.dtype.is_floating_point or x.dtype.is_complex:
        return () if _rounding(x.dtype, common) is None else f"promoted to {common}"
    if not (common.is_floating_point or common.is_complex) and any(
            r.dtype.is_floating_point or r.dtype.is_complex for r in results):
        common = torch.get_default_dtype()
    return ("cast", common),


def _effect(source: torch.dtype, steps: tuple):
    """What reading a ``source`` value through ``steps`` reads: None, its values; a dtype, their one rounding there;
    `LOSSY`, more than one change, or another (`_rounding`), or a complex value rounded as its real parts."""
    current, rounded = source, []
    for kind, dtype in steps:
        change = _rounding(current, dtype) if kind == "cast" else (
            None if current.to_real() == dtype.to_real() else LOSSY)
        if change == LOSSY:
            return LOSSY
        rounded += [] if change is None else [change]
        current = dtype
    if len(rounded) > 1 or (rounded and source.is_complex and not rounded[0].is_complex):
        return LOSSY
    return rounded[0] if rounded else None


def _reduced(device: str) -> bool:
    """Whether an op on ``device`` may compute on fp32 operands at a lower precision (TF32, BF16): a backend's
    ``fp32_precision`` (or its parent's) not IEEE, as the legacy flags set it too; yes on a device of none known."""
    b = torch.backends
    kernels = {"cpu": [(b.mkldnn.matmul, b.mkldnn), (b.mkldnn.conv, b.mkldnn), (b.mkldnn.rnn, b.mkldnn)],
               "cuda": [(b.cuda.matmul, b), (b.cudnn.conv, b.cudnn), (b.cudnn.rnn, b.cudnn)]}.get(device)
    if kernels is None:
        return True
    return any(next((p for p in (k.fp32_precision, parent.fp32_precision, b.fp32_precision) if p != "none"), "ieee")
               != "ieee" for k, parent in kernels)


MOVED = "moved to other storage"
_Storage = torch.UntypedStorage
MOVES = {"resize_": _Storage.resize_, "share_memory_": _Storage.share_memory_,
         "_share_fd_cpu_": _Storage._share_fd_cpu_, "_share_filename_cpu_": _Storage._share_filename_cpu_,
         "_share_cuda_": _Storage._share_cuda_,
         "_resize_with_addr_": _Storage._resize_with_addr_, "_swap_data_ptr_": _Storage._swap_data_ptr_,
         "_set_from_file": _Storage._set_from_file, "_set_cdata": _Storage._set_cdata, "_byteswap": _Storage._byteswap}
"""Storage methods changing or moving their elements outside dispatch (to another address or memory), as torch
defines them (called on `torch.UntypedStorage`: its C base cannot be patched, so a call on the base is not seen)."""


class _Uses(TorchDispatchMode):
    """Within it, a log of the ops run, each a position: the storages each allocates and how each uses an operand's
    storage: `WRITTEN`; a view (an aten op's schema alias, `VIEWS`) none, but `LOSSY` (`CHANGED`); a copy (`COPIES`)
    none itself, its own uses being the operand's through its cast; a read the steps it is read through (a view of it
    as its dtype, then the casts `OWN`, `PROMOTED`, pointwise ops and `INTO` declare); an op of no known semantics, its
    name; an op or a storage method (`MOVES`) moving an operand's storage, `MOVED` there. While ``paused`` (the
    observer's own copies) only allocations count."""

    def __init__(self) -> None:
        super().__init__()
        self.position = 0
        self.allocated: dict[tuple, list[int]] = {}
        self.used: dict[tuple, list[tuple[int, object]]] = {}
        self.carried: dict[tuple, list[tuple]] = {}    # storage -> (position, copy's storage, its dtypes)
        self.whole = WeakTensorKeyDictionary()    # a whole view or copy -> (position, operand, both `_identity`s)
        self.opaque: set[str] = set()      # ops run on a tensor with no storage of its own
        self.rounded: set[str] = set()     # ops on fp32 or complex64 run at a reduced precision (`_reduced`)
        self.paused = False

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        named = {spec.name: spec for spec in func._schema.arguments}
        passed = [(spec, x) for spec, given in [*zip(func._schema.arguments, args),
                                                *((named[k], x) for k, x in kwargs.items())]
                  for x in (given if isinstance(given, (list, tuple)) else (given,))]
        tensors = [(spec, x) for spec, x in passed if isinstance(x, torch.Tensor)]
        before = [(_storage(x), x.numel()) for _, x in tensors]
        held = [(x, (x.device, x.data_ptr())) for _, x in passed if isinstance(x, torch.UntypedStorage)]
        out = func(*args, **kwargs)
        self.position += 1
        outputs = [r for r in pytree.tree_leaves(out) if isinstance(r, torch.Tensor) and r.numel()]
        if any(_storage(x) is None for x in (*(x for _, x in tensors), *outputs)) or any(s is None for s, _ in before):
            self.opaque.add(str(func))
            return out
        moved = [(storage, _storage(x)) for (_, x), (storage, _) in zip(tensors, before)]
        for old, new in [*moved, *(((s, (x.device, x.data_ptr())) for x, s in held))]:
            if new != old:    # its storage moved (``resize_``, ``set_``)
                self.used.setdefault(old, []).append((self.position, MOVED))
        operands = [(spec, x) for (spec, x), (_, n) in zip(tensors, before) if n or x.numel()]
        storages = {s for s, _ in before} | {s for _, s in held}    # empty ones too
        for r in outputs:
            if (storage := _storage(r)) not in storages:
                self.allocated.setdefault(storage, []).append(self.position)
        if self.paused:
            return out
        if any(map(_reduced, {x.device.type for _, x in operands if x.dtype in (torch.float32, torch.complex64)})):
            self.rounded.add(str(func))
        for spec, x in operands:
            self.used.setdefault(_storage(x), []).extend(
                (self.position, use) for use in self._uses(func, args, kwargs, spec, x, outputs))
            whole = (func in WHOLE and spec.name == "self") or COPIES.get(func) == spec.name
            if whole and len(outputs) == 1 and outputs[0].shape == x.shape:    # not broadcast
                self.whole[outputs[0]] = (self.position, weakref.ref(x), _identity(x), _identity(outputs[0]))
        return out

    def _uses(self, func, args, kwargs, spec, x, outputs) -> list:
        """How ``func`` uses its operand ``x`` (passed as ``spec``), as `_Uses` logs it."""
        flag, written = UNDECLARED.get(func, (None, ()))
        if (spec.alias_info is not None and spec.alias_info.is_write) or (
                spec.name in written and _arguments(func, args, kwargs)[flag]):
            return [WRITTEN]
        if func in CHANGED and not (func == _aten.view.dtype and x.dtype.to_real() == args[1].to_real()):
            return [LOSSY]
        viewed = (spec.alias_info is not None and func.namespace == "aten") or (func in VIEWS and spec.name == "self")
        if viewed or func in UNREAD:
            return []
        if COPIES.get(func) == spec.name:
            if not outputs:    # into no elements
                return []
            (r,) = outputs
            self.carried.setdefault(_storage(x), []).append((self.position, _storage(r), x.dtype, r.dtype))
            return []
        read = ("view", x.dtype),
        if func in OWN:
            return [read + ((("cast", dtype),) if (dtype := _declared(func, args, kwargs)) else ())]
        if func in INTO:
            self_dtype = _arguments(func, args, kwargs)["self"].dtype
            return [read + ((("cast", self_dtype),) if INTO[func] == spec.name else ())]
        if func in PROMOTED or torch.Tag.pointwise in func.tags:
            cast = _promoted(x, args, kwargs, outputs)
            return [cast if isinstance(cast, str) else read + cast]
        return [f"read by {func}, an op of no known semantics"]

    def moved(self, name: str, storage: torch.UntypedStorage, *args):
        """``storage`` moved by its method ``name`` (`MOVES`): `MOVED` where it was (before the ops the move runs),
        then allocated again there and where it is."""
        before = (storage.device, storage.data_ptr())
        self.position += 1
        self.used.setdefault(before, []).append((self.position, MOVED))
        out = MOVES[name](storage, *args)
        self.position += 1
        for key in {before, (storage.device, storage.data_ptr())}:
            self.allocated.setdefault(key, []).append(self.position)
        return out

    def unseen(self) -> str | None:
        """Why some use in the forward is not seen (None: every one is)."""
        if self.opaque:
            return f"ops ran on tensors with no storage of their own (a wrapper subclass): {sorted(self.opaque)}"
        if self.rounded:
            return (f"ops ran at a reduced precision on fp32 or complex64 operands inside their kernels (TF32, BF16): "
                    f"{sorted(self.rounded)}")
        return None

    def of(self, storage: tuple, at: int, since: int | None = None) -> set:
        """How the ops run while ``storage`` held what it held at position ``at`` (from ``since``: None, its
        allocation) used it, directly or through a copy of it: each a reason it is not read, or its steps."""
        allocated = self.allocated.get(storage, [])
        start = max((p for p in allocated if p <= at), default=0) if since is None else since
        end = min((p for p in allocated if p > at), default=math.inf)
        found = {use for p, use in self.used.get(storage, []) if start <= p < end}
        for p, other, source, cast in self.carried.get(storage, []):
            if start <= p < end:
                found |= {use if isinstance(use, str) else (("view", source), ("cast", cast), *use)
                          for use in self.of(other, p, p + 1)}
        return found


def _identity(x) -> tuple | None:
    """What a passed tensor is: its storage's elements (`_view`) and dtype; None: no tensor, or no storage."""
    if not isinstance(x, torch.Tensor) or _storage(x) is None:
        return None
    return _storage(x), _view(x), x.dtype


def _passed(given, since: int) -> tuple:
    """What a caller passes or a forward gives (``given``) as the first hook sees it, at `_Uses` position ``since``."""
    leaves, structure = pytree.tree_flatten(given)
    return [(leaf, _identity(leaf)) for leaf in leaves], structure, since


def _changed(uses: _Uses, storage: tuple, since: int) -> bool:
    """Whether, after position ``since``, an op wrote ``storage`` or used it otherwise than as the table knows (an op
    of no known semantics may write it), or it was allocated again (resized, or freed outside dispatch)."""
    return (any(p > since and isinstance(use, str) for p, use in uses.used.get(storage, []))
            or any(p > since for p in uses.allocated.get(storage, [])))


def _made_of(uses: _Uses, b: torch.Tensor, a: torch.Tensor, known: tuple, since: int) -> bool:
    """Whether ``b`` is ``a``, as passed (`_identity` ``known``, at position ``since``), or made of it through a chain
    of whole views (`WHOLE`) and copies (`COPIES`) made since, each of an earlier one, each operand alive (held weakly:
    a freed one is not told), each link as made (not given other storage, ``.data``), none changed (`_changed`), their
    casts reading ``a`` at one rounding at most, not between real and complex."""
    steps, bound = [], math.inf
    while b is not a:
        made, operand, before, after = uses.whole.get(b, (None, None, None, None))
        if made is None or not since < made < bound or _identity(b) != after or _changed(uses, after[0], made):
            return False
        b, bound = operand(), made
        if b is None or before != (known if b is a else _identity(b)):
            return False
        steps.append(("cast", after[2]))
    return (_identity(a) == known and not _changed(uses, known[0], since)
            and known[2].is_complex == (steps[0][1] if steps else known[2]).is_complex
            and _effect(known[2], tuple(reversed(steps))) != LOSSY)


def _delivers(uses: _Uses, given, passed: list, structure, since: int) -> bool:
    """Whether ``given`` is what was ``passed`` (`_passed`) element for element: alike in structure, each tensor the
    passed object as passed or made of it (`_made_of`; a write no op makes, through a NumPy view, is not seen)."""
    leaves, delivered = pytree.tree_flatten(given)
    if delivered != structure:
        return False
    for (a, known), b in zip(passed, leaves):
        if type(a) is not type(b):
            return False
        if known is None:
            if isinstance(a, torch.Tensor) or (a is not b and a != b):
                return False
            continue
        if _storage(b) is None or not _made_of(uses, b, a, known, since):
            return False
    return True


@dataclass
class Forward:
    """One observed forward: each node's value as its uses read it (detached), and why another node read has none."""
    values: dict[str, torch.Tensor] = field(default_factory=dict)
    unread: dict[str, str] = field(default_factory=dict)

    def keep(self, name: str, value, used: set) -> None:
        """Node ``name`` as taken (``value``), as the forward's ``used`` (`_Uses.of`) read it (`_effect`)."""
        if name in self.unread:
            return
        if not isinstance(value, torch.Tensor):
            self.unread[name] = f"{name}: the call observed there gave no tensor"
            return
        effects = {use if isinstance(use, str) else _effect(value.dtype, use) for use in used} or {None}
        if len(effects) > 1 or isinstance(effect := next(iter(effects)), str):
            self.unread[name] = (f"{name}: the forward used it as {sorted(map(str, effects))} (None: its values), so "
                                 "the value its ops read is not told")
        else:
            self.values[name] = value if effect is None else value.to(effect)


def _global_hooks() -> bool:
    return bool(torch.nn.modules.module._global_forward_pre_hooks or torch.nn.modules.module._global_forward_hooks)


@contextmanager
def observed(found: Observation) -> Iterator[Forward]:
    """Within it, one eager forward of ``found.module`` is observed into the yielded `Forward` (filled on leaving)."""
    if any(vars(torch.UntypedStorage).get(name, method) is not method for name, method in MOVES.items()):
        raise RuntimeError("another observed forward is open: one at a time sees its storages move")
    forward = Forward(unread=dict(found.unread))
    calls, scopes, uses, taken, made = Counter(), [], _Uses(), {}, _Calls()
    passing, replaced = [], []      # what each module's caller passes or forward gives, before the hooks; where not
    hooked = _global_hooks()

    def take(point, given, output: bool) -> None:
        """The nodes ``found`` takes at ``point`` from its operands or ``output`` (``given``: slot -> what the call
        passed or gave)."""
        for name, slot in found.points.get(point, ()):
            if (slot is None) != output:
                continue
            if slot not in given:
                forward.unread.setdefault(name, f"{name}: the forward's call {point[1]} of {_named(point[0])} passes "
                                                "it by keyword, the trace's positionally")
            elif isinstance(x := given[slot], torch.Tensor) and _storage(x) is None:
                forward.unread.setdefault(name, f"{name}: a wrapper subclass, with no storage of its own")
            elif isinstance(x, torch.Tensor):
                uses.paused = True
                try:
                    taken[name] = (x.detach().clone(), _storage(x), uses.position)
                finally:
                    uses.paused = False
            else:
                taken[name] = (x, None, uses.position)

    def enter(key, args) -> tuple:
        point, site = (key, calls[key]), _calling_site()
        calls[key] += 1
        if (expected := found.sites.get(point)) is not None and site != expected:
            for name, _ in found.points.get(point, ()):
                forward.unread.setdefault(name, f"{name}: the forward's call {point[1]} of {_named(key)} is made at "
                                                f"{site}, the trace's at {expected}")
        take(point, dict(enumerate(args)), False)
        return point

    def leave(point, output) -> None:
        take(point, {None: output}, True)
        if point[0] in found.counts:    # a call the trace keeps as a node
            made.mark(output, point)

    def opaque(path) -> bool:
        return ("module", path) in found.counts or path in found.executors    # its calls are no node's

    def delivered(path, given) -> None:     # by the hooks between the observer's: theirs (a wrapper's)
        passed = passing.pop()
        if not _delivers(uses, given, *passed):
            replaced.append(path)
        for (a, _), b in zip(passed[0], pytree.tree_leaves(given)):    # made by the call made the passed one
            if isinstance(a, torch.Tensor) and b is not a and a in made.by:
                made.by[b] = made.by[a]

    def opened(module, args, kwargs) -> None:    # first of the hooks: theirs (a wrapper's) make no node's calls
        made.inside += 1
        made.threads.add(threading.get_ident())
        passing.append(_passed((args, kwargs), uses.position))

    def before(path, module, args, kwargs) -> None:
        delivered(path, (args, kwargs))
        scopes.append((path, enter(("module", path), args)))
        made.inside += opaque(path) - 1

    def closing(path, module, args, output) -> None:
        made.inside += 1 - opaque(path)
        passing.append(_passed(output, uses.position))

    def after(path, module, args, kwargs, output) -> None:
        delivered(path, output)
        leave(scopes.pop()[1], output)
        made.inside -= 1

    def wrapped(fn):
        @functools.wraps(fn)
        def call(*args, **kwargs):
            made.inside += 1
            try:
                point = enter(("function", scopes[-1][0] if scopes else "", fn), args)
                out = fn(*args, **kwargs)
                leave(point, out)
            finally:
                made.inside -= 1
            return out
        return call

    handles = []
    for path, module in found.module.named_modules():
        handles += [module.register_forward_pre_hook(opened, prepend=True, with_kwargs=True),
                    module.register_forward_pre_hook(functools.partial(before, path), with_kwargs=True),
                    module.register_forward_hook(functools.partial(closing, path), prepend=True),
                    module.register_forward_hook(functools.partial(after, path), with_kwargs=True)]
    patched = _bound(found.module)
    wrappers = {fn: wrapped(fn) for _, _, fn in patched}
    try:
        for g, name, fn in patched:
            g[name] = wrappers[fn]
        for name in MOVES:
            setattr(torch.UntypedStorage, name, lambda storage, *args, name=name: uses.moved(name, storage, *args))
        with uses, made:
            yield forward
    finally:
        for name, method in MOVES.items():
            setattr(torch.UntypedStorage, name, method)
        for g, name, fn in patched:
            g[name] = fn
        for handle in handles:
            handle.remove()
    for (key, _), at in found.points.items():
        if calls[key] != found.counts[key]:
            for name, _ in at:
                forward.unread.setdefault(name, f"{name}: the forward made {calls[key]} calls of {_named(key)}, the "
                                                f"trace {found.counts[key]}")
    eager = _at_sites(made.made, lambda site: site)
    for name, sites in found.passes.items():
        for site in sorted(sites):
            if eager.get(site, []) != found.made[site]:
                forward.unread.setdefault(name, f"{name}: the forward's torch calls at {site} are not the trace's "
                                                f"({[getattr(f, '__name__', str(f)) for f, _ in found.made[site]]})")
    unseen = uses.unseen()
    if unseen is None and replaced:
        unseen = f"hooks delivered other operands than their callers' to {sorted(set(replaced))}"
    if unseen is None and made.escaped:
        unseen = f"the forward handed memory to code outside dispatch: {sorted(made.escaped)}"
    if unseen is None and len(made.threads) > 1:
        unseen = "modules ran on another thread, whose ops are not seen"
    if unseen is None and (hooked or _global_hooks()):
        unseen = "global module hooks ran before the observer's"
    for name, (value, storage, at) in taken.items():
        if unseen is not None:
            forward.unread.setdefault(name, f"{name}: {unseen}")
        forward.keep(name, value, set() if storage is None else uses.of(storage, at))
