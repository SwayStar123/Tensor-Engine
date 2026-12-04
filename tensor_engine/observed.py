"""The values a module's own eager forward gives nodes of its FX trace, each taken once at a call the trace keeps as a
node (a leaf module's, by hooks; an engine function's, patched where autowrap patches it): the call making it, else its
first consumer. A difference from the trace leaves a node unread: a call's key, order or site, the torch calls at a call
site its value passes through (in order, with their arguments, layouts and lineage), or an operand a hook delivers in
place of its caller's. Every op on a value's storage tells how the forward uses it, through its views and its copies and
casts (`COPIES`, `VIEWS`): read narrowed where a cast rounds it; written, used both ways, or changed otherwise (a cast
to an integer, two roundings, a view of its bits as another real dtype), unread. Rounding inside a kernel (TF32) or on a
tensor without its own storage (a wrapper subclass) refuses all."""
from __future__ import annotations

import functools
import math
import os
import re
import sys
import types
from collections import Counter
from collections.abc import Collection, Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass, field

import torch
from torch import fx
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


class _Calls(TorchFunctionMode):
    """Within it, each torch function or method the code calls outside an observed call or another's hook
    (``inside``: how many are running), by its node of the trace being run (``node``), else its call site, in order:
    the function and its arguments flattened (sequences, mappings, slices opened), each tensor as its shape, strides
    and the call made it (by key and index; None: no call logged here)."""

    def __init__(self) -> None:
        super().__init__()
        self.made: dict[object, list] = {}
        self.inside = 0
        self.node: str | None = None
        self.by = WeakTensorKeyDictionary()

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
        leaves = None if self.inside else self.leaves((args, kwargs))    # as passed: an in-place call relays them
        out = func(*args, **kwargs)
        if leaves is not None:
            calls = self.made.setdefault(key := self.node or _calling_site(), [])
            calls.append((func, leaves))
            for r in pytree.tree_leaves(out):
                if isinstance(r, torch.Tensor):
                    self.by[r] = (key, len(calls) - 1)
        return out


def _at_sites(made: dict, site_of) -> dict[tuple, list]:
    """``made`` (`_Calls.made`) per call site (``site_of`` a key's; keys of one site in their order): a call's tensors
    made at its own site by their index there, any other as made elsewhere."""
    offsets, found = {}, {}
    for key, calls in made.items():
        offsets[key] = (site := site_of(key), len(found.setdefault(site, [])))
        found[site] += calls

    def local(leaf, site):
        if not (isinstance(leaf, tuple) and len(leaf) == 4 and leaf[0] == "tensor") or leaf[3] is None:
            return leaf
        made_at, start = offsets.get(leaf[3][0], (None, 0))
        return (*leaf[:3], start + leaf[3][1] if made_at == site else None)
    return {site: [(func, [local(leaf, site) for leaf in leaves]) for func, leaves in calls]
            for site, calls in found.items()}


def _traced_calls(module: torch.nn.Module, raw: fx.GraphModule, inputs: tuple) -> dict[str, list]:
    """Each node's torch calls when ``raw`` runs on ``inputs`` (`_Calls.made`; ``module``'s state kept)."""
    calls = _Calls()

    class Run(fx.Interpreter):
        def run_node(self, node):
            calls.node = node.name
            return super().run_node(node)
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
    traced, through = _traced_calls(module, raw, inputs), {}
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


def _through(source: torch.dtype, cast: torch.dtype, use):
    """A use of a copy of a ``source`` tensor cast to ``cast`` (``use``: as `_Uses` logs it for the copy) as a use of
    the source: written, or read at the cast or the use where one rounds it (`_rounding`; None: as passed; two
    roundings, or another change: `LOSSY`)."""
    if use in (WRITTEN, LOSSY):
        return use
    changes = {_rounding(source, dtype) for dtype in (cast, use) if dtype is not None} - {None}
    return LOSSY if len(changes) > 1 or LOSSY in changes else next(iter(changes), None)


def _tf32(device: str) -> bool:
    """Whether an op on ``device`` run now may round its fp32 operands to TF32 inside the kernel."""
    return device == "cuda" and (torch.get_float32_matmul_precision() != "highest" or torch.backends.cudnn.allow_tf32)


class _Uses(TorchDispatchMode):
    """Within it, a log of the ops run, each a position: the storages each allocates; how each uses an operand's
    storage (`WRITTEN`; a view (its schema's alias, `VIEWS`) or a copy (`COPIES`): none, a copy's uses being the
    operand's at its cast, `_through`; a copy losing values past a rounding, or a view of its bits as another real
    dtype, even unused or made by its producer: `LOSSY`; any other: read as passed, None, and at each narrower floating
    result's dtype too, `LOSSY` if complex: an op of no known semantics may round it so). Assumed, not seen: an
    integer operand of an op with a floating result is an index, read as passed (one promoted past the float's exact
    range is missed). While ``paused`` (the observer's own copies) only allocations count."""

    def __init__(self) -> None:
        super().__init__()
        self.position = 0
        self.allocated: dict[tuple, list[int]] = {}
        self.used: dict[tuple, list[tuple[int, object]]] = {}
        self.carried: dict[tuple, list[tuple]] = {}    # storage -> (position, copy's storage, dtypes, `_view`s)
        self.opaque: set[str] = set()      # ops run on a tensor with no storage of its own
        self.rounded: set[str] = set()     # ops run with TF32 on: their kernels round fp32 operands
        self.paused = False

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        out = func(*args, **kwargs)
        self.position += 1
        named = {spec.name: spec for spec in func._schema.arguments}
        operands = [(spec, x) for spec, given in [*zip(func._schema.arguments, args),
                                                  *((named[k], x) for k, x in kwargs.items())]
                    for x in (given if isinstance(given, (list, tuple)) else (given,))
                    if isinstance(x, torch.Tensor) and x.numel()]
        outputs = [r for r in pytree.tree_leaves(out) if isinstance(r, torch.Tensor) and r.numel()]
        if any(_storage(x) is None for x in (*(x for _, x in operands), *outputs)):
            self.opaque.add(str(func))
            return out
        storages = {_storage(x) for _, x in operands}
        for r in outputs:
            if (storage := _storage(r)) not in storages:
                self.allocated.setdefault(storage, []).append(self.position)
        if self.paused:
            return out
        if any(x.dtype == torch.float32 and _tf32(x.device.type) for _, x in operands):
            self.rounded.add(str(func))
        written = [x for spec, x in operands if spec.alias_info is not None and spec.alias_info.is_write]
        for spec, x in operands:
            fresh = [r for r in (*outputs, *written) if _storage(r) != _storage(x)]
            if spec.alias_info is not None and spec.alias_info.is_write:
                self.used.setdefault(_storage(x), []).append((self.position, WRITTEN))
            elif COPIES.get(func) == spec.name and outputs:
                (r,) = outputs
                if _rounding(x.dtype, r.dtype) == LOSSY:
                    self.used.setdefault(_storage(x), []).append((self.position, LOSSY))
                else:
                    self.carried.setdefault(_storage(x), []).append(
                        (self.position, _storage(r), x.dtype, r.dtype, _view(x), _view(r)))
            else:
                found = set()
                if fresh or not (spec.alias_info is not None or (func in VIEWS and spec.name == "self")):    # no view
                    found |= {None, *(LOSSY if x.is_complex() or r.is_complex() else r.dtype for r in fresh
                                      if _narrower(x.dtype.to_real(), r.dtype.to_real()))}
                if any(_storage(r) == _storage(x) and r.dtype.to_real() != x.dtype.to_real() for r in outputs):
                    found.add(LOSSY)
                self.used.setdefault(_storage(x), []).extend((self.position, use) for use in found)
        return out

    def unseen(self) -> str | None:
        """Why some use in the forward is not seen (None: every one is)."""
        if self.opaque:
            return f"ops ran on tensors with no storage of their own (a wrapper subclass): {sorted(self.opaque)}"
        if self.rounded:
            return f"ops ran with TF32 on, rounding inside their kernels: {sorted(self.rounded)}"
        return None

    def of(self, storage: tuple, at: int, since: int | None = None) -> set:
        """How the ops run while ``storage`` held what it held at position ``at`` (from ``since``: None, its
        allocation) used it, directly or through a copy of it."""
        allocated = self.allocated.get(storage, [])
        start = max((p for p in allocated if p <= at), default=0) if since is None else since
        end = min((p for p in allocated if p > at), default=math.inf)
        found = {use for p, use in self.used.get(storage, []) if start <= p < end}
        for p, other, source, cast, _, _ in self.carried.get(storage, []):
            if start <= p < end:
                found |= {_through(source, cast, use) for use in self.of(other, p, p + 1)}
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


def _written(uses: _Uses, storage: tuple, since: int) -> bool:
    """Whether an op after position ``since`` wrote ``storage``."""
    return any(p > since and use == WRITTEN for p, use in uses.used.get(storage, []))


def _delivers(uses: _Uses, given, passed: list, structure, since: int) -> bool:
    """Whether ``given`` is what was ``passed`` (`_passed`) element for element: alike in structure, each tensor the
    passed one as it was (`_identity`), or a whole copy of it made since (`COPIES`; no `LOSSY` cast, nor one between
    real and complex) whose storage no op wrote or allocated again since its making; the passed storage written since
    by no op (a write no op makes, through a NumPy view, is not seen)."""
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
        storage, view, dtype = known
        if _storage(b) is None or _written(uses, storage, since):
            return False
        if _identity(b) == known:
            continue
        if view[1:3] != _view(b)[1:3] or dtype.is_complex != b.dtype.is_complex or not any(
                p > since and (copy, was, cast, source, made) == (_storage(b), dtype, b.dtype, view, _view(b))
                and not _written(uses, copy, p) and all(q <= p for q in uses.allocated.get(copy, []))
                for p, copy, was, cast, source, made in uses.carried.get(storage, [])):
            return False
    return True


@dataclass
class Forward:
    """One observed forward: each node's value as its uses read it (detached), and why another node read has none."""
    values: dict[str, torch.Tensor] = field(default_factory=dict)
    unread: dict[str, str] = field(default_factory=dict)

    def keep(self, name: str, value, used: set) -> None:
        """Node ``name`` as taken (``value``), as the forward used it (``used``, `_Uses.of`; a complex value rounded
        through a real view, its real or imaginary part or the whole, unread: the log does not tell them apart)."""
        if name in self.unread:
            return
        used = used or {None}
        if not isinstance(value, torch.Tensor):
            self.unread[name] = f"{name}: the call observed there gave no tensor"
        elif WRITTEN in used or LOSSY in used or len(used) > 1:
            self.unread[name] = (f"{name}: the forward used it as {sorted(map(str, used))} (None: as passed), so the "
                                 "value its ops read is not told")
        elif value.is_complex() and None not in used:
            self.unread[name] = f"{name}: the forward rounded a real view of it to {next(iter(used))}"
        else:
            self.values[name] = value if (dtype := next(iter(used))) is None else value.to(dtype)


def _global_hooks() -> bool:
    return bool(torch.nn.modules.module._global_forward_pre_hooks or torch.nn.modules.module._global_forward_hooks)


@contextmanager
def observed(found: Observation) -> Iterator[Forward]:
    """Within it, one eager forward of ``found.module`` is observed into the yielded `Forward` (filled on leaving)."""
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

    def opaque(path) -> bool:
        return ("module", path) in found.counts or path in found.executors    # its calls are no node's

    def delivered(path, given) -> None:     # by the hooks between the observer's: theirs (a wrapper's)
        if not _delivers(uses, given, *passing.pop()):
            replaced.append(path)

    def opened(path, module, args, kwargs) -> None:    # first of the hooks: theirs (a wrapper's) make no node's calls
        made.inside += 1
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
        handles += [module.register_forward_pre_hook(functools.partial(opened, path), prepend=True, with_kwargs=True),
                    module.register_forward_pre_hook(functools.partial(before, path), with_kwargs=True),
                    module.register_forward_hook(functools.partial(closing, path), prepend=True),
                    module.register_forward_hook(functools.partial(after, path), with_kwargs=True)]
    patched = _bound(found.module)
    wrappers = {fn: wrapped(fn) for _, _, fn in patched}
    try:
        for g, name, fn in patched:
            g[name] = wrappers[fn]
        with uses, made:
            yield forward
    finally:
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
    if unseen is None and (hooked or _global_hooks()):
        unseen = "global module hooks ran before the observer's"
    for name, (value, storage, at) in taken.items():
        if unseen is not None:
            forward.unread.setdefault(name, f"{name}: {unseen}")
        forward.keep(name, value, set() if storage is None else uses.of(storage, at))
