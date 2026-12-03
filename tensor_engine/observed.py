"""The values a module's own eager forward gives nodes of its FX trace, each taken once at a call the trace keeps as a
node (a leaf module's, by hooks; an engine function's, patched where autowrap patches it): the call making it, else its
first consumer. A difference from the trace leaves a node unread: a call's key, order or site, or a literal argument of
a torch call its value passes through. Every op on a value's storage tells how the forward uses it, through its views
and its copies and casts (by the op's semantics): read narrowed where a cast narrows it; written, or used both ways,
unread. Rounding inside a kernel (TF32) or on a tensor without its own storage (a wrapper subclass) refuses all."""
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
    made: Mapping[tuple, int]           # (call site, function) -> the trace's calls of it outside observed calls
    literals: Mapping[str, list]        # node -> each (site, function, index, leaves) its value passes through
    executors: Collection[str]          # modules whose forward runs other code than the trace's


class _Any:
    def __repr__(self) -> str:
        return "<value>"


_ANY = _Any()       # a call's argument the trace takes from another node: a tensor, or a size it read


class _ReadInt(int):
    """An int the trace computes (a size it read): any value alike in the forward."""


class _ReadFloat(float):
    """A float the trace computes."""


def _read(value):
    """``value``, a node's, its numbers marked computed (`_ReadInt`, `_ReadFloat`)."""
    if isinstance(value, (list, tuple)):
        return type(value)(map(_read, value)) if type(value) in (list, tuple) else tuple(map(_read, value))
    if type(value) is int:
        return _ReadInt(value)
    return _ReadFloat(value) if type(value) is float else value


def _leaves(value) -> list:
    """A call's arguments flattened (sequences, mappings, slices opened), each tensor or computed number `_ANY`."""
    if isinstance(value, (list, tuple)):
        return [leaf for item in value for leaf in _leaves(item)]
    if isinstance(value, dict):
        return [leaf for key in sorted(value, key=str) for leaf in (key, *_leaves(value[key]))]
    if isinstance(value, slice):
        return _leaves((value.start, value.stop, value.step))
    return [_ANY if isinstance(value, (torch.Tensor, _ReadInt, _ReadFloat)) else value]


def _agrees(traced: list, made: list) -> bool:
    """Whether a call's arguments ``made`` (`_leaves`) are the trace's ``traced``: every literal the same."""
    return len(traced) == len(made) and all(t is _ANY or (m is not _ANY and m == t) for t, m in zip(traced, made))


class _Calls(TorchFunctionMode):
    """Within it, each torch function or method the code calls outside an observed call (``inside``: how many are
    running), with its arguments' `_leaves`, by (its node of the trace being run, ``node``, else its call site,
    function), in order."""

    def __init__(self) -> None:
        super().__init__()
        self.made: dict[tuple, list] = {}
        self.inside = 0
        self.node: str | None = None

    def __torch_function__(self, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        if not self.inside:
            self.made.setdefault((self.node or _calling_site(), func), []).append(_leaves((args, kwargs)))
        return func(*args, **kwargs)


def _traced_calls(module: torch.nn.Module, raw: fx.GraphModule, inputs: tuple) -> dict[str, list]:
    """Each node's torch calls when ``raw`` runs on ``inputs``: [(function, leaves)] (``module``'s state kept)."""
    calls = _Calls()

    class Run(fx.Interpreter):
        def run_node(self, node):
            calls.node = node.name
            with self._set_current_node(node):
                args, kwargs = fx.node.map_arg((node.args, node.kwargs), lambda source: _read(self.env[source]))
                return getattr(self, node.op)(node.target, args, kwargs)
    with torch.no_grad(), _state_restored(module), calls:
        Run(raw).run(*inputs)
    found = {}
    for (name, func), made in calls.made.items():
        found.setdefault(name, []).extend((func, leaves) for leaves in made)
    return found


def observation(module: torch.nn.Module, raw: fx.GraphModule, nodes: Collection[str], inputs: tuple,
                executors: Collection[str] = ()) -> Observation:
    """The `Observation` of ``nodes`` on ``module``'s eager forward by ``raw`` (``module``'s trace on ``inputs`` before
    the canonical rewrites, whose calls the forward makes, with stack traces; a node they keep keeps its value,
    `frontend.canonical_graph`): each taken at the call making it, else at its first consumer taking it positionally,
    with the torch calls its value passes through and their literal arguments (a transpose's axes), which the forward
    must make alike (`_traced_calls`), but inside ``executors``: modules whose forward runs other code than the
    trace's, checked to compute the traced function (a sparse executor of a dense path), by their calls alone."""
    functions = {fn for _, _, fn in _bound(module)}
    order, counts, sites = {}, Counter(), {}
    for node in raw.graph.nodes:
        if (key := _key(node, functions)) is not None:
            order[node.name] = (key, counts[key])
            sites[key, counts[key]] = _traced_site(node)
            counts[key] += 1
    repeated = {key for key in counts if len({sites[key, k] for k in range(counts[key])}) < counts[key]}
    traced, made, through = _traced_calls(module, raw, inputs), Counter(), {}
    for node in raw.graph.nodes:
        if node.name not in order and not _within(node, executors):
            site = _traced_site(node)
            for func, leaves in traced.get(node.name, ()):
                through.setdefault(node.name, []).append((site, func, made[site, func], leaves))
                made[site, func] += 1
    found = {n.name: n for n in raw.graph.nodes}
    points, unread, literals = {}, {}, {}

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
        calls = [call for a in _ancestry(node) for call in through.get(a, ())]
        if taken is None:
            refuse(name, "no call the trace keeps as a node (a leaf module's or an engine function's) makes it or takes "
                         "it as a positional argument, so no observer sees its value")
        elif (point := taken[0])[0] in repeated or sites[point] is None:
            refuse(name, f"the trace's calls of {_named(point[0])} share a call site or record none, so which eager "
                         "call is the traced one is not told")
        elif any(site is None for site, *_ in calls):
            refuse(name, "a torch call its value passes through records no call site, so the forward's is not told")
        else:
            points.setdefault(point, []).append((name, taken[1]))
            literals[name] = calls
    return Observation(module, points, sites, dict(counts), unread, dict(made), literals, frozenset(executors))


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


def _narrower(source: torch.dtype, target: torch.dtype) -> bool:
    """Whether a cast from ``source`` to ``target`` rounds floating values (a widening cast is exact)."""
    return (source.is_floating_point and target.is_floating_point
            and torch.finfo(target).eps > torch.finfo(source).eps)


WRITTEN = "written in place"


def _storage(x: torch.Tensor) -> tuple | None:
    """(device, storage address) of ``x``; None: a wrapper subclass (DTensor's kind), with no storage of its own."""
    return None if is_traceable_wrapper_subclass(x) else (x.device, x.untyped_storage().data_ptr())


def _copied(func, args: tuple, kwargs: dict, x: torch.Tensor, outputs: list) -> dict[int, torch.dtype]:
    """The ``outputs`` (by index) that are operand ``x`` element for element cast to their dtype by the op's semantics:
    equal to it here and to the op's result with a random tensor in its place (equal values alone can be chance: a
    maximum against a smaller tensor, two zero inits); run again on copies of what it writes (`copy_` into a buffer
    is a cast too), never where it draws randomness."""
    if not x.is_floating_point() or torch.Tag.nondeterministic_seeded in func.tags:
        return {}
    candidates = [i for i, r in enumerate(outputs) if r.is_floating_point() and r.numel() == x.numel()
                  and _storage(r) != _storage(x) and torch.equal(r.reshape(-1), x.reshape(-1).to(r.dtype))]
    if not candidates:
        return {}
    generator = torch.Generator(x.device).manual_seed(0)
    probe = torch.randn(x.shape, generator=generator, dtype=x.dtype, device=x.device)
    named = {spec.name: spec for spec in func._schema.arguments}
    written = [w for spec, given in [*zip(func._schema.arguments, args), *((named[k], v) for k, v in kwargs.items())]
               if spec.alias_info is not None and spec.alias_info.is_write
               for w in (given if isinstance(given, (list, tuple)) else (given,)) if isinstance(w, torch.Tensor)]
    swapped_args, swapped_kwargs = pytree.tree_map(
        lambda a: probe if a is x else a.clone() if any(a is w for w in written) else a, (args, kwargs))
    again = [r for r in pytree.tree_leaves(func(*swapped_args, **swapped_kwargs))
             if isinstance(r, torch.Tensor) and r.numel()]
    return {i: outputs[i].dtype for i in candidates
            if torch.equal(again[i].reshape(-1), probe.reshape(-1).to(outputs[i].dtype))}


def _through(source: torch.dtype, cast: torch.dtype, use):
    """A use of a copy of a ``source`` tensor cast to ``cast`` (``use``: as `_Uses` logs it for the copy) as a use of
    the source: written, or read at the narrowest of the cast and the use (None: as passed)."""
    if use == WRITTEN:
        return WRITTEN
    narrowed = [dtype for dtype in (cast, use) if dtype is not None and _narrower(source, dtype)]
    return max(narrowed, key=lambda dtype: torch.finfo(dtype).eps) if narrowed else None


def _tf32(device: str) -> bool:
    """Whether an op on ``device`` run now may round its fp32 operands to TF32 inside the kernel."""
    return device == "cuda" and (torch.get_float32_matmul_precision() != "highest" or torch.backends.cudnn.allow_tf32)


class _Uses(TorchDispatchMode):
    """Within it, a log of the ops run, each a position: the storages each allocates; how each uses an operand's
    storage (`WRITTEN`; read as passed: None; a view, or a copy it casts it to (`_copied`): none, the copy's uses
    being the operand's at that cast, `_through`). While ``paused`` (the observer's own copies) only allocations
    count."""

    def __init__(self) -> None:
        super().__init__()
        self.position = 0
        self.allocated: dict[tuple, list[int]] = {}
        self.used: dict[tuple, list[tuple[int, object]]] = {}
        self.carried: dict[tuple, list[tuple[int, tuple, torch.dtype, torch.dtype]]] = {}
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
        for spec, x in operands:
            if spec.alias_info is not None and spec.alias_info.is_write:
                self.used.setdefault(_storage(x), []).append((self.position, WRITTEN))
                continue
            fresh = [i for i, r in enumerate(outputs) if _storage(r) != _storage(x)]    # a view's uses are its own
            copies = _copied(func, args, kwargs, x, outputs)
            for i, cast in copies.items():
                self.carried.setdefault(_storage(x), []).append((self.position, _storage(outputs[i]), x.dtype, cast))
            if not (len(fresh) < len(outputs) or copies) or set(fresh) - set(copies):    # another result reads it
                self.used.setdefault(_storage(x), []).append((self.position, None))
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
        for p, other, source, cast in self.carried.get(storage, []):
            if start <= p < end:
                found |= {_through(source, cast, use) for use in self.of(other, p, p + 1)}
        return found


@dataclass
class Forward:
    """One observed forward: each node's value as its uses read it (detached), and why another node read has none."""
    values: dict[str, torch.Tensor] = field(default_factory=dict)
    unread: dict[str, str] = field(default_factory=dict)

    def keep(self, name: str, value, used: set) -> None:
        """Node ``name`` as taken (``value``), as the forward used it (``used``, `_Uses.of`)."""
        if name in self.unread:
            return
        used = used or {None}
        if not isinstance(value, torch.Tensor):
            self.unread[name] = f"{name}: the call observed there gave no tensor"
        elif WRITTEN in used or len(used) > 1:
            self.unread[name] = (f"{name}: the forward used it as {sorted(map(str, used))} (None: as passed), so the "
                                 "value its ops read is not told")
        else:
            self.values[name] = value if (dtype := next(iter(used))) is None else value.to(dtype)


@contextmanager
def observed(found: Observation) -> Iterator[Forward]:
    """Within it, one eager forward of ``found.module`` is observed into the yielded `Forward` (filled on leaving)."""
    forward = Forward(unread=dict(found.unread))
    calls, scopes, uses, taken, made = Counter(), [], _Uses(), {}, _Calls()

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
                uses.paused, made.inside = True, made.inside + 1
                try:
                    taken[name] = (x.detach().clone(), _storage(x), uses.position)
                finally:
                    uses.paused, made.inside = False, made.inside - 1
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

    def before(path, module, args, kwargs) -> None:
        scopes.append((path, enter(("module", path), args)))
        made.inside += ("module", path) in found.counts or path in found.executors    # a leaf's calls are no node

    def after(path, module, args, kwargs, output) -> None:
        made.inside -= ("module", path) in found.counts or path in found.executors
        leave(scopes.pop()[1], output)

    def wrapped(fn):
        @functools.wraps(fn)
        def call(*args, **kwargs):
            point = enter(("function", scopes[-1][0] if scopes else "", fn), args)
            made.inside += 1
            try:
                out = fn(*args, **kwargs)
            finally:
                made.inside -= 1
            leave(point, out)
            return out
        return call

    handles = []
    for path, module in found.module.named_modules():
        handles.append(module.register_forward_pre_hook(functools.partial(before, path), with_kwargs=True))
        handles.append(module.register_forward_hook(functools.partial(after, path), with_kwargs=True))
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
    for name, through in found.literals.items():
        for site, func, k, leaves in through:
            if len(executed := made.made.get((site, func), [])) != found.made[site, func] or not _agrees(
                    leaves, executed[k]):
                forward.unread.setdefault(name, f"{name}: the forward's calls of {getattr(func, '__name__', func)} at "
                                                f"{site} are not the trace's (its call {k} takes {leaves})")
    unseen = uses.unseen()
    for name, (value, storage, at) in taken.items():
        if unseen is not None:
            forward.unread.setdefault(name, f"{name}: {unseen}")
        forward.keep(name, value, set() if storage is None else uses.of(storage, at))
