"""The values a module's own eager forward gives nodes of its FX trace, each taken once at a call the trace keeps as a
node (a leaf module's, by hooks; an engine function's, patched where autowrap patches it): the call making it, else its
first consumer. A difference from the trace leaves a node unread: a call's key, order or site, or the torch calls
(their arguments too) at a call site its value passes through. Every op on a value's storage tells how the forward uses it, through its views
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
    made: Mapping[tuple, dict]          # call site -> function -> the trace's calls of it there: their `_leaves`
    passes: Mapping[str, set]           # node -> the call sites its value passes through
    executors: Collection[str]          # modules whose forward runs other code than the trace's


def _leaves(value) -> list:
    """A call's arguments flattened (sequences, mappings, slices opened), each tensor as its shape."""
    if isinstance(value, (list, tuple)):
        return [leaf for item in value for leaf in _leaves(item)]
    if isinstance(value, dict):
        return [leaf for key in sorted(value, key=str) for leaf in (key, *_leaves(value[key]))]
    if isinstance(value, slice):
        return _leaves((value.start, value.stop, value.step))
    return [("tensor", tuple(value.shape)) if isinstance(value, torch.Tensor) else value]


class _Calls(TorchFunctionMode):
    """Within it, each torch function or method the code calls outside an observed call or another's hook
    (``inside``: how many are running), with its arguments' `_leaves`, by its node of the trace being run (``node``),
    else its call site, then function, in order."""

    def __init__(self) -> None:
        super().__init__()
        self.made: dict[tuple, dict] = {}
        self.inside = 0
        self.node: str | None = None

    def __torch_function__(self, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        if not self.inside:
            self.made.setdefault(self.node or _calling_site(), {}).setdefault(func, []).append(_leaves((args, kwargs)))
        return func(*args, **kwargs)


def _traced_calls(module: torch.nn.Module, raw: fx.GraphModule, inputs: tuple) -> dict[str, dict]:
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
    traced, made, through = _traced_calls(module, raw, inputs), {}, {}
    for node in raw.graph.nodes:
        if node.name in traced and node.name not in order and not _within(node, executors):
            through[node.name] = site = _traced_site(node)
            for func, leaves in traced[node.name].items():
                made.setdefault(site, {}).setdefault(func, []).extend(leaves)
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


def _narrower(source: torch.dtype, target: torch.dtype) -> bool:
    """Whether a cast from ``source`` to ``target`` rounds floating values (a widening cast is exact)."""
    return (source.is_floating_point and target.is_floating_point
            and torch.finfo(target).eps > torch.finfo(source).eps)


WRITTEN = "written in place"


def _storage(x: torch.Tensor) -> tuple | None:
    """(device, storage address) of ``x``; None: a wrapper subclass (DTensor's kind), with no storage of its own."""
    return None if is_traceable_wrapper_subclass(x) else (x.device, x.untyped_storage().data_ptr())


def _probes(a: torch.Tensor, seed: int) -> list[torch.Tensor]:
    """Random stand-ins for a float or bool operand ``a``, alike in dtype, shape and layout, one per draw: floats of
    magnitudes 2^-10 to 2^10, then negated, then at the dtype's largest either way (past any clamp's bound, either side
    of any partner); bools drawn, then negated; ``seed``: the operand's own (two operands never draw alike)."""
    generator = torch.Generator(a.device).manual_seed(seed)
    if a.is_floating_point():
        scale = torch.exp2(torch.rand(a.shape, generator=generator, device=a.device, dtype=torch.float64) * 20 - 10)
        base = torch.randn(a.shape, generator=generator, device=a.device, dtype=torch.float64) * scale
        largest = base.sign() * torch.finfo(a.dtype).max
        draws = [base, -base, largest, -largest]
    elif a.dtype == torch.bool:
        drawn = torch.rand(a.shape, generator=generator, device=a.device) < 0.5
        draws = [drawn, ~drawn] * 2
    else:
        raise TypeError(f"no random stand-in for a {a.dtype} operand")
    return [torch.empty_like(a).copy_(values) for values in draws]


def _copied(func, args: tuple, kwargs: dict, x: torch.Tensor, outputs: list) -> dict[int, torch.dtype]:
    """The ``outputs`` (by index) that are operand ``x`` element for element cast to their dtype by the op's semantics:
    equal to it here and, with every tensor operand replaced by a random one, to ``x``'s stand-in on each draw
    (`_probes`; equal values alone can be chance: a maximum against a smaller tensor, an add of a zero init, an
    all-true mask, a clamp past them); never where the op draws randomness, takes another tensor than a float or bool
    one (indices, or an integer constant: no stand-in keeps them valid and drawn), or a draw changes its results'
    shapes."""
    tensors = [a for a in pytree.tree_leaves((args, kwargs)) if isinstance(a, torch.Tensor)]
    if (not x.is_floating_point() or torch.Tag.nondeterministic_seeded in func.tags
            or any(not (a.is_floating_point() or a.dtype == torch.bool) for a in tensors)):
        return {}
    candidates = [i for i, r in enumerate(outputs) if r.is_floating_point() and r.numel() == x.numel()
                  and _storage(r) != _storage(x) and torch.equal(r.reshape(-1), x.reshape(-1).to(r.dtype))]
    if not candidates:
        return {}
    probes = {id(a): _probes(a, seed) for seed, a in enumerate(tensors)}
    for draw in range(4):
        swapped_args, swapped_kwargs = pytree.tree_map(
            lambda a: probes[id(a)][draw] if isinstance(a, torch.Tensor) else a, (args, kwargs))
        again = [r for r in pytree.tree_leaves(func(*swapped_args, **swapped_kwargs))
                 if isinstance(r, torch.Tensor) and r.numel()]
        if [r.shape for r in again] != [r.shape for r in outputs]:
            return {}
        probe = probes[id(x)][draw].reshape(-1)
        candidates = [i for i in candidates if torch.equal(again[i].reshape(-1), probe.to(outputs[i].dtype))]
    return {i: outputs[i].dtype for i in candidates}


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

    def opened(path, *_) -> None:     # first of the hooks: theirs (a wrapper's) and the observer's make no node's calls
        made.inside += 1

    def before(path, module, args, kwargs) -> None:
        scopes.append((path, enter(("module", path), args)))
        made.inside += opaque(path) - 1

    def closing(path, *_) -> None:
        made.inside += 1 - opaque(path)

    def after(path, module, args, kwargs, output) -> None:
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
        handles += [module.register_forward_pre_hook(functools.partial(opened, path), prepend=True),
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
    for name, sites in found.passes.items():
        for site in sorted(sites):
            if made.made.get(site, {}) != found.made[site]:
                forward.unread.setdefault(name, f"{name}: the forward's torch calls at {site} are not the trace's "
                                                f"({sorted(getattr(f, '__name__', str(f)) for f in found.made[site])})")
    unseen = uses.unseen()
    for name, (value, storage, at) in taken.items():
        if unseen is not None:
            forward.unread.setdefault(name, f"{name}: {unseen}")
        forward.keep(name, value, set() if storage is None else uses.of(storage, at))
