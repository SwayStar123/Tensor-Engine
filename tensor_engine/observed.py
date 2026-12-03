"""The values a module's own eager forward gives nodes of its FX trace, each read as the call consuming it receives and
uses it: an operand of a call the trace keeps as a node, a leaf module's (forward hooks) or an engine function's
(patched where the trace's autowrap patches it, in the globals of each module's forward). A call is told by its key
(the module's path, or the function and the path of the module calling it), its order among that key's calls and its
call site (the source line making it); a forward whose calls of a key differ from the trace's in count or sites, or
whose key repeats one site, leaves the nodes read there unread. Inside the call, an operand narrowed to a lower
precision (autocast, a mixed-precision wrapper) is read as narrowed; one used both as passed and narrowed is unread."""
from __future__ import annotations

import functools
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
from torch.utils._python_dispatch import TorchDispatchMode

from .frontend import _leaf_functions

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
    read there and their argument slots, ``sites`` each point's call site, ``counts`` each key's calls in the trace,
    ``unread`` why a node read has no point."""
    module: torch.nn.Module
    points: Mapping[tuple, list]
    sites: Mapping[tuple, tuple]
    counts: Mapping[tuple, int]
    unread: Mapping[str, str]


def observation(module: torch.nn.Module, raw: fx.GraphModule, consumers: Mapping[str, Collection[str]]) -> Observation:
    """The `Observation` of each node of ``consumers`` on ``module``'s eager forward, read as an operand of each of
    its consumers there, by ``raw`` (``module``'s trace before the canonical rewrites, whose calls the forward makes,
    with stack traces; a node they keep keeps its value, `frontend.canonical_graph`)."""
    functions = {fn for _, _, fn in _bound(module)}
    order, counts, sites = {}, Counter(), {}
    for node in raw.graph.nodes:
        if (key := _key(node, functions)) is not None:
            order[node.name] = (key, counts[key])
            sites[key, counts[key]] = _traced_site(node)
            counts[key] += 1
    repeated = {key for key in counts if len({sites[key, k] for k in range(counts[key])}) < counts[key]}
    found = {n.name: n for n in raw.graph.nodes}
    points, unread = {}, {}

    def refuse(name: str, why: str) -> None:
        unread[name] = f"{name}: {why}"
    for name, readers in sorted(consumers.items()):
        node = found.get(name)
        if node is None:
            refuse(name, "the trace's rewrites made it, so no call of the forward gives it")
            continue
        at = [(order.get(reader), found[reader]) for reader in sorted(readers) if reader in found]
        if not readers or len(at) < len(readers) or any(point is None for point, _ in at):
            refuse(name, "a call consuming it is no call the trace keeps as a node (a leaf module's or an engine "
                         "function's), so the operand it uses is shown to no observer")
        elif missing := [point[0] for point, _ in at if point[0] in repeated or sites[point] is None]:
            refuse(name, f"the trace's calls of {_named(missing[0])} share a call site or record none, so which "
                         "eager call is the traced one is not told")
        elif not all(node in reader.args for _, reader in at):
            refuse(name, "a call consuming it takes it as no positional argument")
        else:
            for point, reader in at:
                points.setdefault(point, []).append((name, reader.args.index(node)))
    return Observation(module, points, sites, dict(counts), unread)


def _named(key: tuple) -> str:
    return key[1] if key[0] == "module" else f"{key[2].__name__} in {key[1] or 'the root'}"


def _narrower(source: torch.dtype, target: torch.dtype) -> bool:
    """Whether a cast from ``source`` to ``target`` rounds floating values (a widening cast is exact)."""
    return (source.is_floating_point and target.is_floating_point
            and torch.finfo(target).eps > torch.finfo(source).eps)


WRITTEN = "written in place"


class _Uses(TorchDispatchMode):
    """Within it, how each operand of an open call (``open``: per call, {name: operand}) is used by the ops run while
    it is open: written in place (`WRITTEN`), narrowed (into a floating result of lower precision: its dtype) or read
    as passed (None); none while ``paused`` (the observer's own copies)."""

    def __init__(self) -> None:
        super().__init__()
        self.open: list[dict] = []
        self.uses: list[dict] = []      # per open call, {name: its uses}
        self.paused = False

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        out = func(*args, **kwargs)
        if self.open and not self.paused and not func.is_view:
            results = [r.dtype for r in pytree.tree_leaves(out) if isinstance(r, torch.Tensor) and r.is_floating_point()]
            named = {spec.name: spec for spec in func._schema.arguments}
            for spec, given in [*zip(func._schema.arguments, args), *((named[k], x) for k, x in kwargs.items())]:
                for x in given if isinstance(given, (list, tuple)) else (given,):
                    if type(x) is not torch.Tensor or x.numel() == 0:
                        continue
                    narrowed = [dtype for dtype in results if _narrower(x.dtype, dtype)]
                    use = (WRITTEN if spec.alias_info is not None and spec.alias_info.is_write
                           else max(narrowed, key=lambda dtype: torch.finfo(dtype).eps) if narrowed else None)
                    storage = x.untyped_storage().data_ptr()
                    for operands, uses in zip(self.open, self.uses):
                        for name, operand in operands.items():
                            if operand.untyped_storage().data_ptr() == storage:
                                uses.setdefault(name, set()).add(use)
        return out


@dataclass
class Forward:
    """One observed forward: each node's value as its consumers use it (detached), and why another node read has
    none."""
    values: dict[str, torch.Tensor] = field(default_factory=dict)
    unread: dict[str, str] = field(default_factory=dict)

    def refuse(self, name: str, why: str) -> None:
        self.values.pop(name, None)
        self.unread.setdefault(name, f"{name}: {why}")

    def keep(self, name: str, value, used: set | None) -> None:
        """Operand ``name`` as its call received it (``value``), as that call used it (``used``, `_Uses`)."""
        if name in self.unread:
            return
        used = used or {None}
        if not isinstance(value, torch.Tensor):
            self.refuse(name, "the call observed there gave no tensor")
        elif WRITTEN in used or len(used) > 1:
            self.refuse(name, f"the call consuming it used it as {sorted(map(str, used))} (None: as passed), so the "
                              "value its op reads is not told")
        else:
            value = value if (dtype := next(iter(used))) is None else value.to(dtype)
            known = self.values.get(name)
            if known is not None and (known.dtype != value.dtype or known.shape != value.shape
                                      or not torch.equal(known, value)):
                self.refuse(name, "its consumers used different values")
            else:
                self.values[name] = value


@contextmanager
def observed(found: Observation) -> Iterator[Forward]:
    """Within it, one eager forward of ``found.module`` is observed into the yielded `Forward` (filled on leaving)."""
    forward = Forward(unread=dict(found.unread))
    calls, scopes, uses = Counter(), [], _Uses()

    def enter(key, args) -> tuple:
        order, site = calls[key], _calling_site()
        calls[key] += 1
        if (expected := found.sites.get((key, order))) is not None and site != expected:
            for name, _ in found.points.get((key, order), ()):
                forward.refuse(name, f"the forward's call {order} of {_named(key)} is made at {site}, the trace's "
                                     f"at {expected}")
        at = {}
        for name, slot in found.points.get((key, order), ()):
            if slot < len(args):
                at[name] = args[slot]
            else:
                forward.refuse(name, f"the forward's call {order} of {_named(key)} passes it by keyword, the "
                                     "trace's positionally")
        uses.paused = True
        try:
            kept = {name: x.detach().clone() if isinstance(x, torch.Tensor) else x for name, x in at.items()}
        finally:
            uses.paused = False
        uses.open.append({name: x for name, x in at.items() if isinstance(x, torch.Tensor)})
        uses.uses.append({})
        return kept

    def leave(at) -> None:
        uses.open.pop()
        used = uses.uses.pop()
        for name, value in at.items():
            forward.keep(name, value, used.get(name))

    def before(path, module, args, kwargs) -> None:
        scopes.append((path, enter(("module", path), args)))

    def after(path, module, args, kwargs, output) -> None:
        leave(scopes.pop()[1])

    def wrapped(fn):
        @functools.wraps(fn)
        def call(*args, **kwargs):
            at = enter(("function", scopes[-1][0] if scopes else "", fn), args)
            try:
                return fn(*args, **kwargs)
            finally:
                leave(at)
        return call

    handles = []
    for path, module in found.module.named_modules():
        handles.append(module.register_forward_pre_hook(functools.partial(before, path), with_kwargs=True))
        handles.append(module.register_forward_hook(functools.partial(after, path), with_kwargs=True,
                                                    always_call=True))
    patched = _bound(found.module)
    wrappers = {fn: wrapped(fn) for _, _, fn in patched}
    try:
        for g, name, fn in patched:
            g[name] = wrappers[fn]
        with uses:
            yield forward
    finally:
        for g, name, fn in patched:
            g[name] = fn
        for handle in handles:
            handle.remove()
    for (key, _), at in found.points.items():
        if calls[key] != found.counts[key]:
            for name, _ in at:
                forward.values.pop(name, None)
                forward.unread[name] = (f"{name}: the forward made {calls[key]} calls of {_named(key)}, the trace "
                                        f"{found.counts[key]}")
