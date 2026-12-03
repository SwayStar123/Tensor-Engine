"""The values a module's own eager forward gives nodes of its FX trace, observed at the calls the trace keeps as nodes:
a leaf module's (forward hooks) or an engine function's (patched where the trace's autowrap patches it, in the
globals of each module's forward). A call is told by its key (the module's path, or the function and the path of the
module calling it) and its order among that key's calls; a forward whose calls of a key are not the trace's count
leaves the nodes read there unread."""
from __future__ import annotations

import functools
import types
from collections import Counter
from collections.abc import Collection, Iterable, Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass, field

import torch
from torch import fx

from .frontend import _leaf_functions

OUT = "out"     # a call's output; any other slot is the index of a positional argument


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
    read there and their slot, ``counts`` each key's calls in the trace, ``unread`` why a node read has no point."""
    module: torch.nn.Module
    points: Mapping[tuple, list]
    counts: Mapping[tuple, int]
    unread: Mapping[str, str]


def observation(module: torch.nn.Module, raw: fx.GraphModule, canonical: fx.GraphModule,
                nodes: Iterable[str]) -> Observation:
    """The `Observation` of ``nodes`` of ``canonical`` (``module``'s canonical graph) on ``module``'s eager forward,
    by ``raw`` (its trace before the canonical rewrites, whose calls the forward makes; a node they keep keeps its
    value, `frontend.canonical_graph`): a node they made is unread; else its own call's output, or the first observed
    call reading it as a positional argument."""
    functions = {fn for _, _, fn in _bound(module)}
    order, counts = {}, Counter()
    for node in raw.graph.nodes:
        if (key := _key(node, functions)) is not None:
            order[node.name] = (key, counts[key])
            counts[key] += 1
    found = {n.name: n for n in raw.graph.nodes}
    points, unread = {}, {}
    for name in sorted(nodes):
        node = found.get(name)
        if node is None:
            unread[name] = f"{name}: the trace's rewrites made it, so no call of the forward gives it"
        elif name in order:
            points.setdefault(order[name], []).append((name, OUT))
        elif (reader := next((u for u in node.users if u.name in order and node in u.args), None)) is not None:
            points.setdefault(order[reader.name], []).append((name, reader.args.index(node)))
        else:
            unread[name] = (f"{name}: no call the trace keeps as a node (a leaf module's or an engine function's) "
                            "makes it or reads it as an argument, so the forward shows it to no observer")
    return Observation(module, points, dict(counts), unread)


@dataclass
class Forward:
    """One observed forward: each node's value as executed (detached), and why another node read has none."""
    values: dict[str, torch.Tensor] = field(default_factory=dict)
    unread: dict[str, str] = field(default_factory=dict)


@contextmanager
def observed(found: Observation) -> Iterator[Forward]:
    """Within it, one eager forward of ``found.module`` is observed into the yielded `Forward` (filled on leaving)."""
    forward = Forward(unread=dict(found.unread))
    calls, scopes = Counter(), []

    def keep(key, order, args, output=None, returned=False) -> None:
        for name, slot in found.points.get((key, order), ()):
            if (slot == OUT) == returned:
                value = output if returned else args[slot] if slot < len(args) else None
                if isinstance(value, torch.Tensor):
                    forward.values[name] = value.detach().clone()     # a later in-place op leaves it as seen
                else:
                    forward.unread[name] = f"{name}: the call observed there gave no tensor"

    def before(path, module, args, kwargs) -> None:
        key = ("module", path)
        scopes.append((path, calls[key]))
        calls[key] += 1
        keep(key, scopes[-1][1], args)

    def after(path, module, args, kwargs, output) -> None:
        _, order = scopes.pop()
        keep(("module", path), order, args, output, returned=True)

    def wrapped(fn):
        @functools.wraps(fn)
        def call(*args, **kwargs):
            key = ("function", scopes[-1][0] if scopes else "", fn)
            order = calls[key]
            calls[key] += 1
            keep(key, order, args)
            output = fn(*args, **kwargs)
            keep(key, order, args, output, returned=True)
            return output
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
        yield forward
    finally:
        for g, name, fn in patched:
            g[name] = fn
        for handle in handles:
            handle.remove()
    for (key, _), at in found.points.items():
        if calls[key] != found.counts[key]:
            what = key[1] if key[0] == "module" else f"{key[2].__name__} in {key[1] or 'the root'}"
            for name, _ in at:
                forward.values.pop(name, None)
                forward.unread[name] = (f"{name}: the forward made {calls[key]} calls of {what}, the trace "
                                        f"{found.counts[key]}")
