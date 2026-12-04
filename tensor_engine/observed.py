"""The values a module's own eager forward gives nodes of its FX trace, each taken once at a call the trace keeps as a
node (a leaf module's, by hooks; an engine function's, patched where autowrap patches it): the call making it, else its
first consumer. A node is read only as the contract in ``experiments/release/PROTOCOL.md`` ("Premise reads") states:
an op of the table (`READS`) reads it, through the very object taken or the table's views and one cast (`VIEWS`,
`CASTS`), unwritten (version counters); the forward's observed calls are the trace's, arguments included; and nothing
the observer cannot see happens (`EXPOSURES`, DLPack capsules, threads, raised calls, modes off, autocast's cast
cache)."""
from __future__ import annotations

import functools
import math
import os
import re
import sys
import threading
import types
from collections import Counter
from collections.abc import Callable, Collection, Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass, field
from numbers import Number

import torch
from torch import fx
from torch._prims_common import ELEMENTWISE_TYPE_PROMOTION_KIND, elementwise_dtypes
from torch.utils import _pytree as pytree
from torch.overrides import TorchFunctionMode, _get_current_function_mode_stack
from torch.utils._python_dispatch import (TorchDispatchMode, _get_current_dispatch_mode_stack,
                                          is_traceable_wrapper_subclass)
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
    passed: Mapping[tuple, list]        # point -> its arguments, by what made them (`_at_sites`)
    executors: Collection[str]          # modules whose forward runs other code than the trace's


EXPOSURES = {torch.Tensor.untyped_storage: "untyped_storage", torch.Tensor.storage: "storage",
             torch.Tensor.share_memory_: "share_memory_",
             torch.Tensor.data_ptr: "data_ptr", torch.Tensor.numpy: "numpy", torch.Tensor.__array__: "__array__",
             torch.Tensor.__cuda_array_interface__.__get__: "__cuda_array_interface__",
             torch.Tensor.data.__get__: ".data", torch.Tensor.data.__set__: ".data ="}
"""Torch functions handing a tensor's memory to code outside dispatch (a storage, an address, an array, an alias whose
writes move no version counter), or giving it other memory: their names."""


class _Calls(TorchFunctionMode):
    """Within it, each torch function or method the code calls outside an observed call or another's hook
    (``inside``: how many are running), by its node of the trace being run (``node``), else its call site, in order:
    the function and its arguments flattened (sequences, mappings, slices opened), each tensor as its shape, strides
    and what made it (a logged call by key and index; an observed call or an executor's, `mark`; the module's parameter
    or buffer, or the forward's input, by name or position, `bind`, `inputs`; None: none of these); and, anywhere, the
    `EXPOSURES` called (``exposed``) and the threads module hooks ran on (``threads``)."""

    def __init__(self) -> None:
        super().__init__()
        self.made: dict[object, list] = {}
        self.inside = 0
        self.node: str | None = None
        self.by = WeakTensorKeyDictionary()
        self.exposed: set[str] = set()
        self.threads = {threading.get_ident()}
        self.devices: set[str] = set()      # of the parameters taken
        self.autocast: set[str] = set()     # of those, where a call ran under autocast with its cast cache

    def bind(self, module: torch.nn.Module) -> None:
        for name, tensor in [*module.named_parameters(remove_duplicate=False), *module.named_buffers()]:
            self.by[tensor] = ("attr", name)

    def inputs(self, given) -> None:
        self._at([(leaf, ("input", k)) for k, leaf in enumerate(pytree.tree_leaves(given))
                  if isinstance(leaf, torch.Tensor)])

    def _at(self, made: list) -> None:
        """Each (tensor, maker) of ``made``; a tensor at several positions by none (which one is meant is not told)."""
        seen = Counter(id(r) for r, _ in made)
        for r, maker in made:
            self.by[r] = maker if seen[id(r)] == 1 else None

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
        if func in EXPOSURES:
            self.exposed.add(EXPOSURES[func])
        if torch.is_autocast_cache_enabled():
            self.autocast |= {device for device in self.devices if torch.is_autocast_enabled(device)}
        leaves = None if self.inside else self.leaves((args, kwargs))    # as passed: an in-place call relays them
        out = func(*args, **kwargs)
        if leaves is not None:
            calls = self.made.setdefault(key := self.node or _calling_site(), [])
            calls.append((func, leaves))
            self.mark(out, (key, len(calls) - 1))
        return out

    def mark(self, out, maker: tuple) -> None:
        """``out``'s tensors as made by ``maker`` (a logged call; ("call", an observed call's point); ("executor", its
        path, its call)), each with its position among them."""
        self._at([(r, (*maker, i)) for i, r in enumerate(r for r in pytree.tree_leaves(out)
                                                          if isinstance(r, torch.Tensor))])


def _at_sites(made: dict, site_of) -> tuple[dict[tuple, list], Callable]:
    """``made`` (`_Calls.made`) per call site (``site_of`` a key's; keys of one site in their order), each tensor by
    what made it: an observed call's or executor's (`_Calls.mark`), a parameter's or input's (`_Calls.bind`), a logged
    call's site and index there (None: none of these); and the function so naming a leaf of `_Calls.leaves`."""
    offsets, found = {}, {}
    for key, calls in made.items():
        offsets[key] = (site := site_of(key), len(found.setdefault(site, [])))
        found[site] += calls

    def producer(by):
        if by is None or by[0] in ("call", "executor", "attr", "input"):
            return by
        site, start = offsets.get(by[0], (None, 0))
        return None if site is None else (site, start + by[1], by[2])

    def lineage(leaf):
        return (*leaf[:3], producer(leaf[3])) if _tensor(leaf) else leaf
    return {site: [(func, [lineage(leaf) for leaf in leaves]) for func, leaves in calls]
            for site, calls in found.items()}, lineage


def _tensor(leaf) -> bool:
    """Whether a leaf `_Calls.leaves` flattened is a tensor's."""
    return isinstance(leaf, tuple) and len(leaf) == 4 and leaf[0] == "tensor"


def _escaping(raw: fx.GraphModule, executors: Collection[str]) -> dict[str, tuple]:
    """The node of an executor's call that its caller uses, where it is the call's one (the k-th call of each: its
    nodes run together); a call whose caller uses several gives none (which output each is, is not told)."""
    calls, executed, last = {}, Counter(), None
    for node in raw.graph.nodes:
        executor = _executor(node, executors)
        if executor is not None and executor != last:
            executed[executor] += 1
        last = executor
        if executor is not None and any(_executor(user, executors) != executor for user in node.users):
            calls.setdefault((executor, executed[executor] - 1), []).append(node.name)
    return {name: ("executor", *call) for call, (name, *others) in calls.items() if not others}


def _traced_calls(module: torch.nn.Module, raw: fx.GraphModule, inputs: tuple, points: Mapping[str, tuple],
                  executors: Collection[str]) -> tuple[dict[str, list], dict[tuple, list]]:
    """Each node's torch calls when ``raw`` runs on ``inputs`` (`_Calls.made`; ``module``'s state kept), a node of
    ``points`` (an observed call's) making its value, an executor's giving its output (`_escaping`); and each point's
    arguments as `_Calls.leaves`."""
    calls, escaping, arguments = _Calls(), _escaping(raw, executors), {}
    calls.bind(module)
    calls.inputs(inputs)

    class Run(fx.Interpreter):
        def run_node(self, node):
            calls.node = node.name
            if node.name in points:
                arguments[points[node.name]] = calls.leaves(self.fetch_args_kwargs_from_env(node))
            out = super().run_node(node)
            if node.name in points:
                calls.mark(out, ("call", points[node.name]))
            if node.name in escaping:
                calls.mark(out, escaping[node.name])
            return out
    with torch.no_grad(), _state_restored(module), calls:
        Run(raw).run(*inputs)
    return calls.made, arguments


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
    (traced, arguments), through = _traced_calls(module, raw, inputs, order, executors), {}
    for node in raw.graph.nodes:
        if node.name in traced and node.name not in order and _executor(node, executors) is None:
            through[node.name] = _traced_site(node)
    made, lineage = _at_sites({name: traced[name] for name in through}, through.get)
    found = {n.name: n for n in raw.graph.nodes}
    points, unread, passes, passed = {}, {}, {}, {}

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
        elif any(_tensor(leaf) and leaf[3] is None for site in calls for _, leaves in made[site] for leaf in leaves):
            refuse(name, "a torch call its value passes through takes a tensor no call, parameter or input of the "
                         "trace made, so the forward's is not told")
        elif not _made(given := [lineage(leaf) for leaf in arguments[point]]):
            refuse(name, f"no call, parameter or input of the trace with a call site makes a tensor passed to "
                         f"{_named(point[0])} there, so whether the forward passes the trace's is not told")
        else:
            points.setdefault(point, []).append((name, taken[1]))
            passes[name] = calls
            passed[point] = given
    return Observation(module, points, sites, dict(counts), unread, made, passes, passed, frozenset(executors))


def _made(leaves: list) -> bool:
    """Whether every tensor of ``leaves`` (`_at_sites`'s) is made by a call with a site, a parameter or an input."""
    return all(leaf[3] is not None for leaf in leaves if _tensor(leaf))


def _executor(node: fx.Node, modules: Collection[str]) -> str | None:
    """The outermost of ``modules`` whose forward makes ``node``'s call (None: none)."""
    stack = node.meta.get("nn_module_stack") or {}
    return next((path for path, _ in stack.values() if path in modules), None)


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
UNVERSIONED = "an inference tensor, whose writes no version counter tells"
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


def _memory(x: torch.Tensor) -> tuple:
    """The span of addresses of ``x``'s storage, read with torch functions off (the observer's own, no exposure);
    (None, None) where it has no strided storage (it may hold any memory)."""
    if x.layout != torch.strided or x.is_meta:
        return None, None
    with torch._C.DisableTorchFunction():
        storage = x.untyped_storage()
        return storage.data_ptr(), storage.data_ptr() + storage.nbytes()


def _same_bytes(a: torch.Tensor, b: torch.Tensor) -> bool:
    """Whether ``a`` and ``b`` hold the same bytes (NaNs and signed zeros told by their bits)."""
    with torch._C.DisableTorchFunction():
        a, b = (t.resolve_neg().resolve_conj() for t in (a, b))     # the values the bits stand for
        a, b = (torch.view_as_real(t) if t.is_complex() else t for t in (a, b))
        bits = {1: torch.uint8, 2: torch.int16, 4: torch.int32, 8: torch.int64}[a.element_size()]
        return torch.equal(a.view(bits), b.view(bits))


def _versioned(x: torch.Tensor) -> int | None:
    """``x``'s version counter (None: an inference tensor, which keeps none)."""
    return None if x.is_inference() else x._version


_aten = torch.ops.aten
VIEWS = {_aten.view.default, _aten.unsqueeze.default}
"""Views of their ``self`` as it is: each call's result a new object made of it."""
CASTS = {_aten._to_copy.default}
"""Copies of their ``self`` at the result's dtype, a new object (refused where ``non_blocking``: its result can be read
before the copy lands)."""
READS = {_aten._softmax.default: False, _aten.mul.Tensor: True, _aten.pow.Tensor_Scalar: True}
"""Ops computing on each operand at its own dtype (False) or at their promoted dtype (True), in IEEE arithmetic
whatever the backend's precision settings (none is a matmul or convolution, which TF32 and BF16 kernels round). Each
loads every element of its operands, but an op giving no element or a power of 0 loads none (`_Uses._use`)."""
TABLE = VIEWS | CASTS | READS.keys()     # functional overloads: none writes an operand


def _arguments(func, args, kwargs) -> dict:
    return {**{spec.name: x for spec, x in zip(func._schema.arguments, args)}, **kwargs}


def _promoted(x: torch.Tensor, args, kwargs) -> tuple | str:
    """The cast reading ``x`` at its op's common dtype by type promotion over its tensor and number arguments: an
    integer's cast to it; a float's none where promotion keeps it (else not known: a zero-dim operand promoted to a
    dimensioned one's narrower dtype)."""
    operands = [a for a in pytree.tree_leaves((args, kwargs)) if isinstance(a, (torch.Tensor, Number))
                and not isinstance(a, bool)]
    _, common = elementwise_dtypes(*operands, type_promotion_kind=ELEMENTWISE_TYPE_PROMOTION_KIND.DEFAULT)
    if x.dtype.is_floating_point or x.dtype.is_complex:
        return () if _rounding(x.dtype, common) is None else f"promoted to {common}"
    return common,


def _effect(source: torch.dtype, casts: tuple):
    """What reading a ``source`` value through ``casts`` (dtypes) reads: None, its values; a dtype, their one rounding
    there; `LOSSY`, more than one change, or another (`_rounding`)."""
    current, rounded = source, []
    for dtype in casts:
        change = _rounding(current, dtype)
        if change == LOSSY:
            return LOSSY
        rounded += [] if change is None else [change]
        current = dtype
    return LOSSY if len(rounded) > 1 else rounded[0] if rounded else None


class _Uses(TorchDispatchMode):
    """Within it, how the ops run use each value taken (`take`) and the objects made of it, per call, by the views and
    one cast of the table (`VIEWS`, `CASTS`): each use the casts it is read through (`READS`), else why it is not read
    (an op outside the table, a second cast, an operand written since it was made: its version counter moved). While
    ``paused`` (the observer's own copies) no op counts."""

    def __init__(self) -> None:
        super().__init__()
        self.made = WeakTensorKeyDictionary()    # object -> (its version when made, [(its value's uses, casts)])
        self.opaque: set[str] = set()      # ops run on a tensor with no storage of its own
        self.aliased: set[str] = set()     # ops changing a taken tensor's memory, its version counter unmoved
        self.taken = WeakTensorKeyDictionary()     # taken tensor -> (its storage's memory, its version, its bytes)
        self.writing: list[tuple] = []     # (taken tensor, op) of the last op touching its memory
        self.paused = False

    def watch(self, x: torch.Tensor, copy: torch.Tensor) -> None:
        """Refuse a change of ``x``'s memory (``copy``: its bytes as taken) by an op touching it while its version
        counter is unmoved: an alias counting its own (``set_``, DLPack), an op whose schema omits the write. Taken
        again, it keeps its first copy."""
        self.settle()
        if x not in self.taken:
            self.taken[x] = (_memory(x), _versioned(x), copy)

    def take(self, x: torch.Tensor, uses: set, casts: tuple = ()) -> None:
        """Log ``x``'s uses into ``uses``, its value read through ``casts``."""
        version, chains = self.made.get(x, (_versioned(x), []))
        self.made[x] = (version, [*chains, (uses, casts)])

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        if self.paused:
            return func(*args, **kwargs)
        self.settle()
        named = {spec.name: spec for spec in func._schema.arguments}
        passed = [(spec.name, x) for spec, given in [*zip(func._schema.arguments, args),
                                                     *((named[k], x) for k, x in kwargs.items())]
                  for x in (given if isinstance(given, (list, tuple)) else (given,)) if isinstance(x, torch.Tensor)]
        known = [(name, x, self.made[x]) for name, x in passed if x in self.made]
        written = [UNVERSIONED if version is None else WRITTEN if _versioned(x) != version else None
                   for _, x, (version, _) in known]
        touched = [] if func in TABLE else [_memory(x) for _, x in passed if not is_traceable_wrapper_subclass(x)]
        self.writing = [(x, str(func)) for x, ((lo, hi), _, _) in self.taken.items()
                        if any(start is None or lo < end and start < hi for start, end in touched)]
        out = func(*args, **kwargs)
        outputs = [r for r in pytree.tree_leaves(out) if isinstance(r, torch.Tensor)]
        if any(map(is_traceable_wrapper_subclass, (*(x for _, x in passed), *outputs))):
            self.opaque.add(str(func))
            return out
        for (name, x, (_, chains)), stale in zip(known, written):
            for uses, casts in chains:
                use = stale or self._use(func, args, kwargs, name, x, outputs, casts)
                if isinstance(use, str) or use[0] == "read":
                    uses.add(use if isinstance(use, str) else use[1])
                else:
                    for r in outputs:
                        self.take(r, uses, use[1])
        return out

    @staticmethod
    def _use(func, args, kwargs, name, x, outputs, casts) -> tuple | str:
        """How ``func`` uses its operand ``x`` (passed as ``name``), read through ``casts``: ("made", casts) where its
        result is made of it, ("read", casts) where it computes on it, else why it is not read."""
        if func in VIEWS and name == "self":
            return "made", casts
        if func in CASTS and name == "self":
            if casts:
                return "cast twice"
            if _arguments(func, args, kwargs).get("non_blocking"):
                return "copied without blocking"
            return "made", (outputs[0].dtype,)
        if func in READS:
            if any(r.numel() == 0 for r in outputs):
                return f"{func} gave no element, so loaded none of it"
            if func is _aten.pow.Tensor_Scalar and _arguments(func, args, kwargs)["exponent"] == 0:
                return f"{func} to the power 0, which loads no operand (it fills ones)"
            cast = _promoted(x, args, kwargs) if READS[func] else ()
            return cast if isinstance(cast, str) else ("read", casts + cast)
        return f"used by {func}, outside the table"

    def settle(self) -> None:
        """Note the last op touching a taken tensor's memory where it changed with its version counter unmoved (a
        counter moves once the op returns, so this runs at the next op)."""
        paused, self.paused = self.paused, True
        try:
            for x, func in self.writing:
                if x in self.taken and _versioned(x) == self.taken[x][1] and not _same_bytes(x, self.taken[x][2]):
                    self.aliased.add(func)
                    del self.taken[x]
        finally:
            self.paused = paused
        self.writing = []

    def unseen(self) -> str | None:
        """Why some use in the forward is not seen (None: every one is)."""
        self.settle()
        if self.opaque:
            return f"ops ran on tensors with no storage of their own (a wrapper subclass): {sorted(self.opaque)}"
        return None


def _passed(given) -> tuple:
    """What a caller passes or a forward gives (``given``) as the first hook sees it: each leaf with its version."""
    leaves, structure = pytree.tree_flatten(given)
    return [(leaf, _versioned(leaf) if isinstance(leaf, torch.Tensor) else None) for leaf in leaves], structure


def _delivers(given, passed: list, structure) -> bool:
    """Whether ``given`` is what was ``passed`` (`_passed`): alike in structure, each tensor the very object passed,
    unwritten since (its version counter unmoved; an inference tensor keeps none), each other leaf equal."""
    leaves, delivered = pytree.tree_flatten(given)
    if delivered != structure:
        return False
    for (a, version), b in zip(passed, leaves):
        if isinstance(a, torch.Tensor):
            if b is not a or version is None or _versioned(b) != version:
                return False
        elif type(a) is not type(b) or (a is not b and a != b):
            return False
    return True


@dataclass
class Forward:
    """One observed forward: each node's value as its uses read it (detached), and why another node read has none."""
    values: dict[str, torch.Tensor] = field(default_factory=dict)
    unread: dict[str, str] = field(default_factory=dict)

    def keep(self, name: str, value, used: set) -> None:
        """Node ``name`` as taken (``value``), as the forward's ``used`` (`_Uses`) read it (`_effect`)."""
        if name in self.unread:
            return
        if not isinstance(value, torch.Tensor):
            self.unread[name] = f"{name}: the call observed there gave no tensor"
            return
        if not used:
            self.unread[name] = f"{name}: no op of the table (`READS`) read it"
            return
        effects = {use if isinstance(use, str) else _effect(value.dtype, use) for use in used}
        if len(effects) > 1 or isinstance(effect := next(iter(effects)), str):
            self.unread[name] = (f"{name}: the forward used it as {sorted(map(str, effects))} (None: its values), so "
                                 "the value its ops read is not told")
        else:
            self.values[name] = value if effect is None else value.to(effect)


_CAPSULES = {id(f): f.__name__ for f in (torch._C._to_dlpack, torch._C._to_dlpack_versioned)}
"""The builtins making a DLPack capsule (`Tensor.__dlpack__` included), by id (a callable may be unhashable): no torch
function sees them, so their calls from Python code are watched (`_capsules`); C calling them (an extension, a
``functools.partial`` or ``map`` of one) is not seen."""


@contextmanager
def _capsules(exposed: set) -> Iterator[None]:
    """Adds to ``exposed`` each `_CAPSULES` builtin Python code calls, in any thread, however it is bound."""
    for tool in (3, 4):     # the ids sys.monitoring leaves unassigned (debugger, coverage, profiler, optimizer: 0-2, 5)
        try:
            sys.monitoring.use_tool_id(tool, "tensor_engine.observed")
            break
        except ValueError:
            continue
    else:
        raise RuntimeError("sys.monitoring tool ids 3 and 4 are taken: no watch for DLPack capsules")

    def called(code, offset, fn, arg):
        if id(fn) in _CAPSULES:
            exposed.add(_CAPSULES[id(fn)])

    try:
        sys.monitoring.register_callback(tool, sys.monitoring.events.CALL, called)
        sys.monitoring.set_events(tool, sys.monitoring.events.CALL)
        yield
    finally:
        sys.monitoring.set_events(tool, 0)
        sys.monitoring.register_callback(tool, sys.monitoring.events.CALL, None)
        sys.monitoring.free_tool_id(tool)


def _global_hooks() -> bool:
    return bool(torch.nn.modules.module._global_forward_pre_hooks or torch.nn.modules.module._global_forward_hooks)


_ONE = threading.Lock()     # held by the open observed forward: its leaf functions are patched module-wide


@contextmanager
def observed(found: Observation) -> Iterator[Forward]:
    """Within it, one eager forward of ``found.module`` is observed into the yielded `Forward` (filled on leaving)."""
    if not _ONE.acquire(blocking=False):
        raise RuntimeError("another observed forward is open: one at a time patches its leaf functions")
    try:
        with _observe(found) as forward:
            yield forward
    finally:
        _ONE.release()


@contextmanager
def _observe(found: Observation) -> Iterator[Forward]:
    forward = Forward(unread=dict(found.unread))
    calls, scopes, uses, taken, made, entered, parameters = Counter(), [], _Uses(), {}, _Calls(), {}, {}
    passing, replaced, blind, broken = [], [], [], []    # what each caller passes or forward gives; where not
    hooked = _global_hooks()
    made.bind(found.module)

    def take(point, given, output: bool) -> None:
        """The nodes ``found`` takes at ``point`` from its operands or ``output`` (``given``: slot -> what the call
        passed or gave)."""
        for name, slot in found.points.get(point, ()):
            if (slot is None) != output:
                continue
            if slot not in given:
                forward.unread.setdefault(name, f"{name}: the forward's call {point[1]} of {_named(point[0])} passes "
                                                "it by keyword, the trace's positionally")
            elif isinstance(x := given[slot], torch.Tensor) and is_traceable_wrapper_subclass(x):
                forward.unread.setdefault(name, f"{name}: a wrapper subclass, with no storage of its own")
            elif isinstance(x, torch.Tensor) and x.is_inference():
                forward.unread.setdefault(name, f"{name}: {UNVERSIONED}")
            elif isinstance(x, torch.Tensor) and _memory(x)[0] is None:
                forward.unread.setdefault(name, f"{name}: a tensor with no strided storage, whose writes are not told")
            elif isinstance(x, torch.Tensor):
                if x.is_leaf and x.requires_grad and torch.amp.is_autocast_available(x.device.type):
                    parameters[name] = x.device.type
                    made.devices.add(x.device.type)
                uses.paused = True
                try:
                    taken[name] = (x.detach().clone(), set())
                finally:
                    uses.paused = False
                uses.take(x, taken[name][1])
                uses.watch(x, taken[name][0])
            else:
                taken[name] = (x, set())

    def watched(path) -> None:
        """Whether the observers see the forward's calls at a hook of ``path``'s (its thread, both modes on)."""
        made.threads.add(threading.get_ident())
        if not (uses in _get_current_dispatch_mode_stack() and made in _get_current_function_mode_stack()
                and torch._C._is_torch_function_mode_enabled()):
            blind.append(path)

    def enter(key, args, kwargs) -> tuple:
        point, site = (key, calls[key]), _calling_site()
        calls[key] += 1
        if (expected := found.sites.get(point)) is not None and site != expected:
            for name, _ in found.points.get(point, ()):
                forward.unread.setdefault(name, f"{name}: the forward's call {point[1]} of {_named(key)} is made at "
                                                f"{site}, the trace's at {expected}")
        entered[point] = made.leaves((args, kwargs))
        take(point, dict(enumerate(args)), False)
        return point

    def leave(point, output) -> None:
        take(point, {None: output}, True)
        if point[0] in found.counts:    # a call the trace keeps as a node
            made.mark(output, ("call", point))

    def opaque(path) -> bool:
        return ("module", path) in found.counts or path in found.executors    # its calls are no node's

    def delivered(path, given) -> None:     # by the hooks between the observer's: theirs (a wrapper's)
        if not _delivers(given, *passing.pop()):
            replaced.append(path)

    def opened(module, args, kwargs) -> None:    # first of the hooks: theirs (a wrapper's) make no node's calls
        made.inside += 1
        passing.append(_passed((args, kwargs)))

    def before(path, module, args, kwargs) -> None:
        delivered(path, (args, kwargs))
        watched(path)
        if not scopes:
            made.inputs((args, kwargs))
        scopes.append((path, enter(("module", path), args, kwargs)))
        made.inside += opaque(path) - 1

    def closing(path, module, args, output) -> None:
        made.inside += 1 - opaque(path)
        passing.append(_passed(output))

    def after(path, module, args, kwargs, output) -> None:
        delivered(path, output)
        watched(path)
        scope, point = scopes.pop()
        if scope != path:   # a call inside raised, and its caller went on
            broken.append(scope)
        leave(point, output)
        if path in found.executors and isinstance(output, torch.Tensor):   # its position in a tuple, the trace's not
            made.mark(output, ("executor", path, point[1]))
        made.inside -= 1

    def wrapped(fn):
        @functools.wraps(fn)
        def call(*args, **kwargs):
            made.inside += 1
            key = ("function", scopes[-1][0] if scopes else "", fn)
            try:
                watched(key[1])
                point = enter(key, args, kwargs)
                out = fn(*args, **kwargs)
                leave(point, out)
            except BaseException:
                broken.append(_named(key))
                raise
            finally:
                made.inside -= 1
            return out
        return call

    patched, handles = _bound(found.module), []
    wrappers = {fn: wrapped(fn) for _, _, fn in patched}
    try:
        for path, module in found.module.named_modules():
            handles += [module.register_forward_pre_hook(opened, prepend=True, with_kwargs=True),
                        module.register_forward_pre_hook(functools.partial(before, path), with_kwargs=True),
                        module.register_forward_hook(functools.partial(closing, path), prepend=True),
                        module.register_forward_hook(functools.partial(after, path), with_kwargs=True)]
        for g, name, fn in patched:
            g[name] = wrappers[fn]
        with uses, made, _capsules(made.exposed):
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
    eager, lineage = _at_sites(made.made, lambda site: site)
    for name, sites in found.passes.items():
        for site in sorted(sites):
            if eager.get(site, []) != found.made[site]:
                forward.unread.setdefault(name, f"{name}: the forward's torch calls at {site} are not the trace's "
                                                f"({[getattr(f, '__name__', str(f)) for f, _ in found.made[site]]})")
    for (key, k), at in found.points.items():
        if [lineage(leaf) for leaf in entered.get((key, k), [])] != found.passed[key, k]:
            for name, _ in at:
                forward.unread.setdefault(name, f"{name}: the forward's call {k} of {_named(key)} is passed other "
                                                "arguments than the trace's (by what made them)")
    unseen = uses.unseen()
    if unseen is None and (broken or scopes):
        unseen = f"calls raised inside the forward, and their callers went on: {sorted({*broken, *dict(scopes)})}"
    if unseen is None and replaced:
        unseen = (f"hooks delivered other operands than their callers', or ones no version counter tells unwritten, "
                  f"to {sorted(set(replaced))}")
    if unseen is None and made.exposed:
        unseen = f"the forward exposed memory outside dispatch: {sorted(made.exposed)}"
    if unseen is None and uses.aliased:
        unseen = f"ops changed a taken value's memory, its version counter unmoved: {sorted(uses.aliased)}"
    if unseen is None and len(made.threads) > 1:
        unseen = "modules ran on another thread, whose ops are not seen"
    if unseen is None and blind:
        unseen = f"the observers' modes were off at hooks of {sorted(set(blind))}"
    if unseen is None and (hooked or _global_hooks()):
        unseen = "global module hooks ran before the observer's"
    for name in sorted({name for at in found.points.values() for name, _ in at}):
        if unseen is not None:      # the cause of any other reason
            forward.unread[name] = f"{name}: {unseen}"
        elif name not in taken:
            forward.unread.setdefault(name, f"{name}: no call of the forward gave it")
    for name, device in parameters.items():
        if device in made.autocast:
            forward.unread.setdefault(name, f"{name}: a parameter under autocast, whose ops can read a cast it cached")
    for name, (value, used) in taken.items():
        forward.keep(name, value, used)
