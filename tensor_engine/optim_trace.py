"""A torch optimizer's own step as a term (`trace`): its ``step`` run on one probe parameter, traced to Core ATen
(`aten_lowering.lower`'s table) and read by `aten_lowering.to_term`, the calculus the model's ops are read in.

Symbolic in the trace: the parameter, its gradient, every state entry (the step count among them) and every nonzero
float setting of the group (a 0-dim traced tensor, which torch reads where it reads a number). Torch's stock
classes keep their step count a tensor only where `torch.compiler.is_compiling()`, which the trace sets; ``foreach``,
``fused`` and ``capturable`` change how a step is computed, not what it is, and are set to the per-tensor path.
A Python branch on settings alone is taken at the group's values (the reading is the group's); one that reads the
parameter, the gradient or the state is refused, as is a step that reads or writes anything but its own parameter's
state and tensors (`_probing`, `_alone`)."""
from __future__ import annotations

import collections
import contextlib
from dataclasses import dataclass

import torch
from torch.fx.experimental.proxy_tensor import make_fx
from torch.overrides import TorchFunctionMode
import torch.utils._pytree as pytree
from torch.utils._python_dispatch import _disable_current_modes

from . import aten_lowering
from .defn import term
from .errors import FrontendError
from .exponents import Mono
from .graph import Dim

PROBE = (3, 5)      # the probe matrix's (fan-out, fan-in) extents: distinct, so a trace tells its axes apart
ROWS, COLS = (term.feature(Dim(name, Mono.of(**{name: 1}), size)) for name, size in zip(("fan_out", "fan_in"), PROBE))
PER_STEP = {"foreach": False, "fused": False, "capturable": True}      # how a step is computed, not what it is
PARAM, GRAD, OTHER = "param", "grad", "another parameter"
BESIDE = (2, 7)     # the group's second probe: a step reading it steps no parameter by its own history alone
SCALED = {"alpha": ("add", "add_", "sub", "sub_"), "value": ("addcmul", "addcmul_", "addcdiv", "addcdiv_")}


class _Shadow(TorchFunctionMode):
    """The step's concrete run beside its trace: each traced tensor's value at the group's settings (``real``) and
    the leaves it is a function of (``reads``), so a Python branch on a traced value is taken as the optimizer takes
    it and recorded, and a 0-dim traced tensor stands in for the Python number it is."""

    def __init__(self, log: list):
        super().__init__()
        self.real, self.reads, self.log = {}, {}, log

    def bind(self, traced, real, name: str):
        self.real[id(traced)] = (traced, real)
        self.reads[id(traced)] = frozenset({name})
        return traced

    def _tracked(self, value) -> bool:
        return isinstance(value, torch.Tensor) and id(value) in self.real

    def __torch_function__(self, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        tracked = [a for a in pytree.tree_leaves((args, kwargs)) if self._tracked(a)]
        if not tracked:
            return func(*args, **kwargs)
        reads = frozenset().union(*(self.reads[id(a)] for a in tracked))
        if func is torch.Tensor.__bool__:
            held = bool(self.real[id(args[0])][1])
            self.log.append((reads, f"a branch on {', '.join(sorted(reads))} taken {held}"))
            return held
        if func in (torch.Tensor.__float__, torch.Tensor.__int__, torch.Tensor.__index__):
            raise FrontendError(f"its step reads {', '.join(sorted(reads))} as a Python number (float(), math.*): the "
                                "value would be fixed at this trace's; compute it with ** or torch functions")
        if func is torch.Tensor.item:
            return args[0]
        if func in (torch.addmm, torch.Tensor.addmm) and any(self._tracked(kwargs.get(k)) for k in ("beta", "alpha")):
            return kwargs.get("beta", 1) * args[0] + kwargs.get("alpha", 1) * torch.mm(args[1], args[2])
        # a traced number scaling an operand (add's alpha, addcmul's and addcdiv's value) multiplies it
        for scale, scaling in SCALED.items():
            if self._tracked(kwargs.get(scale)) and len(args) >= 2 and getattr(func, "__name__", None) in scaling:
                kwargs = dict(kwargs)
                return func(args[0], args[1] * kwargs.pop(scale), *args[2:], **kwargs)
        out = func(*args, **kwargs)
        with _disable_current_modes():      # the concrete run is not part of the trace
            real_args, real_kwargs = pytree.tree_map_only(
                torch.Tensor, lambda a: self.real[id(a)][1] if self._tracked(a) else a, (args, kwargs))
            real = func(*real_args, **real_kwargs)
        for traced, value in zip(pytree.tree_leaves(out), pytree.tree_leaves(real)):
            if isinstance(traced, torch.Tensor):
                self.real[id(traced)] = (traced, value)
                self.reads[id(traced)] = self.reads.get(id(traced), frozenset()) | reads
        return out


@contextlib.contextmanager
def _compiling():
    previous = torch.compiler._is_compiling_flag
    torch.compiler._is_compiling_flag = True
    try:
        yield
    finally:
        torch.compiler._is_compiling_flag = previous


@dataclass(frozen=True)
class Leaf:
    """One symbolic input of a traced step. ``kind``: `PARAM`, `GRAD`, ``"state"`` or ``"setting"``; ``name``: the
    state key, or the group key (``betas.0`` for an entry of a tuple); ``value``: a setting's value in the group, a
    value in the group."""
    kind: str
    name: str
    value: object = None


@dataclass(frozen=True)
class Trace:
    """A step as terms over ``leaves`` (`term.Input` ``k`` is ``leaves[k]``): ``outputs`` the parameter's new value,
    then each state entry's in ``leaves``' order. ``first``: the same from the empty state (the step that creates
    it), over the parameter, gradient and settings."""
    leaves: tuple[Leaf, ...]
    outputs: tuple[term.Term, ...]
    first: tuple[term.Term, ...]
    shape: tuple[int, ...] = PROBE

    def state(self) -> tuple[int, ...]:
        return tuple(k for k, leaf in enumerate(self.leaves) if leaf.kind == "state")


def _settings(group: dict) -> dict[str, float]:
    """The group's symbolic settings: every nonzero float, a tuple's entries each its own. A zero is the feature
    switched off and an int a count; both stay literal."""
    found = {}
    for key, value in group.items():
        entries = enumerate(value) if isinstance(value, (tuple, list)) else ((None, value),)
        for index, entry in entries:
            if isinstance(entry, torch.Tensor) and entry.ndim == 0 and entry.is_floating_point():
                entry = entry.item()
            if isinstance(entry, float) and entry:
                found[key if index is None else f"{key}.{index}"] = entry
    return found


def _held(optimizer) -> dict:
    """What ``optimizer`` holds beside its groups and state, by identity (a number, a string or None by value)."""
    return {key: (value,) if isinstance(value, (int, float, str, type(None))) else id(value)
            for key, value in vars(optimizer).items() if key not in ("param_groups", "state")}


@contextlib.contextmanager
def _probing(optimizer: torch.optim.Optimizer, group: dict, settings: dict, probes, summed: bool = False):
    """``optimizer`` itself holding only ``probes`` in a copy of ``group`` at ``settings``, with empty state, then
    restored: what its ``step`` executes then (hooks, a ``step`` replaced on the instance) is what it executes in
    training, which a copy's might not be. Refused where the step writes anything but the probes and their state
    (the group, the optimizer's attributes, other state keys, the optimizer's own parameters, by their version and
    with ``summed`` their sums: a write through ``.data`` moves no version): memory the trace does not carry."""
    own = dict(group) | {key: value for key, value in PER_STEP.items() if key in group} | {"params": list(probes)}
    for name, value in settings.items():
        key, _, index = name.partition(".")
        if index:
            own[key] = tuple(value if k == int(index) else entry for k, entry in enumerate(own[key]))
        else:
            own[key] = value
    start, attributes = dict(own), _held(optimizer)
    def marks():
        return [(param._version, float(param.detach().sum()) if summed else None)
                for held in groups for param in held["params"]]

    groups, state = optimizer.param_groups, optimizer.state
    params = marks()
    optimizer.param_groups, optimizer.state = [own], collections.defaultdict(dict)
    try:
        yield optimizer.state[probes[0]]
        written = [what for what, changed in (
            ("its param group", own.keys() != start.keys() or any(own[key] is not start[key] for key in own)),
            ("its own attributes", _held(optimizer) != attributes),
            ("state beside its parameters'", any(all(key is not probe for probe in probes)
                                                 for key in optimizer.state)),
            ("the optimizer's parameters themselves (changed by this probe step)",
             marks() != params)) if changed]
    finally:
        optimizer.param_groups, optimizer.state = groups, state
        vars(optimizer).update({key: value[0] for key, value in attributes.items() if isinstance(value, tuple)})
    if written:
        raise FrontendError(f"its step writes {' and '.join(written)}: memory beside its parameter's state, which "
                            "the trace of one step does not carry")


def _numeric(value) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _run(optimizer, group, names, state_keys, reals, log):
    """The traced function: (parameter, gradient, the group's other parameter, its gradient, *settings, *state) ->
    (parameter, *state) after one step; without ``state_keys``, from the empty state. ``reals``: each operand's value
    at the group's settings."""
    def step(*operands):
        shadow = _Shadow(log)
        labels = [PARAM, GRAD, OTHER, OTHER, *names, *(f"state {key}" for key in state_keys or ())]
        for operand, real, label in zip(operands, reals, labels):
            shadow.bind(operand, real, label)
        p, g, other, other_grad, *rest = operands
        with shadow, _probing(optimizer, group, dict(zip(names, rest)), (p, other)) as state:
            p.grad, other.grad = g, other_grad
            if state_keys is not None:
                state.update(zip(state_keys, rest[len(names):]))
            optimizer.step()
            kept = [state[key] for key in (state if state_keys is None else state_keys)]
            return (p, *(entry if isinstance(entry, torch.Tensor) else torch.tensor(float(entry), dtype=torch.float64)
                         for entry in kept if isinstance(entry, torch.Tensor) or _numeric(entry)))
    return step


def _copies(tensors):
    return [t.clone() for t in tensors]


def _lower(function, operands):
    try:
        with _compiling():
            return make_fx(function, decomposition_table=aten_lowering.decompositions(),
                           tracing_mode="symbolic", _allow_non_fake_inputs=True)(*operands)
    except FrontendError:
        raise
    except Exception as error:      # torch's tracer: a data-dependent branch, an op it cannot trace
        raise FrontendError(f"its step does not trace ({type(error).__name__}: {str(error).splitlines()[0][:300]})") \
            from None


def _labels(shape) -> list:
    return [ROWS, COLS][2 - len(shape):] if len(shape) <= 2 else None


IDENTITY_VIEWS = ("detach", "alias")      # views holding their base's every entry: a write through one is the base's


def _call(node, *packets) -> bool:
    return node.op == "call_function" and (not packets or aten_lowering.packet(node.target) in packets)


def _aliases(node) -> bool:
    """Whether ``node`` shares its first argument's memory: a view of it, or an in-place write to it."""
    return _call(node) and any(r.alias_info for r in node.target._schema.returns)


def _pure(gm):
    """``gm`` without its profiler records and identity views, each in-place write read by every later reader of the
    tensor it writes; refused where another tensor sharing that memory (a view of it, the tensor it is a view of) is
    read after the write: the terms read an in-place result as its own tensor's new value."""
    for node in reversed(list(gm.graph.nodes)):      # a shape's symbols, read by a Python branch already taken
        if node.op == "call_function" and not node.users and not isinstance(node.meta.get("val"), torch.Tensor):
            gm.graph.erase_node(node)
    for node in list(gm.graph.nodes):
        if _call(node) and not hasattr(node.target, "_schema"):
            raise FrontendError(f"its step computes {node.target} of a tensor's shape: a number no term reads")
        if _call(node, "_local_scalar_dense"):
            raise FrontendError("its step passes a setting or a state entry as a number to "
                                f"{', '.join(sorted({str(user.target) for user in node.users}))}, which takes no "
                                "tensor there: the value would be fixed at this trace's")
        if _call(node) and node.target._schema.name.startswith("profiler::"):
            for user in list(node.users):
                gm.graph.erase_node(user)
            gm.graph.erase_node(node)
        elif _call(node, *IDENTITY_VIEWS):
            node.replace_all_uses_with(node.args[0])
            gm.graph.erase_node(node)
    nodes = list(gm.graph.nodes)
    order = {node: position for position, node in enumerate(nodes)}
    for position, node in enumerate(nodes):
        if not (_call(node) and node.target._schema.is_mutable):
            continue
        written = node.args[0]
        for later in nodes[position + 1:]:
            later.replace_input_with(written, node)
        root = written
        while _aliases(root):
            root = root.args[0]
        shared, frontier = set(), [root]
        while frontier:
            found = frontier.pop()
            shared.add(found)
            frontier += [user for user in found.users if _aliases(user) and user.args[0] is found
                         and order[user] < position]
        if any(order[user] > position for found in shared for user in found.users):
            raise FrontendError(f"{node.target} writes in place to memory another tensor shares (a view) and reads "
                                "after it: that tensor's new value is not read")
    return gm


def _alone(gm):
    """``gm`` without what its outputs do not read; refused where they read the group's other parameter (inputs 2
    and 3): a step coupling the group's tensors, which is not one parameter's map of its own gradient history."""
    read, frontier = set(), [node for node in gm.graph.nodes if node.op == "output"]
    while frontier:
        found = frontier.pop()
        if found not in read:
            read.add(found)
            frontier += found.all_input_nodes
    placeholders = [node for node in gm.graph.nodes if node.op == "placeholder"]
    if any(node in read for node in placeholders[2:4]):
        raise FrontendError("its step on one parameter reads the group's other parameters or their gradients (a "
                            "norm over the group): no per-parameter transform executes it")
    for node in reversed(list(gm.graph.nodes)):
        if node not in read and node.op != "placeholder":
            gm.graph.erase_node(node)
    return gm


def _terms(gm, shapes, alone=lambda gm: gm) -> tuple[term.Term, ...]:
    gm = alone(_pure(gm))
    inputs = []
    for index, shape in enumerate(shapes):
        labels = _labels(shape)
        inputs.append(aten_lowering.Lowered(term.Input(tuple(labels), index), labels))
    return tuple(out.term for out in aten_lowering.to_terms([gm], inputs))


def lowered(function, shapes) -> tuple[term.Term, ...]:
    """``function`` of one tensor per shape in ``shapes``, as terms over them (`term.Input` ``k`` the k-th)."""
    with torch.random.fork_rng():
        operands = [torch.randn(shape, dtype=torch.float64) for shape in shapes]
    return _terms(_lower(function, operands), list(shapes))


def trace(optimizer: torch.optim.Optimizer, group: dict, shape: tuple[int, ...] = PROBE) -> Trace:
    """The step ``optimizer`` takes on a parameter of ``shape`` in ``group`` (one of its param groups), as terms.
    Raises `FrontendError` naming what does not trace or has no law."""
    settings = _settings(group)
    with _compiling(), torch.random.fork_rng():
        probe, other = (torch.nn.Parameter(torch.randn(size, dtype=torch.float64)) for size in (shape, BESIDE))
        probe.grad, other.grad = (torch.randn(size, dtype=torch.float64) for size in (shape, BESIDE))
        with _probing(optimizer, group, {}, (probe, other), summed=True) as state:
            try:
                optimizer.step()
            except Exception as error:
                raise FrontendError(f"its step does not run on one dense gradient of a {shape} parameter "
                                    f"({type(error).__name__}: {str(error).splitlines()[0][:200]}): not a map of "
                                    "the gradient history alone") from None
            created = {key: value for key, value in state.items()
                       if isinstance(value, torch.Tensor) or _numeric(value)}
            unread = sorted(set(state) - set(created))
    if unread:
        raise FrontendError(f"its state holds {unread}, neither tensors nor numbers: no term reads them")
    state_keys = tuple(created)
    log: list = []
    scalars = [torch.tensor(value, dtype=torch.float64) for value in settings.values()]
    tensors = [probe.detach().clone(), probe.grad.clone(), other.detach().clone(), other.grad.clone()]
    first = _lower(_run(optimizer, group, settings, None, _copies(tensors + scalars), log), tensors + scalars)
    entries = [value.detach().clone() if isinstance(value, torch.Tensor) else torch.tensor(float(value),
                                                                                           dtype=torch.float64)
               for value in created.values()]
    general = _lower(_run(optimizer, group, settings, state_keys, _copies(tensors + scalars + entries), log),
                     tensors + scalars + entries)
    branched = sorted({text for reads, text in log if reads - set(settings)})
    if branched:
        raise FrontendError(f"its step branches in Python on a traced value ({'; '.join(branched)}): a law fixed at "
                            "this trace's values (on its state, a schedule switching at a fixed step count), "
                            "which no rule reads (a torch.where on the traced value is read)")
    leaves = (Leaf(PARAM, "param"), Leaf(GRAD, "grad"), Leaf(OTHER, "param"), Leaf(OTHER, "grad"),
              *(Leaf("setting", name, value) for name, value in settings.items()),
              *(Leaf("state", key) for key in created))
    shapes = [shape, shape, BESIDE, BESIDE] + [()] * len(scalars)
    return Trace(leaves, _terms(general, shapes + [tuple(e.shape) for e in entries], _alone),
                 _terms(first, shapes, _alone), shape)
