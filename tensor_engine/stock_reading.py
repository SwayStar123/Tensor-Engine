"""The engine descriptor a torch optimizer's update is (`read_optimizer`), read from its own ``step``: each param
group's step is traced into the term calculus (`optim_trace`), its law read off the verified core's normal form
(`step_law`) and recognised by the transform whose executed step it is (`calculus.Transform.reads`). Nothing reads
the optimizer's class: a subclass or a hand-written optimizer with a transform's update reads as that transform, and
one whose law no transform executes is refused with the law it has."""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from fractions import Fraction

import torch

from . import calculus, optim_trace, step_law
from .assumptions import Stated
from .calculus import Assignment, Chain, Optimizer
from .errors import FrontendError
from .exponents import Mono
from .frontend import Traced
from .update_norms import ShapeScaled


@dataclass(frozen=True)
class Reading:
    """A torch optimizer as the engine reads it: the descriptor to derive with (`derive_for`, `parameterize`) and its
    groups' base values, the keywords `Traced.param_groups` and `codegen.generate` take (each one value where every
    trained parameter's group holds the same, else one per engine name): the lr, and the eps, betas and weight decay
    its step reads (a step reading none has none; without decay ``base_weight_decay`` is None). The descriptor
    rests on `PROBED` (`Optimizer.rests_on`), which its derivations state."""
    optimizer: Optimizer
    bases: dict


_SIDES = (Mono(), Mono.of(fan_in=1), Mono.of(fan_out=1))     # a gradient and two distinct sides


SHAPES = (optim_trace.PROBE, optim_trace.PROBE[::-1])     # a wide and a tall probe: a step may read its matrix's shape

PROBED = Stated(
    "optimizer step read at probe shapes",
    f"Each param group's step is its optimizer's own, traced on a float64 {' and a '.join(map(str, SHAPES))} "
    "probe parameter between two others, in its group's place among the optimizer's, and read where the verified "
    "core proves its normal form a transform's executed step. Its first steps on the probe are checked to be the "
    "same steps on new tensors holding the same value, gradient and state. A step that reads the parameter's shape, "
    "rank, dtype, identity or place in its group in Python otherwise than these probes show (another law on a "
    "vector, at another size, for the group's first parameter), or memory outside the optimizer that those steps "
    "leave unchanged (a module global, a model tensor), is not seen. The reading runs the step on the probes: what "
    "the step advances outside the optimizer (a global counter, a logger) has advanced. Each normal form "
    "holds where, at every entry, the step's divisors are nonzero and "
    "the roots it distributes have nonnegative arguments; a reduction or contraction is read as one function of its "
    "argument's form (equal forms at every entry, equal results).")


def _reads(law: step_law.Law) -> list[step_law.Read]:
    """Each transform class's reading of ``law``; a subclass without its own `reads` has its base's law."""
    return [read for cls in calculus.transform_classes()
            if "reads" in vars(cls) and (read := cls.reads(law)) is not None]


def _read(optimizer: torch.optim.Optimizer, group: dict, shape: tuple[int, ...]):
    """(transform, base values, shape factor) of ``group``'s step on a parameter of ``shape``."""
    law = step_law.read(optim_trace.trace(optimizer, group, shape))
    reads = _reads(law)
    factor = Fraction(1)
    if not reads and law.scale != 1:      # a literal factor times a transform's step
        reads, factor = _reads(law.unit()), law.scale
    if len(reads) != 1:
        nonlinear = [state.name for state in law.entries if state.decay is None]
        missing = (f"its state {', '.join(nonlinear)} is no linear recurrence in itself (a running maximum, a state "
                   "fed by its own step): no claim bounds its run and no estimator executes it"
                   if nonlinear and not reads else
                   "no transform executes it" if not reads else
                   f"{[read.transform.name for read in reads]} each execute it")
        raise ValueError(f"its step is lr times {law.describe()}: {missing}")
    (read,) = reads
    wd = None
    if not law.same(law.decay, 1):
        wd = law.setting((1 - law.decay) / law.lr)
        if wd is None:
            raise ValueError("its step scales the parameter by a factor that is not 1 - lr * (one setting): no "
                             "decoupled weight decay")
    coupled = None if law.coupled is None else law.value(law.coupled)
    if law.settings["lr"][1] < 0:
        raise ValueError("its lr is negative: the step ascends")
    bases = {"base_lr": law.settings["lr"][1],
             "base_weight_decay": coupled or (law.value(wd) if wd is not None else None)}
    if read.eps is not None:
        bases["base_eps"] = float(law.value(read.eps))
    if read.betas is not None:
        bases["base_betas"] = tuple(float(law.value(beta)) for beta in read.betas)
    return (read.transform, coupled, bases), factor


def read_group(optimizer: torch.optim.Optimizer, group: dict) -> tuple[Chain, dict]:
    """The descriptor ``group``'s step executes and the base values it reads, the same on each of `SHAPES` up to a
    factor of the shape a `ShapeScaled` declares. Raises ValueError naming what its step is that no transform
    executes."""
    if not any(entry is group for entry in optimizer.param_groups):
        raise ValueError("the group is not one of the optimizer's param_groups")
    if "initial_lr" in group:
        raise ValueError("an lr scheduler is attached (the group holds initial_lr): its lr, and a cycled momentum, "
                         "are points on a schedule, not base values; read the optimizer before attaching it")
    if any(p._backward_hooks or p._post_accumulate_grad_hooks for p in group["params"]):
        raise ValueError("a parameter of the group carries a gradient hook: the step's gradient is not the loss's")
    try:
        read = {shape: _read(optimizer, group, shape) for shape in SHAPES}
    except FrontendError as refusal:
        raise ValueError(str(refusal)) from None
    (wide, _), (tall, _) = read.values()
    if wide != tall:
        raise ValueError(f"its step reads the parameter's shape: {wide[0].name} with {wide[2]} on a {SHAPES[0]} "
                         f"matrix, {tall[0].name} with {tall[2]} on a {SHAPES[1]}")
    transform, coupled, bases = wide
    factors = {shape: float(factor) for shape, (_, factor) in read.items()}
    if set(factors.values()) != {1.0}:
        transform = ShapeScaled.declared(transform, factors)
        if transform is None:
            raise ValueError(f"its step scales by a factor of the parameter's shape ({factors}) that no declared "
                             "`ShapeScaled` adjustment gives")
    if coupled is not None:
        if transform.weight_relative:
            raise ValueError(f"its weight-relative step ({transform.name}) carries an L2 term in its gradient: the "
                             "relative step is derived with decoupled decay only")
        return Chain(transform, gradient_coupled_l2=True, coupled_decay=coupled), bases
    return Chain(transform), bases


def read_optimizer(optimizers: torch.optim.Optimizer | Sequence[torch.optim.Optimizer], traced: Traced,
                   model: torch.nn.Module) -> Reading:
    """The update of ``optimizers`` (one, or several splitting the parameters: Muon's matrices beside AdamW's rest) on
    ``model``, the module ``traced`` traced, as the engine reads it (`Reading`): each parameter's descriptor and base
    values (lr, eps, betas, weight decay) its own group's. Groups reading different descriptors (Nesterov on some,
    coupled L2 on some, another class) give an `Assignment` by the trace's engine names. Raises ValueError naming why
    a class or a setting is refused, a parameter the trace trains and no optimizer does, one two optimizers hold, or
    an engine name (a stacked block, a tied weight) two groups read differently."""
    if isinstance(optimizers, torch.optim.Optimizer):
        optimizers = (optimizers,)
    if not optimizers:
        raise ValueError("no optimizer to read")
    name = " + ".join(type(optimizer).__qualname__ for optimizer in optimizers)
    read, descriptors = {}, []
    for optimizer in optimizers:
        for index, group in enumerate(optimizer.param_groups):     # each at its own place: a step may read it
            try:
                own = read_group(optimizer, group)
            except ValueError as refusal:
                raise ValueError(f"{type(optimizer).__qualname__} group {index}: {refusal}") from None
            descriptors.append(own[0])
            for p in group["params"]:
                if id(p) in read:
                    raise ValueError(f"{name}: a parameter is held by two optimizers")
                read[id(p)] = own
    named = list(model.named_parameters(remove_duplicate=False))
    if not read.keys() <= {id(p) for _, p in named}:
        raise ValueError(f"{name}: a parameter of its groups is not one of model's")
    held: dict[str, tuple[Optimizer, dict]] = {}
    for torch_name, p in named:
        engine = traced.engine_name(torch_name)
        param = traced.graph.params.get(engine)
        stepped = id(p) in read and p.requires_grad
        if param is None or not param.trainable:
            if stepped:
                raise ValueError(f"{name}: {torch_name} is stepped by an optimizer but "
                                 f"{'not in the trace' if param is None else 'frozen in the trace'}: no rule is "
                                 "derived for it")
            continue
        if not stepped:
            raise ValueError(f"{name}: {torch_name} is trained in the trace but by no optimizer "
                             f"({'requires_grad=False' if id(p) in read else 'in no group'}): add it, or trace it with "
                             "requires_grad=False")
        descriptor = read[id(p)][0]
        if not descriptor.transform.entrywise and (param.group_dims or not param.in_dims):
            raise ValueError(f"{name}: {torch_name} is stepped as one matrix by {descriptor.name}, but the engine "
                             f"derives {engine} as {'a stack of members' if param.group_dims else 'a vector'}, whose "
                             "executed step is not that matrix's")
        transform = descriptor.transform
        if transform.transposed().entry(*_SIDES) != transform.entry(*_SIDES) and engine in traced.transposed:
            raise ValueError(f"{name}: {torch_name} is stored (fan-in, fan-out), and {descriptor.name} reads its step's "
                             "size off the stored shape, which the derivation reads as (fan-out, fan-in)")
        if held.setdefault(engine, read[id(p)]) != read[id(p)]:
            (own, own_bases), (other, other_bases) = read[id(p)], held[engine]
            mine, theirs = (own.name, other.name) if own != other else (f"base values {own_bases}", other_bases)
            raise ValueError(f"{name}: {torch_name} reads {mine} where another parameter the engine derives as {engine} "
                             f"(a stacked block, a tied weight) reads {theirs}")
    bases = {}
    for key in ("base_lr", "base_eps", "base_weight_decay", "base_betas"):
        values = {engine: own[key] for engine, (_, own) in held.items() if key in own}
        if values:
            bases[key] = next(iter(values.values())) if len(set(values.values())) == 1 else values
    chosen = {engine: descriptor for engine, (descriptor, _) in held.items()}
    if all(d == descriptors[0] for d in descriptors):
        return Reading(descriptors[0].resting_on(PROBED), bases)
    rules = []
    for descriptor in dict.fromkeys(chosen.values()):
        names = frozenset(engine for engine, own in chosen.items() if own == descriptor)
        rules.append((lambda param, geometry, names=names: param.name in names, descriptor, None))
    rules.append((lambda param, geometry: not param.trainable, descriptors[0], None))     # frozen: takes no step
    named = " + ".join(dict.fromkeys(type(optimizer).__name__.lower() for optimizer in optimizers))
    return Reading(Assignment(rules, f"{named} groups").resting_on(PROBED), bases)
