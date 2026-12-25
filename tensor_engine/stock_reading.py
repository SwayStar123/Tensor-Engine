"""The engine descriptor a torch optimizer's update is (`read_optimizer`), read from its own ``step``: each param
group's step is traced into the term calculus (`optim_trace`), its law read off the verified core's normal form
(`step_law`) and recognised by the transform whose executed step it is (`calculus.Transform.reads`). Nothing reads
the optimizer's class: a subclass or a hand-written optimizer with a transform's update reads as that transform, and
one whose law no transform executes is refused with the law it has."""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import torch

from . import calculus, optim_trace, step_law
from .calculus import Assignment, Chain, Optimizer
from .errors import FrontendError
from .exponents import Mono
from .frontend import Traced


@dataclass(frozen=True)
class Reading:
    """A torch optimizer as the engine reads it: the descriptor to derive with (`derive_for`, `parameterize`) and its
    groups' base values, the keywords `Traced.param_groups` and `codegen.generate` take (each one value where every
    trained parameter's group holds the same, else one per engine name): the lr, and the eps, betas and weight decay
    its step reads (a step reading none has none; without decay ``base_weight_decay`` is None)."""
    optimizer: Optimizer
    bases: dict


_SIDES = (Mono(), Mono.of(fan_in=1), Mono.of(fan_out=1))     # a gradient and two distinct sides


def _settings(group: dict) -> tuple:
    return tuple(sorted((key, repr(value)) for key, value in group.items() if key != "params"))


def _running_maxima(law: step_law.Law) -> list[str]:
    return [state.name for state in law.entries if state.decay is None]


def read_group(optimizer: torch.optim.Optimizer, group: dict) -> tuple[Chain, dict]:
    """The descriptor ``group``'s step executes and the base values it reads. Raises ValueError naming what its step
    is that no transform executes."""
    try:
        law = step_law.read(optim_trace.trace(optimizer, group))
        reads = [read for cls in calculus.transform_classes() if (read := cls.reads(law)) is not None]
    except FrontendError as refusal:
        raise ValueError(str(refusal)) from None
    if len(reads) != 1:
        maxima = _running_maxima(law)
        missing = (f"it divides by a running maximum ({', '.join(maxima)}), whose run bound no claim proves and no "
                   "second-moment estimator executes" if maxima and not reads else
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
    if law.coupled is not None and wd is not None:
        raise ValueError("its step both adds an L2 term to the gradient and decays the parameter")
    if law.coupled is not None:
        chain = Chain(read.transform, gradient_coupled_l2=True, coupled_decay=law.value(law.coupled))
    else:
        chain = Chain(read.transform)
    decay = law.value(law.coupled) if law.coupled is not None else law.settings[wd][1] if wd else None
    bases = {"base_lr": law.settings["lr"][1], "base_weight_decay": decay}
    if read.eps is not None:
        bases["base_eps"] = float(law.value(read.eps))
    if read.betas is not None:
        bases["base_betas"] = tuple(float(law.value(beta)) for beta in read.betas)
    return chain, bases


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
    read, descriptors, cache = {}, [], {}
    for optimizer in optimizers:
        for index, group in enumerate(optimizer.param_groups):
            key = (id(optimizer), _settings(group))
            if key not in cache:
                try:
                    cache[key] = read_group(optimizer, group)
                except ValueError as refusal:
                    raise ValueError(f"{type(optimizer).__qualname__} group {index}: {refusal}") from None
            descriptors.append(cache[key][0])
            for p in group["params"]:
                if id(p) in read:
                    raise ValueError(f"{name}: a parameter is held by two optimizers")
                read[id(p)] = cache[key]
    named = list(model.named_parameters(remove_duplicate=False))
    if not read.keys() <= {id(p) for _, p in named}:
        raise ValueError(f"{name}: a parameter of its groups is not one of model's")
    held: dict[str, tuple[Optimizer, dict]] = {}
    for torch_name, p in named:
        engine = traced.engine_name(torch_name)
        param = traced.graph.params.get(engine)
        if param is None or not param.trainable:
            continue
        if id(p) not in read or not p.requires_grad:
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
        return Reading(descriptors[0], bases)
    rules = []
    for descriptor in dict.fromkeys(chosen.values()):
        names = frozenset(engine for engine, own in chosen.items() if own == descriptor)
        rules.append((lambda param, geometry, names=names: param.name in names, descriptor, None))
    rules.append((lambda param, geometry: not param.trainable, descriptors[0], None))     # frozen: takes no step
    named = " + ".join(dict.fromkeys(type(optimizer).__name__.lower() for optimizer in optimizers))
    return Reading(Assignment(rules, f"{named} groups"),
                   bases)
