"""The optimizer contract: what one parameter's coefficients rest on of the optimizer they were derived for, recorded as
text items where they are derived (`update_contract`) and compared where they execute (`mismatch`). It records only
what the engine's descriptors, transforms and constraints declare; a class or callable outside the engine declares its
identity instead (``contract_key``)."""
from __future__ import annotations

import dataclasses
from dataclasses import dataclass
from enum import Enum
from fractions import Fraction

from .calculus import Assignment, MemoryClocks, Optimizer, Transform, stock_of
from .errors import DerivationError
from .param_geometry import ParamGeometry

SCHEMA = 2      # what a contract records and how: bumped on any change to either

_PLAIN = (bool, int, float, str, Fraction)      # recorded by their repr: exactly these types, no subclass
_DECLARE = ('contract_key = "<name>@<version>", a class attribute of its own class (on the instance for an engine '
            'class), changed whenever its rule changes')


@dataclass(frozen=True)
class Contract:
    """One parameter's contract: its `update` items; ``optimizer`` is the descriptor's name, for messages only."""
    optimizer: str
    update: tuple[str, ...]


class UndeclaredContract(ValueError):
    """State the contract cannot record: outside the engine, its identity undeclared (no ``contract_key``)."""


def _engine(cls) -> bool:
    return cls.__module__ == __package__ or cls.__module__.startswith(__package__ + ".")


def _user_callable(value) -> bool:
    """A callable outside the engine (a function, lambda, partial, bound method, class): code the contract cannot
    record."""
    return callable(value) and not _engine(type(value))


def _name(cls) -> str:
    return f"{cls.__module__}.{cls.__qualname__}"


def _identity(value) -> tuple[str, bool]:
    """An object's kind and whether a key declares it: an engine object's (its classes the engine's, holding no
    `_user_callable`) is its first class adding more than dunders (a `Sphere`, a constructor, is an `Assignment`);
    any other's the ``contract_key`` its own class (or the instance) declares."""
    user = [c for c in type(value).__mro__ if c is not object and not _engine(c)]
    own = vars(value) if hasattr(value, "__dict__") else {}
    if not user and not any(_user_callable(v) for v in own.values()):
        defines = (c for c in type(value).__mro__ if any(not (n.startswith("__") and n.endswith("__")) for n in vars(c)))
        return _name(next(defines, type(value))), False
    key = own.get("contract_key", vars(user[0]).get("contract_key") if user else None)
    if not isinstance(key, str) or not key:
        raise UndeclaredContract(f"the optimizer contract cannot record a {_name(type(value))}: it is not the "
                                 f"engine's (or holds a callable), so declare its identity with {_DECLARE}")
    return key, True


def _fields(value) -> list[tuple[str, object]]:
    """An object's declared state: a dataclass's fields; a descriptor's own attributes but its name, transforms
    (the resolved one is recorded), clocks (recorded normalised) and an `Assignment`'s rules (its selection is)."""
    if dataclasses.is_dataclass(value):
        return [(f.name, getattr(value, f.name)) for f in dataclasses.fields(value)]
    return sorted((k, v) for k, v in vars(value).items()
                  if not (isinstance(value, Optimizer) and (k in ("name", "memory_clocks") or isinstance(v, Transform)
                                                            or k == "rules" and isinstance(value, Assignment))))


def describe(value, _within: tuple = ()) -> str:
    """``value`` as contract text: plain numbers, strings, enum members, the engine's exponents, containers, and
    objects by their `_identity` and declared state (`_fields`; a keyed object's callables stand under its key).
    Anything else, or a value containing itself, is refused (`UndeclaredContract`)."""
    if any(value is outer for outer in _within):
        raise UndeclaredContract(f"the optimizer contract cannot record a {_name(type(value))} that contains itself")
    within = (*_within, value)
    if value is None or type(value) in _PLAIN or type(value).__module__ == f"{__package__}.exponents":
        return repr(value)      # an exponent's repr is canonical
    if isinstance(value, Enum):
        return f"{_name(type(value))}.{value.name}"
    if isinstance(value, tuple | list):
        return f"({', '.join(describe(item, within) for item in value)})"
    if isinstance(value, frozenset | set):
        return "{" + ", ".join(sorted(describe(item, within) for item in value)) + "}"
    if isinstance(value, dict):
        return "{" + ", ".join(sorted(f"{describe(k, within)}: {describe(v, within)}" for k, v in value.items())) + "}"
    if not _user_callable(value) and (dataclasses.is_dataclass(value) or hasattr(value, "__dict__")):
        kind, keyed = _identity(value)
        fields = ", ".join(f"{k}={describe(v, within)}" for k, v in _fields(value) if not (keyed and _user_callable(v)))
        return f"{kind}({fields})"
    raise UndeclaredContract(f"the optimizer contract cannot record a {_name(type(value))}: give its owner plain "
                             f"data, or declare the owner's identity with {_DECLARE}")


def item(label: str, value) -> str:
    """One contract item: ``value`` described under ``label``."""
    return f"{label}: {describe(value)!r}"


def _selected(optimizer: Optimizer, param, geometry: ParamGeometry) -> tuple[Optimizer, ...]:
    """The descriptors this parameter's update runs through: ``optimizer``, through an `Assignment` the one it
    selects."""
    if not isinstance(optimizer, Assignment):
        return (optimizer,)
    return (optimizer, *_selected(optimizer._update(param, geometry)[0], param, geometry))


DECAY_MOTION = item("nonzero decoupled decay", True)
NO_DECAY_MOTION = item("nonzero decoupled decay", False)
COUPLED_L2 = item("coupled l2", True)
# The existing contract records the base lambda, not a separate motion flag. Compare its canonical items
# (None or any numeric zero in _PLAIN, including signed zero) without parsing contract text.
_NO_L2_MOTION = frozenset(item("coupled l2 decay", v) for v in (None, False, 0, 0.0, -0.0, Fraction(0)))


def require_motion(name: str, update: tuple[str, ...], group: dict) -> None:
    """Check onset's motion assumptions on the effective settings at render, admission and resume."""
    if group.get("lr") is None or not group["lr"] > 0:
        raise ValueError(f"{name}: onset requires a positive learning rate on a trained group")
    if NO_DECAY_MOTION in update and group["weight_decay"]:
        raise ValueError(f"{name}: onset requires no decay; check base_weight_decay")
    if DECAY_MOTION in update and not (group["weight_decay"] > 0 and not group.get("gradient_coupled_l2")):
        raise ValueError(f"{name}: onset requires a nonzero decoupled decay step; check base_lr and base_weight_decay")
    if COUPLED_L2 in update and _NO_L2_MOTION.isdisjoint(update):
        if not (group.get("gradient_coupled_l2") and group["weight_decay"] > 0):
            raise ValueError(f"{name}: onset requires positive weight decay coupled into the gradient")


def update_contract(optimizer: Optimizer, param, geometry: ParamGeometry) -> Contract:
    """The contract of ``optimizer`` for one parameter: the schema, the selected descriptors, its resolved update
    (transform, manifold, coupled L2, clocks; undeclared clocks as its memory class's, `MemoryClocks.default`), the
    torch.optim class executing it (`calculus.stock_of`), its coupled L2 lambda, memory class and rank reading. A read
    the descriptor refuses (a grafted step's two memory classes, clocks declared under a normalising manifold) is
    recorded as that refusal, which a rule reading it raises too."""
    transform, manifold = optimizer.transform_for(param, geometry), optimizer.manifold_for(param, geometry)
    coupled = optimizer.gradient_coupled_l2_for(param, geometry)
    reads = {"coupled l2 decay": optimizer.coupled_l2_decay, "memory class": optimizer.memory_class_for,
             "memory clocks": lambda *at: (optimizer.memory_clocks_for(*at)
                                           or MemoryClocks.default(optimizer.memory_class_for(*at))),
             "rank reading": optimizer.rank_reading}

    def read(label: str, read) -> str:
        try:
            return item(label, read(param, geometry))
        except UndeclaredContract:
            raise
        except (ValueError, DerivationError) as error:
            return f"{label}: refused ({type(error).__name__}: {error})"
    declared = (item("schema", SCHEMA), item("descriptor", _selected(optimizer, param, geometry)),
                item("transform", transform), item("manifold", manifold), item("coupled l2", bool(coupled)),
                item("stock", stock_of((transform, manifold, coupled, None))))
    decay = optimizer.decoupled_decay_for(param, geometry)
    if decay is not None:
        declared += (DECAY_MOTION if decay else NO_DECAY_MOTION,)
    return Contract(optimizer.name, declared + tuple(read(label, r) for label, r in reads.items()))


def describes(update: tuple[str, ...], label: str, value) -> str | None:
    """Why a contract's ``update`` does not record ``value`` under ``label``; None where it does."""
    asked = item(label, value)
    if asked in update:
        return None
    recorded = [i for i in update if i.startswith(f"{label}: ")] or ["no such item"]
    return f"executes {asked}, its rules were derived for {' / '.join(recorded)}"


def stock_mismatch(recorded: Contract | None, stock: str) -> str | None:
    """Why a rule naming torch.optim ``stock`` cannot run as that class's groups under its contract ``recorded`` (none,
    or one recording another class); None where it records ``stock``."""
    if recorded is None:
        return (f"its rule names torch.optim.{stock} but records no optimizer contract (rendered from derive() without "
                "an optimizer, or loaded from data without one), so that class is unchecked: render the rules with "
                "parameterize(derive_for(graph, optimizer), optimizer)")
    why = describes(recorded.update, "stock", stock)
    return None if why is None else f"its optimizer contract does not name torch.optim.{stock}: it {why}"


def mismatch(recorded: Contract | None, optimizer: Optimizer, param, geometry: ParamGeometry) -> str | None:
    """Why coefficients recorded under ``recorded`` cannot execute under ``optimizer`` for this parameter (its first
    differing item); None where its contract is the recorded one."""
    derive = f"derive again with parameterize(derive_for(graph, {optimizer.name}), {optimizer.name})"
    if recorded is None:
        return (f"its rule records no optimizer contract (rendered from derive() without an optimizer, or loaded from "
                f"data without one), so the step it would execute is unchecked: {derive}")
    asked = update_contract(optimizer, param, geometry)
    if asked.update == recorded.update:
        return None
    labels = {i.split(":", 1)[0]: i for i in asked.update}
    was = next((i for i in recorded.update if i not in asked.update), None)
    if was is None:         # asked records more items than recorded: name the first it adds
        now, was = next(i for i in asked.update if i not in recorded.update), "no such item"
    else:
        now = labels.get(was.split(":", 1)[0], "no such item")
    same = " (another descriptor of that name, or one changed since)" if recorded.optimizer == optimizer.name else ""
    return f"derived for {recorded.optimizer}{same}, whose {was} is {optimizer.name}'s {now}: {derive}"
