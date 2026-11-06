"""Random optimizer-calculus chains: drawn from the calculus's own executed variants, serialisable, shrinkable."""
from __future__ import annotations

import dataclasses
import math
import random
from collections import Counter
from dataclasses import dataclass
from fractions import Fraction

import tensor_engine.dual  # noqa: F401  (registers its transform classes)
import tensor_engine.filter_transforms  # noqa: F401
import tensor_engine.relative  # noqa: F401
import tensor_engine.update_norms  # noqa: F401
from experiments.fuzz.shrink import ddmin
from tensor_engine import Mono
from tensor_engine.assumptions import Choice
from tensor_engine.calculus import (_TRANSFORMS, FIXED_CLOCKS, HYBRID_CLOCKS, SLOW_CLOCKS, Chain, MemoryClocks, Transform,
                                    executed_transforms)

SETTING_RATE = 0.5      # chance that a template's setting is redrawn
WRAP_RATE = 0.5         # chance that a template's inner transform is redrawn
# what the calculus raises for an invalid construction
CALCULUS_REFUSALS = (ValueError, NotImplementedError, TypeError)


def children(t: Transform) -> list[tuple[str, Transform]]:
    return [(f.name, getattr(t, f.name)) for f in dataclasses.fields(t) if isinstance(getattr(t, f.name), Transform)]


def nested(t: Transform):
    yield t
    for _, child in children(t):
        yield from nested(child)


def calculus_pool() -> tuple[Transform, ...]:
    """The calculus's executed variants and every transform nested in them."""
    return tuple(dict.fromkeys(n for t in executed_transforms() for n in nested(t)))


def composers() -> tuple[type, ...]:
    """Transform classes built from transforms alone: every required field holds one, and the class names itself."""
    names = {cls.__name__ for cls in _TRANSFORMS} | {"Transform"}
    found = []
    for cls in _TRANSFORMS:
        if not dataclasses.is_dataclass(cls) or cls.name is Transform.name:
            continue
        required = [f for f in dataclasses.fields(cls)
                    if f.default is dataclasses.MISSING and f.default_factory is dataclasses.MISSING]
        if required and all(f.type in names for f in required):
            found.append(cls)
    return tuple(found)


def transform_classes() -> frozenset[type]:
    """What a sweep must cover: the classes in the calculus's executed variants, and the composers."""
    return frozenset(type(t) for t in calculus_pool()) | frozenset(composers())


def _key(value):
    return type(value).__name__, repr(value)


def setting_options(cls: type) -> dict[str, tuple]:
    """Per non-transform field: the values the calculus's own instances of ``cls`` use, every member of a choice they
    use, both bools, the preset clocks (`calculus.FIXED_CLOCKS`, ...) where they declare clocks."""
    seen: dict[str, dict] = {}
    for t in calculus_pool():
        if type(t) is not cls:
            continue
        for f in dataclasses.fields(t):
            value = getattr(t, f.name)
            if isinstance(value, Transform):
                continue
            options = seen.setdefault(f.name, {})
            options[_key(value)] = value
            extra = (list(type(value)) if isinstance(value, Choice) else [False, True] if isinstance(value, bool) else
                     [FIXED_CLOCKS, SLOW_CLOCKS, HYBRID_CLOCKS] if isinstance(value, MemoryClocks) else [])
            options.update((_key(v), v) for v in extra)
    return {name: tuple(options.values()) for name, options in seen.items()}


def random_transform(rng: random.Random, depth: int = 2) -> Transform:
    """A calculus template with redrawn settings and inner transforms; an invalid combination raises (the engine's)."""
    pool = calculus_pool()
    covered = {type(t) for t in pool}
    templates = pool + tuple(cls for cls in composers() if cls not in covered)
    if depth <= 0:
        templates = tuple(t for t in pool if not children(t))
    template = templates[rng.randrange(len(templates))]
    if isinstance(template, type):
        return template(**{f.name: random_transform(rng, depth - 1) for f in dataclasses.fields(template)
                           if f.default is dataclasses.MISSING})
    options = setting_options(type(template))
    changes = {}
    for f in dataclasses.fields(template):
        value = getattr(template, f.name)
        if isinstance(value, Transform):
            if rng.random() < WRAP_RATE:
                changes[f.name] = random_transform(rng, depth - 1)
        elif len(options.get(f.name, ())) > 1 and rng.random() < SETTING_RATE:
            changes[f.name] = options[f.name][rng.randrange(len(options[f.name]))]
    return dataclasses.replace(template, **changes)


def refusal(error: Exception) -> str:
    """``error`` as "Type: first line", the key refusals are counted by."""
    return f"{type(error).__name__}: {str(error).splitlines()[0] if str(error) else ''}"


@dataclass(frozen=True)
class Sweep:
    chains: tuple[Chain, ...]
    rejections: Counter      # `refusal` -> count, of every construction the calculus refused


def sweep(seed: int, attempts: int, depth: int = 2) -> Sweep:
    """``attempts`` random constructions; each the calculus accepts becomes a `Chain`, each it refuses is counted."""
    rng = random.Random(seed)
    chains, rejections = [], Counter()
    for _ in range(attempts):
        try:
            chains.append(Chain(random_transform(rng, depth)))
        except CALCULUS_REFUSALS as error:
            rejections[refusal(error)] += 1
    return Sweep(tuple(chains), rejections)


# ----- specs -----------------------------------------------------------------------------------------------------

def _choices() -> dict[str, type]:
    found, todo = {}, list(Choice.__subclasses__())
    while todo:
        cls = todo.pop()
        found[cls.__name__] = cls
        todo.extend(cls.__subclasses__())
    return found


def _encode(value):
    if isinstance(value, Transform):
        return {"class": type(value).__name__,
                "fields": {f.name: _encode(getattr(value, f.name)) for f in dataclasses.fields(value)}}
    if isinstance(value, Choice):
        return {"choice": type(value).__name__, "value": value.value}
    if isinstance(value, Mono):
        return {"mono": {axis: str(power) for axis, power in value.powers}}
    if isinstance(value, MemoryClocks):
        return {"clocks": [_encode(value.first), _encode(value.second)]}
    if isinstance(value, Fraction):
        return {"fraction": str(value)}
    if isinstance(value, tuple):
        return {"tuple": [_encode(v) for v in value]}
    if isinstance(value, float) and not math.isfinite(value):
        return {"float": repr(value)}
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    raise TypeError(f"cannot describe a setting of type {type(value).__name__}: {value!r}")


def _decode(value):
    if not isinstance(value, dict):
        return value
    if "class" in value:
        classes = {cls.__name__: cls for cls in _TRANSFORMS}
        return classes[value["class"]](**{k: _decode(v) for k, v in value["fields"].items()})
    if "choice" in value:
        return _choices()[value["choice"]](value["value"])
    if "clocks" in value:
        return MemoryClocks(*map(_decode, value["clocks"]))
    if "mono" in value:
        return Mono.from_dict({axis: Fraction(power) for axis, power in value["mono"].items()})
    if "fraction" in value:
        return Fraction(value["fraction"])
    if "tuple" in value:
        return tuple(_decode(v) for v in value["tuple"])
    return float(value["float"])


def describe(chain: Chain) -> dict:
    """A JSON-serialisable spec of ``chain`` (`build` inverts it)."""
    return {"transform": _encode(chain.transform)}


def build(spec: dict) -> Chain:
    return Chain(_decode(spec["transform"]))


# ----- shrinking -------------------------------------------------------------------------------------------------

def _is_node(value) -> bool:
    return isinstance(value, dict) and "class" in value


def _unwrapped(node: dict):
    """Nodes one wrapper smaller: a wrapper replaced by one of its transforms, at any depth."""
    for value in node["fields"].values():
        if _is_node(value):
            yield value
    for name, value in node["fields"].items():
        if _is_node(value):
            for smaller in _unwrapped(value):
                yield {**node, "fields": {**node["fields"], name: smaller}}


def _defaults(node: dict) -> dict:
    cls = {c.__name__: c for c in _TRANSFORMS}[node["class"]]
    return {f.name: _encode(f.default) for f in dataclasses.fields(cls) if f.default is not dataclasses.MISSING}


def _deviations(node: dict, at: tuple[str, ...] = ()) -> list[tuple[str, ...]]:
    """Paths (field names from the root) of every setting that differs from its default."""
    found = []
    for name, value in node["fields"].items():
        if _is_node(value):
            found += _deviations(value, (*at, name))
        elif name in (defaults := _defaults(node)) and value != defaults[name]:
            found.append((*at, name))
    return found


def _reset(node: dict, paths) -> dict:
    """``node`` with the settings at ``paths`` back at their defaults."""
    fields = dict(node["fields"])
    for name in {p[0] for p in paths}:
        below = [p[1:] for p in paths if p[0] == name and len(p) > 1]
        fields[name] = _reset(fields[name], below) if below else _defaults(node)[name]
    return {**node, "fields": fields}


def shrink_chain(spec: dict, fails) -> dict:
    """A minimal spec that still ``fails``: wrappers dropped greedily, then the settings kept by `ddmin` (the rest
    reset to defaults), repeated to a fixpoint. A candidate the calculus refuses counts as passing."""
    def test(candidate: dict) -> bool:
        try:
            build(candidate)
        except CALCULUS_REFUSALS:
            return False
        return fails(candidate)

    while True:
        smaller = next(({"transform": n} for n in _unwrapped(spec["transform"]) if test({"transform": n})), None)
        if smaller is not None:
            spec = smaller
            continue
        paths = _deviations(spec["transform"])

        def resetting(keep: list) -> dict:
            return {"transform": _reset(spec["transform"], [p for p in paths if p not in keep])}

        keep = ddmin(paths, lambda subset: test(resetting(subset)))
        if len(keep) == len(paths):
            return spec
        spec = resetting(keep)
