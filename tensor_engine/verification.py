"""How each emitted coefficient is verified: its weakest link, from what the derivation read (owner, 2026-11-20).

A parameter's (or derived factor's) scales enter the rows of its uses and of every op downstream of them (`cone`; a
repeated block's output feeds its stream). Its coefficients read the claims those ops' rules computed from in the
derivation (`Derivation.claims_read`), those read outside every op's rules, and those its rendering read
(`parameterize`); an op whose rules read no claim computes from nothing Lean proves. They rest on the assumptions stated
on the parameter (`Rule.assumes`), on those ops (`solve.op_stated`) and on the graph outside every op and parameter.
A claim is credited when Lean proves what the engine computes from it (`claims.credit`: the `rule` and `executor`
bridges of `tools/formalization_map.py`). The LP solve over the rules is exact rational arithmetic, not a link here.
"""
from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass, replace
from enum import Enum

from .claims.credit import BRIDGES

CREDITED = ("rule", "executor")


class Level(Enum):
    """Weakest first: a coefficient takes its weakest link's level."""
    UNDETERMINED = "undetermined"               # the theory leaves it open (`sde.Undetermined`)
    CONFORMANCE_FAILED = "conformance-failed"   # an executed conformance check misses beyond its calibrated band
    STATED = "stated"                           # rests on named `Stated` assumptions
    DERIVED = "derived"                         # from theory, but a claim it reads has no Lean credit
    PROVED = "proved"                           # every claim it reads is Lean-credited and nothing is stated


@dataclass(frozen=True)
class Verification:
    level: Level
    uncredited: tuple[str, ...] = ()    # the claims it reads without Lean credit; "<kind> rules": rules reading none
    stated: tuple[str, ...] = ()        # the `Stated` assumptions it rests on, by name
    misses: tuple[str, ...] = ()        # the executed conformance misses it fails


def credited(claim: str) -> bool:
    """A claim without a credit record (no reader the static scan sees) is uncredited."""
    return BRIDGES.get(claim) in CREDITED


class Reads:
    """What one derivation's coefficients read: per name, `cone`'s ops, their claims and their stated assumptions."""

    def __init__(self, d):
        from .measurable import analyse
        from .roles import blocks
        from .solve import op_stated
        self.d, self.graph = d, d.source if d.source is not None else d.graph
        self.blocks = list(blocks(self.graph).values())
        facts = analyse(d.graph)
        self.op_stated = {op.output.name: op_stated(op, facts, d.assumptions) for op in d.graph.ops}
        attributed = {s for found in (*self.op_stated.values(), *d.param_stated.values()) for s in found}
        self.graph_stated = tuple(s for s in d.stated if s not in attributed)    # on every coefficient

    def cone(self, name: str) -> list:
        """The ops ``name`` (a parameter, or a factor by its op's output) is used by and every op downstream of them:
        the rows its scales enter. A repeated block's output feeds its stream."""
        reached = {op.output.name for op in self.graph.ops
                   if op.output.name == name or op.param is not None and op.param.name == name}
        while True:
            size = len(reached)
            for op in self.graph.ops:
                if any(t.name in reached for t in op.inputs):
                    reached.add(op.output.name)
            reached |= {block.stream.name for block in self.blocks if block.output.name in reached}
            if len(reached) == size:
                return [op for op in self.graph.ops if op.output.name in reached]

    def status(self, name: str, assumes: tuple, *claims: Iterable[str]) -> Verification:
        """``name``'s coefficients resting on ``assumes`` (its own stated assumptions) and reading ``claims`` besides
        their cone's."""
        read, ops = self.d.claims_read, self.cone(name)
        found = set(read.get(None, ())).union(*claims, *(read.get(op.output.name, ()) for op in ops))
        uncredited = (*sorted(c for c in found if not credited(c)),
                      *sorted({f"{op.kind} rules" for op in ops if op.output.name not in read}))
        stated = dict.fromkeys((*assumes, *(s for op in ops for s in self.op_stated.get(op.output.name, ())),
                                *self.graph_stated))
        level = Level.STATED if stated else Level.DERIVED if uncredited else Level.PROVED
        return Verification(level, uncredited, tuple(s.name for s in stated))


def statuses(d, rules: Mapping, rendered: Mapping[str | None, Iterable[str]]) -> dict[str, dict[str, Verification]]:
    """By rule (a parameter's) and coefficient with a value, its `Verification`; ``rendered``: the claims `parameterize`
    read, by parameter (None: for every one)."""
    from .parameterization import COEFFICIENTS     # cycle: parameterization imports this module
    from .sde import Undetermined
    reads, out = Reads(d), {}
    for name, rule in rules.items():
        base = reads.status(name, rule.assumes, rendered.get(None, ()), rendered.get(name, ()))
        out[name] = {c: replace(base, level=Level.UNDETERMINED) if isinstance(v, Undetermined) else base
                     for c in COEFFICIENTS if (v := getattr(rule, c)) is not None}
    return out


def factor_statuses(d) -> dict[str, Verification]:
    """By derived factor (a free module's or a marker's multiplier), its `Verification`."""
    reads = Reads(d)
    return {name: reads.status(name, d.param_stated.get(name, ())) for name in d.factors}


def failed(rules: Mapping, misses: Mapping[str, Iterable[str]]) -> dict:
    """``rules`` with every determined coefficient of each parameter in ``misses`` (name -> its misses)
    `Level.CONFORMANCE_FAILED`."""
    out = dict(rules)
    for name, found in misses.items():
        rule = rules[name]
        out[name] = replace(rule, verification={
            c: s if s.level is Level.UNDETERMINED else replace(s, level=Level.CONFORMANCE_FAILED,
                                                                misses=(*s.misses, *found))
            for c, s in rule.verification.items()})
    return out


def summary(rules: Mapping) -> str:
    """Counts per level, then the parameters at each level (with the coefficients there, where not all of theirs)."""
    counts = {level: 0 for level in Level}
    at: dict[Level, list[str]] = {level: [] for level in Level}
    for name, rule in rules.items():
        found = rule.verification
        for level in Level:
            coefficients = [c for c, s in found.items() if s.level is level]
            counts[level] += len(coefficients)
            if coefficients:
                at[level].append(name if len(coefficients) == len(found) else f"{name} [{' '.join(coefficients)}]")
    levels = list(reversed(Level))
    return "\n".join([", ".join(f"{counts[level]} {level.value}" for level in levels),
                      *(f"{level.value}: {', '.join(at[level])}" for level in levels if at[level])])
