"""The least-deficit report of a ray where stability makes the desiderata infeasible (`solve.DesiderataConflict`).

The requirements are the desiderata before `solve._pruned` (pruning is valid only where every one holds). They are
taken in stages, upstream first: one stage per tie class of `Graph.canonical_classes` (depth, then structural key; never
names or list positions) and family (`assumptions.DESIDERATA` index). A stage's members share one slack s (each
alternative ``a <= b`` relaxed to ``a - s <= b``): its level is the least s over stability (rows, case splits and
imposed scales) with every earlier stage held at its own level: it bounds the worst member's shortfall, so tied
siblings share one level (not a per-member split). A level is proved by a bound proof (`uniqueness.Space`) the verified core checks (`Core/Deficit.lean`,
`deficit_sound`). A stage is *forced* where the proof needs no earlier stage (its level is then the least over every
order and weighting of the requirements), else *traded*: each proof leaf gives ``s + sum_j w_j s_j >= c`` over the
earlier stages it weighs (`DEFICIT_PRIORITY`; read off the accepted proof, the core certifies only the level). Total deficit is not reported: a weighted sum changes with how a model
is spelled, the staged levels do not."""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from functools import cached_property
from fractions import Fraction

from . import core
from .assumptions import DESIDERATA
from .desiderata import Desideratum
from .errors import CaseSplitLimitError, CertificateValidationError, DerivationError
from .exponents import Mono, ray_label
from .lp import Certificate, NoAlternatives, Row, carriers, combination, complete_point, dot

DEFICIT_PRIORITY = ("Where the desiderata conflict, earlier requirements (upstream first, then by family) keep the least "
                    "shortfall stability allows them, and a traded requirement's shortfall is the least given theirs.")
MAX_IMPROVEMENTS = 64       # points a stage's search may move through before its level is left unsettled
MAX_LPS = 2000              # LPs one report's proof searches may spend (past it a stage is unsettled, never forced)


@dataclass(frozen=True)
class Trade:
    """One proof leaf's certified inequality: the stage's slack plus ``rates`` (earlier stage index, weight) times
    theirs is at least ``bound``."""
    rates: tuple[tuple[int, Fraction], ...]
    bound: Fraction


@dataclass(frozen=True)
class Stage:
    """Requirements held jointly to a shortfall of ``level`` (an exponent along the ray; 0: all met). ``forced``: the
    level is the least stability alone allows; ``trades`` otherwise. ``certified``: the core accepted the level's proof
    (None where the level is 0, which needs none); ``unsettled``: why no level was found (the later stages are not
    reported)."""
    members: tuple[Desideratum, ...]
    level: Fraction | None
    forced: bool = False
    trades: tuple[Trade, ...] = ()
    certified: bool | None = None
    unsettled: str = ""

    @property
    def short(self) -> bool:
        return self.level is not None and self.level > 0


@dataclass(frozen=True)
class Deficits:
    """A conflicted ray's stages, in priority order."""
    stages: tuple[Stage, ...]


def stages(graph, requirements) -> list[tuple[Desideratum, ...]]:
    """The requirements grouped by tie class and family, upstream first. A requirement whose op is not in the graph
    raises (every desideratum is built at one op, `Desideratum.at`)."""
    position = {op.output.name: (level, tie) for level, ties in enumerate(graph.canonical_classes())
                for tie, ops in enumerate(ties) for op in ops}
    keyed: dict[tuple, list[Desideratum]] = {}
    for item in requirements:
        if item.at not in position:
            raise DerivationError(f"{item.why}: requirement at {item.at!r}, which no op of the graph outputs")
        keyed.setdefault((*position[item.at], DESIDERATA.index(item.family)), []).append(item)
    return [tuple(keyed[key]) for key in sorted(keyed)]


def _relaxed(alternatives: list[Row], slack: int) -> list[Row]:
    return [({**form, slack: Fraction(-1)}, bound) for form, bound in alternatives]


def _residual(point: list[Fraction], members: list[list[Row]]) -> Fraction:
    """The least shared slack that lets each member have an alternative holding at ``point``."""
    return max(min(dot(form, point) - bound for form, bound in alternatives) for alternatives in members)


def _leaves(proof, rows: list[Row], disjunctions: list[list[Row]]):
    """(rows reached, multipliers) of each leaf of a bound proof; empty cases give no inequality."""
    if proof[0] == "leaf":
        yield rows, proof[1]
    elif proof[0] == "split":
        for alternative, child in zip(disjunctions[proof[1]], proof[2]):
            yield from _leaves(child, rows + [alternative], disjunctions)


def _trades(proof, base: list[Row], disjunctions, earlier: list[int], pins: dict[int, Fraction]) -> tuple[Trade, ...]:
    """Each leaf's ``s + sum_j w_j s_j >= P - B``: its combination is ``-s - sum_j w_j s_j + (pins)``, bounded by B."""
    found = []
    for rows, dual in _leaves(proof, base, disjunctions):
        form = combination(rows, dual)
        bound = sum((y * rows[r][1] for r, y in dual.items()), Fraction(0))
        rates = tuple((j, -form[s]) for j, s in enumerate(earlier) if form.get(s, 0))
        trade = Trade(rates, sum((c * pins[i] for i, c in form.items() if i in pins), Fraction(0)) - bound)
        if trade not in found:
            found.append(trade)
    return tuple(found)


def _outcome(budget: list[int], names, base, pins, point, disjunctions, slack: int, extra: list[int]):
    """`uniqueness.Space.outcome` of the least ``slack``, charged to ``budget`` (raises `DerivationError` past it)."""
    space = _space(names, base, pins, point, disjunctions, budget[0])
    try:
        return space.outcome({slack: Fraction(-1)}, tuple(extra))
    finally:
        budget[0] -= space.lps


def _space(names, base, pins, point, disjunctions, max_lps: int):
    from .uniqueness import Space      # (it imports solve, which imports this module)
    return Space(Certificate("deficit", names, [""] * len(base), base, sorted(pins), point, [], disjunctions), max_lps)


def _least(budget, names, base, pins, point, disjunctions, slack: int, earlier: list[int]):
    """The least ``slack`` over the rows and disjunctions with the pins and ``earlier`` fixed at ``point``: (its point,
    its proof), or (a point with slack <= 0, None) once one is found."""
    for _ in range(MAX_IMPROVEMENTS):
        if point[slack] <= 0:
            return point, None
        outcome = _outcome(budget, names, base, pins, point, disjunctions, slack, earlier)
        if isinstance(outcome, tuple):
            return point, outcome
        point = outcome.point
    raise CaseSplitLimitError(f"the least shortfall moved through {MAX_IMPROVEMENTS} points without settling")


def least_deficit(graph, base: list[Row], names: list[str], pins: dict[int, Fraction], hard: list[list[Row]],
                  requirements: list[tuple[Desideratum, list[Row]]]) -> Deficits:
    """`Deficits` of the requirements (each with its exact alternatives over ``names``' variables) over the ``base`` rows
    and the ``hard`` disjunctions with the pins fixed. Raises `CertificateValidationError` where the core rejects a
    proof the search made."""
    grouped = stages(graph, [item for item, _ in requirements])
    rows_of = {id(item): alternatives for item, alternatives in requirements}
    n = len(names)
    names = names + [f"s{k}" for k in range(len(grouped))]
    try:
        chosen = carriers(base, n, pins, hard)
    except NoAlternatives as error:
        raise DerivationError(f"stability's own case splits are infeasible: {error}") from error
    point = complete_point(base + chosen, n, pins) + [Fraction(0)] * len(grouped)
    disjunctions = list(hard)
    found: list[Stage] = []
    budget = [MAX_LPS]
    for k, members in enumerate(grouped):
        slack = n + k
        relaxed = [_relaxed(rows_of[id(m)], slack) for m in members]
        point = point[:slack] + [max(_residual(point, [rows_of[id(m)] for m in members]), Fraction(0))] \
            + point[slack + 1:]
        disjunctions += relaxed
        earlier = list(range(n, slack))
        held = [point[s] for s in earlier]
        try:
            point, proof = _least(budget, names, base, pins, point, disjunctions, slack, earlier)
        except CertificateValidationError:
            raise
        except DerivationError as error:     # a case-split limit included
            found.append(Stage(members, None, unsettled=str(error)))
            break
        assert [point[s] for s in earlier] == held, "the search moved an earlier stage's level"
        if proof is None:
            point[slack] = Fraction(0)
            found.append(Stage(members, Fraction(0)))
            continue
        level = point[slack]
        reduced = list(hard) + relaxed
        try:
            forced = _outcome(budget, names, base, pins, point, reduced, slack, [])
        except CertificateValidationError:
            raise
        except DerivationError:     # past the budget: traded (its trades hold whether or not it is forced)
            forced = None
        if isinstance(forced, tuple):
            certified = _certify(names, base, pins, point, reduced, slack, [], forced)
            found.append(Stage(members, level, True, certified=certified))
        else:
            certified = _certify(names, base, pins, point, disjunctions, slack, earlier, proof)
            found.append(Stage(members, level, False, _trades(proof, base, disjunctions, earlier, pins), certified))
    return Deficits(tuple(found))


def _form(entries: dict[int, Fraction]) -> str:
    return ",".join(f"{i}:{q}" for i, q in sorted(entries.items())) or "-"


def _rows(rows: list[Row]) -> str:
    return " ".join(f"{bound} {_form(form)}" for form, bound in rows)


def _proof(proof) -> str:
    if proof[0] == "split":
        return f"S {proof[1]} {len(proof[2])} " + " ".join(_proof(child) for child in proof[2])
    return f"{'L' if proof[0] == 'leaf' else 'E'} {_form(proof[1])}"


def request(base: list[Row], pins: list[int], point: list[Fraction], disjunctions: list[list[Row]], slack: int,
            earlier: list[int], proof) -> str:
    """The core's ``deficit`` request (`Core/Deficit.lean`): one line per item."""
    return "\n".join(["deficit", f"rows {_rows(base)}", f"fixed {','.join(map(str, pins + earlier)) or '-'}",
                      f"point {' '.join(map(str, point))}", *(f"disj {_rows(d)}" for d in disjunctions),
                      f"slack {slack}", f"proof {_proof(proof)}"])


def _certify(names, base, pins, point, disjunctions, slack, earlier, proof) -> bool | None:
    """The core's verdict on a stage's level (None without the core: uncertified)."""
    if not core.available():
        return None
    reply = core.request(request(base, sorted(pins), point, disjunctions, slack, earlier, proof))
    if reply != "ok accepted":
        raise CertificateValidationError(f"the core rejects the least shortfall {point[slack]} of {names[slack]}: "
                                         f"{reply}")
    return True


@dataclass(frozen=True)
class Unenforced:
    """A tensor no desideratum covers on the ray, why, and its shortfall at the returned point (None: none shown)."""
    tensor: str
    reason: str
    shortfall: Fraction | None


@dataclass(frozen=True, repr=False)
class Report:
    """A conflicted ray as `Derivation.unmet` reports it: the conflict, each short stage with whether the returned
    point's upper-bound readings show the shortfall (``proved``: only then "falls short"), and the unenforced
    tensors."""
    conflict: object                    # `solve.DesiderataConflict`
    weights: dict[str, Fraction]
    upper: Callable[[Desideratum], Fraction | None] = field(compare=False)  # a member's upper-bound shortfall (None: none)
    unenforced: tuple[Unenforced, ...] = ()

    @cached_property
    def stages(self) -> tuple[tuple[Stage, bool], ...]:
        """Each stage, found when first read, and whether it is proved: some member's upper shortfall reaches the level."""
        found = () if self.conflict.deficits is None else self.conflict.deficits.stages
        return tuple((stage, bool(stage.short) and any((u := self.upper(m)) is not None and u >= stage.level
                                                        for m in stage.members)) for stage in found)

    def _by(self, level: Fraction) -> str:
        if len(self.weights) == 1:
            return f"by {Mono.of(**{next(iter(self.weights)): -level})}"
        return f"by {level} along the ray {ray_label(self.weights)}"

    def lines(self) -> list[str]:
        found = [str(self.conflict)]
        names = {k: ("[{}]" if len(stage.members) == 1 else "the worst of [{}]").format(
            "; ".join(m.why for m in stage.members)) for k, (stage, _) in enumerate(self.stages)}
        for stage, proved in self.stages:
            what = "; ".join(m.why for m in stage.members)
            what = what if len(stage.members) <= 1 else f"the worst of [{what}]"
            if stage.unsettled:
                found.append(f"{what or 'the requirements'}: no least shortfall found ({stage.unsettled}); later "
                             "requirements not examined")
                continue
            if not stage.short:
                continue
            reading = (f"falls short {self._by(stage.level)}" if proved else
                       f"its witnessed terms fall short {self._by(stage.level)}; the upper-bound reading at the "
                       "returned point does not show it")
            if stage.forced:
                how = ("forced: under the pins and imposed scales no point does better, whatever the order or weighting "
                       "of the other requirements")
            else:
                how = "traded, by case of its proof: " + "; ".join(
                    "its shortfall" + "".join(f" + {w} x that of {names[j]}" for j, w in trade.rates)
                    + f" >= {trade.bound}" for trade in stage.trades)
            certified = {True: "level certified", None: "level uncertified (no verified core)"}[stage.certified]
            found.append(f"{what}: {reading} [{how}; {certified}]")
        if any(not stage.forced and stage.short for stage, _ in self.stages):
            found.append(f"premise: {DEFICIT_PRIORITY}")
        found += [f"unenforced: {u.tensor} ({u.reason})"
                  + ("" if u.shortfall is None else f", short {self._by(u.shortfall)} at the returned point")
                  for u in self.unenforced]
        return found

    def __str__(self) -> str:
        return "\n".join(self.lines())

    __repr__ = __str__
