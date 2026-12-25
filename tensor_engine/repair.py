"""Minimal repair of a conflicted derivation: the fewest free multipliers to insert so that it derives without conflict.

The menu is a free scale op (`Graph.scale` without a factor) at each edge (consumer, slot), but the sites that provably
cannot help: an edge reading a graph input that is not dense features (an index, not a scale), a stream's own edge, and
a slot the consumer reads at degree 0 (`Primitive.rescaling`: scaling it moves nothing). A set H repairs the graph when
the ordinary derivation of the graph with H inserted (`derive_for`) is stable and meets the desiderata: sufficiency is
always shown by that real derivation, and each inserted multiplier's exponent is the one it derives. The saturated graph
(a free multiplier at every site) only proposes: under `TRANSPARENCY`, every repaired graph's rows are its rows with
the other multipliers at 0, so where it still conflicts no subset repairs (`NoRepair`, its conflict the certificate).

Grades, printed as sentences: MINIMUM (no smaller set in the menu repairs: size 1, as the graph itself conflicts),
FOUND (sufficient, not shown irredundant). Sets of size 2 or more are proposed only as the saturated graph's moved
multipliers (todo: transparency certificates for an irredundant search)."""
from __future__ import annotations

import copy
from dataclasses import dataclass

from . import core
from .assumptions import Assumptions
from .errors import CertificateValidationError, DerivationError
from .exponents import ONE, Mono, Var
from .graph import DENSE, Graph

TRANSPARENCY = ("An inserted multiplier at exponent 0 adds no constraint: its output's rows and desiderata repeat its "
                "input's.")
GRADES = {"MINIMUM": "no smaller set of insertions in this menu repairs it",
          "FOUND": "sufficient; not shown irredundant"}


@dataclass(frozen=True)
class Site:
    """An edge of the menu: input ``slot`` of the op whose output is ``consumer``."""
    consumer: str
    slot: int


@dataclass(frozen=True)
class Repair:
    """Insertions that make the derivation conflict-free: each site's derived multiplier, the repaired derivation, its
    grade, and the sites whose insertion derives the same rules for every parameter and the same multiplier."""
    multipliers: tuple[tuple[Site, Mono], ...]
    derivation: object
    grade: str
    equivalents: tuple[Site, ...] = ()
    remaining: str | None = None    # a stability repair's desiderata conflict (None: conflict-free)


@dataclass(frozen=True)
class NoRepair:
    """The saturated graph's conflict (with every multiplier free): no subset of the menu repairs, certified unless
    ``dropped`` names sites left out of it (`_saturated`)."""
    sites: int
    conflict: str
    dropped: tuple[Site, ...] = ()
    cored: bool = True      # the verified core checked the derivations (without it no conflict is certified)
    proven: bool = True     # the verdict is a proved conflict (stability, `DesiderataConflict`), not abandoned enforcement

    @property
    def certified(self) -> bool:
        return not self.dropped and self.cored and self.proven


SATURATED = Site("", -1)        # the key of the saturated graph's own refusal in `Report.rejected`
MOVED = Site("", -2)            # the key of the refusal of the saturated graph's moved multipliers alone


@dataclass(frozen=True)
class Report:
    graph: Graph
    conflict: str | None            # the graph's own conflict (None: it derives without one; nothing to repair)
    repairs: tuple[Repair, ...]
    no_repair: NoRepair | None
    released: tuple[str, ...]       # the pins (given inits, held axes) whose release alone removes the conflict
    rejected: dict[Site, str]       # menu sites whose insertion the derivation refused, with why

    @property
    def derivation(self):
        """The repaired derivation of the first conflict-free repair (None: none)."""
        return next((r.derivation for r in self.repairs if r.remaining is None), None)

    def _where(self, site: Site) -> str:
        op = self.graph.tensors[site.consumer].producer
        return f"input {site.slot} of {op.kind} {site.consumer}" + (f" ({op.site})" if op.site else "")

    def _tried(self, site: Site) -> str:
        return {SATURATED: "the saturated graph", MOVED: "the saturated graph's moved multipliers alone"}.get(
            site) or f"a multiplier at {self._where(site)}"

    def lines(self) -> list[str]:
        if self.conflict is None:
            return ["the derivation has no conflict: nothing to repair"]
        found = []
        for repair in self.repairs:
            inserts = "; ".join(f"insert multiplier {m} at {self._where(site)}" for site, m in repair.multipliers)
            found.append(f"{inserts} [{repair.grade}: {GRADES[repair.grade]}]" + (
                "" if repair.remaining is None else
                f"; it repairs stability only, the desiderata still conflict: {repair.remaining}"))
            found += [f"  equivalent (equal rules): at {self._where(site)}" for site in repair.equivalents]
        if self.no_repair is not None and self.no_repair.certified:
            found.append(f"no repair in this menu of {self.no_repair.sites} sites [NoRepair, certified: with a free "
                         f"multiplier at every site the derivation still conflicts: {self.no_repair.conflict}]")
        elif self.no_repair is not None:
            left = ", ".join(self._where(site) for site in self.no_repair.dropped)
            why = (f"without the sites {left} (a gauge between multipliers no constrained tensor reads)" if left else
                   "its verdict is not a proved conflict" if not self.no_repair.proven else
                   "without the verified core no conflict is certified")
            found.append(f"no repair found [NoRepair unshown: {why}; the saturated graph does not meet the desiderata: "
                         f"{self.no_repair.conflict}]")
        if not self.repairs and self.no_repair is None:
            found.append("no repair found [NoRepair unshown: neither a single site nor the saturated graph's moved "
                         "multipliers repair it, though the saturated graph does]")
        found += [f"release the pin: {pin} alone removes the conflict" for pin in self.released]
        found += [f"not tried: {self._tried(site)}, refused: {why}" for site, why in self.rejected.items()]
        if self.repairs or self.no_repair is not None:
            found.append(f"premise: {TRANSPARENCY}")
        return found

    def __str__(self) -> str:
        return "\n".join(self.lines())


def menu(graph: Graph) -> list[Site]:
    """The menu's sites, in canonical op order (`Graph.canonical_ops`), then slot."""
    from .primitives import of
    found = []
    for op in graph.canonical_ops():
        rescaling = of(op).rescaling(op)
        for slot, x in enumerate(op.inputs):
            if x.producer is None and x.encoding != DENSE or op.stream_input == slot:
                continue
            if rescaling.degrees.get(slot) == 0 and not any(slot in tie for tie in rescaling.ties):
                continue
            found.append(Site(op.output.name, slot))
    return found


def inserted(graph: Graph, sites, factor: Mono | None = None) -> tuple[Graph, dict[Site, str]]:
    """A copy of ``graph`` with a scale op (``factor``; None: free) at each site, and each inserted multiplier's name."""
    g = copy.deepcopy(graph)
    names = {}
    for site in sites:
        consumer = g.tensors[site.consumer].producer
        name = f"repair_{site.consumer}_{site.slot}"
        out = g.scale(consumer.inputs[site.slot], factor, name)
        g.ops.remove(out.producer)
        g.ops.insert(g.ops.index(consumer), out.producer)
        consumer.inputs = tuple(out if i == site.slot else x for i, x in enumerate(consumer.inputs))
        names[site] = name
    return g, names


def _conflict(graph: Graph, optimizer, assumptions, init_independent_of, init):
    """(derivation, None) where ``graph`` derives stable with every desideratum met (`Derivation.unmet` empty: no
    conflict, no abandoned enforcement), else (its derivation where it is stable, else None; what is unmet)."""
    from .solve import Infeasible, derive_for
    try:
        d = derive_for(graph, optimizer, assumptions, init_independent_of, init)
    except Infeasible as error:
        return None, str(error)
    unmet = d.unmet()
    if "conflict" in unmet:
        return d, "; ".join(f"[{ray}] {report.conflict}" for ray, report in unmet["conflict"].items())
    return d, "; ".join(f"unmet {family}: {bad}" for family, bad in unmet.items()) or None


def _rules(d, params) -> tuple:
    return tuple((name, d.params[name].sigma, d.params[name].mu) for name in sorted(params))


def find(graph: Graph, optimizer, assumptions: Assumptions = Assumptions(), init_independent_of: tuple[str, ...] = (),
         init: dict | None = None) -> Report:
    """The repair `Report` of ``graph`` derived for ``optimizer``."""
    def derive(g, held=init_independent_of, given=init):
        return _conflict(g, optimizer, assumptions, held, given)

    stable, conflict = derive(graph)
    if conflict is None:
        return Report(graph, None, (), None, (), {})
    def clears(**released) -> bool:
        try:
            return derive(graph, **released)[1] is None
        except CertificateValidationError:
            raise
        except DerivationError:     # a refused derivation releases nothing
            return False

    released = tuple([f"init_independent_of {axis!r}" for axis in init_independent_of
                      if clears(held=tuple(a for a in init_independent_of if a != axis))]
                     + [f"the given init of {name}" for name in sorted(init or {})
                        if clears(given={k: v for k, v in init.items() if k != name})])
    sites = menu(graph)
    full, no_repair, rejected = _saturated(graph, sites, derive)
    if no_repair is not None and no_repair.certified:
        return Report(graph, conflict, (), no_repair, released, rejected)
    groups: dict[tuple, list] = {}
    for site in sites:
        repaired, inner = inserted(graph, [site])
        try:
            d, left = derive(repaired)
        except CertificateValidationError:
            raise
        except DerivationError as error:
            rejected[site] = str(error)
            continue
        if d is not None and (left is None or stable is None):
            groups.setdefault((left, _rules(d, graph.params), d.factors[inner[site]]), []).append((site, d))
    whole = any(left is None for left, *_ in groups)    # a conflict-free repair outranks a stability one
    grade = "MINIMUM" if core.available() else "FOUND"     # size 0 fails only where the conflict is certified
    repairs = tuple(Repair(((members[0][0], m),), members[0][1], grade, tuple(s for s, _ in members[1:]), left)
                    for (left, _, m), members in groups.items() if left is None or not whole)
    if not repairs and full is not None:
        moved = [site for site, m in full.items() if m != ONE]
        repaired, inner = inserted(graph, moved)
        try:
            d, left = derive(repaired)
        except CertificateValidationError:
            raise
        except DerivationError as error:
            d, left = None, str(error)
            rejected[MOVED] = left
        if d is not None and left is None:
            repairs = (Repair(tuple((site, d.factors[inner[site]]) for site in moved), d, "FOUND"),)
    return Report(graph, conflict, repairs, None if repairs else no_repair, released, rejected)


def _saturated(graph: Graph, sites: list[Site], derive):
    """The saturated graph's verdict: (each site's derived multiplier where it derives without conflict, else None;
    `NoRepair` where it conflicts, else None; refusals). A site an unbounded ray moves (a gauge between multipliers
    no constrained tensor reads) is dropped and the derivation retried: a NoRepair found without it is uncertified."""
    from .solve import Unbounded
    dropped: list[Site] = []
    while True:
        kept = [site for site in sites if site not in dropped]
        saturated, names = inserted(graph, kept)
        try:
            d, conflict = derive(saturated)
        except CertificateValidationError:
            raise
        except Unbounded as error:
            moved = [site for site in kept if Var("alpha", names[site]) in error.ray]
            if not moved:
                return None, None, {SATURATED: str(error)}
            dropped.append(moved[-1])       # the most downstream: the gauge's other members stay
            continue
        except DerivationError as error:
            return None, None, {SATURATED: str(error)}
        if conflict is not None:
            proven = d is None or bool(d.desiderata_conflicts)
            return None, NoRepair(len(kept), conflict, tuple(dropped), core.available(), proven), {}
        return {site: d.factors[names[site]] for site in kept}, None, {}
