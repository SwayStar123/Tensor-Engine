"""The architecture part of Theorem S (`docs/research/cross_arch_conversion.md`) between two traced models: per target
group its role-matched source groups, kappa on each side, the exposure ratio e_h / e_g, its additive shares and gates.

Theory only: no data statistic, measurement or conversion (alpha, rho_h and c_B stay experiment side).

Role matching. The criterion (`docs/research/cross_arch_constants.md` section 1) is necessary: equal stream position,
stream side, fans and vector flag (`ParamRole.geometry`), equal transform and manifold, and equal forward exponents
(`FORWARD_COEFFICIENTS`) on the scaling axes both models declare; an axis one model alone scales is a reported
difference, so heads and experts are told apart only where both models name them. The step coefficients' exponents
(`STEP_COEFFICIENTS`) are differences, not criteria: they carry the gradient's scale, which the Jacobian and exposure
changes Theorem S converts move (a routed expert's eps, SGD's lr). Among the candidates meeting it, the
paths into the stream writes and outputs (`ParamRole.paths`) pick the match at the finest agreement where the candidates
are interchangeable: the exact key, else a shared path, else a shared destination (stream write and the structure
feeding it, or output: a gate or mask inserted on the path changes only the labels). A set of interchangeable
candidates (equal counts, each pairing at that agreement) pairs in graph order; anything else is ambiguous and stays
unmatched with its candidates. The memberwise group count (`group`, routed experts) is a difference, not a criterion.
Factorised maps (`roles.factor_chains`) match a single group of the other model when their composite (first factor's
fans in, last's out) meets the criterion with every factor's transform, for groups the single matching left over or
gave to a member of the chain: the rate splits flat over the factors (`FACTORISED_RATE_SPLIT`).
"""
from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction

from .assumptions import FACTORISED_RATE_SPLIT, DataLaw, Stated
from .exponents import Envelope, Mono, normal
from .param_geometry import param_geometry
from .parameterization import Status
from .roles import destination, factor_chains, parameter_roles, shares
from .sde import Exposure, Undetermined
from .step_constants import step_constants

MATCHED_FIELDS = ("position", "side", "fan_in", "fan_out", "vector")
FORWARD_COEFFICIENTS = ("init_std", "multiplier")
STEP_COEFFICIENTS = ("lr", "eps", "weight_decay")
AGREEMENTS = {3: "exact key", 2: "shared path", 1: "shared destination"}


@dataclass(frozen=True)
class SourceMatch:
    """One matched source group: its kappa and the exposure ratio e_h / e_g of the target group to it."""
    name: str
    kappa: float | Undetermined
    exposure: Exposure


@dataclass(frozen=True)
class GroupPart:
    """A target group's architecture part. ``kappa``: its loss-aligned output step per unit base lr at init
    (`StepConstants.function_space` ``aligned``, exact to first order; the whole step's ``rms`` is a lower bound),
    Theorem S's kappa with Adam's sqrt(B_g) inside. Under the matching, to first order kappa c = ``share`` x the sum of
    the matched sources' kappa_g c_g; ``factors``: the target chain it is one factor of. ``agreement``: how its paths
    match (`AGREEMENTS`); ``unmatched``: why it has no match; ``shares``, ``gates``: `roles.shares`,
    `ParamRole.gates`."""
    name: str
    kappa: float | Undetermined
    exposure: Exposure
    matches: tuple[SourceMatch, ...] = ()
    share: Fraction = Fraction(1)
    factors: tuple[str, ...] = ()
    agreement: str | None = None
    unmatched: str | None = None
    shares: tuple[str, ...] = ()
    gates: tuple[str, ...] = ()
    differences: tuple[str, ...] = ()


@dataclass(frozen=True)
class ArchitecturePart:
    """By target group, its `GroupPart`; the source groups no target matched, with why; the axes one model alone scales;
    every assumption the kappas and the matching rest on."""
    groups: dict[str, GroupPart]
    unmatched_sources: dict[str, str]
    differences: tuple[str, ...]
    stated: tuple[Stated, ...]


@dataclass(frozen=True)
class _Unit:
    """A group, or a chain's composite, as the matcher reads it: ``forward`` and ``stepping`` the
    `FORWARD_COEFFICIENTS` and `STEP_COEFFICIENTS` exponents on the common axes, None for a composite (not compared)."""
    names: tuple[str, ...]
    geometry: tuple[str, ...]
    step: tuple[str, str] | None
    forward: tuple | None
    stepping: tuple | None
    paths: tuple[str, ...]
    group: str


def _on_axes(x, axes: set[str]):
    """``x`` along ``axes`` only, the others held fixed; an undetermined coefficient as such."""
    if isinstance(x, (Mono, Envelope)):
        groups = x.groups if isinstance(x, Envelope) else ((x,),)
        return normal(tuple(tuple(Mono.from_dict({a: p for a, p in m.powers if a in axes}) for m in g)
                            for g in groups))
    return "undetermined" if isinstance(x, Undetermined) else x


class _Model:
    """One model's stepped groups (graph order) as units, its factor chains' composites and its shares."""

    def __init__(self, model, optimizer, axes: set[str]):
        graph = model.graph
        self.rules = model.rules
        self.roles = parameter_roles(graph)
        geometry = param_geometry(graph)
        order = list(dict.fromkeys(op.param.name for op in graph.ops if op.param is not None))
        self.stepped = [name for name in order if self.rules[name].status is Status.STEPPED]
        self.units = {}
        for name in self.stepped:
            param, role = graph.params[name], self.roles[name]
            step = (repr(optimizer.transform_for(param, geometry[name])),
                    repr(optimizer.manifold_for(param, geometry[name])))
            forward, stepping = (tuple(_on_axes(getattr(self.rules[name], c), axes) for c in coefficients)
                                 for coefficients in (FORWARD_COEFFICIENTS, STEP_COEFFICIENTS))
            self.units[name] = _Unit((name,), tuple(role.geometry[f] for f in MATCHED_FIELDS), step, forward,
                                     stepping, role.paths, role.geometry["group"])
        self.chains = [self._composite(chain) for chain in factor_chains(graph)
                       if all(name in self.units for name in chain)]
        self.shares = shares(graph)

    def _composite(self, chain: tuple[str, ...]) -> _Unit:
        """The chain's map: it reads like its first factor (an input read, the side) and writes like its last; dense
        (``const`` group) unless every factor has one group count."""
        first, last = (self.roles[chain[0]].geometry, self.roles[chain[-1]].geometry)
        reads = first["position"] == "input"
        geometry = {"position": first["position"] if reads else last["position"],
                    "side": last["side"] if last["side"] == "out" else first["side"],
                    "fan_in": first["fan_in"], "fan_out": last["fan_out"], "vector": "false"}
        steps = {self.units[name].step for name in chain}
        groups = {self.units[name].group for name in chain}
        return _Unit(chain, tuple(geometry[f] for f in MATCHED_FIELDS), steps.pop() if len(steps) == 1 else None,
                     None, None, self.roles[chain[0 if reads else -1]].paths,
                     groups.pop() if len(groups) == 1 else "const")


def _compatible(a: _Unit, b: _Unit) -> bool:
    return (a.geometry == b.geometry and a.step is not None and a.step == b.step
            and (a.forward is None or b.forward is None or a.forward == b.forward))


def _agreement(a: _Unit, b: _Unit) -> int:
    """3 equal paths, 2 a shared path, 1 a shared destination (`roles.destination`), else 0."""
    if a.paths == b.paths:
        return 3
    if set(a.paths) & set(b.paths):
        return 2
    return 1 if {destination(p) for p in a.paths} & {destination(p) for p in b.paths} else 0


def _components(edges: set[tuple[str, str]]) -> list[tuple[set[str], set[str]]]:
    """The connected components of a bipartite candidate graph, as (sources, targets)."""
    parent: dict[tuple[int, str], tuple[int, str]] = {}

    def root(node):
        while parent.setdefault(node, node) != node:
            node = parent[node]
        return node
    for s, t in edges:
        parent[root((0, s))] = root((1, t))
    found: dict[tuple[int, str], tuple[set[str], set[str]]] = {}
    for node in list(parent):
        found.setdefault(root(node), (set(), set()))[node[0]].add(node[1])
    return list(found.values())


def _paired(edges: set, left: list, right: list) -> tuple[list, list]:
    """A level's candidate pairs split by component: the interchangeable ones (equal counts, every pair a candidate)
    paired in graph order (``left``, ``right``), the others returned as ambiguous (lefts, rights)."""
    pairs, ambiguous = [], []
    for lefts, rights in _components(edges):
        if len(lefts) == len(rights) and all((a, b) in edges for a in lefts for b in rights):
            pairs += zip(sorted(lefts, key=left.index), sorted(rights, key=right.index))
        else:
            ambiguous.append((lefts, rights))
    return pairs, ambiguous


class _Matcher:
    """Role matching π (module docstring): ``matched`` target -> source names, ``factors`` target -> its chain."""

    def __init__(self, source: _Model, target: _Model):
        self.source, self.target = source, target
        self.matched: dict[str, tuple[str, ...]] = {}
        self.factors: dict[str, tuple[str, ...]] = {}
        self.agreement: dict[str, int] = {}
        self.ambiguous: dict[str, str] = {}             # by "s:" / "t:" name
        self.bound: set[str] = set()                    # the members of matched chains
        self._singles()
        self._chains(target.chains, source.units, factorised_target=True)
        self._chains(source.chains, target.units, factorised_target=False)

    def _singles(self) -> None:
        src, tgt = self.source.units, self.target.units
        levels = {(s, t): _agreement(src[s], tgt[t]) for s in src for t in tgt if _compatible(src[s], tgt[t])}
        for level in (3, 2, 1):
            taken = {name for names in self.matched.values() for name in names}
            edges = {(s, t) for (s, t), found in levels.items() if found == level and s not in taken
                     and t not in self.matched and f"s:{s}" not in self.ambiguous and f"t:{t}" not in self.ambiguous}
            pairs, ambiguous = _paired(edges, self.source.stepped, self.target.stepped)
            for s, t in pairs:
                self.matched[t] = (s,)
                self.agreement[t] = level
            for sources, targets in ambiguous:
                for t in targets:
                    self.ambiguous[f"t:{t}"] = f"several candidates sharing its {AGREEMENTS[level]}: {sorted(sources)}"
                for s in sources:
                    self.ambiguous[f"s:{s}"] = f"several candidates sharing its {AGREEMENTS[level]}: {sorted(targets)}"

    def _chains(self, chains: list[_Unit], singles: dict[str, _Unit], factorised_target: bool) -> None:
        """Match the chains of one model to single groups of the other, as `_singles` does, where the group's partners
        (if any) are the chain's members and the members' partners at most that group; ambiguity leaves both as they
        were."""
        member_side, single_side = ("t", "s") if factorised_target else ("s", "t")
        order = [chain.names for chain in chains]
        for level in (3, 2, 1):
            edges = {(name, chain.names) for chain in chains if not self.bound & set(chain.names)
                     for name, unit in singles.items()
                     if _compatible(unit, chain) and _agreement(unit, chain) == level
                     and self._partners(name, single_side) <= set(chain.names)
                     and all(self._partners(member, member_side) <= {name} for member in chain.names)}
            for single, chain in _paired(edges, list(singles), order)[0]:
                if not self.bound & set(chain):
                    self._bind(single, chain, level, factorised_target)

    def _bind(self, single: str, chain: tuple[str, ...], level: int, factorised_target: bool) -> None:
        """Match ``chain`` to ``single``, replacing their earlier matches."""
        self.bound |= set(chain)
        targets, sources = (set(chain), {single}) if factorised_target else ({single}, set(chain))
        for name, other in list(self.matched.items()):
            if name in targets or sources & set(other):
                del self.matched[name]
                self.factors.pop(name, None)
        if factorised_target:
            for member in chain:
                self.matched[member] = (single,)
                self.factors[member] = chain
                self.agreement[member] = level
        else:
            self.matched[single] = chain
            self.agreement[single] = level

    def _partners(self, name: str, side: str) -> set[str]:
        """The other model's groups a group of the ``side`` ("s" or "t") model is matched to."""
        if side == "t":
            return set(self.matched.get(name, ()))
        return {t for t, sources in self.matched.items() if name in sources}

    def why(self, name: str, side: str) -> str:
        """Why a group of the ``side`` ("s" or "t") model is unmatched."""
        if f"{side}:{name}" in self.ambiguous:
            return self.ambiguous[f"{side}:{name}"]
        mine, other = ((self.source, self.target) if side == "s" else (self.target, self.source))
        if name not in mine.units:
            return f"not stepped ({mine.rules[name].status.value})"
        unit = mine.units[name]
        mate = "t" if side == "s" else "s"

        def held(o: str) -> str:
            partners = self._partners(o, mate)
            return f"matched to {sorted(partners)}" if partners else "ambiguous"
        close = [f"{o} ({held(o)})" for o, u in other.units.items() if _compatible(unit, u) and _agreement(unit, u)]
        if close:
            return f"its candidates are taken: {', '.join(close)}"
        return "no candidate"


def _kappas(model, optimizer, betas, batch, seq_len, data) -> tuple[dict[str, float | Undetermined], tuple]:
    """Each group's kappa (`GroupPart`), or why it is undetermined, and what the step constants state."""
    try:
        constants = step_constants(model, optimizer, betas=betas, batch=batch, seq_len=seq_len, data=data)
    except NotImplementedError as error:
        refused = Undetermined(f"first-step constants refused: {error}")
        return {name: refused for name in model.graph.params}, ()
    stepped = {name for name, _ in constants.params}
    absent = Undetermined("no first step at init (its gradient is zero there, or it is not stepped)")
    return {name: constants.function_space({name})["aligned"] if name in stepped else absent
            for name in model.graph.params}, constants.stated


def _differences(source: _Unit, target: _Unit) -> tuple[str, ...]:
    """What a match leaves different: the paths one side alone has, the member group counts, the step coefficients'
    exponents on the common axes (a composite's are not compared)."""
    found = [f"source only: {p}" for p in source.paths if p not in target.paths]
    found += [f"target only: {p}" for p in target.paths if p not in source.paths]
    found += [f"group: {source.group} (source), {target.group} (target)"] if source.group != target.group else []
    if source.stepping is None or target.stepping is None:
        return (*found, "factorised: the factors' exponents are not compared")
    return (*found, *(f"{c}: {x} (source), {y} (target)" for c, x, y in
                      zip(STEP_COEFFICIENTS, source.stepping, target.stepping) if x != y))


def _ratio(h: Exposure, g: Exposure) -> Exposure:
    return Exposure(h.scale - g.scale, h.constant / g.constant)


def architecture_part(source, target, optimizer, *, betas: tuple[float, float], batch: int, seq_len: int,
                      data: DataLaw | None = None) -> ArchitecturePart:
    """Theorem S's architecture part from ``source`` (A) to ``target`` (B), two `torch_model.GraphModel`s (a traced
    graph with its rules at a shape: what the step constants run on) rendered for ``optimizer``. ``betas``, ``batch``,
    ``seq_len``, ``data``: the first step's (`step_constants.step_constants`). A model whose first-step constants refuse
    gets every kappa undetermined with the refusal; matching, exposures and shares are reported regardless."""
    source_axes, target_axes = source.graph.scaling_axes, target.graph.scaling_axes
    common = source_axes & target_axes
    a, b = _Model(source, optimizer, common), _Model(target, optimizer, common)
    matcher = _Matcher(a, b)
    kappa_a, stated_a = _kappas(source, optimizer, betas, batch, seq_len, data)
    kappa_b, stated_b = _kappas(target, optimizer, betas, batch, seq_len, data)
    groups = {}
    for name, rule in target.rules.items():
        role = b.roles[name]
        common_fields = {"name": name, "kappa": kappa_b[name], "exposure": rule.exposure, "gates": role.gates,
                         "shares": b.shares.get(name, ())}
        if name not in matcher.matched:
            groups[name] = GroupPart(**common_fields, unmatched=matcher.why(name, "t"))
            continue
        sources = matcher.matched[name]
        chain = matcher.factors.get(name, ())
        mine = b.units[name] if not chain else next(u for u in b.chains if u.names == chain)
        theirs = a.units[sources[0]] if len(sources) == 1 else next(u for u in a.chains if u.names == sources)
        groups[name] = GroupPart(
            **common_fields, matches=tuple(SourceMatch(s, kappa_a[s], _ratio(rule.exposure, source.rules[s].exposure))
                                           for s in sources),
            share=Fraction(1, len(chain)) if chain else Fraction(1), factors=chain,
            agreement=AGREEMENTS[matcher.agreement[name]], differences=_differences(theirs, mine))
    taken = {s for names in matcher.matched.values() for s in names}
    unmatched_sources = {name: matcher.why(name, "s") for name in source.rules if name not in taken}
    axes = [f"scaled by the source only: {sorted(source_axes - target_axes)}"] if source_axes - target_axes else []
    axes += [f"scaled by the target only: {sorted(target_axes - source_axes)}"] if target_axes - source_axes else []
    policy = (FACTORISED_RATE_SPLIT,) if any(g.factors or len(g.matches) > 1 for g in groups.values()) else ()
    return ArchitecturePart(groups, unmatched_sources, tuple(axes), tuple(dict.fromkeys(stated_a + stated_b + policy)))
