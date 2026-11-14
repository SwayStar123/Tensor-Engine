"""Theorem S's architecture part: structural matches, init kappa and its ratios, exposures, shares and gates; no fitted
constants.

Role matching requires equal `MATCHED_FIELDS`, transform, manifold and forward exponents on common scaling axes.
Writes align by feeding structure (`_align`); paths into them rank candidates (`AGREEMENTS`, `_embedded`). Lone pairs
match; units interchangeable by structure pair in graph order only where the units on each side are equivalent in
everything compared, first steps included (`_paired`), so deep models with non-identical layers do not match layer
by layer; ambiguity is reported. The ratio kappa_g / kappa_h is given only where the two models are one function at
init and each group's whole Jacobian is rescaled by one c (`_rescale_map`), as |c|^-(1+d) (`_kappa_ratio`). Factor
chains match through their composite under `FACTORISED_RATE_SPLIT`. Step exponents and member counts are differences.
Axes match by name; a symmetric product cannot distinguish value from gate (reported). See
`docs/research/cross_arch_conversion.md` for Theorem S.
"""
from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass, field, fields, replace
from fractions import Fraction
from itertools import count

from .assumptions import FACTORISED_RATE_SPLIT, KAPPA_AT_INIT, DataLaw, Stated
from .calculus import update_descriptor
from .errors import FirstStepRefused
from .exponents import Envelope, Mono, normal
from .graph import Op, Param, Tensor
from .param_geometry import param_geometry
from .primitives import of
from .primitives.base import PARAM
from .parameterization import PRODUCT_COEFFICIENTS, Status
from .roles import Write, chain_side, factor_chains, product_labels, role_writes, shares, split_path
from .sde import Exposure, Undetermined
from .step_constants import step_constants

MATCHED_FIELDS = ("position", "side", "fan_in", "fan_out", "vector")
FORWARD_COEFFICIENTS = ("init_std", "multiplier")
STEP_COEFFICIENTS = ("lr", "eps", "weight_decay")
AGREEMENTS = {3: "exact key", 2: "shared path", 1: "embedded path"}


@dataclass(frozen=True)
class SourceMatch:
    """One matched source group: its kappa and cosine (`GroupPart`), the exposure ratio e_h / e_g of the target group to
    it, and ``ratio`` kappa_g / kappa_h in closed form under a certified Jacobian-only rescale (`_kappa_ratio`)."""
    name: str
    kappa: float | Undetermined
    cosine: float | Undetermined
    exposure: Exposure
    ratio: float | Undetermined


@dataclass(frozen=True)
class GroupPart:
    """A target group's architecture part. ``kappa``: `KAPPA_AT_INIT`, b / a of the loss's quadratic model along its
    first step per unit base constant; ``cosine``: that step's alignment with -dL/df, a diagnostic (it can exceed 1:
    its rms is a lower bound). Conserving
    kappa c, c = ``share`` x the sum of the matches' ``ratio`` x c_g; ``share`` is None without matches. ``factors``:
    the target chain it is a factor of; ``agreement``: `AGREEMENTS`."""
    name: str
    kappa: float | Undetermined
    cosine: float | Undetermined
    exposure: Exposure
    matches: tuple[SourceMatch, ...] = ()
    share: Fraction | None = None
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


@dataclass(frozen=True, order=True)
class _Reach:
    """One of a group's `ParamRole.paths` into one write (or the outputs): ``write`` the id `_align` gives it (one id
    for two aligned writes), -1 for an input entry; ``reached`` its own model's `roles.Write` (None for an input
    entry), not compared."""
    path: str
    write: int
    reached: Write | None = field(compare=False)


@dataclass(frozen=True)
class _Unit:
    """A group, or a chain's composite, as the matcher reads it: ``forward`` and ``stepping`` the
    `FORWARD_COEFFICIENTS` and `STEP_COEFFICIENTS` exponents on the common axes, ``first_step`` its (kappa, cosine);
    the three None for a composite (not compared)."""
    names: tuple[str, ...]
    geometry: tuple[str, ...]
    step: tuple[str, str] | None
    forward: tuple | None
    stepping: tuple | None
    paths: tuple[_Reach, ...]
    group: str
    first_step: tuple | None


def _on_axes(x, axes: set[str]):
    """``x`` along ``axes`` only, the others held fixed; an undetermined coefficient as such."""
    if isinstance(x, (Mono, Envelope)):
        groups = x.groups if isinstance(x, Envelope) else ((x,),)
        return normal(tuple(tuple(Mono.from_dict({a: p for a, p in m.powers if a in axes}) for m in g)
                            for g in groups))
    return "undetermined" if isinstance(x, Undetermined) else x


class _Model:
    """One model's stepped groups (graph order) as units, its factor chains' composites and its shares; ``roles`` and
    ``reached`` its `roles.role_writes`, ``ids`` its writes' `_align` ids, ``steps`` its groups' (kappa, cosine)."""

    def __init__(self, model, optimizer, axes: set[str], roles, reached, ids: dict[Write, int], steps: dict):
        graph = model.graph
        self.graph, self.rules, self.roles = graph, model.rules, roles
        self.reaches = {name: tuple(sorted(
            [_Reach(path, ids[write], write) for path, writes in reached[name].items()
             for write in writes] + [_Reach(path, -1, None) for path in role.paths if path not in reached[name]]))
            for name, role in roles.items()}
        geometry = param_geometry(graph)
        order = list(dict.fromkeys(op.param.name for op in graph.ops if op.param is not None))
        self.stepped = [name for name in order if self.rules[name].status is Status.STEPPED]
        self.units = {}
        for name in self.stepped:
            param, role = graph.params[name], self.roles[name]
            if self.rules[name].update is None:
                raise ValueError(f"{name}: rules have no recorded optimizer (including loaded rules); "
                                 "render them with parameterize")
            update = update_descriptor(optimizer, param, geometry[name])
            if self.rules[name].update != update:
                raise ValueError(f"{name}: optimizer does not match the one recorded by parameterize")
            step = tuple(repr(x) for x in update[:2])
            forward, stepping = (tuple(_on_axes(getattr(self.rules[name], c), axes) for c in coefficients)
                                 for coefficients in (FORWARD_COEFFICIENTS, STEP_COEFFICIENTS))
            self.units[name] = _Unit((name,), tuple(role.geometry[f] for f in MATCHED_FIELDS), step, forward,
                                     stepping, self.reaches[name], role.geometry["group"], steps[name])
        self.chains = [self._composite(chain) for chain in factor_chains(graph)
                       if all(name in self.units for name in chain)]
        self.shares = shares(graph)
        self.products = product_labels(graph)

    def _composite(self, chain: tuple[str, ...]) -> _Unit:
        """The chain's map: it reads like its first factor (an input read) and writes like its last, its side
        `roles.chain_side`; dense (``const`` group) unless every factor has one group count."""
        first, last = (self.roles[chain[0]].geometry, self.roles[chain[-1]].geometry)
        reads = first["position"] == "input"
        geometry = {"position": first["position"] if reads else last["position"], "side": chain_side(self.graph, chain),
                    "fan_in": first["fan_in"], "fan_out": last["fan_out"], "vector": "false"}
        steps = {self.units[name].step for name in chain}
        groups = {self.units[name].group for name in chain}
        return _Unit(chain, tuple(geometry[f] for f in MATCHED_FIELDS), steps.pop() if len(steps) == 1 else None,
                     None, None, self.reaches[chain[0 if reads else -1]], groups.pop() if len(groups) == 1 else "const",
                     None)


def _compatible(a: _Unit, b: _Unit) -> bool:
    return (a.geometry == b.geometry and a.step is not None and a.step == b.step
            and (a.forward is None or b.forward is None or a.forward == b.forward))


def _align(source: set[Write], target: set[Write]) -> tuple[dict[Write, int], dict[Write, int], list[str]]:
    """Each model's writes (and outputs) by id, aligned by structure: an equal write shares its id; of the rest, a
    terminal (stream, or the outputs) with one write left on each side aligns them when their structures nest (one's
    labels the other's with some inserted), a pairing by elimination that assumes no block was both dropped and added
    there. Every other write gets an id of its own and is reported: as ambiguous where both sides keep several on its
    terminal, else as without a counterpart."""
    fresh = count()
    ids: tuple[dict[Write, int], dict[Write, int]] = ({}, {})
    for write in sorted(source & target):
        ids[0][write] = ids[1][write] = next(fresh)
    found = []
    for terminal in sorted({w.terminal for w in source ^ target}):
        xs, ys = (sorted(w for w in writes - set(ids[side]) if w.terminal == terminal)
                  for side, writes in ((0, source), (1, target)))
        if len(xs) == len(ys) == 1 and (Counter(xs[0].structure) <= Counter(ys[0].structure)
                                        or Counter(ys[0].structure) <= Counter(xs[0].structure)):
            ids[0][xs[0]] = ids[1][ys[0]] = next(fresh)
            continue
        if xs and ys and len(xs) + len(ys) > 2:
            found.append(f"ambiguous by structure: source writes {[_shown(w) for w in xs]} <-> target writes "
                         f"{[_shown(w) for w in ys]}")
        else:
            found += [f"{label} write without a structural counterpart: {_shown(w)}"
                      for label, writes in (("source", xs), ("target", ys)) for w in writes]
        for side, writes in ((0, xs), (1, ys)):
            ids[side].update((w, next(fresh)) for w in writes)
    return *ids, found


def _shown(write: Write) -> str:
    return f"{write.terminal}{{{','.join(write.structure)}}}"


def _embedded(short: _Unit, long: _Unit) -> list[tuple[tuple[str, ...], tuple[str, ...]]]:
    """The (labels, labels) pairs of a ``short`` path embedded in a ``long`` one into the same (aligned) write and
    destination (`roles.split_path`): the long path's labels are the short one's with some inserted, and what is
    inserted is structure the long side's write has beyond the short side's. So a path into the same structure embeds
    in none longer, and an empty path embeds only where all the longer one passes is new."""
    found = []
    for r in short.paths:
        for q in long.paths:
            (x, u), (y, v) = split_path(r.path), split_path(q.path)
            rest = iter(v)
            if r.write == q.write >= 0 and x == y and u != v and all(label in rest for label in u) and (
                    Counter(v) - Counter(u) <= Counter(q.reached.structure) - Counter(r.reached.structure)):
                found.append((u, v))
    return found


def _agreement(a: _Unit, b: _Unit) -> int:
    """3 equal paths, 2 a shared path, 1 an embedded path (`_embedded`, either way), else 0."""
    if a.paths == b.paths:
        return 3
    if set(a.paths) & set(b.paths):
        return 2
    return int(bool(_embedded(a, b) or _embedded(b, a)))


def _components(edges: set) -> list[tuple[set, set]]:
    """The connected components of a bipartite candidate graph, as (lefts, rights)."""
    parent: dict = {}

    def root(node):
        while parent.setdefault(node, node) != node:
            node = parent[node]
        return node
    for left, right in edges:
        parent[root((0, left))] = root((1, right))
    found: dict = {}
    for node in list(parent):
        found.setdefault(root(node), (set(), set()))[node[0]].add(node[1])
    return list(found.values())


def _same(x, y) -> bool:
    """Two compared fields agree: equal, floats to rounding; an undetermined value agrees with nothing."""
    if isinstance(x, tuple) and isinstance(y, tuple):
        return len(x) == len(y) and all(_same(a, b) for a, b in zip(x, y))
    if isinstance(x, float) and isinstance(y, float):
        return math.isclose(x, y, rel_tol=1e-9)
    return not isinstance(x, Undetermined) and x == y


UNIT_FIELDS = ("geometry", "step", "paths", "group", "forward", "stepping", "first_step")


def _unlike(units: list[_Unit]) -> str | None:
    """The first field (`UNIT_FIELDS`) in which units of one side are not shown equivalent: they differ, or it is
    undetermined (a composite's None fields not compared)."""
    return next((f for f in UNIT_FIELDS for u in units if getattr(u, f) is not None
                 and getattr(units[0], f) is not None and not _same(getattr(u, f), getattr(units[0], f))), None)


def _paired(edges: set, left: dict, right: dict) -> tuple[list, list]:
    """A level's candidate pairs split by component: one candidate each, or (equal counts, every pair a candidate)
    units equivalent within each side in everything, first steps determined (`_unlike`), paired in graph order
    (``left``, ``right``: units in that order), since every pairing then hands the conversion the same numbers; the
    others returned as ambiguous (lefts, rights, why)."""
    pairs, ambiguous = [], []
    for lefts, rights in _components(edges):
        ordered = (sorted(lefts, key=list(left).index), sorted(rights, key=list(right).index))
        if len(lefts) == len(rights) == 1:
            pairs += zip(*ordered)
            continue
        complete = len(lefts) == len(rights) and all((a, b) in edges for a in lefts for b in rights)
        unlike = [(side, _unlike([units[n] for n in names]))
                  for side, units, names in (("sources", left, ordered[0]), ("targets", right, ordered[1]))]
        unlike = [f"the {side} are not shown equivalent in {f}" for side, f in unlike if f]
        if complete and not unlike:
            pairs += zip(*ordered)
        else:
            ambiguous.append((lefts, rights, "; ".join(unlike) if complete else "not every pair a candidate"))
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
            pairs, ambiguous = _paired(edges, src, tgt)
            for s, t in pairs:
                self.matched[t] = (s,)
                self.agreement[t] = level
            for sources, targets, cause in ambiguous:
                why = (f"ambiguous at its {AGREEMENTS[level]} ({cause}): sources {sorted(sources)} <-> targets "
                       f"{sorted(targets)}")
                self._ambiguous("t", targets, why)
                self._ambiguous("s", sources, why)

    def _chains(self, chains: list[_Unit], singles: dict[str, _Unit], factorised_target: bool) -> None:
        """Match the chains of one model to single groups of the other, as `_singles` does, where the group's partners
        (if any) are the chain's members and the members' partners at most that group; an ambiguous component
        leaves its groups as they were, the unmatched ones with why."""
        member_side, single_side = ("t", "s") if factorised_target else ("s", "t")
        units = {chain.names: chain for chain in chains}
        for level in (3, 2, 1):
            edges = {(name, chain.names) for chain in chains if not self.bound & set(chain.names)
                     for name, unit in singles.items()
                     if _compatible(unit, chain) and _agreement(unit, chain) == level
                     and self._partners(name, single_side) <= set(chain.names)
                     and all(self._partners(member, member_side) <= {name} for member in chain.names)}
            pairs, ambiguous = _paired(edges, singles, units)
            for single, chain in pairs:
                self._bind(single, chain, level, factorised_target)
            for names, chain_set, cause in ambiguous:
                why = (f"ambiguous at its {AGREEMENTS[level]} ({cause}): groups {sorted(names)} <-> chains "
                       f"{sorted(chain_set)}")
                self._ambiguous(single_side, names, why)
                self._ambiguous(member_side, [member for chain in chain_set for member in chain], why)

    def _ambiguous(self, side: str, names, why: str) -> None:
        """Record why the unmatched ones of ``names`` (of the ``side`` model) stay unmatched."""
        for name in names:
            if not self._partners(name, side):
                self.ambiguous.setdefault(f"{side}:{name}", why)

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


def _first_step(constants, name: str) -> tuple:
    """A group's (kappa, cosine) (`GroupPart`) from its `StepConstants.function_space`, or why they are undetermined."""
    try:
        step = constants.function_space({name})
    except FirstStepRefused as error:
        refused = Undetermined(f"first-step constants refused: {error}")
        return refused, refused
    if not (step["gain"] > 0 and step["curvature"] > 0):
        none = Undetermined(f"no quadratic optimum along its first step (gain {step['gain']:g}, curvature "
                            f"{step['curvature']:g})")
        return none, none
    norm = step["rms"] * math.sqrt(constants.uses * constants.classes)          # ||Delta f|| over the batch
    return step["curvature"] / step["gain"], step["aligned"] / norm


NO_FIRST_STEP = "no first step at init (its gradient is zero there, or it is not stepped)"


def _first_steps(model, optimizer, betas, batch, seq_len, data) -> tuple[dict[str, tuple], tuple, dict]:
    """Each group's (kappa, cosine), or why they are undetermined; what the step constants state; by group, why it has
    no first step at init (a zero first-order gain a: kappa is 0 / 0), or None where it has one."""
    try:
        constants = step_constants(model, optimizer, betas=betas, batch=batch, seq_len=seq_len, data=data)
    except FirstStepRefused as error:
        refused = Undetermined(f"first-step constants refused: {error}")
        return ({name: (refused, refused) for name in model.graph.params}, (),
                {name: f"whether {name} has a first step at init is unknown: {refused.reason}"
                 for name in model.graph.params})
    stepped = {name for name, _ in constants.params}
    return ({name: _first_step(constants, name) if name in stepped else (Undetermined(NO_FIRST_STEP),) * 2
             for name in model.graph.params}, constants.stated,
            {name: None if constants.gain({name}) else NO_FIRST_STEP for name in model.graph.params})


def _vanishing(op) -> bool:
    """Linear in its zero-initialised parameter (`linear_inputs`): zero at init, and so is its Jacobian in every
    tensor input."""
    return op.param is not None and op.param.zero_init and PARAM in of(op).linear_inputs(op)


def _zero_at_init(t: Tensor) -> bool:
    """Exactly zero at init: a `_vanishing` op's output, or an inert multiplier of one."""
    return t.producer is not None and (_vanishing(t.producer) or _inert(t.producer))


def _inert(op) -> bool:
    """A fixed multiplier on a tensor zero at init: it changes no value at init, only the Jacobian of the
    zero-initialised parameters behind it."""
    return op.kind == "scale" and op.attrs.get("factor") is not None and _zero_at_init(op.inputs[0])


def _resolved(t: Tensor) -> Tensor:
    """``t`` through its inert multipliers."""
    while t.producer is not None and _inert(t.producer):
        t = t.producer.inputs[0]
    return t


def _declared(p: Param) -> tuple:
    return tuple(getattr(p, f.name) for f in fields(Param) if f.name != "name")


def _coefficients(rule) -> tuple:
    return (*(getattr(rule, c) for c in PRODUCT_COEFFICIENTS), rule.one_minus_beta1, rule.one_minus_beta2,
            rule.exposure, rule.status, rule.update)


def _init_difference(source, target, pairs: list[tuple]) -> str | None:
    """The first GraphModel field shaping the init function or values that differs over the op bijection ``pairs``."""
    if source.init_law != target.init_law:
        return "init_law"
    if source.unit != target.unit:
        return "unit"
    layers = [((a, layer), (b, layer)) for a, b in pairs
              for layer in range(source.copies(a))]
    keyed = (
        ("base_std", [(a.param.name, b.param.name) for a, b in pairs if a.param is not None]),
        ("base_multiplier", pairs),
        ("op_scale", layers),
        ("factors", [(a.output.name, b.output.name) for a, b in pairs]),
        ("factor_scales", [(a.output.name, b.output.name) for a, b in pairs]),
        ("numeric_scales", [((a.output.name, k), (b.output.name, k)) for a, b in pairs for k in a.attrs]))
    for attribute, keys in keyed:
        x, y = getattr(source, attribute), getattr(target, attribute)
        if any(x.get(a) != y.get(b) for a, b in keys):
            return attribute
    return None


@dataclass(frozen=True)
class _Edge:
    """Where a group's output meets the rest of the model through inert multipliers (`_edge_weights`): ``consumer``
    the op (None: the loss), ``slots`` its slot's `symmetric_inputs` orbit or the slot (the loss input's index),
    ``layer`` the layer it runs at."""
    consumer: Op | None
    slots: tuple[int, ...]
    layer: int

    def __str__(self) -> str:
        if self.consumer is None:
            return f"the loss input {self.slots[0]}"
        return f"{self.consumer.output.name} slots {self.slots} at layer {self.layer}"


def _consumers(graph) -> dict[int, list[tuple]]:
    found: dict[int, list[tuple]] = {}
    for op in graph.ops:
        for i, t in enumerate(op.inputs):
            found.setdefault(id(t), []).append((op, i))
    return found


def _final(model, at: tuple[str, int] | None) -> bool:
    """A tensor computed at ``at`` ((stream, layer); None: once, outside blocks) is what ops after the blocks read."""
    return at is None or at[1] == model.shape.blocks(model.graph, at[0]) - 1


def _at(model, op, layer: int) -> tuple[str, int] | None:
    stream = model.in_block.get(op)
    return None if stream is None else (stream, layer)


def _runs(model, op, at: tuple[str, int] | None) -> list[tuple[int, tuple[str, int] | None]] | str:
    """The layers ``op`` reads a tensor computed at ``at`` (`_final`) in, each with where its output is computed: every
    layer of its block for a tensor computed once, the same layer within one block, none or the last for an op after
    the blocks; why not across two streams."""
    stream = model.in_block.get(op)
    if stream is None:
        return [(0, None)] if _final(model, at) else []
    if at is None:
        return [(layer, (stream, layer)) for layer in range(model.copies(op))]
    return [(at[1], at)] if at[0] == stream else f"{op.output.name} in stream {stream} reads stream {at[0]}'s block"


def _edge_weights(model, consumers, z: Tensor, at: tuple[str, int] | None) -> Counter | str:
    """dL/dz at init as sum_e w_e J_e (`_rescale_map`): w_e by `_Edge`, the product of the executed factors on its
    way (`GraphModel.factor` times the layer's `op_scale`); else why not."""
    found: Counter = Counter()
    stack = [(z, 1.0, at)]
    while stack:
        t, w, at = stack.pop()
        found.update({_Edge(None, (i,), 0): w for i, end in enumerate(model.graph.loss_inputs)
                      if end is t and _final(model, at)})
        for op, i in consumers.get(id(t), ()):
            if _vanishing(op):
                continue
            runs = _runs(model, op, at)
            if isinstance(runs, str):
                return runs
            if _inert(op) and of(op).scalar_function(op) != ():
                return f"the inert multiplier {op.output.name} is not a scalar"
            for layer, out in runs:
                if _inert(op):
                    stack.append((op.output, w * model.factor(op) * model.op_scale.get((op, layer), 1.0), out))
                else:
                    slots = of(op).symmetric_inputs(op)
                    found[_Edge(op, slots if i in slots else (i,), layer)] += w
    return found


def _jacobian_scales(source, target, pairs: list[tuple]) -> dict[str, float] | str:
    """Each source group's c (`_rescale_map`), else why not."""
    image = {id(a): b for a, b in pairs}
    consumers = (_consumers(source.graph), _consumers(target.graph))
    sums: dict[str, list[tuple[_Edge, float, float]]] = {}
    for a, b in pairs:
        if a.param is None:
            continue
        for layer in range(source.copies(a)):
            x = _edge_weights(source, consumers[0], a.output, _at(source, a, layer))
            y = _edge_weights(target, consumers[1], b.output, _at(target, b, layer))
            if isinstance(x, str) or isinstance(y, str):
                return x if isinstance(x, str) else y
            x = Counter({e if e.consumer is None else replace(e, consumer=image[id(e.consumer)]): w
                         for e, w in x.items()})
            sums.setdefault(a.param.name, []).extend((e, x[e], y[e]) for e in sorted(x.keys() | y.keys(), key=str)
                                                     if x[e] or y[e])
    scales = {}
    for name, edges in sums.items():
        c = next((t / s for _, s, t in edges if s), 1.0)
        # one c up to the rounding of the factor products
        if not all(s and math.isclose(t, c * s, rel_tol=1e-12) for _, s, t in edges):
            shown = "; ".join(f"into {e}: {t:g} (target), {s:g} (source)" for e, s, t in edges)
            return f"{name}'s paths to the loss are not one rescale: {shown}"
        scales[name] = c
    return scales


def _rescale_map(source, target) -> dict[str, tuple[str, float]] | str:
    """Source -> (target name, c) under which the two models are one function at init and each group's Jacobian to
    the loss is c times its source's; else why not. Structure: equal shapes and inputs (paired in declaration order by
    name and type), an op bijection beside inert multipliers (`_inert`) keeping kinds, attributes, declarations, wiring
    and the loss, equal rule coefficients and init (`_init_difference`). Jacobian (`_jacobian_scales`): inert
    multipliers sit only on tensors zero at init, behind `_vanishing` ops, and a path entering one of those through a
    tensor input has zero Jacobian at init; so off a group's output z the two models' Jacobians at init are equal, and
    dL/dz = sum_e w_e J_e over z's edges through its inert multipliers (`_edge_weights`), J_e alike on both sides.
    Edges into one `symmetric_inputs` orbit carry equal values at init (zero behind an inert multiplier, else z), so
    one J_e: their weights add. The group's Jacobian is c times its source's iff every edge sum, over its uses and the
    layers each edge runs at, is, for one c (an edge zero on both sides adds nothing); an inert multiplier that is not
    a scalar is not certified."""
    if source.shape != target.shape:
        return "the shapes differ"
    a_ops, b_ops = ([op for op in graph.ops if not _inert(op)] for graph in (source.graph, target.graph))
    a_in, b_in = ([t for t in graph.tensors.values() if t.producer is None] for graph in (source.graph, target.graph))
    if len(a_ops) != len(b_ops):
        return f"{len(a_ops)} source ops, {len(b_ops)} target ops beside inert multipliers"
    if len(a_in) != len(b_in) or any((x.name, x.dims, x.encoding, x.origin) != (y.name, y.dims, y.encoding,
                                                                         y.origin) for x, y in zip(a_in, b_in)):
        return "the inputs differ"
    image = {id(x): y for x, y in zip(a_in, b_in)}
    names: dict[str, str] = {}
    pairs: list[tuple] = []
    for op in a_ops:
        inputs = [image.get(id(_resolved(t))) for t in op.inputs]

        def same(o) -> bool:
            if (o.param is None) != (op.param is None) or op.param is not None and (
                    _declared(op.param) != _declared(o.param) or names.get(op.param.name, o.param.name) != o.param.name
                    or op.param.name not in names and o.param.name in names.values()):
                return False
            return (o.kind == op.kind and o.attrs == op.attrs and o.output.dims == op.output.dims
                    and len(o.inputs) == len(inputs) and all(_resolved(x) is y for x, y in zip(o.inputs, inputs)))
        found = next((o for o in b_ops if same(o)), None)
        if found is None:
            return f"no counterpart of {op.kind} {op.output.name}"
        b_ops.remove(found)
        pairs.append((op, found))
        image[id(op.output)] = found.output
        if op.param is not None:
            names[op.param.name] = found.param.name
    if not all(image.get(id(_resolved(x))) is _resolved(y)
               for x, y in zip(source.graph.loss_inputs, target.graph.loss_inputs)):
        return "the loss differs"
    if differing := _init_difference(source, target, pairs):
        return f"the models' init differs: {differing}"
    unlike = next((a for a, b in names.items() if _coefficients(source.rules[a]) != _coefficients(target.rules[b])),
                  None)
    if unlike:
        return f"the rules of {unlike} and {names[unlike]} differ"
    scales = _jacobian_scales(source, target, pairs)
    return scales if isinstance(scales, str) else {a: (b, scales[a]) for a, b in names.items()}


def _kappa_ratio(scale: float | str, first_step: str | None, degree) -> float | Undetermined:
    """kappa_g / kappa_h (`KAPPA_AT_INIT`) where `_rescale_map` certifies the target's Jacobian c times the source's
    (``scale``; else why not) and both groups have a first step at init (``first_step``: else why not), in closed
    form: with ``degree`` d the transform's (`noise_powers`, odd in the gradient), g -> c g moves the first step
    u -> sign(c) |c|^d u (c != 1 only on zero-initialised groups: no decay), so a = -g.u -> |c|^(1+d) a and
    b = |J u|_H^2 -> c^2 |c|^(2d) b at the same H: |c|^-(1+d), as exact as d (eps not binding). Not the kappas'
    quotient, which reads a group's several paths as independent."""
    if isinstance(scale, str):
        return Undetermined(f"alignment not derived equal ({scale}): kappa = aligned / cosine^2 needs ||Delta f||, "
                            "whose rms omits use correlations (exact ||Delta f|| is open), so the ratio is given only "
                            "under a Jacobian-only rescale")
    if first_step:
        return Undetermined(first_step)
    if scale == 0:
        return Undetermined("the target's Jacobian is zero at init: no first step there")
    if degree is None:
        return Undetermined("the update is not homogeneous in the gradient")
    return float(abs(scale) ** -(1 + degree))


def _inserted_products(a: _Unit, b: _Unit, products: frozenset[str]) -> list[str]:
    """The product labels (``products``, of b's model) b's paths insert into an embedded a-path (`_embedded`)."""
    return sorted({label for u, v in _embedded(a, b) for label in set(v) - set(u) if label in products})


def _differences(source: _Unit, target: _Unit, source_products: frozenset[str],
                 target_products: frozenset[str]) -> tuple[str, ...]:
    """What a match leaves different: the paths one side alone has, a product one side passes and the other does not
    (a gate inserted on an embedded path), the member group counts, the step coefficients' exponents on the common axes
    (a composite's are not compared)."""
    found = [f"source only: {r.path}" for r in source.paths if r not in target.paths]
    found += [f"target only: {r.path}" for r in target.paths if r not in source.paths]
    if source.paths != target.paths:
        for side, labels in (("target", _inserted_products(source, target, target_products)),
                             ("source", _inserted_products(target, source, source_products))):
            found += [f"{side} passes a product the other side does not: {labels}"] if labels else []
    found += [f"group: {source.group} (source), {target.group} (target)"] if source.group != target.group else []
    if source.stepping is None or target.stepping is None:
        return (*found, "factorised: the factors' exponents are not compared")
    return (*found, *(f"{c}: {x} (source), {y} (target)" for c, x, y in
                      zip(STEP_COEFFICIENTS, source.stepping, target.stepping) if x != y))


def _scale(rescale: dict[str, tuple[str, float]] | str, source: str, target: str) -> float | str:
    """The c `_rescale_map` certifies for ``source`` -> ``target``, or why none."""
    if isinstance(rescale, str):
        return rescale
    image, c = rescale.get(source, (None, None))
    return c if image == target else f"the rescale maps {source} to {image}"


def _ratio(h: Exposure, g: Exposure) -> Exposure:
    return Exposure(h.scale - g.scale, h.constant / g.constant)


def architecture_part(source, target, optimizer, *, betas: tuple[float, float], batch: int, seq_len: int,
                      data: DataLaw | None = None) -> ArchitecturePart:
    """Theorem S's architecture part from ``source`` (A) to ``target`` (B), two `torch_model.GraphModel`s (a traced
    graph with its rules at a shape: what the step constants run on) rendered for ``optimizer``. ``betas``, ``batch``,
    ``seq_len``, ``data``: the first step's (`step_constants.step_constants`). A model whose first-step constants refuse
    gets every kappa undetermined with the refusal; a function-space refusal affects only its group. Matching,
    exposures and shares are reported regardless, except that units interchangeable by structure pair only on
    determined, agreeing first steps (`_paired`). Loaded rules have no recorded optimizer and are refused, as is an
    optimizer differing from the rules' recorded update. The optimizer must be the same object or have value-equal
    resolved descriptors."""
    source_axes, target_axes = source.graph.scaling_axes, target.graph.scaling_axes
    common = source_axes & target_axes
    (roles_a, reached_a), (roles_b, reached_b) = role_writes(source.graph), role_writes(target.graph)
    ids_a, ids_b, writes = _align(*({w for paths in reached.values() for ws in paths.values() for w in ws}
                                    for reached in (reached_a, reached_b)))
    steps_a, stated_a, still_a = _first_steps(source, optimizer, betas, batch, seq_len, data)
    steps_b, stated_b, still_b = _first_steps(target, optimizer, betas, batch, seq_len, data)
    a = _Model(source, optimizer, common, roles_a, reached_a, ids_a, steps_a)
    b = _Model(target, optimizer, common, roles_b, reached_b, ids_b, steps_b)
    matcher = _Matcher(a, b)
    rescale = _rescale_map(source, target)
    geometry = param_geometry(target.graph) if isinstance(rescale, dict) else {}
    groups = {}
    for name, rule in target.rules.items():
        role = b.roles[name]
        common_fields = {"name": name, "kappa": steps_b[name][0], "cosine": steps_b[name][1],
                         "exposure": rule.exposure, "gates": role.gates, "shares": b.shares.get(name, ())}
        if name not in matcher.matched:
            groups[name] = GroupPart(**common_fields, unmatched=matcher.why(name, "t"))
            continue
        sources = matcher.matched[name]
        chain = matcher.factors.get(name, ())
        mine = b.units[name] if not chain else next(u for u in b.chains if u.names == chain)
        theirs = a.units[sources[0]] if len(sources) == 1 else next(u for u in a.chains if u.names == sources)
        matches = []
        for s in sources:
            scale = _scale(rescale, s, name)
            degree = None if isinstance(scale, str) else optimizer.noise_powers(target.graph.params[name],
                                                                                 geometry[name])[0]
            matches.append(SourceMatch(s, *steps_a[s], _ratio(rule.exposure, source.rules[s].exposure),
                                       _kappa_ratio(scale, still_a[s] or still_b[name], degree)))
        groups[name] = GroupPart(
            **common_fields, matches=tuple(matches),
            share=Fraction(1, len(chain)) if chain else Fraction(1), factors=chain,
            agreement=AGREEMENTS[matcher.agreement[name]],
            differences=_differences(theirs, mine, a.products, b.products))
    taken = {s for names in matcher.matched.values() for s in names}
    unmatched_sources = {name: matcher.why(name, "s") for name in source.rules if name not in taken}
    axes = [f"scaled by the source only: {sorted(source_axes - target_axes)}"] if source_axes - target_axes else []
    axes += [f"scaled by the target only: {sorted(target_axes - source_axes)}"] if target_axes - source_axes else []
    policy = (FACTORISED_RATE_SPLIT,) if any(g.factors or len(g.matches) > 1 for g in groups.values()) else ()
    stated = tuple(dict.fromkeys((KAPPA_AT_INIT, *stated_a, *stated_b, *policy)))
    return ArchitecturePart(groups, unmatched_sources, (*axes, *writes), stated)
