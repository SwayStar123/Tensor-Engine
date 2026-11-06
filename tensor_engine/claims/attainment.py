"""Read and match the per-primitive positivity classifications."""
from __future__ import annotations

import re
from collections.abc import Callable
from dataclasses import dataclass
from fractions import Fraction

from .. import primitives, provenance, roles
from ..exponents import ONE, Affine, Var
from ..errors import DerivationError
from ..graph import Graph, Op
from .positivity import READINGS, STRUCTURAL

MATCHES = ("term", "shifted", "coef", "constant")


@dataclass(frozen=True)
class ClaimRef:
    claim: str
    term: int | None
    how: str


def attains_table() -> dict[tuple, tuple[str, str]]:
    """Read ``positivity.ATTAINS`` into structured status/detail pairs."""
    from . import positivity
    out = {}
    for key, value in positivity.ATTAINS.items():
        how, _, detail = str(value).partition(":")
        out[key] = (how.strip(), detail.strip())
    return out


def match(term: Affine | None, out, same_side: bool) -> str:
    if term is None:
        return "used"
    if isinstance(out, Affine) and out.coeffs:
        diff = term - out
        if diff.coeffs:
            return "used"
        return "term" if diff.const == ONE else "shifted"
    const = out.const if isinstance(out, Affine) else out
    if not term.coeffs:
        return "term" if const == term.const else "used"
    unit_ok = const != ONE or any(v.kind == "mu" for v, _ in term.coeffs)
    return "constant" if same_side and unit_ok and const == term.const else "used"


def input_names(op: Op) -> tuple[str, ...]:
    """How roles name op's inputs (x<name>, dx<name>, in<name>): by slot (`attrs["slots"]`, so an absent optional slot
    shifts no other's name), else by position."""
    return tuple(f"_{slot}" for slot in op.attrs.get("slots", ())) or tuple(map(str, range(len(op.inputs))))


def aliases(op: Op) -> tuple[tuple[str, str], ...]:
    """(symbol, canonical symbol) for each input that is an earlier input's tensor: `symbols` names its variables as the
    first such input's (q is k: k's x and dx are q's)."""
    names = input_names(op)
    first = [next(j for j, t in enumerate(op.inputs) if t is x) for x in op.inputs]
    return tuple((f"{prefix}{names[i]}", f"{prefix}{names[j]}") for i, j in enumerate(first) if i != j
                 for prefix in ("x", "dx"))


def symbols(term: Affine, op: Op) -> tuple[tuple[str, Fraction], ...]:
    """Name a term's variables as positivity-table roles name the rule's inputs."""
    out: dict[str, Fraction] = {}
    names = input_names(op)
    for var, coefficient in term.coeffs:
        index = _input_of(op, var) if var.kind in (
            "F", "Dshared", "Dlocal", "Dprop", "Dprop_grown", "S", "Sprop") else None
        if index is not None:
            name = f"x{names[index]}" if var.kind == "F" else f"dx{names[index]}"
        elif var.kind in ("sigma", "mu", "grown") and op.param is not None and var.owner == op.param.name:
            name = var.kind
        elif var.kind == "alpha" and var.owner == op.output.name:
            name = "factor"
        else:
            name = f"?{var}"
        out[name] = out.get(name, Fraction(0)) + coefficient
    return tuple(sorted(out.items()))


def role_matches(row, role: str, folded_inputs: bool = True) -> bool:
    """Whether an ATTAINS role describes a row's symbolic term (aliased inputs' symbols read as `aliases` maps them)."""
    fn, slot, wanted = _role_symbols(role)
    if slot.startswith("in") or (fn and fn != row.fn) or slot.startswith("emit") != row.emitted:
        return False
    if row.emitted and row.channel != "D" + slot.split()[-1]:       # "emit local" / "emit shared": the target channel
        return False
    have = {}
    for name, coefficient in row.symbols:
        name = "mu" if name == "grown" else name
        have[name] = have.get(name, Fraction(0)) + coefficient
    have.pop("factor", None)
    alias = dict(row.aliases)
    canon: dict[str, Fraction] = {}
    for name, coefficient in wanted.items():
        name = alias.get(name, name)
        if name in _FOLDED or (folded_inputs and name.startswith("x") and name not in have):
            continue
        name = "mu" if name == "grown" else name
        canon[name] = canon.get(name, Fraction(0)) + coefficient
    return canon == have


def entries(table: dict, row, direction: str, ref: ClaimRef) -> list[tuple[str, str]]:
    """Return the table entries for one cited claim term that match its row role."""
    prefix = (row.op_kind, direction, ref.claim, ref.term)
    keys = [key for key in table if key[:4] == prefix]
    matching = [key for key in keys if len(key) < 5 or role_matches(row, key[4])]
    return [gated(key, table[key], lambda: row.holds) for key in (matching or keys)]


def gated(key: tuple, value: tuple[str, str], holds: Callable[[], frozenset[str]]) -> tuple[str, str]:
    """A table entry for one op: a lower entry reads as upper_only where the op misses a structural side condition
    (`positivity.STRUCTURAL`; ``holds`` returns the op's met conditions, called only for such an entry)."""
    required = STRUCTURAL.get(key, {})
    if value[0] != "lower" or not required:
        return value
    met = holds()
    missing = [condition for condition in required if condition not in met]
    if missing:
        return "upper_only", f"{value[1]} needs {', '.join(missing)}, not derived from the graph for this op"
    return value


class InitStructure:
    """What `positivity.STRUCTURAL`'s predicates read of a graph at init. ``zero``, ``zeros``: the parameters zero at
    init and each tensor's exact-zero flag there (`onset.zero_at_init`)."""

    def __init__(self, graph: Graph, zero: frozenset[str], zeros: dict[str, bool]):
        self.graph = graph
        self.zero, self.zeros = zero, zeros
        self.parity = provenance.init_provenance(graph).parity
        users: dict[str, list[Op]] = {}
        for o in graph.ops:
            if o.param is not None:
                users.setdefault(o.param.name, []).append(o)
        self._sources: dict[Op, frozenset[str]] = {}
        for block in roles.blocks(graph).values():
            inside = set(block.ops)
            sources = frozenset(name for name, uses in users.items()
                                if all(o in inside for o in uses) and name not in graph.depth_tied
                                and self.fresh(uses[0].param)
                                and not any(primitives.of(o).constant_param for o in uses))
            self._sources.update(dict.fromkeys(block.ops, sources))
        self._met: dict[Op, frozenset[str]] = {}
        # the ops that renormalise a nonzero quantity (not eps-dominated, `Primitive.eps_dominated`) and meet their
        # structural conditions: a greatest fixed point, from the candidates down (`renormalised` reads the set)
        self._renormalising = {o for o in graph.ops if primitives.of(o).renormalises_output(o)
                               and not primitives.of(o).eps_dominated(o, [self.zeros[t.name] for t in o.inputs])}
        failing = True
        while failing:
            failing = {o for o in graph.ops if o in self._renormalising
                       and not all(holds(o, self) for holds in self._conditions(o).values())}
            self._renormalising -= failing

    def fresh(self, param) -> bool:
        """Randomly or constantly initialised: neither zero at init nor pretrained."""
        return param.name not in self.zero and not param.pretrained

    def nonzero(self, t) -> bool:
        """Not identically zero at init: a zero tensor has every parity and no positive ms."""
        # a stream reads at a typical layer: with x_0 = norm(0) = 0 a nonzero-bias branch makes it nonzero, but x_0
        # itself is not renormalised, so its renormalised-inputs condition still fails
        return not self.zeros[t.name]

    def flip_sources(self, op: Op) -> frozenset[str]:
        """The per-layer random weights of op's repeated block (none outside one): randomly initialised (not zero,
        constant or pretrained), used only in the block and not shared across depth, so flipping one's sign is an exact
        symmetry of every layer's init law and the block's parities are every layer's."""
        return self._sources.get(op, frozenset())

    def renormalised(self, t) -> bool:
        """Whether ms(t) is bounded below per draw by construction: t is nonzero at init and its producer renormalises
        its output (`Primitive.renormalises_output`) and meets its own structural conditions; a stream tensor if its
        start is and so is every update (the induction over depth)."""
        if not self.nonzero(t) or t.producer is None:
            return False
        op = t.producer
        if primitives.of(op).stream_role == "start":
            updates = [o for o in self.graph.ops
                       if primitives.of(o).stream_role == "update" and self.graph.stream_of(o.output) is t]
            return self.renormalised(op.inputs[0]) and all(o in self._renormalising for o in updates)
        return op in self._renormalising

    def _conditions(self, op: Op) -> dict:
        return {name: holds for key, conditions in STRUCTURAL.items() if key[0] == op.kind
                for name, holds in conditions.items()}

    def met(self, op: Op) -> frozenset[str]:
        """The structural side conditions of op's kind that op meets."""
        if op not in self._met:
            self._met[op] = frozenset(name for name, holds in self._conditions(op).items() if holds(op, self))
        return self._met[op]

    def readings(self) -> tuple:
        """What attained entries rest on (`positivity.READINGS`): stated where some op of the entry's kind and
        activation meets all of its structural conditions."""
        return tuple(dict.fromkeys(
            reading for key, reading in READINGS.items()
            if any(o.kind == key[0] and _role_symbols(key[4])[0] in ("", primitives.of(o).variant(o))
                   and set(STRUCTURAL.get(key, {})) <= self.met(o) for o in self.graph.ops)))


def forward_upper_only(op: Op, term: Affine, role_term: Affine,
                       records: list[tuple[str, tuple]], table: dict, init: InitStructure) -> bool:
    """Whether a forward term is classified only as an upper bound by the positivity table.

    A term is cited to the claim outputs it equals that the table classifies for this op; one that equals none (a
    pretrained weight's grown part acting as an update) takes the table entries, by role, of the claims the rule read
    (entries that disagree raise), else the table's "passthrough"."""
    term = term if isinstance(term, Affine) else Affine(term)
    refs = []
    for claim, outputs in records:
        refs.extend(ClaimRef(claim, index, how) for index, output in outputs
                    if (how := match(term, output, False)) in MATCHES)
    cited = next((tuple(ref for ref in refs if ref.how == how) for how in MATCHES
                  if any(ref.how == how for ref in refs)), ())
    role_term = role_term if isinstance(role_term, Affine) else Affine(role_term)
    row = _ForwardRow(op.kind, symbols(role_term, op), primitives.of(op).variant(op), aliases(op))
    cited = tuple(ref for ref in cited
                  if any(key[:4] == (row.op_kind, "forward", ref.claim, ref.term) for key in table))
    if not cited:
        read = {claim for claim, _ in records}
        keys = [key for key in table if key[0] == row.op_kind and key[1] == "forward" and key[2] in read
                and len(key) >= 5 and role_matches(row, key[4], folded_inputs=False)]
        if len({table[key][0] for key in keys}) > 1:
            raise DerivationError(f"{op.output.name}: {op.kind} forward term matches no claim output and the "
                                  f"claims it read classify its role {len(keys)} ways: {keys}")
        cited = (tuple(ClaimRef(key[2], key[3], "term") for key in keys) if keys
                 else (ClaimRef("passthrough", 0, "term"),))
    found = []
    for ref in cited:
        prefix = (row.op_kind, "forward", ref.claim, ref.term)
        keys = [key for key in table if key[:4] == prefix]
        matching = [key for key in keys
                    if len(key) < 5 or role_matches(row, key[4], folded_inputs=False)]
        if len(matching) > 1:
            roles = [key[4] if len(key) >= 5 else "<unscoped>" for key in keys]
            raise DerivationError(
                f"{op.output.name}: {op.kind} forward term {ref.claim}#{ref.term} has "
                f"{len(matching)} matching positivity classifications (available roles: {roles})"
            )
        if matching:
            found.append(gated(matching[0], table[matching[0]], lambda: init.met(op)))
    if not found:
        refs_text = ", ".join(f"{ref.claim}#{ref.term}" for ref in cited)
        raise DerivationError(
            f"{op.output.name}: {op.kind} forward term {refs_text} has 0 matching positivity classifications"
        )
    return all(how == "upper_only" for how, _ in found)


@dataclass(frozen=True)
class _ForwardRow:
    op_kind: str
    symbols: tuple[tuple[str, Fraction], ...]
    fn: str | None
    aliases: tuple[tuple[str, str], ...] = ()
    emitted: bool = False


def _input_of(op: Op, var: Var) -> int | None:
    for index, tensor in enumerate(op.inputs):
        if var.kind not in ("S", "Sprop") and tensor.name == var.owner:
            return index
        if var.kind in ("S", "Sprop"):
            try:
                if Graph.stream_of(tensor).name == var.owner:
                    return index
            except ValueError:
                pass
    return None


_ROLE_TOKEN = re.compile(r"([+-]?)(?:([0-9/]+)\*)?([A-Za-z_][A-Za-z0-9_]*|1)")
_FOLDED = {"gain", "factor", "1"}


def _role_symbols(role: str) -> tuple[str, str, dict[str, Fraction]]:
    fn = slot = ""
    parts = [part.strip() for part in role.split(":")]
    body = parts[-1]
    for prefix in parts[:-1]:
        if prefix.startswith("in") or prefix.startswith("emit"):
            slot = prefix
        else:
            fn = prefix
    parsed: dict[str, Fraction] = {}
    for sign, coefficient, name in _ROLE_TOKEN.findall(body):
        value = Fraction(coefficient) if coefficient else Fraction(1)
        parsed[name] = parsed.get(name, Fraction(0)) + (-value if sign == "-" else value)
    return fn, slot, parsed
