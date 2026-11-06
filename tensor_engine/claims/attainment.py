"""Read and match the per-primitive positivity classifications."""
from __future__ import annotations

import re
import sys
from collections.abc import Callable
from contextlib import ExitStack
from dataclasses import dataclass
from fractions import Fraction
from typing import NamedTuple
from unittest import mock

from .. import primitives, provenance, roles, rules
from ..exponents import ONE, Affine, Envelope, Mono, Var
from ..errors import DerivationError
from ..graph import Graph, Op
from ..rules import CHANGE_CHANNELS, NOISE_CHANNELS
from . import CLAIMS
from .core import Claim
from .positivity import READINGS, STRUCTURAL

MATCHES = ("term", "shifted", "coef", "constant")
# the variables naming an op input's scale (x) or change (dx); a noise channel's (`solve`: ``"N" + channel``, per tensor
# or per stream) is its change, the trained scale T its scale
_INPUT_KINDS = frozenset({"F", "T", "S", "Sprop", *("D" + channel for channel in CHANGE_CHANNELS)})
_NOISE_KINDS = frozenset("N" + channel for channel in NOISE_CHANNELS)


class Key(NamedTuple):
    """A `positivity.ATTAINS` key."""
    op_kind: str
    direction: str
    source: str
    index: int
    role: str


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


def symbols(term: Affine, op: Op) -> tuple[tuple[str, Fraction], ...]:
    """Name a term's variables as positivity-table roles name the rule's inputs."""
    out: dict[str, Fraction] = {}
    for var, coefficient in term.coeffs:
        index = _input_of(op, var) if var.kind in _INPUT_KINDS or var.kind in _NOISE_KINDS else None
        if index is not None:       # a noise row reads its inputs' trained scales T as x, their noise as dx
            name = f"x{index}" if var.kind in ("F", "T") else f"dx{index}"
        elif var.kind in ("sigma", "mu", "grown") and op.param is not None and var.owner == op.param.name:
            name = var.kind
        elif var.kind == "alpha" and var.owner == op.output.name:
            name = "factor"
        else:
            name = f"?{var}"
        out[name] = out.get(name, Fraction(0)) + coefficient
    return tuple(sorted(out.items()))


def role_matches(row, role: str) -> bool:
    """Whether an ATTAINS role describes a forward row's symbolic term (``row``: op_kind, symbols, fn)."""
    fn, slot, wanted = _role_symbols(role)
    if slot or (fn and fn != row.fn):
        return False
    have = {}
    for name, coefficient in row.symbols:
        name = "mu" if name == "grown" else name
        have[name] = have.get(name, Fraction(0)) + coefficient
    have.pop("factor", None)
    canon: dict[str, Fraction] = {}
    for name, coefficient in wanted.items():
        if name in _FOLDED:
            continue
        name = "mu" if name == "grown" else name
        canon[name] = canon.get(name, Fraction(0)) + coefficient
    return canon == have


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
        """What attained structural entries rest on (`positivity.READINGS`): stated where some op meets all of an
        entry's conditions."""
        return tuple(reading for key, reading in READINGS.items()
                     if any(o.kind == key[0] and set(STRUCTURAL[key]) <= self.met(o) for o in self.graph.ops))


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
    row = _ForwardRow(op.kind, symbols(role_term, op), primitives.of(op).variant(op))
    cited = tuple(ref for ref in cited
                  if any(key[:4] == (row.op_kind, "forward", ref.claim, ref.term) for key in table))
    if not cited:
        read = {claim for claim, _ in records}
        keys = [key for key in table if key[0] == row.op_kind and key[1] == "forward" and key[2] in read
                and len(key) >= 5 and role_matches(row, key[4])]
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
                    if len(key) < 5 or role_matches(row, key[4])]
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


def _input_of(op: Op, var: Var) -> int | None:
    per_stream = var.kind in ("S", "Sprop") or var.kind in _NOISE_KINDS
    for index, tensor in enumerate(op.inputs):
        if var.kind not in ("S", "Sprop") and tensor.name == var.owner:
            return index
        if per_stream:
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


# ----- symbolic attribution: the claim term and role of every term a rule returns --------------------------------
# A rule runs on symbolic inputs, one fresh axis per input; then
#   * a term equal to a claim exponent output the rule itself evaluated is that claim term's;
#   * the helper gains (`HELPERS`) are tagged with a fresh axis of their own and map to the claim term they were built
#     from (an exponent output, or the coefficient read by `Claim.coef`); a term carrying a gain is listed under the
#     gain's claim term (and under the outer claim if the gain went into one);
#   * a componentwise max (`Mono.max`) the rule returns is split into its operands, an envelope into its terms;
#   * a term built from the inputs alone is a "passthrough" (no claim), e.g. [x], [dx], [g], mu, x + factor.
# The role is the term's dependence on the inputs, so a claim term the rule uses twice (linear's update action on its
# input, mu + x0, and on the input's change, grown + dx0) gets two keys (`positivity.ATTAINS`). A term's sources are
# factors, all of which its attainment needs (the claim output it is and each gain it carries), each a set of claim
# terms of equal value (alternatives).

SYM = "zz_"
PASSTHROUGH = (("passthrough", 0),)     # the factor of a term built from the rule's inputs alone
HELPERS = ("update_gains", "sum_gains", "propagation_gain")


def sym(name: str, sign: int = 1) -> Mono:
    return Mono.of(**{SYM + name: sign})


@dataclass(frozen=True)
class Attributed:
    """One returned term (a piece of one, if the rule returned a max or an envelope: ``returned``): ``slot`` names
    where it goes ("" / "in<i>: " / "emit <channel>: "), ``term`` is symbolic (helper gains tagged), ``factors`` its
    sources ((claim, term index) alternatives per factor)."""
    slot: str
    role: str
    term: object
    returned: object
    factors: tuple[tuple[tuple[str, int], ...], ...]


class _Log:
    def __init__(self):
        self.outputs = []          # (claim, idx, value) of the claim exponents the rule itself calls
        self.helper_outputs = []   # the same inside the current helper
        self.helper_coefs = []     # claim terms whose coefficients the current helper read
        self.gains = {}            # tag axis -> (gain value, its claim terms)
        self.maxes = []            # (a, b, result) of the rule's own componentwise maxes over symbolic terms
        self.consumed = set()      # maxes the rule passed into a claim (inputs, not returned terms)
        self.depth = 0


class _SymbolicContext:
    deviation_axis = None

    def __init__(self, a, channel):
        self.assumptions, self.channel, self.emitted = a, channel, []

    def deviation(self, t, axis):
        return None

    def factor(self, op):
        return sym("factor")

    def saturate(self, op, x, cap):
        return x.min(cap)

    def require_le(self, *args):
        pass

    def regime(self, *args):
        pass

    def emit(self, channel, term):
        self.emitted.append((channel, term))


class Symbolic:
    """Runs rules on symbolic inputs and attributes their terms (`run`); the rule helpers, `Claim.exponent` /
    `Claim.coef` and `Mono.max` are instrumented while the context is open."""

    def __enter__(self):
        self.log, self.counter = _Log(), 0
        self._stack = ExitStack()
        exponent, coef, mono_max = Claim.exponent, Claim.coef, Mono.max
        log = lambda: self.log

        def full_index(claim, term):
            return CLAIMS[claim.name].terms.index(term)     # `rules._present` passes a claim with a subset of the terms

        def rec_exponent(claim, **inputs):
            out = exponent(claim, **inputs)
            rec = log()
            if rec.depth:
                rec.helper_outputs += [(claim.name, full_index(claim, t), v) for t, v in zip(claim.terms, out)]
            else:
                for n, (_, _, r) in enumerate(rec.maxes):
                    if any(v is r for v in inputs.values()):
                        rec.consumed.add(n)
                rec.outputs += [(claim.name, full_index(claim, t), v) for t, v in zip(claim.terms, out)]
            return out

        def rec_coef(claim, term, name):
            if log().depth:
                log().helper_coefs.append((claim.name, full_index(claim, claim.terms[term])))
            return coef(claim, term, name)

        def rec_max(a, b):
            out = mono_max(a, b)
            if not log().depth and any(axis.startswith(SYM) for axis in a.axes | b.axes):
                # a fresh object (`max` caches: an equal result of another call, or an operand, would be its identity)
                out = Mono(out.powers) if isinstance(out, Mono) else Envelope(out.groups)
                log().maxes.append((a, b, out))
            return out

        patches = [(Claim, "exponent", rec_exponent), (Claim, "coef", rec_coef), (Mono, "max", rec_max)]
        for name in HELPERS:
            original = getattr(rules, name)
            patches += [(module, name, self._helper(original)) for module_name, module in list(sys.modules.items())
                        if module is not None and module_name.split(".", 1)[0] == "tensor_engine"
                        and getattr(module, name, None) is original]
        for owner, attr, value in patches:
            self._stack.enter_context(mock.patch.object(owner, attr, value))
        return self

    def __exit__(self, *exc):
        return self._stack.__exit__(*exc)

    def _helper(self, fn):
        def wrapped(*args, **kwargs):
            rec = self.log
            if rec.depth:
                return fn(*args, **kwargs)
            rec.depth += 1
            rec.helper_outputs, rec.helper_coefs = [], []
            try:
                out = fn(*args, **kwargs)
            finally:
                rec.depth -= 1

            def tag(v):
                # a componentwise max of claim terms (`mono_max` of terms growing along different axes, e.g. a
                # matrix whose fans grow along different axes) comes from every term it dominates
                claims = (sorted({(c, i) for c, i, w in rec.helper_outputs
                                  if w == v or isinstance(v, Envelope) and any(w == m for g in v.groups for m in g)})
                          or sorted({(c, i) for c, i, w in rec.helper_outputs
                                     if isinstance(w, Mono) and isinstance(v, Mono) and w.le(v)})
                          or sorted(set(rec.helper_coefs)))
                axis = f"{SYM}gain{self.counter}"
                self.counter += 1
                rec.gains[axis] = (v, tuple(claims))
                return v + Mono.of(**{axis: 1})
            return [tag(v) for v in out] if isinstance(out, list) else tag(out)
        return wrapped

    def run(self, op: Op, direction: str, channel: str | None, a, params, present: tuple, sign: int = 1
            ) -> list[Attributed] | None:
        """The attributed terms of one rule call (None: a configuration the rule refuses). ``params``: symbolic
        `rules.ParamScales` (`sym`) or None; ``present``: which input changes are live; ``sign``: the changes' power."""
        self.log = _Log()
        n = len(op.inputs)
        xs, g = [sym(f"x{i}") for i in range(n)], sym("g")
        dxs = [sym(f"dx{i}", sign) if present[i] else None for i in range(n)]
        ctx = _SymbolicContext(a, channel)
        inputs = xs + [d for d in dxs if d is not None] + [g, sym("factor")]
        inputs += [v for v in (params.sigma, params.mu, params.grown) if v is not None] if params is not None else []
        try:
            if direction == "forward":
                out = [("", t) for t in rules.forward(op, xs, params, ctx)]
            elif direction == "delta":
                out = [("", t) for t in rules.delta(op, xs, dxs, params, ctx)]
                out += [(f"emit {c}: ", t) for c, t in ctx.emitted]
            elif direction == "backward":
                out = [(f"in{i}: ", t) for i, t in enumerate(rules.backward(op, xs, g, params, sym("factor"), a))]
            else:
                out = [("", rules.param_activation(op, xs, a, sym("factor")))]
        except (NotImplementedError, ValueError):
            return None
        signs = {f"dx{i}": sign for i in range(n)}
        prefix = f"{op.attrs['fn']}: " if op.kind == "act" else ""
        return [Attributed(slot, prefix + slot + self._role(term, signs), term, t, factors)
                for slot, t in out for factors, term in self._attribute(t, inputs, signs)]

    def _role(self, t: Mono, signs: dict) -> str:
        parts = []
        for axis, p in t.powers:
            if not axis.startswith(SYM):
                continue
            if axis in self.log.gains:
                name = "gain"
            else:
                name = axis[len(SYM):]
                p = Fraction(p) / signs.get(name, 1)
            signed = f"+{p}" if p >= 0 else str(p)
            parts.append(f"+{name}" if p == 1 else f"-{name}" if p == -1 else f"{signed}*{name}")
        return "".join(parts).lstrip("+") or "1"

    def _attribute(self, t, inputs: list, signs: dict, used: frozenset = frozenset()) -> list[tuple[tuple, Mono]]:
        rec = self.log
        for n, (a, b, r) in enumerate(rec.maxes):
            if n not in used and n not in rec.consumed and r is t and a != b:
                return self._attribute(a, inputs, signs, used | {n}) + self._attribute(b, inputs, signs, used | {n})
        if isinstance(t, Envelope):         # a max (of mins) of terms over different symbols: each term is returned
            return [x for g in t.groups for m in g for x in self._attribute(m, inputs, signs, used)]
        tags = [axis for axis, _ in t.powers if axis in rec.gains]
        found = [(c, i) for c, i, v in rec.outputs
                 if v == t or isinstance(v, Envelope) and any(m == t for g in v.groups for m in g)]
        if tags and not found:
            stripped = t
            for axis, p in t.powers:
                if axis in rec.gains:
                    stripped = stripped - (Mono.of(**{axis: 1}) + rec.gains[axis][0]) * p
            found = [(c, i) for c, i, v in rec.outputs if v == stripped] or self._near(stripped, signs)
        factors = tuple(tuple(dict.fromkeys(f)) for f in [found] + [rec.gains[axis][1] for axis in tags] if f)
        if factors:
            return [(factors, t)]
        if any(t == x for x in inputs):
            return [((PASSTHROUGH,), t)]
        near = self._near(t)
        if near:
            return [((tuple(dict.fromkeys(near)),), t)]
        if _graph_part(t) == Mono():
            return [((PASSTHROUGH,), t)]
        return [(((("UNATTRIBUTED", 0),),), t)]


    def _near(self, t, signs: dict | None = None) -> list[tuple[str, int]]:
        """The claim terms ``t`` is plus inputs. With ``signs`` (the changes' powers): only claim terms over the inputs
        (a constant one is near every term) and only inputs added (positive powers)."""
        return [(c, i) for c, i, v in self.log.outputs if isinstance(t - v, Mono) and _graph_part(t - v) == Mono()
                and (signs is None or v != _graph_part(v)
                     and all(p / signs.get(a[len(SYM):], 1) > 0 for a, p in (t - v).powers))]


def _graph_part(t: Mono) -> Mono:
    return Mono(tuple((a, p) for a, p in t.powers if not a.startswith(SYM)))


def concrete(term, values: dict[str, object]) -> Affine | None:
    """A symbolic term (`Symbolic.run`) at the inputs' values (by symbol name; a tagged gain's value is already in the
    term's graph part). An envelope whose members differ only in their graph part is that envelope plus their common
    symbolic part; None for one whose members' symbolic parts differ (no single value)."""
    if isinstance(term, Envelope):
        parts = {m - _graph_part(m) for g in term.groups for m in g}
        if len(parts) != 1:
            return None
        (part,) = parts
        return Affine(term - part) + concrete(part, values)
    out = Affine(_graph_part(term))
    for axis, p in term.powers:
        name = axis[len(SYM):] if axis.startswith(SYM) else None
        if name is not None and not name.startswith("gain"):
            value = values[name]
            out = out + (value if isinstance(value, Affine) else Affine(value)) * p
    return out
