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


def symbols(term: Affine, op: Op) -> tuple[tuple[str, Fraction], ...]:
    """Name a term's variables as positivity-table roles name the rule's inputs."""
    out: dict[str, Fraction] = {}
    for var, coefficient in term.coeffs:
        index = _input_of(op, var) if var.kind in ("F", "Dshared", "Dlocal", "Dprop", "S") else None
        if index is not None:
            name = f"x{index}" if var.kind == "F" else f"dx{index}"
        elif var.kind in ("sigma", "mu", "grown") and op.param is not None and var.owner == op.param.name:
            name = var.kind
        elif var.kind == "alpha" and var.owner == op.output.name:
            name = "factor"
        else:
            name = f"?{var}"
        out[name] = out.get(name, Fraction(0)) + coefficient
    return tuple(sorted(out.items()))


def role_matches(row, role: str, folded_inputs: bool = True) -> bool:
    """Whether an ATTAINS role describes a row's symbolic term."""
    fn, slot, wanted = _role_symbols(role)
    if slot.startswith("in") or (fn and fn != row.fn) or slot.startswith("emit") != row.emitted:
        return False
    have = {}
    for name, coefficient in row.symbols:
        name = "mu" if name == "grown" else name
        have[name] = have.get(name, Fraction(0)) + coefficient
    have.pop("factor", None)
    canon: dict[str, Fraction] = {}
    for name, coefficient in wanted.items():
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
    """A table entry for one op: a lower entry reads as upper_only where the op does not meet its structural side
    conditions (`positivity.STRUCTURAL`; ``holds`` computes the op's, called only for such an entry)."""
    from .positivity import STRUCTURAL
    required = STRUCTURAL.get(key, ())
    if value[0] != "lower" or not required:
        return value
    met = holds()
    missing = [condition for condition in required if condition not in met]
    if missing:
        return "upper_only", f"{value[1]} needs {', '.join(missing)}, not derived from the graph for this op"
    return value


def side_conditions(graph: Graph, op: Op) -> frozenset[str]:
    """The structural side conditions (`positivity.STRUCTURAL`) the op meets at init.

    "constant init": its parameter, if any, starts at a constant (`Primitive.constant_param`, not pretrained).
    "orthogonal inputs": flipping some per-layer weight negates the product of inputs 0 and 1 exactly (an odd product
    under the source's exact key, `provenance`), so E[x_i b_i] = 0 at init (`normalized_residual_forward_lower_flip`).
    A per-layer weight is a parameter of the op's repeated block used nowhere else and not shared across depth, so the
    representative block's parities are those of every layer; an op outside a repeated block derives none."""
    out = set()
    if op.param is None or (primitives.of(op).constant_param and not op.param.pretrained):
        out.add("constant init")
    block = next((b for b in roles.blocks(graph).values() if op in b.ops), None)
    if block is not None and len(op.inputs) >= 2:
        inside = {id(o) for o in block.ops}
        outside = {o.param.name for o in graph.ops if o.param is not None and id(o) not in inside}
        local = {o.param.name for o in block.ops if o.param is not None} - outside - graph.depth_tied
        parity = provenance.init_provenance(graph).parity
        x, b = parity[op.inputs[0].name], parity[op.inputs[1].name]
        if any(x.get(source, 1) * b.get(source, 1) == -1 for source in local):
            out.add("orthogonal inputs")
    return frozenset(out)


def forward_upper_only(op: Op, term: Affine, role_term: Affine,
                       records: list[tuple[str, tuple]], table: dict, graph: Graph) -> bool:
    """Whether a forward term is classified only as an upper bound by the positivity table.

    A term is cited to the claim outputs it equals. One that equals none (a pretrained weight's grown part acting as
    an update, whose gain a claim returns alone) is classified by the table entries of the claims the rule read whose
    role it has (the role identifies the claim term, so a claim that did not output the term can be credited; entries
    that disagree on attainment raise); with no such entry it is the table's "passthrough" (no claim outputs it). Unlike
    `nondegeneracy._pseudo_source` the fallback needs no single-input guard: the row must still match a passthrough
    entry by role, and an unlisted role raises."""
    term = term if isinstance(term, Affine) else Affine(term)
    refs = []
    for claim, outputs in records:
        refs.extend(ClaimRef(claim, index, how) for index, output in outputs
                    if (how := match(term, output, False)) in MATCHES)
    cited = next((tuple(ref for ref in refs if ref.how == how) for how in MATCHES
                  if any(ref.how == how for ref in refs)), ())
    role_term = role_term if isinstance(role_term, Affine) else Affine(role_term)
    row = _ForwardRow(op.kind, symbols(role_term, op), primitives.of(op).variant(op))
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
        if not keys:
            continue
        matching = [key for key in keys
                    if len(key) < 5 or role_matches(row, key[4], folded_inputs=False)]
        if len(matching) > 1:
            roles = [key[4] if len(key) >= 5 else "<unscoped>" for key in keys]
            raise DerivationError(
                f"{op.output.name}: {op.kind} forward term {ref.claim}#{ref.term} has "
                f"{len(matching)} matching positivity classifications (available roles: {roles})"
            )
        if matching:
            found.append(gated(matching[0], table[matching[0]], lambda: side_conditions(graph, op)))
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
    emitted: bool = False


def _input_of(op: Op, var: Var) -> int | None:
    for index, tensor in enumerate(op.inputs):
        if var.kind != "S" and tensor.name == var.owner:
            return index
        if var.kind == "S":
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
