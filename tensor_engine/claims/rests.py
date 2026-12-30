"""The premises each claim's engine reading rests on (`Claim.rests`), generated into
`formal/TensorEngine/Generated/Rests.lean` for the derivation certificate checker (`Core/CertData.lean`): every
`Stated` or `Premise` a claim names; keyed by family, every premise stated per op (`assumptions.per_op`: `<family> at
<op>`), from every one an activation's rules can state (`primitives.act.per_op_claims`); and, keyed by a rule reading no
claim carries, desiderata, divisor attainment and floor branches (`by_reading`)."""
from __future__ import annotations

from functools import cache

from ..assumptions import (EXP_CHANGE_MOMENTS, FLIP_JUMP_BOUNDS, INDEPENDENT_FACTORS, SUM_TERM_MOMENTS,
                           MONOMIAL_DOMAIN, MONOMIAL_MOMENTS, MONOMIAL_SCALES, MONOMIAL_SMALL_BALL,
                           INIT_SUM_SEPARATION, ORTHOGONAL_ADDENDS, ROUTE_MARGIN)

# the premises of `Claim.rests` stated only where a read logs them (`Claim._read_rests`); every other keeps its hand
# sites (O36)
MOMENTS = frozenset({INDEPENDENT_FACTORS.name, ORTHOGONAL_ADDENDS.name})
DERIVED = MOMENTS | {INIT_SUM_SEPARATION.name, ROUTE_MARGIN.name, EXP_CHANGE_MOMENTS.name, FLIP_JUMP_BOUNDS.name,
                     MONOMIAL_DOMAIN.name, MONOMIAL_MOMENTS.name, MONOMIAL_SMALL_BALL.name, MONOMIAL_SCALES.name}


@cache
def pairs() -> tuple[tuple[str, str], ...]:
    """(claim, premise) of a premise every op's reading rests on, sorted."""
    from . import CLAIMS
    return tuple(sorted({(claim.name, entry.name) for claim in CLAIMS.values() for entry in claim.rests
                         if not getattr(entry, "kinds", ())}))


@cache
def by_kind() -> tuple[tuple[str, str, str], ...]:
    """(kind, claim, premise) of a premise (`Stated.kinds`) only the readings of ops of that kind rest on, sorted."""
    from . import CLAIMS
    return tuple(sorted({(kind, claim.name, entry.name) for claim in CLAIMS.values() for entry in claim.rests
                         for kind in getattr(entry, "kinds", ())}))


@cache
def tested_use() -> tuple[tuple[str, ...], tuple[str, ...], tuple[str, ...]]:
    """The premise names `rules.tested_use_stated` reads: an aligned update's; a sign update's where its fan-in grows;
    and those a routed member's growing positions add."""
    from ..assumptions import Structure
    from ..exponents import ONE, Mono
    from ..rules import tested_use_stated
    grown = Mono.of(width=1)

    def names(*args, **kw):
        return tuple(s.name for s in tested_use_stated(*args, **kw))
    sign = names(Structure.SIGN, ONE, grown)
    return names(Structure.ALIGNED, ONE, grown), sign, names(Structure.SIGN, grown, grown, routed=True)[len(sign):]


@cache
def stated_premises() -> tuple[str, ...]:
    """Every premise a rule states through `rulelang.Under` or `OnTestedInput` (with a count, the sum's term moments),
    sorted: each is the premise of its `stated <premise>` reading (`Core/Linear.lean`'s `statedReading`)."""
    from ..assumptions import SUM_TERM_MOMENTS
    from ..rulelang import Under, walk
    from ..rulelang.lean import branch_rule_sets
    roots = [r for rs in branch_rule_sets() for _, rs_roots in rs.roots() for r in rs_roots]
    under = {s.name for r in roots for n in walk(r) if isinstance(n, Under) for s in n.stated}
    return tuple(sorted(under | {name for names in tested_use() for name in names} | {SUM_TERM_MOMENTS.name}))


@cache
def readings() -> tuple[tuple[str, str], ...]:
    """(reading, premise): a rule reading no claim carries, resting on a premise: an averaged count read coherent, and
    each premise a rule states (`stated_premises`)."""
    from ..assumptions import COHERENT_AVERAGE
    from ..provenance import AVERAGED_READING
    return ((AVERAGED_READING, COHERENT_AVERAGE.name), *((f"stated {p}", p) for p in stated_premises()))


@cache
def by_family() -> tuple[tuple[str, str], ...]:
    """(claim, family): the claim's reading at an op rests on `<family> at <op>`, sorted."""
    from ..primitives.act import per_op_claims
    return per_op_claims()


@cache
def by_reading() -> tuple[tuple[str, str], ...]:
    """Per-op readings without a claim: desiderata, divisor attainment and floor branches."""
    from ..assumptions import attained_divisors, floor_branch, floor_reading, non_lazy_tensor, nondegenerate_read
    floors = tuple((floor_reading(bound), floor_branch("op", bound, "").family) for bound in (False, True))
    return (*floors, ("divisor", attained_divisors("op").family),
            ("non_lazy", non_lazy_tensor("op").family),
            ("nondegenerate", nondegenerate_read("x", "op", 0, "input").family))


def _string(s: str) -> str:
    return '"' + s.replace("\\", "\\\\").replace('"', '\\"') + '"'


def _table(rows: tuple[tuple[str, str], ...]) -> str:
    return ",\n".join(f"  ({_string(c)}, {_string(p)})" for c, p in rows)


def _triples(rows: tuple[tuple[str, str, str], ...]) -> str:
    return ",\n".join(f"  ({_string(k)}, {_string(c)}, {_string(p)})" for k, c, p in rows)


def _gradient_counts() -> str:
    """Scope a gradient consequence to its rule's `Under.over` when it names the sum's count."""
    from ..rulelang import Claim, Term, Under, walk
    from ..rulelang.lean import dispatch, expr
    from . import CLAIMS

    rows = set()
    for direction, kinds in dispatch().items():
        if direction not in ("backward", "param_activation"):
            continue
        for kind, rules in kinds.items():
            nodes = [n for root in dict(rules.roots())[direction] for n in walk(root)]
            for u in nodes:
                if not (isinstance(u, Under) and u.over is not None and isinstance(u.e, Term)
                        and isinstance(u.e.e, Claim)):
                    continue
                claim = u.e.e.name.lower()
                count = expr(u.over)
                for premise in u.stated:
                    if premise not in CLAIMS[claim].rests:
                        continue
                    # Every use of this claim in this rule must sum over the same count.
                    arg, = CLAIMS[claim].counts
                    if all(expr(dict(n.args)[arg]) == count for n in nodes if isinstance(n, Claim)
                           and n.name == u.e.e.name):
                        key = ", ".join(map(_string, (kind, direction, claim, premise.name)))
                        rows.add(f"  (({key}),\n   {count})")
    return ",\n".join(sorted(rows))


def lean() -> str:
    return ("/- GENERATED by `python -m tensor_engine.claims --write` from every `Stated` of `tensor_engine`\n"
            "   (`tensor_engine/claims/rests.py`): (claim, premise), the claim's engine reading resting on the\n"
            "   premise; (kind, claim, premise), the same at ops of that kind only; (claim, family), its reading at an\n"
            "   op resting on the premise `<family> at <op>`; and (reading, family), a rule reading no claim carries,\n"
            "   resting on that premise at its op (on a premise, in `rests`).\n"
            "   Compiled into the verified core (`Core/CertData.lean`). Lean core only. -/\n\n"
            "import TensorEngine.Rules.Lang\n\n"
            "namespace TensorEngine.Generated\n\n"
            "def rests : List (String × String) := [\n" + _table(pairs() + readings()) + "\n]\n\n"
            "def restsByKind : List (String × String × String) := [\n" + _triples(by_kind()) + "\n]\n\n"
            "def restsAt : List (String × String) := [\n" + _table(by_family()) + "\n]\n\n"
            "def readingsAt : List (String × String) := [\n" + _table(by_reading()) + "\n]\n\n"
            f"def sumTermMoments : String := {_string(SUM_TERM_MOMENTS.name)}\n\n"
            "/-- `rules.tested_use_stated`'s premises: an aligned update's, a sign update's, a routed member's. -/\n"
            + "".join(f"def testedUse{k} : List String := [{', '.join(map(_string, names))}]\n"
                      for k, names in zip(("Aligned", "Sign", "Routed"), tested_use())) + "\n"
            "/-- (kind, direction, claim, premise) and the count whose growth needs that premise. -/\n"
            "def gradientCounts : List ((String × String × String × String) × Rules.Expr) := [\n"
            + _gradient_counts() + "\n]\n\n"
            "end TensorEngine.Generated\n")
