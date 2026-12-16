"""The premises each claim's engine reading rests on (`Stated.consequence`), generated into
`formal/TensorEngine/Generated/Rests.lean` for the derivation certificate checker (`Core/CertData.lean`): every
`Stated(name, ..., consequence=...)` call in the engine's sources whose name, consequence and kinds are literals, read
statically (so the table does not depend on what a run imported or called); and, keyed by family, every premise stated
per op (`assumptions.per_op`: `<family> at <op>`), from every one an activation's rules can state
(`primitives.act.per_op_premises`); and, keyed by a rule reading no claim carries, desiderata, divisor attainment
and floor branches (`by_reading`). A `Stated` call with a computed name, consequence or kinds is an error; a `per_op`
call of a family the table lacks is `computed`: no entry, a gap (`tests/test_derivation_certificate.py`)."""
from __future__ import annotations

import ast
from functools import cache
from pathlib import Path

PACKAGE = Path(__file__).resolve().parents[1]


def _named(function: str) -> list[tuple[str, ast.Call]]:
    """(source path, call) of each call of ``function`` in the engine's sources."""
    return [(path.relative_to(PACKAGE.parent).as_posix(), node) for path in sorted(PACKAGE.rglob("*.py"))
            for node in ast.walk(ast.parse(path.read_text(encoding="utf-8")))
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == function]


def _calls() -> list[tuple[str, ast.Call]]:
    """(source path, call) of each `Stated` call with a consequence, `per_op`'s own (a family's) aside."""
    return [(path, node) for path, node in _named("Stated") if any(k.arg == "consequence" for k in node.keywords)
            and not any(k.arg == "family" for k in node.keywords)]


def _strings(node: ast.expr) -> tuple[str, ...] | None:
    """The strings of a literal tuple or list."""
    if isinstance(node, (ast.Tuple, ast.List)) and all(isinstance(e, ast.Constant) for e in node.elts):
        return tuple(e.value for e in node.elts)
    return None


def _literal(node: ast.Call) -> tuple[str, tuple[str, ...], tuple[str, ...]] | None:
    """The call's name, consequence and kinds, where all are literals."""
    name = node.args[0]
    given = {k.arg: _strings(k.value) for k in node.keywords if k.arg in ("consequence", "kinds")}
    if not isinstance(name, ast.Constant) or None in given.values():
        return None
    return name.value, given["consequence"], given.get("kinds", ())


def parsed(calls: list[tuple[str, ast.Call]]) -> tuple[tuple[str, tuple[str, ...], tuple[str, ...]], ...]:
    """Each call's (name, consequence, kinds); a computed one is an error, never a missing row."""
    found = [(path, node, _literal(node)) for path, node in calls]
    bad = [f"{path}:{node.lineno}" for path, node, literal in found if literal is None]
    if bad:
        raise ValueError(f"a Stated with a computed name, consequence or kinds has no rests row: {', '.join(bad)}")
    return tuple(literal for _, _, literal in found)


@cache
def _literals() -> tuple[tuple[str, tuple[str, ...], tuple[str, ...]], ...]:
    return parsed(_calls())


@cache
def pairs() -> tuple[tuple[str, str], ...]:
    """(claim, premise) of a premise every op's reading rests on, sorted."""
    return tuple(sorted({(claim, name) for name, claims, kinds in _literals() if not kinds for claim in claims}))


@cache
def by_kind() -> tuple[tuple[str, str, str], ...]:
    """(kind, claim, premise) of a premise (`Stated.kinds`) only the readings of ops of that kind rest on, sorted."""
    return tuple(sorted({(kind, claim, name) for name, claims, kinds in _literals() for kind in kinds
                         for claim in claims}))


@cache
def readings() -> tuple[tuple[str, str], ...]:
    """(reading, premise): a rule reading no claim carries, resting on a premise: an averaged count read coherent."""
    from ..provenance import AVERAGED_READING, COHERENT_AVERAGE
    return ((AVERAGED_READING, COHERENT_AVERAGE.name),)


@cache
def by_family() -> tuple[tuple[str, str], ...]:
    """(claim, family): the claim's reading at an op rests on `<family> at <op>`, sorted."""
    from ..primitives.act import per_op_premises
    return tuple(sorted({(claim, s.family) for s in per_op_premises("op") for claim in s.consequence}))


@cache
def by_reading() -> tuple[tuple[str, str], ...]:
    """Per-op readings without a claim: desiderata, divisor attainment and floor branches."""
    from ..assumptions import attained_divisors, floor_branch, floor_reading, non_lazy_tensor, nondegenerate_read
    floors = tuple((floor_reading(bound), floor_branch("op", bound, "").family) for bound in (False, True))
    return (*floors, ("divisor", attained_divisors("op").family),
            ("non_lazy", non_lazy_tensor("op").family),
            ("nondegenerate", nondegenerate_read("x", "op", 0, "input").family))


def computed() -> list[tuple[str, int]]:
    """(path, line) of each `per_op` call whose family is not a literal the per-op table holds."""
    families = {family for _, family in (*by_family(), *by_reading())}
    return [
        (path, node.lineno) for path, node in _named("per_op")
        if not (node.args and isinstance(node.args[0], ast.Constant) and node.args[0].value in families)]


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
                    if claim not in premise.consequence:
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
            "/-- (kind, direction, claim, premise) and the count whose growth needs that premise. -/\n"
            "def gradientCounts : List ((String × String × String × String) × Rules.Expr) := [\n"
            + _gradient_counts() + "\n]\n\n"
            "end TensorEngine.Generated\n")
