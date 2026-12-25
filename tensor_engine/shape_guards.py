"""Dynamo's shape guards as integer formulas over the graph inputs' runtime extents, and the extents where each is false
(`frontend._Builder.dynamo_guards`). A guard is proved true and defined at every extent >= 2 by the verified core
(`always`, `Core/Guard.lean`, soundness `always_sound`); the falsifier search is a Python search whose every point is
evaluated exactly. Roots and float constants are read as exact reals, an approximation of Python's floating point
(`floating`)."""
from __future__ import annotations

import ast
import functools
import math
import operator
from collections.abc import Callable, Mapping

import sympy

from . import core

LOWEST = 2      # `always` proves from here up; Dynamo specialises extents 0 and 1 and guards ``2 <= size``
NEAR = 16       # `false_points` tries every extent within this of the traced one and of 0


class mod(sympy.Function):     # noqa: N801 - sympy's naming of functions
    """Python's ``a % b``, kept whole until both are numbers (sympy's `Mod` factors a common term out of them)."""
    is_integer = True

    @classmethod
    def eval(cls, a, b):
        return sympy.Mod(a, b) if a.is_number and b.is_number else None


class root(sympy.Function):     # noqa: N801 - sympy's naming of functions
    """``a ** (1 / n)``, kept whole until ``a`` is a number (sympy takes factors out of a root)."""

    @classmethod
    def eval(cls, a, n):
        return a ** (1 / n) if a.is_number else None


def _power(a: sympy.Basic, b: sympy.Basic) -> sympy.Basic:
    return root(a, 1 / b) if b.is_Rational and b.p == 1 and b.q > 1 else a ** b


RELATIONS = {ast.Eq: sympy.Eq, ast.NotEq: sympy.Ne, ast.Lt: sympy.Lt, ast.LtE: sympy.Le, ast.Gt: sympy.Gt,
             ast.GtE: sympy.Ge}
ARITHMETIC = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Pow: _power,
              ast.FloorDiv: lambda a, b: sympy.floor(a / b), ast.Mod: mod}


class trunc(sympy.Function):     # noqa: N801 - sympy's naming of functions
    """``math.trunc``: rounds toward zero."""
    is_integer = True

    @classmethod
    def eval(cls, x):
        return sympy.Integer(int(x)) if x.is_number else None


CALLS = {"Max": sympy.Max, "Min": sympy.Min, "math.floor": sympy.floor, "math.ceil": sympy.ceiling,
         "math.trunc": trunc, "torch.sym_float": lambda x: x, "torch.sym_max": sympy.Max, "torch.sym_min": sympy.Min}


class Unsolved(ValueError):
    """A guard the solver cannot read, or cannot decide true at every extent."""


def formula(guard: str, symbols: Mapping[tuple[str, int], sympy.Symbol], fixed: Callable[[str], int]) -> sympy.Basic:
    """``guard``'s source as a formula: ``L['x'].size()[j]`` is ``symbols[('x', j)]``, any other size read is the
    integer ``fixed`` evaluates its source to."""
    def read(node):
        if isinstance(node, ast.Expression):
            return read(node.body)
        if isinstance(node, ast.BoolOp):
            return (sympy.And if isinstance(node.op, ast.And) else sympy.Or)(*map(read, node.values))
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.Not, ast.USub)):
            return sympy.Not(read(node.operand)) if isinstance(node.op, ast.Not) else -read(node.operand)
        if isinstance(node, ast.Compare) and all(type(op) in RELATIONS for op in node.ops):
            terms = [read(node.left), *map(read, node.comparators)]
            return sympy.And(*(RELATIONS[type(op)](a, b) for op, a, b in zip(node.ops, terms, terms[1:])))
        if isinstance(node, ast.BinOp) and type(node.op) in ARITHMETIC:
            return ARITHMETIC[type(node.op)](read(node.left), read(node.right))
        if isinstance(node, ast.Constant) and type(node.value) in (int, bool, float):
            return sympy.Rational(node.value)       # a float's exact binary value
        if isinstance(node, ast.Call) and ast.unparse(node.func) in CALLS and not node.keywords:
            return CALLS[ast.unparse(node.func)](*map(read, node.args))
        if _size_read(node):
            owner = node.value.func.value
            if isinstance(owner, ast.Subscript) and isinstance(owner.value, ast.Name) and owner.value.id == "L" \
                    and (owner.slice.value if isinstance(owner.slice, ast.Constant) else None, node.slice.value) \
                    in symbols:
                return symbols[owner.slice.value, node.slice.value]
            try:
                size = fixed(ast.unparse(node))
            except Exception as error:     # noqa: BLE001 - its reason, named
                raise Unsolved(f"{ast.unparse(node)} does not evaluate ({type(error).__name__}: {error})") from None
            if type(size) is not int:
                raise Unsolved(f"{ast.unparse(node)} is not an integer")
            return sympy.Integer(size)
        raise Unsolved(f"{ast.unparse(node)!r} is outside the guard language the engine reads")
    try:
        return read(ast.parse(guard, mode="eval"))
    except (SyntaxError, TypeError) as error:
        raise Unsolved(str(error)) from None


def _size_read(node) -> bool:
    """``<owner>.size()[j]`` with a literal j."""
    return isinstance(node, ast.Subscript) and isinstance(node.slice, ast.Constant) and type(node.slice.value) is int \
        and isinstance(node.value, ast.Call) and not node.value.args and not node.value.keywords \
        and isinstance(node.value.func, ast.Attribute) and node.value.func.attr == "size"


def conjuncts(guard: sympy.Basic) -> tuple[sympy.Basic, ...]:
    """``guard``'s conjuncts (a chained comparison ``9 <= T <= 64`` is two), each solved on its own."""
    return guard.args if isinstance(guard, sympy.And) else (guard,)


def false_points(guard: sympy.Basic, traced: Mapping[sympy.Symbol, int],
                 moves: Callable[[sympy.Symbol], list[frozenset]]) -> list[dict[sympy.Symbol, int]]:
    """Extents (``traced`` with one move's symbols set to one value >= 0) where ``guard`` is false: for each of
    its symbols and each side of its traced value n, the first of ``moves(symbol)`` that falsifies it there (the move's
    other symbols set to it) at n +- 2^i (i < 63), within `NEAR` of n or of 0, or next to a root of one of its
    relations (`_roots`): the falsifying value nearest n, bisected back to the guard's boundary (a bound c: c + 1 or
    c - 1). A guard the core proves from `LOWEST` up (`always`) is searched below it only. A side none falsifies
    gives no point: the search proves nothing (`orthant`, `always` do). `Unsolved` when ``guard`` is false at
    ``traced`` (`holding`)."""
    holding(guard, traced)
    proved = all(traced[s] >= LOWEST for s in guard.free_symbols) and always(guard)
    points = [point for symbol in sorted(guard.free_symbols, key=str) for side in (-1, 1)
              if (point := next(filter(None, (_nearest_false(guard, traced, moved, symbol, side, proved)
                                              for moved in moves(symbol))), None)) is not None]
    return list({tuple(sorted(p.items(), key=str)): p for p in points}.values())


def _nearest_false(guard, traced, moved, symbol, side, proved: bool) -> dict | None:
    """The extents with ``moved`` set to the value nearest ``symbol``'s traced one on ``side`` where ``guard`` is false,
    at its boundary; ``proved``: it holds wherever every extent is at least `LOWEST`, so only values below are tried."""
    n = traced[symbol]

    def at(c):
        return {**traced, **dict.fromkeys(moved, c)}
    fixed = {s: v for s, v in traced.items() if s not in moved}
    candidates = {n + side * 2 ** i for i in range(63)} | set(range(n - NEAR, n + NEAR + 1)) \
        | set(range(LOWEST + NEAR)) | _roots(guard.subs(fixed), symbol, moved)
    nearest = sorted((c for c in candidates if c >= 0 and (c - n) * side > 0 and not (proved and c >= LOWEST)),
                     key=lambda c: abs(c - n))
    false = next((c for c in nearest if not decided(guard, at(c))), None)
    if false is None:
        return None
    true = n
    while abs(false - true) > 1:     # holds at ``true``, not at ``false``
        middle = (false + true) // 2
        true, false = (middle, false) if decided(guard, at(middle)) else (true, middle)
    return at(false)


def orthant(guard: sympy.Basic, traced: Mapping[sympy.Symbol, int]) -> sympy.Basic:
    """``guard`` with each extent s written s + n - `LOWEST` (n its traced value): `always` of it proves ``guard`` at
    every extents at least the traced ones, jointly."""
    return guard.xreplace({s: s + (n - LOWEST) for s, n in traced.items()})


def floating(guard: str) -> bool:
    """Whether Python evaluates guard source ``guard`` in floating point (a float literal or ``torch.sym_float``),
    which `formula` reads as exact reals."""
    return any(isinstance(node, ast.Constant) and type(node.value) is float
               or isinstance(node, ast.Call) and ast.unparse(node.func) == "torch.sym_float"
               for node in ast.walk(ast.parse(guard, mode="eval")))


def holding(guard: sympy.Basic, point: Mapping[sympy.Symbol, int]) -> sympy.Basic:
    """``guard``, read from a Dynamo trace at ``point``; `Unsolved` where it is false there (Dynamo's guards hold at the
    extents it traced: the formula misread it)."""
    if not decided(guard, point):
        raise Unsolved(f"{guard} is false at the traced extents {dict(point)}, where Dynamo's guards hold: misread")
    return guard


def decided(guard: sympy.Basic, point: Mapping[sympy.Symbol, int]) -> bool:
    """``guard``'s truth at ``point``, false where Python raises evaluating any part of it (`_at`: Dynamo's guard does
    not hold there); `Unsolved` where it does not evaluate to one."""
    try:
        value = _at(guard, point, {})
    except _Undefined:
        return False
    if value not in (sympy.true, sympy.false):
        raise Unsolved(f"{guard} does not decide at {point}")
    return value is sympy.true


class _Undefined(Exception):
    """An arithmetic term is no finite real at a point."""


def _at(e: sympy.Basic, point: Mapping[sympy.Symbol, int], seen: dict) -> sympy.Basic:
    """``e`` at ``point``, each term computed once from its arguments' values (``seen``); `_Undefined` where an
    arithmetic term is no finite real (a zero divisor, a root of a negative): checked term by term, as sympy absorbs
    an undefined one (``1 / zoo`` is 0, ``Ne(zoo, 3)`` true)."""
    if e not in seen:
        try:
            value = e.func(*[_at(a, point, seen) for a in e.args]) if e.args else sympy.sympify(point.get(e, e))
        except (ZeroDivisionError, TypeError, ValueError):     # sympy's zero modulus, comparison with zoo, with nan
            raise _Undefined from None
        if value.is_number and not (value.is_finite and value.is_real):
            raise _Undefined
        seen[e] = value
    return seen[e]


def _roots(guard: sympy.Basic, symbol: sympy.Symbol, moved: frozenset) -> set[int]:
    """The integers next to each real root of a relation of ``guard``, ``moved`` all set to ``symbol``; none for a
    relation through a rounding or a remainder (not asked of sympy, which may not return on nested ones) or one sympy
    cannot solve."""
    found = set()
    for relation in guard.atoms(sympy.core.relational.Relational):
        if relation.has(sympy.floor, sympy.ceiling, sympy.Mod, mod, trunc):
            continue
        try:
            roots = sympy.solve((relation.lhs - relation.rhs).subs({s: symbol for s in moved}), symbol)
        except (NotImplementedError, ValueError, TypeError):
            continue
        found |= {int(math.floor(root)) + d for root in roots if root.is_real for d in (-1, 0, 1, 2)}
    return found


def _reduces_true(guard: sympy.Basic) -> bool:
    """Without the core: ``guard``, with no root and every divisor a nonzero number (so Python raises nowhere), with each
    extent written m + `LOWEST` (m >= 0) is sympy's ``true``."""
    divisors = [sympy.fraction(f.args[0])[1] for f in guard.atoms(sympy.floor, sympy.ceiling)] \
        + [m.args[1] for m in guard.atoms(mod, sympy.Mod)]
    if guard.atoms(root) or not all(d.is_number and d != 0 for d in divisors):
        return False
    steps = {s: sympy.Symbol(f"{s}_step", integer=True, nonnegative=True) + LOWEST for s in guard.free_symbols}
    return guard.subs(steps) is sympy.true


@core.verified(_reduces_true)
def always(guard: sympy.Basic) -> bool:
    """``guard`` proved true, Python raising nowhere, at every integer extents >= `LOWEST` by the core
    (`Core/Guard.lean`); False where it is outside the core's language (`_encoded`) or not proved."""
    text = _encoded(guard, sorted(guard.free_symbols, key=str))
    return text is not None and core.ask(f"guard {text}") == "true"


RELATION_TOKENS = {sympy.Le: "le", sympy.Lt: "lt", sympy.Eq: "eq", sympy.Ne: "ne"}
UNARY_TOKENS = {sympy.floor: "floor", sympy.ceiling: "ceil"}
FOLDED_TOKENS = {sympy.Add: "+", sympy.Mul: "*", sympy.Max: "max", sympy.Min: "min", sympy.And: "and",
                 sympy.Or: "or"}


def _encoded(e: sympy.Basic, symbols: list) -> str | None:
    """``e`` in the core's prefix syntax (`Core/Guard.lean`: `formula`), extents numbered by ``symbols``; None outside
    it (a power not a natural or root, a modulus of zero, another ``trunc``, a negation). A floor or ceiling of a
    quotient by a term is a floor division, a modulus by a term ``a - b * (a // b)``; ``trunc(a ** (1 / n))`` a root,
    read exactly (an approximation of Python's float root, exact while its float is)."""
    if e is sympy.true:
        return "top"
    if isinstance(e, (trunc, sympy.floor)) and isinstance(e.args[0], root):
        radicand = _encoded(e.args[0].args[0], symbols)
        return None if radicand is None else f"root {radicand} {e.args[0].args[1]}"
    if isinstance(e, sympy.Rational):
        return f"c {e.p} {e.q}"
    if isinstance(e, sympy.Symbol):
        return f"v {symbols.index(e)}"
    if isinstance(e, (sympy.Ge, sympy.Gt)):     # a >= b as b <= a
        head, args = "le" if isinstance(e, sympy.Ge) else "lt", (e.rhs, e.lhs)
    elif type(e) in RELATION_TOKENS:
        head, args = RELATION_TOKENS[type(e)], (e.lhs, e.rhs)
    elif type(e) in UNARY_TOKENS:
        numerator, denominator = sympy.fraction(e.args[0])     # as written: `together` cancels a common factor
        if denominator.is_number:       # a sum, over one denominator
            numerator, denominator = sympy.fraction(sympy.together(e.args[0]))
        if denominator.is_number:
            head, args = UNARY_TOKENS[type(e)], e.args
        elif isinstance(e, sympy.floor):        # a // b
            head, args = "//", (numerator, denominator)
        else:       # ceil(a / b) = -((-a) // b)
            return _encoded(-sympy.floor(-numerator / denominator, evaluate=False), symbols)
    elif isinstance(e, (mod, sympy.Mod)) and e.args[1].is_Integer and e.args[1] != 0:
        dividend = _encoded(e.args[0], symbols)
        return None if dividend is None else f"mod {dividend} {e.args[1]}"
    elif isinstance(e, (mod, sympy.Mod)):      # a % b = a - b * (a // b)
        a, b = e.args
        return _encoded(sympy.Add(a, -b * sympy.floor(a / b, evaluate=False), evaluate=False), symbols)
    elif isinstance(e, sympy.Pow) and e.exp.is_Integer and e.exp >= 0:
        base = _encoded(e.base, symbols)
        return None if base is None else f"^ {base} {e.exp}"
    elif type(e) in FOLDED_TOKENS:      # n-ary, folded to the left
        parts = [_encoded(a, symbols) for a in e.args]
        return None if None in parts else functools.reduce(lambda a, b: f"{FOLDED_TOKENS[type(e)]} {a} {b}", parts)
    else:
        return None
    parts = [_encoded(a, symbols) for a in args]
    return None if None in parts else " ".join([head, *parts])
