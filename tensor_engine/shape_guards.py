"""Dynamo's shape guards as integer formulas over the graph inputs' runtime extents, and the extents where each is false
(`frontend._Builder.dynamo_guards`)."""
from __future__ import annotations

import ast
import itertools
import math
import operator
from collections.abc import Callable, Mapping

import sympy

LOWEST = 2      # Dynamo specialises extents 0 and 1: a dynamic extent is at least 2
RESIDUES = 4096     # the most residue cases `_always` simplifies
NEAR = 16       # `false_points` tries every extent within this of the traced one and of `LOWEST`
RELATIONS = {ast.Eq: sympy.Eq, ast.NotEq: sympy.Ne, ast.Lt: sympy.Lt, ast.LtE: sympy.Le, ast.Gt: sympy.Gt,
             ast.GtE: sympy.Ge}
ARITHMETIC = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Pow: operator.pow,
              ast.FloorDiv: lambda a, b: sympy.floor(a / b), ast.Mod: sympy.Mod}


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


def false_points(guard: sympy.Basic, traced: Mapping[sympy.Symbol, int],
                 moves: Callable[[sympy.Symbol], list[frozenset]]) -> list[dict[sympy.Symbol, int]]:
    """Extents (``traced`` with the symbols of one move set to one value >= `LOWEST`) where ``guard`` is false: for
    each of its symbols, the first of ``moves(symbol)`` that falsifies it at n (the traced value, the move's other
    symbols set to it), n +- 2^i (i < 63), within `NEAR` of n or of `LOWEST`, or next to a root of one of its relations
    (`_roots`): the falsifying value nearest n, bisected back to the guard's boundary on that side (a bound c: c + 1
    or c - 1). Empty when ``guard`` is proved true at every extent >= `LOWEST` (`_always`); `Unsolved` when neither
    is found."""
    points = []
    for symbol in sorted(guard.free_symbols, key=str):
        n = traced[symbol]
        for moved in moves(symbol):
            def at(c, moved=moved):
                return {**traced, **dict.fromkeys(moved, c)}
            fixed = {s: v for s, v in traced.items() if s not in moved}
            candidates = {n + d * 2 ** i for i in range(63) for d in (1, -1)} | set(range(n - NEAR, n + NEAR + 1)) \
                | set(range(LOWEST, LOWEST + NEAR)) | _roots(guard.subs(fixed), symbol, moved)
            nearest = sorted(candidates, key=lambda c: (abs(c - n), c))
            false = n if not _decided(guard, at(n)) else next(
                (c for c in nearest if c >= LOWEST and not _decided(guard, at(c))), None)
            if false is None:
                continue
            true = n
            while abs(false - true) > 1:     # holds at ``true``, not at ``false``
                middle = (false + true) // 2
                true, false = (middle, false) if _decided(guard, at(middle)) else (true, middle)
            points.append(at(false))
            break
    if not points and not _always(guard):
        raise Unsolved("no extent falsifies it and it is not proved true at every extent >= 2")
    return points


def _decided(guard: sympy.Basic, point: Mapping[sympy.Symbol, int]) -> bool:
    """``guard``'s truth at ``point``; `Unsolved` where it does not evaluate to one."""
    value = guard.subs(point)
    if value not in (sympy.true, sympy.false):
        raise Unsolved(f"{guard} does not decide at {point}")
    return value is sympy.true


def _roots(guard: sympy.Basic, symbol: sympy.Symbol, moved: frozenset) -> set[int]:
    """The integers next to each real root of a relation of ``guard``, ``moved`` all set to ``symbol`` (a relation
    sympy cannot solve, through floor or Mod, gives none)."""
    found = set()
    for relation in guard.atoms(sympy.core.relational.Relational):
        try:
            roots = sympy.solve((relation.lhs - relation.rhs).subs({s: symbol for s in moved}), symbol)
        except (NotImplementedError, ValueError, TypeError):
            continue
        found |= {int(math.floor(root)) + d for root in roots if root.is_real for d in (-1, 0, 1, 2)}
    return found


def _always(guard: sympy.Basic) -> bool:
    """``guard`` proved true at every extent >= `LOWEST`: each symbol P m + r (m >= 0 an integer, r one of P residues
    from `LOWEST` on) and every residue's guard `_proved`, P grown from 1 by the integer divisors of the floors and Mods
    left (a nested floor needs their product) while that fails."""
    symbols = sorted(guard.free_symbols, key=str)
    steps = {s: sympy.Symbol(f"{s}_step", integer=True, nonnegative=True) for s in symbols}
    period = 1
    while period ** len(symbols) <= RESIDUES:
        cases = [guard.subs({s: period * steps[s] + LOWEST + r for s, r in zip(symbols, residues)})
                 for residues in itertools.product(range(period), repeat=len(symbols))]
        if all(map(_proved, cases)):
            return True
        divisors = {abs(int(d)) for case in cases
                    for d in map(_divisor, case.atoms(sympy.floor, sympy.ceiling, sympy.Mod)) if d.is_Integer} - {1}
        if not divisors:
            return False
        period *= math.lcm(*divisors)
    return False


def _divisor(atom: sympy.Basic) -> sympy.Basic:
    """A Mod's modulus, a floor's or ceiling's denominator."""
    return atom.args[1] if isinstance(atom, sympy.Mod) else sympy.fraction(sympy.together(atom.args[0]))[1]


def _proved(guard: sympy.Basic) -> bool:
    """``guard`` (over integers >= 0) proved true: a relation by `_at_least_zero` of its difference, an And by every
    part, an Or by one; failing that, split on an outermost integer atom proved >= k (k = 1 or 0) into it = k and it
    = k + 1 + s (s >= 0 a fresh integer), each proved."""
    if guard is sympy.true:
        return True
    if isinstance(guard, (sympy.And, sympy.Or)):
        direct = (all if isinstance(guard, sympy.And) else any)(map(_proved, guard.args))
    elif isinstance(guard, sympy.core.relational.Relational):
        d = guard.lhs - guard.rhs       # integer valued
        direct = {sympy.Ge: lambda: _at_least_zero(d), sympy.Gt: lambda: _at_least_zero(d - 1),
                  sympy.Le: lambda: _at_least_zero(-d), sympy.Lt: lambda: _at_least_zero(-d - 1),
                  sympy.Eq: lambda: _at_least_zero(d) and _at_least_zero(-d),
                  sympy.Ne: lambda: _at_least_zero(d - 1) or _at_least_zero(-d - 1)}[type(guard)]()
    else:
        return False
    if direct:
        return True
    atoms = guard.atoms(*INTEGER_ATOMS)
    for atom in (a for a in atoms if a.is_integer and not any(b != a and b.has(a) for b in atoms)):
        k = next((k for k in (1, 0) if _at_least_zero(atom - k)), None)
        rest = sympy.Dummy(integer=True, nonnegative=True)
        if k is not None and _proved(guard.xreplace({atom: k})) and _proved(guard.xreplace({atom: k + 1 + rest})):
            return True
    return False


BOUNDED = (sympy.floor, sympy.ceiling, trunc, sympy.Mod, sympy.Max, sympy.Min, sympy.Pow)
INTEGER_ATOMS = (sympy.floor, sympy.ceiling, trunc, sympy.Mod)      # `_proved` splits those sympy knows integer


def _at_least_zero(expression: sympy.Basic) -> bool:
    """``expression`` >= 0 at every integer >= 0 of its symbols: a quotient by its numerator's sign and its denominator
    at least 1 (or both negated); else each outermost `BOUNDED` atom (a power: a root) it is affine in replaced by a
    bound on the side its coefficient's sign (proved the same way) needs (`_bounds`), then the polynomial left
    `_nonnegative`."""
    numerator, denominator = sympy.fraction(sympy.together(expression))
    if not denominator.is_number:
        return _at_least_zero(denominator - 1) and _at_least_zero(numerator) \
            or _at_least_zero(-denominator - 1) and _at_least_zero(-numerator)
    expression = sympy.expand(expression)
    atoms = {a for a in expression.atoms(*BOUNDED) if not (isinstance(a, sympy.Pow) and a.exp.is_Integer)}
    atom = next((a for a in atoms if not any(b != a and b.has(a) for b in atoms)), None)
    if atom is None:
        return _nonnegative(expression)
    z = sympy.Dummy()
    affine = sympy.expand(expression.xreplace({atom: z}))
    if not affine.is_polynomial(z) or sympy.degree(affine, z) > 1:
        return False
    slope = affine.coeff(z, 1)
    side = "lower" if _at_least_zero(slope) else "upper" if _at_least_zero(-slope) else None
    return side is not None and any(_at_least_zero(affine.subs(z, bound)) for bound in _bounds(atom)[side])


def _bounds(atom: sympy.Basic) -> dict[str, list]:
    """Sound lower and upper bounds of a `BOUNDED` atom (a Mod's only of integers, modulus >= 1; a root's of a base
    >= 0)."""
    x = atom.args[0]
    if isinstance(atom, trunc):
        return _bounds(sympy.floor(x)) if _at_least_zero(x) else _bounds(sympy.ceiling(x)) if _at_least_zero(-x) \
            else {"lower": [], "upper": []}
    if isinstance(atom, sympy.floor):      # floor(w + f) = w + floor(f), w integer valued; floor is monotone
        whole, rest = _integer_part(sympy.cancel(x))
        return {"lower": [x - 1, *([whole] if _nonnegative_rational(rest) else []),
                          *(k for k in (1, 0) if _at_least_zero(x - k))], "upper": [x]}
    if isinstance(atom, sympy.ceiling):
        return {"lower": [x], "upper": [x + 1]}
    if isinstance(atom, sympy.Pow):     # y^e, 0 < e < 1: between 1 and y from y >= 1, at least 0
        y, e = atom.args
        rooted = e.is_Rational and 0 < e < 1
        return {"lower": [k for k in (1, 0) if rooted and _at_least_zero(y - k)],
                "upper": [y] if rooted and _at_least_zero(y - 1) else []}
    if isinstance(atom, sympy.Mod):
        p, q = atom.args
        if not (p.is_integer and q.is_integer and _at_least_zero(q - 1)):
            return {"lower": [], "upper": []}
        within = _at_least_zero(p) and _at_least_zero(q - p - 1)      # Mod(p, q) = p
        return {"lower": [p] if within else [0], "upper": [p] if within else [q - 1]}
    sign = 1 if isinstance(atom, sympy.Max) else -1        # Max or Min: exactly an argument proved to dominate
    dominant = [a for a in atom.args if all(_at_least_zero(sign * (a - b)) for b in atom.args if b != a)][:1]
    return {"lower": dominant or list(atom.args), "upper": dominant} if sign == 1 else \
        {"lower": dominant, "upper": dominant or list(atom.args)}


def _integer_part(x: sympy.Basic) -> tuple[sympy.Basic, sympy.Basic]:
    """``x`` (over integers >= 0) as w + f, w integer valued: the floor of each coefficient of the quotient of its
    numerator by its denominator (f: the remainder's fraction plus the coefficients' fractional parts)."""
    numerator, denominator = sympy.fraction(x)
    symbols = sorted(x.free_symbols, key=str)
    if not all(s.is_integer for s in symbols) or not numerator.is_polynomial(*symbols) \
            or not denominator.is_polynomial(*symbols):
        return sympy.Integer(0), x
    quotient, remainder = sympy.div(numerator, denominator, *symbols) if symbols else (x, sympy.Integer(0))
    terms = sympy.Poly(quotient, *symbols).terms() if symbols else [((), quotient)]
    whole = sum((sympy.floor(c) * sympy.Mul(*(s ** k for s, k in zip(symbols, powers))) for powers, c in terms),
                sympy.Integer(0))
    return whole, x - whole


def _nonnegative_rational(expression: sympy.Basic) -> bool:
    """A quotient of `_nonnegative` polynomials, the denominator at least 1 (or both negated)."""
    numerator, denominator = sympy.fraction(sympy.together(sympy.expand(expression)))
    return _nonnegative(numerator) and _nonnegative(denominator - 1) \
        or _nonnegative(-numerator) and _nonnegative(-denominator - 1)


def _nonnegative(expression: sympy.Basic) -> bool:
    """A polynomial in nonnegative integers with no negative coefficient."""
    expression = sympy.expand(expression)
    symbols = sorted(expression.free_symbols, key=str)
    if not symbols:
        return bool(expression >= 0)
    if not all(s.is_nonnegative for s in symbols) or not expression.is_polynomial(*symbols):
        return False
    return all(c >= 0 for c in sympy.Poly(expression, *symbols).coeffs())
