"""The traced fx graph run on symbolic batch and position extents (`frontend._Builder.symbolic_scalars`): on fake
tensors whose batch and position axes are `ShapeEnv` symbols, every shape-derived scalar is an expression of them, and
`ShapeEnv` holds a guard wherever a kernel branched on one or read it as a literal (``expression == number``; from then
on torch computes with the number). The run's values hold wherever its guards do, so the guards are solved as Dynamo's
are (`frontend._Builder.solve_guards`), read as torch stored them: never simplified by what a guard pinned. A scalar is
one number at every certified extent when no extent falsifies ``guards => expression == traced value``
(`shape_guards.false_points`, exact) and the verified core proves it from extent 2 up (`shape_guards.always`).
`ShapeEnv` and torch's fake kernels are trusted, as fx and Dynamo are; floats are read as exact reals
(`frontend.FLOAT_GUARDS`)."""
from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass, field

import sympy
import torch
import torch.fx as fx
from torch._dispatch.python import enable_python_dispatcher
from torch._dynamo.source import ConstantSource
from torch._subclasses.fake_tensor import FakeTensorMode
from torch.fx.experimental.symbolic_shapes import DimDynamic, ShapeEnv, StatelessSymbolicContext

from . import shape_guards

SCALARS = (torch.SymInt, torch.SymFloat, torch.SymBool)
FOLDED = {"Add": sympy.Add, "Mul": sympy.Mul, "Max": sympy.Max, "Min": sympy.Min, "And": sympy.And, "Or": sympy.Or}
QUOTIENTS = {"FloorDiv": lambda a, b: sympy.floor(a / b), "CleanDiv": lambda a, b: sympy.floor(a / b),
             "IntTrueDiv": lambda a, b: a / b, "FloatTrueDiv": lambda a, b: a / b, "Mod": shape_guards.mod,
             "PythonMod": shape_guards.mod}
ROUNDED = {"FloorToInt": sympy.floor, "floor": sympy.floor, "CeilToInt": sympy.ceiling, "ceiling": sympy.ceiling,
           "ToFloat": lambda a: a, "OpaqueUnaryFn_identity": lambda a: a}
FLOATING = ("IntTrueDiv", "FloatTrueDiv", "FloatPow", "ToFloat")     # their value is a Python float
NEGATIONS = {sympy.Eq: sympy.Ne, sympy.Ne: sympy.Eq, sympy.Lt: sympy.Ge, sympy.Ge: sympy.Lt, sympy.Le: sympy.Gt,
             sympy.Gt: sympy.Le}


class Unread(shape_guards.Unsolved):
    """A `ShapeEnv` expression outside the guard language (`shape_guards`)."""


def converted(e: sympy.Basic) -> sympy.Basic:
    """`ShapeEnv` expression ``e`` in `shape_guards`' sympy forms, a float as its exact binary value."""
    name = type(e).__name__
    if e.is_Symbol or e in (sympy.true, sympy.false):
        return e
    if e.is_Number:
        return sympy.Rational(float(e)) if e.is_Float else e
    args = [converted(a) for a in e.args]
    if name in FOLDED:
        return FOLDED[name](*args)
    if name in QUOTIENTS or name in ROUNDED:
        return {**QUOTIENTS, **ROUNDED}[name](*args)
    if name in ("Pow", "PowByNatural", "FloatPow") and args[1].is_Integer and args[1] >= 0:
        return args[0] ** args[1]
    if name == "Not":
        return _negated(args[0])
    if isinstance(e, sympy.core.relational.Relational):
        return type(e)(*args)
    raise Unread(f"{e}: {name} is outside the guard language")


def floating(e: sympy.Basic) -> bool:
    """Whether Python evaluates `ShapeEnv` expression ``e`` in floating point."""
    return any(node.is_Float or type(node).__name__ in FLOATING for node in sympy.preorder_traversal(e))


def _negated(guard: sympy.Basic) -> sympy.Basic:
    """``guard``'s negation without `Not` (the core's language has none)."""
    if guard in (sympy.true, sympy.false):
        return sympy.true if guard is sympy.false else sympy.false
    if type(guard) in NEGATIONS:
        return NEGATIONS[type(guard)](*guard.args)
    if isinstance(guard, (sympy.And, sympy.Or)):
        return (sympy.Or if isinstance(guard, sympy.And) else sympy.And)(*map(_negated, guard.args))
    raise Unread(f"{guard}: no negation of {type(guard).__name__} in the guard language")


@dataclass
class Run:
    """One symbolic run of a build's graph."""
    env: ShapeEnv
    values: dict = field(default_factory=dict)      # fx node name -> its fake value, up to where the run stopped
    names: dict = field(default_factory=dict)       # `ShapeEnv` extent symbol -> the solver's (`frontend._extent_symbols`)
    traced: dict = field(default_factory=dict)      # the solver's symbol -> its traced value
    stopped: str = ""                               # the node the run stopped at, and torch's reason

    def guards(self) -> tuple[dict[str, sympy.Basic], set[str]]:
        """The guards the run's values hold under, as torch stored them (no later guard's pin substituted), over the
        solver's symbols by torch's text, and those read in floating point: each extent's ``2 <= size`` (`ShapeEnv`
        specialises 0 and 1) and the run's own, less those the core proves from extent 2 up. `Unread` for one outside
        the guard language."""
        found = {f"{shape_guards.LOWEST} <= {s}": shape_guards.LOWEST <= s for s in dict.fromkeys(self.names.values())}
        floats = set()
        for raw in dict.fromkeys(g.expr.xreplace(self.names) for g in self.env.guards):
            guard = converted(raw)
            if guard.free_symbols and guard not in found.values() and not shape_guards.always(guard):
                found[str(raw)] = guard
                floats.update({str(raw)} if floating(raw) else ())
        return found, floats

    def differs(self, again: Run) -> str | None:
        """Why ``again``, the graph's run at other extents, is not this run there (None: it is): it stops elsewhere, a
        node's scalars are other expressions of the extents (other numbers, where torch specialised them), or it reads
        other literals off the extents (the guards ``expression == number``: tensor data no run shows)."""
        if self.stopped != again.stopped:
            return f"the run stops elsewhere ({again.stopped or 'nowhere'}; as traced: {self.stopped or 'nowhere'})"
        for name, value in self.values.items():
            mine, other = ([run.expression(s) for s in _scalars(v)] for run, v in ((self, value), (again, again.values[name])))
            if mine != other:
                return f"{name} is {other} there, {mine} as traced"
        mine, other = ({str(raw) for raw in (g.expr.xreplace(run.names) for g in run.env.guards)
                        if isinstance(raw, sympy.Eq) and any(a.is_Number for a in raw.args)} for run in (self, again))
        if mine != other:
            return f"the run reads {sorted(other - mine)} off the extents there, {sorted(mine - other)} as traced"
        return None

    def expression(self, scalar) -> sympy.Basic:
        """Fake scalar ``scalar`` as torch computed it (no later guard's pin substituted), over the solver's symbols."""
        return scalar.node._expr.xreplace(self.names) if isinstance(scalar, SCALARS) else sympy.sympify(scalar)

    def refutation(self, name: str, certified: sympy.Basic, moves: Callable, where: Callable) -> str | None:
        """Why fx node ``name``'s scalar value is not proved one number at every extent of ``certified`` (a formula
        that holds only where the run's values do) (None: it is): the run stopped before it, an extent where its
        expression takes another value (named by ``where``), or no proof. ``moves``: `shape_guards.false_points`'."""
        if name not in self.values:
            return f"is not reached by the graph's run on symbolic extents ({self.stopped})"
        for scalar in _scalars(self.values[name]):
            expression = self.expression(scalar)
            if not expression.free_symbols:     # the number the run's guards fix it to
                continue
            try:
                formula = converted(expression)
                traced = formula.subs(self.traced)
                claim = sympy.Eq(formula, traced) if traced not in (sympy.true, sympy.false) else \
                    formula if traced is sympy.true else _negated(formula)
                within = sympy.Or(_negated(certified), claim)
                for point in shape_guards.false_points(within, self.traced, moves):
                    if (value := _evaluated(formula, point)) is not None:
                        return f"is {_shown(traced)} as traced, {_shown(value)} at {where(point)}"
                proved = claim is sympy.true or shape_guards.always(claim) or shape_guards.always(within)
            except shape_guards.Unsolved as error:
                return f"is {expression}, which the engine cannot solve over the runtime extents ({error})"
            if not proved:
                return f"is {expression}, which is not proved to be {_shown(traced)} at every extent"
        return None


    def floats(self, name: str) -> list[str]:
        """Fx node ``name``'s scalars over the extents that Python evaluates in floating point, as text."""
        return sorted(str(s.node._expr.xreplace(self.names)) for s in _scalars(self.values[name])
                      if isinstance(s, SCALARS) and s.node._expr.free_symbols and floating(s.node._expr))


def _scalars(value) -> list:
    """The scalars of a node's fake value, through tuples, lists and slices."""
    if isinstance(value, (*SCALARS, bool, int, float)):
        return [value]
    if isinstance(value, slice):
        value = (value.start, value.stop, value.step)
    return [s for v in value for s in _scalars(v)] if isinstance(value, (tuple, list)) else []


def _evaluated(formula: sympy.Basic, point: Mapping) -> sympy.Basic | None:
    """``formula`` at ``point``; None where Python raises evaluating it (a zero divisor: the model raises there)."""
    try:
        value = formula.subs(point)
    except (ZeroDivisionError, TypeError, ValueError):
        return None
    return value if value.is_number and value.is_finite or value in (sympy.true, sympy.false) else None


def _shown(value: sympy.Basic) -> str:
    return str(value) if value.is_Integer or value in (sympy.true, sympy.false) else repr(float(value))


def run(gm: fx.GraphModule, record: Mapping, symbols: Mapping[tuple[str, int], sympy.Symbol]) -> Run:
    """Run ``gm`` on fake tensors shaped as ``record``'s inputs, each axis (input, axis) of ``symbols`` a `ShapeEnv`
    symbol (several axes of one solver symbol stay several here: torch guards where it needs them equal). Under torch's
    Python dispatcher: C++ composite kernels specialise every extent. Stops at the first node that does not run
    (`Run.stopped`)."""
    out = Run(ShapeEnv(duck_shape=False))
    mode = FakeTensorMode(shape_env=out.env, allow_non_fake_inputs=True)
    interpreter = fx.Interpreter(gm, garbage_collect_values=False)
    with mode, enable_python_dispatcher(), torch.no_grad():
        for n in gm.graph.nodes:
            if n.op == "output":
                break
            if n.op == "placeholder":
                value = record[n.name]
                if isinstance(value, torch.Tensor):
                    context = StatelessSymbolicContext(dynamic_sizes=[
                        DimDynamic.DYNAMIC if (n.name, j) in symbols else DimDynamic.STATIC
                        for j in range(value.dim())])
                    fake = mode.from_tensor(value, symbolic_context=context, source=ConstantSource(n.name))
                    for j, size in enumerate(fake.shape):
                        if (n.name, j) in symbols:
                            out.names[size.node._expr] = symbols[n.name, j]
                            out.traced[symbols[n.name, j]] = value.shape[j]
                    value = fake
            else:
                args, kwargs = interpreter.fetch_args_kwargs_from_env(n)
                try:
                    value = getattr(interpreter, n.op)(n.target, args, kwargs)
                except Exception as error:     # noqa: BLE001 - torch's reason, named
                    out.stopped = f"{n.name}: {type(error).__name__}: {str(error).splitlines()[0] if str(error) else ''}"
                    break
            interpreter.env[n] = out.values[n.name] = value
    return out
