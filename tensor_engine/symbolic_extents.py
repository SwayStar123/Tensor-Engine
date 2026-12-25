"""A baked scalar's exact expression over the runtime extents (`frontend._Builder.symbolic_constant`). The traced fx
graph runs once on fake tensors whose batch and position axes are `ShapeEnv` symbols: every shape-derived scalar is then
an expression of them, and `ShapeEnv` holds a guard ``expression == number`` wherever an op read one as a literal. A
scalar is one number at every extent when no extent falsifies ``expression == traced value`` (`shape_guards.
false_points`, exact) and the verified core proves it from extent 2 up (`shape_guards.always`). `ShapeEnv` and torch's
fake kernels are trusted, as fx and Dynamo are; floats are read as exact reals (`shape_guards.floating`'s
approximation)."""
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
NEGATIONS = {sympy.Eq: sympy.Ne, sympy.Ne: sympy.Eq, sympy.Lt: sympy.Ge, sympy.Ge: sympy.Lt, sympy.Le: sympy.Gt,
             sympy.Gt: sympy.Le}


class Unread(ValueError):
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
    raise Unread(name)


def _negated(guard: sympy.Basic) -> sympy.Basic:
    """``guard``'s negation without `Not` (the core's language has none)."""
    if type(guard) in NEGATIONS:
        return NEGATIONS[type(guard)](*guard.args)
    if isinstance(guard, (sympy.And, sympy.Or)):
        return (sympy.Or if isinstance(guard, sympy.And) else sympy.And)(*map(_negated, guard.args))
    raise Unread(type(guard).__name__)


@dataclass
class Run:
    """One symbolic run of a build's graph."""
    env: ShapeEnv
    values: dict = field(default_factory=dict)      # fx node name -> its fake value, up to where the run stopped
    traced: dict = field(default_factory=dict)      # extent symbol -> its traced value
    axes: dict = field(default_factory=dict)        # extent symbol -> (input name, axis)
    roles: dict = field(default_factory=dict)       # extent symbol -> "batch" | "pos"
    stopped: str = ""                               # the node the run stopped at, and torch's reason

    def moves(self, symbol: sympy.Symbol) -> list[frozenset]:
        """`shape_guards.false_points`' moves: ``symbol``'s role's extents together, then it alone."""
        return list(dict.fromkeys([frozenset(s for s in self.roles if self.roles[s] == self.roles[symbol]),
                                   frozenset([symbol])]))

    def where(self, point: Mapping) -> str:
        return ", ".join(f"{self.axes[s][0]}'s axis {self.axes[s][1]} = {v}" for s, v in point.items()
                         if v != self.traced[s])

    def literal_reads(self) -> list[tuple[str, list[dict]]]:
        """The run's guards ``expression == number`` over the extents (an op took a scalar computed from an extent as a
        literal, or matched a size to a fixed one), each read as ``expression == its traced value`` (exact, where the
        number is a float's) and named by its inputs' axes, with the extents at or above the traced ones where it is
        false (`shape_guards.false_points`); `Unread` for one outside the guard language."""
        names = {s: sympy.Symbol(f"{name}_{j}") for s, (name, j) in self.axes.items()}
        found = []
        for guard in dict.fromkeys(self.env.simplify(g.expr) for g in self.env.guards):
            if not isinstance(guard, sympy.Eq) or not any(a.is_Number for a in guard.args) \
                    or not guard.free_symbols or not guard.free_symbols <= self.traced.keys():
                continue
            formula = converted(next(a for a in guard.args if not a.is_Number))
            claim = sympy.Eq(formula, formula.subs(self.traced))
            points = [] if claim is sympy.true else shape_guards.false_points(claim, self.traced, self.moves)
            found.append((str(guard.xreplace(names)), [p for p in points
                                                       if all(p[s] >= n for s, n in self.traced.items())]))
        return found

    def refutation(self, name: str) -> str | None:
        """Why fx node ``name``'s scalar value is not proved one number at every extent (None: it is): the run stopped
        before it, it reads another size, an extent where its expression takes another value, or no proof."""
        if name not in self.values:
            return f"is not reached by the graph's run on symbolic extents ({self.stopped})"
        return next(filter(None, map(self.varies, _scalars(self.values[name]))), None)

    def varies(self, scalar) -> str | None:
        expression = self.env.simplify(scalar.node.expr)
        if not expression.free_symbols:
            return None
        if not expression.free_symbols <= self.traced.keys():
            return f"is {expression}, which reads a size that is no batch or position extent"
        try:
            formula = converted(expression)
            traced = formula.subs(self.traced)
            claim = sympy.Eq(formula, traced) if traced not in (sympy.true, sympy.false) else \
                formula if traced is sympy.true else _negated(formula)
            if claim is sympy.true:
                return None
            for point in shape_guards.false_points(claim, self.traced, self.moves):
                if (value := _evaluated(formula, point)) is not None:
                    return f"is {_shown(traced)} as traced, {_shown(value)} at {self.where(point)}"
            proved = shape_guards.always(claim)
        except (Unread, shape_guards.Unsolved) as error:
            return f"is {expression}, which the engine cannot solve over the runtime extents ({error})"
        return None if proved else f"is {expression}, which is not proved to be {_shown(traced)} at every extent"


def _scalars(value) -> list:
    """The symbolic scalars of a node's fake value, through tuples, lists and slices."""
    if isinstance(value, SCALARS):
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


def run(gm: fx.GraphModule, record: Mapping, dynamic: Mapping[str, Mapping[int, str]],
        named: Callable[[str], str]) -> Run:
    """Run ``gm`` on fake tensors shaped as ``record``'s inputs, each axis of ``dynamic[input]`` (axis -> role) with at
    least 2 entries its own symbol (Dynamo's own specialisation of 0 and 1), ``named(input)`` its name in `Run.axes`.
    Under torch's Python dispatcher: C++ composite kernels specialise every extent. Stops at the first node that does
    not run (`Run.stopped`)."""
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
                    axes = dynamic.get(n.name, {})
                    context = StatelessSymbolicContext(dynamic_sizes=[
                        DimDynamic.DYNAMIC if j in axes and size >= shape_guards.LOWEST else DimDynamic.STATIC
                        for j, size in enumerate(value.shape)])
                    fake = mode.from_tensor(value, symbolic_context=context, source=ConstantSource(n.name))
                    for j, size in enumerate(fake.shape):
                        if isinstance(size, torch.SymInt) and size.node.expr.is_Symbol:
                            symbol = size.node.expr
                            out.traced[symbol], out.roles[symbol] = value.shape[j], axes[j]
                            out.axes[symbol] = (named(n.name), j)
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
