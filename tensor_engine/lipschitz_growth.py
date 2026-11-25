"""How a Lipschitz certificate's constants grow along rays in the scaling axes (`exponents`).

A ray gives each axis a rate r_a >= 0: every axis size is a power n^r_a of one parameter n (a single axis is the ray
{axis: 1}). A monomial's exponent on it is sum_a e_a r_a, and every constant is then a function of n alone, which is
all the proved claims read (`claims.GROWTH_ALGEBRA`, `RESIDUAL_PRODUCT`, `STACK_RECURRENCE` state functions of n, with
no reference to axes), so the combinators are the same on every ray.

A size factor in a `lipschitz.Bound` is a constant recording its monomial; weight-norm symbols grow as `weight_scales`
derives from the rules; premises are stated Theta(1). `growth` composes these by `claims.GROWTH_ALGEBRA` over a bound
fixed along the ray. Where the ray grows a stream's block count (A n^d, d = sum_a depth_a r_a > 0), the certificate is
a recurrence instead (`lipschitz.Stack`, built by `lipschitz.certify`), solved by `claims.STACK_RECURRENCE`, whose
product of the blocks' factors 1 + c is bounded or faster than every power by `claims.RESIDUAL_PRODUCT`, with the
per-block exponent e read on the same ray (width growing inside each block while the blocks multiply).
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from fractions import Fraction
from typing import Mapping

from .assumptions import Structure
from .claims import GROWTH_ALGEBRA, RESIDUAL_PRODUCT, STACK_RECURRENCE
from .errors import DerivationError
from .exponents import Scale, frac, mono_max, ray_label
from .lipschitz import FLOOR, LAYER, SPREAD, STREAM, UNIT, UNIT_BOUND, ZERO, Bound, Stack, postorder, product, total

ASSUMED = (
    "weight norms grow as `weight_scales` derives: i.i.d. centred (sub-)Gaussian init entries, a fixed number of steps "
    "with entries O(the derived step), no cancellation between the init and the trained part; the step part is exact "
    "for aligned and flat-spectrum steps and an upper bound for the other structures (sign, independent)",
    "along a ray growing the block count, every layer's weight norms are in the same Theta class",
    "dense inputs' magnitudes and the normalisers' floors are Theta(1)",
    "where `typical`, the head spreads are Theta(1): a stated premise, measured at one shape (`measured_spreads`), not "
    "derived from the rules; training can concentrate a head",
    "exponents ignore log factors (the measured spread grows like sqrt(log heads)); a product of blocks at total "
    "exponent 0 is bounded only if the blocks' factors carry none",
    "along a ray growing the block count the recurrence reads its per-block exponents as exact (two-sided, the "
    "weights' step part attained): a per-block c ~ log L / L has upper exponent -1 yet the blocks multiply to "
    "Theta(L), not Theta(1)",
    "a growth faster than every power reads every leaf's exponent as exact: a product takes it from one factor only "
    "through the others' lower exponents (`GROWTH_ALGEBRA`), so a factor's stated exponent, an upper one, is read as "
    "also a lower one",
    "constants whose growth is not derived (unit scaling's op constants, fixed tables) are reported open",
)


@dataclass(frozen=True)
class Growth:
    """How a bound grows along a ray (parameter n; the axes outside it at the certified shape): "power", at most like
    n^``exponent`` (an upper exponent, exact where every leaf's is; along a ray growing the block count the recurrence
    also needs the per-block exponents exact, `ASSUMED`); "faster" than every power (with the leaves growing exactly as
    stated); "open" (not derived); "infinite" (an unstated premise leaves it infinite at every shape), with ``why``; or
    "zero" at every shape."""
    kind: str
    exponent: Fraction = Fraction(0)
    why: str = ""

    def __str__(self) -> str:
        return f"n^{self.exponent}" if self.kind == "power" else f"{self.kind}: {self.why}"


def power(exponent) -> Growth:
    return Growth("power", Fraction(exponent))


# which non-power growth a combination takes first: a product with a not-derived factor is not derived (that factor
# may decay), a sum with a term faster than every power is too
_FIRST = {"product": ("infinite", "open", "faster"), "sum": ("infinite", "faster", "open"),
          "max": ("infinite", "faster", "open")}


def _combine(kind: str, gs: list[Growth]) -> Growth:
    """The growth of a sum / product / min / max of bounds with these growths (`claims.GROWTH_ALGEBRA`: powers by the
    exponent algebra; "faster" is taken by a sum or max from one such term whatever the others are, by a product
    from one such factor, the others' upper exponents read as also lower ones (`ASSUMED`), by a min only if all are)."""
    zero = [g for g in gs if g.kind == "zero"]
    if zero and (kind in ("product", "min") or len(zero) == len(gs)):
        return zero[0]
    gs = [g for g in gs if g.kind != "zero"]
    if kind == "min":
        held = [g for g in gs if g.kind != "infinite"]          # a bound that holds makes the min finite
        gs, order = (held, ("open",)) if held else (gs, ("infinite",))
    else:
        order = _FIRST[kind]
    for k in order:
        hit = sorted({g.why for g in gs if g.kind == k})
        if hit:
            return Growth(k, why="; ".join(hit))
    powers = [g.exponent for g in gs if g.kind == "power"]
    if powers:
        return power(GROWTH_ALGEBRA.formula(kind, powers))
    return Growth("faster", why="; ".join(sorted({g.why for g in gs})))


def _capped(bound: Bound, ray: Mapping[str, Fraction]) -> bool:
    """Whether ``bound`` is at most a constant along ``ray`` by its constants alone: constants of exponent <= 0 on it,
    combined by sums, products, maxima and exp, or a min with one such (a symbol's exponent leaves log factors open)."""
    out: dict[int, bool] = {}
    for node in postorder(bound):
        args = [out[id(a)] for a in node.args]
        out[id(node)] = (node.kind == "const" and not isinstance(node.scale, str) and node.scale.at(ray) <= 0
                         or node.kind == "min" and any(args)
                         or node.kind in ("sum", "product", "max", "exp") and all(args))
    return out[id(bound)]


def _exp_growth(g: Growth, capped: bool) -> Growth:
    """The growth of e^b from b's (`claims.GROWTH_ALGEBRA`'s exp clauses): bounded where b is at most a constant
    (``capped``) or of upper exponent below 0, faster than every power where b's exponent is above 0; at exponent 0
    open (a log factor would make e^b a power), else b's own kind."""
    if capped or g.kind == "zero":
        return power(0)
    if g.kind != "power":
        return g
    if g.exponent == 0:
        return Growth("open", why="e^(a bound of exponent 0 resting on weight or input norms, whose log factors the "
                                  "exponents leave open)")
    e = GROWTH_ALGEBRA.formula("exp", [g.exponent])
    return power(e) if e is not None else Growth("faster", why=f"e^(a bound growing like n^{g.exponent})")


def _growths(bound: Bound, ray: Mapping[str, Fraction], leaf) -> dict[int, Growth]:
    """Every node's growth along ``ray``; ``leaf(name)``: a symbol's."""
    out: dict[int, Growth] = {}
    for node in postorder(bound):
        if node.kind == "const":
            g = Growth("zero") if not node.value else Growth("open", why=node.scale) if isinstance(node.scale, str) \
                else power(node.scale.at(ray))
        elif node.kind == "symbol":
            g = leaf(node.name)
        elif node.kind == "unbounded":
            g = Growth("infinite", why="; ".join(sorted(node.reasons)))
        elif node.kind == "exp":
            g = _exp_growth(out[id(node.args[0])], _capped(node.args[0], ray))
        else:
            g = _combine(node.kind, [out[id(a)] for a in node.args])
        out[id(node)] = g
    return out


def growth(bound: Bound, ray: Mapping[str, Fraction], leaf) -> Growth:
    return _growths(bound, ray, leaf)[id(bound)]


# ----- the recurrence of a stream's blocks ----------------------------------------------------------------------------

class _NotDerived(Exception):
    """A stack whose blocks are not a recurrence of the form `_stack_growths` reads."""


def _is_zero(b: Bound) -> bool:
    return b.kind == "const" and b.value == 0


def _affine(bound: Bound) -> tuple[Bound, Bound]:
    """(a, b) with ``bound`` = a S + b in the symbolic stream input's magnitude S (``STREAM``)."""
    out: dict[int, tuple[Bound, Bound]] = {}
    for node in postorder(bound):
        parts = [out[id(a)] for a in node.args]
        linear = [i for i, (a, _) in enumerate(parts) if not _is_zero(a)]
        if node.kind == "symbol" and node.name == STREAM:
            part = (UNIT_BOUND, ZERO)
        elif not linear:
            part = (ZERO, node)
        elif node.kind == "sum":
            part = (total(*(a for a, _ in parts)), total(*(b for _, b in parts)))
        elif node.kind == "product" and len(linear) == 1:
            (i,) = linear
            others = [b for j, (_, b) in enumerate(parts) if j != i]
            part = (product(parts[i][0], *others), product(parts[i][1], *others))
        else:
            raise _NotDerived(f"its bounds are not affine in its stream input's magnitude (it enters a {node.kind}"
                              f"{' twice' if node.kind == 'product' else ''})")
        out[id(node)] = part
    return out[id(bound)]


def _part(bound: Bound, ray: Mapping[str, Fraction], leaf) -> tuple[float | None, Growth | None]:
    """(c, R) with ``bound`` = c + R along ``ray``: c its exact part constant along the ray (None: a Theta(1) part of
    undetermined constant, as a weight norm), R's growth (None: no other part)."""
    gs = _growths(bound, ray, leaf)
    out: dict[int, tuple] = {}
    for node in postorder(bound):
        parts, g = [out[id(a)] for a in node.args], gs[id(node)]
        cs, rests = [c for c, _ in parts], [r for _, r in parts]
        if node.kind == "const" and not isinstance(node.scale, str) and node.scale.at(ray) == 0:
            part = (node.value, None)
        elif node.kind == "sum":
            kept = [r for r in rests if r is not None]
            part = (None if None in cs else math.fsum(cs), _combine("sum", kept) if kept else None)
        elif node.kind == "product":
            whole = [gs[id(a)] for a in node.args]
            kept = [_combine("product", [r, *whole[:i], *whole[i + 1:]]) for i, r in enumerate(rests) if r is not None]
            part = (0.0 if 0.0 in cs else None if None in cs else math.prod(cs),
                    _combine("sum", kept) if kept else None)
        elif node.kind in ("min", "max") and all(r is None for r in rests):
            part = (None if None in cs else (min if node.kind == "min" else max)(cs), None)
        elif (g.kind == "power" and g.exponent == 0) or g.kind == "open":
            part = (None, None if g.kind == "power" else g)      # Theta(1), its constant undetermined
        else:
            part = (0.0, g)
        out[id(node)] = part
    return out[id(bound)]


def blocks_product(factor: Bound, stack: Stack, ray: Mapping[str, Fraction], leaf) -> Growth:
    """The growth of the product of the blocks' factors (each ``factor``, one block's): along a ray that does not grow
    the stack, the fold of `claims.GROWTH_ALGEBRA`'s product. Else, with factor = c + R (c its exact part constant, R
    the rest, >= 0, of exponent e on the ray, exact and uniform over blocks, read as `RESIDUAL_PRODUCT`'s one-sided
    bounds by `GROWTH_ALGEBRA`'s bridge) and d > 0 the block count's exponent on it
    (`claims.RESIDUAL_PRODUCT`): c > 1: faster (every block multiplies by more than c); c = 1: no R gives 1, R faster
    than every power or d + e > 0 gives faster, d + e < 0 gives bounded (power 0), d + e = 0 bounded only if sum R is
    (assumed); c < 1, 0 or undetermined: open."""
    d = stack.depth.at(ray)
    if d < 0:
        raise DerivationError(f"{stack.name}: a block count shrinking along the ray (exponent {d})")
    whole = growth(factor, ray, leaf)
    if not d or whole.kind in ("infinite", "open", "zero"):
        return _combine("product", [whole] * stack.blocks)
    c, rest = _part(factor, ray, leaf)
    if c is None:
        return Growth("open", why=f"{stack.name}: a block multiplies by a factor of undetermined Theta(1) constant, "
                                  "whose product over the blocks is polynomial only if it is at most 1")
    # c is a float sum of products of the rules' constants (an identity path's 1.0 exactly): within rounding of 1 it
    # is 1; the rules build no constant part that differs from 1 by less than 1e-12
    if c == 0:
        return Growth("open", why=f"{stack.name}: a block's factor has no part constant along the ray (no identity "
                                  "path through the block): its product over the blocks is not derived")
    if not math.isclose(c, 1.0, rel_tol=1e-12):
        return Growth("faster", why=f"{stack.name}: every block multiplies by more than {c:g}") if c > 1 else \
            Growth("open", why=f"{stack.name}: the blocks contract (factor {c:g} < 1): their decay is not derived")
    if rest is None or rest.kind == "zero":
        return power(0)
    if rest.kind != "power":
        return rest
    total_exponent = d + rest.exponent
    e = RESIDUAL_PRODUCT.formula(total_exponent)
    return power(e) if e is not None else Growth(
        "faster", why=f"{stack.name}: the blocks' factors 1 + c multiply to exp(Theta(sum c)), sum c ~ n^"
                      f"{total_exponent} along {ray_label(ray)}")


def _recurrence(stack: Stack) -> tuple[Bound, Bound, Bound, dict[str, Bound]]:
    """(a, b, the Lipschitz constant, the other sources' constants) of one block's x_(l+1) = a x_l + b, each constant
    free of x (`_stack_growths`); `_NotDerived` where the block is not such a recurrence."""
    if stack.entry.also or stack.exit.also or stack.entry.norm != stack.exit.norm:
        raise _NotDerived("its block's output is not in its stream input's norm and bounds")
    a, b = _affine(stack.exit.size)
    sources = dict(stack.exit.sources)
    lipschitz = sources.pop(LAYER, ZERO)
    for what, x in (("Lipschitz constant", lipschitz), *((f"constant in {k}", v) for k, v in sources.items())):
        if not _is_zero(_affine(x)[0]):
            raise _NotDerived(f"its {what} depends on its stream input's magnitude")
    return a, b, lipschitz, sources


def _stack_growths(stack: Stack, ray: Mapping[str, Fraction], leaf) -> dict[str, Growth]:
    """Growth along ``ray`` of the symbols standing for the stack's last layer. With x_l the magnitude (or a source's
    constant), x_(l+1) = a x_l + b (a, b: one block's, free of x, the same in every layer): x_L is
    (prod a) x_0 + sum_j b prod_(l>j) a (`claims.STACK_RECURRENCE`), for a >= 1 at most (prod a)(x_0 + L b) and at
    least max(prod a x_0, x_0 + L b, b prod_(l>0) a), the reading: for the product bounded, Theta(x_0 + L b); a block
    parameter's constant is the largest layer's, b prod_(l>j) a, at most (prod a) b and at least the first layer's."""
    try:
        a, b, lipschitz, sources = _recurrence(stack)
    except _NotDerived as e:
        return {s: Growth("open", why=f"{stack.name}: {e}; the solution of {STACK_RECURRENCE.name} does not apply")
                for s in stack.symbols.values()}
    d = stack.depth.at(ray)

    def g(x):
        return growth(x, ray, leaf)

    def vanishes(factor) -> bool:          # zero, or zero at the leaves' stated values (a zero-initialised weight)
        return _is_zero(factor) or g(factor).kind == "zero"

    def through(factor, start, per_block):
        if vanishes(factor):
            return g(per_block)                  # a block's output forgets its input
        if d:
            return _combine("product", [blocks_product(factor, stack, ray, leaf),
                                        _combine("sum", [g(start), _combine("product", [power(d), g(per_block)])])])
        gf = g(factor)
        return _combine("sum", [_combine("product", [gf] * stack.blocks + [g(start)]),
                                *(_combine("product", [gf] * j + [g(per_block)]) for j in range(stack.blocks))])

    def last(per_block):         # a block parameter: its largest layer's, through the blocks after it
        if vanishes(lipschitz):
            return g(per_block)
        if d:                        # the factors are at least 1: the first layer's
            return _combine("product", [blocks_product(lipschitz, stack, ray, leaf), g(per_block)])
        gl = g(lipschitz)
        return _combine("max", [_combine("product", [gl] * j + [g(per_block)]) for j in range(stack.blocks)])

    out = {stack.symbols["size"]: through(a, stack.entry.size, b)}
    for k, s in stack.symbols.items():
        if k != "size":
            out[s] = last(sources[k]) if k in stack.own else \
                through(lipschitz, stack.entry.sources.get(k, ZERO), sources.get(k, ZERO))
    return out


# ----- weight norms and the certificate's exponents ----------------------------------------------------------------

@dataclass(frozen=True)
class WeightScales:
    """Weight growths with the statements needed to read dropped parameters as zero."""

    scales: Mapping[str, Scale | str | None]
    assumed: tuple[str, ...]


def weight_scales(certificate, derivation, init: bool = True, steps: bool = True) -> WeightScales:
    """Each weight symbol's growth under the derived rules (a `solve.Derivation`; a str: why none is derived; None:
    zero, also for a parameter the derivation drops, `Derivation.dropped`): the larger
    of its ``init`` part, the effective init entry scale times a random block's gain in the use's norm
    (`param_geometry.use_norm`), and its ``steps`` part, a step's entry scale times fan-in for operator and row
    norms (attained by an aligned rank-one step; for a flat-spectrum step, Muon's or a dual's, the spectral norm's
    gain is fan_in - rank / 2, `rules.update_gains`), else 1; a step of any other structure is bounded by the aligned
    one, loose for it. Assumed: `ASSUMED`'s first entry."""
    from .param_geometry import use_norm
    from .rules import param_structure, update_gains, update_rank

    dropped = derivation.dropped
    missing = dropped - derivation.unstepped.keys()
    assert not missing, f"dropped parameters lack unstepped records: {sorted(missing)}"

    def scale(op):
        name = op.param.name
        result = derivation.params.get(name)
        if result is None:
            return None if name in dropped else f"{name}: no derived rule"
        if "parameter_map" in op.attrs:
            return f"{name}: used through a parameter map, whose norm's growth is not derived"
        norm = use_norm(op)
        if norm.kind is None:
            return f"{name}: {norm.reason}"
        fan_in, fan_out = norm.fan_in, norm.fan_out
        # a Gaussian block's operator norm is Theta(sqrt(rows) + sqrt(cols)) with high probability
        random = {"spectral": (fan_in - fan_out / 2).max(fan_in / 2), "rows": fan_in}.get(norm.kind, UNIT)
        if norm.kind == "spectral" and param_structure(op, derivation.assumptions) == Structure.FLAT:
            step = mono_max(update_gains(fan_in, fan_out, Structure.FLAT, rank=update_rank(op, derivation.assumptions)))
        else:
            step = fan_in if norm.kind in ("spectral", "rows") else UNIT
        parts = [s + gain for s, gain in ((result.sigma if init else None, random),
                                          (result.mu if steps else None, step)) if s is not None]
        return mono_max(parts) if parts else None
    assumed = tuple(dict.fromkeys(
        f"{op.param.name}: {s.name}: {s.statement}"
        for _, op, _ in certificate.weights.values() if op.param.name in dropped
        for s in derivation.unstepped[op.param.name]))
    return WeightScales({name: scale(op) for name, (_, op, _) in certificate.weights.items()}, assumed)


@dataclass(frozen=True)
class Exponents:
    """`exponents`' result: per loss input, {"size" or a source's `lipschitz.Certificate.label`: {ray name: `Growth`}},
    and what the growths rest on (``assumed``, with the premises stated Theta(1))."""
    outputs: Mapping[str, Mapping[str, Mapping[str, Growth]]]
    assumed: tuple[str, ...]


def exponents(certificate, weights: WeightScales, typical: bool = False,
              rays: Mapping[str, Mapping[str, Fraction | int]] | None = None) -> Exponents:
    """How each loss input's magnitude and its constant in each source (a block parameter's: its largest layer's) grow
    along each ray (default: each scaling axis alone, named by it, the others at the certified shape; ``rays``: name ->
    {axis: rate >= 0}, not all 0, e.g. {"both": {"width": 1, "depth": 1}}). ``weights``: each weight symbol's growth
    and its assumptions (`weight_scales`). A ray that moves a fixed axis (the positions) is open.
    The floors are stated Theta(1), the head spreads too if ``typical`` (else unstated: the worst case). Along a ray
    that grows a stream's block count it reads the recurrence (`Stack`) instead of the unrolled outputs."""
    rays = rays if rays is not None else {axis: {axis: 1} for axis in certificate.axes}
    out: dict[str, dict] = {name: {} for name in certificate.outputs}
    for ray_name, rates in rays.items():
        ray = {a: frac(r) for a, r in rates.items()}
        if any(r < 0 for r in ray.values()) or not any(ray.values()):
            raise ValueError(f"ray {ray_name}: rates must be non-negative and not all zero, got {dict(rates)}")
        if unknown := set(ray) - set(certificate.axes):
            raise ValueError(f"ray {ray_name}: not scaling axes of the certificate: {sorted(unknown)}")
        depth = any(s.depth.at(ray) for s in certificate.stacks.values())
        outputs = certificate.folded if depth and not certificate.unfolded else certificate.outputs
        moved = sorted(certificate.fixed & {a for a, r in ray.items() if r})
        for name, m in outputs.items():
            bounds = {"size": [m.size]}
            for k, b in m.sources.items():
                bounds.setdefault(certificate.label(k), []).append(b)
            if moved or (depth and certificate.unfolded):
                why = certificate.unfolded if depth and certificate.unfolded else \
                    f"the ray moves {', '.join(moved)}, fixed by the certificate's seq_len"
                grown = {label: Growth("open", why=why) for label in bounds}
            else:
                gs = _growths(Bound("sum", args=tuple(b for bs in bounds.values() for b in bs)), ray,
                              _leaves(certificate, ray, weights.scales, typical, depth))
                grown = {label: _combine("max", [gs[id(b)] for b in bs]) for label, bs in bounds.items()}
            for label, g in grown.items():
                out[name].setdefault(label, {})[ray_name] = g
    stated = [f"premise {s} is Theta(1): {text}" for s, text in certificate.premises.items()
              if s.startswith(FLOOR) or typical]
    return Exponents(out, ASSUMED + weights.assumed + tuple(stated))


def _leaves(certificate, ray: Mapping[str, Fraction], scales, typical: bool, depth: bool):
    """A symbol's growth along ``ray``: weights by ``scales``, premises and inputs Theta(1) (spreads only if
    ``typical``), a stack's by its recurrence (`_stack_growths`, on a ray growing its blocks)."""
    known: dict[str, Growth] = {}

    def leaf(name: str) -> Growth:
        if name in known:
            return known[name]
        if name in certificate.weights:
            if name not in scales:
                raise ValueError(f"no growth given for weight symbol {name}")
            spec = scales[name]
            return Growth("zero") if spec is None else Growth("open", why=spec) if isinstance(spec, str) else \
                power(spec.at(ray))
        if name.startswith(SPREAD):
            return power(0) if typical else Growth("infinite", why=f"premise {name} not stated")
        if name.startswith((FLOOR, "|")):
            return power(0)
        raise ValueError(f"no growth for symbol {name}")
    if depth:
        for stack in certificate.stacks.values():
            known.update(_stack_growths(stack, ray, leaf))
    return leaf
