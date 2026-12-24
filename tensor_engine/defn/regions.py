"""One scalar DAG, its differential, and the laws on which the chart exponents are read."""
from __future__ import annotations

import math
import sys
from fractions import Fraction
from functools import lru_cache
from types import SimpleNamespace

from .. import core, gauss_quad, rulelang as r
from ..activations import ACTIVATIONS, resolve
from ..assumptions import CHART_LAW, per_op
from ..steps import STEPS
from ..errors import DerivationError
from ..scalar_function import Function
from ..executors import capture
from ..primitives.base import _upstream
from . import term
from .canonical import number
from .correspondence import _local
from .program import require
from .scalar import _KERNELS as _REGISTERED


_ARITY = {
    **dict.fromkeys((*_REGISTERED, *STEPS, "identity", "sq", "sqrt", "sqrt0", "rsqrt", "neg", "reciprocal", "cos",
                    "abs", "exp", "log", "sin", "clamp", "slope", "zeros_like", "ones_like", "isfinite"), 1),
    **dict.fromkeys(("add", "sub", "mul", "div", "pow", "max", "min", "winner", "equal", "share"), 2),
    "where": 3,
}


# Correspondence descends through a term, fields and argument tuples with generator frames.
MAX_DEPTH = 64


def validate_inputs(out):
    """Check scalar ports before any proposal or reader can unpack them."""
    depth, literal_bits = {}, {}
    for n in term.walk(out, auxiliary=True):
        if isinstance(n, (term.Input, term.Const, term.Co)):
            require(type(n) in (term.Input, term.Const, term.Co), n, "a scalar constructor with unmodified execution")
        if isinstance(n, term.Input):
            require(type(n.index) is int and n.index >= 0, n, "a natural input port index")
        if (q := number(n)) is not None:
            # The proposal prints exact rationals; scalar readers convert them to binary64.
            literal_bits[n] = max(q.numerator.bit_length(), q.denominator.bit_length())
        if isinstance(n, term.Co):
            require(type(n.fn) is str and bool(n.fn), n, "a canonical scalar function name")
            if n.fn in ("mul", "div", "neg", "reciprocal"):
                literal_bits[n] = sum(literal_bits.get(a, 0) for a in n.args)
            key = n.fn.partition("@")[0]
            if key in _REGISTERED and "@" in n.fn:
                try:
                    ACTIVATIONS[n.fn]
                except (KeyError, ValueError):
                    require(False, n, "a registered scalar family member")
            if key in _ARITY:
                require(len(n.args) == _ARITY[key], n, "the scalar constructor's arity")
        depth[n] = max((depth[a] + 1 for a in term.children(n, auxiliary=True)), default=0)
        require(literal_bits.get(n, 0) <= 1023, n, "a scalar literal within the execution budget")
    if depth[out] > MAX_DEPTH:
        require(_extraction_depth(out) <= MAX_DEPTH, out, "shallower definition nesting for recursive extraction")
    return depth[out]


def _extraction_depth(out):
    """The row certificate consumes shifts iteratively. Only retained logits recurse into rule extraction."""
    from .bounds import ratio
    known, pending = {}, [(out, None)]
    while pending:
        node, args = pending.pop()
        if node in known:
            continue
        if args is None:
            row = ratio(node)
            args = (row.logits,) if row else term.children(node, auxiliary=True)
            pending.append((node, args))
            pending.extend((a, None) for a in args)
        else:
            known[node] = max((known[a] + 1 for a in args), default=0)
    return known[out]


def _reflection(n, ports):
    """Check one step on an already isometric port against the negation in Chart.reflection."""
    if not core.available() or n.attr is not None or not n.fn.isidentifier():
        return False
    args = [a for a in n.args if number(a) is None]
    if len(args) != 1 or args[0] not in ports:
        return False
    return _negates(n.fn, tuple(number(a) for a in n.args), capture())


@lru_cache(maxsize=256)
def _negates(fn, literals, executors):
    from .reads import valued
    x = term.Input((), 0)
    port = SimpleNamespace(dims=())
    op = SimpleNamespace(inputs=(port,), output=port)

    def wire(out):
        return valued(op, term.Defn(out), "")[0]

    candidate = term.co(fn, *(x if q is None else term.Const((), q) for q in literals))
    return core.equivalent(wire(candidate), wire(term.co("neg", x)))


def registry_paths(out):
    """Pure registered chains; Chart.reflection preserves both magnitudes at a negated port."""
    ports, paths = set(), set()
    for n in term.walk(out):
        if isinstance(n, term.Input):
            ports.add(n)
        elif isinstance(n, term.Co) and n.attr is None:
            if _reflection(n, ports):
                ports.add(n)
            elif len(n.args) == 1 and n.fn.partition("@")[0] in ACTIVATIONS:
                a, = n.args
                if a in ports or core.available() and a in paths and not ACTIVATIONS[n.fn].flat:
                    paths.add(n)
    return ports, paths


def cuts(out):
    """The unique tensor frontier of each Co, stopping at a mixed node. None denotes a closed scalar."""
    source, boundaries = {}, set()
    for x in term.walk(out):
        if number(x) is not None:
            source[x] = None
        elif isinstance(x, term.Co) and x.attr is None and x.fn not in STEPS:
            leaves = {source[a] for a in x.args if source[a] is not None}
            # A registry-only partial is an instruction boundary, not a
            # chart slope. Closed nodes still need exact quadrature programs.
            if (leaves and x.fn.partition("@")[0] in ACTIVATIONS and
                    (leaves & boundaries or core.chart_leaf(x.fn) != "slope")):
                boundaries.add(x)
            source[x] = x if x in boundaries or len(leaves) > 1 else next(iter(leaves), None)
        else:
            source[x] = x
    # Propagate maximal-region owners backwards. A fanout crossing region boundaries is
    # a shared producer, not two copies; diamonds inside a single region remain fused.
    owners, shared = {}, set()
    for x in reversed(term.walk(out)):
        owner = x if x in shared else owners.get(x, x)
        for a in term.children(x):
            if isinstance(a, term.Co) and source[a] is not a:
                root = a if source[x] is x else owner
                if owners.setdefault(a, root) is not root:
                    require(source[a] is not None, a, "a shared closed scalar binding across regions")
                    shared.add(a)
    if shared:
        for x in term.walk(out):
            if source[x] is not None and source[x] is not x:
                bases = {a if a in shared else source[a] for a in x.args if source[a] is not None}
                source[x] = next(iter(bases)) if len(bases) == 1 else x
    return source, boundaries


def builder(out, base):
    """Execute the user's subgraph, not reassociated products from the proposal."""
    port = term.Input(base.labels, 0)
    leaves = {(base.index, base.labels, base.one_hot): port} if isinstance(base, term.Input) else {}
    local = _local(out, {base: port}, leaves)
    require(local is not None and not getattr(base, "one_hot", False) and
            all(isinstance(n, (term.Co, term.Input)) or number(n) is not None for n in term.walk(local)),
            out, "a scalar expression on one dense tensor and fixed literals")

    def build(g, name, factor, x):
        from ..primitives import pointwise
        return pointwise.build(g, x, name, local)
    return build


def _copy_path(source):
    """Stop at a copy, a join without a joint support law or a nonlinear interior."""
    from ..primitives import of
    from ..primitives.base import ANY
    from . import scalar
    known = scalar.copy_paths()
    for op in _upstream(source, known):
        blocked = len(op.inputs) > 1 or any(
            t.producer is not None and (known[t.producer] or not of(t.producer).affine(t.producer))
            for t in op.inputs)
        rule = of(op)
        # Reduction cardinality alone never establishes the output support.
        if not blocked and not rule.affine(op):
            definition = rule.defn(op)
            blocked = definition is None or any(isinstance(n, term.Red) for n in term.walk(definition.out))
        copies = [frozenset()] * len(op.inputs)
        known[op] = (blocked or bool(rule.copy_flow(op, copies, shared=False))
                     or any(ANY in k for k in rule.invariance(op, frozenset(), copies)))
    return source.producer is not None and known[source.producer]


def onset(primitive, op, values, pz):
    """A local moment cannot certify a uniform start or support at a later flat piece."""
    from ..primitives.base import _unary
    from . import scalar
    out = _unary(primitive, op, required=True)
    value = primitive._standard_forward_value(op, values, pz)
    x, = values
    source, = op.inputs
    paths = scalar.uniform_paths()
    if x is None:
        supported = op.output in paths and not paths.get(source, source.producer is not None) and not _copy_path(source)
    else:
        # Affinity alone does not certify the cancellation of a nonzero uniform image.
        supported = not unit_only(out) and value is not None and (
            (primitive.affine(op) and (x.zero or not value.zero)) or all(primitive.backward_zero(op, [x.zero], pz)[0]))
    require(supported, out, "a uniform-input onset certificate for the value and derivative")
    paths[op.output] = True
    scalar.chart_paths()[op.output] = True
    if unit_only(out):
        scalar.precision_paths()[op.output] = True
    return value


def transfer(x):
    from .rules import Transfer
    mode = r.Str("chart_mode")
    bounded = r.StrIn(mode, ("bounded", "unit"))
    regime = r.If(bounded, r.Regime(x.value.index, "input (no growing scalar chart certificate)"), r.NOTHING)
    pin = r.If(r.StrIn(mode, ("unit", "growing")), r.Require(r.Sub(r.ONE_, x.value),
               "{name}: missing shrinking value or slope chart; need a nonshrinking input"), r.NOTHING)
    bound = r.If(bounded, r.Require(x.change, "{name}: missing growing derivative chart; need O(1) changes"),
                 r.NOTHING)

    def apply(factor, arg, degree):
        d = r.Str(degree)
        outer = r.Str(degree + "_outer")
        power = r.If(r.str_eq(d, "flat"), r.ONE_, r.Times(arg, d))
        # Where the slopes increase across zero, the exact profile is the maximum of the two lines.
        extra = r.If(r.str_eq(outer, "same"), r.NOTHING, r.Times(arg, outer))
        return r.present("CHART_TRANSFER", factor=factor, profile=r.Cat(power, extra))

    value = apply(r.ONE_, x.value, "chart_value")
    change = apply(x.change, r.Cat(x.value, x.change), "chart_slope")
    return Transfer(r.Do(regime, r.Do(pin, value)), r.Do(bound, change),
                    lambda g: x.pull(apply(g, x.value, "chart_slope")), (CHART_LAW,), stated=_stated, onset=onset,
                    dilation_law="an exact dilation law across a scale-invariant reader")


def _stated(self, op, assumptions=None):
    x, = op.inputs
    out, name = self.defn(op).out, op.output.name
    result, tangent, side = certificates(out, x)
    _input_law(out, x)
    evidence = _support(out, result, tangent, side, name)
    return self._standard_stated(op, assumptions) + _premises(out, x, name) + (evidence,)


@lru_cache(maxsize=512)
def _support(out, result, tangent, side, name):
    details = ["unit: Gaussian" if side is None else f"unit: atom at {side:+d}"]
    if unit_only(out):
        details.append("only unit inputs; in every execution precision the input, output and pullback "
                       "retain their scale without relying on the shift, including at downstream uses")
    for scale, regime in ((-1, "shrinking"), (1, "growing")):
        if unit_only(out) or result.mode not in ("free", "bounded" if scale < 0 else "growing"):
            continue
        for what, node in (("value", out), ("slope", tangent)):
            witness = core.chart(node, scale)
            require(witness is not None, out, "the chart's weighted support witness")
            signs = ("+" if witness.positive else "") + ("−" if witness.negative else "")
            details.append(f"{regime} {what}: moment {2*witness.growth}, signs {signs}")
    return per_op("scalar support", name,
                  "The structural path guard does not establish support. At each onset sweep, assume that "
                  "unless resolved uniformly, input variation and pullbacks survive "
                  "copies, joins and nonlinearities; affine offsets do not oppose the input mean. "
                  "Changes and gradients use the slope law. Scalar actions are real-valued; rounding in vector "
                  "and remainder lanes preserves support and the comparisons used, not necessarily bitwise equality. "
                  + "; ".join(details))


def _premises(out, x, name):
    from ..assumptions import bounded_data
    from ..primitives.act import BOUNDED_RANGE, SUBGAUSSIAN_LAW, regime_premise
    from ..primitives.base import bounded, data_premises, entry_tail, subgaussian
    keys = _range_obligations(out)
    if not keys:
        return ()
    tail = entry_tail(x)
    regime = BOUNDED_RANGE if bounded(tail) else SUBGAUSSIAN_LAW
    for key in keys:
        require(bounded(tail) or _REGISTERED[key].subgaussian_claims and subgaussian(tail),
                out, f"a bounded range or sub-Gaussian input law for {key}")
    return (*[regime_premise(regime, name, key) for key in keys], *map(bounded_data, data_premises(x)))


def action(out):
    """Only dense same-place reads, fixed literals and the original scalar functions."""
    if not isinstance(out, term.Co) or not core.available():
        return None, None
    torch_ops = sys.modules.get("tensor_engine.torch_ops")
    for n in term.walk(out):
        if isinstance(n, term.Input):
            if n.labels != out.labels:
                return None, None
        elif isinstance(n, term.Co):
            if (leaf := _REGISTERED.get(n.fn)) is not None and not _original(n.fn, leaf, torch_ops):
                return None, None
        elif number(n) is None:
            return None, None
    return core.chart_action(out)


def _original(key, leaf, torch_ops):
    return ACTIVATIONS.get(key) is leaf and (
        torch_ops is None or torch_ops.ACTIVATIONS.get(key) is resolve(leaf.torch))


def _input_law(out, x):
    """A signed unit atom is not evidence against cancellation of a producer's mean."""
    from ..primitives.base import POSITIVE, centred_write, conditional_mean, entry_floor
    require(entry_floor(x) != POSITIVE and (centred_write(x) is not None or conditional_mean(x) is None),
            out, "a cancellation law for a positive floor or a derived input mean")


def below_budget(node):
    q = number(node)
    return q is not None and 0 < abs(q) < Fraction(1, 2**14)


def additive_paths(nodes, *, sources=None, certify=False):
    """Propagate literal precision requirements through signed sums in topological order."""
    from .bounds import fixed_scalar
    shifts = set()
    for n in nodes:
        if below_budget(n) and (certify or not fixed_scalar(n.value)):
            shifts.add(n)
        elif any(a in shifts for a in n.operands):
            original = sources.get(n, n) if sources is not None else n
            if isinstance(original, term.Co) and original.fn in ("add", "sub", "neg"):
                shifts.add(n)
            elif certify:
                require(False, n, "an additive path within the common precision budget")
    return shifts


@lru_cache(maxsize=512)
def unit_only(out):
    """Consumer restriction, not a replacement for the core's asymptotic witnesses."""
    return any(map(below_budget, term.walk(out)))


def profile(out, x):
    result, _, _ = certificates(out, x)
    _input_law(out, x)
    return result


def certificates(out, x):
    from .correspondence import labelled
    require(all(map(labelled, term.walk(out))), out, "the labelled operand axes at each scalar instruction")
    torch_ops = sys.modules.get("tensor_engine.torch_ops")
    from ..param_geometry import is_lookup_input
    from ..primitives.base import NONNEGATIVE, NONPOSITIVE, POSITIVE, entry_floor, entry_ceiling
    require(core.available(), out, core.UNAVAILABLE.name + ": cannot certify a scalar region")
    require(not is_lookup_input(x), out, "a dense input law rather than lookup ids")
    positive = entry_floor(x) in (POSITIVE, NONNEGATIVE)
    negative = entry_ceiling(x) == NONPOSITIVE
    result, tangent, keys = _programs(out, positive, negative)
    for key in keys:
        leaf = _REGISTERED[key]
        require(_original(key, leaf, torch_ops), out, f"a chart certificate for the replacement of {key}")
        require(not leaf.program_excess, out, "an exact quadrature program for every leaf")
    _profile(out, result, tangent, positive, negative, capture())
    _premises(out, x, x.name)
    return result, tangent, 1 if positive else -1 if negative else None


@lru_cache(maxsize=512)
def _range_obligations(out):
    """Only port isometries transport the input tail without another range law."""
    ports, obligations = set(), set()
    for n in term.walk(out):
        if isinstance(n, term.Input):
            ports.add(n)
        if isinstance(n, term.Co):
            leaf = _REGISTERED.get(n.fn)
            if leaf is not None and leaf.on_range is not None:
                require(all(a in ports for a in n.args), n, "a bounded range law for a computed argument")
                obligations.add(n.fn)
            if _reflection(n, ports) or leaf and leaf.preserves_values and all(a in ports for a in n.args):
                ports.add(n)
    return tuple(sorted(obligations))


@lru_cache(maxsize=512)
def _programs(out, positive, negative):
    for n in term.walk(out):
        if (q := number(n)) is not None:
            require(q == float(q), n, "a literal represented exactly by the binary64 reference executor")
    reply = core.chart_profile(out, positive, negative)
    require(reply is not None, out,
            "a value and derivative in the verified scalar chart calculus with certified domain and within the term budget")
    result, tangent = reply
    nodes = term.walk(term.Ein((), (out, tangent)))
    return result, tangent, frozenset(n.fn for n in nodes if isinstance(n, term.Co) and n.fn in _REGISTERED)


def _executed_constants(out, tangent, atom=None):
    """Project literal casts and closed subexpressions through the kernel, never sample the input."""
    from ..uniform_value import DTYPES
    from .run import interpret
    nodes = term.walk(term.Ein((), (out, tangent)))[:-1]

    # Small dyadic literals are common to every dtype; no kernel needed
    # unless at least one operation can execute without the input.
    def needs_cast(n):
        if (q := number(n)) is not None:
            return q.numerator.bit_length() > 8 or below_budget(n)
        return isinstance(n, term.Co) and all(isinstance(a, term.Const) for a in n.args)

    if atom is None and not any(map(needs_cast, nodes)):
        return
    try:
        import torch
    except ImportError:
        require(False, out, "the execution dtype kernels to certify scalar literal precision")

    for name in DTYPES:
        ctx = SimpleNamespace(dtype=getattr(torch, name))
        mapped = {}
        for n in nodes:
            value = n
            if atom is not None and isinstance(n, term.Input):
                value = term.Const((), atom)
            if isinstance(n, term.Co) and any(mapped[a] is not a for a in n.args):
                value = term.co(n.fn, *(mapped[a] for a in n.args), attr=n.attr)
            if isinstance(value, term.Const) or (isinstance(value, term.Co) and
                                                all(isinstance(a, term.Const) for a in value.args)):
                q = float(interpret(term.Defn(value), None, [], None, ctx))
                require(math.isfinite(q), n, f"finite constants at {name} precision")
                if q != number(n):
                    value = term.Const((), q)
            mapped[n] = value
        yield name, mapped[out], mapped[tangent]


@lru_cache(maxsize=512)
def _profile(out, result, tangent, positive, negative, executors):
    side = 1 if positive else -1 if negative else None
    _unit((out, tangent), side)
    limited = unit_only(out)
    if limited:
        # Only an affine map can use a disappearing shift. Consume no asymptotic
        # witnesses; the value and derivative need unit moments at every cast.
        require(action(out)[0] is not None, out, "an affine action within the common precision budget")
        additive_paths(term.walk(out), certify=True)
    for n in term.walk(out):
        if (q := number(n)) is not None:
            require(abs(q) <= 256, n, "a literal within the common precision budget")
    for dtype, rounded, slope in _executed_constants(out, tangent):
        if rounded is out and slope is tangent:
            continue
        reply = core.chart_profile(rounded, positive, negative, slope)
        # The unit regime consumes no asymptotic witnesses, only domain and moment certificates.
        require(reply is not None and (limited or reply[0] == result or result.mode == "unit"),
                out, f"the same certified scalar profile at {dtype} precision")
        _unit((rounded, reply[1]), side, dtype)
        _unit((rounded, slope), side, dtype)
    if side is not None:
        # The signed unit law is a single atom. Its entire pullback is closed.
        for dtype, value, slope in _executed_constants(out, tangent, side):
            _unit((value, slope), side, dtype)


class _Quadrature(gauss_quad.Program):
    """Resource gate on the actual emitted instructions, including registry expansions.
    Bit costs only reject work; they never certify a range, a sign or a moment."""
    def __init__(self, out):
        super().__init__()
        self.out = out
        self.bits = []
        self.inverse = {}

    def _push(self, op, *args):
        if op == "r":
            num, den = (v.bit_length() for v in args)
            require(max(num, den) <= 4096, self.out, "a literal within the quadrature budget")
            self.inverse[len(self.bits)] = max(1, den - num + 1)
            cost = max(-60, num - den + 1)
        elif op == "x":
            cost = 4  # expectations uses radii 12 and 16; the perturbation grid uses 12
        elif op == "p":
            cost = 1
        elif op == "pi":
            cost = 2
        else:
            sizes = [self.bits[i] for i in args]
            cost = max(sizes)
            if op in ("+", "-"):
                cost += 1
            elif op == "*":
                cost = max(1, sum(sizes))
            elif op == "sq":
                cost = max(1, 2 * cost)
            elif op == "sqrt":
                cost = max(1, (cost + 1) // 2)
            elif op == "inv":
                cost = self.inverse.get(args[0], 65)  # fixed-point grid
            elif op in ("tanh", "exp", "erf", "sin", "softplus"):
                # tanh uses exp(-2x); sine doubles angles, erf uses a squared argument.
                require(cost <= (7 if op == "erf" else 16), self.out, "an elementary argument within the quadrature budget")
                if op == "exp":
                    cost = 2 << max(0, math.ceil(cost))
                elif op in ("sin", "softplus"):
                    cost = max(1, cost + 1)
                else:
                    cost = 1
        # Include the final squares: grid refinement uses a binary64 tolerance scale.
        require(cost <= 1000, self.out, "a smaller scalar program within the quadrature budget")
        self.bits.append(cost)
        return super()._push(op, *args)


def _moments(pair, side, perturb):
    b = _Quadrature(pair[0])
    box = []

    def noise(center, radius):
        box.append((center - radius, center + radius))
        return b.param(len(box) - 1)

    x = b.var() if side is None else b.rat(side)
    slots = {}
    for n in term.walk(term.Ein((), pair))[:-1]:
        if isinstance(n, term.Input):
            slots[n] = x
        elif (q := number(n)) is not None:
            slots[n] = b.rat(q)
        else:
            slot = _instruction(b, n, *(slots[a] for a in n.args))
            if perturb:
                # This affine perturbation grows max(1, |x|) by at most 2^(1/64).
                cost = max(0, b.bits[slot]) + 1/64
                slot = b.add(b.mul(slot, noise(1, Fraction(1, 256))), noise(0, Fraction(1, 2**25)))
                b.bits[slot] = cost
            slots[n] = slot
    squares = [b.sq(slots[a]) for a in pair]
    if perturb:
        # Positive E[f² (1 − Σ vᵢ²/M²)] needs nonzero mass where every
        # forward and reverse intermediate fits the smallest finite range.
        total = b.rat(0)
        for v in slots.values():
            total = b.add(total, b.sq(v))
        window = b.sub(b.rat(1), b.scaled(Fraction(1, 65504**2), total))
        live = tuple(b.mul(s, window) for s in squares)
        return gauss_quad._request(tuple(b.instructions), live, 5, 0, 12., tuple(box))
    return gauss_quad.expectations(b, squares, sizes=lambda _: (1, 1), tolerance=1e-3)


def _unit(pair, side, dtype=None):
    """Require positive moments even under per-node constant perturbations (bf16 relative,
    fp16 absolute). A veto, not a proof for input-dependent rounding or overflow."""
    for perturb in (False, True):
        try:
            bounds = _moments(pair, side, perturb)
        except (DerivationError, core.CoreError) as e:
            raise DerivationError(f"missing unit scalar chart certificate at {dtype or 'reference'} precision: {e}") from e
        for what, (lo, _) in zip(("value", "derivative"), bounds):
            require(lo > 0, pair[0],
                    f"a positive {what} second-moment certificate at {dtype or 'reference'} precision (possible cancellation)")


def _instruction(b, n, x, y=None):
    fn = n.fn
    if fn == "mul" and x == y:  # identical program slot, as in Chart.decode
        return b.sq(x)
    if fn in ("add", "sub", "mul"):
        return getattr(b, fn)(x, y)
    if fn == "div":
        return b.mul(x, b.inv(y))
    if fn == "reciprocal":
        return b.inv(x)
    if fn == "rsqrt":
        return b.sqrt(b.inv(x))
    if fn in ("sqrt", "sqrt0"):
        return b.sqrt(x)
    if fn in ("sq", "neg"):
        return getattr(b, fn)(x)
    if fn == "pow":
        q = number(n.args[1])
        require(q is not None and q.denominator & (q.denominator - 1) == 0, n, "a dyadic power certificate")
        if not q:
            return b.rat(1)
        if q < 0:
            x = b.inv(x)
        for _ in range(q.denominator.bit_length() - 1):
            x = b.sqrt(x)
        return b.power(x, abs(q.numerator))
    if fn == "cos":
        return b.sin(b.add(x, b.scaled(Fraction(1, 2), b.pi())))
    require(y is None and fn in _REGISTERED and core.chart_leaf(fn) != "_",
            n, "a scalar chart and quadrature certificate")
    return gauss_quad._activation(fn, b, x)


_AFFINE = ("add", "sub", "neg", "identity")


def scalar_function(out, *, affine=False):
    """``out`` as a `scalar_function.Function` of its one non-literal leaf (`_instruction`'s chart programs), with that
    leaf; None where it reads several leaves, is affine in its leaf (unless ``affine``), or a node has no exact chart
    program; refused without the core."""
    b, leaves, slots = gauss_quad.Program(), [], {}
    x = b.var()

    def emit(n):
        if n not in slots:
            if (q := number(n)) is not None:
                slots[n] = b.rat(q)
            elif isinstance(n, term.Co) and n.fn != "identity":
                slots[n] = _instruction(b, n, *map(emit, n.args))
            elif isinstance(n, term.Co):
                slots[n] = emit(n.args[0])
            else:
                leaves.append(n)
                slots[n] = x
        return slots[n]

    if not core.available():
        raise DerivationError(f"{_text(out)}: {core.UNAVAILABLE.name}: its moments read the core's chart programs")
    if any(isinstance(n, term.Co) and getattr(_REGISTERED.get(n.fn.partition("@")[0]), "program_excess", 0)
           for n in term.walk(out)):
        return None         # a leaf whose program exceeds the executed function: no exact chart program
    try:
        emit(out)
    except DerivationError:
        return None
    if len({("in", n.index, n.labels) if isinstance(n, term.Input) else id(n) for n in leaves}) != 1:
        return None
    def scaling(n):      # a literal times or over its operand
        return n.fn in ("mul", "div") and any(number(a) is not None for a in n.args[n.fn == "div":])
    if not affine and all(n.fn in _AFFINE or scaling(n) for n in slots if isinstance(n, term.Co)):
        return None
    return Function(tuple(b.instructions), _text(out)), leaves[0]


def _text(n) -> str:
    if (q := number(n)) is not None:
        return str(q)
    if isinstance(n, term.Co):
        return f"{n.fn}({', '.join(map(_text, n.args))})"
    return "x"
