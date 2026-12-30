"""Derivation certificates (`docs/research/derivation_certificates.md`): each final solve of a derivation written over
the derivation's graph IR with what justifies every LP row, for the verified core's checker
(`formal/TensorEngine/Core/Chain.lean`) to report each solved exponent certified or uncertified with its first rejected
row, including exponents pinned to inputs or to products of earlier solves.

The bound lines (`op`: each op's fields, inputs, output, stream, factor, own-change budget, rank in the lex order's
op order, whether its parameter is trained and the noise channel it injects; `stream`: the repeated blocks and their counts;
`counts`: other size sources; `var`: the LP variables' numbering; axis and ray rates, assumptions, each
parameter's transform descriptor (`xf`, whose update structure and rank the core decides), pins, x* (`point`), given values and
premises) are the trusted boundary: the core reports their SHA-256 and `check` refuses a report of other lines, of the
other mode, of other exponents than the solve's or of a value other than the engine's. The lex order is the core's, from the graph (`Cert.objective`): no
line states it, and a step certifies only with every earlier lex step at the one x* (`verdict_prefix`,
`certified_unique`). The core rebuilds from the bound lines the rows the recipe imposes (`op` lines carry `unit`,
`mapped` and `split` for it). Every rule call `solve.row_log` logs while the LP is
built is written as the engine made it (its context snapshot at call time); the core takes the op fields, factor and unknowns from the graph lines, not from the call, and
refuses a call that leaves out a change or sets what the engine decides. Rows are attributed as the log records them
(`solve.RowSource`); a row the certificate cannot justify is written with the reason. The certificate states every
premise `Derivation.stated` and `param_stated` list and the premises the engine decided; which claim rests on which
premise is the core's own table (`Generated/Rests.lean`, per-op premises by family)."""
from __future__ import annotations

import hashlib
import math
import re
from collections.abc import Callable
from dataclasses import dataclass, field, replace
from fractions import Fraction

from . import core, measurable, overlap, primitives, rule_memo, rules, solve
from .assumptions import GAUSSIAN_INIT_DRAWS, Assumptions, Decision, ExactRank, non_lazy_tensor
from .claims import solver_certificates as sc
from .defn import reads, term
from .defn.memo import term_for
from .defn.scalar import guarded
from .defn.structure import op_position_moves
from .exponents import ONE, Mono, Var, is_mono
from .graph import Count, Dim, Op, Reduction, count_value
from .lp import Inexact, Polyhedron, bounding_dual, dual_value
from .onset import gradient_cuts, gradient_reach, zero_at_init, zero_init_params
from .primitives.base import PARAM, backward_cuts, sign_symmetric_draw, unknown_value
from .physical_layout import expanded
from .provenance import local_sources
from .roles import blocks, stream_maps
from .rulecheck_fields import Along, assumption_fields, deviations, group, mono, monos, op_fields, param_fields, token, untoken
from .uniqueness import Space

UNAVAILABLE = "uncertified (core unavailable)"
PASSES = ("forward", "backward", "gradient")    # the master theorem routes: init rows per pass, op-output cotangents
BOUND = ("op ", "stream ", "counts ", "var ", "axis ", "assume ", "xf ", "pin ", "point ", "given ", "stated ", "decided ")


@dataclass(frozen=True)
class Call:
    """A rule call made while the LP was built (`solve.RowLog`'s record), snapshot as it ran: its op, inputs,
    parameter scales and every context field its rule reads; ``feeds``: the id of the rows its terms bound (which
    build it belongs to, `RowLog.keep`)."""
    op: Op
    direction: str
    channel: str | None
    xs: tuple
    dxs: tuple | None
    p: object
    assumptions: Assumptions
    deviation_axis: str | None
    tied: bool
    deviations: tuple | None
    feeds: int


def _record(op: Op, direction: str, xs: list, dxs: list | None, p, ctx) -> Call:
    devs = (tuple(None if d is None else tuple(d) for d in (ctx.deviation(t, op.attrs["copy_axis"].name)
                                                             for t in op.inputs))
            if "copy_axis" in op.attrs else None)
    return Call(op, direction, None if direction == "forward" else str(ctx.channel), tuple(xs),
                None if dxs is None else tuple(dxs), p, ctx.assumptions, ctx.deviation_axis, ctx.tied, devs,
                id(ctx.feeds))


def _fields(call: Call, enc: Along) -> str:
    """The call's own fields (its inputs and context) in the rulecheck protocol (`Rules/Fields.lean`): the core adds its
    op's and the certificate's assumptions (`assume`)."""
    fields = {"xs": monos(call.xs, enc), **param_fields(call.p, enc), "channel": call.channel or "shared",
              "deviation_axis": token(call.deviation_axis) if call.deviation_axis is not None else "-",
              "deviations": deviations(call.op, call.deviations and list(call.deviations), enc)}
    if call.direction != "forward":
        fields["dxs"] = monos(call.dxs, enc)
    if call.tied:       # a tied update read as its copy deviation (`copies.trained_terms`): a decided field
        fields["tie"] = "1"
    return " ".join(f"{k}={v}" for k, v in fields.items())


def _assume(a: Assumptions, enc: Along) -> str:
    """The derivation's assumptions as the core reads them (`assume`): rulecheck fields, each op's own activation
    alignment (`aas`) and the enabled desiderata (`ds`)."""
    fields = {**assumption_fields(a, None, enc),
              "aas": "|".join(f"{token(n)}>{how}" for n, how in a.activation_alignments) or "-",
              "ds": "|".join(a.desiderata) or "-"}
    return " ".join(f"{k}={v}" for k, v in fields.items())


def _deciders(reason: str) -> str:
    """The functions a `Decided` reason names (its backticked names), else the reason."""
    return ", ".join(dict.fromkeys(re.findall(r"`([^`]+)`", reason))) or reason


def _param_sums(op) -> bool:
    """Every coordinate ``op`` sums over has a parameter axis (`rules.summed_links`), and it sums over no count."""
    return (all(any(end[0] == "param" for end in ends) for ends in rules.summed_links(op))
            and not primitives.of(op).count_dims(op))


def _law(op, zero_params: frozenset[str]) -> str:
    """How the op's parameter starts: `zero`; `const` (one known value: a constant start); `gaussian` (an i.i.d.
    zero-mean draw: the engine's default law, a stated premise of the certificate, not a fact it proves); `undrawn`
    (anything else: a kept or pretrained tensor); `-` without a parameter."""
    p = op.param
    if p is None:
        return "-"
    if p.name in zero_params:
        return "zero"
    if p.pretrained is not None:
        return "undrawn"
    if primitives.of(op).constant_param(op):
        return "const"
    return "gaussian" if sign_symmetric_draw(op) else "undrawn"


def _const_start(p) -> str:
    """Declared constant per unit scale (`primitives.base.start_value`): unit by default, otherwise the exact
    traced value. Keep zero; the core checks it. An unrepresentable or missing value has no rational token."""
    if p.init_law is None:
        return "1"
    if p.init_law != "const":
        return "-"
    try:
        return str(Fraction(p.init_constant))
    except (TypeError, ValueError, OverflowError):
        return "-"


def _loss_law(graph, op) -> tuple[str, str]:
    """The declared loss law of ``op``'s output when it is the loss input (`-` and 0 else): the objective's law name
    (`callable` for a supplied one) and the output width (2 for an undeclared dim: `seed_attained` reads an undeclared
    class count as more than one class; 0 for a growing one), the core's trusted `lossLaw` / `lossDim` fields."""
    if not any(t is op.output for t in graph.loss_inputs):
        return "-", "0"
    law = graph.objectives[op.output].law
    width = 0 if any(d.size.powers for d in op.output.dims) else math.prod(
        2 if d.base_size is None else d.base_size for d in op.output.dims)
    return (law if isinstance(law, str) else "callable" if law is not None else "-"), str(width)


def _moves(op: Op) -> str:
    """The kinds of position map its term applies where it only moves its one input's entries (`?` otherwise, `-` for
    none): the core's `GOp.moves`."""
    moves = op_position_moves(op)
    return "?" if moves is None else ";".join(moves) or "-"


def node_fields(graph, op: Op, zero: bool, enc: Along | None = None) -> dict[str, str]:
    """The fields of ``op`` the core's forward decisions read (`Core/Dependence.lean`'s `Node`, `Core/Overlap.lean`'s
    `Data`; `graph_lines` describes them): inputs and their declared encodings, output, stream (`-`: none), its term's
    program (`prog`: the core decides from it whether the output is exactly zero, the input it equals at init
    (`Core/ScalarInit.lean`) and its summed coordinates' input slots (`Core/ScalarSums.lean`); without a term, whether
    its output is exactly zero), its parameter a sign-symmetric draw (`draw`) or of unknown value (`unk`:
    `Core/Product.lean`'s trusted flag) and every coordinate it sums over parameter-indexed, its valued term (`vt`: the
    core derives its slice and joint carries, `Core/SliceParity.lean`; given ``enc``, its labels' sizes `vd`) and its
    overlap carries."""
    stream = graph.stream_of(op.output).name if solve._in_stream(op) else None
    return {"in": ";".join(token(t.name) for t in op.inputs) or "-",
            "enc": ";".join(token(t.encoding) if t.encoding is not None else "_" for t in op.inputs) or "-",
            "out": token(op.output.name),
            "stream": "-" if stream is None else token(stream),
            **({"prog": token(guarded(op, defn))} if (defn := term_for(primitives.of(op), op)) is not None else
               dict(zero="1" if zero else "0")),
            "draw": "1" if op.param is not None and sign_symmetric_draw(op) else "0",
            "unk": "1" if op.param is not None and unknown_value(op) is not None else "0",
            "psum": "1" if op.param is not None and _param_sums(op) else "0",
            **valued_fields(op, graph if enc is not None else None),
            "grp": group(op), "mv": _moves(op), **overlap.fields(op, enc)}


def _raw_mono(size):
    """Unprojected sizes and ray weights: escape each axis before joining terms (`Cert.rawMono`)."""
    if not is_mono(size):
        return "_"
    return mono(Mono(tuple((token(axis), power) for axis, power in size.powers)))


def _size_source(graph, source):
    """Dimension references carry both declarations. Shape.dim_size looks up the second by name."""
    if not isinstance(source, Dim):
        return _raw_mono(source)
    registered = graph.dims.get(source.name)
    actual = "_~_" if registered is None else f"{_raw_mono(registered.size)}~{registered.base_size}"
    return f"{token(source.name)}~{_raw_mono(source.size)}~{source.base_size}~{actual}"


def _shapes(graph, op):
    """Factors of the projected shape products in `Netsor.replayShapes` order."""
    p = op.param
    over = op.attrs.get("over")
    if isinstance(over, Reduction):
        over = tuple(e.scale if isinstance(e, Count) else e for e in over.extents)
    elif not isinstance(over, tuple):
        over = () if over is None else (over,)
    shapes = (p.in_dims if p else (), p.out_dims if p else (), op.output.dims, over,
              *(x.dims for x in op.inputs), *(x.dims[-1:] for x in op.inputs))
    return "|".join(";".join(_size_source(graph, d) for d in dims) or "-" for dims in shapes)


def stream_lines(graph) -> list[str]:
    """Trusted certificate data for each repeated block: start, output, local parameters, ops and loop size."""
    return [f"stream {token(name)} {token(block.output.name)} "
            f"{';'.join(token(p) for p in sorted(local_sources(graph, block))) or '-'} "
            f"{';'.join(token(op.output.name) for op in block.ops)} "
            f"{_raw_mono(primitives.of(block.stream.producer).stream_depth(block.stream.producer))}"
            for name, block in blocks(graph).items()]


def _labels(defn):
    """Physical labels before reads.valued unpacks them, and every factor's own declarations."""
    seen = set()
    for node in term.walk(defn.out):
        pending = list(node.labels)
        while pending:
            lab = pending.pop()
            if id(lab) not in seen:
                seen.add(id(lab))
                yield lab
                pending.extend(lab.packed)


def _extent_source(expr):
    """An inferred feature references its dimension, not its optional summation count."""
    if isinstance(expr, term.Label) and expr.sort == term.FEATURE and expr.extent == "infer" and not expr.packed:
        return expr.dim
    return expr


def _literal_extent(expr, memo):
    """Fold declared integers with the executor's arithmetic. Keep all dimension bindings in counts."""
    if id(expr) not in memo:
        source = _extent_source(expr)
        n = source.extent if isinstance(source, Dim) else source if type(source) is int else None
        if isinstance(expr, tuple) and len(expr) == 3 and expr[0] in ("add", "mul", "floordiv"):
            a, b = (_literal_extent(x, memo) for x in expr[1:])
            if a is not None and b is not None and (expr[0] != "floordiv" or b):
                n = count_value((expr[0], a, b), None)
        memo[id(expr)] = n
    return memo[id(expr)]


def _pack_parts(lab):
    extent = lab.dim if lab.extent == "infer" else lab.extent
    return extent[1:] if isinstance(extent, tuple) and extent[:1] == ("mul",) else (extent,)


def _packs(graph, labels, wire, memo):
    """Physical extent and the indices of its logical factors. A count is not an extent."""
    def atom(expr):
        if not isinstance(expr, Dim) and (n := _literal_extent(expr, memo)) is not None:
            return f"#{n}"
        return _size_source(graph, expr)

    indices = {lab: i for i, lab in enumerate(wire)}
    for lab in labels:
        if not lab.packed:
            continue
        physical = ";".join(map(atom, _pack_parts(lab)))
        digits = ";".join(str(indices.get(u, "_")) for u in lab.packed)
        yield f"{token(lab.name)}>{physical}>{digits}"


def _label_size(graph, lab, literals=()):
    """A count supplies only an implicit extent. Unsupported explicit expressions stay unknown."""
    extent = lab.extent
    if extent == "infer":
        if lab.dim is not None:
            return lab.dim
        if lab.count is not None:
            return lab.count
        return {term.BATCH: graph.batch, term.POSITION: graph.counts.seq}.get(lab.sort)
    if extent is None:
        return graph.counts.seq
    if extent == "batch":
        return graph.batch
    if isinstance(extent, tuple) and extent[:1] == ("input",):
        return graph.counts.position_extents.get(extent[1:], (None, None))[1]
    if isinstance(extent, Dim):
        return extent  # Even a fixed dimension must match its registration.
    return ONE if isinstance(extent, int) or lab in literals else extent


def _physical_source(graph, axis):
    """Storage-axis declarations, not broadcast decisions. A monomial alone has no exact length."""
    if axis == "batch":
        return "b"
    if isinstance(axis, Dim):
        return "f"
    if is_mono(axis):
        return "m"
    if type(axis) is int:
        return f"n:{axis}"
    if isinstance(axis, tuple) and len(axis) == 3 and axis[0] == "input":
        _, name, slot = axis
        base, scale = graph.counts.position_extents.get((name, slot), (None, None))
        return f"i:{token(name)}:{slot}:{base}:{token(_raw_mono(scale))}"
    return "_"


def valued_fields(op: Op, graph) -> dict[str, str]:
    """Valued term (`vt`), its logical sizes (`vd`), physical packings (`vp`), shape factors (`vs`) and layouts (`vl`)."""
    defn = term_for(primitives.of(op), op)
    labels = () if defn is None else tuple(_labels(defn))
    memo = {}
    literals = {} if graph is None else {
        lab: n for lab in labels if lab.sort == term.FEATURE and not lab.packed
        and (n := _literal_extent(lab.extent, memo)) is not None and n > 0}
    # The wire has no sort for storage labels.
    valued = None if defn is None or any(lab.sort == term.STORAGE for lab in labels) else reads.valued(
        op, defn, literals=literals)
    fields = {"vt": "-" if valued is None else token(valued[0])}
    if graph is not None:
        fields["vd"] = "-" if valued is None else ";".join(
            _size_source(graph, _label_size(graph, lab, literals)) for lab in valued[1])
        fields["vp"] = "-" if valued is None else "|".join(_packs(graph, labels, valued[1], memo)) or "-"
        fields["vs"] = _shapes(graph, op)
        fields["vl"] = ";".join(
            "-" if x.physical_layout is None else "|".join(_physical_source(graph, axis) for axis in x.physical_layout)
            for x in op.inputs) or "_"
    return fields


def _count_leaves(graph, expr, seen):
    """Runtime leaves of a position extent (possibly several physical axes under one term label)."""
    if id(expr) in seen:
        return
    seen.add(id(expr))
    if isinstance(expr, tuple) and expr:
        if expr[0] == "input":
            yield graph.counts.position_extents.get(expr[1:], (None, None))[1]
        else:
            for arg in expr[1:]:
                yield from _count_leaves(graph, arg, seen)
    elif expr is not None and expr != "batch" and not isinstance(expr, (int, float, Fraction)):
        yield expr   # a dimension, size monomial or unknown extent


def _count_sources(graph):
    """Counts besides the label sizes, before ray projection or combining counts into a single reduction."""
    for (name, axis), (_, scale) in graph.counts.position_extents.items():
        yield f"position {name}[{axis}]", scale
    seen = set()
    for t in graph.tensors.values():
        for i, expr in enumerate(expanded(t.physical_layout or ())):
            if isinstance(expr, Dim) and expr in t.dims:
                continue
            for scale in _count_leaves(graph, expr, seen):
                yield f"position {t.name}[{i}]", scale
    for op in graph.ops:
        out = op.output.name
        if op.attrs.get("uses") is not None:
            yield f"{out} uses", op.attrs["uses"]
        # OpInfo's dimension-valued counts. The reduction domain has its own factors in vs.
        for key, value in op.attrs.items():
            if isinstance(value, Dim) and key != "over":
                yield f"{out} {key}", value
        for d in op.attrs.get("targets") or ():
            yield f"{out} target {d.name}", d
        if op.param is not None:
            for d in op.param.group_dims:
                yield f"{out} group {d.name}", d
        defn = term_for(primitives.of(op), op)
        if defn is None:
            continue
        for lab in _labels(defn):
            if isinstance(lab.extent, (tuple, term.Label)):
                for expr in _pack_parts(lab) if lab.packed else (lab.extent,):
                    # vp checks direct dimension factors against their digits, which may include the width.
                    if lab.packed and lab.sort == term.FEATURE and isinstance(expr, Dim):
                        continue
                    for leaf in _count_leaves(graph, expr, seen):
                        yield f"{out} {lab.name} extent", _extent_source(leaf)
            elif lab.packed and lab.sort != term.FEATURE:
                yield f"{out} {lab.name} extent", _label_size(graph, lab)
            if lab.extent != "infer" and lab.dim is not None:
                yield f"{out} {lab.name} dimension", lab.dim
            if lab.count is not None and (lab.dim is not None or lab.extent != "infer"):
                yield f"{out} {lab.name} count", lab.count
        for node in term.walk(defn.out):
            if isinstance(node, term.Red) and node.statistic is not None:
                for i, e in enumerate(node.statistic.extents):
                    if isinstance(e, Count):
                        yield f"{out} statistic[{i}]", e.scale
                        for scale in _count_leaves(graph, e.expr, seen):
                            yield f"{out} extent[{i}]", scale
            if isinstance(node, term.Fold):
                yield f"{out} loop", node.count
            if isinstance(node, term.Rec):
                yield f"{out} memory", node.memory
            if isinstance(node, term.Sel):
                yield f"{out} selection", node.executed_k if isinstance(node.executed_k, Dim) else node.k


def _count_line(graph):
    extra = [f"{token(name)}={_size_source(graph, size)}" for name, size in _count_sources(graph)]
    counts = (graph.batch, graph.counts.seq, graph.positions, graph.uses)
    return " ".join(["counts", *map(_raw_mono, counts), str(len(extra)), *extra])


def _factor_base(value) -> str:
    """Exact scalar supplied to GraphModel.factor, or the unknown wire value."""
    if type(value) not in (int, float, Fraction):
        return "_"
    try:
        return str(Fraction(value))
    except (ValueError, OverflowError):
        return "_"


def graph_lines(graph, variables: list, enc: Along, a: Assumptions, zero_params: frozenset[str],
                zeros: dict[str, bool]) -> list[str]:
    """Bound graph IR (`Core/CertData.lean`'s `op`, `counts`, `stream` and `var` lines): per op the fields the core's decisions
    read (`Core/{Coherence,Slices,Overlap,Gradient,NetsorLimit}.lean`; each key names its source where set; `vt` is the
    op's valued term, `factorBase` its scalar, `factorNorm` the number of labels normalizing its free factor,
    and `vd` its labels' sizes, which `Core/NetsorTermCompile.lean` compiles, trusted like `law`; `ord`
    its rank in `Graph.canonical_ops`, the op order of the lex order the core derives), then each repeated block and each
    LP variable's kind and owner."""
    lines = []
    rank = {id(op): k for k, op in enumerate(graph.canonical_ops())}
    maps, mapped = stream_maps(graph), graph.fixed_inits
    gradients, live_uses = gradient_reach(graph)
    ignored, cuts = gradient_cuts(graph)
    inputs, own = solve.copy_cut_sites(graph, a)
    losses = {t.name for t in graph.loss_inputs}
    for i, op in enumerate(graph.ops):
        factor = "_" if not op.has_factor else "free" if op.factor is None else enc(op.factor)
        defn = term_for(primitives.of(op), op)
        reads = rules.operands(op)[len(op.inputs):]
        law = _law(op, zero_params)
        head = {"reads": ";".join(token(t.name) for t in reads) or "-",
                "factor": factor, "factorBase": _factor_base(op.attrs.get("base_factor", 1.0)),
                "factorNorm": str(len(defn.normalise)) if defn is not None else "_",
                "budget": enc(solve._own_budget(op, maps)),
                "unit": "1" if op.output in graph.unit_tensors else "0",
                "mapped": "1" if op.param is not None and op.param.name in mapped else "0",
                "split": "1" if solve.reads_own_row(op, a) or solve._mean_parts(graph, op, a) is not None else "0",
                **node_fields(graph, op, zeros[op.output.name], enc),
                "loss": "1" if op.output.name in losses else "0",
                **(dict(ign="1" if op.output.name in ignored else "0",
                        cut=";".join("p" if s == PARAM else str(s) for s in sorted(cuts[op.output.name], key=str)) or "-")
                   if defn is not None else
                   dict(sends=";".join("0" if stopped or op.output.name not in gradients else "1"
                                       for stopped in backward_cuts(op)[0]) or "-",
                        live="1" if op.output.name in live_uses else "0")),
                "csum": "1" if op.output.name in inputs else "0",
                "osum": "1" if op.output.name in own else "0",
                "law": law, **({"constStart": _const_start(op.param)} if law == "const" else {}),
                **dict(zip(("lossLaw", "lossDim"), _loss_law(graph, op))),
                "ord": str(rank[id(op)]),
                "tr": "0" if op.param is not None and not op.param.trainable else "1",
                "noise": primitives.of(op).noise_channel(op) or "-"}
        fields = {**head, **op_fields(op, a, enc)}
        lines.append(f"op {i} " + " ".join(f"{k}={v}" for k, v in fields.items()))
    lines.append(_count_line(graph))
    lines += stream_lines(graph)
    lines += [f"var {i} {v.kind} {token(v.owner)}" for i, v in enumerate(variables)]
    return lines


def overlap_lines(graph, zero: frozenset[str]) -> list[str]:
    """The bound lines the core's overlap decision reads (`Core/Overlap.lean`, the `overlap` request) for a graph whose
    parameters ``zero`` are zero at init (`onset.zero_at_init`): each op's `node_fields` and parameter, the repeated
    blocks, and a `sigma` variable for every other parameter."""
    zero_params, zeros = zero_at_init(graph, zero)
    lines = [f"op {i} " + " ".join(f"{k}={v}" for k, v in {
        **node_fields(graph, op, zeros[op.output.name]), "kind": op.kind, "law": _law(op, zero_params),
        "mapped": "1" if op.param is not None and op.param.name in graph.fixed_inits else "0",
        "pname": token(op.param.name) if op.param is not None else "_"}.items()) for i, op in enumerate(graph.ops)]
    lines += stream_lines(graph)
    kept = [p for p in graph.params if p not in zero]
    return lines + [f"var {i} sigma {token(p)}" for i, p in enumerate(kept)]


def digest(lines: list[str]) -> str:
    return hashlib.sha256("\n".join(lines).encode()).hexdigest()


@dataclass(frozen=True)
class Emitted:
    """One solve's certificate text, its variables (by index), the digest of its bound lines, the engine's value of
    each exponent the solve solved or pinned (by index)."""
    text: str
    variables: list
    bound_digest: str
    solution: dict


def rebound(e: Emitted, lines: list[str]) -> Emitted:
    """``e`` with certificate ``lines``, a derivation whose bound lines they are."""
    return replace(e, text="\n".join(lines), bound_digest=digest([line for line in lines if line.startswith(BOUND)]))


@dataclass(frozen=True)
class BoundVerdict:
    """The core's verdict on one upper bound: ``certified`` at ``value`` (its form's value at x*) with the claims and
    premises its proof's rows read, the pins it holds fixed and the given values among them, or ``uncertified: <first
    rejection>``."""
    verdict: str
    value: Fraction | None = None
    claims: tuple[str, ...] = ()
    premises: tuple[str, ...] = ()
    pins: tuple = ()
    given: tuple = ()


@dataclass(frozen=True)
class Report:
    """The core's report of one certificate: the blocker families a what-if accepted (empty: the strict check; else
    not a verdict), rows justified of all, the assumptions and premises it echoes, why each rejected row is (by
    index), each solved or pinned exponent's verdict (``certified``, ``given``: pinned to an input, never derived, or
    ``uncertified: <first rejection>``) and the family of that rejection (`Cert.Rejection`) with whether a what-if may
    accept it. Certified steps list their pins, the given values among them (``given``), claims, premises and whether
    every replay stays in the proved fragment (`Expr.substFrag`); pins give their justification; ``bounds``: each upper
    bound's verdict. ``covered``: the tensors shown covered by the
    non-laziness desideratum. ``indep``:
    the outputs of uses shown forward independent. ``limit``: per pass (``forward``, ``backward``, ``gradient``), the
    outputs whose init forward rows the core reads through the master theorem, whose backward edges' random backward
    independence the reads relabel after the solve (`Core/NetsorLimit.lean`, `relabel`), or whose init cotangents
    the update-attainment reader takes through ``routeGrad`` under the stated Gaussian premise. These are gradients
    at op outputs, not parameter gradients; a zero-start bias is eligible. The backward pass also gives the index of
    its strictly certified bound (relabelled only with its pins held fixed). A reason explains an empty pass.
    Forward marks include aliases; only a matching matrix, scale and input replace independence premises."""
    accepted: frozenset
    rows: tuple[int, int] | None
    assume: str
    stated: tuple[str, ...]                 # premise names, whether stated for the whole derivation or one op
    verdicts: dict
    rejected: dict = field(default_factory=dict)
    reads: dict = field(default_factory=dict)
    fragment: dict = field(default_factory=dict)
    blockers: dict = field(default_factory=dict)
    covered: tuple[str, ...] = ()
    indep: tuple[str, ...] = ()
    limit: dict[str, tuple[tuple[str, ...], int | None, str]] = field(default_factory=dict)
    pins: dict = field(default_factory=dict)       # per certified step, the variables held at their pinned values
    justified: dict = field(default_factory=dict)  # per certified pin: given or product
    given: dict = field(default_factory=dict)      # per certified step, the given exponents it holds fixed and their values
    values: dict = field(default_factory=dict)     # per certified or given exponent, the value the core certified or read
    bounds: tuple[BoundVerdict, ...] = ()          # per `ub` line, in order


def _whys(lex: sc.LexSolve, cert, build, calls: dict[Call, int]) -> list[str]:
    """One justification per certificate row (`Core/CertData.lean`'s `Why`)."""
    rows, sources, records, _ = build
    by_op: dict[int, list[int]] = {}
    for (op_id, _), made in records.items():
        by_op.setdefault(op_id, []).extend(calls[c] for c in made)
    index = {v: i for i, v in enumerate(lex.variables)}
    whys = []
    for (_, reason), (op, _, source) in zip(rows, sources):
        candidates = ",".join(map(str, sorted(set(by_op.get(id(op), ()))))) or "-"
        if source is not None and source.kind == "bound":
            whys.append(f"bound {index[source.var]}")
        elif source is not None:
            whys.append(f"rule {index[source.var]} {candidates}")
        elif op is not None:
            whys.append(f"require {candidates}")
        else:
            whys.append("none unemitted " + token(f"no rule emitted it: {reason}"))
    plain = [(d, level) for d, level in zip(lex.desiderata, cert.levels) if len(d.alternatives) == 1]
    for k, reason in enumerate(cert.whys[len(rows):cert.base_row_count]):
        if plain[k][1] != 0:
            whys.append("none relaxed " + token(f"desideratum relaxed by {plain[k][1]}: {reason}"))
        else:
            whys.append(f"desideratum {plain[k][0].family}")
    return whys


def _premise_lines(d) -> list[str]:
    """The `stated` lines: a premise stated at an op (`Derivation.stated_at`) is stated for those ops, one only a
    parameter's set holds (`Derivation.param_stated`) for that parameter's uses, a premise on the whole model
    (`Stated.whole`) and any other for the whole derivation."""
    facts = measurable.analyse(d.graph)
    scopes: dict = {}
    for op in d.graph.ops:
        for s in d.stated_at(op, facts):
            if not s.whole:
                scopes.setdefault(s, []).append(op.output.name)
    for name, held in d.param_stated.items():
        uses = [op.output.name for op in d.graph.ops if op.param is not None and op.param.name == name]
        for s in held:
            if s not in d.stated and not s.whole:
                scopes.setdefault(s, []).extend(uses)
    every = dict.fromkeys([*d.stated, *(s for ss in d.param_stated.values() for s in ss)])
    return list(dict.fromkeys(f"stated {token(s.name)}" + ("" if s not in scopes else f" {token(out)}")
                              for s in every for out in dict.fromkeys(scopes.get(s, [None]))))


def _rank_source(a: Assumptions) -> None:
    """Every parameter with a descriptor has its core rank as its `update_ranks` entry (an exact rank: an `ExactRank`):
    a manually set entry has no descriptor, else the certificate would read the descriptor's in its place."""
    entries = dict(a.update_ranks)
    for name, descriptor in a.transforms:
        rank, entry = core.update_rank(descriptor), entries.get(name)
        if not (isinstance(entry, ExactRank) if rank == core.EXACT else entry == rank):
            raise ValueError(f"parameter {name}: update rank {entry} is not its descriptor's ({descriptor}); an entry "
                             "set by hand has no descriptor")


def _given(d, axis: str, index: dict) -> list[str]:
    """Single-axis inputs, independent of the LP's pins. Pretraining and attained stream changes are not inputs."""
    given = solve._given_pins(d.graph, axis, index, *d.derived_with)
    return [f"given {i} {given[v]}" for v, i in index.items() if v in given]


def _decisions(d, lexes):
    """Bind the same failure scopes throughout the chain. Absorption is structural, not a ray comparison."""
    failed = {item.name for item in d.decided if item.outcome is Decision.FAILED}
    scoped = {non_lazy_tensor(t).name: [] for t in d.lazy()} if failed else {}
    if scoped:
        for lex in lexes:
            rates = {lex.axis: Fraction(1)} if isinstance(lex.axis, str) else lex.axis
            for t in d.lazy(rates):
                if (name := non_lazy_tensor(t).name) in scoped:
                    scoped[name].append(token(_raw_mono(Mono.from_dict(rates))))
    for item in d.decided:
        if item.outcome is Decision.UNDECIDED:      # not decided: the premise stays stated
            continue
        if item.outcome is not Decision.FAILED:
            yield item.name, _deciders(item.reason)
        elif item.name in scoped:
            yield item.name, "failed:" + ("|".join(scoped[item.name]) or "-")
        else:
            yield item.name, "failed"


def emit(run: Callable) -> tuple[object, list[Emitted]]:
    """A certificate per final solve (`solver_certificates.capture`). The Gaussian substitution
    is scoped to compiled matrix programs. The returned derivation lists the union of the
    premises; each block states only what is offered on its own solve."""
    box = {}
    with solve.row_log(_record) as log:
        lexes = sc.capture(lambda: box.setdefault("d", run()), returned_only=True)
    derivation = box["d"]
    with rule_memo.scope():      # one memo over the rules the lines evaluate: each term built once, not per call
        _rank_source(derivation.assumptions)
        graph = derivation.graph
        zero_params, zeros = zero_at_init(graph, zero_init_params(derivation))
        stated = _premise_lines(derivation)
        decided = list(_decisions(derivation, lexes))
        passed = core.passes("\n".join(overlap_lines(graph, zero_params)))
        ops = {id(op): i for i, op in enumerate(graph.ops)}
        out = []
        program_law = False
        for k, lex in enumerate(lexes):
            build = log.builds[id(lex.rows)]
            cert = sc.certify(lex, f"solve{k}")
            calls: dict[Call, int] = {}
            for made in build[2].values():
                for call in made:
                    calls.setdefault(call, len(calls))
            axis = lex.axis if isinstance(lex.axis, str) else "ray"
            weights = {lex.axis: Fraction(1)} if isinstance(lex.axis, str) else lex.axis
            enc = Along(axis, weights, {v: i for i, v in enumerate(lex.variables)})
            lines = graph_lines(graph, lex.variables, enc, derivation.assumptions, zero_params, zeros)
            ray = "" if isinstance(lex.axis, str) else " " + _raw_mono(Mono.from_dict(weights))
            lines += [f"axis {token(axis)}{ray}",
                      f"assume {_assume(derivation.assumptions, enc)}",
                      *(f"xf {token(n)} {d}" for n, d in derivation.assumptions.transforms)]
            if isinstance(lex.axis, str):
                lines += _given(derivation, axis, enc.index)
            pins = [f"pin {i}" for i in cert.pins]
            premises = list(stated)
            premises += [f"decided {token(name)} {token(why)}" for name, why in decided]
            point = "point " + " ".join(str(q) for q in cert.point)
            bound = digest(lines + pins + [point] + premises)
            lines += [f"row {b} {sc.form_text(form)}" for form, b in cert.rows[:cert.base_row_count]]
            lines += pins
            lines.append(point)
            tail = [f"call {ops[id(call.op)]} {call.direction} {_fields(call, enc)}" for call in calls]
            tail += [f"why {w}" for w in _whys(lex, cert, build, calls)]
            solution = {i: lex.solution[lex.variables[i]] for i in cert.pins + cert.order}

            space = Space(cert)
            steps, proofs = _bounds(cert, space)
            ubs = _upper_bounds(graph, cert, [source for _, _, source in build[1]], lex.variables, space, passed)
            ub_lines = [f"ub {sc.form_text(form)} " + " ".join(_proof_tokens(proof)) for form, proof in ubs]
            disjunctions = [f"disj {'|'.join(f'{b}@{sc.form_text(form)}' for form, b in alternatives)}"
                            for alternatives in cert.disjunctions]
            step_lines = [f"step {t} {sc.form_text(y)}" for t, y in steps]
            text = "\n".join(lines + step_lines + disjunctions + proofs + ub_lines + tail + premises)
            block = Emitted(text, list(lex.variables), bound, solution)
            if core.available():
                # Ask about the exact bound block, including the proposed premise, not a shape proxy.
                proposed = f"{text}\nstated {token(GAUSSIAN_INIT_DRAWS.name)}"
                if core.ask("netsor-draws\n" + proposed) == "1":
                    block = rebound(block, proposed.split("\n"))
                    program_law = True
            out.append(block)
    if program_law:
        derivation = replace(derivation, stated=(*derivation.stated, GAUSSIAN_INIT_DRAWS))
    return derivation, redual(out)


def _proof_tokens(proof) -> list[str]:
    """A bound proof (`solver_certificates.Proof`) in prefix order, as `Core/CertData.lean`'s `proofP` reads it."""
    if proof[0] != "split":
        return ["L" if proof[0] == "leaf" else "E", sc.form_text(proof[1])]
    return ["S", str(proof[1]), str(len(proof[2])), *(t for child in proof[2] for t in _proof_tokens(child))]


def _bounds(cert, space: Space) -> tuple[list, list[str]]:
    """Each step's duals over the base rows, else (where its dual weighs a selected alternative's row) its bound over
    the union the desiderata make (``space``): a leaf is its duals, a case split is the step with no duals and its
    proof's line."""
    base = cert.base_row_count
    steps, proofs = [], []
    for k, (target, dual) in enumerate(cert.steps):
        if all(r < base for r in dual):
            steps.append((target, dual))
            continue
        proof = space.prove({target: Fraction(1)}, tuple(cert.order[:k]))
        if proof[0] == "leaf":
            steps.append((target, proof[1]))
        else:
            steps.append((target, {}))
            proofs.append(f"proof {k} " + " ".join(_proof_tokens(proof)))
    return steps, proofs


def _init_scale(graph, cert, sources: list, variables: list, name: str, memo: dict,
                passes: dict) -> tuple[dict, Fraction] | None:
    """Tensor ``name``'s init forward scale as a linear form of the variables and a constant: its input's through an op
    that passes it at init (``passes``, from the core), else its one term row's (the row `F[name] >= form`), with each
    forward scale in the form replaced by its tensor's. None where it has no single term row, the row is slack at x*
    (the variable is above the term) or an input's scale is not one."""
    if name in memo:
        return memo[name]
    memo[name] = None
    op = next((o for o in graph.ops if o.output.name == name), None)
    if op is None:
        return None
    if name in passes:
        memo[name] = _init_scale(graph, cert, sources, variables, op.inputs[passes[name]].name, memo, passes)
        return memo[name]
    index = {v: i for i, v in enumerate(variables)}
    own = index[Var("F", name)]
    terms = [(form, bound) for (form, bound), source in zip(cert.rows, sources)
             if source is not None and source.kind == "term" and source.var == variables[own]]
    if len(terms) != 1 or terms[0][0].get(own) != -1:
        return None
    form, const = {}, -terms[0][1]
    for i, c in terms[0][0].items():
        if i == own:
            continue
        inner = ({i: Fraction(1)}, Fraction(0))
        if variables[i].kind == "F":
            inner = _init_scale(graph, cert, sources, variables, variables[i].owner, memo, passes)
            if inner is None:
                return None
        for k, d in inner[0].items():
            form[k] = form.get(k, Fraction(0)) + c * d
        const += c * inner[1]
    form = {k: c for k, c in form.items() if c}
    if sum(c * cert.point[k] for k, c in form.items()) + const != cert.point[own]:
        return None
    memo[name] = form, const
    return memo[name]


def _loss_reads(graph) -> list[str]:
    """The tensors the loss reads."""
    return [t.name for t in graph.loss_inputs]


def _upper_bounds(graph, cert, sources: list, variables: list, space: Space, passes: dict) -> list:
    """For each tensor the loss reads, its init forward scale's linear form (`_init_scale`) bounded above over the whole
    feasible set (the union ``space``) by its value at x*, with the proof (`solver_certificates.Proof`): none where the
    set admits a larger scale (or the scale is no linear form)."""
    out, memo = [], {}
    for name in _loss_reads(graph):
        scale = _init_scale(graph, cert, sources, variables, name, memo, passes)
        if scale is not None and scale[0] and space.provable(scale[0], ()):
            out.append((scale[0], space.prove(scale[0], ())))
    return out


def bound_values(text: str) -> list[Fraction]:
    """The value at x* of each `ub` line's form."""
    lines = text.split("\n")
    forms = [entries(line.split()[1]) for line in lines if line.startswith("ub ")]
    if not forms:
        return []
    point = [Fraction(q) for q in next(line for line in lines if line.startswith("point ")).split()[1:]]
    return [sum((c * point[i] for i, c in form.items()), Fraction(0)) for form in forms]


def entries(text: str) -> dict[int, Fraction]:
    """The entries `sc.form_text` wrote."""
    return {} if text == "-" else {int(i): Fraction(q) for i, q in (e.split(":") for e in text.split(","))}


def redual(emitted: list[Emitted], accept: frozenset = frozenset()) -> list[Emitted]:
    """Re-solve over accepted rows, repeating downstream as earlier duals justify new pins."""
    if not core.available():
        return emitted
    previous = {}
    out = emitted.copy()
    while True:
        reports = check(out, accept)
        changed = False
        for k, report in enumerate(reports):
            if previous.get(k) != report.justified:
                previous[k] = report.justified
                new = _redual(out[k], report)
                changed |= new != out[k]
                out[k] = new
        if not changed or not any("\npin " in e.text for e in out[1:]):
            return out


def _redual(emitted: Emitted, report: Report) -> Emitted:
    """An untrusted choice of duals fixing justified pins and earlier targets bounded using accepted rows."""
    lines = emitted.text.split("\n")
    rows = [(entries(form), Fraction(b)) for _, b, form in (line.split() for line in lines if line.startswith("row "))]
    point = [Fraction(q) for q in next(line for line in lines if line.startswith("point ")).split()[1:]]
    keep = [r for r in range(len(rows)) if r not in report.rejected]
    kept = [rows[r] for r in keep]
    poly = Polyhedron(kept, len(emitted.variables))
    accepted = {i: q for i, q in emitted.solution.items() if emitted.variables[i] in report.justified}
    proved = {int(line.split()[1]) for line in lines if line.startswith("proof ")}
    out = []
    step = -1
    for line in lines:
        if not line.startswith("step "):
            out.append(line)
            continue
        step += 1
        _, target, form = line.split()
        t = int(target)
        if step in proved:
            out.append(line)
            continue
        try:
            z = bounding_dual(poly, accepted, {t: Fraction(1)})
        except Inexact:
            z = None
        if z is not None and dual_value(kept, z, {t: Fraction(1)}, point) <= point[t]:
            accepted[t] = point[t]
            form = sc.form_text({keep[r]: q for r, q in z.items()})
        out.append(f"step {t} {form}")
    return replace(emitted, text="\n".join(out))


def _decode(text: str) -> str:
    """One canonical percent-encoded field, after splitting the report into records."""
    value = untoken(text)
    if token(value) != text:
        raise core.CoreError("cert: malformed encoded field")
    return value


def _names(text: str) -> tuple[str, ...]:
    return () if text == "-" else tuple(_decode(n) for n in text.split(","))


DECIDED = frozenset({"decided"})      # a what-if accepting every decision of the engine's Python


def what_if_head(accept: frozenset) -> str:
    """The prefix of a what-if report's head (`Cert.report`)."""
    return f"what-if (accepted {'|'.join(map(token, sorted(accept)))}) " if accept else ""


def check(emitted: list[Emitted], accept: frozenset = frozenset()) -> list[Report]:
    """Check one derivation in solve order. A nonempty ``accept`` gives a what-if, never a verdict."""
    if not emitted:
        return []
    if not core.available():
        return [Report(accept, None, "", (), {e.variables[i]: UNAVAILABLE for i in e.solution}) for e in emitted]
    request = f"cert-whatif {'|'.join(sorted(accept))}" if accept else "cert"
    separator = "\nsolve\n"
    replies = core.ask(request + "\n" + separator.join(e.text for e in emitted)).split(separator)
    if len(replies) != len(emitted):
        raise core.CoreError(f"cert: {len(replies)} reports for {len(emitted)} solves")
    try:
        return [_report(e, accept, reply) for e, reply in zip(emitted, replies)]
    except (ValueError, KeyError, ZeroDivisionError) as error:
        raise core.CoreError("cert: malformed report") from error


def _report(emitted: Emitted, accept: frozenset, reply: str) -> Report:
    """Bind the reply to its solve, mode, exponents and values."""
    head, assume, *lines = reply.split("\n")
    prefix = what_if_head(accept)
    header = re.fullmatch(re.escape(prefix) + r"rows ([0-9]+) ([0-9]+) graph (\S+)", head)
    if not header or not assume.startswith("assume "):
        raise core.CoreError(f"cert: malformed header or another mode than {prefix or 'strict'}")
    justified, total, bound = header.groups()
    if bound != emitted.bound_digest:
        raise core.CoreError(f"cert: the core read bound lines of digest {bound}, not the derivation's")
    targets = {str(i): emitted.variables[i] for i in emitted.solution}
    stated, indep, limit, covered, rejected, blocked = [], None, {}, None, {}, []
    verdicts, certified, reads, fragment, pins, given, justified_pins, bounds = {}, {}, {}, {}, {}, {}, {}, []
    values = bound_values(emitted.text)
    step = 0
    rational = re.compile(r"-?[0-9]+(?:/[1-9][0-9]*)?")

    def inputs(text: str) -> tuple:
        """The given exponents a verdict echoes (`Solved.givens`) and their values."""
        return () if text == "-" else tuple((targets[i], Fraction(q)) for i, q in (e.split(":") for e in text.split(",")))

    def next_pass(name: str) -> bool:
        return indep is not None and len(limit) < len(PASSES) and name == PASSES[len(limit)]

    for line in lines:
        fields = line.split(" ")
        match fields if all(fields) else []:
            case ["stated", name, *_] if indep is None:     # for the whole derivation or one op
                if (premise := _decode(name)) not in stated:
                    stated.append(premise)
                continue
            case ["indep", names] if indep is None:
                indep = _names(names)
                continue
            case ["limit", name, "-", why] if next_pass(name):                                 # none, and why
                limit[name] = ((), None, _decode(why))
                continue
            case ["limit", ("forward" | "gradient") as name, names, why] if next_pass(name) and names != "-":
                limit[name] = (_names(names), None, _decode(why))
                continue
            case ["limit", "backward" as name, names, bound] if (
                    next_pass(name) and names != "-" and re.fullmatch(r"[0-9]+", bound)):   # its outputs and bound
                limit[name] = (_names(names), int(bound), "")
                continue
            case ["covered", names] if len(limit) == len(PASSES) and covered is None:
                covered = _names(names)
                continue
            case ["rejected", i, why] if i.isdecimal() and int(i) < int(total) and int(i) not in rejected:
                rejected[int(i)] = _decode(why)
                continue
            case ["blocker", target, family, ("open" | "refused") as state]:
                blocked.append((targets[target], (_decode(family), state == "open")))
                continue
            case ["ub", j, "uncertified:", why] if j == str(len(bounds)):
                bounds.append(BoundVerdict("uncertified: " + _decode(why)))
                continue
            case ["ub", j, "certified", value, ("fragment" | "syntactic"), claims, premises, fixed, held] if (
                    j == str(len(bounds)) and len(bounds) < len(values) and rational.fullmatch(value)):
                if Fraction(value) != values[len(bounds)]:
                    raise core.CoreError(f"cert: bound {j} certified at {value}, not the engine's value of its form")
                bounds.append(BoundVerdict("certified", Fraction(value), _names(claims), _names(premises),
                                           tuple(targets[i] for i in _names(fixed)), inputs(held)))
                continue
            case [kind, target, "uncertified:", why] if kind in ("pin", str(step)):
                verdict = "uncertified: " + _decode(why)
            case ["pin" as kind, target, "certified", value, ("given" | "product") as how] if rational.fullmatch(value):
                justified_pins[targets[target]] = how
                verdict = "given" if how == "given" else "certified"
            case [kind, target, "certified", value, ("fragment" | "syntactic") as frag, claims, premises, fixed, held] \
                    if kind == str(step) and rational.fullmatch(value):
                variable = targets[target]
                reads[variable] = _names(claims), _names(premises)
                fragment[variable] = frag == "fragment"
                pins[variable] = tuple(targets[i] for i in _names(fixed))
                given[variable] = inputs(held)
                verdict = "certified"
            case _:
                raise core.CoreError("cert: malformed report line")
        variable = targets[target]
        if variable in verdicts:
            raise core.CoreError(f"cert: two verdicts of variable {target}")
        verdicts[variable] = verdict
        if not verdict.startswith("uncertified"):
            # `certified_unique`: the core's value is the bound problem's only lex maximum; the engine must ship it
            if Fraction(value) != emitted.solution[int(target)]:
                expected = emitted.solution[int(target)]
                raise core.CoreError(f"cert: {variable} certified at {value}, the engine's is {expected}")
            certified[variable] = Fraction(value)
        if kind != "pin":
            step += 1
    if covered is None or int(justified) + len(rejected) != int(total):
        raise core.CoreError("cert: missing coverage or inconsistent row counts")
    if set(verdicts) != set(targets.values()):
        raise core.CoreError("cert: verdicts not of exactly the exponents the solve solved or pinned")
    if len(bounds) != len(values):
        raise core.CoreError("cert: verdicts not of exactly the upper bounds the solve states")
    if (route := limit["backward"][1]) is not None and (route >= len(bounds) or bounds[route].verdict != "certified"):
        raise core.CoreError(f"cert: the backward route's bound {route} is not certified")
    uncertified = {v for v, verdict in verdicts.items() if verdict.startswith("uncertified")}
    blockers = dict(blocked)
    if len(blocked) != len(blockers) or blockers.keys() != uncertified:
        raise core.CoreError("cert: blocker lines not one per uncertified exponent")
    return Report(accept, (int(justified), int(total)), _decode(assume.removeprefix("assume ")), tuple(stated),
                  verdicts, rejected, reads, fragment, blockers, covered, indep, limit, pins, justified_pins, given,
                  certified, tuple(bounds))
