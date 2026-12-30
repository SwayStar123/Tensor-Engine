"""Derivation certificates: each final solve of a derivation written over
the derivation's graph IR with what justifies every LP row, for the verified core's checker
(`formal/TensorEngine/Core/Chain.lean`) to report each solved exponent certified or uncertified with its first rejected
row, including exponents pinned to inputs or to products of earlier solves.

The bound lines (`op`: each op's fields, inputs, output, stream, factor, own-change budget, rank in the lex order's
op order, whether its parameter is trained, the noise channel it injects and any trainer bank powers; `stream`: the
repeated blocks and their counts; `counts`: other size sources; `var`: the LP variables' numbering; axis and ray rates,
assumptions, each parameter's transform descriptor (`xf`, whose update structure and rank the core decides), step
reading (`sx`) and step premises (`sstated`), pins, x* (`point`), given values and premises) are the trusted boundary:
the core reports their SHA-256 and `check` refuses a report of other lines, of the other mode, of other exponents than
the solve's or of a value other than the engine's. The lex order is the core's, from the graph (`Cert.objective`): no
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
from numbers import Rational
from operator import index
from typing import TYPE_CHECKING

from . import core, measurable, overlap, primitives, rule_memo, rules, solve
from .assumptions import GAUSSIAN_INIT_DRAWS, Assumptions, Decision, ExactRank
from .claims import solver_certificates as sc
from .defn import memo, normalise, reads, term
from .defn.memo import term_for
from .defn.scalar import guarded, machine_epsilon
from .defn.structure import op_position_moves
from .exponents import ONE, Affine, Mono, Var, is_envelope, is_mono, ray_label
from .graph import Count, Dim, Op, Reduction, StorageOrder
from .lp import Inexact, Polyhedron, bounding_dual, dual_value
from .objectives import seed as objective_seed
from .onset import gradient_cuts, gradient_reach, zero_at_init, zero_init_params
from .param_geometry import is_lookup_input, sequence_uses
from .primitives.base import PARAM, backward_cuts, sign_symmetric_draw, unknown_value
from .physical_layout import expanded
from .provenance import local_sources
from .roles import blocks, stream_maps
from .rulecheck_fields import Along, assumption_fields, deviations, group, mono, monos, op_fields, opt, param_fields, token, untoken
from .uniqueness import Space

if TYPE_CHECKING:
    from torch.nn import Module
    from .frontend import Traced
    from .sde import TrainingScale
    from .setup_plan import Groups

UNAVAILABLE = "uncertified (core unavailable)"
PASSES = ("forward", "backward", "gradient")    # the master theorem routes: init rows per pass, op-output cotangents
BOUND = ("op ", "stream ", "counts ", "var ", "axis ", "assume ", "xf ", "sx ", "sstated ", "pin ", "point ", "given ",
         "stated ", "decided ")
STEP_KINDS = ("grad", "lr", "eps", "wd")     # the step coefficients a certificate states (`coef` lines, `Core/StepCoef.lean`)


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
    alignment (`aas`), the enabled desiderata (`ds`) and the earliest-layer reads (`el`, `Core/DepthRead.lean`)."""
    fields = {**assumption_fields(a, None, enc),
              "aas": "|".join(f"{token(n)}>{how}" for n, how in a.activation_alignments) or "-",
              "ds": "|".join(a.desiderata) or "-", "el": "|".join(token(n) for n in a.earliest) or "-"}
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
    c = p.init_constant
    if not isinstance(c, (Rational, float)) or (isinstance(c, float) and not math.isfinite(c)):
        return "-"
    return str(Fraction(c))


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


def node_fields(graph, op: Op, zero: bool, enc: Along | None = None, bounded: bool = False) -> dict[str, str]:
    """The fields of ``op`` the core's forward decisions read (`Core/Dependence.lean`'s `Node`, `Core/Overlap.lean`'s
    `Data`; `graph_lines` describes them): inputs and their declared encodings, output, stream (`-`: none), its term's
    program (`prog`: the core decides from it whether the output is exactly zero, the input it equals at init
    (`Core/ScalarInit.lean`) and its summed coordinates' input slots (`Core/ScalarSums.lean`); without a term, whether
    its output is exactly zero), its parameter a sign-symmetric draw (`draw`) or of unknown value (`unk`:
    `Core/Product.lean`'s trusted flag) and every coordinate it sums over parameter-indexed, its valued term (`vt`: the
    core derives its slice and joint carries, `Core/SliceParity.lean`; given ``enc``, its labels' sizes `vd`) and its
    overlap carries (``bounded``: `overlap.fields`')."""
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
            "grp": group(op), **normalise.room_fields(op, graph), "mv": _moves(op),
            **overlap.fields(op, enc, bounded)}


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


def _packs(graph, labels, wire):
    """Physical extent and the indices of its logical factors. A count is not an extent."""
    indices = {lab: i for i, lab in enumerate(wire)}
    for lab in labels:
        if not lab.packed:
            continue
        extent = lab.dim if lab.extent == "infer" else lab.extent
        parts = extent[1:] if isinstance(extent, tuple) and extent[:1] == ("mul",) else (extent,)
        physical = ";".join(f"#{x}" if type(x) is int else _size_source(graph, x) for x in parts)
        digits = ";".join(str(indices.get(u, "_")) for u in lab.packed)
        yield f"{token(lab.name)}>{physical}>{digits}"


def _label_size(graph, lab):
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
    return ONE if isinstance(extent, int) else extent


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
    # The wire has no sort for storage labels.
    valued = None if defn is None or any(lab.sort == term.STORAGE for lab in labels) else reads.valued(op, defn)
    fields = {"vt": "-" if valued is None else token(valued[0])}
    if graph is not None:
        fields["vd"] = "-" if valued is None else ";".join(
            _size_source(graph, _label_size(graph, lab)) for lab in valued[1])
        fields["vp"] = "-" if valued is None else "|".join(_packs(graph, labels, valued[1])) or "-"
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
        if op.param is not None:
            yield f"{out} uses", op.attrs["uses"]
        # OpInfo's dimension-valued counts. The reduction domain has its own factors in vs.
        for key, value in op.attrs.items():
            if isinstance(value, Dim) and key != "over":
                yield f"{out} {key}", value
        for d in primitives.of(op).target_dims(op):
            yield f"{out} target {d.name}", d
        if op.param is not None:
            for d in op.param.group_dims:
                yield f"{out} group {d.name}", d
        defn = term_for(primitives.of(op), op)
        if defn is None:
            continue
        for lab in _labels(defn):
            if isinstance(lab.extent, tuple):
                for leaf in _count_leaves(graph, lab.extent, seen):
                    yield f"{out} {lab.name} extent", leaf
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
    if type(value) not in (int, float, Fraction) or (isinstance(value, float) and not math.isfinite(value)):
        return "_"
    return str(Fraction(value))


def _fan_fields(op: Op, reads: dict[str, str] | None, graph, axes: str) -> dict[str, str]:
    """Bind storage dimensions before orientation, multiplication or projection onto a ray."""
    if op.param is None or not primitives.of(op).applies_matrix(op):
        return {}
    from .param_geometry import sequence_uses
    count = graph.base_uses.get(op.output.name, 0) * graph.step_batch
    return {"tokenCount": str(count or 0), "tokenPowers": core.family_powers(sequence_uses(op)), "familyAxes": axes,
            "detached": str(int(bool(op.attrs.get("parameter_detached")))), "depthTied": str(int(op.param.depth_tied)),
            "fanRows": core.fan_side(op.param.out_dims), "fanCols": core.fan_side(op.param.in_dims),
            "weightRead": "_" if reads is None else str(int(op.param.name in reads))}


def _storage_fields(op: Op) -> dict[str, str]:
    """Raw storage and the literal order of a permutation. A general map's axis
    lineage is not its executed coordinate map and cannot supply this field."""
    if op.param is None:
        return {}
    view = op.attrs.get("parameter_map")
    order = view.apply.order if view is not None and type(view.apply) is StorageOrder else ()
    return {"ball": str(int(op.param.ball is not None)), "groups": str(len(op.param.group_dims)),
            "pview": str(int(view is not None)), "rawOrder": ",".join(map(str, order)) or "-",
            "reused": str(int(op.param.tied)), "execTranspose": str(int(bool(op.attrs.get("execution_transpose"))))}


@dataclass(frozen=True)
class Trainer:
    """Stock training at the trace base (AdamCompile's n=1). A batch is either the repeated batch-major
    (ids, targets) or a description of a changing source. A schedule gives one multiplier per step;
    None means a constant rate. Scheduled AdamW accepts repeated batches or Order streams of fixed-vocabulary windows."""
    traced: Traced
    model: Module
    groups: Groups
    training: TrainingScale | None
    confirmed: frozenset[str]
    steps: int
    seq: int
    batch: tuple[list[int], list[int]] | str
    schedule: tuple[float, ...] | None
    clip: float | None
    hold_betas: bool

    def wire(self, d, optimizer, rules) -> tuple[str, dict[str, dict[str, str]]]:
        from .parameterization import factor_branches
        from .sde import base_of
        from .setup_plan import Multipliers, setup_plan

        if (self.traced.graph is not d.source or self.groups.optimizer is not optimizer
                or d.row_steps is None or d.row_steps[0] is not optimizer):
            raise ValueError("the trainer must use the derivation's trace and optimizer")
        if not self.groups.stock or self.groups.base_weight_decay is None:
            raise ValueError("trainer wire needs stock groups and explicit weight decay")
        plan = setup_plan(self.traced, self.model, rules, self.traced.bases, init=True, groups=self.groups,
                          multipliers=Multipliers(d.factors, factor_branches(d), d, self.seq), confirmed=self.confirmed)
        starts = {key: (law, Fraction(value)) for key, law, value in plan.init}
        fields = {}
        clock = None
        for group in plan.groups:
            key = group["name"]
            name = self.traced.engine_name(key)
            if name in fields or key not in starts or "betas" not in group or "eps" not in group:
                raise ValueError(f"{name}: need one initialized group with both betas and eps")
            r = d.params[name]
            transform = optimizer.transform_for(r.param, r.geometry)
            betas = base_of(self.groups.base_betas, name, "base_betas") if self.hold_betas else group["betas"]
            clocks = ":".join(str(Fraction(b)) for b in betas)
            if clock is None:  # proposed common form and betas; the compiler compares every group
                clock = f"{transform.step_form}:{clocks}"
            law, init = starts[key]
            # W = s n^a Z. A constant gain starts at init in Z itself; only draws are standardized.
            s = init if law == "normal" else 1
            mu = Fraction(plan.parameter_multipliers.get(key, 1))
            lr, eps, wd = (Fraction(group[k]) for k in ("lr", "eps", "weight_decay"))
            flags = (transform.plain_step, transform.bias_corrected, transform.second_moment_bias_corrected,
                     rules[name].gradient_coupled_l2)
            step = ":".join([str(transform.step_form), *(str(int(b)) for b in flags)])
            fields[name] = dict(adInit=law, adBetas=clocks, adStep=step, adBase=f"{init}:{lr}:{eps}:{wd}",
                                adGauge=f"{s}:{mu}", adGroup=f"{init * mu}:{lr / s}:{eps * s}", adDecay=str(wd * s))
        if clock is None:
            raise ValueError("no optimizer groups for the trainer")
        if isinstance(self.batch, str):
            source, x, y = token(self.batch), "-", "-"
        else:
            source = "-"
            x, y = (",".join(str(index(v)) for v in row) for row in self.batch)
        schedule = "-"
        if self.schedule is not None:
            if len(self.schedule) != self.steps:
                raise ValueError("the schedule must supply one lr multiplier per step")
            schedule = ",".join(str(Fraction(rate)) for rate in self.schedule)
        clip = "-" if self.clip is None else str(Fraction(self.clip))
        run = f"{clock}:{index(self.steps)}:{index(self.seq)}:{x}:{y}"
        # Execution premises are bound, but never available as proof premises for coefficient credit.
        setup = "|".join(dict.fromkeys(token(p.line) for p in plan.stated)) or "-"
        return f" adRun={run} adBatch={source} adSchedule={schedule} adClip={clip} adSetup={setup}", fields


def _floor_policy(traced: Traced, op: Op) -> str:
    """Bind all probe observations in trace order, with the expected number from the builds."""
    count = len(traced.forward.probes.models) if traced.forward is not None else 0
    rows = [str(count)]
    for point, eps, src, gain, out, device in traced.rms_probes.get(op.output.name, ()):
        coords = ",".join(str(Fraction(x)) for x in point)
        mode = "runtime" if eps is None else str(Fraction(eps))
        dtypes = ["-" if t is None else str(t).removeprefix("torch.") for t in (src, gain, out)]
        rows.append(":".join([coords, mode, *dtypes, device]))
    return ";".join(rows)


def _trainer_fields(d, op, groups, enc, traced):
    fields = {}
    if op.param is not None and op.param.name in groups:
        fields = groups[op.param.name].copy()
        sigma = d.params[op.param.name].sigma
        factor = d.factors[op.output.name] if op.is_free_scale else op.factor if op.has_factor else Mono()
        # The effective init carries n^(-r), independently of the storage gauge.
        divisor = "_" if sigma is None else -sigma.at(enc.weights) - factor.at(enc.weights)
        fields["adGauge"] += f":{divisor}"
        if is_lookup_input(op.inputs[0]):
            options = op.attrs.get("embedding", {})
            pad = options.get("padding_idx")
            freq = int(options.get("scale_grad_by_freq", False))
            sparse = int(op.output.name in traced.sparse_lookups)
            fields["adLookup"] = f"scatter:{'-' if pad is None else index(pad)}:{freq}:{sparse}"
    if op.output in d.graph.objectives:
        obj = d.graph.objectives[op.output]
        fields["adReduction"] = f"{obj.features}:{obj.positions}:{obj.batch}"
    defn = term_for(primitives.of(op), op)
    # GraphModel.factor at the trace base: a fixed monomial evaluates to one; the
    # fused literal (including the forward's SDPA scale) is separate. Never default a free factor.
    if (op.param is None and op.has_factor and not op.is_free_scale and defn is not None
            and any(isinstance(t, term.Fac) for t in term.walk(defn.out))):
        fields["adFactor"] = str(Fraction(op.attrs.get("base_factor", 1.0)))
    projection = normalise.parts(defn.out) if defn is not None else None
    if projection:
        *_, floor, clamp = projection
        # The dtype default is a positive constant, not the trace dtype's epsilon.
        if not clamp and floor.value is not None:
            fields["adFloorPolicy"] = _floor_policy(traced, op)
            if floor.value is machine_epsilon:
                fields["adFloor"] = "runtime"
            else:
                fields["adFloor"] = "unbound" if callable(floor.value) else str(Fraction(floor.value))
    return fields


@memo.scope()
def graph_lines(d, variables: list, enc: Along, zero_params: frozenset[str], zeros: dict[str, bool],
                groups=None, trainer: Trainer | None = None) -> list[str]:
    """Bound graph IR (`Core/CertData.lean`'s `op`, `counts`, `stream` and `var` lines): per op the fields the core's decisions
    read (`Core/{Coherence,Slices,Overlap,Gradient,NetsorLimit}.lean`; each key names its source where set; `vt` is the
    op's valued term, `factorBase` its scalar, `factorNorm` the number of labels normalizing its free factor,
    and `vd` its labels' sizes, which `Core/NetsorTermCompile.lean` compiles, trusted like `law`; `ord`
    its rank in `Graph.canonical_ops`, the op order of the lex order the core derives), then each repeated block and each
    LP variable's kind and owner."""
    lines = []
    graph, a = d.graph, d.assumptions
    axes = ",".join(map(token, sorted(graph.scaling_axes | d.solve_axes))) or "-"
    weight_reads = None if a.weight_reads is None else dict(a.weight_reads)
    rank = {id(op): k for k, op in enumerate(graph.canonical_ops())}
    maps, mapped = stream_maps(graph), graph.fixed_inits
    gradients, live_uses = gradient_reach(graph)
    ignored, cuts = gradient_cuts(graph)
    inputs, own = solve.copy_cut_sites(graph, a)
    from .onset import feedback_outputs
    feedback = {t for t in feedback_outputs(graph) if t.name in gradients}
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
                "seed": enc(objective_seed(graph, op.output)) if op.output.name in losses else "_",
                **({"feedback": "1"} if op.output in feedback else {}),
                **(dict(ign="1" if op.output.name in ignored else "0",
                        cut=";".join("p" if s == PARAM else str(s) for s in sorted(cuts[op.output.name], key=str)) or "-")
                   if defn is not None else
                   dict(sends=";".join("0" if stopped or op.output.name not in gradients else "1"
                                       for stopped in backward_cuts(op)[0]) or "-",
                        live="1" if op.output.name in live_uses else "0")),
                "csum": "1" if op.output.name in inputs else "0",
                "osum": "1" if op.output.name in own else "0",
                "law": law, **({"constStart": _const_start(op.param)} if law == "const" else {}),
                **_fan_fields(op, weight_reads, graph, axes),
                **_storage_fields(op),
                **dict(zip(("lossLaw", "lossDim"), _loss_law(graph, op))),
                "ord": str(rank[id(op)]),
                "tr": "0" if op.param is not None and not op.param.trainable else "1",
                "noise": primitives.of(op).noise_channel(op) or "-"}
        # its declared depth, not `vocabulary.attr`'s earliest-layer read: the core checks that (`Core/DepthRead.lean`)
        fields = {**head, **op_fields(op, a, enc), "depth": opt(op.attrs.get("depth"), enc), **lookup_counts(op, enc)}
        if op.param is not None:
            # GraphModel.factor: the fused literal at this use, independent of
            # the monomial, storage gauge and initialization. Absent means identity.
            fields["adUse"] = str(Fraction(op.attrs.get("base_factor", 1.0)))
        if trainer is not None:
            fields.update(_trainer_fields(d, op, groups, enc, trainer.traced))
        lines.append(f"op {i} " + " ".join(f"{k}={v}" for k, v in fields.items()))
    lines.append(_count_line(graph))
    lines += stream_lines(graph)
    lines += [f"var {i} {v.kind} {token(v.owner)}" for i, v in enumerate(variables)]
    return lines


def lookup_counts(op, enc) -> dict:
    """A lookup's counts the core decides its `read_share` from (`Cert.lookupShare`): the ids it reaches (its computed
    ids' count, else the table's contracted side, never the input's prefix copies) and an example's uses."""
    if op.param is None or not is_lookup_input(op.inputs[0]):
        return {}
    t, p = op.inputs[0], op.param
    ids = t.ids.count if t.ids is not None else p.fan_out if op.attrs.get("transpose") else p.fan_in
    return {"lookup_ids": mono(ids, enc), "lookup_uses": mono(sequence_uses(op), enc)}


@memo.scope()
def overlap_lines(graph, zero: frozenset[str], bounded: frozenset[str] = frozenset()) -> list[str]:
    """The bound lines the core's overlap decision reads (`Core/Overlap.lean`, the `overlap` request) for a graph whose
    parameters ``zero`` are zero at init (`onset.zero_at_init`): each op's `node_fields` and parameter, the repeated
    blocks, and a `sigma` variable for every other parameter; the lookups named in ``bounded`` at their premise-free
    collision (`overlap.premises`)."""
    zero_params, zeros = zero_at_init(graph, zero)
    lines = [f"op {i} " + " ".join(f"{k}={v}" for k, v in {
        **node_fields(graph, op, zeros[op.output.name], bounded=op.output.name in bounded), "kind": op.kind,
        "law": _law(op, zero_params),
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
    each exponent the solve solved or pinned (by index) and of each step coefficient it states (by kind and
    parameter); ``appended``: the trailing rows `relaxed` listed (the solve's own come first)."""
    text: str
    variables: list
    bound_digest: str
    solution: dict
    steps: dict = field(default_factory=dict)
    appended: int = 0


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
    # per stated step coefficient (kind, parameter): its verdict, a certified one's (claims, premises, variables read),
    # an uncertified one's (family, whether a what-if may accept it)
    steps: dict = field(default_factory=dict)
    step_reads: dict = field(default_factory=dict)
    step_blockers: dict = field(default_factory=dict)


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


def _premise_lines(d, members=None) -> list[str]:
    """The `stated` lines: a premise stated at an op (`Derivation.stated_at`) is stated for those ops, one only a
    parameter's set holds (`Derivation.param_stated`) for that parameter's uses, a premise on the whole model
    (`Stated.whole`) and any other for the whole derivation, with explicit directions for conditional members."""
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
    # Site-only face disclosures never permit fallback, even on a sampled direction.
    sites = d._face_obligations()
    scopes.update((s, [sites[s.name]]) for s in every if s.name in sites)

    def line(s, out):
        if out is not None:
            return f"stated {token(s.name)} {token(out)}"
        if members and s.name in members:
            return f"stated {token(s.name)} on {members[s.name][0]}"
        return f"stated {token(s.name)}"

    return list(dict.fromkeys(line(s, out) for s in every for out in scopes.get(s, [None])))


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


def _axis(name: str) -> str:
    """A raw axis atom in both a solve and a scope (Cert.validAxis)."""
    if not name or any(ord(c) <= 32 or c in "$:,\x7f\x85\u2028\u2029" for c in name):
        raise ValueError(f"unrepresentable certificate axis {name!r}")
    return name


def _projection(label: str) -> str:
    """A Decided.ray (ray_label's escaped integer coordinates) as one escaped certificate monomial."""
    pairs = (item.split("=") for item in label.split(", "))
    rates = {_axis(untoken(axis)): int(q) for axis, q in pairs}
    if ray_label(rates) != label:
        raise ValueError(f"unrepresentable member ray {label!r}")
    return token(mono(Mono.from_dict(rates)))


def _member_scopes(d, lexes) -> dict[str, tuple[str, str]]:
    """One (permitted, failed) pair per ray-refuted member. Include refutations even off the returned
    solves; a structural failure is never qualified. Neither an unreported nor an undetermined ray permits use."""
    failed = {}
    for item in d.decided:
        if item.outcome is Decision.FAILED:
            failed.setdefault(item.name, set()).add(item.ray)
    if not any(None not in rays for rays in failed.values()):
        return {}
    members = {m.premise.name for family in d.assumptions.desiderata for m in solve._members(d.graph, d, family)}
    allowed = {name: set() for name, rays in failed.items() if name in members and None not in rays}
    if not allowed:
        return {}
    for lex in lexes:
        rates = sc._weights(lex)
        label = ray_label(rates)
        outcomes = d.desiderata_at(rates)
        for name, permits in allowed.items():
            if outcomes.get(name) == "failed":
                failed[name].add(label)
            elif outcomes.get(name) in ("open", "witnessed"):
                permits.add(label)

    def wire(labels):
        return "|".join(map(_projection, sorted(labels))) or "-"

    return {name: (wire(permits), wire(failed[name])) for name, permits in allowed.items()}


def decided_line(name: str, how: str, at: tuple[str, ...]) -> str:
    """A `decided` line, naming the ops it was decided at (none: every op)."""
    return f"decided {token(name)} {token(how)}" + (f" {','.join(map(token, at))}" if at else "")


def _decisions(d, members):
    """One binding per failed obligation, never weakened by a second decision."""
    emitted = set()
    for item in d.decided:
        if item.outcome is Decision.FAILED:
            if item.name not in emitted:
                emitted.add(item.name)
                yield item.name, "failed:" + members[item.name][1] if item.name in members else "failed", ()
        elif item.outcome is not Decision.UNDECIDED:
            yield item.name, _deciders(item.reason), item.at


def _step_lines(d, optimizer, rendered: dict, weights: dict) -> tuple[list[str], list[str], dict]:
    """The step coefficients along ``weights``. Bound: each parameter's step reading where its transform has one (`sx`:
    `Optimizer.step_reading`, then whether its step is sized at its run's peak gradient and its eps at another
    gradient than the stored one) and its rendered rule's premises, for its step coefficients only (`sstated`).
    Unbound: each rendered parameter's gradient and its lr, eps and weight decay in the multiplier-free gauge
    (`coef`; `-` where the engine states no one scale); those values by (kind, parameter). With a trainer, emit
    separately binds the lr, eps and decay powers as `adPowers` on each bank's op line."""
    bound, coefs, values = [], [], {}
    for name, rule in rendered.items():
        r = d.params.get(name)              # None: dropped or unreached (`Derivation.unstepped`), no scale stated
        if r is not None and r.mu is not None and (
                reading := optimizer.step_reading(r.param, r.geometry)) is not None:
            peak = optimizer.step_gradient(r) != r.grad
            sized = r.eps_gradient is not None and r.eps_gradient != r.grad
            bound.append(f"sx {token(name)} {reading} {int(peak)} {int(sized)}")
        bound += [f"sstated {token(s.name)} {token(name)}" for s in rule.assumes]
        grad = None if r is None else r.grad
        for kind, scale in zip(STEP_KINDS, (grad, rule.lr, rule.eps, rule.weight_decay)):
            one = isinstance(scale, Mono) or is_envelope(scale)
            values[kind, name] = scale.at(weights) if one else None
            coefs.append(f"coef {kind} {token(name)} {values[kind, name] if one else '-'}")
    return bound, coefs, values


def emit(run: Callable, optimizer=None, *, trainer: Trainer | None = None) -> tuple[object, list[Emitted]]:
    """The derivation ``run()`` returns and a certificate per final solve (`solver_certificates.capture`); with the
    ``optimizer`` it was derived for, each certificate also states the step coefficients (`_step_lines`).
    Gaussian substitution is scoped to compiled matrix programs. All solves bind the same whole-model premises
    (`Cert.obligations`), including the draw law if a compiled program needs it. A concrete `Trainer` also binds the
    setup and trajectory for the independent Adam compiler."""
    if trainer is not None and not core.available():
        raise core.CoreError("trainer emission refused: verified core unavailable")
    box = {}
    with solve.row_log(_record) as log:
        lexes = sc.capture(lambda: box.setdefault("d", run()), returned_only=True)
    for lex in lexes:
        for name in sc._weights(lex):
            _axis(name)
    derivation = box["d"]
    with rule_memo.scope():      # one memo over the rules the lines evaluate: each term built once, not per call
        _rank_source(derivation.assumptions)
        graph = derivation.graph
        # A synthetic grown call can share a requirement with the live delta only when
        # every solve records that call on the same symbolic update (solve._scales).
        shared = set(graph.ops) if lexes else set()
        for lex in lexes:
            recorded = log.builds[id(lex.rows)][2]
            shared.intersection_update(call.op for group in recorded.values() for call in group
                                       if call.direction == "delta" and call.channel == rules.Channel.SHARED
                                       and call.p is not None and call.p.sigma is not None
                                       and call.p.mu == call.p.grown == Affine.var(Var("mu", call.op.param.name)))
        for op in graph.ops:
            scales = None if op.param is None else derivation.scales[op.param.name]
            if primitives.of(op).variant_domain(op, scales, op in shared):
                raise solve.DerivationError(f"{op.output.name}: no certificate for a context-dependent forward domain")
        zero_params, zeros = zero_at_init(graph, zero_init_params(derivation))
        from .parameterization import parameterize        # cycle: parameterization imports this module's users
        training = None if trainer is None else trainer.training
        rendered = None if optimizer is None else parameterize(derivation, optimizer, training=training)
        trajectory, groups = ("", None) if trainer is None else trainer.wire(derivation, optimizer, rendered)
        # Builder scalars that change across probes while the graph keeps only their base values.
        unscaled = [] if trainer is None else [Mono.from_dict(r.law.exponents) for r in trainer.traced.unscaled]
        members = _member_scopes(derivation, lexes)
        stated = _premise_lines(derivation, members)
        decided = list(_decisions(derivation, members))
        passed = core.passes("\n".join(overlap_lines(graph, zero_params)))
        ops = {id(op): i for i, op in enumerate(graph.ops)}
        out = []
        program_law = False
        draws = f"stated {token(GAUSSIAN_INIT_DRAWS.name)}"
        for k, lex in enumerate(lexes):
            build = log.builds[id(lex.rows)]
            cert = sc.certify(lex, f"solve{k}")
            calls: dict[Call, int] = {}
            for made in build[2].values():
                for call in made:
                    calls.setdefault(call, len(calls))
            axis = lex.axis if isinstance(lex.axis, str) else "ray"
            weights = sc._weights(lex)
            enc = Along(axis, weights, {v: i for i, v in enumerate(lex.variables)})
            readings, coefs, step_values = ([], [], {}) if optimizer is None else _step_lines(
                derivation, optimizer, rendered, weights)
            # A proposed coefficient can be refused, yet its bank still trains. Bind the
            # renderer's powers to this solve on the op line, independently of any verdict.
            banks = None if groups is None else {
                name: dict(group, adPowers=":".join(
                    "-" if (q := step_values.get((kind, name))) is None else str(q)
                    for kind in ("lr", "eps", "wd")))
                for name, group in groups.items()}
            lines = graph_lines(derivation, lex.variables, enc, zero_params, zeros, banks, trainer)
            binding = trajectory + f" adUnscaled={monos(unscaled, enc)}" if trainer is not None else ""
            ray = "" if isinstance(lex.axis, str) else " " + _raw_mono(Mono.from_dict(weights))
            lines += [f"axis {token(axis)}{ray}",
                      f"assume {_assume(derivation.assumptions, enc)}{binding}",
                      *(f"xf {token(n)} {d}" for n, d in derivation.assumptions.transforms)]
            lines += readings
            if isinstance(lex.axis, str):
                lines += _given(derivation, axis, enc.index)
            pins = [f"pin {i}" for i in cert.pins]
            premises = list(stated)
            premises += [decided_line(*item) for item in decided]
            point = "point " + " ".join(str(q) for q in cert.point)
            bound = digest(lines + pins + [point] + premises)
            lines += [f"row {b} {sc.form_text(form)}" for form, b in cert.rows[:cert.base_row_count]]
            lines += pins
            lines.append(point)
            tail = [f"call {ops[id(call.op)]} {call.direction} {_fields(call, enc)}" for call in calls]
            tail += [f"why {w}" for w in _whys(lex, cert, build, calls)]
            tail += coefs
            solution = {i: lex.solution[lex.variables[i]] for i in cert.pins + cert.order}

            space = Space(cert)
            steps, proofs = _bounds(cert, space)
            ubs = _upper_bounds(graph, cert, [source for _, _, source in build[1]], lex.variables, space, passed)
            ub_lines = [f"ub {sc.form_text(form)} " + " ".join(_proof_tokens(proof)) for form, proof in ubs]
            disjunctions = [f"disj {'|'.join(f'{b}@{sc.form_text(form)}' for form, b in alternatives)}"
                            for alternatives in cert.disjunctions]
            step_lines = [f"step {t} {sc.form_text(y)}" for t, y in steps]
            text = "\n".join(lines + step_lines + disjunctions + proofs + ub_lines + tail + premises)
            block = Emitted(text, list(lex.variables), bound, solution, step_values)
            if core.available() and GAUSSIAN_INIT_DRAWS not in derivation.stated:
                # Ask about the exact bound block, including the proposed premise, not a shape proxy.
                proposed = f"{text}\n{draws}"
                if core.ask("netsor-draws\n" + proposed) == "1":
                    program_law = True
            out.append(block)
    if program_law:
        out = [rebound(e, [*e.text.split("\n"), draws]) for e in out]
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
    """List the rows the core justifies in place of rejected ones, then re-solve over accepted rows, repeating
    downstream as earlier duals justify new pins."""
    if not core.available():
        return emitted
    previous = {}
    listed = relaxed(emitted)
    out = listed.copy()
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
            if all(a.text.count("\nproof ") == b.text.count("\nproof ") for a, b in zip(listed, out)):
                return out
            final = check(out, accept) if changed else reports
            return [_proofs_kept(a, b, r) for a, b, r in zip(listed, out, final)]


_DUAL_FAULT = re.compile(r"^uncertified: (lex step \d+: )?(row \d+: |the LP certificate does not check)")


def _proofs_kept(listed: Emitted, out: Emitted, report: Report) -> Emitted:
    """``out`` with each proof `_redual` replaced by duals restored where the duals do not check (`Verdict.blame`: a
    rejected row they weigh, or the LP); a target refused for another reason keeps them."""
    def proofs(e: Emitted) -> dict[int, str]:
        return {int(line.split()[1]): line for line in e.text.split("\n") if line.startswith("proof ")}

    lost = {k: line for k, line in proofs(listed).items() if k not in proofs(out)}
    steps = [line for line in listed.text.split("\n") if line.startswith("step ")]
    def target(k: int):
        return listed.variables[int(steps[k].split()[1])]

    restore = {k for k in lost if _DUAL_FAULT.match(report.verdicts.get(target(k), ""))}
    if not restore:
        return out
    lines, step = [], -1
    for line in out.text.split("\n"):
        if line.startswith("step "):
            step += 1
            line = steps[step] if step in restore else line
        lines.append(line)
    last = max(i for i, line in enumerate(lines) if line.startswith("step ") or line.startswith("proof "))
    lines[last + 1:last + 1] = [lost[k] for k in sorted(restore)]
    return replace(out, text="\n".join(lines))


def relaxed(emitted: list[Emitted]) -> list[Emitted]:
    """Each solve with the rows the core proposes (`Cert.relaxedRows`) listed after its own, the split alternatives its
    proofs weigh renumbered past them."""
    separator = "\nsolve\n"
    replies = core.ask("cert-relaxed\n" + separator.join(e.text for e in emitted)).split(separator)
    if len(replies) != len(emitted):
        raise core.CoreError(f"cert-relaxed: {len(replies)} replies for {len(emitted)} solves")
    return [_listed(e, [line.split(" ", 2) for line in reply.split("\n") if line]) for e, reply in zip(emitted, replies)]


def _listed(emitted: Emitted, proposed: list[list[str]]) -> Emitted:
    if not proposed:
        return emitted
    lines = emitted.text.split("\n")
    count = sum(line.startswith("row ") for line in lines)
    last = {kind: max(i for i, line in enumerate(lines) if line.startswith(kind)) for kind in ("row ", "why ")}

    def shifted(tokens: list[str]) -> list[str]:
        """A proof's tokens with each alternative row (index past the listed rows) moved past the proposed ones."""
        out = tokens[:]
        for i, t in enumerate(tokens[:-1]):
            if t in ("L", "E"):
                dual = {r + len(proposed) if r >= count else r: q for r, q in entries(tokens[i + 1]).items()}
                out[i + 1] = sc.form_text(dual)
        return out

    out = []
    for i, line in enumerate(lines):
        head, _, rest = line.partition(" ")
        if head == "proof":
            k, _, tokens = rest.partition(" ")
            line = " ".join(["proof", k, *shifted(tokens.split(" "))])
        elif head == "ub":
            form, _, tokens = rest.partition(" ")
            line = " ".join(["ub", form, *shifted(tokens.split(" "))])
        out.append(line)
        if i == last["row "]:
            out += [f"row {b} {form}" for b, form, _ in proposed]
        if i == last["why "]:
            out += [f"why {w}" for _, _, w in proposed]
    return replace(emitted, text="\n".join(out), appended=emitted.appended + len(proposed))


def _redual(emitted: Emitted, report: Report) -> Emitted:
    """An untrusted choice of duals fixing justified pins and earlier targets bounded using accepted rows, the solve's
    own before any `relaxed` appended; a proof of a target the core did not certify gives way to duals where they
    bound it (`_proofs_kept` restores it where they do not certify it)."""
    lines = emitted.text.split("\n")
    rows = [(entries(form), Fraction(b)) for _, b, form in (line.split() for line in lines if line.startswith("row "))]
    point = [Fraction(q) for q in next(line for line in lines if line.startswith("point ")).split()[1:]]
    own = len(rows) - emitted.appended
    keeps = [[r for r in range(n) if r not in report.rejected] for n in (own, len(rows))]
    polys = [Polyhedron([rows[r] for r in keep], len(emitted.variables)) for keep in keeps]
    accepted = {i: q for i, q in emitted.solution.items() if emitted.variables[i] in report.justified}
    proved = {int(line.split()[1]) for line in lines if line.startswith("proof ")}
    certified = {v for v, verdict in report.verdicts.items() if verdict == "certified"}
    out = []
    dropped = set()
    step = -1
    for line in lines:
        if not line.startswith("step "):
            out.append(line)
            continue
        step += 1
        _, target, form = line.split()
        t = int(target)
        if step in proved and emitted.variables[t] in certified:
            out.append(line)
            continue
        bound = next(((keep, z) for keep, poly in zip(keeps, polys)
                      if (z := _bounding(poly, accepted, t, [rows[r] for r in keep], point)) is not None), None)
        if bound is not None:
            keep, z = bound
            accepted[t] = point[t]
            form = sc.form_text({keep[r]: q for r, q in z.items()})
            if step in proved:
                dropped.add(step)
        out.append(f"step {t} {form}")
    out = [line for line in out if not (line.startswith("proof ") and int(line.split()[1]) in dropped)]
    return replace(emitted, text="\n".join(out))


def _bounding(poly: Polyhedron, fixed: dict, t: int, rows: list, point: list) -> dict | None:
    """Duals bounding target ``t`` by its value at ``point`` over ``rows`` with ``fixed`` held, if any."""
    try:
        z = bounding_dual(poly, fixed, {t: Fraction(1)})
    except Inexact:
        return None
    return z if z is not None and dual_value(rows, z, {t: Fraction(1)}, point) <= point[t] else None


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
        return [Report(accept, None, "", (), {e.variables[i]: UNAVAILABLE for i in e.solution},
                       steps=dict.fromkeys(e.steps, UNAVAILABLE)) for e in emitted]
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
    steps, step_reads, step_blockers = {}, {}, {}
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
            case ["coef", kind, name, "uncertified:", why] if (key := (kind, _decode(name))) not in steps:
                steps[key] = "uncertified: " + _decode(why)
                continue
            case ["coef", kind, name, "certified", value, claims, premises, read] if (
                    (key := (kind, _decode(name))) not in steps and rational.fullmatch(value)):
                if Fraction(value) != emitted.steps.get(key):
                    raise core.CoreError(f"cert: {kind} of {key[1]} certified at {value}, not the engine's value")
                steps[key] = "certified"
                step_reads[key] = (_names(claims), _names(premises), tuple(targets.get(i, i) for i in _names(read)))
                continue
            case ["cblocker", kind, name, family, ("open" | "refused") as state] if (
                    (kind, _decode(name)) not in step_blockers):
                step_blockers[kind, _decode(name)] = (_decode(family), state == "open")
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
    if steps.keys() != emitted.steps.keys():
        raise core.CoreError("cert: verdicts not of exactly the step coefficients the solve states")
    if step_blockers.keys() != {key for key, verdict in steps.items() if verdict != "certified"}:
        raise core.CoreError("cert: step blocker lines not one per uncertified step coefficient")
    return Report(accept, (int(justified), int(total)), _decode(assume.removeprefix("assume ")), tuple(stated),
                  verdicts, rejected, reads, fragment, blockers, covered, indep, limit, pins, justified_pins, given,
                  certified, tuple(bounds), steps, step_reads, step_blockers)
