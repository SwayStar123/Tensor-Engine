"""Derivation certificates (`docs/research/derivation_certificates.md`): each final solve of a derivation written over
the derivation's graph IR with what justifies every LP row, for the verified core's checker
(`formal/TensorEngine/Core/Cert.lean`) to report each solved exponent certified or uncertified with its first rejected
row, and each pinned one uncertified.

The bound lines (`op`: each op's fields, inputs, output, stream, factor and own-change budget; `var`: each LP
variable's kind and owner; the axis and a ray's rates, the assumptions, each parameter's transform descriptor (`xf`,
whose update structure and rank the core decides), the lex order, the pins, the stated and decided premises) are the
trusted boundary: the core reports their SHA-256 and `check` refuses a report of other lines, of the other mode, of
other exponents than the solve's, or a certified value other than the engine's. The core rebuilds from them the rows
the recipe imposes (`op` lines carry `unit`, `mapped` and `split` for it). Every rule call `solve.row_log` logs while the LP is
built is written as the engine made it (its context snapshot at call time); the core takes the op fields, factor and unknowns from the graph lines, not from the call, and
refuses a call that leaves out a change or sets what the engine decides. Rows are attributed as the log records them
(`solve.RowSource`); a row the certificate cannot justify is written with the reason. The certificate states every
premise `Derivation.stated` and `param_stated` list and the premises the engine decided; which claim rests on which
premise is the core's own table (`Generated/Rests.lean`, per-op premises by family)."""
from __future__ import annotations

import hashlib
import re
from collections.abc import Callable
from dataclasses import dataclass, field, replace
from fractions import Fraction
from urllib.parse import quote, unquote

from . import core, primitives, rules, solve
from .assumptions import Assumptions, Decision, ExactRank
from .claims import solver_certificates as sc
from .exponents import Mono
from .graph import Op
from .lp import Inexact, Polyhedron
from .onset import gradient_reach, zero_at_init
from .primitives.base import PARAM, backward_cuts, sign_symmetric_draw
from .provenance import local_sources, zero_params, zero_set
from .roles import blocks, stream_maps
from .rulecheck_fields import Along, assumption_fields, deviations, mono, monos, op_fields, param_fields, token

UNAVAILABLE = "uncertified (core unavailable)"
BOUND = ("op ", "var ", "axis ", "assume ", "xf ", "order ", "pin ", "stated ", "decided ")  # the bound lines' prefixes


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
              "deviation_axis": call.deviation_axis or "-",
              "deviations": deviations(call.op, call.deviations and list(call.deviations), enc)}
    if call.direction != "forward":
        fields["dxs"] = monos(call.dxs, enc)
    if call.tied:       # a tied update read as its copy deviation (`copies.trained_terms`): a decided field
        fields["tie"] = "1"
    return " ".join(f"{k}={v}" for k, v in fields.items())


def _assume(a: Assumptions, enc: Along) -> str:
    """The derivation's assumptions as the core reads them (`assume`): rulecheck fields, each op's own activation
    alignment (`aas`) and the enabled desiderata (`ds`)."""
    fields = {**assumption_fields(a, enc),
              "aas": "|".join(f"{token(n)}>{how}" for n, how in a.activation_alignments) or "-",
              "ds": "|".join(a.desiderata) or "-"}
    return " ".join(f"{k}={v}" for k, v in fields.items())


def _token(text: str) -> str:
    return quote(text, safe="")


def _form(entries: dict[int, Fraction]) -> str:
    return ",".join(f"{i}:{q}" for i, q in sorted(entries.items()) if q != 0) or "-"


def _deciders(reason: str) -> str:
    """The functions a `Decided` reason names (its backticked names), else the reason."""
    return ", ".join(dict.fromkeys(re.findall(r"`([^`]+)`", reason))) or reason


def _param_sums(op) -> bool:
    """Every coordinate ``op`` sums over has a parameter axis (`rules.summed_links`), and it sums over no count."""
    return (all(any(end[0] == "param" for end in ends) for ends in rules.summed_links(op))
            and not primitives.of(op).count_dims(op))


def _coherence_sums(op) -> tuple:
    """The dims an `Assumptions.init_coherent` entry of ``op`` can name: those it sums over (`rules.summed_dims`), its
    counts (`Primitive.coherence_count_dims`) and its copy axes (`Primitive.copy_axes`)."""
    prim = primitives.of(op)
    copies = tuple(op.output.dims[k] for k in prim.copy_axes(op, repeated=True))
    return rules.summed_dims(op) + prim.coherence_count_dims(op) + copies


def _producer_sums(op) -> list[str]:
    """Per input: every coordinate ``op`` sums over (`rules.summed_links`; no count, averaged or unanchored sum) is, on
    that input, an output dim of its producer's parameter (`Param.out_dims`)."""
    links = rules.summed_links(op)
    plain = bool(links) and len(rules.summed_dims(op)) == len(links) and not primitives.of(op).count_dims(op)
    out = []
    for i, x in enumerate(op.inputs):
        p = None if x.producer is None else x.producer.param
        out.append("1" if plain and p is not None and all(
            any(end[:2] == ("in", i) and x.dims[end[2]] in p.out_dims for end in ends) for ends in links) else "0")
    return out


def _carried(graph) -> dict[str, tuple[list[str], str]]:
    """Per stream entry (`roles.blocks`), the parameters its other layers' writes read (its block's not per-layer
    copies, `provenance.local_sources`) and the block output those writes are copies of."""
    out = {}
    for name, block in blocks(graph).items():
        params = {op.param.name for op in block.ops if op.param is not None}
        out[name] = sorted(params - local_sources(graph, block)), block.output.name
    return out


def _zeros(derivation) -> set[str]:
    """The op outputs a forward sweep finds exactly zero at init, or whose parameter is (`onset.zero_at_init` at the
    derivation's zero set)."""
    graph = derivation.graph
    zero = zero_params(graph, zero_set(derivation))
    zeros = zero_at_init(graph, zero)[1]
    return {op.output.name for op in graph.ops
            if zeros.get(op.output.name) or op.param is not None and op.param.name in zero}


def graph_lines(graph, variables: list, enc: Along, a: Assumptions, zeros: set[str]) -> list[str]:
    """The graph IR the certificate binds (`Core/CertData.lean`'s `op` and `var` lines): each op's fields (`op_fields`
    under the derivation's assumptions), inputs, the operands its rules read past them (`rules.operands`), the inputs'
    declared encodings (`_`: none), output, stream (`-`: none), factor (`_` none, `free` the engine derives it),
    own-change budget (`solve._own_budget`), whether its output is exactly unit, whether its parameter is mapped
    (`Graph.fixed_inits`), whether its forward reads are split (`solve.reads_own_row`, `solve._mean_parts`), whether
    its parameter is a sign-symmetric draw, the facts the core's init-coherence decision reads (`Core/Coherence.lean`:
    `_param_sums`, `_coherence_sums`, `linear_inputs`, `_producer_sums`, `_carried`) and its forward-independence
    decision reads (`Core/Independence.lean`: `_zeros`, `_carried`'s block outputs), and what the core's
    update-attainment decision reads (`Core/Gradient.lean`): whether its output is a loss input, per input whether it sends a gradient there
    (`backward_cuts`, `onset.gradient_reach`), whether a bounded copy sum cuts its inputs' gradients or its parameter's
    own (`solve.copy_cut_sites`) and whether it passes its parameter a gradient (`gradient_reach`'s live uses); then
    each LP variable's kind and owner."""
    lines = []
    maps, mapped = stream_maps(graph), graph.fixed_inits
    gradients, live_uses = gradient_reach(graph)
    inputs, own = solve.copy_cut_sites(graph, a)
    carried = _carried(graph)
    losses = {t.name for t in graph.loss_inputs}
    for i, op in enumerate(graph.ops):
        stream = graph.stream_of(op.output).name if solve._in_stream(op) else None
        factor = "_" if not op.has_factor else "free" if op.factor is None else enc(op.factor)
        reads = rules.operands(op)[len(op.inputs):]
        head = {"in": ";".join(token(t.name) for t in op.inputs) or "-",
                "reads": ";".join(token(t.name) for t in reads) or "-",
                "enc": ";".join(token(t.encoding or "_") for t in op.inputs) or "-", "out": token(op.output.name),
                "stream": "-" if stream is None else token(stream), "factor": factor,
                "budget": enc(solve._own_budget(op, maps)), "unit": "1" if op.output in graph.unit_tensors else "0",
                "mapped": "1" if op.param is not None and op.param.name in mapped else "0",
                "split": "1" if solve.reads_own_row(op, a) or solve._mean_parts(graph, op, a) is not None else "0",
                "draw": "1" if op.param is not None and sign_symmetric_draw(op) else "0",
                "psum": "1" if op.param is not None and _param_sums(op) else "0",
                "sums": monos([d.size for d in _coherence_sums(op)], enc),
                "lin": ";".join("p" if s == PARAM else str(s) for s in primitives.of(op).linear_inputs(op)) or "-",
                "fsum": ";".join(_producer_sums(op)) or "-",
                "layers": ";".join(token(p) for p in carried.get(op.output.name, ((), None))[0]) or "-",
                "zero": "1" if op.output.name in zeros else "0",
                "writes": token(carried[op.output.name][1]) if op.output.name in carried else "-",
                "loss": "1" if op.output.name in losses else "0",
                "sends": ";".join("0" if stopped or op.output.name not in gradients else "1"
                                  for stopped in backward_cuts(op)[0]) or "-",
                "csum": "1" if op.output.name in inputs else "0",
                "osum": "1" if op.output.name in own else "0",
                "live": "1" if op.output.name in live_uses else "0"}
        fields = {**head, **op_fields(op, a, enc)}
        lines.append(f"op {i} " + " ".join(f"{k}={v}" for k, v in fields.items()))
    lines += [f"var {i} {v.kind} {token(v.owner)}" for i, v in enumerate(variables)]
    return lines


def digest(lines: list[str]) -> str:
    return hashlib.sha256("\n".join(lines).encode()).hexdigest()


@dataclass(frozen=True)
class Emitted:
    """One solve's certificate text, its variables (by index), the digest of its bound lines and the engine's value of
    each exponent the solve solved or pinned (by index)."""
    text: str
    variables: list
    bound_digest: str
    solution: dict


@dataclass(frozen=True)
class Report:
    """The core's report of one certificate: the blocker families a what-if accepted (empty: the strict check; else
    not a verdict), rows justified of all, the assumptions and premises it echoes, why each rejected row is (by
    index), each solved or pinned exponent's verdict (``certified`` or ``uncertified: <first rejection>``) and the
    family of that rejection (`Cert.familyOf`) with whether a what-if may accept it and, for a certified one, the
    claims its rows read, the premises they rest on and whether every replay it read stays in the proved fragment
    (`Expr.substFrag`), and the tensors it shows the non-laziness desideratum covers."""
    accepted: frozenset
    rows: tuple[int, int] | None
    assume: str
    stated: tuple[str, ...]
    verdicts: dict
    rejected: dict = field(default_factory=dict)
    reads: dict = field(default_factory=dict)
    fragment: dict = field(default_factory=dict)
    blockers: dict = field(default_factory=dict)
    covered: tuple[str, ...] = ()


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
        if isinstance(reason, solve.Frozen):
            whys.append("none " + _token("reads the previous solve's exact scale (frozen_reads), not replayed"))
        elif source is not None and source.kind == "bound":
            whys.append(f"bound {index[source.var]}")
        elif source is not None:
            whys.append(f"rule {index[source.var]} {candidates}")
        elif op is not None:
            whys.append(f"require {candidates}")
        else:
            whys.append("none " + _token(f"no rule emitted it: {reason}"))
    plain = [(d, level) for d, level in zip(lex.desiderata, cert.levels) if len(d.alternatives) == 1]
    for k, reason in enumerate(cert.whys[len(rows):]):
        if k >= len(plain):
            whys.append("none " + _token(f"{reason}: a union piece, its uniqueness not in the certificate"))
        elif plain[k][1] != 0:
            whys.append("none " + _token(f"desideratum relaxed by {plain[k][1]}: {reason}"))
        else:
            whys.append(f"desideratum {plain[k][0].family}")
    return whys


def _rank_source(a: Assumptions) -> None:
    """Every parameter with a descriptor has its core rank as its `update_ranks` entry (an exact rank: an `ExactRank`):
    a manually set entry has no descriptor, else the certificate would read the descriptor's in its place."""
    entries = dict(a.update_ranks)
    for name, descriptor in a.transforms:
        rank, entry = core.update_rank(descriptor), entries.get(name)
        if not (isinstance(entry, ExactRank) if rank == core.EXACT else entry == rank):
            raise ValueError(f"parameter {name}: update rank {entry} is not its descriptor's ({descriptor}); an entry "
                             "set by hand has no descriptor")


def emit(run: Callable) -> tuple[object, list[Emitted]]:
    """The derivation ``run()`` returns and a certificate per final solve (`solver_certificates.capture`)."""
    box = {}
    with solve.row_log(_record) as log:
        lexes = sc.capture(lambda: box.setdefault("d", run()))
    derivation = box["d"]
    _rank_source(derivation.assumptions)
    graph = derivation.graph
    stated = tuple(dict.fromkeys([*derivation.stated, *(s for ss in derivation.param_stated.values() for s in ss)]))
    decided = [d for d in derivation.decided if d.outcome is not Decision.FAILED]
    ops = {id(op): i for i, op in enumerate(graph.ops)}
    zeros = _zeros(derivation)
    out = []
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
        lines = graph_lines(graph, lex.variables, enc, derivation.assumptions, zeros)
        lines += [f"axis {axis}" if isinstance(lex.axis, str) else f"axis {axis} {mono(Mono.from_dict(weights))}",
                  f"assume {_assume(derivation.assumptions, enc)}",
                  *(f"xf {token(n)} {d}" for n, d in derivation.assumptions.transforms),
                  "order " + (",".join(map(str, cert.order)) or "-")]
        pins = [f"pin {i}" for i in cert.pins]
        premises = [f"stated {_token(s.name)}" for s in stated]
        premises += [f"decided {_token(d.name)} {_token(_deciders(d.reason))}" for d in decided]
        bound = digest(lines + pins + premises)
        lines += [f"row {b} {_form(form)}" for form, b in cert.rows]
        lines += pins
        lines.append("point " + " ".join(str(q) for q in cert.point))
        tail = [f"call {ops[id(call.op)]} {call.direction} {_fields(call, enc)}" for call in calls]
        tail += [f"why {w}" for w in _whys(lex, cert, build, calls)]
        index = {v: i for i, v in enumerate(lex.variables)}
        solution = {index[v]: q for v, q in [*lex.pinned.items(), *((v, lex.solution[v]) for v in lex.order)]
                    if v in index}

        text = "\n".join(lines + [f"step {t} {_form(y)}" for t, y in cert.steps] + tail + premises)
        first = Emitted(text, list(lex.variables), bound, solution)
        out.append(redual(first, check(first).rejected) if core.available() else first)
    return derivation, out


def entries(text: str) -> dict[int, Fraction]:
    """The entries `_form` wrote."""
    return {} if text == "-" else {int(i): Fraction(q) for i, q in (e.split(":") for e in text.split(","))}


def redual(emitted: Emitted, rejected: dict) -> Emitted:
    """``emitted`` with each step's duals over only the rows a check accepts (``rejected``: the others), with only the
    earlier targets so certified fixed (not the pins), where they attain its optimum; else (none do, or none is made
    exact) the duals it had. An untrusted choice among optimal duals: the checker checks whichever it gets."""
    lines = emitted.text.split("\n")
    rows = [(entries(form), Fraction(b)) for _, b, form in (line.split() for line in lines if line.startswith("row "))]
    point = [Fraction(q) for q in next(line for line in lines if line.startswith("point ")).split()[1:]]
    keep = [r for r in range(len(rows)) if r not in rejected]
    kept = [rows[r] for r in keep]
    poly = Polyhedron(kept, len(emitted.variables))
    accepted, out = {}, []
    for line in lines:
        if not line.startswith("step "):
            out.append(line)
            continue
        _, target, form = line.split()
        t = int(target)
        try:
            z = sc.exact_dual(poly, accepted, {t: Fraction(1)})
        except Inexact:
            z = None
        if z is not None and sc.dual_value(kept, z, {t: Fraction(1)}, point) <= point[t]:
            accepted[t] = point[t]
            form = _form({keep[r]: q for r, q in z.items()})
        out.append(f"step {t} {form}")
    return replace(emitted, text="\n".join(out))


def _names(text: str) -> tuple[str, ...]:
    return () if text == "-" else tuple(unquote(n) for n in text.split(","))


DECIDED = frozenset({"decided"})      # a what-if accepting every decision of the engine's Python


def what_if_head(accept: frozenset) -> str:
    """The prefix of a what-if report's head (`Cert.report`)."""
    return f"what-if (accepted {'|'.join(sorted(accept))}) " if accept else ""


def check(emitted: Emitted, accept: frozenset = frozenset()) -> Report:
    """The core's report of ``emitted`` (every exponent `UNAVAILABLE` without the core); ``accept``: the blocker families
    a what-if accepts (`cert-whatif`, not a verdict; `DECIDED`: the engine's decisions). Raises unless the report is of
    the bound lines, in the mode asked, with one verdict per exponent the solve solved or pinned, every certified value
    the engine's and one blocker per uncertified exponent."""
    if not core.available():
        return Report(accept, None, "", (), {v: UNAVAILABLE for i, v in enumerate(emitted.variables)
                                             if i in emitted.solution})
    request = f"cert-whatif {'|'.join(sorted(accept))}" if accept else "cert"
    head, assume, *lines = core.ask(request + "\n" + emitted.text).split("\n")
    prefix = what_if_head(accept)
    if not head.startswith(prefix) or (not accept and head.startswith("what-if")):
        raise core.CoreError(f"cert: a report of another mode than {prefix or 'strict'}")
    _, justified, total, _, bound = head.removeprefix(prefix).split()
    if bound != emitted.bound_digest:
        raise core.CoreError(f"cert: the core read bound lines of digest {bound}, not the derivation's")
    stated = tuple(unquote(line.split()[1]) for line in lines if line.startswith("stated "))
    covered = next((_names(line.split()[1]) for line in lines if line.startswith("covered ")), None)
    if covered is None:
        raise core.CoreError("cert: a report without its covered line")
    rejected = {int(i): why for i, why in (line.split(" ", 2)[1:] for line in lines if line.startswith("rejected "))}
    blocked = [(emitted.variables[int(t)], (unquote(f), state == "open"))
               for t, f, state in (line.split()[1:] for line in lines if line.startswith("blocker "))]
    blockers = dict(blocked)
    verdicts, reads, fragment = {}, {}, {}
    for line in lines:
        if line.startswith(("stated ", "covered ", "rejected ", "blocker ")):
            continue
        _, target, verdict = line.split(" ", 2)
        variable = emitted.variables[int(target)]
        if variable in verdicts:
            raise core.CoreError(f"cert: two verdicts of variable {target}")
        if verdict.startswith("certified "):
            _, value, frag, claims, premises = verdict.split(" ")
            if Fraction(value) != emitted.solution.get(int(target)):
                raise core.CoreError(f"cert: {variable} certified at {value}, the engine's is "
                                     f"{emitted.solution.get(int(target))}")
            verdict, reads[variable], fragment[variable] = "certified", (_names(claims), _names(premises)), \
                frag == "fragment"
        verdicts[variable] = verdict
    solved = {emitted.variables[i] for i in emitted.solution}
    if set(verdicts) != solved:
        raise core.CoreError(f"cert: verdicts of {sorted(map(str, set(verdicts) ^ solved))}, not of exactly the "
                             f"exponents the solve solved or pinned")
    uncertified = {v for v, verdict in verdicts.items() if verdict != "certified"}
    if len(blocked) != len(blockers) or blockers.keys() != uncertified:
        raise core.CoreError("cert: blocker lines not one per uncertified exponent")
    return Report(accept, (int(justified), int(total)), assume.removeprefix("assume "), stated, verdicts, rejected,
                  reads, fragment, blockers, covered)
