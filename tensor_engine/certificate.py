"""Derivation certificates (`docs/research/derivation_certificates.md`): each final solve of a derivation written with
what justifies every LP row, for the verified core's checker (`formal/TensorEngine/Core/Cert.lean`) to report each
solved exponent certified or uncertified with its first rejected row.

Rows are attributed as `solve.row_log` logs them while the LP is built: the op and its rule calls (replayed by the
checker), the variable a row bounds (`solve.RowSource`), the recipe's bounds, the derivation's desiderata; a row the
certificate cannot justify is written with the reason. The certificate states every premise `Derivation.stated` and
`param_stated` list and, for every claim a premise is the consequence of (`Stated.consequence`), the premise: the
checker refuses a row whose rule reads a claim resting on a premise not stated."""
from __future__ import annotations

import hashlib
import re
import sys
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from fractions import Fraction
from urllib.parse import quote

from . import core, rules, solve
from .assumptions import Decision, Stated
from .claims import solver_certificates as sc
from .graph import Op
from .rulecheck_fields import Along, along, assumption_fields, deviations, monos, op_fields, opt, param_fields

UNAVAILABLE = "uncertified (core unavailable)"


@dataclass(frozen=True)
class Call:
    """A rule call made while the LP was built (`solve.RowLog`'s record): its channel as it ran, its inputs and context
    (read after the build, as `RowLog` keeps it)."""
    op: Op
    direction: str
    channel: str | None
    xs: tuple
    dxs: tuple | None
    p: object
    ctx: object = field(compare=False)


def _record(op: Op, direction: str, xs: list, dxs: list | None, p, ctx) -> Call:
    return Call(op, direction, None if direction == "forward" else str(ctx.channel), tuple(xs),
                None if dxs is None else tuple(dxs), p, ctx)


def _fields(call: Call) -> str:
    """The call as rulecheck fields (`Rules/Fields.lean`), its values on the ray in force (`along`)."""
    op, ctx = call.op, call.ctx
    a = ctx.assumptions
    devs = [ctx.deviation(t, op.attrs["copy_axis"].name) for t in op.inputs] if "copy_axis" in op.attrs else None
    fields = {**op_fields(op, a), **assumption_fields(a), "aa": rules.activation_alignment(op, a), "xs": monos(call.xs),
              **param_fields(call.p), "channel": call.channel or "shared",
              "factor": opt(ctx.factor(op) if "factor" in op.attrs else None),
              "deviation_axis": ctx.deviation_axis or "-", "deviations": deviations(op, devs)}
    if call.direction != "forward":
        fields["dxs"] = monos(call.dxs)
    return " ".join([call.direction, *(f"{k}={v}" for k, v in fields.items())])


def _token(text: str) -> str:
    return quote(text, safe="")


def _form(entries: dict[int, Fraction]) -> str:
    return ",".join(f"{i}:{q}" for i, q in sorted(entries.items()) if q != 0) or "-"


def _deciders(reason: str) -> str:
    """The functions a `Decided` reason names (its backticked names), else the reason."""
    return ", ".join(dict.fromkeys(re.findall(r"`([^`]+)`", reason))) or reason


def graph_digest(graph) -> str:
    """A content hash of the graph the derivation ran on (`frontend.trace` checks that graph against the module): each
    op's kind, tensors (names, dimensions), parameter and attributes, in order."""
    def dims(ds):
        return [(d.name, str(d.size)) for d in ds]
    digest = hashlib.sha256()
    for op in graph.ops:
        param = op.param and (op.param.name, dims(op.param.out_dims), dims(op.param.in_dims))
        tensors = [(t.name, dims(t.dims)) for t in (*op.inputs, op.output)]
        digest.update(repr((op.kind, tensors, param, sorted((k, str(v)) for k, v in op.attrs.items()))).encode())
    return digest.hexdigest()


def _registry(stated) -> set[tuple[str, str]]:
    """(claim, premise) for every premise the engine states anywhere (its modules' `Stated` constants, ``stated``) whose
    consequence names the claim."""
    premises = set(stated)
    for name, module in list(sys.modules.items()):
        if name.startswith("tensor_engine"):
            premises |= {v for v in vars(module).values() if isinstance(v, Stated)}
    return {(claim, premise.name) for premise in premises for claim in premise.consequence}


@dataclass
class Emitted:
    """One solve's certificate text and what its report lines name."""
    text: str
    variables: list
    seconds: float = 0.0
    justified: tuple[int, int] | None = None     # (rows justified, rows), once checked


def _whys(lex: sc.LexSolve, cert, build, calls: dict[Call, int]) -> list[str]:
    """One justification per certificate row (`Core/Cert.lean`'s `Why`)."""
    rows, sources, records, _ = build
    by_op: dict[int, list[int]] = {}
    for (op_id, _), made in records.items():
        by_op.setdefault(op_id, []).extend(calls[c] for c in made)
    index = {v: i for i, v in enumerate(lex.variables)}
    whys = []
    for i, ((_, reason), (op, _, source)) in enumerate(zip(rows, sources)):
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
    plain = [level for d, level in zip(lex.desiderata, cert.levels) if len(d.alternatives) == 1]
    for k, reason in enumerate(cert.whys[len(rows):]):
        if k >= len(plain):
            whys.append("none " + _token(f"{reason}: a union piece, its uniqueness not in the certificate"))
        elif plain[k] == 0:
            whys.append("desideratum " + _token(reason))
        else:
            whys.append("none " + _token(f"desideratum relaxed by {plain[k]}: {reason}"))
    return whys


def emit(run: Callable) -> tuple[object, list[Emitted]]:
    """The derivation ``run()`` returns and a certificate per final solve (`solver_certificates.capture`)."""
    box = {}
    start = time.perf_counter()
    with solve.row_log(_record) as log:
        lexes = sc.capture(lambda: box.setdefault("d", run()))
    derivation = box["d"]
    stated = tuple(dict.fromkeys([*derivation.stated, *(s for ss in derivation.param_stated.values() for s in ss)]))
    registry = sorted(_registry(stated))
    digest = graph_digest(derivation.graph)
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
        ray = Along(axis, weights, {v: i for i, v in enumerate(lex.variables)})
        lines = [f"graph {digest}", f"axis {axis}", *(f"var {i} {v.kind}" for i, v in enumerate(lex.variables))]
        lines += [f"row {bound} {_form(form)}" for form, bound in cert.rows]
        lines += [f"pin {i}" for i in cert.pins]
        lines.append("point " + " ".join(str(q) for q in cert.point))
        lines += [f"step {t} {_form(y)}" for t, y in cert.steps]
        with along(ray):
            lines += [f"call {_fields(call)}" for call in calls]
        lines += [f"why {w}" for w in _whys(lex, cert, build, calls)]
        lines += [f"stated {_token(s.name)}" for s in stated]
        lines += [f"rests {claim} {_token(premise)}" for claim, premise in registry]
        lines += [f"decided {_token(d.name)} {_token(_deciders(d.reason))}" for d in derivation.decided
                  if d.outcome is not Decision.FAILED]
        lines += [f"desideratum {_token(d.why)}" for d in lex.desiderata if len(d.alternatives) == 1]
        out.append(Emitted("\n".join(lines), list(lex.variables)))
    elapsed = time.perf_counter() - start
    for e in out:
        e.seconds = elapsed / len(out)
    return derivation, out


def check(emitted: Emitted) -> dict:
    """Each solved exponent (by variable) certified, or uncertified with the checker's first reason."""
    if not core.available():
        return {emitted.variables[t]: UNAVAILABLE for t in _targets(emitted.text)}
    status, _, answer = core.request("cert\n" + emitted.text).partition(" ")
    if status != "ok":
        raise core.CoreError(f"cert: {answer}")
    _, justified, total, _, digest = answer.split("\n", 1)[0].split()
    if digest != emitted.text.split("\n", 1)[0].removeprefix("graph "):
        raise core.CoreError(f"cert: the report is of graph {digest}, not the certificate's")
    emitted.justified = (int(justified), int(total))
    report = {}
    for line in answer.split("\n")[1:]:
        _, target, verdict = line.split(" ", 2)
        report[emitted.variables[int(target)]] = verdict
    return report


def _targets(text: str) -> list[int]:
    return [int(line.split()[1]) for line in text.split("\n") if line.startswith("step ")]
