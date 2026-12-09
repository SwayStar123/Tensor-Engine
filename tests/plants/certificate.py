"""Plants of the derivation certificates (`tensor_engine.certificate`, checked by `formal/TensorEngine/Core/Cert.lean`):
the binding on stand-ins for the core's replies, and each hole the Phase 2b reviews found, planted in `mlp`'s
certificate under Adam and checked by the built core in a what-if (decided reads accepted: the strict check
certifies none of mlp's exponents; its clean case: the certificate as emitted, `mu[b_h1]` certified), the decided
reads in the strict check. The rule-call serializer the certificate writes calls with (`rulecheck_fields`) too."""
from __future__ import annotations

import re
from fractions import Fraction
from functools import cache
from unittest import mock
from urllib.parse import quote

from tensor_engine import ADAM, certificate, core, derive_for, rulecheck_fields
from tensor_engine.exponents import Envelope, Mono
from tensor_engine.model_zoo import models as M
from tests.plants import Plant

CLEAN = "mu[b_h1]"      # certified in the emitted certificate's what-if


def _stand_in(reply: str):
    """`check` of a one-step certificate of graph `g` (the engine's exponent 0) against a stand-in core answering
    ``reply``."""
    with mock.patch.object(core, "available", lambda: True), mock.patch.object(core, "request", lambda text: reply):
        return certificate.check(certificate.Emitted("step 0 0:1", ["x"], "g", {0: Fraction(0)}))


@cache
def _emitted() -> certificate.Emitted:
    return certificate.emit(lambda: derive_for(M.mlp(), ADAM))[1][0]


def _lines() -> list[str]:
    return _emitted().text.split("\n")


BOUND = ("op ", "var ", "axis ", "assume ", "stated ", "decided ")


def _checked(lines: list[str], what_if: bool = True, rebound: bool = False):
    """``lines`` checked; ``rebound``: as a derivation whose bound lines they are (their digest recomputed)."""
    e = _emitted()
    graph = certificate.digest([line for line in lines if line.startswith(BOUND)]) if rebound else e.graph
    return certificate.check(certificate.Emitted("\n".join(lines), e.variables, graph, e.solution), what_if)


def _index(name: str) -> int:
    return [str(v) for v in _emitted().variables].index(name)


def _of(lines: list[str], prefix: str) -> list[str]:
    return [line for line in lines if line.startswith(prefix)]


def _point() -> list[Fraction]:
    return [Fraction(q) for q in _of(_lines(), "point ")[0].split()[1:]]


def _form(text: str) -> dict[int, Fraction]:
    return {} if text == "-" else {int(i): Fraction(q) for i, q in (e.split(":") for e in text.split(","))}


def _appended(lines: list[str], row: str, why: str, target: int, dual: str) -> list[str]:
    """``lines`` with ``row`` justified by ``why`` added and ``target``'s step certified by ``dual`` (its index
    `{new}`)."""
    new = len(_of(lines, "row "))
    last_row = max(i for i, line in enumerate(lines) if line.startswith("row "))
    out = lines[:last_row + 1] + [row] + lines[last_row + 1:]
    last_why = max(i for i, line in enumerate(out) if line.startswith("why "))
    out = out[:last_why + 1] + [why] + out[last_why + 1:]
    return [f"step {target} {dual.format(new=new)}" if line.startswith(f"step {target} ") else line for line in out]


def _verdict(report, name: str) -> str:
    return report.verdicts[_emitted().variables[_index(name)]]


def _uncertified(name, reason: str = ""):
    """A reading: the exponent ``name`` (or the one ``name()`` gives) uncertified, its verdict naming ``reason``."""
    def read(report) -> bool:
        verdict = _verdict(report, name() if callable(name) else name)
        return verdict != "certified" and reason in verdict
    return read


def _certified(name: str):
    return lambda report: _verdict(report, name) == "certified"


def _clean():
    return _checked(_lines())


def _pinned():
    """Hole 1: every step target pinned, its duals blanked, every row unjustified."""
    lines = _lines()
    targets = [line.split()[1] for line in _of(lines, "step ")]
    out = [f"step {line.split()[1]} -" if line.startswith("step ") else "why none planted" if line.startswith("why ")
           else line for line in lines]
    return _checked(out + [f"pin {t}" for t in targets])


def _uncapped_name() -> str:
    return str(_emitted().variables[_uncapped()])


def _uncapped() -> int:
    """An uncertified exponent of a kind the recipe does not cap, at 0 in x*."""
    report = _clean()
    return next(i for i, v in enumerate(_emitted().variables) if v.kind in ("sigma", "mu") and _point()[i] == 0
                and report.verdicts.get(v) not in (None, "certified"))


def _desideratum():
    """Hole 2: `x_t <= x*_t` labelled a desideratum certifies `t`."""
    t = _uncapped()
    return _checked(_appended(_lines(), f"row {_point()[t]} {t}:1", "why desideratum non_lazy", t, "{new}:1"))


def _v(name: str) -> int:
    return _index(name)


def _bound():
    """Hole 5: a recipe bound on a parameter scale."""
    t = _uncapped()
    return _checked(_appended(_lines(), f"row 0 {t}:1", f"why bound {t}", t, "{new}:1"))


def _other_tensor():
    """Hole 5: a rule term of one op bounding another tensor's variable of the same kind: the certified exponent's
    term row and bound row of variable `a` moved to `b`."""
    lines, point = _lines(), _point()
    rows, whys = _of(lines, "row "), [line.split()[1:] for line in _of(lines, "why ")]
    variables = _emitted().variables
    target = _index(CLEAN)
    dual = _form(next(line for line in _of(lines, "step ") if line.split()[1] == str(target)).split()[2])
    for i in dual:
        if whys[i][0] != "rule":
            continue
        a = int(whys[i][1])
        bound = next((j for j in dual if whys[j] == ["bound", str(a)]), None)
        for b, v in enumerate(variables):
            moved = {(b if k == a else k): q for k, q in _form(rows[i].split()[2]).items()}
            b_bound = next((j for j, w in enumerate(whys) if w == ["bound", str(b)]), None)
            fits = sum(q * point[k] for k, q in moved.items()) <= Fraction(rows[i].split()[1])
            if bound is None or b_bound is None or v.kind != variables[a].kind or v.owner == variables[a].owner \
                    or not fits:
                continue
            form = ",".join(f"{k}:{q}" for k, q in sorted(moved.items()))
            weights = {**{k: q for k, q in dual.items() if k not in (i, bound)}, b_bound: dual[bound]}
            rest = ",".join(f"{k}:{q}" for k, q in sorted(weights.items()))
            return _checked(_appended(lines, f"row {rows[i].split()[1]} {form}", f"why rule {b} {whys[i][2]}",
                                      target, rest + ",{new}:" + str(dual[i])))
    raise AssertionError("no term row of the clean exponent moves to another tensor")


def _calls(pattern: str, replacement):
    """Every call line with ``pattern`` replaced."""
    return _checked([re.sub(pattern, replacement, line) if line.startswith("call ") else line for line in _lines()])


def _infeasible():
    """Hole 10: x* violates a masked row."""
    lines, point = _lines(), _point()
    whys = _of(lines, "why ")
    i = next(k for k, w in enumerate(whys) if w.startswith("why none "))
    _, _, form = _of(lines, "row ")[i].split()
    value = sum(q * point[k] for k, q in _form(form).items())
    rows = [k for k, line in enumerate(lines) if line.startswith("row ")]
    return _checked([f"row {value - 1} {form}" if k == rows[i] else line for k, line in enumerate(lines)])


GATE = "attained gate change"      # the premise `sigma[W_out]`'s first rejected row rests on, unstated


def _gate(decided: bool):
    """The certificate with `GATE` stated, and also listed decided when ``decided``."""
    token = quote(GATE, safe="")
    return _checked(_lines() + [f"stated {token}"] + [f"decided {token} planted"] * decided, rebound=True)


def _graph_edited():
    lines = _lines()
    return _checked([line.replace("outsize=width:1", "outsize=width:2", 1) if line.startswith("op 1 ") else line
                     for line in lines])


def _assume(old: str, new: str, what_if: bool = True, rebound: bool = True):
    lines = [line.replace(old, new) if line.startswith("assume ") else line for line in _lines()]
    return _checked(lines, what_if, rebound)


def _added(call: str, row: str, why: str):
    """The certificate with ``call`` and ``row`` justified by ``why`` added (``{call}``: the new call's index)."""
    lines = _lines()
    new = len(_of(lines, "call "))
    last_call = max(i for i, line in enumerate(lines) if line.startswith("call "))
    lines = lines[:last_call + 1] + [call] + lines[last_call + 1:]
    return _checked(_appended(lines, row, why.format(call=new), -1, ""))


def _call_of(op: int, channel: str, dxs: str) -> str:
    return next(line for line in _of(_lines(), f"call {op} delta ") if f"channel={channel} " in line
                and line.endswith(f"dxs={dxs}"))


def _rows_added(clean):
    """A reading: one row more than ``clean``'s report, no more justified."""
    return lambda report: report.rows == (clean().rows[0], clean().rows[1] + 1)


def _union_relabelled():
    """Each union piece's row labelled a non-laziness desideratum."""
    return _checked([re.sub("^why none .*union%20piece.*", "why desideratum non_lazy", line) for line in _lines()])


PLANTS = {
    "tensor_engine.certificate:check": (
        Plant(lambda: _stand_in("error bad certificate line [row]"),
              lambda: _stand_in("ok rows 1 1 graph g\nassume -\n0 0 certified 0 - -"), raises=core.CoreError,
              silent=lambda r: r.verdicts == {"x": "certified"}),
        Plant(lambda: _stand_in("ok rows 1 1 graph h\nassume -\n0 0 certified 0 - -"),
              lambda: _stand_in("ok rows 1 1 graph g\nassume -\n0 0 certified 0 - -"), raises=core.CoreError,
              silent=lambda r: r.verdicts == {"x": "certified"}),
        # break-it: a certified value is the engine's, a verdict one per solved exponent
        Plant(lambda: _stand_in("ok rows 1 1 graph g\nassume -\n0 0 certified 1 - -"),
              lambda: _stand_in("ok rows 1 1 graph g\nassume -\n0 0 certified 0 - -"), raises=core.CoreError,
              silent=lambda r: r.verdicts == {"x": "certified"}),
        Plant(lambda: _checked(_lines() + [f"step {_v('Ashared[b_h1]')} -"]), _clean, raises=core.CoreError,
              silent=_certified(CLEAN), core=True),
        Plant(lambda: _checked(_lines() + _of(_lines(), "step ")[:1]), _clean, raises=core.CoreError,
              silent=_certified(CLEAN), core=True),
        # hole 1: pins are refused, never trusted
        Plant(_pinned, _clean, fired=lambda r: "certified" not in r.verdicts.values(), silent=_certified(CLEAN),
              core=True),
        # hole 2: a desideratum row is rebuilt, not named
        Plant(_desideratum, _clean, fired=_uncertified(_uncapped_name, "single own-change term"),
              silent=_certified(CLEAN), core=True),
        # break-it: a union piece is not a desideratum (one own-change term, from the op's complete calls)
        Plant(_union_relabelled, _clean, fired=_uncertified("mu[b_in]", "single own-change term"),
              silent=_certified(CLEAN), core=True),
        # hole 3: no premise justification
        Plant(lambda: _checked([re.sub("^why .*", "why premise what-if", line, count=1) for line in _lines()]),
              _clean, raises=core.CoreError, silent=_certified(CLEAN), core=True),
        # hole 4: the claim -> premise table is the core's, never the certificate's
        Plant(lambda: _checked(_lines() + ["rests add_bound what-if"]), _clean, raises=core.CoreError,
              silent=_certified(CLEAN), core=True),
        # hole 5: the bounded variable is of the call's op output; a bound only on a capped kind
        Plant(_other_tensor, _clean, fired=_uncertified(CLEAN, "no replayed term"), silent=_certified(CLEAN),
              core=True),
        Plant(_bound, _clean, fired=_uncertified(_uncapped_name, "which the recipe does not cap"),
              silent=_certified(CLEAN), core=True),
        # hole 6: a noise call's assumptions are not rebuilt; a call may not set its op's fields
        Plant(lambda: _calls(r"channel=\w+", "channel=noise"), _clean, fired=_uncertified(CLEAN, "noise channel"),
              silent=_certified(CLEAN), core=True),
        Plant(lambda: _calls(r"$", " kind=add"), _clean, fired=_uncertified(CLEAN, "a field of its op"),
              silent=_certified(CLEAN), core=True),
        # hole 7: the core digests the graph lines it read
        Plant(_graph_edited, _clean, raises=core.CoreError, silent=_certified(CLEAN), core=True),
        # break-it: the axis, assumptions and premises are bound too; the assumptions set no call or op field
        Plant(lambda: _assume("ic=-", "ic=_", rebound=False), _clean, raises=core.CoreError, silent=_certified(CLEAN),
              core=True),
        Plant(lambda: _checked(_lines() + [f"stated {quote(GATE, safe='')}"]), _clean, raises=core.CoreError,
              silent=_certified(CLEAN), core=True),
        Plant(lambda: _assume("rme=1", "rme=1 channel=noise"), _clean, raises=core.CoreError,
              silent=_certified(CLEAN), core=True),
        # break-it: a call's parameter scales and input changes are its op's, in its channel
        Plant(lambda: _added(_call_of(4, "local", "_").replace("mu=_", f"mu=${_v('mu[b_h1]')}:1"),
                             f"row 0 {_v('Dlocal[b_h1]')}:-1,{_v('mu[b_h1]')}:1",
                             f"why rule {_v('Dlocal[b_h1]')} {{call}}"),
              _clean, fired=_rows_added(_clean), silent=_certified(CLEAN), core=True),
        Plant(lambda: _added(_call_of(4, "shared", f"${_v('Dshared[W_h1]')}:1").replace(
                                 f"dxs=${_v('Dshared[W_h1]')}:1", f"dxs=${_v('Dlocal[W_h1]')}:1"),
                             f"row 0 {_v('Dlocal[W_h1]')}:1,{_v('Dshared[b_h1]')}:-1",
                             f"why rule {_v('Dshared[b_h1]')} {{call}}"),
              _clean, fired=_rows_added(_clean), silent=_certified(CLEAN), core=True),
        Plant(lambda: _added(_call_of(4, "shared", f"${_v('Ashared[W_h1]')}:1"),
                             f"row 0 {_v('Ashared[W_h1]')}:1,{_v('Dshared[b_h1]')}:-1",
                             f"why rule {_v('Dshared[b_h1]')} {{call}}"),
              _clean, fired=_rows_added(_clean), silent=_certified(CLEAN), core=True),
        # hole 8: unknowns only where the guard reads them as unknown
        Plant(lambda: _assume("rme=1", "rme=$0:1"), _clean, raises=core.CoreError, silent=_certified(CLEAN), core=True),
        Plant(lambda: _calls(r"channel=", "exact=$0:1 channel="), _clean,
              fired=_uncertified(CLEAN, "an unknown in exact"), silent=_certified(CLEAN), core=True),
        # hole 9: a decided read names its decider; a premise stated and decided is rejected where read
        Plant(lambda: _checked(_lines(), what_if=False), lambda: _assume("ic=-", "ic=_", what_if=False),
              fired=_uncertified("sigma[W_in]", "init coherence"),
              silent=lambda r: "init coherence" not in _verdict(r, "sigma[W_in]"), core=True),
        Plant(lambda: _checked(_lines(), what_if=False), _clean,
              fired=_uncertified(CLEAN, "update as attained, decided by the engine"), silent=_certified(CLEAN),
              core=True),
        Plant(lambda: _gate(True), lambda: _gate(False),
              fired=_uncertified("sigma[W_out]", f"{GATE}, decided by the engine"),
              silent=lambda r: GATE not in _verdict(r, "sigma[W_out]"), core=True),
        # hole 10: x* satisfies every row, masked ones included
        Plant(_infeasible, _clean, fired=_uncertified(CLEAN, "x* violates"), silent=_certified(CLEAN), core=True),
        # an unknown of another tensor
        Plant(lambda: _calls(r"xs=\$(\d+):1", lambda m: f"xs=${_index('sigma[W_in]')}:1"), _clean,
              fired=_uncertified(CLEAN, "not read at its forward variable"), silent=_certified(CLEAN), core=True),
    ),
    "tensor_engine.rulecheck_fields:mono": Plant(
        lambda: rulecheck_fields.mono(Envelope(((Mono(), Mono.of(width=1)),))),
        lambda: rulecheck_fields.mono(Mono.of(width=1)), raises=rulecheck_fields.Piecewise),
}
