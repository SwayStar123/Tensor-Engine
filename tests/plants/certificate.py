"""Derivation certificates: reply binding on stand-ins and planted faults in emitted certificates and rule calls."""
from __future__ import annotations

import re
from dataclasses import replace
from fractions import Fraction
from functools import cache
from types import SimpleNamespace
from unittest import mock
from urllib.parse import quote, unquote

import torch

from tensor_engine import (ADAM, MUON, SGD, Assumptions, Graph, certificate, core, derive_for, rulecheck_fields, solve,
                           term_witness, torch_bridge)
from tensor_engine.assumptions import (ATTAINED_GROWN_ACTION_ON_A_NEW_VECTOR, ATTAINED_TRAINING_GRADIENT_SUM,
                                       DEPTH_TIED_BLOCKS, GAUSSIAN_INIT_DRAWS, RANDOM_BACKWARD_INDEPENDENCE,
                                       GradientScale, non_lazy_tensor)
from tensor_engine.claims import solver_certificates as sc
from tensor_engine.defn import term
from tensor_engine.defn.run import _Value
from tensor_engine.exponents import Envelope, Mono
from tensor_engine.graph import DENSE
from tensor_engine.lp import Polyhedron, bounding_dual, complete_point, dual_value
from tensor_engine.model_zoo import models as M
from tensor_engine.objectives import CROSS_ENTROPY, MSE, Objective
from tests.plants import Plant
from tools.derivation_certificate import knocked_reports

CLEAN = "mu[b_h1]"      # certified strictly
ATTAINED = "Ashared[b_h1]"      # the attained change whose rule term and bound `CLEAN`'s step weighs
# Claims the what-ifs read uncredited, accepted so each plant reaches the check it plants.
CREDIT = frozenset({"credit add_bound", "credit gain_delta"})


def _stand_in(reply: str, accept: frozenset = frozenset(), solution: dict | None = None, text: str = "step 0 0:1",
              steps: dict | None = None):
    """`check` of a one-step certificate ``text`` of bound digest `g` (the engine's exponent 0, and ``solution``'s)
    against a stand-in core answering ``reply``."""
    emitted = certificate.Emitted(text, ["x", "y"], "g", solution or {0: Fraction(0)}, steps or {})
    with mock.patch.object(core, "available", lambda: True), mock.patch.object(core, "request", lambda text: reply):
        return certificate.check([emitted], accept)[0]


RELAXED = certificate.Emitted("step 0 0:1", ["x", "y"], "g", {0: Fraction(0)}, {})


def _relaxed(reply: str):
    """`relaxed` of one one-step solve against a stand-in core answering ``reply``."""
    with mock.patch.object(core, "ask", return_value=reply):
        return certificate.relaxed([RELAXED])


LIMITS = "limit forward - planted\nlimit backward - planted\nlimit gradient - planted\n"
OK = ("ok rows 1 1 graph g\nassume %2D\nindep -\n" + LIMITS + "covered -\n"
      "0 0 certified 0 fragment - - - -")
UNEMITTED = frozenset({"unemitted"})
STEPS = {("lr", "w"): Fraction(1)}
STEPPED = OK + "\ncoef lr w certified 1 - - -"
UNSTEPPED = OK + "\ncoef lr w uncertified: planted\ncblocker lr w unemitted open"
BLOCKED = ("ok rows 1 1 graph g\nassume %2D\nindep -\n" + LIMITS + "covered -\n"
           "0 0 uncertified: planted\nblocker 0 unemitted open")


def _head(accept: frozenset) -> str:
    """`OK` as a report of a what-if accepting ``accept``."""
    return "ok " + certificate.what_if_head(accept) + OK[3:]


@cache
def _emitted() -> certificate.Emitted:
    """mlp's certificate with each step weighing the rows the solve's duals weigh (not `redual`'s), so that
    the planted holes sit in rows a step reads; `CLEAN`'s step weighs `ATTAINED`'s (the LP's tie picks a masked
    union piece)."""
    with mock.patch.object(certificate, "redual", lambda emitted: emitted):
        emitted = certificate.emit(lambda: derive_for(M.mlp(), ADAM))[1][0]
    names = [str(v) for v in emitted.variables]
    lines = _pin(emitted.text.split("\n"), names.index(CLEAN), names.index(ATTAINED))
    return replace(emitted, text="\n".join(lines))


def _pin(lines: list[str], t: int, a: int) -> list[str]:
    """``lines`` with ``t``'s step weighing the rule term `x_t <= x_a` and ``a``'s recipe bound."""
    term = [certificate.entries(line.split()[2]) for line in _of(lines, "row ")].index(
        {a: Fraction(-1), t: Fraction(1)})
    dual = f"{term}:1,{_of(lines, 'why ').index(f'why bound {a}')}:1"
    return [f"step {t} {dual}" if line.startswith(f"step {t} ") else line for line in lines]


@cache
def _lookup_emitted() -> certificate.Emitted:
    return certificate.emit(lambda: derive_for(M.lookup_mlp(), ADAM))[1][0]


@cache
def _lookup_row() -> int:
    """The first row of lookup_mlp's certificate justified by a call of its lookup op (the op whose input is one-hot)
    that its what-if accepts."""
    lines = _lookup_emitted().text.split("\n")
    op = next(line.split()[1] for line in _of(lines, "op ") if " enc=one_hot " in line)
    calls = {str(k) for k, line in enumerate(_of(lines, "call ")) if line.split()[1] == op}
    accepted = _lookup_checked("enc=one_hot").rejected
    return next(i for i, line in enumerate(_of(lines, "why ")) if line.startswith("why rule ") and i not in accepted
                and calls & set(line.split()[3].split(",")))


def _lookup_checked(enc: str):
    """lookup_mlp's certificate with its embedding's input declared ``enc``, as the bound lines of a derivation, in a
    what-if (its decided reads, `CREDIT` and Python's analyses accepted)."""
    e = _lookup_emitted()
    lines = [line.replace("enc=one_hot", enc) if line.startswith("op ") else line for line in e.text.split("\n")]
    return certificate.check([certificate.rebound(e, lines)], certificate.DECIDED | CREDIT | certificate.TRUSTED)[0]


def over_claimed(derive) -> tuple:
    """`certificate.emit` of ``derive`` by an engine that sees no role gap (`solve._role_gaps`): its attained changes
    keep the roles the core's lower replay drops, the over-claims the core must refuse."""
    with mock.patch.object(solve, "_role_gaps", lambda readings: False):
        return certificate.emit(derive)


def _classes(emitted: list[certificate.Emitted]) -> list[certificate.Emitted]:
    """``emitted`` with its loss input's class count declared, 10 (a zoo graph's is not: no proved loss law,
    `certificate._loss_law`), duals re-solved."""
    def declared(line: str) -> str:
        return line.replace(" lossDim=0 ", " lossDim=10 ") if line.startswith("op ") and " loss=1 " in line else line
    return certificate.redual([certificate.rebound(e, list(map(declared, e.text.split("\n")))) for e in emitted])


def _lines() -> list[str]:
    return _emitted().text.split("\n")


def _checked(lines: list[str], accept: frozenset = certificate.DECIDED, rebound: bool = False, of=_emitted):
    """``lines`` checked as ``of()``'s, a what-if reading every trusted key as sent (with ``accept`` and `CREDIT`);
    ``rebound``: as a derivation whose bound lines they are (their digest recomputed)."""
    e = of()
    emitted = certificate.rebound(e, lines) if rebound else replace(e, text="\n".join(lines))
    return certificate.check([emitted], accept | CREDIT | certificate.TRUSTED if accept else certificate.TRUSTED)[0]


def _index(name: str) -> int:
    return [str(v) for v in _emitted().variables].index(name)


def _of(lines: list[str], prefix: str) -> list[str]:
    return [line for line in lines if line.startswith(prefix)]


def _point() -> list[Fraction]:
    return [Fraction(q) for q in _of(_lines(), "point ")[0].split()[1:]]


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
    return next(w for v, w in report.verdicts.items() if str(v) == name)


def _uncertified(name, reason: str = ""):
    """A reading: the exponent ``name`` (or the one ``name()`` gives) uncertified, its verdict naming ``reason``."""
    def read(report) -> bool:
        verdict = _verdict(report, name() if callable(name) else name)
        return verdict.startswith("uncertified") and reason in verdict
    return read


def _certified(name: str):
    return lambda report: _verdict(report, name) == "certified"


def _clean_chain(reports):
    report, = reports
    return _certified(CLEAN)(report)


def _clean():
    return _checked(_lines())


def _strict_clean_lines() -> list[str]:
    """The emitted certificate with `CLEAN`'s step weighing the row `CLEAN <= Dshared[b_h1]` (a rule term of `b_h1`'s
    complete shared call) and that variable's recipe bound: no decided read."""
    return _pin(_lines(), _index(CLEAN), _v("Dshared[b_h1]"))


CONTROL = "bad row\nsolve\n0 0 certified 0 fragment - - - -\x00tail"


def _unemitted_lines() -> list[str]:
    """`_strict_clean_lines` with the first row `CLEAN`'s step weighs justified by no rule."""
    lines = _strict_clean_lines()
    target = _index(CLEAN)
    step = next(line for line in lines if line.startswith(f"step {target} "))
    row = next(iter(certificate.entries(step.split()[2])))
    index = [i for i, line in enumerate(lines) if line.startswith("why ")][row]
    lines[index] = "why none unemitted " + quote(CONTROL, safe="")
    return lines


def _unemitted() -> certificate.Emitted:
    e = _emitted()
    return certificate.Emitted("\n".join(_unemitted_lines()), e.variables, e.bound_digest, e.solution)


def _control():
    return _checked(_unemitted_lines(), frozenset())


def _strict_clean():
    return _checked(_strict_clean_lines(), frozenset())


def _strict(edit):
    """`_strict_clean`'s lines edited by ``edit``, checked strictly."""
    return _checked(edit(_strict_clean_lines()), frozenset())


def _without_rows(drop: set[int]) -> certificate.Emitted:
    """The emitted certificate with rows ``drop`` left out and x* the lex maximum of the rest, as an engine whose LP
    lacked them would emit it (its solution that maximum; `CLEAN`'s dual over the masked rows relaxed to `0 <= 1`)."""
    emitted, lines = _emitted(), _lines()
    rows = [(certificate.entries(line.split()[2]), Fraction(line.split()[1])) for line in _of(lines, "row ")]
    masked = {k for k, why in enumerate(_of(lines, "why ")) if why.startswith("why none ")}
    kept_at = [k for k in range(len(rows)) if k not in drop]
    kept = [rows[k] for k in kept_at]
    unmasked = [({}, Fraction(1)) if k in masked else rows[k] for k in kept_at]
    order = [int(line.split()[1]) for line in _of(lines, "step ")]
    n, fixed, steps = len(emitted.variables), {}, {}
    poly, clean = Polyhedron(kept, n), _index(CLEAN)
    for t in order:
        steps[t] = bounding_dual(Polyhedron(unmasked, n) if t == clean else poly, fixed, {t: Fraction(1)})
        assert t != clean or not {kept_at[r] for r in steps[t]} & masked, "the clean dual weighs a relaxed row"
        fixed[t] = dual_value(kept, steps[t], {t: Fraction(1)}, [fixed.get(i, Fraction(0)) for i in range(n)])
    point = complete_point(kept, n, fixed)
    rows_at = [i for i, line in enumerate(lines) if line.startswith("row ")]
    whys_at = [i for i, line in enumerate(lines) if line.startswith("why ")]
    gone = {rows_at[k] for k in drop} | {whys_at[k] for k in drop}
    out = []
    for i, line in enumerate(lines):
        if i in gone:
            continue
        if line.startswith("point "):
            line = "point " + " ".join(map(str, point))
        elif line.startswith("step "):
            t = int(line.split()[1])
            line = f"step {t} {sc.form_text(steps[t])}"
        out.append(line)
    return certificate.Emitted("\n".join(out), emitted.variables, emitted.bound_digest, fixed)


def rule_rows(*variables: str) -> set[int]:
    """The rule rows of mlp's ``variables``."""
    names = [str(v) for v in _emitted().variables]
    targets = {str(names.index(v)) for v in variables}
    return {k for k, why in enumerate(_of(_lines(), "why ")) if why.split()[1:2] == ["rule"]
            and why.split()[2] in targets}


def missing() -> set[int]:
    """Mlp's two `act_lipschitz` terms, the rule rows of `Dshared[h1]` and `Dlocal[h1]`."""
    return rule_rows("Dshared[h1]", "Dlocal[h1]")


def _missing(drop: set[int]):
    """Hole M1: rows ``drop`` left out under the same bound lines, the premises the rest of its rows rest on stated
    (`UNSTATED`), checked in a what-if."""
    emitted = _without_rows(drop)
    lines = [*emitted.text.split("\n"), *(f"stated {quote(p, safe='')}" for p in UNSTATED)]
    return certificate.check([certificate.rebound(emitted, lines)],
                             certificate.DECIDED | CREDIT | certificate.TRUSTED)[0]


def _emitted_term(report) -> bool:
    """`CLEAN` uncertified by a rebuilt row bounding a `Dlocal` variable with a term a `shared` call emits."""
    found = re.search(r"x\* violates a row the recipe imposes \(a term of call (\d+) bounding variable (\d+)\)",
                      _verdict(report, CLEAN))
    return found is not None and "channel=shared" in _of(_lines(), "call ")[int(found[1])].split() \
        and str(_emitted().variables[int(found[2])]).startswith("Dlocal[")


def undrawn(line: str) -> str:
    """An op line with its parameter's stored law a non-draw (orthogonal) one, and the law read of it."""
    return line.replace(" store=normal ", " store=orthogonal ").replace(" law=gaussian ", " law=undrawn ")


def _op(field: str, value: str, accept: frozenset = certificate.DECIDED, op: int = 0, omit: str = "", edit=None):
    """Mlp's certificate with the premises its rows rest on stated (`UNSTATED`) and op ``op``'s ``field`` at ``value``
    (or edited by ``edit``; in the strict check no desideratum enabled), checked as a derivation whose bound lines
    these are."""
    def edited(line: str) -> str:
        if line.startswith(f"op {op} "):
            return edit(line) if edit else re.sub(rf" {field}=\S+", f" {field}={value}", line)
        return line.replace("ds=non_lazy|", "ds=") if line.startswith("assume ") and not accept else line
    lines = [edited(line) for line in _lines() if line != f"stated {quote(omit, safe='')}"]
    return _checked(lines + [f"stated {quote(p, safe='')}" for p in UNSTATED], accept, rebound=True)


def _uncapped_name() -> str:
    return CLEAN


def _uncapped() -> int:
    """`CLEAN`, of a kind the recipe does not cap, at 0 in x*; the faults below start from `_unemitted_lines`, where
    it is uncertified."""
    assert _emitted().variables[_index(CLEAN)].kind in ("sigma", "mu") and _point()[_index(CLEAN)] == 0
    return _index(CLEAN)


def _desideratum():
    """Hole 2: `x_t <= x*_t` labelled a desideratum certifies `t`."""
    t = _uncapped()
    return _checked(_appended(_unemitted_lines(), f"row {_point()[t]} {t}:1", "why desideratum non_lazy", t, "{new}:1"))


def _v(name: str) -> int:
    return _index(name)


def _bound():
    """Hole 5: a recipe bound on a parameter scale."""
    t = _uncapped()
    return _checked(_appended(_unemitted_lines(), f"row 0 {t}:1", f"why bound {t}", t, "{new}:1"))


def _other_tensor():
    """Hole 5: a rule term of one op bounding another tensor's variable of the same kind: the certified exponent's
    term row and bound row of variable `a` moved to `b`."""
    lines, point = _lines(), _point()
    rows, whys = _of(lines, "row "), [line.split()[1:] for line in _of(lines, "why ")]
    variables = _emitted().variables
    target = _index(CLEAN)
    dual = certificate.entries(next(line for line in _of(lines, "step ") if line.split()[1] == str(target)).split()[2])
    for i in dual:
        if whys[i][0] != "rule":
            continue
        a = int(whys[i][1])
        bound = next((j for j in dual if whys[j] == ["bound", str(a)]), None)
        for b, v in enumerate(variables):
            moved = {(b if k == a else k): q for k, q in certificate.entries(rows[i].split()[2]).items()}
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
    lines, point = _unemitted_lines(), _point()
    whys = _of(lines, "why ")
    i = next(k for k, w in enumerate(whys) if w.startswith("why none "))
    _, _, form = _of(lines, "row ")[i].split()
    value = sum(q * point[k] for k, q in certificate.entries(form).items())
    rows = [k for k, line in enumerate(lines) if line.startswith("row ")]
    return _checked([f"row {value - 1} {form}" if k == rows[i] else line for k, line in enumerate(lines)])


FORWARD = "random forward independence"     # stated for W_h1 and W_out; `sigma[W_h1]`'s row 14 rests on it at W_h1
UNSTATED = ("non-lazy tensor at W_in",)     # the premise mlp's rows rest on, unstated
PROPAGATION = "propagation split's draw law"      # the premise of the propagation split a gain helper reads


@cache
def _tanh_emitted() -> certificate.Emitted:
    """mlp's certificate with tanh layers: no homogeneous chain, so no op's forward row takes the limit route and
    `sigma[W_h1]` reads `FORWARD` at W_h1."""
    return certificate.emit(lambda: derive_for(M.mlp(act="tanh"), ADAM))[1][0]


def _forward(how: str = ""):
    """The tanh certificate with `FORWARD` (stated for W_h1) also listed decided ``how``, when given."""
    lines = _tanh_emitted().text.split("\n")
    return _checked(lines + [f"decided {quote(FORWARD, safe='')} {how}"] * bool(how), rebound=True, of=_tanh_emitted)


def _forward_dropped(of):
    """``of()``'s certificate without `FORWARD` stated for W_h1: only the limit route may leave sigma[W_h1] free of it."""
    token = f"stated {quote(FORWARD, safe='')} W_h1"
    e, = _classes([of()])
    return _checked([line for line in e.text.split("\n") if line != token], rebound=True, of=lambda: e)


@cache
def _callable_emitted() -> certificate.Emitted:
    """mlp(2) under a supplied (L2) loss law: no proved continuity or nonzero gradient at the zero readout."""
    g = Graph()
    n = g.dim("hidden", width=1)
    h = g.input("x", g.dim("in"))
    for i in range(2):
        h = g.act(g.bias(g.linear(h, n, "W_in" if i == 0 else f"W_h{i}"), f"b{i}", zero_init=True), "relu", f"h{i}")
    y = g.bias(g.linear(h, g.dim("out"), "W_out"), "b_out", zero_init=True)
    g.loss(y, Objective(lambda y, targets: y, "sum", "mean", "mean"))
    return _classes(certificate.emit(lambda: derive_for(g, ADAM))[1])[0]


def _callable_loss(forged: bool) -> certificate.Report:
    """The certificate checked as emitted (the law refused), or with the law's name forged to cross-entropy (the core's
    law check bypassed)."""
    e = _callable_emitted()
    text = e.text.replace("lossLaw=callable", "lossLaw=cross_entropy") if forged else e.text
    bound = certificate.digest([line for line in text.split("\n") if line.startswith(certificate.BOUND)])
    return certificate.check([replace(e, text=text, bound_digest=bound)], certificate.TRUSTED)[0]


@cache
def _relu_sgd_emitted() -> certificate.Emitted:
    return _classes(certificate.emit(lambda: derive_for(M.mlp(2), SGD))[1])[0]


def _knocked(*premises) -> certificate.Report:
    """mlp(2)'s SGD certificate without ``premises`` stated: its gradient route marks W_in, b_in, W_h1 and b_h1."""
    return knocked_reports([_relu_sgd_emitted()], [p.name for p in premises], certificate.TRUSTED)[0]


def _reads_forward_by_limit(report) -> bool:
    return "W_h1" in report.limit["forward"][0]


GATE = "attained gate change"      # a decay gate's attained change: its READINGS row's premise


@cache
def _gate_emitted() -> certificate.Emitted:
    return certificate.emit(lambda: derive_for(M.mlp(2, "bounded_decay"), ADAM))[1][0]


def _gate_checked(stated: bool):
    """The decay-gate mlp's certificate with `GATE`'s stated line, or without it."""
    e, token = _gate_emitted(), quote(GATE, safe="")
    lines = [line for line in e.text.split("\n") if stated or line != f"stated {token}"]
    bound = certificate.digest([line for line in lines if line.startswith(certificate.BOUND)])
    emitted = certificate.Emitted("\n".join(lines), e.variables, bound, e.solution)
    return certificate.check([emitted], certificate.DECIDED | certificate.TRUSTED)[0]


def _gate_change_refused(report) -> bool:
    """A rule row (the gate's attained change) refused for reading `act_lipschitz` not shown attained."""
    return any(why.startswith("call ") and why.endswith("act_lipschitz's reading is not shown attained")
               for why in report.rejected.values())


@cache
def _cropped_change(crop: bool) -> certificate.Report:
    """A linear into the loss, through a crop (`spatial_transform`) or not: the crop's attained change is a lower replay
    of its passthrough, which its table leaves unattained."""
    g = Graph()
    a = g.linear(g.input("x", g.dim("d", base_size=4), encoding="dense"), g.dim("w", width=1), "a")
    b = g.linear(a, g.dim("o", base_size=4), "b")
    g.loss(g.spatial_transform(b, "z", ("pad", (-1, 0), 0)) if crop else b)
    emitted, = certificate.emit(lambda: derive_for(g, ADAM))[1]
    return certificate.check([emitted], certificate.DECIDED | CREDIT | certificate.TRUSTED)[0]


def _crop_refused(report) -> bool:
    return bool(report.verdicts) and all(re.search(r"call \d+: passthrough dx0's reading is not shown attained$", v)
                                         for v in report.verdicts.values())


def _lower_replay_refused(report) -> bool:
    """A lower change replay refused for reading `sign_update_coherence` not shown attained."""
    return any(re.search(r"call \d+: sign_update_coherence's reading is not shown attained$", why)
               for why in (*report.verdicts.values(), *report.rejected.values()))


def _input_below_its_change(below: bool = True):
    """Mlp's certificate with the grown action unstated; ``below``: the first hidden input's forward scale at -2, so
    the own update's term falls below the grown part's at x*."""
    lines, k = _lines(), _index("F[h0]")
    grown = "stated " + rulecheck_fields.token(ATTAINED_GROWN_ACTION_ON_A_NEW_VECTOR.name)
    assert grown in lines
    return _checked([" ".join("-2" if below and i == 1 + k else w for i, w in enumerate(line.split()))
                     if line.startswith("point ") else line
                     for line in lines if line.split(" ")[:2] != grown.split(" ")], rebound=True)


BOUNDED = "step 0 0:1\nub 0:1 L -\npoint 3 0"        # one upper bound, on a form whose value at x* is 3
BOUND_OK = OK + "\nub 0 certified 3 syntactic - - - -"


def _routed(reply: str) -> str:
    """``reply`` with a backward route marking ``x`` on bound 0."""
    return reply.replace("limit backward - planted", "limit backward x 0")


def _bound_report(forged: bool):
    """mlp's upper bound on the loss input's init scale, with the premise it rests on stated, its multipliers forged
    empty or not."""
    lines = _lines() + ["stated " + quote("non-lazy tensor at W_in", safe="")]
    if forged:
        lines = [re.sub(r"^(ub \S+ L )\S+", r"\1-", line) for line in lines]
    return _checked(lines, accept=certificate.DECIDED | {"credit propagation_split"}, rebound=True)


def _premises(drop: str = "", add: str = ""):
    """The certificate with the `stated` lines ``drop`` (a premise: each of its lines; a premise and its op: that one)
    left out and the line ``add`` added."""
    token = " ".join(quote(part, safe="") for part in drop.split(" @ "))
    gone = (lambda line: line == f"stated {token}") if " @ " in drop else \
        (lambda line: line.split(" ")[:2] == ["stated", token])
    return _checked([line for line in _lines() if not (drop and gone(line))] + [add] * bool(add), rebound=True)


def _split_unstated(report) -> bool:
    """Some row rejected for reading the propagation split without its premise stated."""
    return any(f"propagation_split rests on {PROPAGATION}, not stated" in why for why in report.rejected.values())


def _graph_edited():
    lines = _lines()
    return _checked([line.replace("outsize=width:1", "outsize=width:2", 1) if line.startswith("op 1 ") else line
                     for line in lines])


COHERENT = frozenset({"init coherence"})
BELOW_ONE = "propagation share (provenance.derive_propagation: a share below 1 or none)"


def _contraction(contracts: bool):
    """Mlp's certificate at a stated share below 1, `W_h1` contracting (fan-out 1) where ``contracts``."""
    def edit(line: str) -> str:
        if line.startswith("assume "):
            return line.replace("prd=1", "prd=width:-1/2")
        return line.replace(" pout=width:1", " pout=1", 1) if contracts and line.startswith("op 3 ") else line
    return _checked([edit(line) for line in _lines()], COHERENT, rebound=True)


def _share_row() -> int:
    """The row of `W_h1`'s delta call 17 bounding its shared change."""
    return [line.split()[:3] for line in _of(_lines(), "why ")].index(["why", "rule", str(_index("Dshared[W_h1]"))])


def _assume(old: str, new: str, accept: frozenset = certificate.DECIDED, rebound: bool = True):
    lines = [line.replace(old, new) if line.startswith("assume ") else line for line in _lines()]
    return _checked(lines, accept, rebound)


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


def _rejected(row, reason: str):
    """A reading: row ``row`` (or the one ``row()`` gives) rejected, naming ``reason``."""
    return lambda report: reason in report.rejected.get(row() if callable(row) else row, "")


@cache
def _gain_emitted():
    """A covered non-lazy row: an input gain at init, unlike a linear map's upper-only sign update."""
    g = Graph()
    d = g.dim("d", width=1)
    w = g.gain(g.input("x", d, encoding="dense"), "w", dims=(d,))
    g.loss(g.linear(w, g.dim("out"), "b"), MSE)
    a = Assumptions(gradient_scale=GradientScale.INIT)
    return certificate.emit(lambda: derive_for(g, ADAM, a))[1][0]


def _gain_row(old="", new=""):
    lines = _gain_emitted().text.splitlines()
    if old:
        lines = [line.replace(old, new) if line.startswith(("op 0 ", "assume ")) else line for line in lines]
    return _checked(lines, rebound=True, of=_gain_emitted)


RESIDUAL_PREMISES = ("per-layer buffers differ", "writes mean zero over depth")


@cache
def _stack_emitted(tied: bool):
    """The pre-norm stack's third solve; ``tied``: W_b shared by every layer, so the core cannot show the block's
    writes flip under its own draws (`DepthTie.decide`) and the residual claims keep their depth premises."""
    graph = M.prenorm_mlp_stack()
    if tied:
        graph.tie_depth("W_b")
    return certificate.emit(lambda: derive_for(graph, ADAM))[1][2]


def _residual_depth_bound(drop: str = "", tied: bool = True):
    """`_stack_emitted(tied)` with the other forward premises and the residual claims' premises stated, but
    ``drop``: its require rows (`residual_depth_bound`'s `.require` arm) rest on both unless the writes flip."""
    gone = rulecheck_fields.token(drop)
    lines = [line for line in _stack_emitted(tied).text.splitlines()
             if not line.startswith("decided ") and not (line.startswith("stated ") and line.split()[1] == gone)]
    for name in (*RESIDUAL_PREMISES, DEPTH_TIED_BLOCKS.name, "random forward independence",
                 "unbuilt change independence", "vanishing Z-dot"):
        if name != drop and f"stated {rulecheck_fields.token(name)}" not in lines:
            lines.append(f"stated {rulecheck_fields.token(name)}")
    return _checked(lines, certificate.DECIDED | {"decided premise"}, rebound=True, of=lambda: _stack_emitted(tied))


def _require_unstated(report) -> bool:
    """A listed row (not the rebuild of the recipe's rows) is refused for it."""
    return any(f"residual_depth_bound rests on {p}, not stated" in t
               for t in report.rejected.values() for p in RESIDUAL_PREMISES)


def _new_row() -> int:
    return len(_of(_lines(), "row "))


def _desideratum_row() -> int:
    return _of(_gain_emitted().text.splitlines(), "why ").index("why desideratum non_lazy")


def _calls_in(lines: list[str], pattern: str, replacement) -> list[str]:
    return [re.sub(pattern, replacement, line) if line.startswith("call ") else line for line in lines]


def _dropped_changes():
    """Mlp's certificate from an engine whose `solve._bound_var` makes no change variable of h1, checked with Python's
    analyses read as sent."""
    made = solve._bound_var

    def lossy(ctx, terms, var, *rest, **options):
        return None if var.kind.startswith("D") and var.owner == "h1" else made(ctx, terms, var, *rest, **options)
    with mock.patch.object(solve, "_bound_var", lossy):
        return certificate.check([certificate.emit(lambda: derive_for(M.mlp(), ADAM))[1][0]], certificate.TRUSTED)[0]


@cache
def _frozen() -> certificate.Emitted:
    """The certificate of mlp with W_h1 frozen: no update scale of it."""
    graph = M.mlp()
    graph.freeze("W_h1")
    return certificate.emit(lambda: derive_for(graph, ADAM))[1][0]


def _relabelled(old: str = "", new: str = ""):
    """`_frozen` with ``old`` replaced by ``new`` in its op lines (a frozen parameter read as trained, a zero start as
    drawn), checked strictly as a derivation whose bound lines these are."""
    lines = [line.replace(old, new) if old and line.startswith("op ") else line for line in _frozen().text.split("\n")]
    return certificate.check([certificate.rebound(_frozen(), lines)], certificate.TRUSTED)[0]


@cache
def _joined(how: str) -> certificate.Emitted:
    """Two lookups' outputs joined into a normed sum: a bare ``"add"``, an interpolation (``"lerp"``), or one output
    added to itself (``"self"``)."""
    g = Graph()
    d = g.dim("d", width=1)
    a = g.linear(g.input("x", g.dim("in")), d, "wa")
    b = g.linear(g.input("y", g.dim("in2")), d, "wb")
    s = g.lerp(a, b, "s", "fac") if how == "lerp" else g.add(a, a if how == "self" else b, "s")
    g.loss(g.linear(g.norm(s, "ln"), g.dim("out"), "head"), CROSS_ENTROPY)
    return certificate.emit(lambda: derive_for(g, ADAM))[1][0]


def _sum(how: str):
    """`_joined`'s derivation without its stated non-laziness of the norm, checked with Python's analyses read as sent:
    its row rests on the core's coverage alone."""
    e = _joined(how)
    premise = "stated " + rulecheck_fields.token(non_lazy_tensor("ln").name)
    lines = [line for line in e.text.split("\n") if line != premise]
    return certificate.check([certificate.rebound(e, lines)], certificate.TRUSTED)[0]


def _declared(field: str = ""):
    """The self-sum's certificate with ``field`` sent on the sum's op line (the core decides what an op adds)."""
    e = _joined("self")
    lines = [line + field if line.startswith("op ") and " out=s " in line else line for line in e.text.split("\n")]
    return certificate.check([certificate.rebound(e, lines)], certificate.TRUSTED)


def _trusting(es: list[certificate.Emitted], but: str) -> frozenset:
    """`DECIDED`, `CREDIT` and each `trusted <key>` family ``es``' checks name (`Core/Trust.lean`) but ``but``,
    accepted until they name no other: the what-if under which a plant reaches the trusted key it plants."""
    accept = certificate.DECIDED | CREDIT
    while True:
        named = {f for r in certificate.check(es, accept) for f, _ in (*r.blockers.values(), *r.step_blockers.values())
                 if f.startswith("trusted ") and f != but} - accept
        if not named:
            return accept
        accept |= named


@cache
def _tied_roundtrip(tied: bool) -> certificate.Emitted:
    """tied_roundtrip's certificate under Adam: ``tied``, the input of its use `Wf` is built through `W`'s transpose."""
    return certificate.emit(lambda: derive_for(M.tied_roundtrip(tied), ADAM), ADAM)[1][0]


def _own_rows(tied: bool) -> certificate.Report:
    """tied_roundtrip's certificate (``tied``: `Wf`'s input carries `W`'s own rows), every trusted key read as sent."""
    e = _tied_roundtrip(tied)
    return certificate.check([e], _trusting([e], ""))[0]


def _reads_split(out: str):
    """A reading: some coefficient uncertified because the core reads ``out``'s forward split (`Split.decide`)."""
    return lambda r: any(f"{out}'s forward reads are split" in v for v in r.verdicts.values())


def _coherent(entry: str | None) -> certificate.Report:
    """mlp's certificate with ``entry`` declared read coherent at init (`ic`), checked as its bound lines."""
    return _checked([re.sub(r" ic=\S+", f" ic={entry}", line) if entry and line.startswith("assume ") else line
                     for line in _lines()], rebound=True)


def _copies(op: int, edit=lambda line: line, common: str | None = None) -> certificate.Report:
    """mlp's Adam certificate with op ``op``'s line edited by ``edit`` and the copies of ``common`` declared to share a
    common part (`cc`), checked as its bound lines, Python's analyses and decisions read as sent."""
    e = _stepped(ADAM)
    lines = [edit(line) if line.startswith(f"op {op} ") else
             re.sub(r" cc=\S+", f" cc={common}", line) if common and line.startswith("assume ") else line
             for line in e.text.split("\n")]
    return certificate.check([certificate.rebound(e, lines)], certificate.TRUSTED | certificate.DECIDED | CREDIT)[0]


def _step_names(key: tuple[str, str], reason: str):
    """A reading: step coefficient ``key`` uncertified, naming ``reason``."""
    return lambda r: r.steps[key].startswith("uncertified") and reason in r.steps[key]


def _steps_name(reason: str):
    """A reading: some step coefficient uncertified, naming ``reason``."""
    return lambda r: any(v.startswith("uncertified") and reason in v for v in r.steps.values())


@cache
def _adam(model) -> certificate.Emitted:
    """``model``'s first certificate with Adam's step coefficients."""
    return certificate.emit(lambda: derive_for(model(), ADAM), ADAM)[1][0]


def _edited(e: certificate.Emitted, edit) -> certificate.Report:
    """``e`` with its lines edited by ``edit``, checked as its bound lines, Python's analyses and decisions read as
    sent."""
    lines = [edit(line) for line in e.text.split("\n")]
    return certificate.check([certificate.rebound(e, lines)], certificate.TRUSTED | certificate.DECIDED | CREDIT)[0]


def _repeat(common: bool) -> certificate.Report:
    """The grouped-query transformer's certificate, its repeats' copies declared to share a common part or not
    (`cc`)."""
    return _edited(_adam(lambda: M.deep_transformer(kv_groups=True)), lambda line: line if common or not
                   line.startswith("assume ") else re.sub(r" cc=\S+", " cc=-", line))


def _shared(own: str) -> certificate.Report:
    """prenorm_mlp_stack's certificate, its block owning the parameters ``own``."""
    return _edited(_adam(M.prenorm_mlp_stack), lambda line: re.sub(r"^(stream \S+ \S+) \S+", rf"\1 {own}", line))


def _step_certified(key: tuple[str, str]):
    return lambda r: r.steps[key] == "certified"


def _vt(line: str, old: str, new: str) -> str:
    """An op line with ``old`` replaced by ``new`` in its valued term (`vt`)."""
    sent = re.search(r" vt=(\S+)", line)[1]
    term = unquote(sent)
    assert old in term
    return line.replace(f" vt={sent}", f" vt={rulecheck_fields.token(term.replace(old, new))}")


def _names(family: str):
    """A reading: some coefficient's blocker is ``family``."""
    return lambda r: family in {f for f, _ in (*r.blockers.values(), *r.step_blockers.values())}


def _budgeted(planted: bool) -> certificate.Report:
    """mlp's certificate, W_in's own-change budget ``planted`` off one (`budget=width:-1`, a no-safe trusted value),
    with each trusted key the clean one's checks name read as sent."""
    e = _emitted()
    lines = [line.replace(" budget=1 ", " budget=width:-1 ") if planted and " out=W_in " in line else line
             for line in e.text.split("\n")]
    assert not planted or lines != e.text.split("\n")
    return certificate.check([certificate.rebound(e, lines)], _trusting([e], ""))[0]


@cache
def _relu_emitted() -> certificate.Emitted:
    """The relu mlp's certificate under Adam with its loss law declared (`_classes`)."""
    from tests.derivation_grid import GRAPHS
    return _classes(certificate.emit(lambda: derive_for(GRAPHS["mlp2_relu"](), ADAM))[1])[0]


def _relu_routes(dropped: str = "") -> certificate.Report:
    """`_relu_emitted`'s check with its bound line ``dropped`` (none: as emitted), every Python analysis read as sent."""
    e = _relu_emitted()
    lines = [line for line in e.text.split("\n") if line != dropped]
    assert not dropped or len(lines) < len(e.text.split("\n"))
    return certificate.check([certificate.rebound(e, lines)], certificate.TRUSTED)[0]


def _positioned(edit: str = "") -> certificate.Report:
    """mlp's certificate, W_h1's op line ``edit``ed (`peff`: its graph's P_eff growing; `positions`: a wire P_eff off
    the core's fixed one; both false), with each trusted key the clean one's checks name read as sent."""
    e = _emitted()
    old, new = {"": ("", ""), "peff": (" pgraph=1 ", " pgraph=width:1 "),
                "positions": (" positions=1 ", " positions=width:1 ")}[edit]
    lines = [line.replace(old, new) if edit and " out=W_h1 " in line else line for line in e.text.split("\n")]
    assert not edit or lines != e.text.split("\n")
    return certificate.check([certificate.rebound(e, lines)], _trusting([e], ""))[0]


@cache
def _prefix_emitted(growing: bool) -> certificate.Emitted:
    """Linear uses applied along a prefix dim, ``growing`` with width or fixed at 4."""
    g = Graph()
    p, d, n = g.dim("p", base_size=4, **({"width": 1} if growing else {})), g.dim("d", width=1), g.dim("in")
    h = g.act(g.linear(g.input("x", (p, n)), d, "W_in", over=(n,)), "relu", name="a")
    g.loss(g.linear(g.linear(h, d, "W", over=(d,)), g.dim("out"), "head", over=(d,)), CROSS_ENTROPY)
    return certificate.emit(lambda: derive_for(g, ADAM))[1][0]


def _prefixed(growing: bool) -> certificate.Report:
    """`_prefix_emitted`'s certificate, each other trusted key its checks name read as sent."""
    e = _prefix_emitted(growing)
    return certificate.check([e], _trusting([e], "trusted positions"))[0]


def _termless(forged: bool, spelled: str = "") -> certificate.Report:
    """mlp's certificate, W_in's term ``forged`` away (left out, or ``spelled`` `prog=-`) with its gradient flow left
    at its absent spelling (no `sends`, no `live`: no edge, no use), with each other trusted key the forgery's checks
    name read as sent."""
    e = _emitted()
    forgery = certificate.rebound(e, [re.sub(r" prog=\S+", spelled, line) if " out=W_in " in line else line
                                      for line in e.text.split("\n")])
    assert forgery.text != e.text
    return certificate.check([forgery if forged else e], _trusting([forgery], "trusted sends"))[0]


def _unpremised(planted: bool) -> certificate.Report:
    """mlp's Adam certificate without `dense gradient support` (and its remainder) stated where ``planted``, each trusted
    key the clean one's checks name read as sent: no gradient is shown not to vanish, so none is attained."""
    e = _stepped(ADAM)
    lines = [line for line in e.text.split("\n")
             if not (planted and line.startswith("stated dense%20gradient%20support"))]
    assert not planted or len(lines) < len(e.text.split("\n"))
    return certificate.check([certificate.rebound(e, lines)], _trusting([e], ""))[0]


def _every(family: str):
    """A reading: every coefficient uncertified, each by ``family``, every row rejected and no use read independent,
    covered or through the master theorem."""
    return lambda r: all(v.startswith("uncertified") for v in r.verdicts.values()) and \
        {f for f, _ in r.blockers.values()} == {family} and r.rows[0] == 0 and r.indep == r.covered == () and \
        all(names == () for names, _, _ in r.limit.values())


def _held_selection(value: str) -> certificate.Report:
    """mlp's certificate with the declared `hs` (held selection) at ``value``, every trusted key read as sent."""
    lines = [line.replace(" hs=0 ", f" hs={value} ") if line.startswith("assume ") else line for line in _lines()]
    return _checked(lines, rebound=True)


NOISE = frozenset({"noise channel"})      # the what-if under which a noise source's rows are not asked for


def _unswept(skipped: bool):
    """A dropout mlp's certificate, from an engine that ``skipped`` the noise sweep (no noise or trained-scale
    variable), checked with the noise channel's rows accepted unrebuilt."""
    with mock.patch.object(solve, "_noise_channels", (lambda graph: ()) if skipped else solve._noise_channels):
        emitted = certificate.emit(lambda: derive_for(M.dropout_mlp(), ADAM))[1][0]
    return certificate.check([emitted], NOISE | certificate.TRUSTED)[0]


@cache
def _streamed() -> certificate.Emitted:
    """A one-block residual stream with a free branch multiplier."""
    g = Graph()
    d = g.dim("d", width=1)
    h = g.stream(g.linear(g.input("x", g.dim("in")), d, "embed"), "stream", depth=Mono.of(depth=1))
    h = g.residual(h, g.linear(g.act(h, "relu", name="a"), d, "W"), "block", scale=None)
    g.loss(g.linear(h, g.dim("out"), "head"), CROSS_ENTROPY)
    return certificate.emit(lambda: derive_for(g, ADAM))[1][0]


def _moved(kind: str = ""):
    """`_streamed`'s certificate with its first ``kind`` variable renamed to the input's, or for ``"alpha"`` the
    activation's op line declared a free multiplier (none: unedited), checked with depth tying accepted."""
    e = _streamed()
    lines = e.text.split("\n")
    if kind == "alpha":
        lines = [line.replace(" factor=_ ", " factor=free ") if line.startswith("op ") and " out=a " in line else line
                 for line in lines]
    elif kind:
        at = next(i for i, line in enumerate(lines) if line.startswith("var ") and line.split()[2] == kind)
        lines[at] = " ".join(lines[at].split()[:3] + ["x"])
    return certificate.check([certificate.rebound(e, lines)], frozenset({"depth tying", "depth", "trusted"}))[0]


def _unnumbered(name: str = ""):
    """A reading: every exponent uncertified by the graph's exponent ``name`` being no variable (none named: by any)."""
    return lambda report: all(f"{name} is no variable" in v for v in report.verdicts.values())


EARLIER, LATER = "sigma[W_out]", "mu[W_out]"      # consecutive lex steps of mlp


def _traded(permuted: bool = False):
    """A proposer's certificate of mlp with the row `EARLIER + LATER <= (their sum at x*) - 1` no rule emits (accepted
    in a what-if) and x* one lower in `EARLIER`: the lex maximum keeps `EARLIER` and has `LATER` one lower, so this x*
    is maximal only with `LATER` first. ``permuted``: its steps in that order, each then bounded by its duals."""
    emitted, lines = _emitted(), _strict_clean_lines()
    rows = [(certificate.entries(line.split()[2]), Fraction(line.split()[1])) for line in _of(lines, "row ")]
    point = [Fraction(q) for q in _of(lines, "point ")[0].split()[1:]]
    order = [int(line.split()[1]) for line in _of(lines, "step ")]
    e, t = _index(EARLIER), _index(LATER)
    trade = ({e: Fraction(1), t: Fraction(1)}, point[e] + point[t] - 1)
    x = complete_point([*rows, trade], len(point), {**{i: point[i] for i in order}, e: point[e] - 1})
    lines = _appended(lines, f"row {trade[1]} {sc.form_text(trade[0])}", "why none unemitted planted", e,
                      "{new}:1" if permuted else _of(lines, f"step {e} ")[0].split()[2])
    lines = ["point " + " ".join(map(str, x)) if line.startswith("point ") else line for line in lines]
    if permuted:
        at = {int(line.split()[1]): i for i, line in enumerate(lines) if line.startswith("step ")}
        lines[at[e]], lines[at[t]] = lines[at[t]], lines[at[e]]
    forged = replace(emitted, solution={i: x[i] for i in order})
    return certificate.check([certificate.rebound(forged, lines)], UNEMITTED | CREDIT | certificate.TRUSTED)[0]


@cache
def _coherent_emitted() -> certificate.Emitted:
    """A feature sum of relu outputs, coherent at init (`provenance.coherent_reads`), derived by an engine told to read
    it CLT (`init_coherent=()`)."""
    def graph() -> Graph:
        g = Graph()
        width = g.dim("width", width=1)
        hidden = g.act(g.linear(g.input("x", g.dim("in"), encoding="dense"), width, "W_in"), "relu", name="y")
        g.loss(g.linear(g.feature_reduce(hidden, width, g.dim("one", base_size=1), "sum", "sum", (2,), True),
                        g.dim("out"), "W_out"), CROSS_ENTROPY)
        return g
    return certificate.emit(lambda: derive_for(graph(), ADAM, Assumptions(init_coherent=())))[1][0]


def _coherent_sum(unset: bool):
    """`_coherent_emitted` checked with Python's analyses read as sent; ``unset``: its assumptions leaving
    `init_coherent` unset, as bound lines."""
    emitted = _coherent_emitted()
    lines = [line.replace(" ic=- ", " ic=_ ") if unset and line.startswith("assume ") else line
             for line in emitted.text.split("\n")]
    return certificate.check([certificate.rebound(emitted, lines)], certificate.TRUSTED)[0]


def _sum_row_undecided(report) -> bool:
    """The row bounding the sum's forward scale is rejected as reading init coherence the core does not decide."""
    emitted = _coherent_emitted()
    forward = [str(v) for v in emitted.variables].index("F[sum]")
    row = [why.split()[1:3] for why in _of(emitted.text.split("\n"), "why ")].index(["rule", str(forward)])
    return "reads init coherence" in report.rejected.get(row, "")


def _given(name: str, relabel: str = "", given: bool = True):
    """A proposer's certificate of mlp with exponent ``name`` given its solved value (``given``) and pinned in place of
    its step; ``relabel``: its `var` line naming it that kind (a fitted update passed off as a given init)."""
    emitted, lines = _emitted(), _strict_clean_lines()
    t = _index(name)
    kind, owner = _of(lines, f"var {t} ")[0].split()[2:]
    out = []
    for line in lines:
        if line.startswith(f"step {t} "):
            continue
        out.append(f"var {t} {relabel} {owner}" if relabel and line == f"var {t} {kind} {owner}" else line)
        if line.startswith("axis "):
            out += [f"given {t} {_point()[t]}"] * given + [f"pin {t}"]
    return certificate.check([certificate.rebound(emitted, out)], certificate.TRUSTED)[0]


def _echoed(name: str):
    """A reading: ``name`` reported given, never certified, and echoed with its value by every step holding it fixed."""
    def read(report) -> bool:
        given = {str(v): tuple((str(p), q) for p, q in held) for v, held in report.given.items()}
        held = [v for v, pins in report.pins.items() if name in map(str, pins)]
        return (_verdict(report, name) == "given"
                and all((name, _point()[_index(name)]) in given[str(v)] for v in held))
    return read


def _split(make):
    """`CLEAN`'s step bounded by a case split: ``make(dual, row, new, d)`` gives its proof's tokens and the disjunctions
    it adds (``dual``: the step's dual, ``row``: its first row as `bound@form`, ``new``: the next row index, ``d``: the
    next disjunction's index)."""
    lines = _strict_clean_lines()
    t = _index(CLEAN)
    k = [int(line.split()[1]) for line in _of(lines, "step ")].index(t)
    dual = certificate.entries(next(line for line in lines if line.startswith(f"step {t} ")).split()[2])
    _, bound, form = _of(lines, "row ")[next(iter(dual))].split()
    disj = len(_of(lines, "disj "))
    at = max(i for i, line in enumerate(lines) if line.startswith(("step ", "disj "))) + 1
    proof, extra = make(dual, f"{bound}@{form}", len(_of(lines, "row ")), disj)
    edited = [f"step {t} -" if line.startswith(f"step {t} ") else line for line in lines[:at]]
    return _checked(edited + extra + [f"proof {k} {proof}"] + lines[at:])


def _unrebuilt(moved: bool):
    """A split on a disjunction of the step's first row alone, which no desideratum gives; ``moved``: its child weighs
    the alternative's row in place of that row."""
    def make(dual, row, new, d):
        first = next(iter(dual))
        weights = {new if moved and i == first else i: q for i, q in dual.items()}
        return f"S {d} 1 L {sc.form_text(weights)}", [f"disj {row}"]
    return _split(make)


@cache
def _norm(crop: bool) -> certificate.Emitted:
    graph = Graph()
    d, w = graph.dim("d"), graph.dim("w", width=1)
    a = graph.linear(graph.input("x", d), w, "a")
    if crop:
        a = graph.spatial_transform(a, "z", ("pad", (-1, 0), 0))
    graph.loss(graph.linear(graph.norm(a, "n", gain=False), d, "b"))
    return certificate.emit(lambda: derive_for(graph, ADAM, Assumptions(desiderata=("non_lazy",))))[1][0]


def _divisor(zero=False, crop=False, omit=False):
    """The norm reads a or its crop z, not b; ``zero``: a's weight emitted zero-init, so the core decides a zero. Accept
    init coherence: a zero also disables the CLT check."""
    emitted = _norm(crop)
    # a zero-init weight is emitted with no draw and a known value (`certificate._law`)
    lines = [re.sub(r" law=\S+", " law=zero", line.replace(" store=normal ", " store=zero ", 1), count=1)
             if zero and line.startswith("op 0 ") else line
             for line in emitted.text.splitlines() if not line.startswith("decided ")
             and not (omit and line == "stated attained%20divisors%20at%20z")]
    # A zero or crop has no exact witness for the norm's non-lazy obligation; equicorrelated_sum rests on the last.
    lines.extend("stated " + quote(p) for p in ("random forward independence", "unbuilt change independence",
                                               "vanishing Z-dot", "attained divisors at b", "non-lazy tensor at n",
                                               ATTAINED_TRAINING_GRADIENT_SUM.name))
    return _checked(lines, frozenset({"init coherence"}), rebound=True, of=lambda: emitted)


@cache
def _attention() -> certificate.Emitted:
    return certificate.emit(lambda: derive_for(M.attention_block(), ADAM))[1][0]


def _attend_reads(drop: bool):
    """Isolate the variable's recipe calls from earlier desideratum checks. Drop the program of the softmax producing
    attend's weights: the core derives no logits read (`CertData.logitsOf`), so attend's calls find no scores
    operand."""
    lines = _attention().text.split("\n")
    attend = next(line for line in lines if line.startswith("op ") and " kind=attend " in line)
    weights = re.search(r" in=([^;\s]+)", attend).group(1)
    produces = lambda line: drop and line.startswith("op ") and f" out={weights} " in line
    lines = [re.sub(r" ds=\S+", " ds=-", line) if line.startswith("assume ")
             else re.sub(r" prog=\S+", " prog=-", line) if produces(line) else line for line in lines]
    return _checked(lines, certificate.DECIDED, rebound=True, of=_attention)


def _xf(edit, accept: frozenset = certificate.DECIDED):
    """Mlp's certificate with its `xf` lines edited by ``edit``, checked as a derivation whose bound lines these are."""
    return _checked(edit(_lines()), accept, rebound=True)


def _flat(lines: list[str]) -> list[str]:
    """W_h1's transform descriptor rebound to an orthogonalised step (flat, where Adam's is sign-like)."""
    return [re.sub("^xf W_h1 .*", "xf W_h1 spectral _", line) for line in lines]


def _w_h1_unreplayed(report, of=_emitted, params=("W_h1",)) -> bool:
    """A row a call of ``params``' ops justifies is rejected: no replayed term equals it."""
    lines = of().text.split("\n")
    ops = {line.split()[1] for line in _of(lines, "op ") for p in params if f" pname={p} " in f"{line} "}
    calls = {str(k) for k, line in enumerate(_of(lines, "call ")) if line.split()[1] in ops}
    rows = {i for i, line in enumerate(_of(lines, "why ")) if line.startswith("why rule ")
            and calls & set(line.split()[3].split(","))}
    return any("no replayed term" in report.rejected.get(i, "") for i in rows)


def _no_xf(lines: list[str]) -> list[str]:
    return [line for line in lines if not line.startswith("xf ")]


def _reads_structure(report) -> bool:
    """A rejection names the update structure as the engine's decision."""
    return any("update structure" in why for why in (*report.rejected.values(), *report.verdicts.values()))


def _twice(lines: list[str]) -> list[str]:
    return lines + [next(line for line in lines if line.startswith("xf W_h1 "))]


def _unparsable(lines: list[str]) -> list[str]:
    return [re.sub("^xf W_h1 .*", "xf W_h1 spectral", line) for line in lines]


def _no_parameter(lines: list[str]) -> list[str]:
    return lines + ["xf _ plain"]


@cache
def _stepped(optimizer) -> certificate.Emitted:
    """mlp's certificate with ``optimizer``'s step coefficients and optimizer witnesses."""
    return certificate.emit(lambda: derive_for(M.mlp(), optimizer), optimizer)[1][0]


def _witnessed(optimizer, edit=list):
    """It with its lines edited by ``edit``, checked as a derivation whose bound lines these are, Python's analyses read
    as sent (`trusted`: an unbound descriptor then reaches the step coefficients' own witness gate)."""
    e = _stepped(optimizer)
    return certificate.check([certificate.rebound(e, edit(e.text.split("\n")))], certificate.TRUSTED)[0]


def _plain(lines: list[str]) -> list[str]:
    """W_out's heavy-ball SGD descriptor written as momentum-free SGD."""
    return [re.sub("^xf W_out .*", "xf W_out plain", line) for line in lines]


def _off_lr():
    """mlp's Adam certificate whose witnesses run each group at 1% above its rendered lr, checked as `_witnessed`."""
    rendered = torch_bridge.param_groups

    def off(*args, **kwargs):
        groups = rendered(*args, **kwargs)
        for group in groups:
            group["lr"] *= 1.01
        return groups
    with mock.patch.object(torch_bridge, "param_groups", off):
        emitted = certificate.emit(lambda: derive_for(M.mlp(), ADAM), ADAM)[1][0]
    return certificate.check([emitted], certificate.TRUSTED)[0]


def _witness_unbound(name: str):
    """``name``'s optimizer is unbound, so its lr is uncertified naming the witness."""
    witness = ("optimizer witness", True)
    return lambda r: r.bindings.get(name) is not None and r.step_blockers.get(("lr", name)) == witness


def _witness_bound(name: str):
    """Every trained parameter's optimizer and step reading are bound and ``name``'s lr certified."""
    return lambda r: (bool(r.bindings) and set(r.bindings.values()) == set(r.reading_bindings.values()) == {None}
                      and r.steps["lr", name] == "certified")


def _damped_on_squares(lines: list[str]) -> list[str]:
    """W_h1's step reading with eps on g^2 (Adafactor's place), where its executed Adam adds it to sqrt(V)."""
    return [line.replace(" adam_damping 1 ", " adam_damping 2 ") if line.startswith("sx W_h1 ") else line
            for line in lines]


def _reading_unbound(r) -> bool:
    """W_h1's descriptor is bound, its step reading not, so its lr is uncertified naming the witness."""
    return (r.bindings["W_h1"] is None and r.reading_bindings["W_h1"] is not None
            and r.step_blockers.get(("lr", "W_h1")) == ("optimizer witness", True))


RAY_CAP = Mono.of(width="1/2")      # the flat matrices' declared rank cap on the ray certificate


@cache
def _ray_emitted() -> certificate.Emitted:
    """deep_transformer's certificate on its depth-width ray under Muon with a rank cap, read along that ray. The clean
    case is that the capped rows replay."""
    emitted = certificate.emit(lambda: derive_for(M.deep_transformer(), MUON.with_settings(rank=RAY_CAP)))[1]
    return next(e for e in emitted if any(line.startswith("axis ray ") for line in e.text.split("\n")))


def _ray(rates: str):
    """The ray certificate with its axis line's rates replaced by ``rates``, checked as rebound."""
    lines = [f"axis ray {rates}" if line.startswith("axis ray ") else line for line in _ray_emitted().text.split("\n")]
    return _checked(lines, rebound=True, of=_ray_emitted)


def _capped_unreplayed(report) -> bool:
    """A row a call of a capped flat matrix justifies does not replay."""
    capped = [line.split()[1] for line in _ray_emitted().text.split("\n")
              if line.startswith("xf ") and line.endswith(" spectral " + rulecheck_fields.mono(RAY_CAP))]
    return _w_h1_unreplayed(report, _ray_emitted, capped)


def _weighted(rate: str):
    """Mlp's certificate with its axis line naming its axis's rate ``rate`` (implied 1 where unnamed): only parsed."""
    return _checked([f"{line} {line.split()[1]}:{rate}" if line.startswith("axis ") else line for line in _lines()],
                    rebound=True)


def _reads_unbound(report) -> bool:
    """A recipe call missing: no call of an op reads its inputs as its rows do (its forward call or a change call)."""
    return any(phrase in v for v in report.verdicts.values()
               for phrase in ("reads its inputs as", "reads its inputs at their forward scales",
                              "shows it has no term"))


def _rank_source(rank: Mono):
    return certificate._rank_source(Assumptions(transforms=(("W", "spectral width:1/2"),), update_ranks=(("W", rank),)))


@cache
def _trainer():
    from tests.test_derivation_certificate import _trainer as make, _trainer_rms
    return make(_trainer_rms)


def _emit_trainer():
    trainer = _trainer()
    return certificate.emit(lambda: derive_for(trainer.traced.graph, ADAM), ADAM, trainer=trainer)


def _without_trainer_core():
    _trainer()
    with mock.patch.object(core, "_LIB", None):
        return _emit_trainer()


@cache
def _wire_args():
    from tensor_engine.parameterization import parameterize
    trainer = _trainer()
    d = derive_for(trainer.traced.graph, ADAM)
    return d, ADAM, parameterize(d, ADAM, training=trainer.training)


def _wire(fault=None):
    trainer = _trainer()
    d, optimizer, rules = _wire_args()
    if fault == "optimizer":
        optimizer = SGD
    if fault == "groups":
        trainer = replace(trainer, groups=replace(trainer.groups, stock=False))
    if fault == "schedule":
        trainer = replace(trainer, schedule=(1.,))
    if fault in ("empty", "duplicate"):
        from tensor_engine.setup_plan import setup_plan

        def changed(*args, **kwargs):
            plan = setup_plan(*args, **kwargs)
            return replace(plan, groups=() if fault == "empty" else plan.groups * 2)

        with mock.patch("tensor_engine.setup_plan.setup_plan", changed):
            return trainer.wire(d, optimizer, rules)
    return trainer.wire(d, optimizer, rules)


def _laid(labels):
    """A value over labels a, b laid out over ``labels``."""
    a, b = term.Label("a", term.FEATURE), term.Label("b", term.FEATURE)
    pick = {"a": a, "b": b}
    return term_witness._laid(_Value(torch.zeros(2, 3), [(a, 1), (b, 1)]), [pick[n] for n in labels])


def _extents(fault: str = ""):
    """The extents of labels a, b over two nodes: one holding a at 2, b at 3 (packed into two axes where ``fault`` is
    `packed`), the other a at 3 (`broadcast`) or 2; label c no node holds (`missing`) or none asked."""
    a, b, c = (term.Label(n, term.FEATURE) for n in "abc")
    values = {"x": _Value(torch.zeros(2, 3), [(a, 1), (b, 2 if fault == "packed" else 1)]),
              "y": _Value(torch.zeros(3 if fault == "broadcast" else 2), [(a, 1)])}
    return term_witness._extents(SimpleNamespace(value=values.get), ["x", "y"],
                                 [a, b, c] if fault == "missing" else [a, b], True)


def _regrouped():
    """x over d regrouped as (h, k) and as (h, k, m): d is 4 by one and 8 by the other."""
    g = Graph()
    d, h, k, m = g.dim("d", width=1), g.dim("h", width=1), g.dim("k"), g.dim("m")
    x = g.input("x", d, encoding=DENSE)
    g.reshape(x, (h, k), "r1")
    g.reshape(x, (h, k, m), "r2")
    return term_witness.sizes(g)


def _crowded():
    """x over d regrouped as (h, k), and a fixed dim f of extent 6: d is h k = 2 3 = 6 too."""
    g = Graph()
    d, h, k = g.dim("d", width=1), g.dim("h", width=1), g.dim("k")
    g.dim("f", base_size=6)
    g.reshape(g.input("x", d, encoding=DENSE), (h, k), "r")
    return term_witness.sizes(g)


PLANTS = {
    "tensor_engine.certificate:emit": Plant(_without_trainer_core, _emit_trainer, raises=core.CoreError, core=True),
    "tensor_engine.certificate:Trainer.wire": tuple(
        Plant(lambda f=f: _wire(f), _wire, raises=ValueError, core=True)
        for f in ("optimizer", "groups", "empty", "duplicate", "schedule")),
    "tensor_engine.certificate:_rank_source": Plant(lambda: _rank_source(Mono.of(width=1)),
                                                    lambda: _rank_source(Mono.of(width="1/2")), raises=ValueError,
                                                    core=True),
    # one proposal list per solve: a reply for a second solve that was never sent
    "tensor_engine.certificate:relaxed": Plant(lambda: _relaxed("\nsolve\n"), lambda: _relaxed(""),
                                               raises=core.CoreError, silent=lambda out: out == [RELAXED]),
    "tensor_engine.certificate:_decode": Plant(lambda: certificate._decode("%ZZ"), lambda: certificate._decode("%25"),
                                               raises=core.CoreError),
    "tensor_engine.certificate:check": (
        Plant(lambda: _stand_in(OK.replace("0 0 certified", "0 9 certified")), lambda: _stand_in(OK),
              raises=core.CoreError),
        Plant(lambda: _stand_in("error bad certificate line [row]"), lambda: _stand_in(OK), raises=core.CoreError,
              silent=lambda rs: rs[0].verdicts == {"x": "certified"}),
        Plant(lambda: _stand_in(OK + "\nsolve\n" + OK[3:]), lambda: _stand_in(OK), raises=core.CoreError),
        Plant(lambda: _checked(_lines() + [f"step {_v('Ashared[b_h1]')} -"]), _clean, raises=core.CoreError,
              silent=_clean_chain, core=True),
        Plant(lambda: _checked(_lines() + _of(_lines(), "step ")[:1]), _clean, raises=core.CoreError,
              silent=_clean_chain, core=True),
        # `Core/Trust.lean`: a key the table does not classify is refused, a line kind too
        Plant(lambda: _checked([line.replace("op 0 ", "op 0 unclassified=1 ", 1) for line in _lines()], rebound=True),
              _clean, raises=core.CoreError, silent=_clean_chain, core=True),
        Plant(lambda: _checked(_lines() + ["unclassified 0"], rebound=True), _clean, raises=core.CoreError,
              silent=_clean_chain, core=True),
        # `CertData.withSizes`: a term label's size is its dim's, one per dim (`Cert.withDim`): a second size of a dim,
        # a size that is no monomial or would split `vd`, and a sent `vd` are refused; a `dim` line edited without its
        # digest is refused as a bound line (`BOUND`)
        *(Plant(lambda bad=bad: _checked(_lines() + [bad], rebound=True), _clean, raises=core.CoreError,
                silent=_clean_chain, core=True) for bad in ("dim hidden 1", "dim spare width:1;1", "dim spare x")),
        Plant(lambda: _checked([line + " vd=_" if line.startswith("op 0 ") else line for line in _lines()],
                               rebound=True), _clean, raises=core.CoreError, silent=_clean_chain, core=True),
        Plant(lambda: _checked([line.replace("dim hidden width:1", "dim hidden 1") for line in _lines()]), _clean,
              raises=core.CoreError, silent=_clean_chain, core=True),
        # the core decides an op's parameter pairing (`Scalar.paramSums`) and its injective moves (`Selection.once`)
        # off its bound term: a sent value is refused
        *(Plant(lambda field=field: _checked([line + field if " out=W_in " in line else line for line in _lines()],
                                             rebound=True), _clean, raises=core.CoreError, silent=_clean_chain,
                core=True) for field in (" psum=1", " mv=radix")),
        # a term-less op sends one slot per input; a law not its stored law's (nor an engine zero) is refused
        Plant(lambda: _checked([re.sub(r" prog=\S+", " sends=1;1 live=1", line) if " out=W_in " in line else line
                                for line in _lines()], rebound=True),
              lambda: _checked([re.sub(r" prog=\S+", " sends=1 live=1", line) if " out=W_in " in line else line
                                for line in _lines()], rebound=True), raises=core.CoreError, core=True),
        Plant(lambda: _checked([line.replace(" law=gaussian ", " law=const ") if " out=W_in " in line else line
                                for line in _lines()], rebound=True), _clean, raises=core.CoreError,
              silent=_clean_chain, core=True),
        # hole 3: no premise justification
        Plant(lambda: _checked([re.sub("^why .*", "why premise what-if", line, count=1) for line in _lines()]),
              _clean, raises=core.CoreError, silent=_clean_chain, core=True),
        # hole 4: the claim -> premise table is the core's, never the certificate's
        Plant(lambda: _checked(_lines() + ["rests add_bound what-if"]), _clean, raises=core.CoreError,
              silent=_clean_chain, core=True),
        Plant(lambda: _assume("rme=1", "rme=1 channel=noise"), _clean, raises=core.CoreError,
              silent=_clean_chain, core=True),
        Plant(lambda: _assume("rme=1", "rme=$0:1"), _clean, raises=core.CoreError, silent=_clean_chain, core=True),
        *(Plant(lambda edit=edit: _xf(edit), lambda: _xf(list), raises=core.CoreError, silent=_clean_chain,
                core=True) for edit in (_twice, _unparsable, _no_parameter)),
        Plant(lambda: _weighted("x"), lambda: _weighted("1"), raises=core.CoreError,
              silent=_clean_chain, core=True),
        # a variable is what the graph says its name is (`Cert.varFault`)
        Plant(lambda: _given("mu[b_h1]", relabel="alpha"), lambda: [_strict_clean()], raises=core.CoreError,
              silent=lambda rs: _certified(CLEAN)(rs[0]), core=True),
        # what an op adds is the core's reading of its program, never a sent field (x + x declared no sum)
        Plant(lambda: _declared(" addends=0"), _declared, raises=core.CoreError,
              silent=lambda rs: all(v.startswith("uncertified") for v in rs[0].verdicts.values()), core=True),
    ),
    "tensor_engine.certificate:_report": (
        # a label on a dim no `dim` line sizes has no role: the gradient route reads none of the relu chain's ops
        Plant(lambda: _relu_routes("dim hidden width:1"), _relu_routes,
              fired=lambda r: r.limit["gradient"] == ((), None, "no width label"),
              silent=lambda r: bool(r.limit["gradient"][0]), core=True),
        Plant(_control, _strict_clean, fired=lambda r: CONTROL in r.rejected.values() and
              _uncertified(CLEAN, CONTROL)(r), silent=_certified(CLEAN), core=True),
        # the trust boundary: a later lex step never certifies past an uncertified earlier one (`verdict_prefix`); the
        # lex order is the core's, from the graph; unset init coherence is a decided read; a variable is what the graph
        # says its name is; a given exponent is reported given, with every coefficient resting on it
        Plant(_traded, lambda: _checked(_strict_clean_lines(), UNEMITTED),
              fired=lambda r: _uncertified(EARLIER)(r) and _uncertified(LATER, "lex step")(r),
              silent=_certified(LATER), core=True),
        Plant(lambda: _traded(permuted=True), lambda: _checked(_strict_clean_lines(), UNEMITTED),
              fired=lambda r: all(_uncertified(name, "not the graph's lex order")(r) for name in (EARLIER, LATER)),
              silent=_certified(LATER), core=True),
        Plant(lambda: _coherent_sum(unset=True), _strict_clean, fired=_sum_row_undecided, silent=_certified(CLEAN),
              core=True),
        # a variable the graph has and the certificate lacks is refused, never read as no term, frozen or zero
        Plant(_dropped_changes, _strict_clean, fired=_unnumbered("Dshared[h1], which"), silent=_certified(CLEAN),
              core=True),
        Plant(lambda: _relabelled(" tr=0", " tr=1"), _relabelled, fired=_unnumbered("mu[W_h1]"),
              silent=lambda r: not any("is no variable" in v for v in r.verdicts.values()), core=True),
        Plant(lambda: _relabelled(" law=zero", " law=const"), _relabelled, fired=_unnumbered("sigma[b_in]"),
              silent=lambda r: not any("is no variable" in v for v in r.verdicts.values()), core=True),
        # an interpolation's terms may cancel: no exact scale through it for the norm that reads it
        Plant(lambda: _sum("lerp"), lambda: _sum("add"),
              fired=lambda r: all("the non-lazy desideratum covers ln through" in v for v in r.verdicts.values()),
              silent=lambda r: set(r.verdicts.values()) == {"certified"}, core=True),
        # a noise source's draw and the trained scales are variables, whatever the engine swept
        Plant(lambda: _unswept(True), lambda: _unswept(False), fired=_unnumbered("Nnoise[drop0]"),
              silent=lambda r: not any("is no variable" in v for v in r.verdicts.values()), core=True),
        # a stream's change variables and a free multiplier's exponent, renamed away
        *(Plant(lambda kind=kind: _moved(kind), _moved,
                fired=lambda r, kind=kind: any(v.endswith(f"has no variable {kind}") for v in r.verdicts.values()),
                silent=lambda r: not any("no variable" in v for v in r.verdicts.values()), core=True)
          for kind in ("Sprop", "S")),
        Plant(lambda: _moved("alpha"), _moved,
              fired=lambda r: any(v.endswith("alpha[a] is no variable") for v in r.verdicts.values()),
              silent=lambda r: not any("no variable" in v for v in r.verdicts.values()), core=True),
        # a pin with no justification stays a lex objective: no step from its place on certifies without it
        Plant(lambda: _given("sigma[W_h1]", given=False), _strict_clean,
              fired=lambda r: _certified("mu[b_in]")(r) and _uncertified("mu[W_h1]", "pinned: not given")(r),
              silent=_certified("mu[W_h1]"), core=True),
        Plant(lambda: _given("sigma[W_h1]"), _strict_clean, fired=_echoed("sigma[W_h1]"),
              silent=_certified("sigma[W_h1]"), core=True),
        Plant(lambda: _stand_in(OK + "\nforged line"), lambda: _stand_in(OK), raises=core.CoreError),
        Plant(lambda: _bound_report(True), lambda: _bound_report(False),
              fired=lambda r: r.bounds[0].verdict.startswith("uncertified"),
              silent=lambda r: r.bounds[0].verdict == "certified", core=True),
        Plant(lambda: _stand_in(BOUND_OK.replace("certified 3", "certified 4"), text=BOUNDED),
              lambda: _stand_in(BOUND_OK, text=BOUNDED), raises=core.CoreError),
        Plant(lambda: _stand_in(OK, text=BOUNDED), lambda: _stand_in(BOUND_OK, text=BOUNDED), raises=core.CoreError),
        # the backward route names a certified bound
        Plant(lambda: _stand_in(_routed(BOUND_OK.replace("certified 3 syntactic - - - -", "uncertified: planted")),
                                text=BOUNDED),
              lambda: _stand_in(_routed(BOUND_OK), text=BOUNDED), raises=core.CoreError,
              silent=lambda r: r.limit["backward"] == (("x",), 0, "")),
        Plant(lambda: _stand_in(OK.replace("covered -\n", "")), lambda: _stand_in(OK), raises=core.CoreError,
              silent=lambda r: r.verdicts == {"x": "certified"} and r.covered == ()),
        Plant(lambda: _stand_in(OK.replace("graph g", "graph h")), lambda: _stand_in(OK), raises=core.CoreError,
              silent=lambda r: r.verdicts == {"x": "certified"}),
        # break-it: a certified, given or product value is the engine's, a verdict one per solved exponent
        Plant(lambda: _stand_in(OK.replace("certified 0", "certified 1")), lambda: _stand_in(OK),
              raises=core.CoreError, silent=lambda r: r.verdicts == {"x": "certified"} and r.values == {"x": 0}),
        Plant(lambda: _stand_in(OK + "\npin 1 certified 1 product", solution={0: Fraction(0), 1: Fraction(2)}),
              lambda: _stand_in(OK + "\npin 1 certified 2 product", solution={0: Fraction(0), 1: Fraction(2)}),
              raises=core.CoreError, silent=lambda r: r.justified == {"y": "product"}),
        Plant(lambda: _stand_in(OK + "\n1 0 uncertified: planted"), lambda: _stand_in(OK), raises=core.CoreError,
              silent=lambda r: r.verdicts == {"x": "certified"}),
        # M5: a report is of the mode asked
        Plant(lambda: _stand_in(_head(UNEMITTED)), lambda: _stand_in(OK), raises=core.CoreError,
              silent=lambda r: not r.accepted),
        Plant(lambda: _stand_in(OK, UNEMITTED), lambda: _stand_in(_head(UNEMITTED), UNEMITTED), raises=core.CoreError,
              silent=lambda r: r.accepted == UNEMITTED),
        Plant(lambda: _stand_in(_head(certificate.DECIDED), UNEMITTED), lambda: _stand_in(_head(UNEMITTED), UNEMITTED),
              raises=core.CoreError, silent=lambda r: r.accepted == UNEMITTED),
        # a blocker line per uncertified exponent, once
        Plant(lambda: _stand_in(BLOCKED.rsplit("\n", 1)[0]), lambda: _stand_in(BLOCKED),
              raises=core.CoreError, silent=lambda r: r.blockers == {"x": ("unemitted", True)}),
        Plant(lambda: _stand_in(BLOCKED + "\nblocker 0 unemitted open"), lambda: _stand_in(BLOCKED),
              raises=core.CoreError, silent=lambda r: r.blockers == {"x": ("unemitted", True)}),
        # pinned exponents keep a verdict: one per exponent the solve solved or pinned
        Plant(lambda: _stand_in(OK, solution={0: Fraction(0), 1: Fraction(1)}),
              lambda: _stand_in(OK + "\npin 1 uncertified: pinned\nblocker 1 pinned refused",
                                solution={0: Fraction(0), 1: Fraction(1)}),
              raises=core.CoreError, silent=lambda r: r.verdicts == {"x": "certified", "y": "uncertified: pinned"}),
        # a step coefficient's certified value is the engine's, a verdict one per stated step, a blocker per uncertified
        Plant(lambda: _stand_in(STEPPED.replace("certified 1", "certified 2"), steps=STEPS),
              lambda: _stand_in(STEPPED, steps=STEPS), raises=core.CoreError,
              silent=lambda r: r.steps == {("lr", "w"): "certified"}),
        Plant(lambda: _stand_in(OK, steps=STEPS), lambda: _stand_in(STEPPED, steps=STEPS), raises=core.CoreError,
              silent=lambda r: r.steps == {("lr", "w"): "certified"}),
        Plant(lambda: _stand_in(UNSTEPPED.rsplit("\n", 1)[0], steps=STEPS),
              lambda: _stand_in(UNSTEPPED, steps=STEPS), raises=core.CoreError,
              silent=lambda r: r.step_blockers == {("lr", "w"): ("unemitted", True)}),
        # hole 2: a desideratum row is rebuilt, not named
        Plant(_desideratum, _clean, fired=_uncertified(_uncapped_name, "single own-change term"),
              silent=_certified(CLEAN), core=True),
        # break-it: a split proves a bound only over the disjunctions the desiderata give (the core rebuilds them)
        Plant(lambda: _unrebuilt(True), lambda: _unrebuilt(False), fired=_uncertified(CLEAN, "does not check"),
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
        Plant(lambda: _checked(_lines() + [f"stated {quote(FORWARD, safe='')}"]), _clean, raises=core.CoreError,
              silent=_certified(CLEAN), core=True),
        # break-it: a call's parameter scales and input changes are its op's, in its channel
        Plant(lambda: _added(_call_of(4, "local", f"${_v('Dlocal[W_h1]')}:1").replace("mu=_",
                                                                                f"mu=${_v('mu[b_h1]')}:1"),
                             f"row 0 {_v('Dlocal[b_h1]')}:-1,{_v('mu[b_h1]')}:1",
                             f"why rule {_v('Dlocal[b_h1]')} {{call}}"),
              _clean, fired=_rejected(_new_row, "the parameter's mu is not _"), silent=_certified(CLEAN), core=True),
        Plant(lambda: _added(_call_of(4, "shared", f"${_v('Dshared[W_h1]')}:1").replace(
                                 f"dxs=${_v('Dshared[W_h1]')}:1", f"dxs=${_v('Dlocal[W_h1]')}:1"),
                             f"row 0 {_v('Dlocal[W_h1]')}:1,{_v('Dshared[b_h1]')}:-1",
                             f"why rule {_v('Dshared[b_h1]')} {{call}}"),
              _clean, fired=_rejected(_new_row, "is not its change variable in channel shared"),
              silent=_certified(CLEAN), core=True),
        Plant(lambda: _added(_call_of(4, "shared", f"${_v('Ashared[W_h1]')}:1"),
                             f"row 0 {_v('Ashared[W_h1]')}:1,{_v('Dshared[b_h1]')}:-1",
                             f"why rule {_v('Dshared[b_h1]')} {{call}}"),
              _clean, fired=_rejected(_new_row, "reads an attained change"), silent=_certified(CLEAN), core=True),
        # hole 8: unknowns only where the guard reads them as unknown
        Plant(lambda: _calls(r"channel=", "exact=$0:1 channel="), _clean,
              fired=_uncertified(CLEAN, "an unknown in exact"), silent=_certified(CLEAN), core=True),
        # hole 9: a decided read names its decider (W_in's init coherence, not a draw the core reads CLT); a premise
        # stated and decided is rejected where read
        Plant(lambda: _op("", "", frozenset(), edit=undrawn), lambda: _op("store", "normal", frozenset()),
              fired=_uncertified("sigma[W_in]", "init coherence"),
              silent=lambda r: "init coherence" not in _verdict(r, "sigma[W_in]"), core=True),
        # lookup input is the core's, from the bound encodings (`Core/Lookup.lean`): rows built on a lookup do not
        # replay where the graph declares the input dense
        Plant(lambda: _lookup_checked("enc=dense"), lambda: _lookup_checked("enc=one_hot"),
              fired=lambda r: "no replayed term" in r.rejected.get(_lookup_row(), ""),
              silent=lambda r: _lookup_row() not in r.rejected, core=True),
        # the core's structure, from the `xf` lines: a rebound line changes what W_h1's rows replay; without them the
        # check (init coherence accepted) reads `st` as the engine's decision; a duplicate, unparsable or parameterless
        # line is refused
        Plant(lambda: _xf(_flat), lambda: _xf(list), fired=_w_h1_unreplayed,
              silent=lambda r: not _w_h1_unreplayed(r), core=True),
        Plant(lambda: _xf(_no_xf, COHERENT), lambda: _xf(list, COHERENT), fired=_reads_structure,
              silent=lambda r: not _reads_structure(r), core=True),
        # the optimizer witness (`Core/OptimBind.lean`): heavy-ball SGD declared momentum-free, a group run at another
        # lr than the rendered one, and Adam's eps read on g^2, are unbound, their step coefficients uncertified
        Plant(lambda: _witnessed(SGD, _plain), lambda: _witnessed(SGD), fired=_witness_unbound("W_out"),
              silent=_witness_bound("W_out"), core=True),
        Plant(_off_lr, lambda: _witnessed(ADAM), fired=_witness_unbound("W_h1"), silent=_witness_bound("W_h1"),
              core=True),
        Plant(lambda: _witnessed(ADAM, _damped_on_squares), lambda: _witnessed(ADAM), fired=_reading_unbound,
              silent=_witness_bound("W_h1"), core=True),
        # the emitted ray rates (the cap read along them is `Core/Rank.lean`'s, proved): other rates under a cap move
        # what the capped rows replay; unparsable rates are refused
        Plant(lambda: _ray("depth:1,width:2"), lambda: _ray("depth:1,width:1"), fired=_capped_unreplayed,
              silent=lambda r: not _capped_unreplayed(r), core=True),
        Plant(lambda: _divisor(zero=True), _divisor,
              fired=_uncertified("mu[a]", "rests on attained divisors at a, not stated"),
              silent=_certified("mu[a]"), core=True),
        Plant(lambda: _divisor(crop=True, omit=True), lambda: _divisor(crop=True),
              fired=_uncertified("mu[a]", "rests on attained divisors at z, not stated"),
              silent=lambda r: _certified("mu[a]")(r) and all(
                  {"attained divisors at z", "unbuilt change independence"} <= set(ps) and
                  "attained divisors at b" not in ps for _, ps in r.reads.values()), core=True),
        # the update-attainment decision reads the bound loss inputs: none, no update is shown attained (a what-if,
        # the strict clean case being credit-blocked)
        Plant(lambda: _op("loss", "0", CREDIT, op=7), lambda: _op("loss", "1", CREDIT, op=7),
              fired=_uncertified(CLEAN, "update as attained, decided by the engine"), silent=_certified(CLEAN),
              core=True),
        # a failed decision (refuted at its op: `Decision.FAILED`) wins over the premise's statement
        Plant(lambda: _forward("failed"), _forward,
              fired=_uncertified("sigma[W_h1]", f"{FORWARD}, decided by the engine (failed), and listed stated"),
              silent=lambda r: FORWARD not in _verdict(r, "sigma[W_h1]"), core=True),
        # E2: a premise stated for some ops is not stated for another op's rows (W_h1's forward reads it)
        Plant(lambda: _forward_dropped(_tanh_emitted), _forward,
              fired=_uncertified("sigma[W_h1]", f"{FORWARD}, not stated for W_h1 (only for other ops)"),
              silent=lambda r: FORWARD not in _verdict(r, "sigma[W_h1]"), core=True),
        # the limit route drops `FORWARD` only where its theorem's hypotheses hold: at relu's homogeneous chain, not
        # at tanh's
        Plant(lambda: _forward_dropped(_tanh_emitted), lambda: _forward_dropped(_emitted),
              fired=_uncertified("sigma[W_h1]", f"{FORWARD}, not stated for W_h1 (only for other ops)"),
              silent=lambda r: "W_h1" in r.limit["forward"][0] and FORWARD not in _verdict(r, "sigma[W_h1]"),
              core=True),
        # the update-attainment decision reads a gradient-route op's output gradient as attained under the stated
        # Gaussian init draws in place of random backward independence (`gradNode_route_sound`), not without them
        Plant(lambda: _knocked(RANDOM_BACKWARD_INDEPENDENCE, GAUSSIAN_INIT_DRAWS),
              lambda: _knocked(RANDOM_BACKWARD_INDEPENDENCE),
              fired=_uncertified("mu[W_h1]", "reads its update as attained"), silent=_certified("mu[W_h1]"), core=True),
        # a lower change replay keeps its attained roles only where the kept terms carry the scale at x*
        Plant(_input_below_its_change, lambda: _input_below_its_change(below=False), fired=_lower_replay_refused,
              silent=lambda r: not _lower_replay_refused(r), core=True),
        # ... and rests on the stated noncancellation of the change terms
        Plant(lambda: _premises(drop="change terms not anticorrelated"), _premises, fired=_lower_replay_refused,
              silent=lambda r: not _lower_replay_refused(r), core=True),
        # the master-theorem routes rest on a loss law with proved continuity and a nonzero gradient at zero: a supplied
        # law is refused, forged to cross-entropy the forward limit route reads W_h1
        Plant(lambda: _callable_loss(True), lambda: _callable_loss(False), fired=_reads_forward_by_limit,
              silent=lambda r: not _reads_forward_by_limit(r), core=True),
        # a lower replay's passthrough terms must be attained: a crop's change is not
        Plant(lambda: _cropped_change(True), lambda: _cropped_change(False), fired=_crop_refused,
              silent=lambda r: all(v == "certified" for v in r.verdicts.values()), core=True),
        # an attained change's lower replay is shown attained on its READINGS rows' premises (the gate's)
        Plant(lambda: _gate_checked(False), lambda: _gate_checked(True), fired=_gate_change_refused,
              silent=lambda r: not _gate_change_refused(r), core=True),
        # E1: a gain helper's claims rest on their premises (mlp's change rows read the propagation split; no step's
        # LP needs those rows, so only the rows are refused)
        Plant(lambda: _premises(drop=PROPAGATION), _premises, fired=_split_unstated,
              silent=lambda r: not _split_unstated(r), core=True),
        # hole 10: x* satisfies every row, masked ones included
        Plant(_infeasible, _clean, fired=_uncertified(CLEAN, "x* violates"), silent=_certified(CLEAN), core=True),
        # M2: a call leaves out no change its input has; what the engine decides is no call field in the strict check
        Plant(lambda: _strict(lambda ls: _calls_in(ls, r"dxs=\$\d+:1$", "dxs=_")), _strict_clean,
              fired=_uncertified(CLEAN, "leaves out the change"), silent=_certified(CLEAN), core=True),
        Plant(lambda: _strict(lambda ls: _calls_in(ls, "channel=", "exact=1 channel=")), _strict_clean,
              fired=_uncertified(CLEAN, "sets exact"), silent=_certified(CLEAN), core=True),
        Plant(lambda: _strict(lambda ls: _calls_in(ls, "deviation_axis=-", "deviation_axis=width")), _strict_clean,
              fired=_uncertified(CLEAN, "sets deviation_axis"), silent=_certified(CLEAN), core=True),
        # M1: a row the recipe imposes on the bound graph, left out, is rebuilt and x* checked against it
        Plant(lambda: _missing(missing()), lambda: _missing(set()),
              fired=_uncertified(CLEAN, "x* violates a row the recipe imposes"), silent=_certified(CLEAN), core=True),
        # a row reaching its channel only as another channel's call emits it (`linear`'s shared call into `local`)
        Plant(lambda: _missing(rule_rows("Dlocal[W_out]")), lambda: _missing(set()), fired=_emitted_term,
              silent=_certified(CLEAN), core=True),
        # ops whose rows the rebuild does not reach refuse every coefficient
        Plant(lambda: _op("unit", "1"), lambda: _op("unit", "0"), fired=_uncertified(CLEAN, "W_in is exactly unit"),
              silent=_certified(CLEAN), core=True),
        # `Split.decide`: a use whose sum is declared coherent at init, or whose input carries its weight's own rows
        Plant(lambda: _coherent("W_in>in~1"), lambda: _coherent(None),
              fired=_uncertified(CLEAN, "W_in's forward reads are split"), silent=_certified(CLEAN), core=True),
        Plant(lambda: _own_rows(True), lambda: _own_rows(False), fired=_reads_split("Wf"),
              silent=lambda r: not _reads_split("Wf")(r), core=True),
        # `Cert.decideCuts`: W_out's members (a grouped parameter) cut its input's gradient; b_h1's own gradient,
        # its copies declared to share a common part, sums them along hidden (its term's leaf left unlabelled)
        Plant(lambda: _copies(6, lambda line: line.replace(" groups=0 ", " groups=1 ")), lambda: _copies(6),
              fired=_step_names(("grad", "b_h1"), "W_out sends its inputs' gradients through a bounded copy sum"),
              silent=_step_certified(("grad", "b_h1")), core=True),
        Plant(lambda: _copies(4, lambda line: _vt(line, " leaf 1 2 co ", " leaf 0 co "), "b_h1"),
              lambda: _copies(4, common="b_h1"),
              fired=_step_names(("grad", "b_h1"), "b_h1 sends its parameter's gradient through a bounded copy sum"),
              silent=_step_certified(("grad", "b_h1")), core=True),
        # a grouped-query repeat's copies (its packed heads) read coherent (`cc`) cut its input's gradient; a stack's
        # weight its block does not own sums its layers' gradients (its forward reads split too: the first refusal)
        Plant(lambda: _repeat(True), lambda: _repeat(False),
              fired=_steps_name("k_rep sends its inputs' gradients through a bounded copy sum"),
              silent=lambda r: not _steps_name("k_rep sends its inputs' gradients")(r), core=True),
        Plant(lambda: _shared("W_a"), lambda: _shared("W_a;W_b"),
              fired=_steps_name("W_b's forward reads are split"),
              silent=lambda r: not _steps_name("W_b's forward reads are split")(r), core=True),
        # the recipe's calls read every operand the core derives: attend's scores past its inputs
        Plant(lambda: _attend_reads(True), lambda: _attend_reads(False), fired=_reads_unbound,
              silent=lambda r: not _reads_unbound(r), core=True),
        # M3: a desideratum row only where the derivation enables it, at its op's budget, of an op the
        # core shows covered, and in the strict check only where its op's calls replay
        Plant(lambda: _gain_row("ds=non_lazy|", "ds="), _gain_row,
              fired=_rejected(_desideratum_row, "does not enable"),
              silent=lambda r: _desideratum_row() not in r.rejected, core=True),
        Plant(lambda: _gain_row("budget=1", "budget=width:1"), _gain_row,
              fired=_rejected(_desideratum_row, "no op's forward term and single own-change term"),
              silent=lambda r: _desideratum_row() not in r.rejected, core=True),
        # a require row reads the claims its requirement expression reads (`usedExpr`), not only its bound's
        # clean: the premise stated, or waived where the untied block's writes flip (`Cert.flipShows`)
        Plant(lambda: _residual_depth_bound(RESIDUAL_PREMISES[0]), _residual_depth_bound,
              fired=_require_unstated, silent=lambda r: not _require_unstated(r), core=True),
        Plant(lambda: _residual_depth_bound(RESIDUAL_PREMISES[1]),
              lambda: _residual_depth_bound(RESIDUAL_PREMISES[1], tied=False),
              fired=_require_unstated, silent=lambda r: not _require_unstated(r), core=True),
        # a share below 1 stays the engine's on a contraction (fan-in past fan-out): W_h1 made one reads it
        Plant(lambda: _contraction(True), lambda: _contraction(False),
              fired=_rejected(_share_row, BELOW_ONE), silent=lambda r: "share" not in r.rejected.get(_share_row(), ""),
              core=True),
        Plant(lambda: _gain_row("stream=-", "stream=s"), _gain_row,
              fired=_rejected(_desideratum_row, "w is in stream s"),
              silent=lambda r: _desideratum_row() not in r.rejected, core=True),
        # The gain's covered row is imposed; a missed row of the uncovered W_h1 needs its member premise.
        Plant(lambda: _gain_row("budget=1", "budget=width:-1"), _gain_row,
              fired=_uncertified("mu[w]", "x* violates a row the recipe imposes (the non-lazy row of w)"),
              silent=_certified("mu[w]"), core=True),
        Plant(lambda: _op("budget", "width:-1", op=3, omit="non-lazy tensor at W_h1"),
              lambda: _op("budget", "width:-1", op=3),
              fired=_uncertified(CLEAN, "x* misses the non-lazy row of W_h1, and the core does not show the "
                                        "desideratum covers W_h1: call 17's claim readings are not shown attained"),
              silent=_certified(CLEAN), core=True),
        # an unknown of another tensor
        Plant(lambda: _calls(r"xs=\$(\d+):1", lambda m: f"xs=${_index('sigma[W_in]')}:1"), _clean,
              fired=_uncertified(CLEAN, "not read at its forward variable"), silent=_certified(CLEAN), core=True),
        # a no-safe trusted value (W_in's budget, false) leaves every coefficient uncertified, no use read past it
        Plant(lambda: _budgeted(True), lambda: _budgeted(False), fired=_every("trusted budget"),
              silent=_certified(CLEAN), core=True),
        # a use's P_eff the core does not derive (a growing prefix, false) is held like a no-safe trusted value
        *(Plant(lambda k=edit: _positioned(k), _positioned, fired=_every("trusted positions"),
                silent=_certified(CLEAN), core=True) for edit in ("peff", "positions")),
        # a use applied along a growing prefix is held; along a fixed one the core derives its P_eff
        Plant(lambda: _prefixed(True), lambda: _prefixed(False), fired=_names("trusted positions"),
              silent=lambda r: not _names("trusted positions")(r), core=True),
        # attainment rests on `dense gradient support` (`decideAttained`): unstated, b_h1's update is not attained
        Plant(lambda: _unpremised(True), lambda: _unpremised(False), fired=_uncertified(CLEAN),
              silent=_certified(CLEAN), core=True),
        # a term-less op's gradient flow at its absent spelling (no edge, no use) is a claim too
        *(Plant(lambda s=spelled: _termless(True, s), lambda s=spelled: _termless(False, s),
                fired=_every("trusted sends"), silent=lambda r: not _names("trusted sends")(r), core=True)
          for spelled in ("", " prog=-")),
        # a declared value is a stated premise of what it certifies
        Plant(lambda: _held_selection("1"), lambda: _held_selection("0"),
              fired=lambda r: "declared hs=1" in r.stated and _certified(CLEAN)(r),
              silent=lambda r: not any(s.startswith("declared hs=") for s in r.stated), core=True),
    ),
    "tensor_engine.certificate:_binding": (
        Plant(lambda: certificate._binding("unbound:planted"), lambda: certificate._binding("bound"),
              fired=lambda why: why == "planted", silent=lambda why: why is None),
        Plant(lambda: certificate._binding("bogus"), lambda: certificate._binding("bound"), raises=core.CoreError)),
    "tensor_engine.term_witness:_laid": Plant(lambda: _laid("a"), lambda: _laid("ab"),
                                              raises=term_witness.Unwitnessed),
    "tensor_engine.term_witness:_extents": tuple(
        Plant(lambda f=f: _extents(f), _extents, raises=term_witness.Unwitnessed)
        for f in ("packed", "broadcast", "missing")),
    "tensor_engine.term_witness:sizes": tuple(Plant(fault, lambda: term_witness.sizes(M.mlp()),
                                                    raises=term_witness.Unwitnessed) for fault in (_regrouped, _crowded)),
    "tensor_engine.rulecheck_fields:mono": Plant(
        lambda: rulecheck_fields.mono(Envelope(((Mono(), Mono.of(width=1)),))),
        lambda: rulecheck_fields.mono(Mono.of(width=1)), raises=rulecheck_fields.Piecewise),
}
