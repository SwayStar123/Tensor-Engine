"""Derivation certificates (`tensor_engine.certificate`, checked by `formal/TensorEngine/Core/Cert.lean`): a clean
certificate certifies exponents equal to the derivation's, and each planted fault (a corrupted row, a rule instance of
another op, a wrong optimum, a premise used but not stated) uncertifies the exponent whose duals read it."""
from __future__ import annotations

from functools import cache
from unittest import mock

import pytest

from tensor_engine import ADAM, certificate, core, derive_for
from tensor_engine.model_zoo import models as M

needs_core = pytest.mark.skipif(not core.available(), reason="the verified core is not built (tools/build_core.py)")


@cache
def _emitted():
    derivation, (emitted,) = certificate.emit(lambda: derive_for(M.mlp(), ADAM))
    return derivation, emitted


@cache
def _clean() -> dict:
    return certificate.check(_emitted()[1])


def _lines() -> list[str]:
    return _emitted()[1].text.split("\n")


def _checked(lines: list[str]) -> dict:
    return certificate.check(certificate.Emitted("\n".join(lines), _emitted()[1].variables))


def _planted() -> tuple[int, object, int]:
    """A certified step's index, its variable, and the first rule-justified row its duals read."""
    lines = _lines()
    steps = [line.split() for line in lines if line.startswith("step ")]
    whys = [line for line in lines if line.startswith("why ")]
    for k, (_, target, dual) in enumerate(steps):
        variable = _emitted()[1].variables[int(target)]
        rows = [int(entry.split(":")[0]) for entry in dual.split(",")]
        ruled = [r for r in rows if whys[r].startswith("why rule ")]
        if _clean()[variable] == "certified" and ruled:
            return k, variable, ruled[0]
    raise AssertionError("no certified exponent reads a rule-justified row")


def _replace(lines: list[str], prefix: str, index: int, new: str) -> list[str]:
    """``lines`` with the ``index``-th line starting with ``prefix`` replaced by ``new``."""
    at = [i for i, line in enumerate(lines) if line.startswith(prefix)][index]
    return lines[:at] + [new] + lines[at + 1:]


@needs_core
def test_clean_certifies_the_derivations_exponents():
    derivation, emitted = _emitted()
    report = _clean()
    certified = [v for v, verdict in report.items() if verdict == "certified"]
    assert certified, report
    point = [line for line in _lines() if line.startswith("point ")][0].split()[1:]
    for v in certified:
        assert getattr(derivation.scales[v.owner], v.kind).get("width") == certificate.Fraction(
            point[emitted.variables.index(v)])


@needs_core
def test_corrupted_row_coefficient_rejects():
    _, variable, row = _planted()
    lines = _lines()
    _, bound, form = [line for line in lines if line.startswith("row ")][row].split()
    report = _checked(_replace(lines, "row ", row, f"row {certificate.Fraction(bound) + 1} {form}"))
    assert report[variable].startswith(f"uncertified: row {row}: no replayed term of calls"), report[variable]


def _op(call: str) -> str:
    """The output name of the op a `call` line's rule call is of."""
    return next(field.split("=", 1)[1] for field in call.split() if field.startswith("oname="))


@needs_core
def test_rule_instance_of_another_op_rejects():
    _, variable, row = _planted()
    lines = _lines()
    _, _, var, named = [line for line in lines if line.startswith("why ")][row].split()
    calls = [line for line in lines if line.startswith("call ")]
    ops = {_op(calls[int(k)]) for k in named.split(",")}
    other = next(k for k, call in enumerate(calls) if _op(call) not in ops)
    report = _checked(_replace(lines, "why ", row, f"why rule {var} {other}"))
    assert report[variable].startswith(f"uncertified: row {row}: no replayed term of calls [{other}]"), report[variable]


@needs_core
def test_wrong_optimum_rejects():
    k, variable, _ = _planted()
    lines = _lines()
    point = [line for line in lines if line.startswith("point ")][0].split()[1:]
    index = _emitted()[1].variables.index(variable)
    point[index] = str(certificate.Fraction(point[index]) + 1)
    report = _checked(_replace(lines, "point ", 0, "point " + " ".join(point)))
    assert report[variable] == "uncertified: the LP certificate does not check", report[variable]


@needs_core
def test_premise_used_but_not_stated_rejects():
    _, variable, row = _planted()
    report = _checked(_replace(_lines(), "why ", row, "why premise an%20unstated%20premise"))
    assert report[variable] == f"uncertified: row {row}: premise not stated: an unstated premise", report[variable]


def test_without_the_core_nothing_is_certified():
    emitted = certificate.Emitted("axis width\nstep 0 0:1\nstep 1 -", ["x", "y"])
    with mock.patch.object(core, "available", lambda: False):
        assert certificate.check(emitted) == {"x": certificate.UNAVAILABLE, "y": certificate.UNAVAILABLE}
