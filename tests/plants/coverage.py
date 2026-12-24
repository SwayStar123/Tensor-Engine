"""Plants of the coverage gates: the rule model's branch coverage and the primcheck witnesses and certificates."""
from __future__ import annotations

import sys
from pathlib import Path

from tests.branch_coverage import BranchRecorder, unreviewed, window
from tests.lean_runner import ALLOWED_AXIOMS
from tests.plants import Plant
from tests.primcheck_audit import certificate_refusal, checked_witnesses, coverage_failure
from tests.primcheck_replay import OPS

FILE = Path(__file__).resolve().relative_to(Path(__file__).resolve().parents[2]).as_posix()
RULE = {(FILE, "last_statement_if")}

NOT_CHECKS = {
    "tests.branch_coverage:_inside": "whether an instruction's position lies in a source span: a geometry helper",
    "tests.branch_coverage:BranchRecorder._operand": "whether a jump lands on an operand of its own condition: a "
                                                     "geometry helper of `arms`",
}


def last_statement_if(x):
    if x:
        return 1


def _branches(*arguments, reviewed: bool = False) -> str | None:
    """`unreviewed` after `last_statement_if` ran on each of ``arguments``, every arm not taken reviewed or none."""
    with BranchRecorder([sys.modules[__name__]], RULE) as recorder:
        for x in arguments:
            with window():
                last_statement_if(x)
    arms = recorder.arms()
    return unreviewed(arms, {arm.key for arm, taken in arms if not taken} if reviewed else set())


GAIN, BIAS = OPS + "gainMul", OPS + "biasAdd"


def _definition(name: str, *body: str) -> dict:
    return {"name": name, "kind": "definition", "body": list(body)}


def _certificate(*axioms: str) -> dict:
    """``biasAdd u v = gainMul u v`` proved with ``axioms``."""
    return {"name": "certificate", "kind": "theorem", "body": [], "axioms": list(axioms),
            "statement": {"equation": {"lhs": BIAS, "rhs": [GAIN], "refusal": None}}}


def _refused_certificate() -> dict:
    """`_certificate` whose equation the export refused to read."""
    certificate = _certificate(*sorted(ALLOWED_AXIOMS))
    certificate["statement"]["equation"]["refusal"] = "unsupported_statement"
    return certificate


def export(*, axioms: tuple[str, ...] = ()) -> dict:
    """A primcheck export whose ``run`` executes gainMul (answering "6", "7" with it mutated) and whose ``biasAdd`` is
    covered by a certificate proved with ``axioms``."""
    return {"ops": [GAIN, BIAS],
            "declarations": [_definition("main", "run"), _definition("run", GAIN), _definition(GAIN),
                             _definition(BIAS), _certificate(*axioms)],
            "observations": {"witnesses": [{"op": GAIN, "query": "gain", "baseline": "6", "mutated": "7"}],
                             "baselines": [["gain", "6"]], "refusals": []}}


def _witness(dump: dict) -> dict:
    return dump["observations"]["witnesses"][0]


def _declared(dump: dict, name: str) -> dict:
    return next(d for d in dump["declarations"] if d["name"] == name)


# one export corruption per guard of `checked_witnesses`, in its order
CORRUPTIONS = {
    "foreign op": lambda dump: dump["ops"].append("Foreign.op"),
    "duplicate declaration": lambda dump: dump["declarations"].append(_definition(GAIN)),
    "missing entry point": lambda dump: dump["declarations"].remove(_declared(dump, "run")),
    "main skips run": lambda dump: _declared(dump, "main")["body"].clear(),
    "unrecorded baseline": lambda dump: dump["observations"]["baselines"].clear(),
    "mutation changes nothing": lambda dump: _witness(dump).update(mutated="6"),
    "answer not decimal": lambda dump: _witness(dump).update(mutated="nan"),
    "witnessed op unreached": lambda dump: _declared(dump, "run")["body"].clear(),
}


def corrupted(corrupt) -> dict:
    dump = export()
    corrupt(dump)
    return dump


PLANTS = {
    "tests.branch_coverage:unreviewed": (Plant(lambda: _branches(1), lambda: _branches(0, 1)),
                                         Plant(lambda: _branches(1), lambda: _branches(1, reviewed=True))),
    "tests.primcheck_audit:checked_witnesses": tuple(
        Plant(lambda corrupt=corrupt: checked_witnesses(corrupted(corrupt)), lambda: checked_witnesses(export()),
              raises=AssertionError) for corrupt in CORRUPTIONS.values()),
    "tests.primcheck_audit:certificate_refusal": tuple(
        Plant(fault, lambda: certificate_refusal(_certificate(*sorted(ALLOWED_AXIOMS)), {GAIN})) for fault in (
            lambda: certificate_refusal(_certificate("sorryAx"), {GAIN}),
            lambda: certificate_refusal(_certificate("Classical.choice", "Foreign.axiom"), {GAIN}),
            lambda: certificate_refusal(_certificate(*sorted(ALLOWED_AXIOMS)), set()),
            lambda: certificate_refusal(_refused_certificate(), {GAIN}))),
    "tests.primcheck_audit:coverage_failure": Plant(lambda: coverage_failure([export(axioms=("sorryAx",))]),
                                                    lambda: coverage_failure([export()])),
}


def binding_only_read(monkeypatch, primitive):
    """The binder alone consults an unencoded, even absent attribute."""
    original = type(primitive).defn

    def planted(self, op):
        assert isinstance(op.attrs, dict)
        op.attrs.get("unencoded_binding_input")
        assert "unencoded_view_input" not in op.attrs.copy().keys()
        op.attrs.copy().pop("unencoded_pop_input", None)
        return original(self, op)

    monkeypatch.setattr(type(primitive), "defn", planted)


# A rule can consult the entire mapping without spelling any key, or look up a key after a merge.
BULK_READS = (
    ("<iteration>", lambda attrs: {**attrs}),
    ("<iteration>", dict),
    ("<iteration>", list),
    ("<length>", len),
    ("<comparison>", lambda attrs: attrs == {}),
    ("<comparison>", lambda attrs: attrs != {}),
    ("union_probe", lambda attrs: (attrs | {}).get("union_probe")),
    ("union_probe", lambda attrs: ({} | attrs).get("union_probe")),
)
