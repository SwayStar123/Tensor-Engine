"""Plants of the coverage gates: the rule model's branch coverage and the primcheck witnesses and certificates."""
from __future__ import annotations

from tests import test_branch_coverage as known
from tests.branch_coverage import BranchRecorder, unreviewed, window
from tests.lean_runner import ALLOWED_AXIOMS
from tests.plants import Plant
from tests.primcheck_audit import certificate_refusal, checked_witnesses, coverage_failure
from tests.primcheck_replay import OPS

RULE = {(known.FILE, "last_statement_if")}


def _branches(*arguments) -> str | None:
    """`unreviewed` after `known.last_statement_if` ran on each of ``arguments``, nothing reviewed."""
    with BranchRecorder([known], RULE) as recorder:
        for x in arguments:
            with window():
                known.last_statement_if(x)
    return unreviewed(recorder.arms(), {})


GAIN, BIAS = OPS + "gainMul", OPS + "biasAdd"


def _definition(name: str, *body: str) -> dict:
    return {"name": name, "kind": "definition", "body": list(body)}


def _certificate(*axioms: str) -> dict:
    """``biasAdd u v = gainMul u v`` proved with ``axioms``."""
    return {"name": "certificate", "kind": "theorem", "body": [], "axioms": list(axioms),
            "statement": {"equation": {"lhs": BIAS, "rhs": [GAIN], "refusal": None}}}


def _dump(*, axioms: tuple[str, ...] = ()) -> dict:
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


def _corrupted(corrupt) -> dict:
    dump = _dump()
    corrupt(dump)
    return dump


PLANTS = {
    "tests.branch_coverage:unreviewed": Plant(lambda: _branches(1), lambda: _branches(0, 1)),
    "tests.primcheck_audit:checked_witnesses": tuple(
        Plant(lambda corrupt=corrupt: checked_witnesses(_corrupted(corrupt)), lambda: checked_witnesses(_dump()),
              raises=AssertionError) for corrupt in CORRUPTIONS.values()),
    "tests.primcheck_audit:certificate_refusal": Plant(
        lambda: certificate_refusal(_certificate("sorryAx"), {GAIN}),
        lambda: certificate_refusal(_certificate(*sorted(ALLOWED_AXIOMS)), {GAIN})),
    "tests.primcheck_audit:coverage_failure": Plant(lambda: coverage_failure([_dump(axioms=("sorryAx",))]),
                                                    lambda: coverage_failure([_dump()])),
}
