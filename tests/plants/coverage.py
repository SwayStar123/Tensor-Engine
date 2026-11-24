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


def _dump(*, mutated: str = "6", axioms: tuple[str, ...] = ()) -> dict:
    """A primcheck export whose ``run`` executes gainMul (answering "6" unmutated, ``mutated`` with it mutated) and
    whose ``biasAdd`` is covered by a certificate proved with ``axioms``."""
    return {"ops": [GAIN, BIAS],
            "declarations": [_definition("main", "run"), _definition("run", GAIN), _definition(GAIN),
                             _definition(BIAS), _certificate(*axioms)],
            "observations": {"witnesses": [{"op": GAIN, "query": "gain", "baseline": "6", "mutated": mutated}],
                             "baselines": [["gain", "6"]], "refusals": []}}


PLANTS = {
    "tests.branch_coverage:unreviewed": Plant(lambda: _branches(1), lambda: _branches(0, 1)),
    "tests.primcheck_audit:checked_witnesses": Plant(lambda: checked_witnesses(_dump(mutated="6")),
                                                     lambda: checked_witnesses(_dump(mutated="7")),
                                                     raises=AssertionError),
    "tests.primcheck_audit:certificate_refusal": Plant(
        lambda: certificate_refusal(_certificate("sorryAx"), {GAIN}),
        lambda: certificate_refusal(_certificate(*sorted(ALLOWED_AXIOMS)), {GAIN})),
    "tests.primcheck_audit:coverage_failure": Plant(lambda: coverage_failure([_dump(mutated="7", axioms=("sorryAx",))]),
                                                    lambda: coverage_failure([_dump(mutated="7")])),
}
