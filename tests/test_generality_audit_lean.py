"""Generality audit 2, Lean and claims, ids GA2-L-n: strict xfails asserting the general behaviour."""
import re

import pytest

from tensor_engine import ADAM, derive_for
from tensor_engine import nondegeneracy as nd
from tensor_engine.claims import ACT_BACKWARD, ACT_BOUNDED_FORWARD, ACT_LIPSCHITZ, attainment
from tensor_engine.model_zoo.models import mlp
from tensor_engine.primitives.act import Act


def _routed(direction: str, claim: str) -> list[str]:
    """The activations whose generated act rule reads ``claim`` in ``direction`` (`rulelang` dispatch)."""
    case = getattr(Act().rule_set, direction)
    case = case[0] if isinstance(case, tuple) else case.then
    return [fn for fns, body in case.cases for fn in fns if getattr(body, "name", None) == claim]


def _executed_ops() -> dict[str, str]:
    """Each activation's executed Lean op, read off its own ACT_LIPSCHITZ conjunct (`{k_lipschitz_<name>}`)."""
    out = {}
    for conjunct in ACT_LIPSCHITZ.lean_identity.split("∧\n"):
        name = re.search(r"\{k_lipschitz_(\w+)\}", conjunct)
        op = re.search(r"(Ops\.(?!meanSquare\b)[\w.]+|\bid\b)", conjunct)
        if name and op:
            out[name.group(1)] = op.group(1)
    return out


def _fails(reason):
    return pytest.mark.xfail(strict=True, raises=AssertionError, reason=reason)


@pytest.mark.parametrize("direction, name, claim, required, op_pattern", [
    pytest.param("forward", "ACT_BOUNDED_FORWARD", ACT_BOUNDED_FORWARD, {"tanh", "silu", "gelu"}, lambda fn: re.escape(_executed_ops()[fn]),
                 marks=_fails("GA2-L-1: ACT_BOUNDED_FORWARD's identity omits relu6 and hardswish, which the rule routes to it")),
    pytest.param("backward", "ACT_BACKWARD", ACT_BACKWARD, {"relu", "tanh", "sigmoid", "silu", "gelu"}, lambda fn: rf"Ops\.{fn}Vjp",
                 marks=_fails("GA2-L-1: ACT_BACKWARD's identity omits 7 routed activations (no executed VJP op named)")),
])
def test_act_claim_covers_every_activation_the_rule_routes_to_it(direction, name, claim, required, op_pattern):
    """A claim read for an activation names that activation's executed op (forward: as ACT_LIPSCHITZ does; backward: its VJP)."""
    routed = _routed(direction, name)
    assert set(routed) >= required
    missing = [fn for fn in routed if not re.search(op_pattern(fn) + r"\b", claim.lean_identity)]
    assert missing == []


@pytest.mark.xfail(strict=True, raises=AssertionError,
                   reason="GA2-L-2: attainment.entries falls back to every activation's row, so relu6 borrows gelu/silu/tanh")
def test_relu6_witness_rows_do_not_borrow_other_activations_attainment():
    """A relu6 row rests on relu6 entries only (no other activation's lower claim), its change upper-only (ACT_LIPSCHITZ)."""
    table = attainment.attains_table()
    _, sets = nd.witnesses(lambda: derive_for(mlp(act="relu6"), ADAM))
    rows = [r for ws in sets for r in ws.rows if r.op_kind == "act" and r.why.startswith("term of ")]
    assert rows
    others = {"act_gelu_lower", "act_silu_lower", "act_tanh_lower", "act_lipschitz"}
    for row in rows:
        status, basis = nd.row_status(row, table)
        assert not others & set(basis), (row.why, status, basis)
        if not row.init:
            assert status == "upper_only", (row.why, status, basis)


@pytest.mark.xfail(strict=True, raises=AssertionError,
                   reason="GA2-L-3: gelu_tanh's proved lower moment (m = 1/4) is not read: ATTAINS still says upper-only")
def test_gelu_tanh_forward_attainment_reads_the_proved_lower_moment():
    """phi(z) - phi(-z) = z gives phi(z)^2 + phi(-z)^2 >= z^2 / 2, so E phi(Z)^2 >= E Z^2 / 4 for symmetric Z."""
    how, detail = attainment.attains_table()[("act", "forward", "passthrough", 0, "gelu_tanh: x0")]
    assert how in ("lower", "exact"), detail
