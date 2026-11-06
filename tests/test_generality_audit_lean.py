"""Generality audit 2, Lean and claims area (GA2-L-*): xfail demonstrations. Each test asserts the general behaviour
and fails today for the reason in its marker."""
import re
from pathlib import Path

import pytest

from tensor_engine import ADAM, derive_for, solve
from tensor_engine import nondegeneracy as nd
from tensor_engine.activations import ACTIVATIONS
from tensor_engine.claims import ACT_BACKWARD, ACT_BOUNDED_FORWARD, ACT_LIPSCHITZ, attainment, obligations
from tensor_engine.model_zoo.models import mlp
from tensor_engine.primitives.act import Act

ROOT = Path(__file__).resolve().parents[1]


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


@pytest.mark.xfail(strict=True, reason="GA2-L-1: ACT_BOUNDED_FORWARD's Lean identity covers tanh/silu/gelu only, "
                                       "but the act rule routes relu6 and hardswish to it")
def test_act_bounded_forward_covers_every_activation_the_rule_routes_to_it():
    """A claim read for an activation states that activation's executed op (as ACT_LIPSCHITZ does for its delta)."""
    ops = _executed_ops()
    routed = _routed("forward", "ACT_BOUNDED_FORWARD")
    assert set(routed) >= {"tanh", "silu", "gelu"}
    missing = [fn for fn in routed if not re.search(re.escape(ops[fn]) + r"\b", ACT_BOUNDED_FORWARD.lean_identity)]
    assert missing == []


@pytest.mark.xfail(strict=True, reason="GA2-L-1: ACT_BACKWARD's Lean identity bounds relu/tanh/sigmoid/silu/gelu "
                                       "VJPs only, but the act rule routes 12 activations to it")
def test_act_backward_covers_every_activation_the_rule_routes_to_it():
    """As ACT_LIPSCHITZ: one constant per routed activation, a Lean conjunct, at least its declared sup |phi'|."""
    constants = dict(ACT_BACKWARD.constants)
    routed = _routed("backward", "ACT_BACKWARD")
    assert set(routed) >= {"relu", "tanh", "sigmoid", "silu", "gelu"}
    for fn in routed:
        assert f"backward_{fn}" in constants, fn
        assert f"{{k_backward_{fn}}}" in ACT_BACKWARD.lean_identity, fn
        assert float(constants[f"backward_{fn}"]) >= ACTIVATIONS[fn].lipschitz, fn


@pytest.mark.xfail(strict=True, reason="GA2-L-2: attainment.entries falls back to every activation's row when none "
                                       "matches, so relu6 is reported attained by gelu/silu/identity entries")
def test_relu6_witness_rows_do_not_borrow_other_activations_attainment():
    """A relu6 row's status rests only on relu6 entries: no other activation's lower claim, and its change (a
    Lipschitz bound, ACT_LIPSCHITZ) upper-only as for every non-identity activation."""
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


@pytest.mark.xfail(strict=True, reason="GA2-L-3: AbsInt proves gelu_tanh's Gaussian-mixture lower moment "
                                       "(geluTanhMoments, m = 1/4), but ATTAINS still classes its forward upper-only")
def test_gelu_tanh_forward_attainment_reads_the_proved_lower_moment():
    """phi(z) - phi(-z) = z gives phi(z)^2 + phi(-z)^2 >= z^2 / 2, so E phi(Z)^2 >= E Z^2 / 4 for symmetric Z."""
    how, detail = attainment.attains_table()[("act", "forward", "passthrough", 0, "gelu_tanh: x0")]
    assert how in ("lower", "exact"), detail


@pytest.mark.xfail(strict=True, reason="GA2-L-4: act's step upper bound is local (ACT_LIPSCHITZ, deterministic per "
                                       "entry) but is filed whole in the queue as needing as_bound")
def test_act_has_a_stated_step_obligation():
    """Every MLP has an act node; |phi(x + d) - phi(x)| <= c |d| per entry gives E dmom_k(out) <= c^k E dmom_k(d)."""
    assert any("act" in o.kinds for o in obligations.STEP)


@pytest.mark.xfail(strict=True, reason="GA2-L-6: the Lean rule model's default MAX_STREAM_ITERATIONS is 20, "
                                       "solve's is 200")
def test_lean_stream_sweep_cap_is_solves():
    text = (ROOT / "formal/TensorEngine/Rules/Values.lean").read_text(encoding="utf-8")
    lean = int(re.search(r"def MAX_STREAM_ITERATIONS : Nat := (\d+)", text).group(1))
    assert lean == solve.MAX_STREAM_ITERATIONS
