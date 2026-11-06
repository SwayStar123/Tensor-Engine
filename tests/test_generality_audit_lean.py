"""Generality audit 2, Lean and claims area (GA2-L-*). Each test asserts the general behaviour; a strict xfail marks an
open finding (its reason names it)."""
import re
from fractions import Fraction

import pytest

from tensor_engine import ADAM, derive_for
from tensor_engine import nondegeneracy as nd
from tensor_engine.claims import ACT_BACKWARD, ACT_BOUNDED_FORWARD, ACT_LIPSCHITZ, attainment
from tensor_engine.model_zoo.models import mlp
from tensor_engine.primitives.act import Act
from tests.lean_runner import FORMAL, primcheck_dispatch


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


def test_act_bounded_forward_covers_every_activation_the_rule_routes_to_it():
    """A claim read for an activation states that activation's executed op (as ACT_LIPSCHITZ does for its delta)."""
    ops = _executed_ops()
    routed = _routed("forward", "ACT_BOUNDED_FORWARD")
    assert set(routed) >= {"tanh", "silu", "gelu"}
    missing = [fn for fn in routed if not re.search(re.escape(ops[fn]) + r"\b", ACT_BOUNDED_FORWARD.lean_identity)]
    assert missing == []


def test_act_backward_covers_every_activation_the_rule_routes_to_it():
    """As the forward test, for each routed activation's executed backward map: the `act_vjp` arm of
    `PrimCheck/Elementwise.lean` (compared with torch autograd of the activation by the differential test), whose
    `act` arm runs the op ACT_LIPSCHITZ names for it, is bounded in the conjunct carrying `{k_backward_<fn>}`."""
    ops = _executed_ops()
    forward = primcheck_dispatch("Elementwise.lean", "activation")
    backward = primcheck_dispatch("Elementwise.lean", "activationVjp")
    routed = _routed("backward", "ACT_BACKWARD")
    assert set(routed) >= {"relu", "tanh", "sigmoid", "silu", "gelu"}
    conjuncts = ACT_BACKWARD.lean_identity.split("∧\n")
    missing = []
    for fn in routed:
        assert forward[fn].startswith(ops[fn] + " "), (fn, forward[fn], ops[fn])
        if not any(f"{{k_backward_{fn}}}" in c and fn in backward and backward[fn] in c for c in conjuncts):
            missing.append(fn)
    assert missing == []


def _lean_source(path: str) -> str:
    return (FORMAL / path).read_text(encoding="utf-8")


def test_link8_act_vjp_arms_are_the_routed_backward_maps():
    """Link8's `actVjp` (what the rule check's backward bound covers) has one arm per activation the act rule routes to
    ACT_BACKWARD, each the same op as the differential test's `act_vjp` arm."""
    text = _lean_source("TensorEngine/Proofs/RuleCheck/Link8.lean")
    body = text.split("def actVjp ", 1)[1].split("\n\n", 1)[0]
    arms = dict(re.findall(r'\| "(\w+)" => some (.+)$', body, re.M))
    assert sorted(arms) == sorted(_routed("backward", "ACT_BACKWARD"))
    executed = primcheck_dispatch("Elementwise.lean", "activationVjp")
    for fn, term in arms.items():
        head = "id" if term.startswith("fun ") and term.endswith("=> id dy") else term
        assert executed[fn].split()[0] == head, (fn, term, executed[fn])


def test_link8_uniform_backward_bound_covers_every_constant():
    """`act_vjp_le`'s one bound (7/4 in Lean) is at least every `k_backward_<fn>` of ACT_BACKWARD."""
    text = _lean_source("TensorEngine/Proofs/RuleCheck/Link8.lean")
    num, den = re.search(r"theorem act_vjp_le .*?≤ \((\d+) / (\d+)\) \^ 2", text, re.S).groups()
    assert max(value for _, value in ACT_BACKWARD.constants) <= Fraction(int(num), int(den))


@pytest.mark.parametrize("path, anchor", [("TensorEngine/Proofs/RuleCheck/BridgeRule.lean", "| actBounded "),
                                          ("TensorEngine/Proofs/RuleCheck/Forward2.lean",
                                           "theorem forward_act_bounded_sound "),
                                          ("TensorEngine/Proofs/RuleCheck/ConcreteDeep.lean",
                                           "theorem nodeHyp_actBounded ")])
def test_lean_act_bounded_names_are_the_routed_set(path, anchor):
    """The activations the rule check's bounded-forward case admits (`hf : op.fn = ... ∨ ...`) are the ones the act
    rule routes to ACT_BOUNDED_FORWARD."""
    hf = re.search(r"\(hf : (op\.fn = .+?)\)", _lean_source(path).split(anchor, 1)[1], re.S).group(1)
    assert sorted(re.findall(r'op\.fn = "(\w+)"', hf)) == sorted(_routed("forward", "ACT_BOUNDED_FORWARD"))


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


def test_gelu_tanh_forward_attainment_reads_the_proved_lower_moment():
    """phi(z) - phi(-z) = z gives phi(z)^2 + phi(-z)^2 >= z^2 / 2, so E phi(Z)^2 >= E Z^2 / 4 for symmetric Z."""
    how, detail = attainment.attains_table()[("act", "forward", "passthrough", 0, "gelu_tanh: x0")]
    assert how in ("lower", "exact"), detail


@pytest.mark.slow
@pytest.mark.xfail(strict=True, raises=AssertionError,
                   reason="GA2-L-2b: rows whose role no ATTAINS entry names (inner claims passed into an outer one, "
                          "solve.minimum's M terms, passthroughs without a key) are uncited")
def test_every_witness_row_reads_an_attains_role():
    """Every term row of a derivation (not a trained-scale definition) has an ATTAINS entry for its own role, over the
    positivity key-derivation graphs, a dropout attention block and a transformer: a table gap is never silent."""
    from tests.test_claims_positivity import GRAPHS
    from tensor_engine.model_zoo.models import dropout_attention, transformer
    table = attainment.attains_table()
    gaps = set()
    for make in GRAPHS + [dropout_attention, transformer]:
        _, sets = nd.witnesses(lambda: derive_for(make(), ADAM))
        gaps |= {(r.op_kind, r.channel, r.symbols, tuple((c.claim, c.term) for c in r.cited))
                 for s in sets for r in s.rows if nd.row_status(r, table)[0] == "uncited"}
    assert not gaps, sorted(gaps, key=str)[:20]
