"""Generality audit 2, Lean and claims area (GA2-L-*). Each test asserts the general behaviour; `L9_OPEN` lists the
activations a link is known not to cover (an open finding), and the covered set equals the routed set minus exactly it."""
import re
from fractions import Fraction

import pytest

from tensor_engine import ADAM, derive_for
from tensor_engine import nondegeneracy as nd
from tensor_engine.activations import ACTIVATIONS
from tensor_engine.claims import ACT_BACKWARD, ACT_BACKWARD_ADJOINT, ACT_LIPSCHITZ, attainment
from tensor_engine.model_zoo.models import mlp
from tests.lean_runner import FORMAL, executed_activations
from tests.test_claims_elementwise import _act_routes, _states, act_arms


def _routed(direction: str, claim: str) -> list[str]:
    """The activations whose generated act rule reads ``claim`` in ``direction``."""
    return [fn for d, c, fns in _act_routes() if (d, c) == (direction, claim) for fn in fns]


# GA2-L-9: the rule-check links do not yet cover task 80's activations: abs / exp / sqrt / leaky_relu forward (no FwdHypPrim
# case), exp / sqrt / leaky_relu backward (Link8's actVjp is one uniform bound; exp and sqrt need their range), the
# leaky_relu family in the ACT_LIPSCHITZ and ReluClaims links (`Rules.actOp` has one function per name).
L9_OPEN = {
    "link8_vjp": {"exp", "leaky_relu", "sqrt"},
    "forward:ACT_ABS_FORWARD": {"abs"},
    "forward:ACT_EXP_FORWARD": {"exp"},
    "forward:ACT_LEAKY_RELU_FORWARD": {"leaky_relu"},
    "forward:ACT_SQRT_FORWARD": {"sqrt"},
    "delta:act_change_le": {"leaky_relu"},
    "delta:deltaHyp_act_of_claim": {"leaky_relu"},
    "relu_claims:actFn_zero": {"leaky_relu"},
    "relu_claims:reluClaims_of_real": {"leaky_relu"},
}


def _expect_covered(key: str, routed) -> list[str]:
    """The routed activations a link must cover: all but its open set, which must be routed (a closed gap fails)."""
    open_ = L9_OPEN.get(key, set())
    assert open_ <= set(routed), (key, open_ - set(routed))
    return sorted(set(routed) - open_)


def _lean_source(path: str) -> str:
    return (FORMAL / path).read_text(encoding="utf-8")


def test_link8_act_vjp_arms_are_the_routed_backward_maps():
    """Link8's `actVjp` (what the rule check's backward bound covers) has one arm per activation the act rule routes to
    a backward claim, each the same op as the differential test's `act_vjp` arm."""
    text = _lean_source("TensorEngine/Proofs/RuleCheck/Link8.lean")
    body = text.split("def actVjp ", 1)[1].split("\n\n", 1)[0]
    arms = dict(re.findall(r'\| "(\w+)" => some (.+)$', body, re.M))
    routed = [fn for d, _, fns in _act_routes() if d == "backward" for fn in fns]
    assert sorted(arms) == _expect_covered("link8_vjp", routed)
    executed = executed_activations(backward=True)
    for fn, term in arms.items():
        head = "id" if term.startswith("fun ") and term.endswith("=> id dy") else term
        assert executed[fn].split()[0] == head, (fn, term, executed[fn])


def test_link8_uniform_backward_bound_covers_every_constant():
    """`act_vjp_le`'s one bound (7/4 in Lean) is at least every `k_backward_<fn>` of ACT_BACKWARD."""
    text = _lean_source("TensorEngine/Proofs/RuleCheck/Link8.lean")
    num, den = re.search(r"theorem act_vjp_le .*?≤ \((\d+) / (\d+)\) \^ 2", text, re.S).groups()
    assert max(value for _, value in ACT_BACKWARD.constants) <= Fraction(int(num), int(den))


@pytest.mark.parametrize("path, anchor, claim", [
    ("TensorEngine/Proofs/RuleCheck/BridgeRule.lean", "| actBounded ", "ACT_BOUNDED_FORWARD"),
    ("TensorEngine/Proofs/RuleCheck/Forward2.lean", "theorem forward_act_bounded_sound ", "ACT_BOUNDED_FORWARD"),
    ("TensorEngine/Proofs/RuleCheck/ConcreteDeep.lean", "theorem nodeHyp_actBounded ", "ACT_BOUNDED_FORWARD"),
    ("TensorEngine/Proofs/RuleCheck/BridgeRule.lean", "| actAffine ", "ACT_SOFTPLUS_FORWARD"),
    ("TensorEngine/Proofs/RuleCheck/PerOp7.lean", "theorem forward_act_affine_sound ", "ACT_SOFTPLUS_FORWARD")])
def test_lean_act_forward_case_names_are_the_routed_set(path, anchor, claim):
    """The activations a rule-check forward case for one claim admits (`hf : op.fn = ... ∨ ...`) are the ones the act
    rule routes to that claim."""
    hf = re.search(r"\(hf : (op\.fn = .+?)\)", _lean_source(path).split(anchor, 1)[1], re.S).group(1)
    assert sorted(re.findall(r'op\.fn = "(\w+)"', hf)) == sorted(_routed("forward", claim))


def _hf(text: str, anchor: str) -> list[str]:
    """The activations a Lean theorem's `(hf : <f> = "a" ∨ ...)` hypothesis admits."""
    hf = re.search(r"\(hf : (\S+ = .+?)\)", text.split(anchor, 1)[1], re.S).group(1)
    return sorted(re.findall(r'= "(\w+)"', hf))


def _forward_routes() -> dict[str | None, list[str]]:
    """Forward claim (None: output ~ input) -> the activations the generated act rule routes to it."""
    routes: dict = {}
    for claim, fns in act_arms("forward"):
        routes.setdefault(claim, []).extend(fns)
    return {claim: sorted(fns) for claim, fns in routes.items()}


def _link_fns(paths: list[str], pattern: str) -> list[list[str]]:
    """The `hf` activation lists of the theorems matching ``pattern`` in ``paths``."""
    out = []
    for path in paths:
        text = _lean_source(path)
        out += [_hf(text, f"theorem {name} ") for name in re.findall(rf"^theorem ({pattern}) ", text, re.M)]
    return out


@pytest.mark.parametrize("claim, fns", list(_forward_routes().items()))
def test_lean_forward_links_cover_each_forward_route(claim, fns):
    """Each forward route of the act rule (a claim, or none) is covered by Link3's `fwdHyp_act_*_of_claim` theorems,
    none of which mixes routes: a new activation without a forward link fails here."""
    links = _link_fns(["TensorEngine/Proofs/RuleCheck/Link3.lean"], r"fwdHyp_act_\w+_of_claim")
    assert all(set(link) <= set(fns) or not set(link) & set(fns) for link in links)
    assert sorted({fn for link in links for fn in link} & set(fns)) == _expect_covered(f"forward:{claim}", fns)


DELTA_LINKS = [("theorem act_change_le ", "ACT_LIPSCHITZ"), ("theorem deltaHyp_act_of_claim ", "ACT_LIPSCHITZ"),
               ("theorem act_softplus_change_le ", "ACT_SOFTPLUS_LIPSCHITZ"),
               ("theorem deltaHyp_act_softplus_of_claim ", "ACT_SOFTPLUS_LIPSCHITZ")]


@pytest.mark.parametrize("anchor, claim", DELTA_LINKS)
def test_lean_delta_links_are_the_routed_set(anchor, claim):
    """A delta link (`act_change_le` / `deltaHyp_act_of_claim`, and their softplus forms) admits exactly the
    activations the act rule routes to its claim."""
    text = _lean_source("TensorEngine/Proofs/RuleCheck/Link5Claims.lean" if "change" in anchor
                        else "TensorEngine/Proofs/RuleCheck/Link5.lean")
    assert _hf(text, anchor) == _expect_covered(f"delta:{anchor.split()[1]}", _routed("delta", claim))


@pytest.mark.parametrize("fns", [f for d, c, f in _act_routes() if d == "delta" and c != "ACT_LIPSCHITZ"])
def test_lean_delta_links_cover_every_delta_route(fns):
    """Every delta route of the act rule has a link; ACT_LIPSCHITZ's is `deltaHyp_act_of_claim`."""
    links = _link_fns([f"TensorEngine/Proofs/RuleCheck/{p}" for p in ("Link5.lean", "Link8.lean")],
                      r"deltaHyp_act\w*_of_claim")
    assert sorted({fn for link in links for fn in link} & set(fns)) == sorted(fns)


def test_link5_uniform_change_bound_covers_every_constant():
    """`act_change_le`'s one bound ((7/4)² in Lean) is at least every `k_lipschitz_<fn>` of ACT_LIPSCHITZ."""
    text = _lean_source("TensorEngine/Proofs/RuleCheck/Link5Claims.lean")
    num, den = re.search(r"theorem act_change_le .*?≤ \((\d+) / (\d+)\) \^ 2", text, re.S).groups()
    assert max(value for _, value in ACT_LIPSCHITZ.constants) <= Fraction(int(num), int(den))


RELU_CLAIMS_LINKS = [("TensorEngine/Proofs/RuleCheck/LinkBundlesBasic.lean", "theorem actFn_zero "),
                     ("TensorEngine/Proofs/RuleCheck/LinkBundles.lean", "theorem reluClaims_of_real ")]


@pytest.mark.parametrize("path, anchor", RELU_CLAIMS_LINKS)
def test_relu_claims_links_are_the_lipschitz_activations_vanishing_at_zero(path, anchor):
    """`ReluClaims` (forward from ACT_LIPSCHITZ at the base point 0) is derived for exactly the activations routed to
    ACT_LIPSCHITZ with phi(0) = 0."""
    routed = [fn for fn in _routed("delta", "ACT_LIPSCHITZ") if ACTIVATIONS[fn].zero_at_zero]
    assert _hf(_lean_source(path), anchor) == _expect_covered(f"relu_claims:{anchor.split()[1]}", routed)


def test_every_open_link_key_is_checked():
    """Each `L9_OPEN` key is one a link test checks (a key nothing reads, such as a renamed route, would hide a gap)."""
    keys = {"link8_vjp", *(f"forward:{claim}" for claim in _forward_routes()),
            *(f"delta:{anchor.split()[1]}" for anchor, _ in DELTA_LINKS),
            *(f"relu_claims:{anchor.split()[1]}" for _, anchor in RELU_CLAIMS_LINKS)}
    assert set(L9_OPEN) <= keys, sorted(set(L9_OPEN) - keys)


def test_act_backward_adjoint_states_every_backward_routed_map():
    """ACT_BACKWARD_ADJOINT states the executed backward map of every activation routed to ACT_BACKWARD."""
    executed = executed_activations(backward=True)
    fns = _routed("backward", "ACT_BACKWARD")
    assert [fn for fn in fns if not _states(ACT_BACKWARD_ADJOINT.lean_identity, executed[fn])] == []


def test_relu6_witness_rows_do_not_borrow_other_activations_attainment():
    """A relu6 row's status rests only on relu6 entries: its init rows are attained by its own lower claim, no other
    activation's, and its change (a Lipschitz bound, ACT_LIPSCHITZ) is upper-only as for every non-identity
    activation."""
    table = attainment.attains_table()
    _, sets = nd.witnesses(lambda: derive_for(mlp(act="relu6"), ADAM))
    rows = [r for ws in sets for r in ws.rows if r.op_kind == "act" and r.why.startswith("term of ")]
    assert any(r.init for r in rows) and any(not r.init for r in rows)
    others = {detail for key, (how, detail) in table.items()
              if key[0] == "act" and how == "lower" and not key[4].startswith("relu6: ")}
    for row in rows:
        status, basis = nd.row_status(row, table)
        assert not others & {b.split("#", 1)[0] for b in basis}, (row.why, status, basis)
        if row.init:
            assert (status, basis) == ("attained", ["act_relu6_lower"]), (row.why, status, basis)
        else:
            assert status == "upper_only" and all(b.startswith("act_lipschitz#0: ") for b in basis), (row.why, basis)


@pytest.mark.parametrize("key, claim", [
    (("act", "forward", "passthrough", 0, "gelu_tanh: x0"), "act_gelu_tanh_lower"),
    (("act", "forward", "act_bounded_forward", 0, "relu6: x0"), "act_relu6_lower"),
    (("act", "forward", "act_bounded_forward", 0, "hardswish: x0"), "act_hardswish_lower"),
    (("act", "forward", "passthrough", 0, "sin: x0"), "act_sin_lower"),
])
def test_forward_attainment_reads_the_proved_lower_moment(key, claim):
    """The AbsInt init witnesses' lower moments (gelu_tanh / hardswish: phi(z)^2 + phi(-z)^2 >= z^2 / 2, so E phi(Z)^2
    >= E Z^2 / 4 for symmetric Z; relu6 and sin: quadratic minorants) are the claims ATTAINS cites."""
    assert attainment.attains_table()[key] == ("lower", claim)


@pytest.mark.slow
def test_every_witness_row_reads_an_attains_role():
    """Every term row of a derivation (not a trained-scale definition) has an ATTAINS entry for its own role, over the
    positivity key-derivation graphs, a dropout attention block and a transformer: a table gap is never silent."""
    from tests.test_claims_positivity import GRAPHS
    from tensor_engine.model_zoo.models import dropout_attention, transformer
    table = attainment.attains_table()
    gaps = set()
    for make in GRAPHS + [dropout_attention, transformer]:
        _, sets = nd.witnesses(lambda: derive_for(make(), ADAM))
        gaps |= {(r.op_kind, r.channel, r.symbols, r.cited)
                 for s in sets for r in s.rows if nd.row_status(r, table)[0] == "uncited"}
    assert not gaps, sorted(gaps, key=str)[:20]
