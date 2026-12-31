"""Generality audit 2, Lean and claims area (GA2-L-*). Each test asserts the general behaviour; `L9_OPEN` lists the
activations a link is known not to cover (an open finding), and the covered set equals the routed set minus exactly
it."""
import re
from fractions import Fraction

import pytest

from tensor_engine import ADAM, derive_for
from tensor_engine import nondegeneracy as nd
from tensor_engine.activations import ACTIVATIONS
from tensor_engine.claims import ACT_BACKWARD, ACT_BACKWARD_ADJOINT, ACT_LIPSCHITZ, attainment
from tensor_engine.model_zoo.models import dropout_attention, mlp, transformer
from tensor_engine.onset import DegenerateInit
from tensor_engine.solve import Infeasible
from tests.lean_runner import FORMAL, executed_activations
from tests.test_claims_elementwise import _act_routes, _states, act_arms
from tests.test_claims_positivity import BASE_GRAPHS, CONFIGURATIONS, INFEASIBLE, REFUSED


def _routed(direction: str, claim: str) -> list[str]:
    """The activations whose generated act rule reads ``claim`` in ``direction``."""
    return [fn for d, c, fns in _act_routes() if (d, c) == (direction, claim) for fn in fns]


AUDITED = BASE_GRAPHS + [dropout_attention, transformer]       # the witness audit's graphs


# GA2-L-9: the rule-check links do not yet cover the leaky_relu family (`Rules.OpInfo` carries no slope, so
# `Rules.actOp` has one function per name: no forward, ACT_LIPSCHITZ, ReluClaims or backward link).
L9_OPEN = {
    "link8_vjp": {"leaky_relu"},
    "forward:ACT_LEAKY_RELU_FORWARD": {"leaky_relu"},
    "delta:act_change_le": {"leaky_relu"},
    "delta:deltaHyp_act_of_claim": {"leaky_relu"},
    "relu_claims:actFn_zero": {"leaky_relu"},
    "relu_claims:reluClaims_of_real": {"leaky_relu"},
    "backward_route:ACT_BACKWARD": {"leaky_relu"},
}


def _expect_covered(key: str, routed) -> list[str]:
    """The routed activations a link must cover: all but its open set, which must be routed (a closed gap fails)."""
    open_ = L9_OPEN.get(key, set())
    assert open_ <= set(routed), (key, open_ - set(routed))
    return sorted(set(routed) - open_)


def _lean_source(path: str) -> str:
    return (FORMAL / path).read_text(encoding="utf-8")


def _vjp_arms() -> dict[str, str]:
    """Link8's `actVjp` arms: activation -> its executed backward map's Lean term."""
    body = _lean_source("TensorEngine/Proofs/RuleCheck/Link8.lean").split("def actVjp ", 1)[1].split("\n\n", 1)[0]
    return dict(re.findall(r'\| "(\w+)" => some (.+)$', body, re.M))


def test_link8_act_vjp_arms_are_the_routed_backward_maps():
    """Link8's `actVjp` (what the rule check's backward bound covers) has one arm per activation the act rule routes to
    a backward claim, each the same op as the differential test's `act_vjp` arm."""
    arms = _vjp_arms()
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


def _admits(text: str, anchor: str) -> list[str]:
    """The activations a Lean theorem admits: its `hf` names, or for `hf : actVjp op.fn = some v` the `actVjp` arms
    less those its `hu` excludes (`op.fn ≠ "a" ∧ ...`)."""
    statement = text.split(anchor, 1)[1].split(":=", 1)[0]
    if "(hf : actVjp op.fn = some v)" not in statement:
        return _hf(text, anchor)
    excluded = re.findall(r'op\.fn ≠ "(\w+)"', re.search(r"\(hu : (.+?)\)", statement, re.S).group(1))
    return sorted(set(_vjp_arms()) - set(excluded))


def _cited(doc: str) -> set[str]:
    """The claims a docstring cites: each `claims.X`, with the names listed after it (`claims.X or Y`, `X and Y`)."""
    name = r"[A-Z][A-Z0-9_]+"
    lists = re.findall(rf"claims\.({name}(?:,? (?:and|or) {name}|, {name})*)", doc)
    return {c for listed in lists for c in re.findall(name, listed)}


def _link_fns(paths: list[str], pattern: str) -> list[tuple[set[str], list[str]]]:
    """The claims each theorem matching ``pattern`` in ``paths`` cites (`_cited`, in the docstring directly preceding
    it; none without one) and the activations it admits (`_admits`)."""
    out = []
    for path in paths:
        text = _lean_source(path)
        for name in re.findall(rf"^theorem ({pattern}) ", text, re.M):
            head = text.split(f"theorem {name} ", 1)[0].rstrip()
            doc = head[head.rindex("/--"):] if head.endswith("-/") else ""
            out.append((_cited(doc), _admits(text, f"theorem {name} ")))
    return out


def _covered(links, claim, direction_claims, fns) -> list[str]:
    """The ``fns`` a route reading ``claim`` has links for: a link citing that claim, or citing none of the claims
    the act rule reads in that direction (relu's forward from ACT_LIPSCHITZ holds whatever the route)."""
    return sorted({fn for cited, hf in links if claim in cited or not cited & direction_claims for fn in hf} & set(fns))


@pytest.mark.parametrize("claim, fns", list(_forward_routes().items()))
def test_lean_forward_links_cover_each_forward_route(claim, fns):
    """Each forward route of the act rule (a claim, or none) is covered by the `genFwdHyp_act_*_of_claim` theorems,
    none of which mixes activations of different routes: a new activation without a forward link fails here."""
    paths = ("Link3.lean", "LinkExpSubgaussian.lean", "LinkExpNonpositive.lean")
    links = _link_fns([f"TensorEngine/Proofs/RuleCheck/{p}" for p in paths], r"genFwdHyp_act_\w+_of_claim")
    assert all(set(hf) <= set(fns) or not set(hf) & set(fns) for _, hf in links)
    assert _covered(links, claim, set(_forward_routes()) - {None}, fns) == _expect_covered(f"forward:{claim}", fns)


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


@pytest.mark.parametrize("claim, fns", [(c, f) for d, c, f in _act_routes() if d == "delta" and c != "ACT_LIPSCHITZ"])
def test_lean_delta_links_cover_every_delta_route(claim, fns):
    """Every delta route of the act rule has a link citing its claim; ACT_LIPSCHITZ's is `deltaHyp_act_of_claim`."""
    paths = ("Link5.lean", "Link8.lean", "LinkExpSubgaussian.lean", "LinkExpNonpositive.lean")
    links = _link_fns([f"TensorEngine/Proofs/RuleCheck/{p}" for p in paths],
                      r"deltaHyp_act\w*_of_claim")
    delta_claims = {c for d, c, _ in _act_routes() if d == "delta"}
    assert _covered(links, claim, delta_claims, fns) == _expect_covered(f"delta_route:{claim}", fns)


@pytest.mark.parametrize("claim, fns", [(c, f) for d, c, f in _act_routes() if d == "backward"])
def test_lean_backward_links_cover_every_backward_route(claim, fns):
    """Every backward route of the act rule has a `bwdHyp_act*_of_claim` link citing its claim and admitting its
    activations: ACT_BACKWARD and ACT_SOFTPLUS_BACKWARD `bwdHyp_act_of_claim` (the `actVjp` arms but exp and sqrt),
    exp's and sqrt's their own, exp's sub-Gaussian and nonpositive ones (`LinkExpSubgaussian`, `LinkExpNonpositive`)."""
    paths = ("Link8.lean", "LinkExpSubgaussian.lean", "LinkExpNonpositive.lean")
    links = _link_fns([f"TensorEngine/Proofs/RuleCheck/{p}" for p in paths], r"bwdHyp_act\w*_of_claim")
    backward_claims = {c for d, c, _ in _act_routes() if d == "backward"}
    assert _covered(links, claim, backward_claims, fns) == _expect_covered(f"backward_route:{claim}", fns)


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
            *(f"relu_claims:{anchor.split()[1]}" for _, anchor in RELU_CLAIMS_LINKS),
            *(f"delta_route:{c}" for d, c, _ in _act_routes() if d == "delta" and c != "ACT_LIPSCHITZ"),
            *(f"backward_route:{c}" for d, c, _ in _act_routes() if d == "backward")}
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
    (("act", "forward", "act_bounded_forward", 0, "gelu_tanh: x0"), "act_gelu_tanh_lower"),
    (("act", "forward", "act_bounded_forward", 0, "relu6: x0"), "act_relu6_lower"),
    (("act", "forward", "act_bounded_forward", 0, "hardswish: x0"), "act_hardswish_lower"),
    (("act", "forward", "act_bounded_forward", 0, "sin: x0"), "act_sin_lower"),
])
def test_forward_attainment_reads_the_proved_lower_moment(key, claim):
    """The AbsInt init witnesses' lower moments (gelu_tanh / hardswish: phi(z)^2 + phi(-z)^2 >= z^2 / 2, so E phi(Z)^2
    >= E Z^2 / 4 for symmetric Z; relu6 and sin: quadratic minorants) are the claims ATTAINS cites."""
    assert attainment.attains_table()[key] == ("lower", claim)


def _assert_every_row_cited(sets):
    table = attainment.attains_table()
    gaps = {(r.op_kind, r.channel, r.symbols, r.cited)
            for s in sets for r in s.rows if nd.row_status(r, table)[0] == "uncited"}
    assert not gaps, sorted(gaps, key=str)[:20]


# This file is scheduled per test. Amortize module teardown over a few cases, keeping each
# batch addressable by its first case and releasing its witnesses before the next derivation.
_BATCH_SIZE = 8


def _batches(cases):
    return [pytest.param(cases[i:i + _BATCH_SIZE], id=str(cases[i])) for i in range(0, len(cases), _BATCH_SIZE)]


def _audit(cases, check):
    for case in cases:
        try:
            check(case)
        except (Exception, pytest.fail.Exception) as exc:
            exc.add_note(f"Audit case: {case}")
            raise


def _check_graph(index):
    _, sets = nd.witnesses(lambda: derive_for(AUDITED[index](), ADAM))
    _assert_every_row_cited(sets)


@pytest.mark.parametrize("indices", _batches(range(len(AUDITED))))
def test_every_witness_row_reads_an_attains_role(indices):
    """Every term row of a derivation (not a trained-scale definition) has an ATTAINS entry for its own role, over the
    positivity key-derivation graphs, a dropout attention block and a transformer: a table gap is never silent."""
    _audit(indices, _check_graph)


@pytest.mark.parametrize("names", _batches(sorted(CONFIGURATIONS)))
def test_every_configuration_with_a_downstream_divisor_derives(names):
    """No builder configuration is refused for an unclassified forward term (fuzz A4: hardswish / relu6 /
    hardsigmoid, a delta rule without beta or with q = k, a zero-init shortconv); the refused and infeasible ones give
    their derived reason. A divisor whose terms the table attains is not stated as read attained (`attained divisors`).
    Every term row of a derived one has an ATTAINS entry for its own role (one derivation serves both)."""
    _audit(names, _check_configuration)


def _check_configuration(name):
    if name in REFUSED:
        with pytest.raises(DegenerateInit, match=REFUSED[name]):
            derive_for(CONFIGURATIONS[name](), ADAM)
        return
    if name in INFEASIBLE:
        with pytest.raises(Infeasible, match=INFEASIBLE[name]):
            derive_for(CONFIGURATIONS[name](), ADAM)
        return
    d, sets = nd.witnesses(lambda: derive_for(CONFIGURATIONS[name](), ADAM))
    _assert_every_row_cited(sets)
    if name.startswith("act-"):
        stated = {s.family for s in d.stated}
        # stated exactly where the activation's forward rows are upper bounds only
        fn = name[len("act-"):]
        rows = {how for key, (how, _) in attainment.attains_table().items()
                if key[:2] == ("act", "forward") and key[4].split(":")[0] == fn}
        assert ("attained divisors" in stated) == (rows == {"upper_only"}), (fn, rows)
        return
    if name.startswith("delta_rule-"):
        assert "attained divisors" in {s.family for s in d.stated}  # the unrolled read is an upper bound
        uncertified = "linear_channel" in name
        assert any("(`EFFECTIVE_MEMORY`) is not certified" in i for i in d.issues) == uncertified, d.issues
        if uncertified:      # reported, not refused: the decay's own coefficients are still derived
            assert d.params["W_decay"].sigma is not None and d.params["W_decay"].mu is not None
