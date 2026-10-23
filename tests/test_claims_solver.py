"""Solver certificates (claim `lp_certificate`, `tensor_engine/claims/solver_certificates.py`).

The engine's exponents come from float LP solves (HiGHS) rationalised with `limit_denominator(1000)`. For the
certified derivations, every lexicographic solve of `derive`'s final `_solve` gets an exact certificate
(point + dual multipliers); Lean's kernel checks them (formal/TensorEngine/Proofs/Solver/<Name>.lean, built by
`tests/test_claims.py -k Solver`). Here: the files are current, every certificate verifies in exact arithmetic,
the certified optima are the engine's (per solve, and `derive`'s returned rules, envelopes included, along each
solved axis or ray), perturbed certificates are rejected, and the certifier catches rounding errors. The uniqueness
data (order independence, trade-offs, face bounds) is checked in tests/test_uniqueness.py."""
import dataclasses
import re
from fractions import Fraction
from types import SimpleNamespace

import pytest

from tensor_engine import Mono
from tensor_engine import solve
from tensor_engine.claims import FORMAL, solver
from tensor_engine.claims import solver_certificates as sc
from tensor_engine.exponents import Affine, Envelope, Var
from tools.solver_certificates import CERTIFIED, certificates, derivations, lean_file, uniqueness

F = Fraction
CERTS = {name: certificates(name) for name in CERTIFIED}


@pytest.mark.parametrize("name", CERTIFIED)
def test_certificate_files_are_current(name):
    path = sc.CERT_DIR / f"{name}.lean"
    assert path.exists() and path.read_text(encoding="utf-8") == lean_file(name), \
        f"{path.name} is stale: run `python -m tensor_engine.claims.solver_certificates --write`"


def test_no_stale_certificate_files():
    expected = {"Check.lean"} | {f"{name}.lean" for name in CERTIFIED}
    assert {p.name for p in sc.CERT_DIR.glob("*.lean")} == expected


def test_every_certified_derivation_is_proved_in_lean():
    """Proofs/Solver.lean imports each certificate file and applies the claim to it; the axiom check covers it."""
    proofs = (FORMAL / "TensorEngine" / "Proofs" / "Solver.lean").read_text(encoding="utf-8")
    with_envelopes = tuple(name for name in CERTIFIED if "def envelopes :" in lean_file(name))
    expected = tuple(f"Solver.{name}.{theorem}" for name in CERTIFIED for theorem in ("lex_max", "unique"))
    expected += tuple(f"Solver.{name}.sampled_envelopes_match" for name in with_envelopes)
    with_searches = tuple(name for name in CERTIFIED if "def searches :" in lean_file(name))
    expected += ("Solver.searchCheck_sound",)
    expected += tuple(f"Solver.{name}.searches_sound" for name in with_searches)
    assert solver.EXTRA_THEOREMS == expected
    for name in CERTIFIED:
        assert f"import TensorEngine.Proofs.Solver.{name}\n" in proofs
        assert re.search(rf"theorem Solver\.{name}\.lex_max : ∀ u ∈ Solver\.{name}\.uniqueness,", proofs)
        assert (re.search(rf"theorem Solver\.{name}\.sampled_envelopes_match : ∀ e ∈ Solver\.{name}\.envelopes,",
                          proofs) is not None) == (name in with_envelopes)
        assert re.search(rf"theorem Solver\.{name}\.unique : ∀ u ∈ Solver\.{name}\.uniqueness,", proofs)
        assert (re.search(rf"theorem Solver\.{name}\.searches_sound : ∀ s ∈ Solver\.{name}\.searches,", proofs)
                is not None) == (name in with_searches)


def test_no_headline_theorem_quantifies_over_an_empty_generated_list():
    """A universal headline must not become true solely because its generated collection is empty."""
    proofs = (FORMAL / "TensorEngine" / "Proofs" / "Solver.lean").read_text(encoding="utf-8")
    for name in CERTIFIED:
        generated = lean_file(name)
        empty = re.findall(r"def (\w+) : List \w+ := \[\]", generated)
        for collection in empty:
            assert not re.search(rf"theorem Solver\.{name}\.[\w]*(?:exact|forall)[\w]*\s*:\s*∀ \w+ ∈ "
                                 rf"Solver\.{name}\.{collection}\b", proofs, re.IGNORECASE)


@pytest.mark.slow
def test_retained_runtime_searches_are_kernel_checked():
    """Runtime searches are retained and rendered with their complete trees, including empty leaves: those of the solves
    the returned rules come from (`_derive_with`), not of the share iteration's earlier derivations."""
    _, derivation, _, _ = CERTS["PrenormTanhHalfSgd"]
    searches = [certificate for certificate in derivation.certificates
                if isinstance(certificate, sc.SearchCertificate)]
    all_searches = [certificate for _, corpus, _, _ in CERTS.values() for certificate in corpus.certificates
                    if isinstance(certificate, sc.SearchCertificate)]
    text = lean_file("PrenormTanhHalfSgd")
    union_text = lean_file("AttentionUnitScoresAdam")
    for _, corpus, _, _ in CERTS.values():
        retained = [c for c in corpus.certificates if isinstance(c, sc.SearchCertificate)]
        assert len({(repr(c.rows), repr(c.weights)) for c in retained}) == len(retained)
        assert all(c.samples for c in retained if len(c.weights) > 1)   # a joint ray's gradients, checked at its point
    assert all(sc.verify(certificate) == [] for certificate in searches)
    assert all(sc.search_check(certificate) for certificate in all_searches)
    assert "theorem search_checks : searches.all searchCheck = true := by decide +kernel" in text
    assert "SearchTree.leaf" in text
    assert "SearchTree.split" in union_text and "infeasible :=" in union_text


def _assert_search_matches_request(request, certificate):
    rows, variables, order, axis, pinned, desiderata, result = request
    index = {variable: i for i, variable in enumerate(variables)}
    weights = {axis: F(1)} if isinstance(axis, str) else axis

    def rational_row(expression):
        return ({index[variable]: F(coefficient) for variable, coefficient in expression.coeffs},
                -expression.const.at(weights))

    single = [(item.alternatives[0], item.why) for item in desiderata if len(item.alternatives) == 1]
    multiple = [item for item in desiderata if len(item.alternatives) > 1]
    assert certificate.names == [f"{variable.kind}[{variable.owner}]" for variable in variables]
    assert certificate.rows == [rational_row(expression) for expression, _ in rows + single]
    assert certificate.whys == [str(why) for _, why in rows + single]
    assert certificate.disjunctions == [[rational_row(alternative) for alternative in item.alternatives]
                                        for item in multiple]
    assert certificate.disjunction_whys == [item.why for item in multiple]
    assert certificate.pin_values == {index[variable]: value for variable, value in pinned.items()}
    assert certificate.objectives == [index[variable] for variable in order if variable not in pinned]
    assert certificate.weights == weights
    assert (certificate.result is None) == (result is None)
    if result is not None:
        assert all(certificate.result[index[variable]] == result[variable] for variable in [*order, *pinned])


@pytest.mark.slow
def test_retained_searches_correspond_to_the_solve_requests(monkeypatch):
    """Capture the request at solve.py's branch-certification boundary and independently translate its LP fields."""
    original = solve._certify_branches
    captured = []

    def recording(rows, variables, order, axis, pinned, desiderata, result, evaluator=None):
        certificate = original(rows, variables, order, axis, pinned, desiderata, result, evaluator)
        captured.append(([list(rows), list(variables), list(order), axis, dict(pinned), tuple(desiderata), result],
                         certificate))
        return certificate

    monkeypatch.setattr(solve, "_certify_branches", recording)
    retained = []
    for name in CERTIFIED:
        derivation = derivations()[name][1]()
        retained.extend(certificate for certificate in derivation.certificates
                        if isinstance(certificate, sc.SearchCertificate))
    pairs = [(request, certificate) for request, certificate in captured
             if any(certificate is item for item in retained)]
    assert {id(certificate) for _, certificate in pairs} == {id(certificate) for certificate in retained}
    for request, certificate in pairs:
        _assert_search_matches_request(request, certificate)
        assert sc.verify(certificate) == []
        assert sc.search_check(certificate)

    request, certificate = next((request, certificate) for request, certificate in pairs
                                if request[0] and request[2] and
                                any(len(item.alternatives) > 1 for item in request[5]))
    changed = [*request]
    changed[0] = request[0][1:]
    with pytest.raises(AssertionError):
        _assert_search_matches_request(changed, certificate)
    changed = [*request]
    desiderata = list(request[5])
    k = next(i for i, item in enumerate(desiderata) if len(item.alternatives) > 1)
    desiderata[k] = dataclasses.replace(desiderata[k], alternatives=desiderata[k].alternatives[1:])
    changed[5] = tuple(desiderata)
    with pytest.raises(AssertionError):
        _assert_search_matches_request(changed, certificate)
    changed = [*request]
    objective = next(variable for variable in request[2] if variable not in request[4])
    changed[2] = [variable for variable in request[2] if variable != objective]
    with pytest.raises(AssertionError):
        _assert_search_matches_request(changed, certificate)


def test_every_advertised_search_collection_is_nondegenerate():
    advertised = {match.group(1) for theorem in solver.EXTRA_THEOREMS
                  if (match := re.fullmatch(r"Solver\.(\w+)\.searches_sound", theorem))}
    actual = {name for name, (_, derivation, _, _) in CERTS.items()
              if any(isinstance(certificate, sc.SearchCertificate) for certificate in derivation.certificates)}
    assert advertised == actual

    def leaves(node):
        return [node.leaf] if node.leaf is not None else [leaf for child in node.children for leaf in leaves(child)]

    for name in advertised:
        searches = [certificate for certificate in CERTS[name][1].certificates
                    if isinstance(certificate, sc.SearchCertificate)]
        assert searches, name
        assert all(search.objectives for search in searches), name
        assert any(any(len(alternatives) >= 2 for alternatives in search.disjunctions) for search in searches), name
        # an accepted search, or a rejected one whose tree certifies an infeasible branch
        assert any(search.result is not None or any(leaf.infeasible for leaf in leaves(search.tree))
                   for search in searches), name

    rejected = [search for search in CERTS["AttentionUnitScoresAdam"][1].certificates
                if isinstance(search, sc.SearchCertificate) and search.result is None]
    assert rejected
    assert any(leaf.infeasible for search in rejected for leaf in leaves(search.tree))
    assert all(sc.verify(search) == [] and sc.search_check(search) for search in rejected)


@pytest.mark.parametrize("name", CERTIFIED)
def test_certificates_verify_exactly(name):
    _, _, calls, certs = CERTS[name]
    assert calls and len(calls) == len(certs)
    for cert, union in zip(certs, uniqueness(name)):
        assert sc.verify(cert, union) == [], cert.label


@pytest.mark.parametrize("name", CERTIFIED)
def test_certified_optima_are_the_engines(name):
    """Per solve: the certified point is the engine's solution. And `derive`'s returned rules (sigma, mu,
    multipliers; sampled envelope rules where axes couple) reproduce the certified optimum on every solved axis and
    every ray `_couplings` solved, including its finite-difference points."""
    _, d, calls, certs = CERTS[name]
    for call, cert in zip(calls, certs):
        values = sc.certified_values(call, cert)
        assert values == {v: call.solution[v] for v in values}
        weights = {call.axis: F(1)} if isinstance(call.axis, str) else call.axis
        for v, x in values.items():
            if v.kind == "alpha":
                rule = d.factors[v.owner]
            elif v.kind == "sigma":
                rule = d.params[v.owner].sigma
            else:
                rule = d.params[v.owner].mu
            assert rule.at(weights) == x, (call.axis, v, rule)


def test_adapter_override_certificate_pins_the_shipped_derivation():
    """The generated data fixes the pinned multiplier and imposed init rules returned by the engine."""
    expected = {
        "res": Mono.of(depth=-1),
        "W_up_A": (Mono.of(width="-1/2"), Mono.of(width=-1)),
        "W_up_B": (None, Mono.of(width="-1/2")),
        "W_down_A": (Mono.of(width="-1/2"), Mono.of(width=-1)),
        "W_down_B": (None, Mono.of(width="-1/2")),
    }
    derivation = CERTS["AdapterPinnedAdam"][1]
    actual = {parameter: (derivation.params[parameter].sigma, derivation.params[parameter].mu)
              for parameter in expected if parameter != "res"}
    assert derivation.factors["res"] == expected["res"]
    assert actual == {parameter: rule for parameter, rule in expected.items() if parameter != "res"}


def test_envelope_rules_reproduce_the_certified_solves():
    """MlpPositionsAdam is the coupled case (Adam's coherence law min(n^-1/2, sqrt(P)/n) for mu[W_h], mu[W_out]):
    its exact regional envelopes match every retained axis solve (also checked by Lean's `envelopes_check`)."""
    _, d, calls, certs = CERTS["MlpPositionsAdam"]
    assert isinstance(d.params["W_h"].mu, Envelope)
    envelopes = sc.envelope_rules(d, calls)
    assert {str(e.var) for e in envelopes} == {"mu[W_h]", "mu[W_out]"}
    for env in envelopes:
        assert len(env.samples) == len(calls)       # every solve, single axes and rays
        assert sc.verify_envelope(env, certs) == []
    with_envelopes = {name: {str(e.var) for e in sc.envelope_rules(CERTS[name][1], CERTS[name][2])}
                      for name in CERTIFIED}
    assert with_envelopes == {name: {"mu[W_h]", "mu[W_out]"} if name == "MlpPositionsAdam" else set()
                              for name in CERTIFIED}


@pytest.mark.parametrize("name", CERTIFIED)
def test_perturbed_certificates_are_rejected(name):
    """Negative control (also in Lean: `rejects_raised` / `rejects_lowered`, once for all certificates, in the
    `Controls` namespace of `Proofs/Solver/Check.lean`)."""
    for cert in CERTS[name][3]:
        for delta in (sc.NEGATIVE_DELTA, -sc.NEGATIVE_DELTA):
            assert sc.verify_certificate(sc.perturbed(cert, delta), piece=True), (cert.label, delta)


def _one_variable_lp(coef: int, const: int):
    """max mu[x] s.t. coef * mu[x] - const <= 0 (as a row of `solve._build`, over the width axis)."""
    x = Var("mu", "x")
    rows = [(Affine(Mono.of(width=-const), ((x, F(coef)),)), "test row")]
    solution = solve._solve_axis(rows, [x], [x], "width", {})
    return sc.LexSolve(rows, [x], [x], "width", {}, solution), x


def test_rounding_error_of_the_engine_is_caught():
    """max x s.t. 1001 x <= 1: the optimum 1/1001 rationalises (denominator <= 1000) to 1/1000, which is
    infeasible. The engine returns it; the certifier refuses it."""
    call, x = _one_variable_lp(1001, 1)
    assert call.solution[x] == F(1, 1000)
    with pytest.raises(ValueError, match="infeasible"):
        sc.certify(call, "lp0")


def test_dual_multipliers_are_repaired_exactly():
    """max x s.t. 1001 x <= 1001: the optimum 1 is exact, but the dual 1/1001 rationalises to 1/1000; the
    certifier recomputes it exactly on its support."""
    call, x = _one_variable_lp(1001, 1001)
    assert call.solution[x] == 1
    cert = sc.certify(call, "lp0")
    assert cert.steps == [(0, {0: F(1, 1001)})]
    assert sc.verify(cert) == []


def test_capture_rejects_a_desideratum_with_an_absent_variable(monkeypatch):
    """Certification must not silently weaken a union when one alternative is outside the recorded LP space."""
    x, absent = Var("mu", "x"), Var("mu", "absent")
    item = solve.Desideratum("stability", (Affine.var(x), Affine.var(absent)), "complete union")

    monkeypatch.setattr(solve, "_solve_axis", lambda rows, variables, order, axis, pinned, desiderata=(): {x: F(0)})

    def fake_solve(*args, couplings=False, **kwargs):
        solve._solve_axis([], [x], [x], "width", {})
        return SimpleNamespace(desiderata=(item,), graph=SimpleNamespace(loss_inputs=()), reads=())

    monkeypatch.setattr(solve, "_solve", fake_solve)
    with pytest.raises(ValueError, match=r"variables absent.*mu\[absent\]"):
        sc.capture(lambda: solve._solve(couplings=True))


def test_selected_piece_is_not_a_union_optimum():
    """x=0 maximises the x<=0 piece, but the union permits x=2."""
    call, x = _one_variable_lp(1, 2)
    call.solution[x] = F(0)
    call.desiderata = (solve.Desideratum("stability",
        (Affine.var(x), -Affine.var(x) + Mono.of(width=1)), "split"),)
    cert = sc.certify(call, "piece")
    assert cert.base_row_count == 1 and cert.rows[1] == ({0: F(1)}, F(0))
    assert any("piece certificate" in problem for problem in sc.verify(cert))
    assert any("piece certificate" in problem for problem in sc.verify_certificate(cert))
    assert sc.verify_certificate(cert, piece=True) == []
    bogus = sc.UniquenessCertificate("union", cert,
        [sc.Bnd({0: F(1)}, [], ("leaf", {0: F(1)}))], [],
        [sc.Bnd({0: F(1)}, [], ("leaf", {0: F(1)}))], [], [], [])
    assert any("maximality" in problem for problem in sc.verify(cert, bogus))
    assert sc.verify(dataclasses.replace(cert, label="other"), bogus) == [
        "union proof is not about the given certificate"]
