"""Solver certificates (claim `lp_certificate`, `tensor_engine/claims/solver_certificates.py`).

The engine's exponents come from float LP solves (HiGHS); each lexicographic stage takes the exact bound of its
rationalised dual. For the certified derivations, every lexicographic solve of `derive`'s final `_solve` gets an
exact certificate (point + dual multipliers); Lean's kernel checks them
(formal/TensorEngine/Proofs/Solver/<Name>.lean, built by `tests/test_claims.py -k Solver`). Here: the files are
current, every certificate verifies in exact arithmetic, the certified optima are the engine's (per solve, and
`derive`'s returned rules, envelopes included, along each solved axis or ray), perturbed certificates are rejected,
and the certifier catches rounding errors. The uniqueness data (order independence, trade-offs, face bounds) is
checked in tests/test_uniqueness.py."""
import dataclasses
from dataclasses import replace
from collections import Counter
import re
from fractions import Fraction
from types import SimpleNamespace

import pytest

from tensor_engine import Mono, derive
from tensor_engine import frozen_reads, solve
from tensor_engine.claims import FORMAL, solver
from tensor_engine.claims import solver_certificates as sc
from tensor_engine.exponents import Affine, Envelope, Var
from tensor_engine.lp import combination, search_check
from tensor_engine.model_zoo.models import mlp
from tests.cached import cache
from tests.witnessed_rows import witnessed
from tests.lean_runner import failure, lake, lean_file as check_lean_file, requires_lean
from tools import solver_certificates as generator
from tools.solver_certificates import CERTIFIED, certificates, derivations, uniqueness

F = Fraction
lean_modules = cache(generator.lean_modules)


def umbrella(name):
    return lean_modules(name)[f"{name}.lean"]


def all_modules(name):
    return "".join(lean_modules(name).values())


@pytest.mark.parametrize("name", CERTIFIED)
def test_certificate_files_are_current(name):
    for path, text in lean_modules(name).items():
        path = sc.CERT_DIR / path
        assert path.exists() and path.read_text(encoding="utf-8") == text, \
            f"{path.name} is stale: run `python -m tensor_engine.claims.solver_certificates --write`"


def test_no_stale_certificate_files(monkeypatch):
    monkeypatch.setattr(generator, "lean_modules", lean_modules)
    expected = {"Check.lean", "Pruning.lean", "FixedPoint.lean"}
    expected |= {path.relative_to(sc.CERT_DIR).as_posix() for path in generator.files()}
    assert {path.relative_to(sc.CERT_DIR).as_posix() for path in sc.CERT_DIR.rglob("*.lean")} == expected


@pytest.mark.parametrize("write", [False, True])
def test_certificate_cli_removes_only_stale_modules_under_write(tmp_path, monkeypatch, write):
    protected = [tmp_path / name for name in ("Check.lean", "Pruning.lean", "FixedPoint.lean")]
    stale = [tmp_path / "Old.lean", *(tmp_path / "Old" / p.name for p in protected)]
    changed = tmp_path / "Current.lean"
    unchanged = tmp_path / "Kept.lean"
    other = tmp_path / "notes.txt"
    for path in [*protected, *stale, changed, unchanged, other]:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("old", encoding="utf-8")
    timestamp = unchanged.stat().st_mtime_ns
    new = tmp_path / "New" / "Solve.lean"
    monkeypatch.setattr(generator, "CERT_DIR", tmp_path)
    monkeypatch.setattr(generator, "files", lambda: {changed: "new", unchanged: "old", new: "generated"})
    monkeypatch.setattr("sys.argv", ["solver_certificates", *(["--write"] if write else [])])

    generator.main()

    assert changed.read_text(encoding="utf-8") == ("new" if write else "old")
    assert new.exists() == write
    if write:
        assert new.read_text(encoding="utf-8") == "generated"
    assert all(path.exists() == (not write) for path in stale)
    assert all(path.read_text(encoding="utf-8") == "old" for path in [*protected, unchanged, other])
    assert unchanged.stat().st_mtime_ns == timestamp


def test_every_certified_derivation_is_proved_in_lean():
    """Proofs/Solver.lean imports each certificate file and applies the claim to it; the axiom check covers it."""
    proofs = (FORMAL / "TensorEngine" / "Proofs" / "Solver.lean").read_text(encoding="utf-8")
    with_envelopes = tuple(name for name in CERTIFIED if "def envelopes :" in umbrella(name))
    expected = tuple(f"Solver.{name}.{theorem}" for name in CERTIFIED
                     for theorem in ("lex_max", "unique", "pruning_checks"))
    expected += tuple(f"Solver.{name}.sampled_envelopes_match" for name in with_envelopes)
    with_searches = tuple(name for name in CERTIFIED if "def searches :" in umbrella(name))
    expected += ("Solver.searchCheck_sound",)
    expected += tuple(f"Solver.{name}.searches_sound" for name in with_searches)
    expected += tuple(f"Solver.Controls.{name}" for name in (
        "accepts_pruning_trace", "rejects_pruning_omitted_step", "rejects_pruning_wrong_position",
        "rejects_pruning_retargeted", "rejects_pruning_foreign_lp", "rejects_pruning_enlarged_base_prefix",
        "rejects_pruning_wrong_dual", "rejects_pruning_wrong_final_state", "accepts_merged_split",
        "accepts_form_shifted_split", "unshifted_search_passes_all_but_shiftedOk",
        "rejects_merged_split_of_unshifted_disjunctions", "repeated_search_passes_all_but_shiftedOk",
        "rejects_repeated_split_member"))
    expected += ("Solver.lower_feasible",) + tuple(f"Solver.Controls.{name}" for name in (
        "accepts_fixed_point", "rejects_shrinking_piece", "rejects_loosening_row"))
    with_fixed_points = tuple(name for name in CERTIFIED if f"{name}/FixedPoint.lean" in lean_modules(name))
    expected += tuple(f"Solver.{name}.{theorem}" for name in with_fixed_points
                      for theorem in ("fixed_point_greatest", "fixed_point_rejects_flipped"))
    assert solver.EXTRA_THEOREMS == expected
    for name in CERTIFIED:
        assert f"import TensorEngine.Proofs.Solver.{name}\n" in proofs
        assert re.search(rf"theorem Solver\.{name}\.lex_max : ∀ u ∈ Solver\.{name}\.uniqueness,", proofs)
        assert (re.search(rf"theorem Solver\.{name}\.sampled_envelopes_match : ∀ e ∈ Solver\.{name}\.envelopes,",
                          proofs) is not None) == (name in with_envelopes)
        assert re.search(rf"theorem Solver\.{name}\.unique : ∀ u ∈ Solver\.{name}\.uniqueness,", proofs)
        assert (re.search(rf"theorem Solver\.{name}\.searches_sound : ∀ s ∈ Solver\.{name}\.searches,", proofs)
                is not None) == (name in with_searches)
        assert (re.search(rf"theorem Solver\.{name}\.fixed_point_greatest : Solver\.{name}\.fixedPoint\.Sound :=",
                          proofs) is not None) == (name in with_fixed_points)


def test_no_headline_theorem_quantifies_over_an_empty_generated_list():
    """A universal headline must not become true solely because its generated collection is empty."""
    proofs = (FORMAL / "TensorEngine" / "Proofs" / "Solver.lean").read_text(encoding="utf-8")
    for name in CERTIFIED:
        generated = all_modules(name)
        empty = re.findall(r"def (\w+) : List \w+ := \[\]", generated)
        for collection in empty:
            assert not re.search(rf"theorem Solver\.{name}\.[\w]*(?:exact|forall)[\w]*\s*:\s*∀ \w+ ∈ "
                                 rf"Solver\.{name}\.{collection}\b", proofs, re.IGNORECASE)


@pytest.mark.slow
def test_retained_runtime_searches_are_kernel_checked():
    """Runtime searches are retained and rendered with their complete trees, including empty leaves: those of the solves
    the returned rules come from (`_derive_with`), not of the share iteration's earlier derivations."""
    _, derivation, _, _ = certificates("PrenormTanhHalfSgd")
    searches = [certificate for certificate in derivation.certificates
                if isinstance(certificate, sc.SearchCertificate)]
    text = all_modules("PrenormTanhHalfSgd")
    union_text = all_modules("AttentionUnitScoresAdam")
    for _, corpus, _, _ in map(certificates, CERTIFIED):
        retained = [c for c in corpus.certificates if isinstance(c, sc.SearchCertificate)]
        assert len({(repr(c.rows), repr(c.weights)) for c in retained}) == len(retained)
        assert all(c.samples for c in retained if len(c.weights) > 1)   # a joint ray's gradients, checked at its point
    assert all(sc.verify(certificate) == [] for certificate in searches)
    assert "theorem search_checks : searches.all searchCheck = true" in text
    assert "theorem search0_check : searchCheck search0 = true := by decide +kernel" in text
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
        assert search_check(certificate)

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


def _derivation(name):
    return certificates(name)[1]


def _calls(name):
    return certificates(name)[2]


def test_every_advertised_search_collection_is_nondegenerate():
    advertised = {match.group(1) for theorem in solver.EXTRA_THEOREMS
                  if (match := re.fullmatch(r"Solver\.(\w+)\.searches_sound", theorem))}
    actual = {name for name in CERTIFIED
              if any(isinstance(certificate, sc.SearchCertificate) for certificate in _derivation(name).certificates)}
    assert advertised == actual

    def leaves(node):
        return [node.leaf] if node.leaf is not None else [leaf for child in node.children for leaf in leaves(child)]

    for name in advertised:
        searches = [certificate for certificate in _derivation(name).certificates
                    if isinstance(certificate, sc.SearchCertificate)]
        assert searches, name
        assert all(search.objectives for search in searches), name
        assert any(any(len(alternatives) >= 2 for alternatives in search.disjunctions) for search in searches), name
        assert all(sc.verify(search) == [] and search_check(search) for search in searches), name
        # a rejected search is the emptiness case of `SearchSound`: every leaf of its tree is infeasible
        assert all(leaf.infeasible for search in searches if search.result is None for leaf in leaves(search.tree)), name
    assert any(search.result is None for name in advertised for search in _derivation(name).certificates
               if isinstance(search, sc.SearchCertificate))


@pytest.mark.parametrize("name", CERTIFIED)
def test_certificates_verify_exactly(name):
    _, _, calls, certs = certificates(name)
    assert calls and len(calls) == len(certs)
    for cert, union in zip(certs, uniqueness(name)):
        assert sc.verify(cert, union) == [], cert.label


def test_every_pruning_step_has_an_independent_certificate():
    """Every implication has an exact witness and the rendered typed trace replays the complete pruning."""
    for name in CERTIFIED:
        for call in certificates(name)[2]:
            assert call.pruning is not None
            assert call.pruning.after == certificates(name)[1].desiderata
            witnesses = sc.pruning_witnesses(call)
            assert len(witnesses) == sum(len(step.implications) for step in call.pruning.steps
                                         if step.kind != "duplicate")
            for witness in witnesses:
                assumptions = sc._exact_rows(call, {v: i for i, v in enumerate(call.variables)})
                if witness.source is not None:
                    assumptions.append(witness.source)
                combined = {i: value for i, value in combination(assumptions, witness.dual).items() if value}
                assert combined == witness.target[0]
                assert all(value >= 0 for value in witness.dual.values())
                assert sum(value * assumptions[row][1] for row, value in witness.dual.items()) <= witness.target[1]
        generated = umbrella(name)
        assert "def prunings : List (List Row × Certificate × PruningTrace)" in generated
        assert "PruningEquivalent p.1 p.2.2.before p.2.2.after" in generated


def test_pruning_checker_has_adversarial_controls():
    """The axiom-audited typed controls reject each adversarial trace (the claims test builds these theorems)."""
    checker = (sc.CERT_DIR / "Check.lean").read_text(encoding="utf-8")
    expected = {
        "accepts_pruning_trace": "true",
        "rejects_pruning_omitted_step": "false",
        "rejects_pruning_retargeted": "false",
        "rejects_pruning_enlarged_base_prefix": "false",
        "rejects_pruning_wrong_dual": "false",
    }
    for theorem, result in expected.items():
        assert re.search(rf"theorem {theorem}\b[\s\S]*?pruningCheck[\s\S]*?= {result} := by", checker)
        assert f"Solver.Controls.{theorem}" in solver.EXTRA_THEOREMS
    block = checker.split("theorem rejects_pruning_enlarged_base_prefix :", 1)[1].split("\ntheorem ", 1)[0]
    statement = " ".join(block.split())
    assert statement == (
        "selectedRowLp.rows.length = 2 ∧ selectedRowLp.baseRowCount = 2 ∧ pruningBaseRows.length = 1 ∧ "
        "pruningCheck pruningBaseRows selectedRowLp selectedRowTrace = false := by decide +kernel"
    )


@requires_lean
def test_pruning_enlarged_prefix_control_is_kernel_checked(tmp_path):
    build = lake("build", "TensorEngine.Proofs.Solver.Check")
    assert build.returncode == 0, failure(build)
    control = tmp_path / "PruningBoundaryControl.lean"
    control.write_text("""import TensorEngine.Proofs.Solver.Check

open TensorEngine.Solver TensorEngine.Solver.Controls

example : selectedRowLp.rows.length = 2 := by decide
example : selectedRowLp.baseRowCount = 2 := by decide
example : pruningBaseRows.length = 1 := by decide
example : selectedRowLp.rows.take pruningBaseRows.length = pruningBaseRows := by decide
example : pruningCheck pruningBaseRows selectedRowLp selectedRowTrace = false := by decide +kernel
""", encoding="utf-8")
    result = check_lean_file(control)
    assert result.returncode == 0, failure(result)


def test_pruning_renderer_rejects_a_broken_ordered_trace():
    """Omitted, mispositioned, or genuinely retargeted generated rewrites cannot render a certificate: the first pruned
    solve of the certified derivations, and an alternative's rewrite in a two-stage stack (the certified ones prune
    no alternative)."""
    call = next(call for name in CERTIFIED for call in certificates(name)[2] if call.pruning and call.pruning.steps)
    pruning = call.pruning
    assert pruning is not None
    omitted = dataclasses.replace(pruning, steps=pruning.steps[:-1])
    with pytest.raises(ValueError, match="final state"):
        sc._lean_pruning(0, dataclasses.replace(call, pruning=omitted))
    first = pruning.steps[0]
    misplaced = dataclasses.replace(first, position=len(pruning.before))
    with pytest.raises(ValueError, match="current state"):
        sc._lean_pruning(0, dataclasses.replace(call, pruning=dataclasses.replace(
            pruning, steps=(misplaced, *pruning.steps[1:]))))

    from tensor_engine import ADAM, derive_for
    from tests.derivation_grid import GRAPHS
    call = next(call for call in sc.capture(lambda: derive_for(GRAPHS["moe"](), ADAM))
                if call.pruning and any(step.kind == "alternative" for step in call.pruning.steps))
    pruning = call.pruning
    assert pruning is not None
    k, alternative = next((k, step) for k, step in enumerate(pruning.steps) if step.kind == "alternative")
    removed, target = alternative.implications[0]
    assert removed is not None
    different_source = next(value for value in alternative.source.alternatives if value not in (removed, target))
    changed_source = dataclasses.replace(alternative, implications=((different_source, target),))
    with pytest.raises(ValueError, match="witness"):
        sc._lean_pruning(0, dataclasses.replace(call, pruning=dataclasses.replace(
            pruning, steps=pruning.steps[:k] + (changed_source,) + pruning.steps[k + 1:])))
    changed_target = dataclasses.replace(alternative, implications=((removed, removed),))
    with pytest.raises(ValueError, match="target the removed row"):
        sc._lean_pruning(0, dataclasses.replace(call, pruning=dataclasses.replace(
            pruning, steps=pruning.steps[:k] + (changed_target,) + pruning.steps[k + 1:])))


@requires_lean
@pytest.mark.slow
def test_equal_desiderata_render_distinct_positions_and_replay(tmp_path):
    """A value-equal witness is addressed at its other position, and Lean accepts the resulting indexed replay."""
    variable = Var("mu", "x")
    first = witnessed("non_lazy", (Affine.var(variable),), "same")
    second = witnessed("non_lazy", (Affine.var(variable),), "same")
    pruning = solve._pruned([first, second])
    assert first is not second and first == second
    assert pruning.steps[0].target is second
    assert pruning.after == (second,)
    call = sc.LexSolve([], [variable], [variable], "width", {}, {variable: F(0)}, pruning=pruning)
    rendered = sc._lean_pruning(0, call)
    assert "PruningStep.desideratum 0 1 [0]" in rendered

    build = lake("build", "TensorEngine.Proofs.Solver.Pruning")
    assert build.returncode == 0, failure(build)
    control = tmp_path / "EqualDesiderataPruning.lean"
    control.write_text("""import TensorEngine.Proofs.Solver.Pruning

namespace TensorEngine.Solver

def lp0 : Certificate where
  names := ["mu[x]"]
  rows := []
  baseRowCount := 0
  pins := []
  point := [0]
  steps := []

""" + rendered + "\nend TensorEngine.Solver\n", encoding="utf-8")
    result = check_lean_file(control)
    assert result.returncode == 0, failure(result)


@pytest.mark.parametrize("name", CERTIFIED)
def test_certified_optima_are_the_engines(name):
    """Each solve certifies exactly its maximised and pinned variables, at the values of a fresh engine solve and of the
    returned rules."""
    _, d, calls, certs = certificates(name)
    for call, cert in zip(calls, certs):
        values = sc.certified_values(call, cert)
        engine_solution = solve._solve_axis(
            call.rows, call.variables, call.order, call.axis, call.pinned, call.requested)
        assert set(values) == set(call.order) | set(call.pinned)
        assert values == {v: engine_solution[v] for v in values}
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
    derivation = certificates("AdapterPinnedAdam")[1]
    actual = {parameter: (derivation.params[parameter].sigma, derivation.params[parameter].mu)
              for parameter in expected if parameter != "res"}
    assert derivation.factors["res"] == expected["res"]
    assert actual == {parameter: rule for parameter, rule in expected.items() if parameter != "res"}


def test_envelope_rules_reproduce_the_certified_solves():
    """MlpPositionsAdam is the coupled case (Adam's coherence law min(n^-1/2, sqrt(P)/n) for mu[W_h], mu[W_out]):
    its exact regional envelopes match every retained axis solve (also checked by Lean's `envelopes_check`)."""
    _, d, calls, certs = certificates("MlpPositionsAdam")
    assert isinstance(d.params["W_h"].mu, Envelope)
    envelopes = sc.envelope_rules(d, calls)
    assert {str(e.var) for e in envelopes} == {"mu[W_h]", "mu[W_out]"}
    for env in envelopes:
        assert len(env.samples) == len(calls)       # every solve, single axes and rays
        assert sc.verify_envelope(env, certs) == []
    with_envelopes = {name: {str(e.var) for e in sc.envelope_rules(_derivation(name), _calls(name))}
                      for name in CERTIFIED}
    assert with_envelopes == {name: {"mu[W_h]", "mu[W_out]"} if name == "MlpPositionsAdam" else set()
                              for name in CERTIFIED}


@pytest.mark.parametrize("name", CERTIFIED)
def test_perturbed_certificates_are_rejected(name):
    """Negative control (also in Lean: `rejects_raised` / `rejects_lowered`, once for all certificates, in the
    `Controls` namespace of `Proofs/Solver/Check.lean`)."""
    for cert in certificates(name)[3]:
        for delta in (sc.NEGATIVE_DELTA, -sc.NEGATIVE_DELTA):
            assert sc.verify_certificate(sc.perturbed(cert, delta), piece=True), (cert.label, delta)


def _one_variable_lp(coef: int, const: int):
    """max mu[x] s.t. coef * mu[x] - const <= 0 (as a row of `solve.build`, over the width axis)."""
    x = Var("mu", "x")
    rows = [(Affine(Mono.of(width=-const), ((x, F(coef)),)), "test row")]
    solution = solve._solve_axis(rows, [x], [x], "width", {})
    return sc.LexSolve(rows, [x], [x], "width", {}, solution), x


def test_a_rounding_error_is_caught():
    """max x s.t. 1001 x <= 1: the engine returns the exact optimum 1/1001 and certifies it; the rationalised float
    1/1000 (denominator <= 1000) is infeasible and the certifier refuses it."""
    call, x = _one_variable_lp(1001, 1)
    assert call.solution[x] == F(1, 1001)
    assert sc.verify(sc.certify(call, "lp0")) == []
    with pytest.raises(ValueError, match="infeasible"):
        sc.certify(dataclasses.replace(call, solution={x: F(1, 1000)}), "lp0")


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

    monkeypatch.setattr(solve, "_solve_axis_unlogged",
                        lambda rows, variables, order, axis, pinned, desiderata=(): {x: F(0)})

    def fake_solve(*args, couplings=False, **kwargs):     # the logged solve's body (`solve._solve`)
        solve._solve_axis([], [x], [x], "width", {})
        pruning = solve.Pruning((item,), (item,), ())
        return SimpleNamespace(desiderata=(item,), pruning=pruning, graph=SimpleNamespace(loss_inputs=()), reads=())

    monkeypatch.setattr(solve, "_solve_rows", fake_solve)
    with pytest.raises(ValueError, match=r"variables absent.*mu\[absent\]"):
        sc.capture(lambda: solve._solve(*(None,) * 8, couplings=True))


def test_capture_reads_the_solve_that_returned_the_derivation(monkeypatch):
    """Of two coupled solves and an axis solve made after both returned, the captured calls are those made while the
    one whose derivation the run returns was running, whichever came last."""
    x, y = Var("mu", "x"), Var("mu", "y")
    solved = iter([x, y])
    monkeypatch.setattr(solve, "_solve_axis_unlogged",
                        lambda rows, variables, order, axis, pinned, desiderata=(): dict.fromkeys(variables, F(0)))

    def fake_solve(*args, limits):
        variable = next(solved)
        solve._solve_axis([], [variable], [variable], "width", {})
        return SimpleNamespace(desiderata=(), pruning=solve.Pruning((), (), ()), graph=SimpleNamespace(loss_inputs=()),
                               reads=())

    def run():
        first = solve._solve(*(None,) * 8, couplings=True)
        solve._solve(*(None,) * 8, couplings=True)
        solve._solve_axis([], [x, y], [x], "width", {})
        return first

    monkeypatch.setattr(solve, "_solve_rows", fake_solve)
    (call,) = sc.capture(run)
    assert call.variables == [x]


def test_returned_capture_keeps_the_last_matching_solve_in_order():
    """A repeated axis moves to its final position. A rejected ray must not hide an earlier matching solve."""
    ray = {"width": F(1), "depth": F(1)}

    def run():
        d = derive(mlp(2))
        calls = solve._solve_log.get().of(d).calls
        width = calls[-1]
        v = next(v for v in width.order if v.kind == "mu")
        bad = width._replace(axis=ray, solution={**width.solution, v: width.solution[v] + 1})
        boundary = width._replace(axis={**ray, "depth": F(0)})
        calls.extend([width._replace(axis=ray), width._replace(axis={**ray, "third": F(0)}), width,
                      bad, bad._replace(axis={**ray, "depth": F(2)}), boundary])
        return d

    matched, repeated = sc.capture(run, returned_only=True)
    assert matched.axis == ray and repeated.axis == "width"
    assert matched.solution == repeated.solution


def test_a_logged_solve_is_found_from_the_engine_s_copies_and_never_from_a_missing_pruning_trace():
    """`SolveLog.of` finds the solve that returned a derivation from the engine's copies of it (`solve._own_copy`,
    `dataclasses.replace`), which share its pruning trace; a derivation without one is refused, not matched."""
    with solve.solve_log() as log:
        d = derive(mlp(2))
    made = log.of(d)
    assert made is not None and made.derivation.pruning is d.pruning
    assert log.of(solve._own_copy(d)) is made and log.of(dataclasses.replace(d, stated=())) is made
    with pytest.raises(ValueError, match="no pruning trace, so no logged solve is identified as its own"):
        log.of(dataclasses.replace(d, pruning=None))


def test_maxima_alone_refuses_to_run_inside_a_logged_solve():
    """Its axis solves would be logged as the running solve's (`solve.maxima_alone`)."""
    with solve.solve_log() as log:
        log.running = solve.LoggedSolve()
        with pytest.raises(solve.EngineBug, match="maxima_alone ran inside a logged coupled solve"):
            solve.maxima_alone(None, None, None, None, set())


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


def _fixed_point(name):
    """(certificate, formal system, final build) of one certified derivation's previous-solve fixed point, or None."""
    _, _, calls, _ = certificates(name)
    if calls[0].fixed_point is None:
        return None
    return (sc.fixed_point(*calls[0].fixed_point), *calls[0].fixed_point)


def _frow(cert, expr):
    """``expr <= 0`` as `sc.FRow` over the certificate's indices (translated independently of `sc.fixed_point`)."""
    index = {name: i for i, name in enumerate(cert.names)}
    form = {index[f"{v.kind}[{v.owner}]"]: F(c) for v, c in expr.coeffs}
    if not isinstance(expr.const, Mono):
        return sc.FRow(form, {}, {}, {cert.kappa.index(str(expr.const)): F(1)})
    powers = {a: expr.const.get(a) for a in expr.const.axes}
    return sc.FRow(form, {cert.axes.index(a): e for a, e in powers.items() if a in cert.axes},
                   {cert.reads.index(a): e for a, e in powers.items() if a in cert.reads}, {})


def _assert_formal_at_zero(system, built, call):
    """The call's returned point is the formal system's lexicographic maximum at t = 0 (each touched minimum at its
    first piece, the least there): the system is not vacuous."""
    rows, splits = frozen_reads._at_one(system.build, system.axes, system.touched, frozen_reads.splits(system.build))
    variables = sorted({v for e in (*rows, *(a for d in splits for a in d)) for v, _ in e.coeffs}
                       | set(call.solution), key=str)
    desiderata = tuple(solve.Desideratum("formal", tuple(d), "formal") for d in splits)
    point = solve._enforce([*call.rows, *((e, "formal") for e in rows)], variables, call.order, call.axis, call.pinned, desiderata)
    assert all(point[v] == x for v, x in call.solution.items())     # the formal set is inside the call's: equal iff it holds x


@pytest.mark.parametrize("name", CERTIFIED)
def test_fixed_point_certificates_are_greatests(name):
    """Where `frozen_reads.greatest` certified the final solve's frozen reads (the derivation then states no fixed
    point; uncertified frozen reads are stated), the emitted data is its formal build and final build, the checker
    Lean runs accepts it, the data is the certified LP's rows and splits, the lowered minimums are no solve's
    variables, and the returned point is in the formal system at t = 0."""
    _, derivation, calls, _ = certificates(name)
    found = _fixed_point(name)
    assert (found is not None) == (name in solver._WITH_FIXED_POINTS)
    stated = any(s.name == "previous-solve fixed point" for s in derivation.stated)
    assert not (stated and found is not None), name
    if found is None:
        return
    cert, system, built = found
    assert frozen_reads.holds(system, built) and sc.fixed_point_problems(cert) == []
    owner = {piece for pieces in system.touched.values() for piece in pieces}
    own = {frozenset(-p for p in pieces) for pieces in system.touched.values()}
    assert cert.rows == [_frow(cert, e) for e, _ in system.build.rows if e not in owner]
    assert [cert.names[m] for m in cert.vars] == [sc._name(m) for m in system.touched]
    assert [q for _, pieces, _ in cert.minima for q in pieces] == [
        _frow(cert, p) for pieces in system.touched.values() for p in pieces]
    formal_splits = frozen_reads.splits(system.build)
    assert cert.splits == [[_frow(cert, a) for a in d.alternatives] for d in formal_splits
                           if frozenset(d.alternatives) not in own]
    assert len(cert.splits) + len(cert.minima) == len(formal_splits)
    assert [r for r, _ in cert.solved_rows] == [_frow(cert, e) for e, _ in built.rows]
    assert cert.solved_splits == [[_frow(cert, a) for a in d.alternatives] for d in frozen_reads.splits(built)]
    assert any(q.reads for _, pieces, _ in cert.minima for q in pieces)     # the reads move something
    lowered = {cert.names[m] for m in cert.vars}
    assert not lowered & {sc._name(v) for call in calls for v in call.variables}
    solved = Counter(map(repr, (r for r, _ in cert.solved_rows)))
    solved_splits = Counter(frozenset(map(repr, d)) for d in cert.solved_splits)
    for call in calls:      # the Lean data is the certified LP: its rows, and splits among its desiderata
        assert Counter(repr(_frow(cert, e)) for e, _ in call.rows) == solved
        assert not solved_splits - Counter(frozenset(repr(_frow(cert, a)) for a in d.alternatives)
                                           for d in call.desiderata)
        _assert_formal_at_zero(system, built, call)
    assert "theorem fixed_point_check : fixedPointCheck fixedPoint = true := by decide +kernel" in lean_modules(name)[
        f"{name}/FixedPoint.lean"]


@pytest.mark.parametrize("name", ["AttentionScaledAdam", "AttentionUnitScoresAdam"])
def test_a_flipped_read_sign_is_rejected(name):
    """Negative controls: a piece that shrinks as its read falls fails `greatest`'s sign table and the checker Lean runs
    (Lean: `fixed_point_rejects_flipped`); so does a solved row pointed at the wrong formal row."""
    cert, system, _ = _fixed_point(name)
    formal, axes = system.build, system.axes
    m, pieces = next((m, pieces) for m, pieces in system.touched.items()
                     if any(frozen_reads._moves(p, axes) for p in pieces))
    p = next(p for p in pieces if frozen_reads._moves(p, axes))
    flipped = p - Mono.of(**{a: 2 * p.const.get(a) for a in axes if a in p.const.axes})
    assert frozen_reads._moves(flipped, axes) == [-e for e in frozen_reads._moves(p, axes)]
    touched = {**system.touched, m: tuple(flipped if q == p else q for q in pieces)}
    rows = [(flipped if e == p else e, why) for e, why in formal.rows]
    splits = [replace(d, alternatives=tuple(-flipped if a == -p else a for a in d.alternatives))
              for d in frozen_reads.splits(formal)]
    assert frozen_reads._monotone(formal.rows, frozen_reads.splits(formal), axes, system.touched)
    assert not frozen_reads._monotone(rows, splits, axes, touched)
    k = next(k for k, (v, _, _) in enumerate(cert.minima) if cert.names[v] == sc._name(m))
    v, qs, s = cert.minima[k]
    bad = (v, [dataclasses.replace(q, reads={i: -e for i, e in q.reads.items()}) for q in qs], s)
    assert any("shrinks" in problem for problem in sc.fixed_point_problems(
        dataclasses.replace(cert, minima=cert.minima[:k] + [bad] + cert.minima[k + 1:])))
    r, index = next((r, i) for r, i in cert.solved_rows if i is not None)
    wrong = [(s, i + 1) if (s, i) == (r, index) else (s, i) for s, i in cert.solved_rows]
    assert sc.fixed_point_problems(dataclasses.replace(cert, solved_rows=wrong))
