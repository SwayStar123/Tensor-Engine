"""Every derivation checks the exact certificate of the LP result it returns."""
import copy
import json
from fractions import Fraction

import pytest

from tensor_engine import ADAM, Mono, derive, derive_for, format_table, parameterize
from tensor_engine.assumptions import Checked, Verdict
from tensor_engine.errors import DerivationError, ScaleTooComplex
from tensor_engine.lp import Certificate, rational_point, verify
from tensor_engine.parameterization import PRODUCT_COEFFICIENTS
from tensor_engine.rules_data import export_rules, load_rules
import tensor_engine.solve as solver

from tensor_engine.model_zoo.models import mlp, mlp_with_positions


def test_derivation_exposes_exact_certificates():
    derivation = derive(mlp(depth=1))

    assert derivation.certificates
    assert all(verify(certificate) == [] for certificate in derivation.certificates)
    assert all(isinstance(value, Fraction)
               for certificate in derivation.certificates for value in certificate.point)
    assert derivation.certification[0].startswith("solves=")


def test_corrupted_solver_exponent_is_rejected(monkeypatch):
    original = solver._lexicographic_max

    def corrupted(*args, **kwargs):
        solution = original(*args, **kwargs)
        target = next(variable for variable in args[2] if variable in solution and variable not in args[4])
        solution[target] += Fraction(1, 4)
        return solution

    monkeypatch.setattr(solver, "_lexicographic_max", corrupted)
    with pytest.raises(DerivationError, match="solver result differs from certified primal"):
        derive(mlp(depth=1))


def test_deleted_solver_objectives_are_rejected(monkeypatch):
    control = derive(mlp(depth=1))
    assert control.params["W_out"].mu.get("width") == -1
    assert control.certificates and all(verify(certificate) == [] for certificate in control.certificates)
    original = solver._lexicographic_max

    def deleted(*args, **kwargs):
        solution = original(*args, **kwargs)
        return {variable: value for variable, value in solution.items() if variable.kind != "mu"}

    monkeypatch.setattr(solver, "_lexicographic_max", deleted)
    with pytest.raises(DerivationError, match="solver result missing requested coordinate"):
        derive(mlp(depth=1))


@pytest.mark.parametrize("corruption", ["primal", "dual_sign", "dual_coefficient", "stage", "coverage",
                                         "request"])
def test_certificate_corruption_before_verification_is_rejected(monkeypatch, corruption):
    original = solver.verify_certificate

    def corrupt(certificate, **request):
        target, dual = certificate.steps[0]
        if corruption == "primal":
            certificate.point[target] += 1
        elif corruption == "dual_sign":
            row = next(iter(dual))
            dual[row] = -dual[row]
        elif corruption == "dual_coefficient":
            row = next(iter(dual))
            dual[row] += 1
        elif corruption == "stage":
            certificate.steps[0] = ((target + 1) % len(certificate.names), dual)
        elif corruption == "coverage":
            certificate.steps.clear()
        else:
            certificate.steps.clear()
            certificate.objectives.clear()
        return original(certificate, **request)

    monkeypatch.setattr(solver, "verify_certificate", corrupt)
    with pytest.raises(DerivationError, match="invalid solve certificate"):
        derive(mlp(depth=1))


def test_corrupted_returned_envelope_is_rejected(monkeypatch):
    original = solver._couplings

    def corrupt(*args, **kwargs):
        envelopes, sampled, unchecked, floated, face_readings = original(*args, **kwargs)
        key = next(iter(envelopes))
        envelopes[key] = envelopes[key] + Mono.of(width=1)
        return envelopes, sampled, unchecked, floated, face_readings

    monkeypatch.setattr(solver, "_couplings", corrupt)
    with pytest.raises(DerivationError, match=r"sampled rule mu\[W_\w+\]: rendered"):
        derive_for(mlp_with_positions(), ADAM)


def test_corrupted_returned_gradient_is_rejected(monkeypatch):
    """The gradients are evaluated at the returned rules; one moved by a width factor no longer matches the gradient
    the certified ray solves record."""
    original = solver._at_returned_rules

    def corrupt(graph, d, refuse=False):
        d = original(graph, d, refuse)
        d.params["W_in"].grad = d.params["W_in"].grad + Mono.of(width=1)
        return d

    monkeypatch.setattr(solver, "_at_returned_rules", corrupt)
    with pytest.raises(DerivationError, match=r"returned gradient grad\[W_in\]"):
        derive_for(mlp_with_positions(), ADAM)


def test_returned_rule_evaluation_outgrowing_the_scale_cap_keeps_the_product(monkeypatch):
    """The cap is the engine's limit, not the rules': the coupled rules' evaluation fails as an unsettled one does, and
    the per-axis product is kept with the cap as its reason."""
    original = solver._evaluated

    def too_complex(graph, scales, assumptions, factors, unsettled=False):
        if any(getattr(scale.mu, "kind", None) for scale in scales.values() if scale.mu is not None):
            raise ScaleTooComplex("probe limit")
        return original(graph, scales, assumptions, factors, unsettled)

    monkeypatch.setattr(solver, "_evaluated", too_complex)
    d = derive_for(mlp_with_positions(), ADAM)
    assert not d.coupled
    assert [(note.kind, note.owners, note.reason.split(";")[0]) for note in d.joint_optimality_unchecked] == [
        (Checked.KEPT, (name,), f"mu[{name}]: coupled-rule evaluation failed (outgrew the scale cap (probe limit))")
        for name in ("W_h", "W_out")]
    # the qualification reaches every rendering of the kept coefficients (codegen: tests/test_codegen.py)
    rules = parameterize(d, ADAM)
    assert {name: [s.name for s in r.qualified_by] for name, r in rules.items() if r.qualified_by} == {
        "W_h": ["per-axis product kept"], "W_out": ["per-axis product kept"]}
    assert all("outgrew the scale cap" in r.qualified_by[0].statement for r in rules.values() if r.qualified_by)
    assert [line.split()[0] for line in format_table(rules).splitlines()[2:]] == ["W_in", "W_h*", "W_out*", "*"]
    data = json.loads(json.dumps(export_rules(d, rules, optimizer=ADAM, base_sizes={"width": 32, "positions": 16})))
    # only the coefficients computed from sigma / mu / alpha are qualified; the 1 - beta clocks stay exponents
    kept = ["per-axis product kept"]
    statuses = {name: {c: entry["status"] for c, entry in p["entries"].items() if entry["status"] != "not_applicable"}
                for name, p in data["parameters"].items()}
    assert set(statuses["W_in"].values()) == {"exponent"}
    for name in ("W_h", "W_out"):
        valued = [c for c in PRODUCT_COEFFICIENTS if getattr(rules[name], c) is not None]
        assert {"lr", "multiplier"} <= set(valued)
        assert statuses[name] == {**{c: "qualified" for c in valued},
                                  "one_minus_beta1": "exponent", "one_minus_beta2": "exponent"}
        assert all(data["parameters"][name]["entries"][c]["premises"] == kept for c in valued)
    assert load_rules(data).rules == rules

    def refused(coefficient, change, message):
        corrupt = copy.deepcopy(data)
        change(corrupt["parameters"]["W_h"]["entries"][coefficient])
        with pytest.raises(ValueError, match=message):
            load_rules(corrupt)

    # the qualification cannot be dropped, given to a clock, lost or changed
    refused("lr", lambda entry: entry.update(status="exponent"), r"W_h\.lr: invalid status 'exponent'")
    refused("one_minus_beta1", lambda entry: entry.update(status="qualified", premises=kept),
            r"W_h\.one_minus_beta1: invalid status 'qualified'")
    refused("lr", lambda entry: entry.pop("premises"), r"W_h\.lr: missing premises")
    refused("lr", lambda entry: entry.update(premises=["crossed-fan inits held"]),
            r"W_h\.lr: premises \['crossed-fan inits held'\] are not its parameter's \['per-axis product kept'\]")


def test_corrupted_gradient_evaluation_and_sample_are_rejected(monkeypatch):
    original = solver._verify_gradients

    def corrupt(derivation, certificates):
        sampled = [c for c in certificates if c.samples and solver._reproduces(derivation, c)]
        for certificate in sampled[:1]:          # the coupled pass's solves (the passes before it record none)
            label = next(iter(certificate.samples))
            certificate.samples[label] += 1
            certificate.sample_inputs[label][0] += 1
        return original(derivation, certificates)

    monkeypatch.setattr(solver, "_verify_gradients", corrupt)
    with pytest.raises(DerivationError, match="gradient evaluation"):
        derive_for(mlp_with_positions(), ADAM)


def test_infeasibility_certificate_cannot_substitute_its_own_pin():
    certificate = Certificate("pin", ["x"], ["x <= 0"], [({0: Fraction(1)}, Fraction(0))],
                              [0], [Fraction(1)], [], pin_values={0: Fraction(1)},
                              infeasible={0: Fraction(1)})
    assert verify(certificate, rows=certificate.rows, objectives=[], pins={0: Fraction(0)}) == [
        "certificate pin values differ from the solve request",
        "infeasibility witness does not prove a contradiction",
    ]


def test_standalone_certificate_cannot_invent_a_pin_to_bypass_optimality():
    certificate = Certificate("pin", ["x"], ["x <= 1"], [({0: Fraction(1)}, Fraction(1))],
                              [0], [Fraction(0)], [(0, {})], objectives=[0])
    assert verify(certificate) == ["certificate pins differ from the solve request"]


def test_rational_point_reconstructs_fixed_and_free_coordinates():
    rows = [({1: Fraction(1)}, Fraction(1, 1001))]
    assert rational_point(rows, {0: Fraction(7)}, [7.0, 0.001]) == [Fraction(7), Fraction(0)]


@pytest.mark.parametrize("corruption", [None, "sample", "inputs", "evaluation"])
def test_search_gradient_samples_use_the_certified_result(corruption):
    """A search over stability case splits certifies a returned sampled rule and the gradient at it as a solve does."""
    from types import SimpleNamespace
    from tensor_engine.exponents import Affine, Var
    from tensor_engine.desiderata import Desideratum

    variable = Var("mu", "weight")
    rows = [(Affine(Mono.of(width=-1), ((variable, Fraction(1)),)), "upper")]
    either = Desideratum("stability", (Affine.var(variable) - Mono.of(width=1),
                                       Affine.var(variable) - Mono.of(width=2)), "bounded")
    evaluator = lambda label, point: point[0]
    token = solver._gradient_evaluators.set({})
    try:
        certificate = solver._certify_branches(rows, [variable], [variable], "width", {},
                                               (either,), {variable: Fraction(1)}, (("grad[weight]",), evaluator))
        rule = SimpleNamespace(mu=Mono.of(width=1), grad=Mono.of(width=1))
        derivation = SimpleNamespace(params={"weight": rule}, factors={}, coupled={"mu[weight]": Verdict(Checked.SAMPLED, ("weight",), "certified point")})
        assert verify(certificate) == [] and certificate.samples == {"grad[weight]": Fraction(1)}
        if corruption == "sample":
            certificate.samples["grad[weight]"] += 1
        elif corruption == "inputs":
            certificate.sample_inputs["grad[weight]"][0] += 1
        elif corruption == "evaluation":
            solver._gradient_evaluators.get()[id(certificate)] = certificate, lambda label, point: point[0] + 1
        solver._verify_sampled_rules(derivation, (certificate,))
        if corruption is None:
            solver._verify_gradients(derivation, (certificate,))
        else:
            with pytest.raises(DerivationError, match="gradient evaluation"):
                solver._verify_gradients(derivation, (certificate,))
    finally:
        solver._gradient_evaluators.reset(token)


def test_each_sampled_rule_certificate_must_reproduce_all_returned_rules():
    """Separate rays supporting two sampled variables cannot be combined into nonexistent joint coverage."""
    from types import SimpleNamespace

    rule_a = SimpleNamespace(mu=Mono.of(width=1), grad=Mono())
    rule_b = SimpleNamespace(mu=Mono.of(depth=1), grad=Mono())
    derivation = SimpleNamespace(params={"a": rule_a, "b": rule_b}, factors={},
                                 coupled={f"mu[{name}]": Verdict(Checked.SAMPLED, (name,), "certified point") for name in ("a", "b")})

    def certificate(label, weights, point, order):
        return SimpleNamespace(label=label, names=["mu[a]", "mu[b]"], weights=weights, point=point,
                               order=order, samples={"grad[a]": Fraction(0)},
                               sample_inputs={"grad[a]": {0: point[0], 1: point[1]}})

    first = certificate("first", {"width": Fraction(1)}, [Fraction(1), Fraction(1)], [0])
    second = certificate("second", {"depth": Fraction(1)}, [Fraction(1), Fraction(1)], [1])
    unrelated = certificate("unrelated", {"width": Fraction(0)}, [Fraction(0), Fraction(0)], [])
    token = solver._gradient_evaluators.set({id(c): (c, lambda label, point: Fraction(0))
                                             for c in (first, second, unrelated)})
    try:
        solver._verify_sampled_rules(derivation, (first, second, unrelated))
        with pytest.raises(DerivationError, match="does not reproduce the full returned rule vector"):
            solver._verify_gradients(derivation, (first, second, unrelated))
    finally:
        solver._gradient_evaluators.reset(token)
