"""The formalization map's generator (`tools/formalization_map.py`, `docs/formalization_map.md`): the parts that need
no Lean run. The roots cover every claim, a line counts for the best bridge of the roots that use it, and every Lean
file of the project is attributed to an area."""
from tensor_engine.claims import AREAS
from tests.lean_runner import failure, lake
from tools import formalization_map as fm
from tools.solver_certificates import CERTIFIED
import pytest


def _flagged_assumption_names():
    """Collect flags independently of the generator's disposition table."""
    import importlib
    import pkgutil
    import tensor_engine
    from tensor_engine.assumptions import Stated

    names = set()
    for info in pkgutil.walk_packages(tensor_engine.__path__, "tensor_engine."):
        if info.name.startswith("tensor_engine.claims"):
            continue
        module = importlib.import_module(info.name)
        for value in vars(module).values():
            if isinstance(value, Stated):
                names.add(value.name)
            if isinstance(value, type) and value.__module__ == info.name:
                declared = vars(value).get("assumes", ())
                if isinstance(declared, (tuple, list)):
                    names.update(item.name for item in declared if isinstance(item, Stated))
    return names


def test_roots_cover_every_claim_theorem_and_the_differential_modules():
    roots = fm.roots()
    names = {r for r, _, _ in roots}
    for module in AREAS.values():
        for claim in module.CLAIMS:
            assert all(f"TensorEngine.{t}" in names for t in claim.theorems()), claim.name
    assert {f"module:{m}" for m in fm.DIFFERENTIAL_MODULES} <= names
    assert {c for _, c, _ in roots} <= set(fm.ORDER)


def test_certificate_bridge_requires_an_asserted_certificate_engine_comparison():
    generators = (("tools.generators", "make"),)
    positive = """
from tools.generators import make
from tensor_engine import derive
def compare(certificate, actual):
    assert certificate == actual
def test_bridge():
    certificate = make("One")
    actual = derive()
    compare(certificate, actual)
"""
    assert fm._certificate_comparisons(positive, generators) == {"One"}

    no_comparison = positive.replace("assert certificate == actual", "certificate\n    actual")
    no_certificate = positive.replace("    compare(certificate, actual)\n", "    compare(0, actual)\n")
    no_engine = positive.replace("    compare(certificate, actual)\n", "    compare(certificate, 0)\n")
    assert fm._certificate_comparisons(no_comparison, generators) == set()
    assert fm._certificate_comparisons(no_certificate, generators) == set()
    assert fm._certificate_comparisons(no_engine, generators) == set()


def test_certificate_bridge_rejects_comparisons_that_are_not_certificate_against_engine():
    generators = (("tools.generators", "make"),)
    header = """
from tools.generators import make
from tensor_engine import derive
from tensor_engine.parameterize import parameterize
from tensor_engine.exponents import Mono
def test_probe():
    c = make("One")
"""
    positive = header + "    assert c == derive()"
    assert fm._certificate_comparisons(positive, generators) == {"One"}
    for probe in ("assert parameterize(c) == parameterize(c)",     # no operand is certificate data
                  "assert c == Mono()",                           # constructing an object is not an engine result
                  "assert c is not derive()",                     # not an equality
                  "assert c != derive()",
                  "assert c == c"):                               # no engine side
        assert fm._certificate_comparisons(header + "    " + probe, generators) == set(), probe


def test_certificate_bridge_rejects_file_checks_self_checks_and_split_tests():
    generators = (("tools.generators", "make"),)
    source = """
from tools.generators import make
from tensor_engine import derive
from tensor_engine.claims import solver_certificates as sc
def test_certificate_activity():
    certificate = make("One")
    path = sc.CERT_DIR / "One.lean"
    assert sc.CERT_DIR.exists()
    assert path.read_text() == sc.render_lean_file(certificate)
    assert sc.verify(certificate) == []
def test_unrelated_engine_assertion():
    assert derive() == 1
"""
    assert fm._certificate_comparisons(source, generators) == set()


def test_certificate_bridge_attributes_only_the_compared_generator_key():
    source = """
from tools.generators import make
from tensor_engine import derive
def test_bridge():
    first = make("One")
    second = make("Two")
    assert first == derive()
    assert second
"""
    assert fm._certificate_comparisons(source, (("tools.generators", "make"),)) == {"One"}


def test_certificate_bridge_expands_imported_parametrization_data():
    source = """
import pytest
from tools.solver_certificates import CERTIFIED, certificates
from tensor_engine import solve
@pytest.mark.parametrize("name", CERTIFIED)
def test_bridge(name):
    certificate = certificates(name)
    assert certificate == solve._solve_axis()
"""
    assert fm._certificate_comparisons(
        source, (("tools.solver_certificates", "certificates"),)) == set(CERTIFIED)


def test_claims_read_by_rules_are_rule_bridged():
    readers = fm.claim_readers()
    from tensor_engine.claims import GRADIENT_NOISE_SCALE, LINEAR_INIT_FORWARD, MOMENTUM_WALK_VARIANCE
    assert fm.claim_category(LINEAR_INIT_FORWARD, "Linear", readers[LINEAR_INIT_FORWARD.name]) == "rule"
    assert fm.claim_category(GRADIENT_NOISE_SCALE, "Schedules", readers[GRADIENT_NOISE_SCALE.name]) == "research"
    # torch_optim computes this closed form itself: the claim only cites it
    assert fm.claim_category(MOMENTUM_WALK_VARIANCE, "Schedules", readers.get(MOMENTUM_WALK_VARIANCE.name, set())) \
        == "cited"


def test_a_line_counts_for_the_best_bridge_that_uses_it():
    deps = [("M", 1, 3, ["research", "rule"]), ("M", 3, 4, ["TP"]),
            ("M", 5, 6, ["research", "certificate"]), ("M", 10, 10, [])]
    lines = fm.line_categories(deps)["M"]
    assert [lines[i] for i in (1, 2, 3, 4, 5, 6, 10)] == [
        "rule", "rule", "rule", "TP", "certificate", "certificate", "unreached"]


def test_every_lean_file_has_an_area():
    areas = fm.file_areas()
    unattributed = [m for m, a in areas.items() if a == "-" and m.startswith("TensorEngine.Proofs.")]
    known = {"TensorEngine.Proofs.AttentionLimit.NetFloat", "TensorEngine.Proofs.AttentionLimit.NetGenEq"}
    assert set(unattributed) <= known, unattributed
    assert areas["TensorEngine.Proofs.SchedulesNoise"] == "Schedules"
    assert areas["TensorEngine.Rules.Model"] == "RuleModel" and areas["TensorEngine.Ops.Norm"] == "Ops"


def test_every_claim_appears_in_generated_claim_list():
    doc = fm.DOC.read_text(encoding="utf-8").split("### Claims by bridge", 1)[1]
    for area, module in AREAS.items():
        for claim in module.CLAIMS:
            assert f"`{area}.{claim.name}`" in doc


def test_a_claim_whose_theorem_statement_is_about_the_rule_model_is_rule_model_bridged():
    from tensor_engine.claims import MOMENTUM_WALK_VARIANCE
    claim = MOMENTUM_WALK_VARIANCE
    assert fm.claim_bridge(claim, "Schedules", set(), set()) == "cited"
    about_model = {f"TensorEngine.{t}" for t in claim.theorems()[:1]}
    assert fm.claim_bridge(claim, "Schedules", set(), about_model) == "rule model"
    # evidence never downgrades a better bridge
    from tensor_engine.claims import LINEAR_INIT_FORWARD
    readers = fm.claim_readers()[LINEAR_INIT_FORWARD.name]
    all_roots = {f"TensorEngine.{t}" for t in LINEAR_INIT_FORWARD.theorems()}
    assert fm.claim_bridge(LINEAR_INIT_FORWARD, "Linear", readers, all_roots) == "rule"


def test_model_roots_are_read_from_the_dump():
    import tempfile
    from pathlib import Path
    dump = Path(tempfile.gettempdir()) / "te_test_model_roots_dump.txt"
    dump.write_text("TensorEngine.Rules.Model 1 5 rule_model\nmodel-root TensorEngine.Proofs.A.t\n", encoding="utf-8")
    assert fm.read_model_roots(dump) == {"TensorEngine.Proofs.A.t"}
    assert fm.read_deps(dump) == [("TensorEngine.Rules.Model", 1, 5, ["rule model"])]
    dump.unlink()


def test_every_intentionally_unconnected_flag_has_a_reason():
    text = "\n".join(fm.flags(fm.claim_readers()))
    assert "primitive `stop_gradient`" in text and fm.INTENTIONAL_RULE_GAPS["stop_gradient"] in text
    assert "primitive `stream`" in text and fm.INTENTIONAL_RULE_GAPS["stream"] in text
    for area, reason in fm.RESEARCH_AREA_REASONS.items():
        if f"- **{area}**" in text:
            assert reason in text
    flagged = _flagged_assumption_names()
    assert set(fm.ASSUMPTION_DISPOSITIONS) == flagged
    for name in flagged:
        assert f"- {name} — {fm.ASSUMPTION_DISPOSITIONS[name]}:" in text


@pytest.mark.lean
def test_lean_model_classifier_rejects_types_and_claims_but_follows_predicates(tmp_path):
    import os
    import subprocess

    roots = tmp_path / "roots.txt"
    dump = tmp_path / "deps.txt"
    roots.write_text("\n".join([
        "probe TensorEngine.Rules.classifier_ruleM_data_only",
        "probe TensorEngine.Rules.classifier_claim_data_only",
        "probe TensorEngine.Rules.classifier_claim_constant_only",
        "probe TensorEngine.Rules.run_bind_ok'",
        "probe TensorEngine.Rules.backward_linear_sound",
        "probe TensorEngine.Rules.classifier_effectiveCount_via_predicate",
    ]) + "\n", encoding="utf-8")
    env = os.environ | {
        "TE_ROOTS": str(roots),
        "TE_OUT": str(dump),
        "TE_MODEL_ENTRY": fm.MODEL_ENTRY,
        "TE_MODEL_GROUP": fm.MODEL_BRIDGE,
    }
    build = lake("build", "TensorEngine")
    assert build.returncode == 0, failure(build)
    subprocess.run(["lake", "env", "lean", str(fm.ROOT / "tools/lean_decl_deps.lean")],
                   cwd=fm.FORMAL, env=env, check=True, capture_output=True, text=True)
    found = fm.read_model_roots(dump)
    requested = fm.read_requested_roots(dump)
    assert requested == {
        "TensorEngine.Rules.classifier_ruleM_data_only",
        "TensorEngine.Rules.classifier_claim_data_only",
        "TensorEngine.Rules.classifier_claim_constant_only",
        "TensorEngine.Rules.run_bind_ok'",
        "TensorEngine.Rules.backward_linear_sound",
        "TensorEngine.Rules.classifier_effectiveCount_via_predicate",
    }
    assert "TensorEngine.Rules.backward_linear_sound" in found
    assert "TensorEngine.Rules.classifier_effectiveCount_via_predicate" in found
    assert not ({"TensorEngine.Rules.classifier_ruleM_data_only", "TensorEngine.Rules.classifier_claim_data_only",
                 "TensorEngine.Rules.classifier_claim_constant_only",
                 "TensorEngine.Rules.run_bind_ok'"} & found)
