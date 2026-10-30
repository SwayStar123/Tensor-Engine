"""The formalization map's generator (`tools/formalization_map.py`, `docs/formalization_map.md`): the parts that need
no Lean run. The roots cover every claim, a line counts for the best bridge of the roots that use it, and every Lean
file of the project is attributed to an area."""
from tensor_engine.claims import AREAS
from tests.lean_runner import failure, lake
from tools import formalization_map as fm
from tools.coefficient_certificates import CERTIFIED as COEFFICIENTS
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


def test_declared_certificate_bridges_exist_and_cover_every_certified_name():
    assert fm.uncovered_certificates() == []
    expected = {f"TensorEngine.Proofs.{area}.{name}" for area, names in (("Solver", CERTIFIED), ("Coefficients", COEFFICIENTS))
                for name in names}
    assert fm.certificate_modules() == expected


def test_a_renamed_or_missing_declared_test_is_reported():
    node = fm.CERTIFICATE_BRIDGES[0][1][0]
    problems = fm.uncovered_certificates(fm.CERTIFICATE_BRIDGES[:1], {node + "_renamed": set(CERTIFIED)})
    assert {p.split(":")[1].split()[0] for p in problems} == set(CERTIFIED)


def test_a_certified_name_without_a_declared_test_is_reported(monkeypatch):
    import tools.solver_certificates as generator
    monkeypatch.setattr(generator, "CERTIFIED", (*CERTIFIED, "Uncovered"))
    collected = {fm.CERTIFICATE_BRIDGES[0][1][0]: set(CERTIFIED)}
    problems = fm.uncovered_certificates(fm.CERTIFICATE_BRIDGES[:1], collected)
    assert [p for p in problems if "has no declared test" in p] == [
        f"tools.solver_certificates: Uncovered has no declared test among {fm.CERTIFICATE_BRIDGES[0][1]}"]


def test_claims_read_by_rules_are_rule_bridged():
    readers = fm.claim_readers()
    from tensor_engine.claims import GRADIENT_NOISE_SCALE, LINEAR_INIT_FORWARD, MOMENTUM_WALK_VARIANCE
    assert fm.claim_category(LINEAR_INIT_FORWARD, "Linear", readers[LINEAR_INIT_FORWARD.name]) == "rule"
    assert fm.claim_category(GRADIENT_NOISE_SCALE, "Schedules", readers[GRADIENT_NOISE_SCALE.name]) == "research"
    # torch_optim computes this closed form itself: the claim only cites it
    assert fm.claim_category(MOMENTUM_WALK_VARIANCE, "Schedules", readers.get(MOMENTUM_WALK_VARIANCE.name, set())) \
        == "cited"


def test_only_generated_modules_take_the_certificate_category():
    deps = [("Gen", 1, 2, ["certificate"]), ("Hand", 1, 2, ["certificate", "research"]), ("Only", 1, 1, ["certificate"])]
    lines = fm.line_categories(deps, generated=lambda module: module == "Gen")
    assert (lines["Gen"][1], lines["Hand"][1], lines["Only"][1]) == ("certificate", "research", "unreached")


def test_a_line_counts_for_the_best_bridge_that_uses_it():
    deps = [("M", 1, 3, ["research", "rule"]), ("M", 3, 4, ["TP"]),
            ("M", 5, 6, ["research", "certificate"]), ("M", 10, 10, [])]
    lines = fm.line_categories(deps, generated=lambda module: True)["M"]
    assert [lines[i] for i in (1, 2, 3, 4, 5, 6, 10)] == [
        "rule", "rule", "rule", "TP", "certificate", "certificate", "unreached"]


def test_every_lean_file_has_an_area():
    areas = fm.file_areas()
    unattributed = [m for m, a in areas.items() if a == "-" and m.startswith("TensorEngine.Proofs.")]
    # standalone modules no area root uses (lake roots or unused helpers)
    known = {"TensorEngine.Proofs.AttentionLimit.NetFloat", "TensorEngine.Proofs.AttentionLimit.NetGenEq",
             "TensorEngine.Proofs.Sched3.LowerTail"}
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
    assert fm.claim_bridge(claim, "Schedules", set(), set()) == ("cited", False)
    about_model = {f"TensorEngine.{t}" for t in claim.theorems()[:1]}
    assert fm.claim_bridge(claim, "Schedules", set(), about_model) == ("rule model", False)
    # evidence never downgrades a better bridge
    from tensor_engine.claims import LINEAR_INIT_FORWARD
    readers = fm.claim_readers()[LINEAR_INIT_FORWARD.name]
    all_roots = {f"TensorEngine.{t}" for t in LINEAR_INIT_FORWARD.theorems()}
    assert fm.claim_bridge(LINEAR_INIT_FORWARD, "Linear", readers, all_roots) == ("rule", False)


def test_a_claim_is_credited_via_use_only_when_a_better_root_uses_all_its_proof():
    from tensor_engine.claims import MOMENTUM_WALK_VARIANCE as claim       # cited, one `_holds` theorem
    (theorem,) = (f"TensorEngine.{t}" for t in claim.theorems())
    lines = {"P": {1: "cited", 5: "rule", 9: "cited"}, "Q": {3: "rule model", 4: "TP"}, "C": {2: "rule"}}
    areas = {"P": "Schedules", "Q": "Schedules", "C": "Common"}
    requested = {theorem: ("P", 1)}

    def credit(uses):
        return fm.claim_bridge(claim, "Schedules", set(), set(),
                               fm.use_category(claim, "Schedules", requested, uses, lines, areas))
    assert credit({}) == ("cited", False)                                   # a proof applying no lemma of its area
    assert credit({theorem: [("P", 5)]}) == ("rule", True)                  # wraps a lemma a rule root uses
    assert credit({theorem: [("P", 5), ("Q", 3)]}) == ("rule model", True)  # the worst of the lemmas it applies
    assert credit({theorem: [("P", 5), ("P", 9)]}) == ("cited", False)      # one lemma only it uses
    assert credit({theorem: [("C", 2)]}) == ("cited", False)                # shared infrastructure carries nothing
    assert credit({theorem: [("Q", 4)]}) == ("cited", False)                # better, but not an engine bridge
    lines["P"][1] = "rule"                                                  # its own declaration used directly
    assert credit({theorem: [("P", 9)]}) == ("rule", True)


def test_roots_and_their_uses_are_read_from_the_dump(tmp_path):
    dump = tmp_path / "deps.txt"
    dump.write_text("TensorEngine.Rules.Model 1 5 rule_model\nmodel-root TensorEngine.Proofs.A.t\n"
                    "requested-root TensorEngine.Proofs.A.t TensorEngine.Proofs.A 7\n"
                    "root-use TensorEngine.Proofs.A.t TensorEngine.Proofs.B 3\n", encoding="utf-8")
    assert fm.read_model_roots(dump) == {"TensorEngine.Proofs.A.t"}
    assert fm.read_requested_roots(dump) == {"TensorEngine.Proofs.A.t": ("TensorEngine.Proofs.A", 7)}
    assert fm.read_root_uses(dump) == {"TensorEngine.Proofs.A.t": [("TensorEngine.Proofs.B", 3)]}
    assert fm.read_deps(dump) == [("TensorEngine.Rules.Model", 1, 5, ["rule model"])]


def test_every_intentionally_unconnected_flag_has_a_reason():
    text = "\n".join(fm.flags(fm.claim_readers()))
    assert "primitive `stop_gradient`" in text and fm.INTENTIONAL_RULE_GAPS["stop_gradient"] in text
    assert "primitive `stream`" in text and fm.INTENTIONAL_RULE_GAPS["stream"] in text
    for area, reason in fm.RESEARCH_AREA_REASONS.items():
        if f"- **{area}**" in text:
            assert reason in text
    sites, _ = fm.stated_sites()
    assert _flagged_assumption_names() <= set(sites)
    assert set(fm.ASSUMPTION_DISPOSITIONS) == set(sites)
    assert fm.OUTSIDE_THE_DERIVATION <= set(sites)
    for name in sites:
        assert f"- {name} — {fm.ASSUMPTION_DISPOSITIONS[name]}" in text


def test_the_static_scan_reads_inline_conditional_and_prefixed_names():
    import ast
    source = '''
PREFIX = "mean at "
TOP = Stated("top", "s", consequence=("c1",))
class P:
    assumes = (Stated("held", "s", special_cases=("c2",)),)
    def rule(self, op, flag):
        a = Stated("inline", "s")
        b = Stated("x" if flag else "y", "s")
        c = Stated(f"{PREFIX}{op.name}", "s")
        d = Stated(f"{op.name} at", "s")
        return Stated(op.name, "s")
'''
    visitor = fm._StatedCalls("m", {"PREFIX": "mean at "})
    visitor.visit(ast.parse(source))
    assert visitor.calls == [(["top"], "m.TOP", ("c1",), ()), (["held"], "m.P.assumes", (), ("c2",)),
                             (["inline"], "m.P.rule", (), ()), (["x", "y"], "m.P.rule", (), ()),
                             (["mean at " + fm.PREFIX_MARK], "m.P.rule", (), ())]
    assert visitor.computed == ["m.P.rule", "m.P.rule"]


def test_stated_links_name_claims():
    from tensor_engine.claims import CLAIMS
    sites, _ = fm.stated_sites()
    linked = {n for info in sites.values() for n in info["consequence"] + info["special_cases"]}
    assert linked and linked <= set(CLAIMS), linked - set(CLAIMS)


def test_every_symbol_a_disposition_names_exists():
    import re
    named = {s for text in fm.ASSUMPTION_DISPOSITIONS.values() for s in re.findall(r"`([^`]+)`", text)}
    assert named and [s for s in named if not fm.resolves(s)] == []


@pytest.mark.lean
def test_lean_model_classifier_rejects_types_claims_and_exponent_literals_but_follows_predicates(tmp_path):
    import os
    import subprocess

    about_model = {"backward_linear_sound", "classifier_effectiveCount_via_predicate", "classifier_model_value"}
    not_about_model = {"classifier_ruleM_data_only", "classifier_claim_data_only", "classifier_claim_constant_only",
                       "run_bind_ok'", "classifier_exponent_literal_only", "classifier_value_type_only"}
    probes = {f"TensorEngine.Rules.{name}" for name in about_model | not_about_model}
    roots = tmp_path / "roots.txt"
    dump = tmp_path / "deps.txt"
    roots.write_text("".join(f"probe {name}\n" for name in sorted(probes)), encoding="utf-8")
    env = os.environ | {
        "TE_ROOTS": str(roots),
        "TE_OUT": str(dump),
        "TE_MODEL_ENTRY": fm.MODEL_ENTRY,
        "TE_MODEL_STATE": fm.MODEL_STATE,
        "TE_MODEL_VALUE": fm.MODEL_VALUE,
        "TE_MODEL_GROUP": fm.MODEL_BRIDGE,
    }
    build = lake("build", "TensorEngine")
    assert build.returncode == 0, failure(build)
    subprocess.run(["lake", "env", "lean", str(fm.ROOT / "tools/lean_decl_deps.lean")],
                   cwd=fm.FORMAL, env=env, check=True, capture_output=True, text=True)
    assert set(fm.read_requested_roots(dump)) == probes
    assert fm.read_model_roots(dump) == {f"TensorEngine.Rules.{name}" for name in about_model}
