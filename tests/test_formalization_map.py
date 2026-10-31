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


def test_a_claim_is_credited_via_use_only_when_better_roots_use_all_its_proof():
    from types import SimpleNamespace
    claim = SimpleNamespace(used_by="nothing", theorems=lambda: ["A.t", "A.s"])       # research, two theorems
    areas = {"P": "A", "Q": "A", "C": "Common"}

    def credit(theorems, applies=None):
        located = {f"TensorEngine.{n}": (module, 1, groups) for n, (module, groups) in theorems.items()}
        uses = fm.Uses(located, {f"TensorEngine.{n}": {f"TensorEngine.{c}" for c in cs}
                                 for n, cs in (applies or {}).items()}, areas)
        return fm.claim_bridge(claim, "A", set(), set(), uses)
    base = {"A.t": ("P", []), "A.s": ("P", [])}
    assert credit(base) == ("research", False)                                           # nothing uses it
    assert credit(base | {"A.t": ("P", ["rule"])}) == ("research", False)               # one theorem only
    assert credit({"A.t": ("P", ["rule"]), "A.s": ("Q", ["rule model", "TP"])}) == ("rule model", True)
    lemmas = base | {"L": ("P", ["rule", "research"]), "W": ("Q", ["research"]), "M": ("Q", ["rule model"])}
    assert credit(lemmas, {"A.t": ["L"], "A.s": ["W"], "W": ["M"]}) == ("rule model", True)   # through a wrapper
    assert credit(lemmas, {"A.t": ["L"], "A.s": ["W"], "W": ["M", "A.t"]}) == ("rule model", True)
    assert credit(lemmas, {"A.t": ["L"], "A.s": ["W"]}) == ("research", False)          # W's proof used by nothing
    assert credit(lemmas, {"A.t": ["L", "W"], "A.s": ["L"]}) == ("research", False)     # every applied theorem
    other = base | {"L": ("P", ["rule"]), "S": ("C", ["rule"]), "T": ("P", ["TP"]), "G": ("P", ["certificate"])}
    assert credit(other, {"A.t": ["L"], "A.s": ["L", "S"]}) == ("rule", True)           # shared infrastructure:
    assert credit(other, {"A.t": ["L"], "A.s": ["S"]}) == ("research", False)           # neither credit nor debt
    assert credit(other, {"A.t": ["L"], "A.s": ["T"]}) == ("research", False)           # not an engine bridge
    assert credit(other, {"A.t": ["L"], "A.s": ["G"]}) == ("research", False)           # certificate: generated only
    assert credit(other | {"A.s": ("P", ["rule"])}, {"A.s": ["T"]}) == ("research", False)   # A.t unused
    assert credit(other | {"A.t": ("P", ["executor"]), "A.s": ("P", ["rule"])}) == ("executor", True)


def test_the_dump_is_read_by_line_kind(tmp_path):
    dump = tmp_path / "deps.txt"
    dump.write_text("TensorEngine.Rules.Model 1 5 rule_model\nmodel-root TensorEngine.Proofs.A.t\n"
                    "requested-root TensorEngine.Proofs.A.t\n"
                    "theorem TensorEngine.Proofs.A.t TensorEngine.Proofs.A 7\n"
                    "theorem TensorEngine.Proofs.A.l TensorEngine.Proofs.B 3 rule rule_model\n"
                    "apply TensorEngine.Proofs.A.t TensorEngine.Proofs.A.l\n", encoding="utf-8")
    assert fm.read_model_roots(dump) == {"TensorEngine.Proofs.A.t"}
    assert fm.read_requested_roots(dump) == {"TensorEngine.Proofs.A.t"}
    assert fm.read_uses(dump, {"M": "A"}) == fm.Uses(
        {"TensorEngine.Proofs.A.t": ("TensorEngine.Proofs.A", 7, []),
         "TensorEngine.Proofs.A.l": ("TensorEngine.Proofs.B", 3, ["rule", "rule model"])},
        {"TensorEngine.Proofs.A.t": {"TensorEngine.Proofs.A.l"}}, {"M": "A"})
    assert fm.read_deps(dump) == [("TensorEngine.Rules.Model", 1, 5, ["rule model"])]


def test_every_intentionally_unconnected_flag_has_a_reason():
    """Against the published map, whose categorisation comes from the Lean dump: regenerate it after a change."""
    import re
    published = fm.DOC.read_text(encoding="utf-8").split("### Flags: the engine relies on it, nothing proves it")[1]
    gaps = fm.rule_gaps()
    assert set(gaps) == set(fm.INTENTIONAL_RULE_GAPS)
    for key, label in gaps.items():
        assert f"- {label} — {fm.INTENTIONAL_RULE_GAPS[key]}" in published
    research = published.split("### Flags: proved, nothing relies on it")[1]
    assert dict(re.findall(r"^- \*\*(\w+)\*\* \(.*?\) — (.*)$", research, re.M)) == fm.RESEARCH_AREA_REASONS
    sites, _ = fm.stated_sites()
    assert _flagged_assumption_names() <= set(sites)
    assert set(fm.ASSUMPTION_DISPOSITIONS) == set(sites)
    assert fm.OUTSIDE_THE_DERIVATION <= set(sites)
    for name in sites:
        assert f"- {name} — {fm.ASSUMPTION_DISPOSITIONS[name]}" in published


def test_only_the_serialised_assumption_loader_builds_a_computed_name():
    _, computed = fm.stated_sites()
    assert set(computed) == {"rules_data._load_stated"}


def test_the_static_scan_reads_inline_conditional_and_prefixed_names():
    import ast
    source = '''
PREFIX = "mean at "
TOP = Stated("top", "s", consequence=("c1",))
ANNOTATED: Stated = Stated("annotated", "s")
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
    assert visitor.calls == [(["top"], "m.TOP", ("c1",), ()), (["annotated"], "m.ANNOTATED", (), ()),
                             (["held"], "m.P.assumes", (), ("c2",)),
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
def test_lean_dump_classifies_statements_and_credits_theorems_from_their_users(tmp_path):
    import os
    import subprocess

    about_model = {"backward_linear_sound", "classifier_effectiveCount_via_predicate",
                   "classifier_pure_model_function"}
    not_about_model = {"classifier_ruleM_data_only", "classifier_claim_data_only", "classifier_claim_constant_only",
                       "run_bind_ok'", "classifier_exponent_literal_only", "classifier_exponent_algebra_only",
                       "classifier_value_type_only", "classifier_literal_table"}
    name = "TensorEngine.Rules.{}".format
    used, user, reader = (name(n) for n in ("classifier_literal_table", "classifier_applies_literal_table",
                                            "classifier_reads_bundle"))
    probes = {name(n) for n in about_model | not_about_model}
    roots = tmp_path / "roots.txt"
    areas = tmp_path / "areas.txt"
    dump = tmp_path / "deps.txt"
    roots.write_text("".join(f"probe {n} {'Fixtures' if n == used else '-'}\n" for n in sorted(probes))
                     + f"user {user} Fixtures\nuser {reader} Fixtures\n", encoding="utf-8")
    areas.write_text("TensorEngine.Proofs.RuleCheck.ClassifierFixtures Fixtures\n", encoding="utf-8")
    env = os.environ | {
        "TE_ROOTS": str(roots),
        "TE_OUT": str(dump),
        "TE_AREAS": str(areas),
        "TE_MODEL_ENTRY": " ".join(fm.MODEL_EVALUATOR),
        "TE_MODEL_ALGEBRA": fm.MODEL_ALGEBRA,
        "TE_MODEL_GROUP": fm.MODEL_BRIDGE.replace(" ", "_"),
    }
    build = lake("build", "TensorEngine")
    assert build.returncode == 0, failure(build)
    subprocess.run(["lake", "env", "lean", str(fm.ROOT / "tools/lean_decl_deps.lean")],
                   cwd=fm.FORMAL, env=env, check=True, capture_output=True, text=True)
    assert fm.read_requested_roots(dump) == probes | {user, reader}
    assert fm.read_model_roots(dump) == {name(n) for n in about_model}
    uses = fm.read_uses(dump, {})
    # a root counts for the groups of the roots that use it, not its own
    assert uses.theorems[used][2] == ["user"] and uses.theorems[user][2] == []
    assert uses.applies[user] == {used}
    assert reader in uses.theorems and reader not in uses.applies       # reading a hypothesis field applies nothing


@pytest.mark.lean
def test_lean_dump_credits_a_claim_only_when_the_lemmas_its_definitions_apply_are_used(tmp_path):
    import os
    import subprocess
    from types import SimpleNamespace

    name = "TensorEngine.Rules.{}".format
    module = "TensorEngine.Proofs.RuleCheck.ClassifierFixtures"
    roots = tmp_path / "roots.txt"
    areas = tmp_path / "areas.txt"
    dump = tmp_path / "deps.txt"
    roots.write_text("".join(f"{group} {name(n)} Fixtures\n" for group, n in (
        ("research", "classifier_holds_used"), ("research", "classifier_holds_unused"),
        ("rule_model", "classifier_uses_step"), ("rule_model", "classifier_uses_lemma"))), encoding="utf-8")
    areas.write_text(f"{module} Fixtures\n", encoding="utf-8")
    build = lake("build", "TensorEngine")
    assert build.returncode == 0, failure(build)
    subprocess.run(["lake", "env", "lean", str(fm.ROOT / "tools/lean_decl_deps.lean")], cwd=fm.FORMAL, check=True,
                   env=os.environ | {"TE_ROOTS": str(roots), "TE_OUT": str(dump), "TE_AREAS": str(areas)},
                   capture_output=True, text=True)
    uses = fm.read_uses(dump, {module: "Fixtures"})
    # the walk sees through the area's definitions to the theorems their values apply
    assert uses.applies[name("classifier_holds_unused")] == {name("classifier_lemma_unused"), name("classifier_step")}
    assert uses.applies[name("classifier_uses_lemma")] == {name("classifier_lemma_used")}
    assert name("classifier_build_unused") not in uses.theorems

    def bridge(holds):
        claim = SimpleNamespace(used_by="nothing", theorems=lambda: [f"Rules.{holds}"])
        return fm.claim_bridge(claim, "Fixtures", set(), set(), uses)
    assert bridge("classifier_holds_used") == ("rule model", True)
    assert bridge("classifier_holds_unused") == ("research", False)      # the shared step alone does not credit it
