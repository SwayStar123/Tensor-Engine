"""The formalization map's generator (`tools/formalization_map.py`, `docs/formalization_map.md`): the parts that need
no Lean run. The roots cover every claim, a line counts for the best bridge of the roots that use it, and every Lean
file of the project is attributed to an area."""
from tensor_engine.claims import AREAS
from tools import formalization_map as fm


def test_roots_cover_every_claim_theorem_and_the_differential_modules():
    roots = fm.roots()
    names = {r for r, _, _ in roots}
    for module in AREAS.values():
        for claim in module.CLAIMS:
            assert all(f"TensorEngine.{t}" in names for t in claim.theorems()), claim.name
    assert {f"module:{m}" for m in fm.DIFFERENTIAL_MODULES} <= names
    assert {c for _, c, _ in roots} <= set(fm.ORDER)


def test_claims_read_by_rules_are_rule_bridged():
    readers = fm.claim_readers()
    from tensor_engine.claims import GRADIENT_NOISE_SCALE, LINEAR_INIT_FORWARD, MOMENTUM_WALK_VARIANCE
    assert fm.claim_category(LINEAR_INIT_FORWARD, "Linear", readers[LINEAR_INIT_FORWARD.name]) == "rule"
    assert fm.claim_category(GRADIENT_NOISE_SCALE, "Schedules", readers[GRADIENT_NOISE_SCALE.name]) == "rule"
    # torch_optim computes this closed form itself: the claim only cites it
    assert fm.claim_category(MOMENTUM_WALK_VARIANCE, "Schedules", readers.get(MOMENTUM_WALK_VARIANCE.name, set())) \
        == "cited"


def test_a_line_counts_for_the_best_bridge_that_uses_it():
    deps = [("M", 1, 3, ["research", "rule"]), ("M", 3, 4, ["TP"]), ("M", 10, 10, [])]
    lines = fm.line_categories(deps)["M"]
    assert [lines[i] for i in (1, 2, 3, 4, 10)] == ["rule", "rule", "rule", "TP", "unreached"]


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
