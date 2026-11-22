"""Registry and generated-file checks for the TP4 classification."""

from tensor_engine.claims import AREAS, AXIOMS_DIR, GENERATED_DIR, axioms_lean, generated_lean, tp4_class


def test_registered_claims_and_generated_statements_are_current():
    area = "TP4Class"
    assert AREAS[area] is tp4_class
    assert (GENERATED_DIR / f"{area}.lean").read_text(encoding="utf-8") == generated_lean(area)
    assert (AXIOMS_DIR / f"{area}.lean").read_text(encoding="utf-8") == axioms_lean(area)
    assert {claim.name for claim in tp4_class.CLAIMS} == {
        "tp4_mup_characterization", "tp4_mup_literal_counterexample", "tp4_ntp_characterization",
        "tp4_uniform_characterization", "tp4_exponent_dichotomy", "tp4_init_cost_of_r_zero",
        "tp4_standard_positive_rate", "tp4_standard_one_layer_table", "tp4_single_layer_shift_counterexample",
        "tp4_quotient_chart", "tp4_update_facet_span", "tp4_init_facet_span", "tp4_nontrivial_facets",
        "tp4_two_layer_init_boundary_counterexample", "tp4_uniform_slice", "tp4_uniform_exposed_edge",
        "tp4_mup_ntp_vertices", "tp4_certified_mup", "tp4_certified_fully_maximal", "tp4_certified_optimum",
        "tp4_certified_gauges_vs_tp4", "tp4_feasible_without_max_init",
    }
