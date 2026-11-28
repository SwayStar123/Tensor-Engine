"""The inventory of `Rule`'s and `Derivation`'s fields: each executable one names the behavioural tests (whose call
trees in their module name it) that show its consumers (GraphModel, Traced, torch_bridge, codegen, export / load)
applying or refusing it; every other is a record no consumer executes. A new field fails here until it is classified
(the setup review's bugs 4 and 5 were fields a consumer ignored)."""
import ast
import dataclasses
from pathlib import Path

import pytest

from tensor_engine.parameterization import Rule
from tensor_engine.solve import Derivation

ROOT = Path(__file__).resolve().parents[1]
ORACLE, SETUP = "tests/test_setup_oracle.py::", "tests/test_setup_path.py::"
STEPS = ORACLE + "test_graph_model_traced_stock_and_codegen_take_the_same_two_steps"
RENDERED = ORACLE + "test_the_rendered_coefficients_are_the_rules_exponents_at_the_target"

# field -> the behavioural tests of its consumption
EXECUTABLE = {
    Rule: {
        "multiplier": (STEPS,),
        "unit": ("tests/test_codegen.py::test_gauges_have_the_same_forward_and_first_update_in_frontend_and_codegen",),
        **{name: (RENDERED,) for name in ("init_std", "lr", "eps", "one_minus_beta1", "one_minus_beta2",
                                         "verification", "weight_decay")},
        "gradient_coupled_l2": ("tests/test_batch_duration.py::test_gradient_coupled_l2_reaches_parameterized_rule_"
                                "and_groups",),
        **{name: ("tests/test_decay_reading.py::test_the_runs_c_chooses_the_reading",)
           for name in ("step_share", "decay_reading")},
        "decided": ("tests/test_batch_duration.py::test_a_clock_bound_record_must_match_the_rendered_betas_and_eps",),
        "stock": (SETUP + "test_stock_groups_carry_their_class_s_own_settings",
                  SETUP + "test_a_loaded_rule_naming_another_stock_class_is_refused"),
        "status": ("tests/test_frontend.py::test_traced_module_with_an_unused_head_keeps_the_head_out_of_the_optimizer_"
                   "and_the_multipliers",),
        "past_crossover": ("tests/test_norm_eps_dominance.py::test_a_joint_move_along_several_axes_is_read_as_one",),
        "refused": ("tests/test_refused_rules.py::test_param_groups", "tests/test_refused_rules.py::test_codegen"),
        "qualified_by": ("tests/test_codegen.py::test_every_premise_reaches_every_coefficient_s_consumers",),
    },
    Derivation: {
        "factors": (STEPS,),
        "numeric_scales": (ORACLE + "test_moved_numeric_constants_are_written_verified_or_refused_alike_by_every_"
                                    "consumer",),
    },
}
RECORDS = {
    Rule: {"param", "shape", "exposure", "assumes", "corrector_status", "offset_certificate_status", "biased_drift",
           "augmented_state", "memory_class", "response_source", "capture", "role", "decay_readings", "update"},
    Derivation: {
        "graph", "assumptions", "params", "forward", "delta", "own", "grad", "attained_delta", "unattained_delta",
        "attained_own", "unattained_grads", "unattained_cuts", "issues", "unsound", "violations", "crossovers", "rises",
        "assumed", "own_fractions", "write_means", "buffered_means", "coupled", "floated_inits", "held_inits",
        "held_check", "held_maximal", "joint_optimality_unchecked", "capped_shares", "under_read", "built_changes",
        "stated", "param_stated", "decided", "attained_forward", "row_floors", "gradient_sized", "claims_read",
        "capture", "pretraining", "noise", "deviation", "streams", "grown_operators", "gradient_uses", "tensor_layers",
        "derived_with", "source", "unstepped", "unreached", "given_inits", "scales", "evaluated_factors",
        "orders_memo", "eps_sized", "reads", "exempt", "enforced", "bound", "ray_binding", "coupled_unmet",
        "desiderata_conflicts", "desiderata_builder", "desiderata_built", "pruning", "uniqueness_report",
        "certificates", "certification", "unsettled", "row_steps", "proof_forms_capped", "reach", "exchanges",
        "exchange_certificates", "uncertified_exchanges", "carried_reads", "met"},
}


@pytest.mark.parametrize("kind", [Rule, Derivation], ids=lambda k: k.__name__)
def test_every_field_is_executable_with_its_behavioural_tests_or_a_record(kind):
    fields = {f.name for f in dataclasses.fields(kind)}
    assert not EXECUTABLE[kind].keys() & RECORDS[kind]
    assert fields == EXECUTABLE[kind].keys() | RECORDS[kind], fields ^ (EXECUTABLE[kind].keys() | RECORDS[kind])
    for name, tests in EXECUTABLE[kind].items():
        for test in tests:
            path, function = test.split("::")
            source = (ROOT / path).read_text(encoding="utf-8")
            body = {n.name: n for n in ast.parse(source).body if isinstance(n, ast.FunctionDef)}
            assert function in body, test
            assert any(name in ast.get_source_segment(source, body[f]) for f in _calls(body, function)), (name, test)


def _calls(body: dict, function: str) -> set[str]:
    """``function`` and the module's functions it calls, transitively."""
    seen, todo = set(), [function]
    while todo:
        if (f := todo.pop()) not in seen:
            seen.add(f)
            todo += [n.id for n in ast.walk(body[f]) if isinstance(n, ast.Name) and n.id in body]
    return seen
