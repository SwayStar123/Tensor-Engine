"""Every executable field of `Rule` and `Derivation` says how each consumer handles it: the module that reads it, a
refusal pinned by a named test, or why it does not apply; every other field says why no consumer executes it. A new
field fails here until every consumer is accounted for (the setup review's bugs 4 and 5 were fields a consumer
ignored)."""
import ast
import dataclasses
from functools import cache
from pathlib import Path

import pytest

from tensor_engine.parameterization import Rule
from tensor_engine.solve import Derivation

ROOT = Path(__file__).resolve().parents[1]
CONSUMERS = ("GraphModel", "Traced", "torch_bridge", "codegen", "rules_data")
MODEL, FRONTEND, PLAN, BRIDGE, CODEGEN, DATA, PARAMS = (
    "tensor_engine/torch_model.py", "tensor_engine/frontend.py", "tensor_engine/setup_plan.py",
    "tensor_engine/torch_bridge.py", "tensor_engine/codegen.py", "tensor_engine/rules_data.py",
    "tensor_engine/parameterization.py")
SETUP = "tests/test_setup_path.py::"
STEP = {"GraphModel": BRIDGE, "Traced": BRIDGE, "torch_bridge": BRIDGE, "codegen": BRIDGE, "rules_data": DATA}
INIT = {"GraphModel": MODEL, "Traced": FRONTEND, "torch_bridge": "n/a: no optimizer setting", "codegen": FRONTEND,
        "rules_data": DATA}

# field -> consumer -> a module reading it, "refuses: <test id>", or "n/a: <why>"
EXECUTABLE = {
    Rule: {
        "multiplier": INIT, "init_std": INIT,
        "lr": STEP, "eps": STEP, "weight_decay": STEP, "one_minus_beta1": STEP, "one_minus_beta2": STEP,
        "gradient_coupled_l2": STEP, "decided": STEP, "step_share": STEP, "decay_reading": STEP,
        "verification": STEP,
        "stock": {"GraphModel": "n/a: its groups carry the descriptor, for EngineOptimizer", "Traced": BRIDGE,
                  "torch_bridge": BRIDGE, "codegen": CODEGEN, "rules_data": DATA},
        "plain_step": {"GraphModel": "n/a: `stock` decides a stock class", "Traced": "n/a: `stock` decides",
                       "torch_bridge": "n/a: `stock` decides", "codegen": "n/a: `stock` decides", "rules_data": DATA},
        "status": {"GraphModel": "n/a: frozen parameters have no lr", "Traced": FRONTEND,
                   "torch_bridge": "n/a: the lr decides", "codegen": FRONTEND, "rules_data": DATA},
        "unit": {"GraphModel": PARAMS, "Traced": PARAMS, "torch_bridge": "n/a: no optimizer setting",
                 "codegen": PARAMS, "rules_data": DATA},
        "update": {"GraphModel": "n/a: the optimizer descriptor is given to param_groups", "Traced": PLAN,
                   "torch_bridge": "n/a: the descriptor is given", "codegen": "n/a: `stock` decides",
                   "rules_data": "n/a: an engine object; loaded rules carry `stock` instead"},
        "past_crossover": {consumer: PARAMS for consumer in CONSUMERS} | {"rules_data": DATA},
        "refused": {consumer: PARAMS for consumer in CONSUMERS} | {"rules_data": DATA},
        "qualified_by": {"GraphModel": "n/a: no premise is rendered", "Traced": PARAMS,
                         "torch_bridge": "n/a: no premise is rendered", "codegen": PLAN, "rules_data": DATA},
    },
    Derivation: {
        "factors": {"GraphModel": MODEL, "Traced": FRONTEND, "torch_bridge": "n/a: no optimizer setting",
                    "codegen": PLAN, "rules_data": DATA},
        "numeric_scales": {
            "GraphModel": MODEL,
            "Traced": f"refuses: {SETUP}test_a_moved_numeric_constant_is_refused_by_traced_setup_and_rendered_by_codegen",
            "torch_bridge": "n/a: no optimizer setting",
            "codegen": PLAN,        # rendered as NUMERIC_CONSTANTS for the module to apply
            "rules_data": DATA},
    },
}
RULE_RECORD = "a record of the derivation (premises, certificates, provenance), executed by no consumer"
DERIVATION_RECORD = "solver state or a record that `parameterize` renders into the rules; executed by no consumer"
RECORDS = {
    Rule: {name: RULE_RECORD for name in (
        "param", "shape", "exposure", "assumes", "corrector_status", "offset_certificate_status", "biased_drift",
        "augmented_state", "memory_class", "response_source", "capture", "role", "decay_readings")},
    Derivation: {name: DERIVATION_RECORD for name in (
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
        "exchange_certificates", "uncertified_exchanges", "carried_reads", "met")},
}


@cache
def _read(path: str) -> set[str]:
    """The attribute names and string constants ``path`` reads."""
    tree = ast.parse((ROOT / path).read_text(encoding="utf-8"))
    return ({n.attr for n in ast.walk(tree) if isinstance(n, ast.Attribute)}
            | {n.value for n in ast.walk(tree) if isinstance(n, ast.Constant) and isinstance(n.value, str)})


@pytest.mark.parametrize("kind", [Rule, Derivation], ids=lambda k: k.__name__)
def test_every_field_is_executable_with_every_consumer_or_a_record(kind):
    fields = [f.name for f in dataclasses.fields(kind)]
    unclassified = [name for name in fields if name not in EXECUTABLE[kind] and name not in RECORDS[kind]]
    assert not unclassified, f"{kind.__name__} fields no consumer table covers: {unclassified}"
    assert not EXECUTABLE[kind].keys() & RECORDS[kind].keys()
    assert {*EXECUTABLE[kind], *RECORDS[kind]} == set(fields), "the tables name fields the class no longer has"


@pytest.mark.parametrize("kind, name, consumer", [(kind, name, consumer) for kind, table in EXECUTABLE.items()
                                                   for name, handled in table.items() for consumer in CONSUMERS],
                         ids=lambda v: getattr(v, "__name__", v))
def test_each_consumer_reads_refuses_or_excuses_each_executable_field(kind, name, consumer):
    handled = EXECUTABLE[kind][name][consumer]
    if handled.startswith("n/a: "):
        assert len(handled) > len("n/a: ") + 5
    elif handled.startswith("refuses: "):
        path, test = handled.removeprefix("refuses: ").split("::")
        tree = ast.parse((ROOT / path).read_text(encoding="utf-8"))
        assert test in {n.name for n in tree.body if isinstance(n, ast.FunctionDef)}, handled
    else:
        assert name in _read(handled), f"{consumer} is said to read {kind.__name__}.{name} in {handled}"
