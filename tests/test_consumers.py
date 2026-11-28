"""Every executable field of `Rule` and `Derivation` says how each consumer handles it: the function that reads it, a
refusal pinned by a test naming it, or why it does not apply; every other field says why no consumer executes it. A new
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
MODEL, FRONTEND, PLAN, BRIDGE, DATA, PARAMS = (
    "tensor_engine/torch_model.py::", "tensor_engine/frontend.py::", "tensor_engine/setup_plan.py::",
    "tensor_engine/torch_bridge.py::", "tensor_engine/rules_data.py::", "tensor_engine/parameterization.py::")
SETUP = "tests/test_setup_path.py::"
NO_STEP = "n/a: no optimizer setting"
DESCRIBED = "n/a: the optimizer descriptor is given to param_groups, not read off the rule"


def _step(reader: str) -> dict:
    """A step field: every consumer's groups come from `torch_bridge.param_groups`' ``reader``."""
    return {"GraphModel": BRIDGE + reader, "Traced": BRIDGE + reader, "torch_bridge": BRIDGE + reader,
            "codegen": BRIDGE + reader, "rules_data": DATA + "load_rules"}


def _init(model: str, traced: str) -> dict:
    return {"GraphModel": MODEL + model, "Traced": FRONTEND + traced, "torch_bridge": NO_STEP,
            "codegen": FRONTEND + traced, "rules_data": DATA + "load_rules"}


# field -> consumer -> "<path>::<function>" reading it, "refuses: <test id>" (a test naming the field), or "n/a: <why>"
EXECUTABLE = {
    Rule: {
        "multiplier": _init("GraphModel._multiplier_scale", "Traced.parameter_multipliers"),
        "init_std": _init("GraphModel._init_scale", "Traced.init_plan"),
        **{name: _step("param_groups") for name in ("lr", "eps", "weight_decay", "one_minus_beta1", "one_minus_beta2",
                                                     "gradient_coupled_l2", "decided", "verification")},
        "step_share": _step("_decay_range"), "decay_reading": _step("_decay_range"),
        "stock": {"GraphModel": DESCRIBED, "Traced": BRIDGE + "_stock", "torch_bridge": BRIDGE + "_stock",
                  "codegen": BRIDGE + "_stock", "rules_data": DATA + "load_rules"},
        "status": {"GraphModel": "n/a: frozen parameters have no lr", "Traced": FRONTEND + "Traced.init_plan",
                   "torch_bridge": "n/a: the lr decides", "codegen": FRONTEND + "Traced.init_plan",
                   "rules_data": DATA + "load_rules"},
        "unit": {"GraphModel": PARAMS + "unit_rules", "Traced": PARAMS + "unit_rules", "torch_bridge": NO_STEP,
                 "codegen": PARAMS + "unit_rules", "rules_data": DATA + "load_rules"},
        "update": {"GraphModel": DESCRIBED, "Traced": DESCRIBED, "torch_bridge": DESCRIBED,
                   "codegen": "n/a: `stock` decides its optimizer",
                   "rules_data": "n/a: an engine object; loaded rules carry `stock` instead"},
        "past_crossover": {consumer: PARAMS + "require_branch" for consumer in CONSUMERS} | {
            "rules_data": DATA + "load_rules"},
        "refused": {consumer: PARAMS + "rule_for" for consumer in CONSUMERS} | {"rules_data": DATA + "load_rules"},
        "qualified_by": {"GraphModel": "n/a: no premise is rendered", "Traced": PARAMS + "qualified_stated",
                         "torch_bridge": "n/a: no premise is rendered", "codegen": PLAN + "_owners",
                         "rules_data": DATA + "load_rules"},
    },
    Derivation: {
        "factors": {"GraphModel": MODEL + "GraphModel.__init__", "Traced": FRONTEND + "Traced.apply_multipliers",
                    "torch_bridge": NO_STEP, "codegen": "tensor_engine/codegen.py::generate",
                    "rules_data": DATA + "load_rules"},
        "numeric_scales": {
            "GraphModel": MODEL + "GraphModel.numeric_constant",
            "Traced": "refuses: " + SETUP + "test_a_moved_numeric_constant_is_refused_by_traced_setup_and_"
                      "rendered_by_codegen",
            "torch_bridge": NO_STEP,
            "codegen": "n/a: setup_plan computes the same constants from the graph (`Primitive.numeric_scales`); "
                       "tests/test_setup_oracle.py holds them to GraphModel's",
            "rules_data": DATA + "load_rules"},
    },
}
RULE_RECORD = "a record of the derivation (premises, certificates, provenance), executed by no consumer"
DERIVATION_RECORD = "solver state or a record that `parameterize` renders into the rules; executed by no consumer"
RECORDS = {
    Rule: {name: RULE_RECORD for name in (
        "param", "shape", "exposure", "assumes", "corrector_status", "offset_certificate_status", "biased_drift",
        "augmented_state", "memory_class", "response_source", "capture", "role", "decay_readings")} | {
        "plain_step": "an exported record of the transform's plain step; `stock` decides which class executes it"},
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
def _function(path: str, qualname: str) -> ast.AST:
    tree = ast.parse((ROOT / path).read_text(encoding="utf-8"))
    for part in qualname.split("."):
        tree = next(n for n in tree.body if isinstance(n, (ast.FunctionDef, ast.ClassDef)) and n.name == part)
    return tree


def _reads(path: str, qualname: str) -> set[str]:
    """The attribute names and string constants function ``qualname`` of ``path`` reads."""
    nodes = list(ast.walk(_function(path, qualname)))
    return ({n.attr for n in nodes if isinstance(n, ast.Attribute)}
            | {n.value for n in nodes if isinstance(n, ast.Constant) and isinstance(n.value, str)})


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
        assert len(handled.split()) > 3, handled
    elif handled.startswith("refuses: "):
        path, test = handled.removeprefix("refuses: ").split("::")
        assert name in ast.unparse(_function(path, test)), f"{handled} never names {name}"
    else:
        assert name in _reads(*handled.split("::")), f"{consumer} is said to read {kind.__name__}.{name} in {handled}"
