"""Each executable field of `Rule` and `Derivation` is executed by every consumer listed for it: perturbed, each one's
output changes or it refuses (GraphModel's own init, two steps and groups; Traced's two steps and groups under
EngineOptimizer; Traced's stock groups and steps; the generated module's two steps and source; the setup oracle's own
legs, `test_setup_oracle`); and export / load carries it (rendered sets where it is not its default round-trip it). A
new field fails here until it is classified (the setup review's bugs 4 and 5 were fields a consumer ignored)."""
import dataclasses
import json
from dataclasses import replace

import pytest
import torch

from tensor_engine import ADAM, LION, Mono, derive_for, export_rules, load_rules, parameterize
from tensor_engine.assumptions import Checked, Stated
from tensor_engine.calculus import Chain, Elementwise, update_descriptor
from tensor_engine.decay_reading import DECAY_BOX, DecayReading, DecayRun, run_record
from tensor_engine.parameterization import COEFFICIENTS, PastCrossover, Rule, Status, UnitInit
from tensor_engine.sde import Undetermined
from tensor_engine.solve import Derivation
from tensor_engine.verification import Level
from tests.setup_cases import CASES, derived_case, traced_case
from tests.test_setup_oracle import LR, _graph_model_leg, _generated_leg, _initialised, _setup, _traced_leg

DECAY, STEPS = 0.1, 10
WIDE = Mono.of(width=1)
CONSUMERS = ("GraphModel", "Traced", "stock", "codegen")
RUN = run_record(DecayRun(LR, DECAY, STEPS))


def _rules(edit, which=lambda name, rule: rule.lr is not None):
    """A `_setup` edit applying ``edit`` to each rule ``which`` selects."""
    return lambda rules, d: ({n: edit(r, d) if which(n, r) else r for n, r in rules.items()}, d)


def _first(edit):
    """``edit`` on the first stepped rule only."""
    return lambda rules, d: (rules | {(n := next(k for k, r in rules.items() if r.lr is not None)): edit(rules[n], d)},
                             d)


def _wider(coefficient):
    return _rules(lambda r, d: replace(r, **{coefficient: getattr(r, coefficient) + WIDE}),
                  lambda n, r: isinstance(getattr(r, coefficient), Mono))


def _run_chosen(rule, d):
    """The decay reading a declared run chose: the horizon reading, the stored weight all steps."""
    return replace(rule, decided=(*rule.decided, RUN), decay_reading=DecayReading.HORIZON, step_share=Mono())


def _then(*edits):
    def edit(rules, d):
        for each in edits:
            rules, d = each(rules, d)
        return rules, d
    return edit


CHOSEN = _rules(_run_chosen)
PAST = PastCrossover(("lr",), "W", "width", "past", 1.0, "eps-free", 0, (("width", 1),))
EVERY = CONSUMERS
STEPPED_BY_ENGINE = ("GraphModel", "Traced", "codegen")

# field -> (case, the edit both runs share (None: none), the perturbation, the consumers executing it)
EXECUTABLE = {
    Rule: {
        "multiplier": ("free", None, _wider("multiplier"), EVERY),
        "unit": ("free", None, _rules(lambda r, d: replace(r, unit=True), lambda n, r: True), EVERY),
        "init_std": ("free", None, _wider("init_std"), EVERY),
        **{name: ("free", None, _wider(name), EVERY)
           for name in ("lr", "eps", "weight_decay", "one_minus_beta1", "one_minus_beta2")},
        "verification": ("free", None, _rules(lambda r, d: replace(r, verification={
            c: replace(v, level=Level.STATED if v.level is not Level.STATED else Level.DERIVED)
            for c, v in r.verification.items()})), EVERY),
        "gradient_coupled_l2": ("free", None, _rules(lambda r, d: replace(r, gradient_coupled_l2=True)), EVERY),
        "step_share": ("free", CHOSEN, _rules(lambda r, d: replace(r, step_share=Undetermined("planted"))), EVERY),
        "decay_reading": ("free", CHOSEN, _rules(lambda r, d: replace(r, decay_reading=None)), EVERY),
        "decided": ("free", None, _rules(lambda r, d: replace(r, decided=(*r.decided, RUN))), EVERY),
        "stock": ("free", None, _rules(lambda r, d: replace(r, stock="SGD")), ("stock", "codegen")),
        "update": ("free", None, _rules(lambda r, d: replace(r, update=update_descriptor(
            LION, d.params[r.param].param, d.params[r.param].geometry))), ("stock", "codegen")),
        # only an unreached parameter's is executed: init leaves it as built (GraphModel inits from the graph)
        "status": ("free", None, _first(lambda r, d: replace(r, status=Status.UNREACHED)),
                   ("Traced", "stock", "codegen")),
        "past_crossover": ("free", None, _first(lambda r, d: replace(r, past_crossover=(PAST,))), EVERY),
        "refused": ("free", None, _first(lambda r, d: replace(r, refused=("planted",))), EVERY),
        "qualified_by": ("free", None, _first(lambda r, d: replace(r, qualified_by=(
            Stated(Checked.KEPT.value, "a planted premise"),))), ("codegen",)),
    },
    Derivation: {
        "factors": ("free", None, lambda rules, d: (rules, replace(d, factors={
            name: factor + WIDE for name, factor in d.factors.items()})), EVERY),
        # setup reads each op's from its primitive on the traced graph (`setup_plan`), where the derivation read it
        "numeric_scales": ("held", None, lambda rules, d: (rules, replace(d, numeric_scales={
            key: (scale + Mono.of(depth=-1), why) for key, (scale, why) in d.numeric_scales.items()})),
                           ("GraphModel",)),
    },
}
RECORDS = {
    Rule: {"param", "shape", "exposure", "assumes", "corrector_status", "offset_certificate_status", "biased_drift",
           "augmented_state", "memory_class", "response_source", "capture", "role", "decay_readings"},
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
def test_every_field_is_executable_or_a_record(kind):
    fields = {f.name for f in dataclasses.fields(kind)}
    assert not EXECUTABLE[kind].keys() & RECORDS[kind]
    assert fields == EXECUTABLE[kind].keys() | RECORDS[kind], fields ^ (EXECUTABLE[kind].keys() | RECORDS[kind])


def _outcome(run):
    try:
        return run()
    except Exception as error:      # a refusal is an output: the field changed what the consumer does
        return "refused", type(error).__name__, str(error)


def _outputs(name, edit, steps):
    def graph_model():
        traced, d, rules, _ = _setup(name, ADAM, "mup", edit)
        torch.manual_seed(0)
        own = {k: p.detach().clone() for k, p in traced.engine_model(CASES[name][3], rules, d).params.items()}
        return own, _graph_model_leg(name, ADAM, "mup", DECAY, *_initialised(name, ADAM, "mup"), edit=edit,
                                     base_steps=steps)
    def traced(stock):
        return _traced_leg(name, ADAM, "mup", DECAY, stock=stock, edit=edit, base_steps=steps)[2:]
    return {"GraphModel": _outcome(graph_model), "Traced": _outcome(lambda: traced(False)),
            "stock": _outcome(lambda: traced(True)),
            "codegen": _outcome(lambda: _generated_leg(name, ADAM, "mup", DECAY, edit=edit, base_steps=steps))}


def _equal(a, b) -> bool:
    if isinstance(a, torch.Tensor) or isinstance(b, torch.Tensor):
        return isinstance(a, torch.Tensor) and isinstance(b, torch.Tensor) and a.shape == b.shape and torch.equal(a, b)
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(_equal(a[k], b[k]) for k in a)
    if isinstance(a, (tuple, list)) and isinstance(b, (tuple, list)):
        return type(a) is type(b) and len(a) == len(b) and all(map(_equal, a, b))
    return a == b


@pytest.mark.parametrize("kind, field", [(k, f) for k, fields in EXECUTABLE.items() for f in fields],
                         ids=lambda x: x if isinstance(x, str) else x.__name__)
def test_a_perturbed_field_changes_every_consumer_executing_it(kind, field):
    name, shared, perturbation, consumers = EXECUTABLE[kind][field]
    steps = STEPS if shared is not None else None
    base = _outputs(name, shared, steps)
    perturbed = _outputs(name, perturbation if shared is None else _then(shared, perturbation), steps)
    assert all(base[c][0] != "refused" for c in consumers), base     # the shared runs execute it
    assert not [c for c in consumers if _equal(base[c], perturbed[c])], [c for c in consumers
                                                                          if _equal(base[c], perturbed[c])]


def _qualified():
    """The MLP's derivation with a planted qualifying premise (`coefficient_premises`) on its first weight."""
    d = derived_case("mlp", ADAM)
    first = next(iter(d.source.params))
    stated = Stated(Checked.KEPT.value, "a planted premise")
    return replace(d, param_stated={**d.param_stated, first: (*d.param_stated.get(first, ()), stated)})


def _fixtures():
    """(derivation, optimizer, export options) of rendered sets where each executable field takes a non-default value
    somewhere."""
    from tests.test_batch_duration import mlp, ranged
    from tests.test_decay_reading import RUNS, _derived
    from tests.test_frontend import _trace_head
    from tests.test_norm_eps_dominance import _scaled_mlp
    from tests.test_refused_rules import _routed
    coupled = Chain(Elementwise(), gradient_coupled_l2=True)
    free = derived_case("free", ADAM)
    return [(free, ADAM, {}), (free, ADAM, {"gauge": UnitInit(), "base_dims": {
        n: dim.base_size for n, dim in free.graph.dims.items()}}),
        (derived_case("held", ADAM), ADAM, {}), (_derived("deep_alpha_half"), ADAM, {"run": RUNS[0]}),
        (_routed()[1], ADAM, {}), (derive_for(_scaled_mlp(Mono.of(width=-1), 1e-1), ADAM), ADAM, {}),
        (derive_for(mlp(biases=False), coupled), coupled, {"training": ranged(Mono.of(tokens="-1/2"))}),
        (derive_for(_trace_head(True).graph, ADAM), ADAM, {}), (_qualified(), ADAM, {})]


def test_export_and_load_carry_every_executable_field():
    defaults = {f.name: f.default for f in dataclasses.fields(Rule) if f.default is not dataclasses.MISSING}
    shown = set()
    for d, optimizer, options in _fixtures():
        rules = parameterize(d, optimizer, **{k: v for k, v in options.items() if k != "base_dims"})
        axes = {axis for rule in rules.values() for coefficient in COEFFICIENTS
                for axis in getattr(getattr(rule, coefficient), "axes", ())}
        axes |= {axis for scale in (*d.factors.values(), *(s for s, _ in d.numeric_scales.values()),
                                    *(r.exposure.scale for r in rules.values())) for axis in scale.axes}
        data = json.loads(json.dumps(export_rules(d, rules, optimizer=optimizer, base_sizes=dict.fromkeys(axes, 16),
                                                  **options)))
        loaded = load_rules(data)
        for name, rule in rules.items():
            for field in EXECUTABLE[Rule]:
                value = getattr(rule, field)
                if field == "update":       # carried as its transform and manifold: what `Rule.stock` is checked by
                    assert data["parameters"][name]["update"] == (None if value is None else {
                        "transform": value[0].name, "manifold": value[1] is not None}), name
                else:
                    assert getattr(loaded.rules[name], field) == value, (name, field)
                if value != defaults.get(field, value) or field == "status" and value is not Status.STEPPED \
                        or field == "multiplier" and value != Mono():
                    shown.add(field)
        assert (loaded.factors, loaded.numeric_scales) == (d.factors, d.numeric_scales)
        shown |= {field for field in EXECUTABLE[Derivation] if getattr(d, field)}
    assert shown >= EXECUTABLE[Rule].keys() - {"update", "stock", "verification", "init_std", "lr", "eps",
                                                "weight_decay", "one_minus_beta1", "one_minus_beta2"} \
        | EXECUTABLE[Derivation].keys(), sorted((EXECUTABLE[Rule].keys() | EXECUTABLE[Derivation].keys()) - shown)
