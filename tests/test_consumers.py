"""Each executable field of `Rule` and `Derivation` is executed by every consumer listed for it: perturbed, each one's
output changes, or it refuses naming the field (GraphModel's own init, two steps and groups; Traced's under
EngineOptimizer and under its stock class; the generated module's two steps and source: the setup oracle's legs); and
export / load round-trips it on rendered sets where it is not its default. A new field fails until it is classified."""
import dataclasses
import json
from dataclasses import replace
from fractions import Fraction

import pytest
import torch

from tensor_engine import ADAM, LION, Mono, derive_for, export_rules, load_rules, parameterize
from tensor_engine.assumptions import Checked, Stated
from tensor_engine.calculus import Chain, Elementwise, update_descriptor
from tensor_engine.claims.routing import ROUTED_EFFECTIVE_POSITIONS
from tensor_engine.coefficient_interval import CountLaw
from tensor_engine.contract import Contract, item
from tensor_engine.decay_reading import DecayReading, DecayRun, run_record
from tensor_engine.errors import DerivationError, FrontendError, UnsupportedMeasurementError
from tensor_engine.parameterization import COEFFICIENTS, PastCrossover, Rule, Status, UnitInit
from tensor_engine.sde import Undetermined
from tensor_engine.solve import Derivation, RayLimit
from tensor_engine.verification import Level
from tests.setup_cases import CASES, derived_case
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
    def edited(rules, d):
        name = next(k for k, r in rules.items() if r.lr is not None)
        return {**rules, name: edit(rules[name], d)}, d
    return edited


def _wider(coefficient):
    return _rules(lambda r, d: replace(r, **{coefficient: getattr(r, coefficient) + WIDE}),
                  lambda n, r: isinstance(getattr(r, coefficient), Mono))


def _narrowing(rule, d):
    """``rule`` with a count law whose dropped term moves its one-monomial lr by width^-1 (a routed count read along
    width)."""
    return replace(rule, count_laws=(CountLaw(rule.lr, Fraction(1), (
        (ROUTED_EFFECTIVE_POSITIONS.name, Mono(), (Mono(), Mono.of(width=-1))),)),))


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
PAST = PastCrossover(("lr",), "W", "width", "past", 1.0, "eps-free", Fraction(0), (("width", Fraction(1)),))
EVERY = CONSUMERS

# field -> (case, the edit both runs share (None: none), the perturbation, the consumers executing it, what a
# consumer's refusal of it must say (None: none refuses; a dict: per consumer))
EXECUTABLE = {
    Rule: {
        "multiplier": ("free", None, _wider("multiplier"), EVERY, None),
        "unit": ("free", None, _rules(lambda r, d: replace(r, unit=True), lambda n, r: True), EVERY,
                 "a unit gauge's rules execute as unit scaling"),
        "init_std": ("free", None, _wider("init_std"), EVERY, None),
        **{name: ("free", None, _wider(name), EVERY, None)
           for name in ("lr", "eps", "weight_decay", "one_minus_beta1", "one_minus_beta2")},
        # a count law moving the lr below itself along width: its safe end executes it (`coefficient_interval.render`)
        "count_laws": ("free", None, _rules(_narrowing, lambda n, r: isinstance(r.lr, Mono)), EVERY, None),
        # that decay follows the lr executed with the opposite slope (`coefficient_interval.decay_slope`)
        "decay_slope": ("free", _rules(_narrowing, lambda n, r: isinstance(r.lr, Mono)),
                        _rules(lambda r, d: replace(r, decay_slope=-r.decay_slope),
                               lambda n, r: r.decay_slope is not None), EVERY, None),
        "verification": ("free", None, _rules(lambda r, d: replace(r, verification={
            c: replace(v, level=Level.STATED if v.level is not Level.STATED else Level.DERIVED)
            for c, v in r.verification.items()})), EVERY, None),
        # the engine's step checks it against the rule's contract; the stock class against what AdamW executes
        "gradient_coupled_l2": ("free", None, _rules(lambda r, d: replace(r, gradient_coupled_l2=True)), EVERY,
                                {**dict.fromkeys(("GraphModel", "Traced"), "executes coupled l2: 'True', its rules were "
                                                 "derived for coupled l2: 'False'"),
                                 **dict.fromkeys(("stock", "codegen"), "adds L2 to the gradient, which "
                                                 "torch.optim.AdamW does not")}),
        "contract": ("free", None, _rules(lambda r, d: replace(r, contract=Contract(
            r.contract.optimizer, (*r.contract.update, "planted: 'item'")))), EVERY, "whose planted: 'item' is adam's"),
        "step_share": ("free", CHOSEN, _rules(lambda r, d: replace(r, step_share=Undetermined("planted"))), EVERY,
                       "its step share is not derived"),
        "decay_reading": ("free", CHOSEN, _rules(lambda r, d: replace(r, decay_reading=None)), EVERY,
                          "no decay reading was chosen"),
        "decided": ("free", None, _rules(lambda r, d: replace(r, decided=(*r.decided, RUN))), EVERY,
                    "its decay reading was chosen for a run"),
        "stock": ("free", None, _rules(lambda r, d: replace(r, stock="SGD")), ("stock", "codegen"),
                  "its rule names torch.optim.SGD"),
        "update": ("free", None, _rules(lambda r, d: replace(r, update=update_descriptor(
            LION, d.params[r.param].param, d.params[r.param].geometry))), ("stock", "codegen"),
                   "where its update executes no torch.optim class"),
        "update_identity": ("free", None, _rules(lambda r, d: replace(r, update_identity=("lion", False))),
                            ("stock", "codegen"), "where its update is ('lion', False)"),
        # only an unreached parameter's is executed: init leaves it as built (GraphModel inits from the graph)
        "status": ("free", None, _first(lambda r, d: replace(r, status=Status.UNREACHED)),
                   ("Traced", "stock", "codegen"), None),
        "ray_limits": ("free", None, _first(lambda r, d: replace(r, ray_limits=(RayLimit(
            "planted", WIDE, "planted excluded ray"),))), EVERY, "outside the rule domain"),
        "past_crossover": ("free", None, _first(lambda r, d: replace(r, past_crossover=(PAST,))), EVERY,
                           "lr undetermined past crossover"),
        "refused": ("free", None, _first(lambda r, d: replace(r, refused=("planted",))), EVERY,
                    "its coefficients are not derived: planted"),
        "qualified_by": ("free", None, _first(lambda r, d: replace(r, qualified_by=(
            Stated(Checked.KEPT.value, "a planted premise"),))), ("codegen",),
                         "carry other premises than the given ones"),
    },
    Derivation: {
        # GraphModel refuses a build outside the domain (`require_ray_domain`); the rules take it from `parameterize`
        "ray_limits": ("free", None, lambda rules, d: (rules, replace(d, ray_limits=(RayLimit(
            "planted", WIDE, "planted excluded ray"),))), ("GraphModel",), "outside the rule domain"),
        # as `solve` derives an excluded axis: no solve, every factor undetermined
        "outside_domain": ("free", None, lambda rules, d: (rules, replace(
            d, outside_domain=Undetermined("planted"), factors=dict.fromkeys(d.factors, Undetermined("planted")))),
                           ("GraphModel",), "planted"),
        "factors": ("free", None, lambda rules, d: (rules, replace(d, factors={
            name: factor + WIDE for name, factor in d.factors.items()})), EVERY, None),
        # setup reads each op's from its primitive on the traced graph (`setup_plan`, the same rule: tested in
        # `test_setup_oracle`), where the derivation records it
        "numeric_scales": ("held", None, lambda rules, d: (rules, replace(d, numeric_scales={
            key: (scale + Mono.of(depth=-1), why) for key, (scale, why) in d.numeric_scales.items()})),
                           ("GraphModel",), None),
    },
}
REFUSALS = (ValueError, FrontendError, DerivationError, UnsupportedMeasurementError)
RECORDS = {
    Rule: {"param", "shape", "exposure", "assumes", "corrector_status", "offset_certificate_status", "biased_drift",
           "augmented_state", "memory_class", "response_source", "capture", "role", "decay_readings",
           "lr_crossovers",     # a hint on which build decides the lr's branch (#501), not a claim the step reads
           "deduplicated"},     # premises dropped beside a parent in ``assumes``: what the rule states, not executes
    Derivation: {
        "graph", "assumptions", "params", "forward", "delta", "own", "grad", "attained_delta", "unattained_delta",
        "attained_own", "unattained_grads", "unattained_cuts", "issues", "unsound", "violations", "crossovers", "rises",
        "assumed", "own_fractions", "write_means", "buffered_means", "coupled", "floated_inits", "held_inits",
        "held_check", "held_maximal", "joint_optimality_unchecked", "capped_shares", "under_read", "built_changes",
        "stated", "param_stated", "decided", "attained_forward", "gradient_sized", "claims_read",
        "capture", "pretraining", "noise", "deviation", "streams", "grown_operators", "gradient_uses", "tensor_layers",
        "derived_with", "source", "unstepped", "unreached", "given_inits", "scales", "evaluated_factors",
        "orders_memo", "eps_sized", "reads", "exempt", "enforced", "bound", "ray_binding", "coupled_unmet",
        "desiderata_conflicts", "desiderata_built", "pruning", "uniqueness_report",
        "certificates", "certification", "unsettled", "row_steps", "proof_forms_capped", "reach", "exchanges",
        "exchange_certificates", "uncertified_exchanges", "carried_reads", "met", "deduplicated",
        "conventions", "eps_unsettled", "face_readings", "refusal_only_attainment", "refuted_premises",
        "row_regimes",      # the regimes each row's rule logged, which `_premises_by_rule` places premises on
        "contract",     # read by parameterize into each `Rule.contract`, which the consumers execute
        "count_reads"},     # read by parameterize into each `Rule.count_laws`, which the consumers execute
}


@pytest.mark.parametrize("kind", [Rule, Derivation], ids=lambda k: k.__name__)
def test_every_field_is_executable_or_a_record(kind):
    fields = {f.name for f in dataclasses.fields(kind)}
    assert not EXECUTABLE[kind].keys() & RECORDS[kind]
    assert fields == EXECUTABLE[kind].keys() | RECORDS[kind], fields ^ (EXECUTABLE[kind].keys() | RECORDS[kind])


def _outcome(run):
    try:
        return run()
    except REFUSALS as error:       # the engine's refusals only: any other exception is a failure of its own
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


def _refused(output) -> bool:
    return isinstance(output, tuple) and len(output) == 3 and output[0] == "refused"


RUNS = sorted({(row[0], row[1]) for rows in EXECUTABLE.values() for row in rows.values()},
              key=lambda run: (run[0], run[1] is not None))


@pytest.mark.parametrize("name, shared", RUNS, ids=[f"{n}-{'chosen' if s else 'plain'}" for n, s in RUNS])
def test_the_unperturbed_consumers_run_alike_twice(name, shared):
    """The null: without a perturbation every consumer runs, and runs identically, so a changed output is the
    field's."""
    steps = STEPS if shared is not None else None
    first, second = _outputs(name, shared, steps), _outputs(name, shared, steps)
    assert not [c for c in CONSUMERS if _refused(first[c])], first
    assert all(_equal(first[c], second[c]) for c in CONSUMERS)


@pytest.mark.parametrize("kind, field", [(k, f) for k, fields in EXECUTABLE.items() for f in fields],
                         ids=lambda x: x if isinstance(x, str) else x.__name__)
def test_a_perturbed_field_changes_every_consumer_executing_it(kind, field):
    name, shared, perturbation, consumers, refusal = EXECUTABLE[kind][field]
    steps = STEPS if shared is not None else None
    base = _outputs(name, shared, steps)
    perturbed = _outputs(name, perturbation if shared is None else _then(shared, perturbation), steps)
    assert not [c for c in consumers if _equal(base[c], perturbed[c])], perturbed
    said = {c: refusal[c] if isinstance(refusal, dict) else refusal for c in consumers}
    assert not [c for c in consumers if _refused(perturbed[c]) and (said[c] is None or said[c] not in
                                                                     perturbed[c][2])], perturbed


def _stock_free(consumer, edit):
    """``consumer``'s two steps, its stock groups built given no descriptor (the rules' contract checks them)."""
    if consumer == "stock":
        return _traced_leg("free", ADAM, "mup", DECAY, stock=True, edit=edit, descriptor=False)[2]
    return _generated_leg("free", ADAM, "mup", DECAY, edit=edit, descriptor=False)[0]


def _recorded_stock(contract, stock):
    """``contract`` recording ``stock`` as the class executing its update."""
    return Contract(contract.optimizer, tuple(item("stock", stock) if i.startswith("stock: ") else i
                                              for i in contract.update))


@pytest.mark.parametrize("consumer", ["stock", "codegen"])
def test_a_stock_consumer_given_no_descriptor_executes_the_contract(consumer):
    """Unperturbed it steps as given the descriptor; a rule without its contract, or whose contract records another
    class, is refused by name before any step."""
    steps = _stock_free(consumer, None)
    with_descriptor = (_traced_leg("free", ADAM, "mup", DECAY, stock=True)[2] if consumer == "stock" else
                       _generated_leg("free", ADAM, "mup", DECAY)[0])
    assert _equal(steps, with_descriptor)
    for contract, said in ((lambda c: None, "torch.optim.AdamW but records no optimizer contract"),
                           (lambda c: _recorded_stock(c, "SGD"), "does not name torch.optim.AdamW")):
        with pytest.raises(ValueError, match=said):
            _stock_free(consumer, _rules(lambda r, d: replace(r, contract=contract(r.contract))))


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
    from tests.joint_router import EMPIRICAL_RAY, joint_router
    from tests.test_refused_rules import _routed
    from tensor_engine.primitives.route import moe_block
    coupled = Chain(Elementwise(), gradient_coupled_l2=True)
    free = derived_case("free", ADAM)
    return [(free, ADAM, {}), (free, ADAM, {"gauge": UnitInit(), "base_dims": {
        n: dim.base_size for n, dim in free.graph.dims.items()}}),
        (derived_case("held", ADAM), ADAM, {}), (_derived("deep_alpha_half"), ADAM, {"run": RUNS[0]}),
        (_routed()[1], ADAM, {}), (derive_for(_scaled_mlp(Mono.of(width=-1), 1e-1), ADAM), ADAM, {}),
        (derive_for(mlp(biases=False), coupled), coupled, {"training": ranged(Mono.of(tokens="-1/2"))}),
        (derive_for(_trace_head(True).graph, ADAM), ADAM, {}), (_qualified(), ADAM, {}),
        (derive_for(joint_router(), ADAM), ADAM, {}),
        (derive_for(joint_router().along(EMPIRICAL_RAY), ADAM), ADAM, {}), (derive_for(moe_block(), LION), LION, {})]


def test_export_and_load_carry_every_executable_field():
    fields = dataclasses.fields(Rule)
    defaults = {f.name: f.default for f in fields if f.default is not dataclasses.MISSING}
    required = {f.name for f in fields if f.default is f.default_factory is dataclasses.MISSING}
    shown = set()
    for d, optimizer, options in _fixtures():
        rules = parameterize(d, optimizer, **{k: v for k, v in options.items() if k != "base_dims"})
        axes = {axis for rule in rules.values() for coefficient in COEFFICIENTS
                for axis in getattr(getattr(rule, coefficient), "axes", ())}
        axes |= set(d.graph.scaling_axes)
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
    # a field without a default shows it unless its non-default is named above (status, multiplier)
    expected = (EXECUTABLE[Rule].keys() - (required - {"status", "multiplier"})) | EXECUTABLE[Derivation].keys()
    assert shown >= expected, sorted(expected - shown)
