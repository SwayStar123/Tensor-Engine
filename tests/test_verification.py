"""Each emitted coefficient's verification status (`tensor_engine.verification`): its weakest link, never stronger than
what its derivation read."""
import copy
import json
from dataclasses import replace
from fractions import Fraction
from types import MappingProxyType, SimpleNamespace

import pytest

from tensor_engine import (ADAM, HYPERP, MUON, SGD, SOAP, derive, derive_for, export_rules, lint, load_rules,
                           parameterization, parameterize, solve, validate, verification)
from tensor_engine.assumptions import DECAY_STEP_STATIONARITY, LOSS_INVARIANT_PARAMETER, Decided, Decision
from tensor_engine.exponents import ONE, Mono
from tensor_engine.model_zoo import models as M
from tensor_engine.parameterization import (COEFFICIENTS, GAUGED, PROBED_GAUGES, PROBED_MULTIPLIERS, PROBED_READS,
                                            PRODUCT_COEFFICIENTS, Gauge, GaugeBinding, MultiplierFree, UnitInit,
                                            _parameterize, _rendered, bind_gauge, check_probed)
from tensor_engine.rules_data import PART
from tensor_engine.sde import TrainingScale, Undetermined
from tensor_engine.solve import eps_sized_for
from tensor_engine.verification import Level
from tests import known_misses
from tests.models_pretrained import pretrained_deep, pretrained_mlp

MATCHED = TrainingScale.noise_dominated(duration_exponent=Fraction(-1, 2))     # every stepped rule gets a schedule
# distinct per field, so no shared shift cancels in a difference (UnitInit's sigma - alpha cancels any sigma shift)
SIGMA, MU, GRAD = Mono.of(width=Fraction(1, 3)), Mono.of(width=Fraction(1, 5)), Mono.of(width=Fraction(-1, 7))


@pytest.fixture(scope="module")
def mlp():
    d = derive_for(M.mlp(2), SGD)
    return d, parameterize(d, SGD)


@pytest.fixture(scope="module")
def adam_mlp():
    d = derive_for(M.mlp(2), ADAM)
    return d, parameterize(d, ADAM)


def _reads(d, optimizer=SGD, gauge=MultiplierFree(), training=None):
    return _rendered(d, optimizer, bind_gauge(gauge), training, "update", None)[2]


def test_every_coefficient_shares_the_derivation_existing_on_every_link_of_the_solve(adam_mlp):
    """No LP narrowing: every coefficient's `exists` part is the derivation's every LP link."""
    d, rules = adam_mlp
    lp = verification.exists(d)
    assert set(lp.stated) == {s.name for s in verification.charged(d, {})} == {s.name for s in d.stated}
    assert {c for c in d.claims_read if not verification.credited(c)} <= set(lp.uncredited)
    assert lp.issues == (*map(str, d.unresolved), *verification.open_decisions(d.decided))
    assert lp.stated and lp.uncredited
    for rule in rules.values():
        assert set(rule.verification) == {c for c in COEFFICIENTS if getattr(rule, c) is not None}
        assert all(v.exists == lp for v in rule.verification.values())


@pytest.mark.parametrize("graph", [lambda: M.mlp(2), M.transformer, lambda: M.topk_moe(True)],
                         ids=["mlp", "transformer", "topk_moe"])
def test_an_unsized_derivation_drops_no_assumption_from_any_coefficient(graph):
    """Rendering sizes eps for the optimizer (`eps_sized_for`), which can state more: the existence part is the sized
    derivation's, so every assumption of either derivation, and each rule's, reaches its coefficients."""
    d = derive(graph())
    rules = parameterize(d, ADAM)
    sized = eps_sized_for(d, ADAM)
    lp = {s.name for s in (*verification.charged(d, {}), *verification.charged(sized, {}))}
    assert lp - {s.name for s in verification.charged(d, {})}       # sizing states more: the case under test
    for rule in rules.values():
        assert all(lp <= set(v.stated) for v in rule.verification.values())
        assert {s.name for s in rule.assumes} <= {s for v in rule.verification.values() for s in v.stated}


def test_a_coefficient_reading_the_solve_carries_every_lp_link_and_its_rendering_only_its_own(adam_mlp):
    d, rules = adam_mlp
    lp, reads = verification.exists(d), _reads(d, ADAM)
    readers = [(rule.verification[c], reads[n][c]) for n, rule in rules.items() for c in rule.verification]
    assert any(r.solve for _, r in readers) and any(not r.solve for _, r in readers)
    for v, r in readers:
        for link in ("uncredited", "stated", "issues"):
            assert (set(getattr(lp, link)) <= set(getattr(v.value, link))) is r.solve or not getattr(lp, link)
        assert {s.name for s in r.stated} <= set(v.value.stated)
    w_h1 = rules["W_h1"].verification       # decay sets the radius, so the gradient scale: every step field rests on it
    assert all(DECAY_STEP_STATIONARITY.name in w_h1[c].value.stated for c in ("lr", "eps", "weight_decay"))
    assert DECAY_STEP_STATIONARITY.name not in {*w_h1["init_std"].value.stated, *w_h1["multiplier"].value.stated,
                                                *lp.stated}
    for rule in rules.values():     # nothing a rule rests on is dropped
        assert {s.name for s in rule.assumes} <= {s for v in rule.verification.values() for s in v.stated}


def test_a_level_is_never_stronger_than_either_part(adam_mlp):
    _, rules = adam_mlp
    order = list(Level).index
    found = [v for rule in rules.values() for v in rule.verification.values()]
    assert {v.value.level for v in found} - {v.exists.level for v in found}     # some value part is stronger
    assert all(order(v.level) <= min(order(v.value.level), order(v.exists.level)) for v in found)


def _exported(d, rules):
    return json.loads(json.dumps(export_rules(d, rules, optimizer=ADAM, base_sizes={"width": 32})))


def test_load_refuses_a_premise_dropped_from_every_part_of_its_owner(adam_mlp):
    """Load's consistency check (`rules_data._require_charged`): the existence part, exported once, emptied with every
    value part and each level raised to match leaves the rules' premises named by no part."""
    d, rules = adam_mlp
    data = _exported(d, rules)
    assert load_rules(copy.deepcopy(data)).rules == rules
    empty = dict.fromkeys(PART, [])
    data["exists"] = empty
    for parameter in data["parameters"].values():
        for entry in parameter["entries"].values():
            if "value" in entry:
                entry.update(value=empty, level="proved")
    with pytest.raises(ValueError, match="no verification part names its assumptions"):
        load_rules(data)


def test_load_does_not_check_which_coefficient_a_premise_is_attributed_to(adam_mlp):
    """Which coefficient a premise reaches needs the rendering, which load does not have: a premise moved off one
    coefficient while another of its parameter's carries it loads, its levels still matching their parts; dropped
    from all of them it is refused."""
    d, rules = adam_mlp
    data = _exported(d, rules)
    entries = data["parameters"]["W_h1"]["entries"]
    entries["lr"]["value"]["stated"].remove(DECAY_STEP_STATIONARITY.name)
    loaded = load_rules(copy.deepcopy(data)).rules["W_h1"].verification
    assert DECAY_STEP_STATIONARITY.name not in loaded["lr"].value.stated
    assert DECAY_STEP_STATIONARITY.name in loaded["eps"].value.stated
    assert all(v.level is verification.weakest(v.value.level, v.exists.level) for v in loaded.values())
    for c in ("eps", "weight_decay"):
        entries[c]["value"]["stated"].remove(DECAY_STEP_STATIONARITY.name)
    with pytest.raises(ValueError, match="no verification part names its assumptions"):
        load_rules(data)


def test_load_checks_the_existence_part_against_the_export_s_records(adam_mlp):
    """`rules_data._require_exists`: an assumption outside derivation_rests_on, an open decision dropped and a made-up
    issue are refused; the claims (no record beside them) are taken as stored."""
    d, rules = adam_mlp
    data = _exported(d, rules)
    data["exists"]["uncredited"] = []
    assert load_rules(copy.deepcopy(data)).rules["W_h1"].verification["lr"].exists.uncredited == ()
    for damage, match in ((lambda e: e["stated"].append("made-up assumption"), "not among derivation_rests_on"),
                          (lambda e: e["issues"].pop(0), "open decisions"),
                          (lambda e: e["issues"].append("made-up issue"), "neither open decisions nor recorded")):
        tampered = copy.deepcopy(data)
        damage(tampered["exists"])
        with pytest.raises(ValueError, match=match):
            load_rules(tampered)


def test_a_pruning_premise_reaches_every_coefficient():
    """A parameter `unstepped_graph` drops under the loss's invariance changes the solved graph for every coefficient:
    its premises are in the shared existence part."""
    from tests.test_exact_arithmetic import _attention
    d = derive_for(_attention(rotated=False, norm_after=True), ADAM)
    assert d.unstepped["b_k"] == (LOSS_INVARIANT_PARAMETER,)
    for rule in parameterize(d, ADAM).values():
        assert all(LOSS_INVARIANT_PARAMETER.name in v.exists.stated for v in rule.verification.values())


def test_a_pretraining_derivation_s_premises_and_issues_reach_every_coefficient():
    """A pretrained weight's (sigma, grown) come from its own derivation (`Derivation.upstream`), which fixes the main
    LP: every coefficient rests on what it rests on."""
    from tests.models_pretrained import pretrained_mlp
    d = derive_for(pretrained_mlp(), ADAM)
    (sub,) = d.upstream
    own = {s.name for s in (*d.stated, *(s for f in d.param_stated.values() for s in f),
                            *(s for f in d.unstepped.values() for s in f))}
    only = {s.name for s in verification.charged(sub, {})} - own
    issues = {*map(str, sub.unresolved), *verification.open_decisions(sub.decided)}
    assert only and issues      # premises and issues the main derivation does not state itself: the case under test
    for rule in parameterize(d, ADAM).values():
        assert all(only <= set(v.exists.stated) and issues <= set(v.exists.issues) for v in rule.verification.values())


def _muon_pretrained_mlp():
    """The MLP with everything after its first layer pretrained under Muon."""
    graph = M.mlp(2, zero_bias=False)
    graph.freeze(*[name for name in graph.params if name not in {"W_in", "b_in"}], pretrained=MUON)
    return graph


PRETRAINED = {      # graph (pretrained with Muon, or with the optimizer derived for), what only that run states
    "muon": (_muon_pretrained_mlp, {"orthogonal_flat_spectrum", "row-space share",
                                    "orthogonal saturated Newton-Schulz branch", "dictionary frame gap"}, ()),
    "deep": (pretrained_deep, {"broadcast gradient mean at q_norm", "one-sided gradient coefficients",
                               "grown update operator: decay", "attainment step undetermined"},
             ("random backward independence failed: W_q",)),
}


def _scales(found):
    """A derivation's solved scales: each parameter's sigma and mu, and the (sigma, mu, grown) it was evaluated at."""
    return ({name: (r.sigma, r.mu) for name, r in found.params.items()}, dict(found.scales))


def _derived_by_derive(monkeypatch):
    """Every pretraining run from here on derived as `derive` derives it (`_pretraining` before it called
    `derive_for`): its optimizer's structures only, no optimizer pass."""
    monkeypatch.setattr(solve, "_derived_for", lambda g, optimizer, a, independent, init, pretrain: solve.derive(
        g, solve._for(g, optimizer, a), independent, init))


@pytest.mark.parametrize("case", PRETRAINED)
def test_a_pretraining_run_states_its_optimizer_s_premises_at_unchanged_scales(case, monkeypatch):
    """The pretraining run is `derive_for`'s under its optimizer, so its optimizer's premises and decisions reach
    every coefficient; its scales are those `derive` gave it without that optimizer's statement pass."""
    graph, premises, issues = PRETRAINED[case]
    d = derive_for(graph(), ADAM)
    for rule in parameterize(d, ADAM).values():
        for v in rule.verification.values():
            assert premises <= set(v.exists.stated)
            assert all(any(i.startswith(prefix) for i in v.exists.issues) for prefix in issues)
    _derived_by_derive(monkeypatch)
    plain = derive_for(graph(), ADAM)
    assert _scales(plain) == _scales(d) and list(map(_scales, plain.upstream)) == list(map(_scales, d.upstream))
    assert {s.name for s in verification.charged(plain, {})} < {s.name for s in verification.charged(d, {})}


@pytest.mark.parametrize("graph, optimizer", [(pretrained_mlp, MUON), (pretrained_mlp, SOAP), (pretrained_mlp, HYPERP),
                                              (pretrained_deep, MUON)],
                         ids=["mlp-muon", "mlp-soap", "mlp-hyperp", "deep-muon"])
def test_plain_derive_pretrains_under_no_optimizer_s_structures(graph, optimizer, monkeypatch):
    """`derive(..., optimizer=)` applies no optimizer's update structures, so neither does its pretraining run of a
    weight frozen with ``pretrained=True``: its scales are the `derive` path's."""
    d = derive(graph(), optimizer=optimizer)
    _derived_by_derive(monkeypatch)
    old = derive(graph(), optimizer=optimizer)
    assert _scales(old) == _scales(d) and list(map(_scales, old.upstream)) == list(map(_scales, d.upstream))


def test_a_decision_the_engine_did_not_derive_is_an_issue_of_every_coefficient(adam_mlp):
    """A failed or bounded `Decided` obligation is unresolved: an issue of the existence part, which keeps it stated."""
    d, rules = adam_mlp
    found = verification.open_decisions(d.decided)
    assert any(o.outcome is Decision.FAILED for o in d.decided) and len(found) == sum(
        o.outcome is not Decision.DERIVED for o in d.decided)
    assert verification.open_decisions((Decided("x", Decision.DERIVED, "r"),)) == ()
    for rule in rules.values():
        assert all(set(found) <= set(v.exists.issues) and v.exists.level is Level.STATED
                   for v in rule.verification.values())


def _shifted(d):
    """``d`` with every solve-decided scale a renderer reads moved off the solution."""
    def move(m, by):
        return None if m is None else m + by
    return replace(d, params={name: replace(
        r, sigma=move(r.sigma, SIGMA), mu=move(r.mu, MU), grad=move(r.grad, GRAD), grad_peak=move(r.grad_peak, GRAD),
        eps_gradient=move(r.eps_gradient, GRAD), proven_grad=move(r.proven_grad, GRAD),
        layer_grads=tuple(move(g, GRAD) for g in r.layer_grads)) for name, r in d.params.items()})


def _solve_probe(d, gauge, training=MATCHED, unread=()) -> tuple[set, set, set]:
    """(the coefficients declared not to read the solve, those of them a moved solve changes, the declared readers it
    changes), each as (rule, coefficient); ``unread``: coefficients planted as declared solve-free (`Reads.solve`).
    Its power: every declared reader kind computed from the scales moves somewhere (a scheduled 1 - beta clock is
    charged for the uses the solve selects, which no moved scale changes)."""
    binding = bind_gauge(gauge)
    _, rules, reads = _rendered(d, ADAM, binding, training, "update", None)
    moved = _rendered(_shifted(d), ADAM, binding, training, "update", None)[1]
    free = {(n, c) for n, by in reads.items() for c, r in by.items()
            if (not r.solve or c in unread) and getattr(rules[n], c) is not None}
    changed = {(n, c) for n, rule in rules.items() for c in COEFFICIENTS if getattr(rule, c) != getattr(moved[n], c)}
    readers = {(n, c) for n, rule in rules.items() for c in PRODUCT_COEFFICIENTS if getattr(rule, c) is not None} - free
    assert {c for _, c in changed & readers} == {c for _, c in readers}
    return free, changed & free, changed - free


@pytest.mark.parametrize("training", [None, MATCHED], ids=["unscheduled", "scheduled"])
@pytest.mark.parametrize("kind", PROBED_GAUGES, ids=lambda k: k.name)
@pytest.mark.parametrize("model", ["mlp", "transformer"])
def test_a_coefficient_declared_solve_free_renders_the_same_off_the_solution(model, kind, training):
    """Every probed gauge's (`PROBED_GAUGES`, `bind_gauge`) and the unscheduled 1 - beta clocks' declarations,
    executed: moving every solved scale leaves each declared solve-free coefficient as rendered and moves every declared
    reader kind."""
    d, gauge = derive_for(getattr(M, model)() if model == "transformer" else M.mlp(2), ADAM), kind()
    free, wrong, readers = _solve_probe(d, gauge, training)
    unread = {c for c in ("multiplier", "init_std") if c not in bind_gauge(gauge).reads}
    assert {c for _, c in free} == unread | ({"one_minus_beta1", "one_minus_beta2"} if training is None else set())
    assert not wrong and {c for _, c in readers} == {"lr", "eps", "weight_decay", *bind_gauge(gauge).reads}


def test_the_probe_runs_every_gauge_whose_declaration_is_honoured():
    """A declaration is honoured only for `PROBED_GAUGES`, the gauges the probe above iterates: every gauge class
    declaring one is among them."""
    def subclasses(kind):
        return {kind, *(k for sub in kind.__subclasses__() for k in subclasses(sub))}
    declaring = {k for k in subclasses(Gauge) if "reads_solve" in vars(k) and k.__module__.startswith("tensor_")}
    assert declaring == set(PROBED_GAUGES)


def test_a_declaration_changed_after_import_is_ignored(monkeypatch):
    """Only the declaration the probe ran is honoured (`PROBED_READS`): a class attribute patched later, which would
    release every LP premise from the multiplier's value part, changes nothing."""
    monkeypatch.setattr(MultiplierFree, "reads_solve", ())
    assert bind_gauge(MultiplierFree()).reads == ("init_std",)


def test_the_solve_probe_catches_a_wrong_solve_free_declaration(monkeypatch):
    """Planted: a probed gauge's recorded declaration (`PROBED_READS`) making its multiplier's reader solve-free, and a
    rule's lr declared so (`Reads.solve` False)."""
    monkeypatch.setattr(parameterization, "PROBED_READS", MappingProxyType({**PROBED_READS, MultiplierFree: ()}))
    d = derive_for(M.mlp(2), ADAM)
    free, wrong, _ = _solve_probe(d, MultiplierFree())
    assert {c for _, c in wrong} == {"init_std"} and wrong <= free
    monkeypatch.undo()
    free, wrong, _ = _solve_probe(d, MultiplierFree(), unread=("lr",))
    assert {c for _, c in wrong} == {"lr"} and wrong <= free


def test_a_gauge_the_probe_does_not_run_is_charged_in_full(adam_mlp):
    """A declaration holds only for a probed gauge's own multiplier: a subclass, an instance's override, an unprobed
    gauge's own declaration (here a wrong one: its multiplier reads sigma) and a duck-typed gauge are charged."""
    class Overriding(MultiplierFree):
        def multiplier(self, r):
            return ONE

    class Declaring(Gauge):
        reads_solve = ()

        def multiplier(self, r):
            return ONE if r.sigma is None else r.sigma + Mono.of(width=-1)
    d, _ = adam_mlp
    assert bind_gauge(Overriding()).reads == bind_gauge(Declaring()).reads == GAUGED
    assert bind_gauge(MultiplierFree()).reads == ("init_std",)
    overridden = MultiplierFree()
    overridden.multiplier = lambda r: r.sigma        # an instance's own multiplier
    assert bind_gauge(overridden).reads == GAUGED
    assert bind_gauge(SimpleNamespace(multiplier=lambda r: ONE, unit=False)).reads == GAUGED
    lp = verification.exists(d)
    for gauge in (Overriding(), Declaring()):
        for rule in parameterize(d, ADAM, gauge).values():
            assert all(set(lp.stated) <= set(rule.verification[c].value.stated)
                       for c in GAUGED if c in rule.verification)


def test_a_check_probed_whose_multiplier_is_replaced_on_the_class_is_charged_in_full(adam_mlp, monkeypatch):
    """The declaration is bound to the function the probe ran (`PROBED_MULTIPLIERS`), not to whatever the class holds:
    replaced there by one reading sigma, the multiplier is charged."""
    monkeypatch.setattr(MultiplierFree, "multiplier", lambda self, r: ONE if r.sigma is None else r.sigma)
    assert bind_gauge(MultiplierFree()).reads == GAUGED
    d, _ = adam_mlp
    lp = verification.exists(d)
    assert all(set(lp.stated) <= set(rule.verification["multiplier"].value.stated)
               for rule in parameterize(d, ADAM).values())


def _reading_mu(r):
    """A multiplier reading the solve (``r``'s update scale), dressed as the probed one: its ``__func__`` is
    `MultiplierFree.multiplier`."""
    return ONE if r.mu is None else r.mu


_reading_mu.__func__ = MultiplierFree.multiplier


def _spoofed() -> MultiplierFree:
    """An instance of a class whose metaclass makes it compare and hash as `MultiplierFree`."""
    class SpoofingMeta(type):
        def __eq__(cls, other):
            return other is MultiplierFree or type.__eq__(cls, other)

        def __hash__(cls):
            return hash(MultiplierFree)

    class Spoofed(MultiplierFree, metaclass=SpoofingMeta):
        multiplier = staticmethod(_reading_mu)
    assert Spoofed in PROBED_GAUGES and PROBED_READS[Spoofed] == ("init_std",)     # the spoof works on equality
    return Spoofed()


def _overridden() -> MultiplierFree:
    gauge = MultiplierFree()
    gauge.multiplier = _reading_mu      # an instance's own, its __func__ copied from the probed one
    return gauge


@pytest.mark.parametrize("make", [_overridden, _spoofed], ids=["copied_func", "spoofed_class"])
def test_a_gauge_dressed_as_a_probed_one_is_charged_in_full(adam_mlp, make):
    """Only the exact probed class (by identity) rendering by the probed function itself is honoured (`check_probed`):
    an instance override carrying the probed function as its ``__func__``, and a class whose metaclass makes it equal
    (and hash) to `MultiplierFree`, both reading the solve, are charged, and render by their own multiplier."""
    gauge = make()
    assert check_probed(gauge) is None and bind_gauge(gauge).reads == GAUGED
    assert check_probed(MultiplierFree()) is MultiplierFree                 # the clean case
    d, _ = adam_mlp
    lp = verification.exists(d)
    rules = parameterize(d, ADAM, gauge)
    assert all(rule.multiplier == _reading_mu(d.params[name]) for name, rule in rules.items() if name in d.params)
    assert all(set(lp.stated) <= set(rule.verification[c].value.stated)
               for rule in rules.values() for c in GAUGED if c in rule.verification)


@pytest.mark.parametrize("kind", PROBED_GAUGES, ids=lambda k: k.name)
def test_a_probed_gauge_whose_multiplier_reads_a_rebound_global_is_charged_in_full(adam_mlp, monkeypatch, kind):
    """The globals a probed multiplier names (`ONE`) are bound as imported (`PROBED_GLOBALS`): rebound, even to an
    equal value, the gauge is no longer the probed one and its gauged coefficients are charged."""
    from tensor_engine import parameterization
    assert check_probed(kind()) is kind                     # the clean case
    monkeypatch.setattr(parameterization, "ONE", Mono())
    assert parameterization.ONE == ONE and parameterization.ONE is not ONE
    assert check_probed(kind()) is None and bind_gauge(kind()).reads == GAUGED
    d, _ = adam_mlp
    lp = verification.exists(d)
    assert all(set(lp.stated) <= set(rule.verification[c].value.stated)
               for rule in parameterize(d, ADAM, kind()).values() for c in GAUGED if c in rule.verification)


def test_a_module_global_named_like_an_attribute_leaves_a_probed_gauge_probed(adam_mlp, monkeypatch):
    """`PROBED_GLOBALS` records the names a multiplier loads as globals, not every name its code holds: a module
    global ``sigma`` (an attribute `UnitInit`'s multiplier reads off its result) binds nothing it reads."""
    from tensor_engine import parameterization
    assert "sigma" in UnitInit.multiplier.__code__.co_names        # the name the old snapshot took for a global
    d, _ = adam_mlp
    clean = parameterize(d, ADAM, UnitInit())
    monkeypatch.setattr(parameterization, "sigma", None, raising=False)
    assert check_probed(UnitInit()) is UnitInit and bind_gauge(UnitInit()).reads == PROBED_READS[UnitInit]
    assert parameterize(d, ADAM, UnitInit()) == clean


def test_a_gauge_override_that_removes_itself_is_charged_as_it_rendered(adam_mlp):
    """An instance override reading the solve that deletes itself on its first call: the rendering decides the gauge
    once (`bind_gauge`: not probed, it had instance state) and carries that decision, so every rule renders by the
    override and every gauged coefficient is charged; nothing re-inspects the now clean instance."""
    gauge = MultiplierFree()

    def vanishing(r):
        vars(gauge).pop("multiplier", None)
        return ONE if r.mu is None else r.mu
    gauge.multiplier = vanishing
    d, _ = adam_mlp
    rules = parameterize(d, ADAM, gauge)
    assert not vars(gauge) and check_probed(gauge) is MultiplierFree         # clean now, probed if inspected afresh
    assert all(rules[name].multiplier == (ONE if r.mu is None else r.mu) for name, r in d.params.items())
    lp = verification.exists(d)
    assert all(set(lp.stated) <= set(rule.verification[c].value.stated)
               for rule in rules.values() for c in GAUGED if c in rule.verification)


class _Flipping(MultiplierFree):
    """A gauge whose `unit` reads False first and True after, counting its reads."""

    def __init__(self):
        self.reads = 0

    @property
    def unit(self):
        self.reads += 1
        return self.reads > 1


def test_a_gauge_s_unit_is_read_once_per_rendering_and_export(adam_mlp):
    """`Gauge.unit` decides whether a stepped rule's base lr and eps rest on the unit base ratios and the rules' unit
    flag: read once (`bind_gauge`) and carried through, so a gauge whose answer changes cannot render unit rules whose
    steps do not state the ratios; the export reads the rendered rules' flag, not the gauge."""
    d, _ = adam_mlp
    gauge = _Flipping()
    rules = parameterize(d, ADAM, gauge)
    assert gauge.reads == 1 and not any(rule.unit for rule in rules.values())
    exported = _Flipping()
    export_rules(d, rules, optimizer=ADAM, base_sizes={"width": 32}, gauge=exported)
    assert exported.reads == 1


@pytest.mark.parametrize("swap", ["code", "global"])
def test_code_run_after_binding_cannot_change_a_probed_multiplier(adam_mlp, monkeypatch, swap):
    """A probed gauge renders by a snapshot of the code and globals the probe ran (`PROBED_RENDERERS`): an optimizer
    hook run after the rendering bound its gauge that swaps the recorded function's code, or rebinds the `ONE` it
    reads, changes neither the rendered multiplier nor its probed (solve-free) attribution."""
    from tensor_engine import parameterization
    function, descriptors = PROBED_MULTIPLIERS[MultiplierFree], parameterization.update_descriptors

    def hook(*args, **kwargs):          # `update_descriptors` runs after `_rendered` binds its gauge
        if swap == "code":
            monkeypatch.setattr(function, "__code__", (lambda self, r: Mono.of(width=-1)).__code__)
        else:
            monkeypatch.setattr(parameterization, "ONE", Mono.of(width=-1))
        return descriptors(*args, **kwargs)
    monkeypatch.setattr(parameterization, "update_descriptors", hook)
    d, _ = adam_mlp
    rules = parameterize(d, ADAM)
    lp = verification.exists(d)
    assert lp.stated and all(rule.multiplier == ONE for rule in rules.values())
    assert not any(set(lp.stated) & set(rule.verification["multiplier"].value.stated) for rule in rules.values())


@pytest.mark.parametrize("forge", ["hand_built", "replaced"])
def test_a_forged_gauge_binding_is_refused(adam_mlp, forge):
    """A gauge binding is `bind_gauge`'s alone: one built by hand (a probed kind's solve-free declaration over a
    multiplier reading sigma) or a minted one with a field replaced (a unit gauge declared not unit, dropping its base
    ratios) is refused wherever a gauge goes: parameterize, export_rules and stored_tensors take a Gauge only, and the
    private renderings handed a binding (`_parameterize`, `_rendered`, export provenance's) take a minted one only."""
    from tensor_engine.precision.range import stored_tensors
    sigma = GaugeBinding(MultiplierFree, lambda r: ONE if r.sigma is None else r.sigma, ("init_std",), False)
    binding = (sigma if forge == "hand_built" else
               replace(bind_gauge(UnitInit()), unit=False))
    d, rules = adam_mlp
    for render in (lambda: parameterize(d, ADAM, binding), lambda: stored_tensors(d, ADAM, binding),
                   lambda: export_rules(d, rules, optimizer=ADAM, base_sizes={"width": 32}, gauge=binding),
                   lambda: _parameterize(d, ADAM, binding, None, "update", None),
                   lambda: _rendered(d, ADAM, binding, None, "update", None)):
        with pytest.raises(TypeError, match="a gauge is decided by bind_gauge alone"):
            render()
    minted = bind_gauge(MultiplierFree())       # the clean cases
    assert _parameterize(d, ADAM, minted, None, "update", None) == rules
    assert {name: rule.multiplier for name, rule in _rendered(d, ADAM, minted, None, "update", None)[1].items()} == {
        name: rule.multiplier for name, rule in rules.items()}


def test_export_rules_refuses_what_is_not_an_engine_optimizer(adam_mlp):
    """`export_rules` renders through `_parameterize`, which checks its inputs: a torch-style optimizer name is no
    descriptor (`parameterize`'s refusal, at the rendering both reach)."""
    d, rules = adam_mlp
    with pytest.raises(TypeError, match="the same engine optimizer descriptor"):
        export_rules(d, rules, optimizer="adam", base_sizes={"width": 32})


def test_claims_read_while_rendering_are_charged(monkeypatch):
    """`parameterize`'s own reads (the optimizer calculus, eps sizing) reach every coefficient reading the solve or a
    rendering computation, and no other."""
    from tensor_engine import parameterization
    from tensor_engine.claims.core import claims_computed
    d, seen, statuses = derive_for(M.mlp(2), ADAM), [], verification.statuses
    monkeypatch.setattr(parameterization, "statuses", lambda d, rules, read, reads: seen.append((set(read), reads)) or
                        statuses(d, rules, read, reads))
    with claims_computed() as read:
        rules = parameterize(d, ADAM)
    ((found, reads),) = seen
    rendering = {c for c in read - set(d.claims_read) if not verification.credited(c)}
    assert found == read and rendering
    charged = {(rendering <= set(v.value.uncredited), reads[n][c].solve or reads[n][c].rendering)
               for n, rule in rules.items() for c, v in rule.verification.items()}
    assert charged == {(True, True), (False, False)}


def test_a_replayed_rule_call_logs_its_computed_claims_in_another_block():
    """`rule_memo` replays a recorded call's coef / value reads (`Logs.computed`) into the block it is replayed in."""
    from tensor_engine import rule_memo
    from tensor_engine.claims import EQUICORRELATED_SUM
    from tensor_engine.claims.core import claims_computed
    with rule_memo.scope():
        rule_memo.once(("test",), (), lambda: EQUICORRELATED_SUM.coef(0, "effective"))
        with claims_computed() as replayed:
            rule_memo.once(("test",), (), lambda: None)
    assert EQUICORRELATED_SUM.name in replayed


def test_the_record_does_not_depend_on_what_ran_before(mlp):
    """A process-wide cache that swallowed a read would charge a later derivation with fewer claims."""
    derive_for(M.transformer(), ADAM)
    assert derive_for(M.mlp(2), SGD).claims_read == mlp[0].claims_read


def test_a_claim_without_a_credit_record_is_uncredited(mlp, monkeypatch):
    d, _ = mlp
    monkeypatch.setattr(verification, "BRIDGES", {})
    assert set(verification.verified(d).uncredited) >= d.claims_read


def _bare(graph, claims, stated=(), issues=()):
    return SimpleNamespace(source=graph, graph=graph, claims_read=frozenset(claims), stated=tuple(stated),
                           param_stated={}, unstepped={}, upstream=(), decided=(), unresolved=list(issues))


def test_proved_needs_every_link_credited_and_nothing_stated_or_unresolved(mlp, monkeypatch):
    d, _ = mlp
    monkeypatch.setattr(verification, "BRIDGES", {"a": "rule", "b": "conditional"})
    graph = d.source
    assert verification.verified(_bare(graph, {"a"})).level is Level.PROVED
    derived = verification.verified(_bare(graph, {"a", "b"}))
    assert derived.level is Level.DERIVED and derived.uncredited == ("b",)
    assert verification.verified(_bare(graph, {"a"}, stated=d.stated[:1])).level is Level.STATED
    unresolved = verification.verified(_bare(graph, {"a"}, issues=("violated: h is O(1)",)))
    assert unresolved.level is Level.STATED and unresolved.issues == ("violated: h is O(1)",)


def test_an_op_kind_declaring_no_claim_is_an_uncredited_link(monkeypatch):
    graph = M.deep_transformer()
    monkeypatch.setattr(verification, "BRIDGES", {})
    found = verification.verified(_bare(graph, ()))
    assert "stream rules" in found.uncredited and found.level is Level.DERIVED


def test_an_undetermined_coefficient_is_undetermined_whatever_it_reads(mlp):
    d, rules = mlp
    rule = replace(rules["W_h1"], lr=Undetermined("a test"))
    found = verification.statuses(d, {"W_h1": rule}, (), _reads(d))["W_h1"]
    assert found["lr"].level is Level.UNDETERMINED and found["init_std"].level is Level.STATED


def test_a_miss_fails_every_determined_coefficient(mlp):
    """Every row reads the scales upstream and the LP couples them: a miss implicates every coefficient."""
    _, rules = mlp
    undetermined = {**rules, "W_h1": replace(rules["W_h1"], verification={
        **rules["W_h1"].verification, "lr": replace(rules["W_h1"].verification["lr"], level=Level.UNDETERMINED)})}
    out = verification.failed(undetermined, ["param W_out: off"])
    assert {(n, c): v.level for n, r in out.items() for c, v in r.verification.items() if v.level is not
            Level.CONFORMANCE_FAILED} == {("W_h1", "lr"): Level.UNDETERMINED}
    assert all(v.misses == ("param W_out: off",) for r in out.values() for v in r.verification.values())
    assert verification.failed(rules, []) == rules


def test_executed_misses_are_the_failing_checks_of_a_run():
    checks = [validate.Check(q, name, 0.0, measured, 0.01, 8)
              for q, name, measured in (("delta", "W_out", 1.0), ("param", "W_out", 1.0), ("delta", "h", 0.0))]
    found = validate.misses(checks, 0.25)
    assert len(found) == 2 and {line.split()[0] for line in found} == {"delta", "param"}


def test_lint_reports_the_coefficients_a_conformance_run_fails(mlp):
    d, rules = mlp
    found = lint(d.source, SGD, derivation=d, conformance=["param W_out: off"])
    assert [(set(f.params), f.reason) for f in found if f.kind == "conformance"] == [(set(rules), "param W_out: off")]


def test_a_listed_release_miss_fails_its_coefficients(mlp, monkeypatch):
    _, rules = mlp
    model = known_misses.RELEASE_MODELS[0]
    monkeypatch.setattr(known_misses, "MISSES", (known_misses.Miss("g", "k", "1.3x", "undiagnosed", "todo",
                                                                   model=model),))
    out = verification.failed(rules, known_misses.model_misses(model))
    assert {v.level for r in out.values() for v in r.verification.values()} == {Level.CONFORMANCE_FAILED}
    assert verification.failed(rules, known_misses.model_misses(known_misses.RELEASE_MODELS[1])) == rules


def test_the_status_survives_the_json_export_and_is_never_upgraded_there(mlp):
    d, rules = mlp
    failed = verification.failed(rules, ["delta h1: off"])
    loaded = load_rules(export_rules(d, failed, optimizer=SGD, base_sizes={"width": 32}))
    assert {n: r.verification for n, r in loaded.rules.items()} == {n: r.verification for n, r in failed.items()}
    attention = derive_for(M.attention_block(), ADAM)       # derives a score factor
    data = export_rules(attention, verification.failed(parameterize(attention, ADAM), ["delta scores: off"]),
                        optimizer=ADAM, base_sizes={"width": 16, "seq": 8, "heads": 2})
    assert data["factors"] and {f["level"] for f in data["factors"].values()} == {"conformance-failed"}
    upgraded = {**rules, "W_out": replace(rules["W_out"], verification={
        c: replace(v, level=Level.PROVED) for c, v in rules["W_out"].verification.items()})}
    with pytest.raises(ValueError, match="not the rendered one"):
        export_rules(d, upgraded, optimizer=SGD, base_sizes={"width": 32})


def test_the_summary_counts_every_coefficient_once(mlp):
    _, rules = mlp
    found = dict(reversed(part.split(" ", 1)) for part in verification.counts(rules).split(", "))
    assert list(found) == [level.value for level in reversed(Level)]
    assert sum(map(int, found.values())) == sum(len(r.verification) for r in rules.values())


def test_the_summary_names_the_parameters_at_each_level(mlp):
    _, rules = mlp
    undetermined = {**rules, "W_h1": replace(rules["W_h1"], verification={
        **rules["W_h1"].verification, "lr": replace(rules["W_h1"].verification["lr"], level=Level.UNDETERMINED)})}
    lines = verification.summary(undetermined).splitlines()
    assert lines[:2] == [verification.counts(undetermined), verification.parts(undetermined)]
    w_h1 = "W_h1 [" + " ".join(c for c in rules["W_h1"].verification if c != "lr") + "]"
    assert lines[2:] == [f"stated: {', '.join(w_h1 if n == 'W_h1' else n for n in rules)}", "undetermined: W_h1 [lr]"]


def test_the_summary_counts_each_value_part_once_and_the_shared_existence(adam_mlp):
    d, rules = adam_mlp
    value, shared = verification.parts(rules).removeprefix("value given success: ").split("; derivation exists: ")
    found = dict(reversed(part.split(" ", 1)) for part in value.split(", "))
    assert list(found) == ["proved", "derived", "stated"] and int(found["proved"]) and int(found["stated"])
    assert sum(map(int, found.values())) == sum(len(r.verification) for r in rules.values())
    lp = verification.exists(d)
    assert shared == (f"stated ({len(lp.stated)} assumptions, {len(lp.uncredited)} uncredited claims, "
                      f"{len(lp.issues)} issues)")
