"""Frozen (non-trained) parameters, `Param.trainable`: no update, no lr, no optimizer group."""
from dataclasses import replace

import pytest
import torch
import torch.nn as nn

from tensor_engine.parameterization import COEFFICIENTS, coefficient_premises
from tensor_engine.objectives import CROSS_ENTROPY
from tensor_engine import ADAM, MUON, SGD, Assumptions, Graph, Mono, derive, derive_for, parameterize
from tensor_engine.codegen import generate
from tensor_engine.frontend import trace
from tensor_engine import solve
from tensor_engine.solve import DerivationError
from tensor_engine.torch_bridge import param_groups
from tensor_engine.torch_model import GraphModel, Shape
from tensor_engine.tp.compare import compare

from tensor_engine.model_zoo.models import mlp, multi_stream, parallel_block, readout_into_stack, tied_roundtrip
from tests.models_pretrained import pretrained_deep

n = Mono.of


def two_layer(frozen=()) -> Graph:
    """x (fixed) -> W_in -> relu -> W_out (fixed): an embedding-like and a readout-like matrix."""
    g = Graph()
    d_in, hidden, d_out = g.dim("in"), g.dim("hidden", width=1), g.dim("out")
    h = g.act(g.linear(g.input("x", d_in), hidden, "W_in"), "relu", name="h")
    g.loss(g.linear(h, d_out, "W_out"))
    g.freeze(*frozen)
    return g


def lora(frozen=("W_in", "W", "W_out")) -> Graph:
    """A frozen base W (hidden x hidden) plus a zero-init adapter B A of fixed rank, between a frozen input
    matrix and a frozen readout."""
    g = Graph()
    d_in, hidden, rank, d_out = g.dim("in"), g.dim("hidden", width=1), g.dim("rank"), g.dim("out")
    h = g.act(g.linear(g.input("x", d_in), hidden, "W_in"), "relu", name="h")
    adapter = g.linear(g.linear(h, rank, "A"), hidden, "B", zero_init=True)
    y = g.act(g.add(g.linear(h, hidden, "W"), adapter, "sum"), "relu", name="y")
    g.loss(g.linear(y, d_out, "W_out"))
    g.freeze(*frozen)
    return g


def test_frozen_readout_changes_only_through_its_init_part():
    d = derive_for(two_layer(frozen=("W_out",)), ADAM)
    out = d.params["W_out"]
    assert d.issues == [] and out.mu is None and out.sigma == n(width=-1)
    # the logits' change is W_out's random part on the hidden change (spectral gain n): no update of its own
    logits = d.graph.loss_inputs[0].name
    assert d.delta[logits] == out.sigma + n(width=1) + d.delta["h"] == Mono()
    assert out.grad == Mono()                               # its gradient is still reported


def test_a_frozen_input_matrix_frees_the_next_init():
    trained = derive_for(two_layer(), ADAM)
    frozen = derive_for(two_layer(frozen=("W_in",)), ADAM)
    assert trained.params["W_out"].sigma == n(width=-1)    # the hidden layer changes by O(1): muP's 1/n readout
    assert frozen.delta["h"] is None                       # nothing upstream moves
    assert frozen.params["W_out"].sigma == n(width="-1/2")  # so the readout keeps its CLT init
    assert frozen.params["W_out"].mu == trained.params["W_out"].mu == n(width=-1)


@pytest.mark.parametrize("frozen", ["W_h1", "W_out"])
def test_engine_agrees_with_the_tp_limit(frozen):
    """The infinite-width limit never steps a frozen parameter; every forward / change / gradient / update order
    of the engine's derivation matches it."""
    g = mlp(depth=3, act="tanh")
    g.freeze(frozen)
    d = derive_for(g, ADAM)
    rows = compare(g, d, parameterize(d, ADAM), ADAM, {"in": 8, "hidden": 16, "out": 8},
                   torch.tensor([[0], [3], [5], [6]]), torch.tensor([[1], [2], [4], [7]]), virtual=64, sample=256)
    assert [str(r) for r in rows if r.verdict != "agree" and r.name != "x"] == []


def test_lora_adapters_get_rules():
    d = derive_for(lora(), ADAM)
    assert d.issues == []
    assert all(d.params[p].mu is None for p in ("W_in", "W", "W_out"))
    assert (d.params["A"].sigma, d.params["A"].mu) == (n(width="-1/2"), n(width=-1))
    assert (d.params["B"].sigma, d.params["B"].mu) == (None, Mono())
    rules = parameterize(d, ADAM)
    assert (rules["A"].lr, rules["B"].lr) == (n(width=-1), Mono())    # LoRA+'s Adam rates


def test_parameterize_gives_frozen_parameters_no_optimizer_hyperparameters():
    rules = parameterize(derive_for(lora(), ADAM), ADAM)
    r = rules["W"]
    assert (r.lr, r.eps, r.weight_decay, r.one_minus_beta1, r.one_minus_beta2) == (None,) * 5
    assert r.init_std == n(width="-1/2") and r.multiplier == Mono()


def _model() -> GraphModel:
    g = lora()
    d = derive_for(g, ADAM)
    return GraphModel(g, d, parameterize(d, ADAM), Shape({"in": 4, "hidden": 8, "rank": 2, "out": 3}, {"width": 1.0}, {}))


def test_graph_model_freezes_and_param_groups_skip_frozen():
    model = _model()
    assert {k for k, p in model.params.items() if p.requires_grad} == {"A__0", "B__0"}
    groups = param_groups(model.params, model.rules, {"width": 1.0}, 1e-3, 1e-8,
                          engine_name=lambda k: k.rsplit("__", 1)[0], base_betas=(0.9, 0.99), stock=True)
    assert [g["name"] for g in groups] == ["A__0", "B__0"]
    # the engine flag alone (lr None) also excludes a parameter that requires grad
    params = {k: nn.Parameter(p.detach().clone()) for k, p in model.params.items()}
    groups = param_groups(params, model.rules, {"width": 1.0}, 1e-3, 1e-8, engine_name=lambda k: k.rsplit("__", 1)[0],
                          base_betas=(0.9, 0.99), stock=True)
    assert [g["name"] for g in groups] == ["A__0", "B__0"]


class Frozen(nn.Module):
    def __init__(self, width: int):
        super().__init__()
        self.fc1, self.fc2 = nn.Linear(8, width), nn.Linear(width, 4)
        nn.init.zeros_(self.fc2.bias)
        self.fc1.requires_grad_(False)          # weight and (random) bias frozen
        self.fc2.bias.requires_grad_(False)     # frozen and zero: adds nothing

    def forward(self, x):
        return self.fc2(torch.relu(self.fc1(x)))


def test_frontend_reads_requires_grad():
    t = trace(Frozen, lambda m: (torch.randn(2, 8),), (16, 32), {"x": "BF"})
    trainable = {name: p.trainable for name, p in t.graph.params.items()}
    assert trainable == {"fc1.weight": False, "fc1.bias": False, "fc2.weight": True}
    rules = parameterize(derive_for(t.graph, ADAM), ADAM)
    model = Frozen(32)
    t.init_(model, rules, {"width": 32})                                       # the dropped zero bias stays zero
    assert torch.all(model.fc2.bias == 0)
    assert [g["name"] for g in t.param_groups(model, rules, {"width": 32}, 1e-3, 1e-8,
                                              base_betas=(0.9, 0.99), reference=t.bases, stock=True)] == ["fc2.weight"]


def test_frozen_zero_init_is_an_error():
    g = lora(frozen=("W_in", "B"))
    with pytest.raises(DerivationError, match="identically zero"):
        derive_for(g, ADAM)


# ----- pretrained frozen parameters: `Graph.freeze(pretrained=...)` ------------------------------------------------

def adapter_stack(pretrained) -> Graph:
    """A residual stack (one representative block) of tanh(W_up + B_up A_up) -> W_down + B_down A_down between a frozen
    embedding and a frozen unembedding; the base frozen as ``pretrained`` (`Graph.freeze`)."""
    g = Graph()
    vocab, d, rank = g.dim("vocab"), g.dim("d_model", width=1), g.dim("rank")

    def adapted(x, name):
        a = g.linear(x, rank, name + "_A")
        return g.add(g.linear(x, d, name), g.linear(a, d, name + "_B", zero_init=True), name + "_sum")

    h = g.stream(g.linear(g.input("tokens", vocab), d, "embed"), "stream", depth=Mono.of(depth=1))
    u = g.act(adapted(g.norm(h, "ln", gain=False), "W_up"), "tanh", name="u")
    h = g.residual(h, adapted(u, "W_down"), "res", scale=Mono.of(depth=-1))
    g.loss(g.linear(g.norm(h, "ln_f", gain=False), vocab, "unembed"))
    g.freeze("embed", "W_up", "W_down", "unembed", pretrained=pretrained)
    return g


def test_freeze_records_pretraining():
    g = two_layer()
    g.freeze("W_out", pretrained=True)
    g.freeze("W_in", pretrained=False)            # False: a fresh frozen init, as no argument
    assert (g.params["W_out"].trainable, g.params["W_out"].pretrained) == (False, True)
    assert (g.params["W_in"].trainable, g.params["W_in"].pretrained) == (False, None)


def test_pretrained_parameters_take_their_trained_init_and_grown_part():
    """sigma and grown = mu are read off the graph with the pretrained parameters trained; the rest is re-derived."""
    trained = derive_for(lora(frozen=()), ADAM)
    g = lora(frozen=())
    g.freeze("W_in", "W", "W_out", pretrained=True)
    d = derive_for(g, ADAM)
    assert d.issues == []
    for name in ("W_in", "W", "W_out"):
        assert d.pretraining[name] == (trained.params[name].sigma, trained.params[name].mu)
        assert (d.params[name].sigma, d.params[name].mu) == (trained.params[name].sigma, None)
    assert parameterize(d, ADAM)["W"].lr is None


def test_a_gradient_free_pretrained_parameter_was_never_trained():
    """Behind a stop-gradient a parameter gets no step even when trainable: pretraining never trained it."""
    g = Graph()
    d = g.dim("d", width=1)
    h = g.stop_gradient(g.linear(g.input("x", d, encoding="dense"), d, "W_cut"), "h_cut")
    g.loss(g.linear(g.linear(h, d, "W"), d, "W_out"), CROSS_ENTROPY)
    g.freeze("W_cut", pretrained=True)
    # cut by the structure alone, so decided rather than stated: the message names the cut
    message = (r"pretrained W_cut: trainable but unstepped \(its gradient is cut by the graph's structure\): "
               "pretraining never")
    with pytest.raises(DerivationError, match=message):
        derive_for(g, ADAM)


def test_a_pretrained_zero_init_readout_acts_through_its_grown_part():
    g = two_layer()
    g.params["W_out"].zero_init = True
    g.freeze("W_out", pretrained=True)
    d = derive_for(g, ADAM)
    assert d.issues == [] and d.pretraining["W_out"] == (None, n(width=-1))
    logits = d.graph.loss_inputs[0].name
    assert d.forward[logits] == Mono()            # grown n^-1, aligned over n: O(1) logits
    assert d.delta[logits] == Mono()              # the grown part on the hidden change, aligned
    assert d.grad["h"] == n(width=-1)             # the backward signal passes through the grown part only
    fresh = two_layer()
    fresh.params["W_out"].zero_init = True
    fresh.freeze("W_out")
    with pytest.raises(DerivationError, match="identically zero"):
        derive_for(fresh, ADAM)


def test_pretrained_with_another_optimizer():
    """``pretrained=<optimizer>``: the grown part is the update scale under the optimizer it was trained with."""
    from tensor_engine import MUON
    for how, opt in ((True, MUON), (ADAM, ADAM)):
        g = lora(frozen=())
        g.freeze("W_in", "W", "W_out", pretrained=how)
        d = derive_for(g, MUON)
        assert d.pretraining["W"][1] == derive_for(lora(frozen=()), opt).params["W"].mu
    assert derive_for(lora(frozen=()), MUON).params["W"].mu != derive_for(lora(frozen=()), ADAM).params["W"].mu


def test_a_pretraining_run_applies_its_own_optimizer_s_defaults_to_the_caller_s_assumptions():
    """SGD reads no stream at its start's change (`_for` sets ``grown_starts=()``); a block pretrained with Adam is
    derived from the caller's assumptions under Adam's defaults, so its run reads the stream at the change its start
    grows to, as derive_for(..., ADAM) does, and the downstream solve takes that run's scales."""
    graph = readout_into_stack(final_norm=True)
    graph.freeze("mid.up", "mid.down", pretrained=ADAM)
    d = derive_for(graph, SGD)
    (run,) = d.upstream
    adam = derive_for(readout_into_stack(final_norm=True), ADAM)
    assert run.assumptions.grown_starts == adam.assumptions.grown_starts == ("mid",)
    for name in ("mid.up", "mid.down"):
        trained = adam.params[name]
        assert (run.params[name].sigma, run.params[name].mu) == (trained.sigma, trained.mu)
        assert d.given_inits.get(name) == trained.sigma and d.scales[name].grown == trained.mu


def _pretrained_but(build, *kept):
    """``build()`` with every parameter but ``kept`` frozen pretrained with the optimizer derived for."""
    graph = build()
    graph.freeze(*[name for name in graph.params if name not in kept], pretrained=True)
    return graph


@pytest.mark.parametrize("build, names", [(parallel_block, ("W_k", "W_v")), (multi_stream, ("W_post0",))],
                         ids=["parallel_block", "multi_stream"])
def test_derive_and_derive_for_resolve_a_pretraining_run_on_the_copy_it_trains(build, names):
    """Both paths give the pretraining run the caller's unresolved assumptions, resolved on the copy it trains (there
    the replicated reads are common copies of a trained weight): the pretrained inits agree, and are what the fully
    trainable graph derives."""
    full = derive(build())
    optimizers = (SGD, ADAM, MUON) if build is parallel_block else (ADAM,)
    for d in (derive(_pretrained_but(build, "embed")), *(derive_for(_pretrained_but(build, "embed"), optimizer)
                                                         for optimizer in optimizers)):
        assert {name: d.given_inits[name] for name in names} == {name: full.params[name].sigma for name in names}


def _scales(d):
    return {name: (r.sigma, r.mu) for name, r in d.params.items()}, d.given_inits, d.scales


def _rederivations(build, optimizer):
    """A derivation of ``build()`` (`derive` if ``optimizer`` is None) and its re-derivations from its recorded
    assumptions (`Derivation.pretrain`) and, as the consumers re-derive (`rescaling`, `uniqueness`, `depth_law`,
    `rules_data._provenance`), from its resolved ones with that record."""
    if optimizer is None:
        d = derive(build())
        return d, (derive(d.source, d.pretrain.assumptions, *d.derived_with), solve._rederive(d, d.assumptions))
    d = derive_for(build(), optimizer)
    return d, (derive_for(d.source, optimizer, d.pretrain.assumptions, *d.derived_with),
               solve._rederive(d, d.assumptions, optimizer, for_optimizer=True))


@pytest.mark.parametrize("build, optimizer", [
    (lambda: _pretrained_but(parallel_block, "embed"), None), (lambda: _pretrained_but(parallel_block, "embed"), ADAM),
    (lambda: _pretrained_but(multi_stream, "embed"), None), (lambda: mlp(2), None), (lambda: mlp(2), ADAM)],
    ids=["parallel_block", "parallel_block-adam", "multi_stream", "mlp", "mlp-adam"])
def test_re_deriving_a_derivation_reproduces_it(build, optimizer):
    """A pretraining run resolves only what the caller left unresolved: a re-derivation from the derivation's resolved
    assumptions alone would pass the outer graph's values into the copy; from the recorded ones it reproduces it."""
    d, again = _rederivations(build, optimizer)
    assert all(_scales(found) == _scales(d) for found in again)


INIT_COHERENT_K_REP = "assumption:init_coherent:k_rep"


def _one_ablation(monkeypatch, label):
    """`rules_data._ablations` restricted to ``label``, in the derivation and its pretraining runs alike."""
    from tensor_engine import rules_data
    every = rules_data._ablations
    monkeypatch.setattr(rules_data, "_ablations", lambda d: [(k, a) for k, a in every(d) if k == label])


def test_provenance_applies_an_ablation_in_the_pretraining_runs_too(monkeypatch):
    """The frozen W_q's init is the pretraining run's: toggling k_rep's init coherence there moves it, so its
    provenance names the knob (never [] for a coefficient that rests on it)."""
    from tensor_engine.parameterization import MultiplierFree
    from tensor_engine.rules_data import _provenance
    d = derive_for(_pretrained_but(parallel_block, "embed"), ADAM)
    _one_ablation(monkeypatch, INIT_COHERENT_K_REP)
    found = _provenance(d, parameterize(d, ADAM), ADAM, MultiplierFree(), None, "update", None).depends_on
    assert "assumption:init_coherent" in found["W_q"]["init_std"]


def _sgd_pretrained_mlp():
    """The MLP with all but its first layer pretrained with SGD, derived under Adam, and its one pretraining run."""
    graph = mlp(2, zero_bias=False)
    graph.freeze(*[name for name in graph.params if name not in ("W_in", "b_in")], pretrained=SGD)
    d = derive_for(graph, ADAM)
    ((key, run),) = solve._pretraining_runs(d)
    return d, key, run


def test_provenance_applies_a_knob_only_a_pretraining_run_has(monkeypatch):
    """A block pretrained with SGD under Adam: its run has structure alternatives the derivation has not (`sign` for
    W_in, which the derivation steps aligned), which provenance ablates in the run's solve. No test model has a run-only
    knob that moves a rendered coefficient (here they move the run at most): provenance naming one is not exercised."""
    from tensor_engine import rules_data
    from tensor_engine.parameterization import MultiplierFree
    d, key, run = _sgd_pretrained_mlp()
    only = sorted(set(dict(rules_data._ablations(run))) - set(dict(rules_data._ablations(d))))
    assert "assumption:structures:W_in:sign" in only
    _one_ablation(monkeypatch, "assumption:structures:W_in:sign")
    tried, rederive = [], rules_data._rederive
    monkeypatch.setattr(rules_data, "_rederive", lambda *args, **kwargs: tried.append(
        (kwargs.get("runs"), rederive(*args, **kwargs))) or tried[-1][1])
    rules_data._provenance(d, parameterize(d, ADAM), ADAM, MultiplierFree(), None, "update", None)
    ((runs, ablated),) = tried[1:]          # after the baseline's own re-derivation
    assert set(runs) == {key} and dict(ablated.upstream[0].assumptions.structures)["W_in"] == "sign"


def test_provenance_of_a_pretraining_run_replays_the_optimizer_it_ran_under(monkeypatch):
    """The SGD run of an Adam derivation, exported on its own under SGD: its record names the optimizer its solve ran
    under (SGD), apart from the outermost one its nested ``pretrained=True`` weights would train with (Adam), so the
    baseline and the alternatives are derived under SGD and the export renders."""
    from tensor_engine import rules_data
    from tensor_engine.rules_data import export_rules
    _, _, run = _sgd_pretrained_mlp()
    _one_ablation(monkeypatch, "assumption:structures:W_in:sign")
    seen, rederive = [], rules_data._rederive
    monkeypatch.setattr(rules_data, "_rederive", lambda d, a, optimizer=None, **kwargs: seen.append(optimizer) or
                        rederive(d, a, optimizer, **kwargs))
    data = export_rules(run, parameterize(run, SGD), optimizer=SGD, base_sizes={"width": 32}, include_provenance=True)
    # the baseline and the one alternative (the run's optimizer is the graph copy's, equal to SGD)
    assert len(seen) == 2 and all(optimizer == SGD for optimizer in seen)
    assert "baseline" not in data["provenance"]["requires"]
    assert run.pretrain.optimizer == SGD and run.pretrain.outermost is ADAM


def test_a_diagnostic_only_a_pretraining_run_s_alternative_has_fails_the_alternative(monkeypatch):
    """Planted: a run-only knob's alternative exports as the derivation does but its pretraining run carries a
    `NotMaximal` warning the derivation's run lacks (which no exported `exists` issue shows): the alternative is not
    derived cleanly, so the knob is in `requires` and every entry rests on it, none saying whether it moves."""
    import copy
    from tensor_engine import rules_data
    from tensor_engine.assumptions import NotMaximal
    from tensor_engine.parameterization import MultiplierFree
    d, key, _ = _sgd_pretrained_mlp()
    label = "assumption:structures:W_in:sign"
    _one_ablation(monkeypatch, label)
    calls, rederive = [], rules_data._rederive

    def warned(*args, **kwargs):
        if not calls:               # the baseline's own re-derivation
            calls.append(rederive(*args, **kwargs))
            return calls[0]
        ablated, warned_run = copy.copy(calls[0]), copy.copy(calls[0].upstream[0])
        warned_run.issues = [*warned_run.issues, NotMaximal("planted", ("W_h1",), "planted fix")]
        ablated.upstream = (warned_run,)
        return ablated
    monkeypatch.setattr(rules_data, "_rederive", warned)
    rules = parameterize(d, ADAM)
    charges = rules_data._provenance(d, rules, ADAM, MultiplierFree(), None, "update", None)
    assert charges.requires == {label: [f"pretraining run {list(key)}: planted"]}
    assert all(charges.depends_on[name][c] == ("assumption:structures",) for name in rules for c in COEFFICIENTS)
    assert all(charges.moves[name][c] == ("not computed: assumption:structures",) for name in rules
               for c in COEFFICIENTS)


def test_a_diagnostic_an_alternative_removes_from_a_pretraining_run_is_charged(monkeypatch):
    """Planted: the derivation's pretraining run carries a `NotMaximal` warning (no exported issue) that a run-only
    knob's alternative, otherwise exporting as the derivation does, lacks: what every coefficient rests on changed, so
    every entry depends on the knob; no value or status moved, so none moves by it, and the alternative did not fail."""
    import copy
    from tensor_engine import rules_data
    from tensor_engine.assumptions import NotMaximal
    from tensor_engine.parameterization import MultiplierFree
    d, _, run = _sgd_pretrained_mlp()
    label = "assumption:structures:W_in:sign"
    _one_ablation(monkeypatch, label)
    calls, rederive = [], rules_data._rederive

    def clean(*args, **kwargs):
        if not calls:               # the baseline's own re-derivation, then the alternative: the same, warning-free
            calls.append(rederive(*args, **kwargs))
        return copy.copy(calls[0])
    monkeypatch.setattr(rules_data, "_rederive", clean)
    run.issues.append(NotMaximal("planted", ("W_h1",), "planted fix"))
    rules = parameterize(d, ADAM)
    charges = rules_data._provenance(d, rules, ADAM, MultiplierFree(), None, "update", None)
    assert label not in charges.requires
    assert all(charges.depends_on[name][c] == ("assumption:structures",) and charges.moves[name][c] == ()
               for name in rules for c in COEFFICIENTS)


def test_provenance_replays_the_inferred_grown_starts(monkeypatch):
    """SGD infers no stream read at its start's change (the caller left `grown_starts` None) and says which it does not
    read so; the baseline, re-derived from the resolved assumptions (grown_starts ()), replays that inference and its
    statement, so the export is computed."""
    from tensor_engine import rules_data
    from tensor_engine.parameterization import MultiplierFree
    d = derive_for(readout_into_stack(final_norm=True), SGD)
    assert d.assumptions.grown_starts == () and any(s.name == "streams not read at their start's change"
                                                   for s in d.stated)
    _one_ablation(monkeypatch, next(label for label, _ in rules_data._ablations(d)))
    rules = parameterize(d, SGD)
    charges = rules_data._provenance(d, rules, SGD, MultiplierFree(), None, "update", None)
    assert "baseline" not in charges.requires
    assert not any(labels[:1] and labels[0].startswith("not computed") for by in charges.depends_on.values()
                   for labels in by.values())


def test_a_pretraining_run_override_reaches_its_solve():
    """A run's resolved assumptions given as an override (`Pretrain.runs`) are its solve's: no optimizer default is
    applied over them (`_for`'s fields: structures, update ranks, fraction steps and weight reads; grown starts it only
    fills where unset). W_h1 trained flat in the run changes its trained scale, and so its grown part downstream."""
    from tensor_engine import LAMB
    from tensor_engine.rules_data import _ablations
    d, key, run = _sgd_pretrained_mlp()
    flat = dict(_ablations(run))["assumption:structures:W_h1:flat"]
    ablated = solve._rederive(d, d.assumptions, ADAM, runs={key: flat})
    (moved,) = ablated.upstream
    assert dict(moved.assumptions.structures)["W_h1"] == "flat"
    assert moved.params["W_h1"].mu != run.params["W_h1"].mu and ablated.scales["W_h1"] != d.scales["W_h1"]
    lamb = solve._for(run.source, LAMB, run.assumptions)
    given = replace(run.assumptions, structures=solve._for(run.source, MUON, run.assumptions).structures,
                    update_ranks=(("W_h1", Mono()),), fraction_steps=lamb.fraction_steps,
                    weight_reads=lamb.weight_reads)
    (kept,) = solve._rederive(d, d.assumptions, ADAM, runs={key: given}).upstream
    fields = ("structures", "update_ranks", "fraction_steps", "weight_reads")
    assert all(getattr(given, f) != getattr(run.assumptions, f) for f in fields)        # each would be overwritten
    assert {f: getattr(kept.assumptions, f) for f in fields} == {f: getattr(given, f) for f in fields}


def _statements(d) -> dict[str, str]:
    return {s.name: s.statement for s in d.stated}


def test_a_run_override_keeps_the_shares_the_run_derived_stated_as_derived():
    """tied_roundtrip's pretraining run derives a built share below 1 (R's, n^-1/2): an override of its own resolved
    assumptions (`_shares_rederived`) derives it again, so the run reproduces with the share stated derived; pinned,
    the same shares would be restated as given."""
    d = derive_for(_pretrained_but(tied_roundtrip, "V0"), ADAM)
    ((key, run),) = solve._pretraining_runs(d)
    assert dict(run.assumptions.propagation.shares)["R"] == Mono.of(width="-1/2")
    override = solve._shares_rederived(run, run.assumptions)
    (again,) = solve._rederive(d, d.assumptions, ADAM, runs={key: override}).upstream
    assert _scales(again) == _scales(run) and _statements(again) == _statements(run)
    assert "fixed points, or bounds, of the shares they imply" in _statements(run)[solve.NESTED_BUILT_SHARE]
    (pinned,) = solve._rederive(d, d.assumptions, ADAM, runs={key: run.assumptions}).upstream
    assert "given (`Assumptions.propagation`" in _statements(pinned)[solve.NESTED_BUILT_SHARE]


def test_a_re_derivation_states_what_the_derivation_did():
    """Re-derived from its resolved assumptions with its derived shares derived again (`_shares_rederived`), the
    derivation reproduces its scales and statements. Pinned, the shares are given, so the held inits' float is no
    longer unprovable for derived shares and certifies `embed`'s: the pinned re-derivation states less than the
    derivation did ('embed' leaves the inits held on joint rays), a claim the derivation itself does not make."""
    d = derive_for(pretrained_deep(), ADAM)
    again = solve._rederive(d, solve._shares_rederived(d, d.assumptions), ADAM, for_optimizer=True)
    assert _scales(again) == _scales(d) and _statements(again) == _statements(d)
    def held(found):
        return _statements(found)[solve.HELD_INITS].split(":")[0].split(", ")
    assert "embed" in held(d)
    assert "embed" not in held(solve._rederive(d, d.assumptions, ADAM, for_optimizer=True))


@pytest.mark.parametrize("pretrained", [False, True], ids=["unfrozen", "pretrained"])
def test_provenance_names_a_knob_moving_a_derived_share(monkeypatch, pretrained):
    """tied_roundtrip derives R's built share n^-1/2: W updating independently makes it 1, which moves R's init (and,
    trained, V1's eps). Provenance derives the shares again under the ablation (`_shares_rederived`), so it names the
    knob; held, the share would not move and the coefficient would read as resting on less."""
    from tensor_engine.parameterization import MultiplierFree
    from tensor_engine.rules_data import _provenance
    graph = _pretrained_but(tied_roundtrip, "V0") if pretrained else tied_roundtrip()
    d = derive_for(graph, ADAM)
    _one_ablation(monkeypatch, "assumption:structures:W:independent")
    found = _provenance(d, parameterize(d, ADAM), ADAM, MultiplierFree(), None, "update", None).depends_on
    assert "assumption:structures" in found["R"]["init_std"]
    assert pretrained or "assumption:structures" in found["V1"]["eps"]


@pytest.mark.parametrize("pretrained", [False, True], ids=["trained", "pretrained"])
def test_tied_roundtrip_s_provenance_is_pinned(pretrained):
    """tied_roundtrip, trained or pretrained but for V0: `structures` (W's update structure, in the pretraining run when
    pretrained) moves R's init, `copy_common` only what every coefficient rests on; W's and R's init coherence are not
    derived (`requires`)."""
    from tests.test_rules_data import PROPAGATION, STRUCTURES, pinned_charges
    from tensor_engine.rules_data import export_rules
    graph = _pretrained_but(tied_roundtrip, "V0") if pretrained else tied_roundtrip()
    d = derive_for(graph, ADAM)
    data = export_rules(d, parameterize(d, ADAM), optimizer=ADAM, base_sizes={"width": 32}, include_provenance=True)
    assert set(data["provenance"]["requires"]) == {"assumption:init_coherent:W", "assumption:init_coherent:R"}
    both = {PROPAGATION, STRUCTURES}
    moving = {("W", "init_std"): {PROPAGATION}, ("R", "init_std"): both}
    if not pretrained:
        moving |= {("W", "lr"): {STRUCTURES}, ("W", "eps"): {PROPAGATION}, ("W", "weight_decay"): {STRUCTURES},
                   ("V1", "eps"): both, ("R", "lr"): both, ("R", "eps"): {PROPAGATION}, ("R", "weight_decay"): both}
    pinned_charges(data, moving, "assumption:init_coherent")
    entry = data["parameters"]["R"]["entries"]["init_std"]
    assert "assumption:copy_common" in entry["depends_on"] and "assumption:copy_common" not in entry["moves"]


def test_an_alternative_not_derived_cleanly_is_rested_on_by_every_coefficient(monkeypatch):
    """parallel_block's k_rep ablation (shares derived again) has unmet desiderata: its reason is recorded and every
    coefficient rests on the knob, none read as not resting on it."""
    from tensor_engine.parameterization import MultiplierFree
    from tensor_engine.rules_data import _provenance
    d = derive_for(_pretrained_but(parallel_block, "embed"), ADAM)
    rules = parameterize(d, ADAM)
    _one_ablation(monkeypatch, INIT_COHERENT_K_REP)
    charges = _provenance(d, rules, ADAM, MultiplierFree(), None, "update", None)
    found, factors, requires = charges.depends_on, charges.factor_depends_on, charges.requires
    assert any(why.startswith("unmet") for why in requires[INIT_COHERENT_K_REP])
    assert all("assumption:init_coherent" in found[name][c] for name in rules for c in COEFFICIENTS)
    assert all("assumption:init_coherent" in labels for labels in factors.values())
    unknown = "not computed: assumption:init_coherent"
    assert all(unknown in charges.moves[name][c] for name in rules for c in COEFFICIENTS)


def test_the_depth_law_re_derivation_states_what_a_derivation_under_the_choice_does():
    """`depth_law._solution`'s re-derivation (its own shares and each run's derived again) agrees with deriving under
    the choice afresh: its pretraining run in scales and every statement, its held inits as stated. (The rest of its
    statements differ by `derive_for`'s optimizer pass, which `_rederive` by `derive` does not run.)"""
    from tensor_engine.assumptions import Coherence
    from tensor_engine.depth_law import _solution
    from tensor_engine.parameterization import MultiplierFree
    d = derive_for(pretrained_deep(), ADAM)
    again, _ = _solution(d, ADAM, MultiplierFree(), Coherence.INDEPENDENT)
    fresh = derive_for(pretrained_deep(), ADAM, Assumptions(depth_coherence=Coherence.INDEPENDENT))
    ((run, fresh_run),) = zip(again.upstream, fresh.upstream)
    assert _scales(run) == _scales(fresh_run) and _statements(run) == _statements(fresh_run)
    assert _scales(again) == _scales(fresh)
    assert _statements(again)[solve.HELD_INITS] == _statements(fresh)[solve.HELD_INITS]

def test_re_deriving_a_re_derivation_keeps_its_runs():
    """`_rederive` keeps the record's runs unless given others: an ablated derivation re-derives as itself."""
    from tensor_engine.rules_data import _ablations
    d = derive_for(_pretrained_but(parallel_block, "embed"), ADAM)
    ((key, run),) = solve._pretraining_runs(d)
    ablated = solve._rederive(d, d.assumptions, ADAM, runs={key: dict(_ablations(run))[INIT_COHERENT_K_REP]})
    assert _scales(ablated) != _scales(d)
    assert _scales(solve._rederive(ablated, ablated.assumptions, ADAM)) == _scales(ablated)


def test_provenance_of_nested_pretraining_runs_is_not_computed():
    """An ablation reaches the pretraining runs but not their own: every exported entry says so, with a value or
    not (a knob may flip an entry's status), none reads []."""
    from tensor_engine.parameterization import MultiplierFree
    from tensor_engine.rules_data import _provenance
    graph = mlp(2, zero_bias=False)
    graph.freeze("W_h1", "b_h1", pretrained=MUON)
    graph.freeze("W_out", "b_out", pretrained=True)
    d = derive_for(graph, ADAM)
    charges = _provenance(d, parameterize(d, ADAM), ADAM, MultiplierFree(), None, "update", None)
    found, requires = charges.depends_on, charges.requires
    assert all(entry and entry[0].startswith("not computed") for found_by in (found, charges.moves)
               for rule in found_by.values() for entry in rule.values())
    assert requires["pretraining"][0].startswith("not computed")


def test_a_depth_coherence_choice_applies_in_the_pretraining_runs_too():
    """`depth_law._solution` re-derives the pretraining runs under the choice as well."""
    from tensor_engine.assumptions import Coherence
    from tensor_engine.depth_law import _solution
    from tensor_engine.parameterization import MultiplierFree
    d = derive_for(pretrained_deep(), ADAM)
    again, _ = _solution(d, ADAM, MultiplierFree(), Coherence.INDEPENDENT)
    assert again.upstream and all(run.assumptions.depth_coherence is Coherence.INDEPENDENT for run in again.upstream)


def test_uniqueness_and_rescaling_re_derive_a_frozen_pretrained_graph_as_it_was(monkeypatch):
    """`uniqueness.report` and `rescaling.placements` re-derive from the derivation's own record: the pretrained
    scales they read are the derivation's."""
    from tensor_engine import rescaling, uniqueness
    from tests.test_tied_head_gauge import traced
    graph = traced().graph
    graph.freeze("fc1.weight", "fc1.bias", pretrained=True)
    d = derive_for(graph, ADAM)
    seen = {"uniqueness": [], "rescaling": []}

    def recording(real, into):
        return lambda *args, **kwargs: seen[into].append((kwargs, real(*args, **kwargs))) or seen[into][-1][1]
    monkeypatch.setattr(solve, "_rederive", recording(solve._rederive, "uniqueness"))
    uniqueness.report(d)
    monkeypatch.setattr(rescaling, "_rederive", recording(rescaling._rederive, "rescaling"))
    rescaling.placements(d, ADAM)
    (once,) = seen["uniqueness"]            # the report's one re-run, by `derive` on the derivation's graph
    assert once[0] == {"graph": d.graph}
    # one freed derivation by `derive_for` per held-use choice: no tied weight has every use multiplied, so one
    assert [(kwargs["for_optimizer"], kwargs["graph"] is d.graph) for kwargs, _ in seen["rescaling"]] == [(True, False)]
    assert all(found.pretraining == d.pretraining for _, found in (once, *seen["rescaling"]))


@pytest.mark.parametrize("outer", [None, SGD], ids=["derive", "sgd"])
def test_pretrained_true_inside_a_nested_run_is_the_outermost_derivation_s_optimizer(outer):
    """``pretrained=True`` names the optimizer derived for (none for `derive`), also in the pretraining run of a block
    pretrained with Muon, which trains the head pretrained with True."""
    graph = mlp(2, zero_bias=False)
    graph.freeze("W_h1", "b_h1", pretrained=MUON)
    graph.freeze("W_out", "b_out", pretrained=True)
    d = derive(graph) if outer is None else derive_for(graph, outer)
    (muon_run,) = [run for run in d.upstream if run.graph.params["W_h1"].trainable]
    (nested,) = muon_run.upstream
    assert muon_run.contract["W_h1"].optimizer == MUON.name
    assert nested.graph.params["W_out"].trainable
    assert (nested.contract is None) if outer is None else nested.contract["W_out"].optimizer == outer.name
    # its record reproduces it outside the outer derivation: the optimizer it ran under, and the outermost one
    assert muon_run.pretrain.optimizer == MUON and muon_run.pretrain.outermost is outer
    assert _scales(solve._rederive(muon_run, muon_run.assumptions, MUON, for_optimizer=True)) == _scales(muon_run)


def test_stream_change_is_maximised_before_the_block_that_reads_it():
    """docs/findings.md 2026-10-02: in the unrolled order the earlier blocks' updates come before the init scales of
    the ops reading the stream. With a frozen embedding, upstream-first inside the representative block gave A its
    CLT init n^-1/2 (only the first block's input does not move), capping the stream's change at n^-1/2 (a lazy
    stack; logits n^-1/2 with a pretrained head). Maximising the stream's change first gives every A n^-1, B lr 1:
    the logits change by O(1) and nothing is lazy, fresh or pretrained base alike, the same as pinning A's init."""
    pinned = derive_for(adapter_stack(pretrained=True), ADAM, init={"W_up_A": n(width=-1), "W_down_A": n(width=-1)})
    for pretrained in (None, True):
        d = derive_for(adapter_stack(pretrained=pretrained), ADAM)
        assert d.issues == [] and d.lazy() == {}
        assert d.params["unembed"].sigma == n(width=-1)
        assert (d.params["W_up_A"].sigma, d.params["W_up_B"].mu) == (n(width=-1), Mono())
        assert d.delta["unembed"] == Mono() and d.delta["stream"] == Mono()
        assert {k: (r.sigma, r.mu) for k, r in d.params.items()} == {k: (r.sigma, r.mu) for k, r in pinned.params.items()}


def test_the_pretraining_derivation_takes_only_the_pretrained_inits():
    """An init chosen for a trained parameter (here the adapters' A) is not part of the base's pretraining."""
    plain = derive_for(adapter_stack(pretrained=True), ADAM)
    pinned = derive_for(adapter_stack(pretrained=True), ADAM, init={"W_up_A": n(width="-1/2"), "W_down_A": n(width="-1/2")})
    assert pinned.pretraining == plain.pretraining
    assert pinned.delta["unembed"] == pinned.delta["stream"] == n(width="-1/2")     # the old upstream-first stack


def test_a_stream_nothing_moves_keeps_upstream_first():
    """The maximised stream change must be attained by the stream's own updates: with everything up to and inside the
    blocks frozen the stream never changes, and the block's inits keep their upstream-first (CLT) values."""
    g = adapter_stack(pretrained=None)
    for name in ("W_up_A", "W_down_A"):
        g.params[name].trainable = False
    for name in ("W_up_B", "W_down_B"):
        g.params[name].trainable, g.params[name].zero_init = False, False
    g.params["unembed"].trainable = True
    d = derive_for(g, ADAM)
    assert d.issues == [] and d.delta["stream"] is None
    assert d.params["W_up"].sigma == n(width="-1/2") and d.params["unembed"].mu == n(width=-1)


def test_frontend_declares_pretrained_frozen_parameters():
    t = trace(Frozen, lambda m: (torch.randn(2, 8),), (16, 32), {"x": "BF"}, pretrained=True)
    params = {name: (p.trainable, p.pretrained, p.zero_init) for name, p in t.graph.params.items()}
    # the frozen zero bias is kept: pretrained, it carries what training added
    assert params == {"fc1.weight": (False, True, False), "fc1.bias": (False, True, False),
                      "fc2.weight": (True, None, False), "fc2.bias": (False, True, True)}
    d = derive_for(t.graph, ADAM)
    assert d.issues == [] and set(d.pretraining) == {"fc1.weight", "fc1.bias", "fc2.bias"}


def test_frontend_init_preserves_pretrained_but_initialises_fresh_frozen_parameters():
    pretrained = trace(Frozen, lambda m: (torch.randn(2, 8),), (16, 32), {"x": "BF"}, pretrained=True)
    derivation = derive_for(pretrained.graph, ADAM)
    rules = parameterize(derivation, ADAM)
    model = Frozen(32)
    before = {name: value.detach().clone() for name, value in model.named_parameters()}
    generated = generate(pretrained, model, rules, {"width": 32}, base_lr=1e-3, base_eps=1e-8,
                         premises=coefficient_premises(derivation), base_betas=(0.9, 0.99), reference=pretrained.bases)
    assert not ({"fc1.weight", "fc1.bias", "fc2.bias"} & {name for name, _, _ in generated.init})
    pretrained.init_(model, rules, {"width": 32})
    assert torch.equal(model.fc1.weight, before["fc1.weight"])
    assert torch.equal(model.fc1.bias, before["fc1.bias"])
    assert torch.equal(model.fc2.bias, before["fc2.bias"])
    assert not torch.equal(model.fc2.weight, before["fc2.weight"])

    fresh = trace(Frozen, lambda m: (torch.randn(2, 8),), (16, 32), {"x": "BF"})
    fresh_rules = parameterize(derive_for(fresh.graph, ADAM), ADAM)
    fresh_model = Frozen(32)
    old = fresh_model.fc1.weight.detach().clone()
    fresh.init_(fresh_model, fresh_rules, {"width": 32})
    assert not torch.equal(fresh_model.fc1.weight, old)
