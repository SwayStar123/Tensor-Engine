"""A tied head without `free=` (`rescaling.placements`, lint kind "gauge"): the head's derived multiplier n^-1 is
carried by the final norm's gain and bias instead, an exact rescaling of the loss (logits = E (g z + b): (g, b) / c
with the head's multiplier c). Expected values come from the derivation with the multiplier freed; the measurement
runs the user's module (`validate.module_conformance`) under both rule sets."""
import copy
import os
from fractions import Fraction

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")

import numpy as np
import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from tensor_engine import (ADAM, DUAL, LAMB, LION, MUON, SGD, SHAMPOO, SOAP, derive_for, lint,
                           parameterize, trace)
from tensor_engine.assumptions import Checked, NotDerived, Verdict
from tensor_engine.exponents import ONE, Mono
from tensor_engine.graph import Graph
from tensor_engine.errors import DerivationError
from tensor_engine import rescaling
from tensor_engine.rescaling import MAX_HELD_COMBINATIONS, NoPlacement, Placed, Placement, placements
from tensor_engine.sde import Undetermined
from tests.cached import copied
from tests.slope_null import Mean, predicted, slopes
from tests.test_lint_gauge import attention

V, T = 2, 4     # two tokens: the logits' self term (Theta(1)) dominates their random part (n^(-1/2)) at these widths
HEAD = {"lm": ("width",)}


class TiedHead(nn.Module):
    """Embedding, one pre-norm MLP block, a final norm (``norm``) and the tied head; ``aux``: "sum" adds an untied head
    on the final norm's output to the logits, "hidden" also returns that output."""
    def __init__(self, width, norm=True, aux=None):
        super().__init__()
        self.emb, self.n1 = nn.Embedding(V, width), nn.LayerNorm(width)
        self.fc1, self.fc2 = nn.Linear(width, 4 * width), nn.Linear(4 * width, width)
        self.norm = nn.LayerNorm(width) if norm else nn.Identity()
        self.lm = nn.Linear(width, V, bias=False)
        self.lm.weight = self.emb.weight
        self.aux = nn.Linear(width, V, bias=False) if aux == "sum" else None
        self.hidden = aux == "hidden"

    def forward(self, tokens):
        x = self.emb(tokens)
        h = self.norm(x + self.fc2(F.gelu(self.fc1(self.n1(x)))))
        logits = self.lm(h) if self.aux is None else self.lm(h) + self.aux(h)
        return (logits, h) if self.hidden else logits


def example(_model):
    return (torch.randint(0, V, (8, T)),)


def traced(free=None, widths=(8, 16), **kwargs):
    return trace(lambda w: TiedHead(w, **kwargs), example, widths, {"tokens": "BT"}, free=free)


class Block(nn.Module):
    """`TiedHead`'s pre-norm MLP block."""
    def __init__(self, width):
        super().__init__()
        self.n1, self.fc1, self.fc2 = nn.LayerNorm(width), nn.Linear(width, 4 * width), nn.Linear(4 * width, width)

    def forward(self, x):
        return x + self.fc2(F.gelu(self.fc1(self.n1(x))))


class Stack(nn.Module):
    """`TiedHead` with its block repeated ``depth`` times."""
    def __init__(self, width, depth):
        super().__init__()
        self.emb, self.norm = nn.Embedding(V, width), nn.LayerNorm(width)
        self.blocks = nn.ModuleList(Block(width) for _ in range(depth))
        self.lm = nn.Linear(width, V, bias=False)
        self.lm.weight = self.emb.weight

    def forward(self, tokens):
        x = self.emb(tokens)
        for block in self.blocks:
            x = block(x)
        return self.lm(self.norm(x))


class TwoReads(nn.Module):
    """The tied weight read by the embedding, by a head on a dense input's normed features and by the head on the
    tokens' normed embedding."""
    def __init__(self, width):
        super().__init__()
        self.emb, self.fx, self.nx, self.ne = nn.Embedding(V, width), nn.Linear(4, width), *(
            nn.LayerNorm(width) for _ in range(2))
        self.lm = nn.Linear(width, V, bias=False)
        self.lm.weight = self.emb.weight

    def forward(self, tokens, x):
        e = self.emb(tokens)
        return self.lm(self.nx(self.fx(x))) + self.lm(self.ne(e))


OPTIMIZERS = {"adam": ADAM, "muon": MUON, "sgd": SGD, "lion": LION, "shampoo": SHAMPOO, "soap": SOAP, "lamb": LAMB}


@copied
def _placement_traces(aux):
    return traced(aux=aux), traced(HEAD, aux=aux).graph


@pytest.mark.parametrize("optimizer", OPTIMIZERS.values(), ids=OPTIMIZERS)
@pytest.mark.parametrize("aux", [None, "sum", "hidden"])
def test_the_absorbed_head_multiplier_is_a_placement(optimizer, aux):
    """Without `free=` the rules equal the freed derivation's moved along one rescaling: the multiplier at 'lm' (1,
    derived f = n^-1 with `free=`) and the final norm's gain and bias by f, a second reader of the norm's output in the
    loss (an untied head) by f^-1; each moved rule follows the optimizer's step ~ g^e with damping on ~ g^p
    (`noise_powers`): lr by f^(1+e-r), eps by f^-p, weight decay by f^-(1+e-r), r = 1 for a weight-relative step
    (LAMB; a coefficient the theory leaves undetermined stays so). lint names the site and the moved
    parameters; with `free=` there is nothing to report. A second output returned beside the logits is rescaled."""
    model, freed = _placement_traces(aux)
    default, free = derive_for(model.graph, optimizer), derive_for(freed, optimizer)
    f = free.factors["lm"]
    assert f != ONE
    (placement,) = placements(default, optimizer).placements
    assert placement.sites == {"lm": (ONE, f)}
    assert placement.moved == {"norm.weight": f, "norm.bias": f, **({"aux.weight": -f} if aux == "sum" else {})}
    rules, free_rules = parameterize(default, optimizer), parameterize(free, optimizer)
    for name in ("norm.weight", "norm.bias"):
        r = default.params[name]
        e, p = optimizer.noise_powers(r.param, r.geometry)
        lr = f * (1 + e - optimizer.transform_for(r.param, r.geometry).weight_relative)
        assert rules[name].lr == moved(free_rules[name].lr, lr)
        assert rules[name].weight_decay == moved(free_rules[name].weight_decay, -lr)
        assert rules[name].eps == (None if p is None else moved(free_rules[name].eps, -f * p))
    output = default.graph.return_inputs[-1].name
    assert placement.returned == ({output: f} if aux == "hidden" else {})
    (finding,) = [f for f in lint(model, optimizer, derivation=default) if "'lm'" in f.reason]
    assert finding.kind == "gauge" and finding.params == tuple(sorted(placement.moved))
    assert (repr(output) in finding.scaling) == (aux == "hidden")
    assert placements(free, optimizer).placements == ()


def moved(free, shift):
    return free if isinstance(free, Undetermined) else free + shift


def test_a_tied_use_the_fixed_multiplier_overdrives_is_no_placement():
    """Under DUAL the tied weight's step follows its uses' operator norms: the head at multiplier 1 overdrives it (a
    `NotDerived` issue the freed derivation has not), so the multiplier changes the parameterization: no placement, and
    lint reports the issue instead."""
    model = traced()
    default = derive_for(model.graph, DUAL)
    assert placements(default, DUAL) == NoPlacement("the issues differ", True)
    assert not [i for i in derive_for(traced(HEAD).graph, DUAL).issues if isinstance(i, NotDerived)]
    (issue,) = [i for i in default.issues if isinstance(i, NotDerived)]
    assert issue.params == ("emb.weight",)
    found = lint(model, DUAL, derivation=default)
    assert [f.reason for f in found if f.kind == "undetermined" and f.params == ("emb.weight",)] == [str(issue)]
    assert not [f for f in found if "'lm'" in f.reason]


def test_a_depth_stacked_tied_model_places_the_head_multiplier():
    """Stacked blocks (traced along width and depth) change nothing: the head's n^-1 is still carried by the final
    norm, under each kind of step `moved_rule` distinguishes (scale-invariant, linear, weight-relative)."""
    axes = {"width": (8, 16), "depth": (1, 2)}
    model, freed = (trace(Stack, example, None, {"tokens": "BT"}, axes=axes, free=free) for free in (None, HEAD))
    for optimizer in (ADAM, SGD, LAMB):
        default, free = derive_for(model.graph, optimizer), derive_for(freed.graph, optimizer)
        f = free.factors["lm"]
        (placement,) = placements(default, optimizer).placements
        assert placement.sites == {"lm": (ONE, f)} and f != ONE
        assert placement.moved == {"norm.weight": f, "norm.bias": f}


def test_the_placement_does_not_depend_on_which_use_comes_first():
    """Each use of a tied weight is held fixed in turn and the difference moved so the weight's own scale does not
    change: with the dense head's ops put before the embedding (still a topological order) the reordered graph's
    derivation and placement are the original's, both heads' multipliers carried by their norms."""
    model = trace(TwoReads, lambda _m: (torch.randint(0, V, (8, T)), torch.randn(8, T, 4)), (8, 16),
                  {"tokens": "BT", "x": "BTF"})
    reordered = copy.deepcopy(model.graph)
    dense = [i for i, op in enumerate(reordered.ops) if op.output.name in ("fx.weight", "lm")]
    reordered.ops[:] = reordered.ops[dense[0]:dense[1] + 1] + reordered.ops[:dense[0]] + reordered.ops[dense[1] + 1:]
    assert reordered.ops[0].output.name == "fx.weight"
    found = [placements(derive_for(graph, ADAM), ADAM) for graph in (model.graph, reordered)]
    assert found[0] == found[1]
    (placement,) = found[0].placements
    f = placement.sites["lm"][1]
    assert placement.sites == {"lm": (ONE, f), "lm_1": (ONE, f)} and f != ONE
    assert placement.moved == {f"{norm}.{p}": f for norm in ("nx", "ne") for p in ("weight", "bias")}


def test_a_refused_held_use_choice_is_reported_beside_the_placements_found(monkeypatch):
    """When holding one use of the tied weight fixed is refused and holding the other finds the placement, lint gives
    the placement and an unchecked finding with the refused choice's reason."""
    model = trace(TwoReads, lambda _m: (torch.randint(0, V, (8, T)), torch.randn(8, T, 4)), (8, 16),
                  {"tokens": "BT", "x": "BTF"})
    default, derive = derive_for(model.graph, ADAM), rescaling.derive_for

    def refuse_holding_lm_1(graph, *args, **kwargs):
        factors = {op.output.name: op.attrs.get("factor") for op in graph.ops if op.output.name in ("lm", "lm_1")}
        if factors["lm"] is None and factors["lm_1"] is not None:
            raise DerivationError("holding lm_1 refused")
        return derive(graph, *args, **kwargs)

    (whole,) = placements(default, ADAM).placements
    monkeypatch.setattr(rescaling, "derive_for", refuse_holding_lm_1)
    found = placements(default, ADAM)
    assert found.placements == (whole,) and [no.decided for no in found.undecided] == [False]
    assert "holding ['lm_1'] fixed" in found.undecided[0].reason and\
            "holding lm_1 refused" in found.undecided[0].reason
    findings = lint(model, ADAM, derivation=default)
    (unchecked,) = [f for f in findings if f.kind == "unchecked"]
    assert unchecked.reason == f"multiplier placements: {found.undecided[0].reason}"
    assert [f.params for f in findings if f.kind == "gauge" and "'lm'" in f.reason] == [tuple(sorted(whole.moved))]


def test_a_failing_rederivation_propagates(monkeypatch):
    """lint does not swallow a failure of the freed graph's derivation."""
    def fail(*args, **kwargs):
        raise RuntimeError("freed derivation failed")

    model = traced()
    default = derive_for(model.graph, ADAM)
    monkeypatch.setattr("tensor_engine.rescaling.derive_for", fail)
    with pytest.raises(RuntimeError, match="freed derivation failed"):
        lint(model, ADAM, derivation=default)


def test_a_refused_rederivation_is_an_unchecked_finding(monkeypatch):
    """The freed graph's derivation raising an engine refusal leaves the placements undecided, reported by lint as
    unchecked (not a crash)."""
    def refuse(*args, **kwargs):
        raise DerivationError("freed derivation refused")

    model = traced()
    default = derive_for(model.graph, ADAM)
    monkeypatch.setattr("tensor_engine.rescaling.derive_for", refuse)
    found = placements(default, ADAM)
    assert isinstance(found, NoPlacement) and not found.decided and "freed derivation refused" in found.reason
    (finding,) = [f for f in lint(model, ADAM, derivation=default) if f.kind == "unchecked"]
    assert "freed derivation refused" in finding.reason


class ManyReads(nn.Module):
    """The tied weight read by the embedding and by ``reads`` heads on the tokens' normed embedding."""
    def __init__(self, width, reads):
        super().__init__()
        self.emb, self.ne = nn.Embedding(V, width), nn.LayerNorm(width)
        self.lm = nn.Linear(width, V, bias=False)
        self.lm.weight = self.emb.weight
        self.reads = reads

    def forward(self, tokens):
        e = self.ne(self.emb(tokens))
        return sum(self.lm(e * (i + 1)) for i in range(self.reads))


def test_held_use_choices_past_the_cap_are_undecided_and_named():
    """A tied parameter read by more heads than `MAX_HELD_COMBINATIONS` is not tried use by use."""
    reads = MAX_HELD_COMBINATIONS + 1
    model = trace(lambda w: ManyReads(w, reads), example, (8, 16), {"tokens": "BT"})
    found = placements(derive_for(model.graph, ADAM), ADAM)
    assert isinstance(found, NoPlacement) and not found.decided
    count, rest = found.reason.split(" ", 1)     # every read, the embedding's included, is a held-use choice
    assert int(count) > MAX_HELD_COMBINATIONS
    assert rest == f"choices of the held use of the tied parameters exceed {MAX_HELD_COMBINATIONS}"
    (finding,) = [f for f in lint(model, ADAM) if f.kind == "unchecked"]
    assert found.reason in finding.reason


def shared_free(scale):
    """`attention` on a frozen weight read twice, each use with a free multiplier; ``scale``: the scores' multiplier."""
    g = Graph()
    d, hd = g.dim("d", width=1), g.dim("hd", width=1)
    x = g.input("x", d, encoding="dense")
    h = g.linear(g.linear(x, d, "W_s", scale=None), d, "W_s_again", shared="W_s", scale=None)
    probs = g.softmax(g.contract(g.linear(h, hd, "W_q"), g.linear(h, hd, "W_k"), over=hd, name="scores", scale=scale),
                      "probs")
    g.loss(g.linear(g.attend(probs, g.linear(h, d, "W_v"), "att"), g.dim("out"), "W_out", zero_init=True))
    g.freeze("W_s")
    return g


UNWITNESSED = tuple(f"{name}'s own change is not below its init scale" for name in ("W_q", "W_k", "W_v"))


def test_a_tied_parameter_with_only_free_uses_trades_nothing():
    """A tied weight whose uses all carry free multipliers has no fixed use to hold, so nothing is traded. Every
    gradient upstream of the zero-init W_out is only an upper bound (`Derivation.unattained_grads`), so the scores'
    read is witnessed by its init alone and the matrices' non-laziness by no term: their necessary conditions with the
    witnessed forms are infeasible, so free and fixed alike ask every row at its necessary condition and leave the same
    rows open (`solve._necessary_retry`; no conflict). With the same premises, the fixed scores' multiplier is a
    rescaling of the free rules: W_q and W_k carry its n^-1."""
    init = {"W_s": ONE}
    free = derive_for(shared_free(None), ADAM, init=init)
    fixed = derive_for(shared_free(ONE), ADAM, init=init)
    assert {"W_q", "W_k"} <= free.unattained_grads[0] and free.factors["scores"] == Mono.of(width=-1)
    assert not free.desiderata_conflicts and not fixed.desiderata_conflicts
    for d in (free, fixed):
        assert {ray: [item.why for item in opening.items] for ray, opening in d.opened.items()} == {
            "width=1": ["scores is Theta(1) in training (read by probs)", *UNWITNESSED]}
    assert placements(free, ADAM) == Placed((), ())
    assert placements(fixed, ADAM) == Placed((Placement({"scores": (ONE, Mono.of(width=-1))}, {
        "W_q": Mono.of(width=Fraction(-1, 2)), "W_k": Mono.of(width=Fraction(-1, 2))}, {}, ()),), ())


def test_a_partly_witnessed_read_conflicts_only_where_its_upper_bound_cannot_reach():
    """The fixed scores' read, witnessed by its init alone, at a smaller multiplier: at n^-1 its update terms can still
    reach Theta(1) (left open, no conflict); at n^-2 no stable point reaches even that upper bound, so the conflict is
    real and names the read's necessary condition (`Desideratum.at_bound`), while the kept order's point still meets the
    matrices' unwitnessed rows only at their bound (conditional alongside the conflict)."""
    init = {"W_s": ONE}
    read = "scores is Theta(1) in training (read by probs)"
    reachable = derive_for(shared_free(Mono.of(width=-1)), ADAM, init=init)
    assert not reachable.desiderata_conflicts
    assert [i.why for i in reachable.opened["width=1"].items] == [read, *UNWITNESSED]
    unreachable = derive_for(shared_free(Mono.of(width=-2)), ADAM, init=init)
    assert set(unreachable.desiderata_conflicts) == {"width=1"}
    assert {ray: [i.why for i in o.items] for ray, o in unreachable.opened.items()} == {"width=1": list(UNWITNESSED)}
    (item,) = unreachable.desiderata_conflicts["width=1"].conflict.desiderata
    assert (item.family, item.why, item.upper) == ("nondegenerate", read, True)


def test_a_factor_named_as_its_parameter_shares_its_premises(monkeypatch):
    """W_s's op output is a free factor named as the parameter: one premise entry qualifies both
    (`coefficient_premises`), and the export round-trips it."""
    import json
    from tensor_engine import export_rules, load_rules, parameterize, solve
    from tensor_engine.parameterization import coefficient_premises
    original = solve._held_stated

    def noted(graph, d):
        d.joint_optimality_unchecked.append(Verdict(Checked.KEPT, None, "every sigma / mu / alpha over (width): "
                                                                        "injected"))
        return original(graph, d)

    monkeypatch.setattr(solve, "_held_stated", noted)
    d = derive_for(shared_free(None), ADAM, init={"W_s": ONE})
    premises = coefficient_premises(d)
    assert "W_s" in d.factors and "W_s" in d.params
    assert premises["W_s"] and all("injected" in s.statement for s in premises["W_s"])
    rules = parameterize(d, ADAM)
    data = json.loads(json.dumps(export_rules(d, rules, optimizer=ADAM, base_sizes={"width": 32})))
    assert data["factors"]["W_s"]["premises"] == data["parameters"]["W_s"]["premises"]
    loaded = load_rules(data)
    assert loaded.premises == premises and loaded.rules == rules


def test_no_norm_before_the_tied_head_is_no_placement():
    """Without the final norm the fixed multiplier changes the parameterization: the stream would carry n^(-1/2)
    against the block's norm eps (a vanishing read); placements says so, and lint reports that read, not a
    placement."""
    model = traced(norm=False)
    default = derive_for(model.graph, ADAM)
    assert placements(default, ADAM) == NoPlacement("the vanishing reads, issues, eps crossovers differ", True)
    kinds = {f.kind: f for f in lint(model, ADAM, derivation=default)}
    assert kinds["vanishing"].params == ("emb.weight",) and "unchecked" not in kinds


def test_an_unscaled_score_is_a_placement():
    """The same analysis at a parameter-free op: q . k with multiplier 1 where the derived one is 1/head dim; the rules
    carry the difference split equally between W_q and W_k (their exchange at its midpoint, `solve._order_choices`)."""
    free = derive_for(attention(), ADAM)
    (placement,) = placements(derive_for(attention(scale=ONE), ADAM), ADAM).placements
    assert placement.sites == {"scores": (ONE, free.factors["scores"])} and free.factors["scores"] != ONE
    assert placement.moved == dict.fromkeys(("W_q", "W_k"), free.factors["scores"] / 2)


@pytest.fixture
def float64():
    dtype = torch.get_default_dtype()
    torch.set_default_dtype(torch.float64)
    yield
    torch.set_default_dtype(dtype)


def measured(model, rules=None):
    d = derive_for(model.graph, ADAM)
    return slopes(lambda w: TiedHead(w), example, model, d, rules or parameterize(d, ADAM), ADAM, ratios=(1, 2, 4, 8))


def test_measured_gauge_equivalence(float64):
    """On the module at widths 16..128 (the calibrated seed-set band): the absorbed and the `free=` rules
    give the same logits, seed by seed, at the engine's exponents; the final norm's output and gain gradient move by
    the placement's n^-1 between them, as derived. A wrong rule (the gain at its free-rule init and lr, no multiplier)
    puts the logits outside the band."""
    default, free = traced(widths=(16, 32)), traced(HEAD, widths=(16, 32))
    absorbed, freed = measured(default), measured(free)
    logits = default.graph.loss_inputs[0].name
    norm = default.graph.tensors[logits].producer.inputs[0].name
    for quantity in ("forward", "delta"):
        engine, values = absorbed[quantity, logits]
        assert engine == freed[quantity, logits][0]
        np.testing.assert_allclose(values, freed[quantity, logits][1], rtol=1e-9)
        assert Mean.of(values).within(engine)
    for key in (("delta", norm), ("param", "norm.weight"), ("param", "norm.bias")):
        for engine, values in (absorbed[key], freed[key]):
            assert Mean.of(values).within(engine), key
    d, e = (derive_for(t.graph, ADAM) for t in (default, free))
    rules, free_rules = parameterize(d, ADAM), parameterize(e, ADAM)
    gain = ("norm.weight", "norm.bias")
    assert all(rules[name].multiplier == free_rules[name].multiplier for name in gain)   # the free rule's scales run
    wrong = measured(default, {**rules, **{name: free_rules[name] for name in gain}})
    at = predicted(d, {name: e.scales[name] for name in gain})
    for quantity in ("forward", "delta"):
        engine, values = wrong[quantity, logits]
        assert Mean.of(values).rejects(engine, at=at[quantity, logits]), (quantity, engine, values)
