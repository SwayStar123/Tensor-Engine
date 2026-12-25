"""Pretrained frozen graphs: free multipliers pinned to the pretraining derivation's, and a pretrained weight's grown part
in the init forward (`Graph.freeze`, `solve._pretraining`, `rules.forward`)."""
import pytest

from tensor_engine import ADAM, Graph, Mono, derive_for
from tensor_engine.solve import DerivationError

from .test_frozen import two_layer

n = Mono.of


def stack(pin=None, free_res=True) -> Graph:
    """A residual stack whose residual multiplier is free (derived), adapters on a frozen pretrained base. ``pin``:
    freeze the multiplier with the base (`Graph.freeze` of the residual's output tensor)."""
    g = Graph()
    vocab, d, rank = g.dim("vocab"), g.dim("d_model", width=1), g.dim("rank")

    def adapted(x, name):
        a = g.linear(x, rank, name + "_A")
        return g.add(g.linear(x, d, name), g.linear(a, d, name + "_B", zero_init=True), name + "_sum")

    h = g.stream(g.linear(g.input("tokens", vocab), d, "embed"), "stream", depth=Mono.of(depth=1))
    u = g.act(adapted(g.norm(h, "ln", gain=False), "W_up"), "tanh", name="u")
    h = g.residual(h, adapted(u, "W_down"), "res", scale=None if free_res else Mono.of(depth=-1))
    g.loss(g.linear(g.norm(h, "ln_f", gain=False), vocab, "unembed"))
    g.freeze("embed", "W_up", "W_down", "unembed", *(["res"] if pin else []), pretrained=True)
    return g


def test_a_pretrained_multiplier_is_pinned_to_the_pretraining_derivation():
    """Choosing a fine-tuning init (Kaiming A, n^-1/2) used to make the solver rescale the pretrained network's own
    residual multiplier by n^-1/2, silently changing the function the base computes. Pinned, it keeps the pretraining
    derivation's L^-1 and the solver gives B the lower rate instead (a lazy stack)."""
    init = {"W_up_A": n(width="-1/2"), "W_down_A": n(width="-1/2")}
    loose = derive_for(stack(pin=False), ADAM, init=init)
    assert loose.factors["res"] == n(depth=-1, width="-1/2")                       # the base's function moved
    pinned = derive_for(stack(pin=True), ADAM, init=init)
    assert pinned.factors["res"] == n(depth=-1) and pinned.issues == []
    assert pinned.params["W_up_B"].mu == n(width="-1/2")                           # laziness instead


def test_pinning_changes_nothing_where_the_derivations_agree():
    for opt_init in ({}, {"W_up_A": n(width=-1), "W_down_A": n(width=-1)}):
        a, b = derive_for(stack(pin=False), ADAM, init=opt_init), derive_for(stack(pin=True), ADAM, init=opt_init)
        assert a.factors == b.factors == {"res": n(depth=-1)}
        assert {k: (r.sigma, r.mu) for k, r in a.params.items()} == {k: (r.sigma, r.mu) for k, r in b.params.items()}


def test_a_pinned_value_that_cannot_be_stable_is_an_error_not_a_rederivation():
    """With the multiplier pinned and the adapters' init and rate fixed by hand against it, nothing is left to
    re-derive: the infeasibility is reported."""
    g = stack(pin=True)
    with pytest.raises(DerivationError, match="no stable parameterization"):
        derive_for(g, ADAM, init={"W_up_A": n(width=0), "W_down_A": n(width=0)})


def test_freezing_a_multiplier_needs_pretrained():
    g = stack(pin=False)
    with pytest.raises(ValueError, match="free multipliers"):
        g.freeze("res")
    with pytest.raises(ValueError, match="unknown"):
        g.freeze("nope", pretrained=True)


def test_a_pretrained_head_has_order_one_logits_at_init():
    """Random init n^-1 plus the grown part training gave it: the init logits are O(1), not the random part's n^-1/2
    (`rules.forward`). A fresh frozen head has only the random part."""
    for pretrained, logits in ((True, Mono()), (None, n(width="-1/2"))):
        g = two_layer()
        g.freeze("W_out", pretrained=pretrained)
        d = derive_for(g, ADAM)
        assert d.issues == [] and d.forward["W_out"] == logits
    # a trainable weight's grown part is what its updates will add, not part of its init
    assert derive_for(two_layer(), ADAM).forward["W_out"] == n(width="-1/2")


def test_the_limit_agrees_a_pretrained_head_starts_at_order_one():
    """The Tensor Programs limit of a head trained for a few steps and then frozen: its logits at the start of
    fine-tuning are order r^0 (a coherent grown part); a fresh frozen head's are the CLT r^-1/2 (`tp.compare`)."""
    import torch

    from experiments.tp_frozen_order import limit_model
    from tensor_engine import parameterize
    from tensor_engine.tp.compare import conventions, engine_orders, tp_orders, verdicts

    from tensor_engine.model_zoo.models import mlp

    tokens, targets = torch.tensor([[0], [3], [5], [6]]), torch.tensor([[1], [2], [4], [7]])
    for pretrained, order in ((True, 0), (None, -0.5)):
        g = mlp(depth=3, act="tanh", biases=False)
        g.freeze("W_out", pretrained=pretrained)
        d = derive_for(g, ADAM)
        model = limit_model(d, parameterize(d, ADAM), ADAM, {"in": 8, "hidden": 16, "out": 8}, {}, 0, 0.02, tokens,
                            targets[[2, 3, 0, 1]], 3)
        trace = model.train(tokens, targets, 2)
        assert trace.values[0][("W_out", 0)].lead == order
        is_convention = conventions(d)
        rows = [r for r in verdicts(tp_orders(trace, 2), engine_orders(d)) if not is_convention(r)]
        assert [str(r) for r in rows if r.verdict != "agree" and r.name != "x"] == []


def test_a_grown_part_acts_with_the_structure_it_was_trained_with():
    """A base pretrained under HyperP (Muon on the hidden matrix: flat updates) and fine-tuned with Adam: the hidden
    weight's grown part acts on the input with the flat gain, not the fine-tuning optimizer's sign gain. With the
    sign gain its n^-1/2 grown part would give an n^1/2 init forward and no stable parameterization."""
    from tensor_engine.geometry import HYPERP

    g = Graph()
    vocab, d, r = g.dim("vocab"), g.dim("d", width=1), g.dim("r")
    h = g.linear(g.input("tokens", vocab), d, "embed")
    adapter = g.linear(g.linear(h, r, "A"), d, "B", zero_init=True)
    g.loss(g.linear(g.norm(g.add(g.linear(h, d, "W"), adapter, "sum"), "ln"), vocab, "head"))
    g.freeze("embed", "W", pretrained=HYPERP)
    result = derive_for(g, ADAM)
    structures = dict(result.assumptions.structures)
    assert result.issues == [] and structures["W"] == "flat" and structures["A"] == "sign"
    assert result.forward["W"] == Mono()


def test_a_pretrained_gain_and_bias_do_not_break_the_init_forward():
    """The grown part's init forward goes through the primitive's own change rule, so every primitive with a random
    parameter must accept it (a norm's gain reads its sigma): a pretrained norm gain, bias and linear derive, and a
    gain or bias of init scale 1 is not changed by a smaller grown part."""
    g = Graph()
    vocab, d = g.dim("vocab"), g.dim("d", width=1)
    h = g.linear(g.input("tokens", vocab), d, "embed")
    h = g.bias(g.norm(h, "ln"), "b", zero_init=False)
    g.loss(g.linear(g.act(h, "relu", name="act"), vocab, "head"))
    g.freeze("embed", "ln", "b", "head", pretrained=True)
    pretrained = derive_for(g, ADAM)
    assert pretrained.issues == [] and set(pretrained.pretraining) == {"embed", "ln", "b", "head"}
    assert pretrained.forward["ln"] == Mono() and pretrained.forward["head"] == Mono()


def _spied_pretraining(monkeypatch, alter=lambda d: d) -> list:
    """The pretraining derivations `solve._pretraining` makes (each ``alter``ed) as `derive` returns them."""
    from tensor_engine import solve
    made, derive = [], solve.derive

    def spied(*args, **kwargs):
        made.append(alter(derive(*args, **kwargs)))
        return made[-1]
    monkeypatch.setattr(solve, "derive", spied)
    return made


def test_a_pretrained_value_carries_the_premises_its_pretraining_rests_on(monkeypatch):
    """The pinned init and grown part are read off the pretraining derivation, so every rule reading them rests on
    what that derivation stated (whole-model and the pinned parameters' own premises): its own non-lazy and
    uncancelled-change premises were dropped."""
    made = _spied_pretraining(monkeypatch)
    g = stack(pin=True)
    d = derive_for(g, ADAM)
    pre, = made
    pinned = ("embed", "W_up", "W_down", "unembed", "res")
    assert [s.name for s in (*pre.stated, *(s for n in pinned for s in pre.param_stated.get(n, ())))
            if s not in d.stated] == []


def test_an_unsettled_pretraining_leaves_the_derivation_unsettled(monkeypatch):
    """Scales pinned from a pretraining derivation that did not settle rest on no fixed point: the derivation reports
    it (issue and unsettled reason), so `parameterize` refuses it instead of rendering the pins as facts."""
    from dataclasses import replace

    from tensor_engine import parameterize

    why = "planted: the pretraining's fixed point did not settle"
    _spied_pretraining(monkeypatch, lambda d: replace(d, unsettled=(why,), issues=[*d.issues, why]))
    g = two_layer()
    g.freeze("W_out", pretrained=True)
    d = derive_for(g, ADAM)
    carried = f"pretraining of W_out: {why}"
    assert d.unsettled == (carried,) and carried in d.issues
    with pytest.raises(DerivationError, match="did not settle"):
        parameterize(d, ADAM)


def test_a_pretraining_that_does_not_derive_a_pinned_value_is_refused(monkeypatch):
    """A coefficient issue naming a pretrained parameter (`NotDerived`) leaves its pinned scales underived: refused."""
    from dataclasses import replace

    from tensor_engine.assumptions import NotDerived

    _spied_pretraining(monkeypatch, lambda d: replace(d, issues=[*d.issues, NotDerived("planted", ("W_out",))]))
    g = two_layer()
    g.freeze("W_out", pretrained=True)
    with pytest.raises(DerivationError, match="pretraining derivation does not derive their trained scales"):
        derive_for(g, ADAM)


def test_a_failed_decision_of_the_pretraining_is_carried(monkeypatch):
    """A pinned value rests on its pretraining's refuted obligations as on its premises: each FAILED decision is the
    derivation's, so `verified` reports it."""
    from dataclasses import replace

    from tensor_engine.assumptions import Decided, Decision

    failed = Decided("planted obligation", Decision.FAILED, "planted")
    _spied_pretraining(monkeypatch, lambda d: replace(d, decided=(*d.decided, failed)))
    g = two_layer()
    g.freeze("W_out", pretrained=True)
    d = derive_for(g, ADAM)
    assert replace(failed, reason="pretraining of W_out: planted") in d.decided
