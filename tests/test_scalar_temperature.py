"""A parameter read through a value-changing map of its fixed initial constant (`Graph.fixed_inits`): CLIP's
learned log-temperature ``logits = cos(i, t) * exp(s)`` and a ``(1 + g)`` residual gain. Measured on the user's module
(`module_conformance`) against the derivation, with the calibrated seed-set null (`tests/slope_null.py`)."""
import copy
import math
from dataclasses import replace

import pytest
import torch
import torch.nn.functional as F
from torch import nn

from tensor_engine import ADAM, LION, MUON, SGD, Mono, derive_for, parameterize, trace
from tensor_engine.errors import DerivationError
from tensor_engine.validate import BASE_EPS, STACK_RATIOS
from tests.slope_null import SETS, Mean, lowered, predicted, shifted, slopes

V, T, B = 32, 4, 64
RATIOS = (1, 2, 4, 8)
TOWERS = ("i.0.weight", "i.2.weight", "t.0.weight", "t.2.weight")     # biased Linears: their matmul part is internal


class ClipPaired(nn.Module):
    """Two towers, paired logits with a learned log-temperature (probe case 12b); ``frozen``: towers not trained."""

    def __init__(self, width, frozen=False):
        super().__init__()
        self.i = nn.Sequential(nn.Linear(6, width), nn.GELU(), nn.Linear(width, width))
        self.emb = nn.Embedding(V, width)
        self.t = nn.Sequential(nn.Linear(width, width), nn.GELU(), nn.Linear(width, width))
        self.logit_scale = nn.Parameter(torch.tensor(math.log(1 / 0.07)))
        for tower in (self.i, self.emb, self.t):
            tower.requires_grad_(not frozen)

    def forward(self, image, tokens):
        i = F.normalize(self.i(image), dim=-1)
        t = F.normalize(self.t(self.emb(tokens).mean(1)), dim=-1)
        return (i * t).sum(-1, keepdim=True) * self.logit_scale.exp()


class GatedBlock(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.f = nn.Linear(width, width)
        self.g = nn.Parameter(torch.zeros(width))

    def forward(self, x):
        return x + self.f(x) * (1 + self.g)


class GatedStack(nn.Module):
    def __init__(self, depth, width=32):
        super().__init__()
        self.inp, self.out = nn.Linear(6, width), nn.Linear(width, 3)
        self.blocks = nn.ModuleList(GatedBlock(width) for _ in range(depth))

    def forward(self, x):
        x = self.inp(x)
        for block in self.blocks:
            x = block(x)
        return self.out(x)


@pytest.fixture(autouse=True)
def float64():
    previous = torch.get_default_dtype()
    torch.set_default_dtype(torch.float64)
    yield
    torch.set_default_dtype(previous)


def clip_example(_model):
    return torch.randn(B, 6), torch.randint(0, V, (B, T))


def clip(frozen):
    build = lambda width: ClipPaired(width, frozen)      # noqa: E731
    return build, trace(build, clip_example, (8, 16), {"image": "BF", "tokens": "BT"})


def within(measured, engine) -> bool:
    return Mean.of(measured).within(engine)


def test_log_temperature_is_a_fixed_constant_of_the_graph():
    _, traced = clip(False)
    assert traced.graph.fixed_inits == {"logit_scale"}
    assert "regular map of a constant parameter" in [s.name for s in derive_for(traced.graph, ADAM).stated]
    with pytest.raises(DerivationError, match="fixed constant: \\['logit_scale'\\]"):
        derive_for(traced.graph, ADAM, init={"logit_scale": Mono.of(width=1)})
    with pytest.raises(DerivationError, match="effective init cannot be zero"):
        derive_for(traced.graph, ADAM, init={"logit_scale": "zero"})
    zeroed = copy.deepcopy(traced.graph)
    zeroed.params["logit_scale"].zero_init = True
    with pytest.raises(DerivationError, match="effective init cannot be zero"):
        derive_for(zeroed, ADAM)


def test_pretrained_log_temperature_keeps_its_fixed_constant():
    """Its pretraining derivation pins the same init, so the pin and the pretrained init agree."""
    _, traced = clip(False)
    graph = copy.deepcopy(traced.graph)
    graph.freeze("logit_scale", pretrained=True)
    d = derive_for(graph, ADAM)
    assert d.params["logit_scale"].sigma == Mono() and d.pretraining["logit_scale"][0] == Mono()


def test_log_temperature_conforms_under_adam():
    """Logits, their one-step change and the temperature's gradient. The gradient is read at init (CLT): the towers'
    cosine is n^-1/2 there; the training scale the lr rests on is the aligned one."""
    build, traced = clip(False)
    d = derive_for(traced.graph, ADAM)
    logits = traced.graph.loss_inputs[0].name
    measured, hidden = slopes(build, clip_example, traced, d, parameterize(d, ADAM), ADAM.with_base(eps=BASE_EPS),
                              ratios=RATIOS, gradient_scale="init", allow_unobservable=True)
    assert hidden == lowered(*TOWERS)
    for key in (("forward", logits), ("delta", logits), ("param", "logit_scale")):
        engine, values = measured[key]
        assert within(values, engine), (key, engine, values)


# SGD's slowed step is the noisier: 20 seed sets give its detector the power `Mean.rejects` asks (16 gave 0.978 on
# the mean per-seed slope, `validate.fit`)
@pytest.mark.parametrize("optimizer, sets", [(ADAM, SETS), (SGD, 20)], ids=["adam", "sgd"])
def test_capped_temperature_step_conforms_and_a_wrong_lr_is_detected(optimizer, sets):
    """With frozen towers only the temperature moves the logits, so their change measures its step: the step capped at
    its fixed constant (a growing step would move exp(s) by more than any power), and an lr off by n^-1 lies outside
    the band."""
    build, traced = clip(True)
    d = derive_for(traced.graph, optimizer)
    rules = parameterize(d, optimizer)
    assert d.params["logit_scale"].mu.le(d.params["logit_scale"].sigma)
    logits = traced.graph.loss_inputs[0].name
    slower = Mono.of(width=-1)
    slow = replace(rules["logit_scale"], lr=rules["logit_scale"].lr + slower)
    engine, values = logits_change(build, traced, d, rules, optimizer, logits)
    _, wrong = logits_change(build, traced, d, {**rules, "logit_scale": slow}, optimizer, logits, sets)
    assert within(values, engine), (engine, values)
    at = predicted(d, shifted(d, "logit_scale", slower))["delta", logits]
    assert Mean.of(wrong).rejects(engine, at=at), (engine, wrong, at)


def logits_change(build, traced, d, rules, optimizer, logits, sets=SETS):
    """The logits' measured change with the towers frozen: of the towers' Linears only the forward is observed, and
    their matmul parts are internal to the lowering."""
    measured, hidden = slopes(build, clip_example, traced, d, rules, optimizer.with_base(eps=BASE_EPS), ratios=RATIOS,
                              sets=sets, allow_unobservable=True)
    assert hidden == lowered(*TOWERS, quantities=("forward",))
    return measured["delta", logits]


@pytest.mark.parametrize("optimizer", [ADAM, SGD, LION, MUON], ids=["adam", "sgd", "lion", "muon"])
def test_a_stacked_mapped_gain_is_pinned_under_every_step(optimizer):
    """Inside a depth stack the (1 + g) gain keeps its init at its constant and its step at most O(1) along width and
    depth, whatever the optimizer's step law; the branch's 1/L goes to f."""
    traced = trace(GatedStack, lambda _m: (torch.randn(B, 6),), None, {"x": "BF"},
                   axes={"width": (16, 32), "depth": (1, 2)})
    (gate,) = traced.graph.fixed_inits
    d = derive_for(traced.graph, optimizer)
    assert d.params[gate].sigma == Mono() and d.params[gate].mu.le(Mono())
    assert d.params["blocks.0.f.weight"].sigma.get("depth") < 0


def test_mapped_gain_init_is_held_fixed():
    """``x + f(x) (1 + g)``, g = 0: no init exponent can rescale 1 + g, so the derivation puts the branch's 1/L on f.
    Without the pin it put it on g, which the executed init leaves at 1: the branch measures Θ(1) against L^-1."""
    def example(_model):
        return (torch.randn(B, 6),)

    traced = trace(GatedStack, example, None, {"x": "BF"}, axes={"depth": (1, 2)})
    gate = next(op.output.name for op in traced.graph.ops if op.value_mapped)
    unpinned = copy.deepcopy(traced.graph)
    for op in unpinned.ops:         # the same map, read as not changing the value: nothing pins its init
        if op.value_mapped:
            op.attrs["parameter_map"] = replace(op.attrs["parameter_map"], value_changing=False)
    assert not unpinned.fixed_inits
    pinned, free = (derive_for(graph, ADAM) for graph in (traced.graph, unpinned))
    # what the unpinned rules execute: their scales, but the fixed constants at their constant (pinned)
    executed = {**free.scales, **{name: replace(free.scales[name], sigma=pinned.scales[name].sigma)
                                  for name in traced.graph.fixed_inits}}
    # the gate's forward at init: the executed rules' steps diverge (an unsettled evaluation, refused), so it is read
    # with the steps off, which the init forward does not read
    at = predicted(pinned, {name: replace(s, mu=None, grown=None) for name, s in executed.items()}, "depth")[
        "forward", gate]
    for d, conforms in ((pinned, True), (free, False)):
        measured, hidden = slopes(GatedStack, example, traced, d, parameterize(d, ADAM), ADAM.with_base(eps=BASE_EPS),
                                  ratios=STACK_RATIOS, allow_unobservable=True)
        assert hidden == lowered("inp.weight", "blocks.0.f.weight", "out.weight")      # biased Linears
        engine, values = measured["forward", gate]
        mean = Mean.of(values)
        assert (mean.within(engine) if conforms else mean.rejects(engine, at=at)), (conforms, engine, mean, at)
