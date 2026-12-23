"""`stock_reading.read_optimizer`: each stock torch.optim class's update as the calculus's descriptor, or a refusal
naming what no transform rule expresses."""
from fractions import Fraction

import pytest
import torch
from torch import nn

from tensor_engine import ADAM, MSE, SGD, derive_for, parameterize, trace
from tensor_engine.sde import TrainingScale
from tensor_engine.calculus import Assignment, Chain, Elementwise, Identity, MemoryClass, Momentum, SecondMoment
from tensor_engine.stock_reading import READERS, REFUSED, read_optimizer
from tensor_engine.update_norms import PostSecondMoment


class MLP(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.fc1 = nn.Linear(8, width)
        self.fc2 = nn.Linear(width, 2)

    def forward(self, x):
        return self.fc2(torch.tanh(self.fc1(x)))


def _params():
    return MLP(4).parameters()


PLAIN = Identity(memory_class=MemoryClass.FIXED)
READINGS = [
    (lambda: torch.optim.SGD(_params(), lr=0.1, momentum=0.9), SGD),
    (lambda: torch.optim.SGD(_params(), lr=0.1, momentum=0.9, nesterov=True), Chain(Identity(form=Momentum.NESTEROV))),
    (lambda: torch.optim.SGD(_params(), lr=0.1), Chain(PLAIN)),
    (lambda: torch.optim.SGD(_params(), lr=0.1, momentum=0.9, weight_decay=0.01, foreach=False),
     Chain(Identity(), gradient_coupled_l2=True, coupled_decay=0.01)),
    (lambda: torch.optim.Adam(_params()), ADAM),
    (lambda: torch.optim.Adam(_params(), weight_decay=0.1),
     Chain(Elementwise(), gradient_coupled_l2=True, coupled_decay=0.1)),
    (lambda: torch.optim.Adam(_params(), weight_decay=0.1, decoupled_weight_decay=True), ADAM),
    (lambda: torch.optim.AdamW(_params(), weight_decay=0.1), ADAM),
    (lambda: torch.optim.ASGD(_params(), lambd=0.0, weight_decay=0.01),
     Chain(PLAIN, gradient_coupled_l2=True, coupled_decay=0.01)),
    (lambda: torch.optim.AdamW(_params(), amsgrad=True), Chain(Elementwise(amsgrad=True))),
    (lambda: torch.optim.RMSprop(_params(), alpha=0.9, weight_decay=0.01),
     Chain(PostSecondMoment(PLAIN, SecondMoment.ENTRY, beta=0.9), gradient_coupled_l2=True, coupled_decay=0.01)),
]


@pytest.mark.parametrize("build, expected", READINGS)
def test_each_read_setting_gives_its_composition_of_transforms(build, expected):
    """Momentum form, no momentum (fixed memory), coupled vs decoupled decay, read off the groups; execution flags
    (foreach) are not read."""
    assert read_optimizer(build()) == expected


@pytest.mark.parametrize("kind", sorted(REFUSED, key=lambda k: k.__name__), ids=lambda k: k.__name__)
def test_each_refused_class_names_its_reason(kind):
    """A class no transform composition executes is refused with its reason, before any setting is read."""
    optimizer = kind.__new__(kind)
    with pytest.raises(ValueError, match=f"torch.optim.{kind.__name__}: ") as refusal:
        read_optimizer(optimizer)
    assert REFUSED[kind] in str(refusal.value)


def test_every_stock_class_is_read_or_refused():
    """The census: every torch.optim class of this torch is either read or refused by name."""
    stock = {c for c in vars(torch.optim).values()
             if isinstance(c, type) and issubclass(c, torch.optim.Optimizer) and c is not torch.optim.Optimizer}
    assert stock == set(READERS) | set(REFUSED)
    assert not set(READERS) & set(REFUSED)


@pytest.mark.parametrize("build, setting", [
    (lambda: torch.optim.SGD(_params(), lr=0.1, momentum=0.9, dampening=0.5), "dampening=0.5"),
    (lambda: torch.optim.RMSprop(_params(), centered=True), "centered=True"),
    (lambda: torch.optim.RMSprop(_params(), momentum=0.9), "momentum=0.9"),
    (lambda: torch.optim.AdamW(_params(), maximize=True), "maximize=True"),
    (lambda: torch.optim.ASGD(_params()), "lambd=0.0001"),
])
def test_a_setting_no_transform_executes_is_refused_by_name(build, setting):
    with pytest.raises(ValueError, match=f"group 0: {setting}"):
        read_optimizer(build())


def test_a_subclass_is_refused():
    """A subclass may override the step its base class reads."""
    class Custom(torch.optim.AdamW):
        pass
    with pytest.raises(ValueError, match="not a stock torch.optim class"):
        read_optimizer(Custom(_params()))


TRAINING = TrainingScale.noise_dominated(duration_exponent=Fraction(-1, 2))


def _traced():
    x = torch.randn(16, 8)
    return trace(MLP, lambda model: (x,), widths=(4, 8), layouts={"x": "BF"}, objective=MSE)


def test_groups_with_different_l2_key_an_assignment_by_parameter_name():
    """L2 on the weights only: refused without the model, an `Assignment` by the trace's names with it, which derives
    each group's rules as its own descriptor does."""
    traced = _traced()
    model = MLP(4)
    weights = [p for n, p in model.named_parameters() if n.endswith("weight")]
    biases = [p for n, p in model.named_parameters() if n.endswith("bias")]
    optimizer = torch.optim.SGD([{"params": weights, "weight_decay": 0.01}, {"params": biases}], lr=0.1, momentum=0.9)
    with pytest.raises(ValueError, match="pass model="):
        read_optimizer(optimizer)
    descriptor = read_optimizer(optimizer, model)
    assert isinstance(descriptor, Assignment)
    coupled = Chain(Identity(), gradient_coupled_l2=True, coupled_decay=0.01)

    def rules(optimizer):       # coupled L2 renders under a declared batch / duration reading
        return parameterize(derive_for(traced.graph, optimizer), optimizer, training=TRAINING)
    read, coupled_rules, plain_rules = rules(descriptor), rules(coupled), rules(SGD)
    for name in read:
        own = coupled_rules if name.endswith("weight") else plain_rules
        assert (read[name].lr, read[name].weight_decay) == (own[name].lr, own[name].weight_decay)
    assert read["fc1.weight"].weight_decay != plain_rules["fc1.weight"].weight_decay    # the reading is seen


def test_nesterov_derives_heavy_balls_rules():
    """The calculus's SGD step is the gradient whatever its momentum form (`Identity.entry` reads no filter), so a
    Nesterov reading derives the heavy-ball descriptor's rules."""
    graph = _traced().graph
    nesterov = read_optimizer(torch.optim.SGD(_params(), lr=0.1, momentum=0.9, nesterov=True))
    read, shipped = parameterize(derive_for(graph, nesterov), nesterov), parameterize(derive_for(graph, SGD), SGD)
    assert {n: (r.lr, r.eps, r.weight_decay) for n, r in read.items()} == \
        {n: (r.lr, r.eps, r.weight_decay) for n, r in shipped.items()}


EXECUTED = [
    (lambda params: torch.optim.AdamW(params, lr=0.01, weight_decay=0.0, amsgrad=True), (0.9, 0.999)),
    (lambda params: torch.optim.RMSprop(params, lr=0.01, alpha=0.9), (0.0, 0.0)),
]


@pytest.mark.parametrize("build, betas", EXECUTED, ids=["amsgrad", "rmsprop"])
def test_a_reading_executes_its_class_step(build, betas):
    """The read transform's executed step is the torch class's own, a gradient spike included (the run max holds it)."""
    torch.manual_seed(0)
    weight = nn.Parameter(torch.randn(4, 3))
    optimizer = build([weight])
    transform = read_optimizer(optimizer).transform
    ours, state = weight.detach().clone(), {}
    for step in range(1, 9):
        grad = torch.randn(4, 3) * (10.0 if step == 3 else 1.0)
        weight.grad = grad.clone()
        optimizer.step()
        ours -= 0.01 * transform.execute(grad, state, step, betas, optimizer.param_groups[0]["eps"])
    torch.testing.assert_close(ours, weight.detach())


@pytest.mark.parametrize("build", [lambda: torch.optim.AdamW(_params(), amsgrad=True),
                                   lambda: torch.optim.RMSprop(_params())], ids=["amsgrad", "rmsprop"])
def test_degree_zero_readings_derive_adams_width_rules(build):
    """The calculus predicts a degree-0 step with eps on a degree-1 quantity (`noise_powers`), Adam's: so every
    parameter's lr and eps, biases included (a post-moment over an entrywise inner normalises vectors too), are Adam's.
    amsgrad states its run-max premise."""
    graph = _traced().graph
    descriptor = read_optimizer(build())
    derivation = derive_for(graph, descriptor)
    adam = derive_for(graph, ADAM)
    for name, r in derivation.params.items():
        assert descriptor.noise_powers(r.param, r.geometry) == ADAM.noise_powers(r.param, r.geometry)
    read, shipped = parameterize(derivation, descriptor), parameterize(adam, ADAM)
    assert {n: (r.lr, r.eps) for n, r in read.items()} == {n: (r.lr, r.eps) for n, r in shipped.items()}
    amsgrad = descriptor.transform == Elementwise(amsgrad=True)
    assert ("run-max second moment tracks V" in {s.name for s in derivation.stated}) is amsgrad


def test_amsgrads_run_max_bounds_its_step_where_adams_grows():
    """At beta2 < beta1^2 Adam's step is unbounded over the run (refused); amsgrad's |m_hat| / sqrt(max V) is at most
    max_s |g_s| / sqrt(V_s) <= (1 - beta2)^-1/2, so the same betas are accepted, and the witness history that grows
    Adam's step leaves amsgrad's within that bound."""
    from tensor_engine.calculus import check_betas
    betas = (0.9, 0.5)
    with pytest.raises(ValueError, match="unbounded over the run"):
        check_betas(Elementwise(), betas, "g")
    check_betas(Elementwise(amsgrad=True), betas, "g")
    adam, amsgrad = Elementwise(), Elementwise(amsgrad=True)
    states, steps = ({}, {}), [0.0, 0.0]
    for t in range(1, 121):
        g = torch.full((1, 1), 0.85 ** t, dtype=torch.float64)     # falling faster than sqrt(beta2): Adam's witness
        steps = [abs(transform.execute(g, state, t, betas, 0.0).item())
                 for transform, state in zip((adam, amsgrad), states)]
    assert steps[0] > 100 and steps[1] <= (1 - betas[1]) ** -0.5
