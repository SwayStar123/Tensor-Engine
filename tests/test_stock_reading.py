"""`stock_reading.read_optimizer`: each stock torch.optim class's update as the calculus's descriptor, or a refusal
naming what no transform rule expresses."""
from fractions import Fraction

import pytest
import torch
from torch import nn

from tensor_engine import ADAM, MSE, SGD, derive_for, parameterize, trace
from tensor_engine.sde import TrainingScale
from tensor_engine.calculus import Assignment, Chain, Elementwise, Identity, MemoryClass, Momentum
from tensor_engine.stock_reading import READERS, REFUSED, read_optimizer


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
    (lambda: torch.optim.Adam(_params(), amsgrad=True), "amsgrad=True"),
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
