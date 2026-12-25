"""`stock_reading.read_optimizer`: an optimizer's own traced step as the calculus's descriptor (a stock class, a
subclass, one written by hand), or a refusal naming the law no transform executes."""
from fractions import Fraction
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from torch import nn

from tensor_engine import ADAM, MSE, SGD, Graph, Mono, MultiplierFree, derive_for, parameterize, trace
from tensor_engine.codegen import generate
from tensor_engine.model_zoo.torch_models import GPT
from tensor_engine.calculus import (Assignment, Chain, Elementwise, Identity, MemoryClass, Momentum, Orthogonal,
                                    SecondMoment, StepForm, check_betas, transform_named)
from tensor_engine.objectives import CROSS_ENTROPY
from tensor_engine.param_geometry import param_geometry
from tensor_engine.parameterization import coefficient_premises
from tensor_engine.sde import EpsilonResponse, StationaryResponse, TrainingScale, Undetermined, parameter_schedules
from tensor_engine.torch_bridge import param_groups
from tensor_engine.relative import Relative
from tensor_engine.stock_reading import PROBED, read_group, read_optimizer
from tensor_engine.filter_transforms import Accumulated, Rectified, ScheduledNesterov
from tensor_engine.update_norms import PostSecondMoment, ShapeScaled
from tests import handwritten_optimizers as hand
from tests.cached import cache
from tools.coefficient_certificates import CertificateDerivation, certify


class MLP(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.fc1 = nn.Linear(8, width)
        self.fc2 = nn.Linear(width, 2)

    def forward(self, x):
        return self.fc2(torch.tanh(self.fc1(x)))


def _traced():
    x = torch.randn(16, 8)
    return trace(MLP, lambda model: (x,), widths=(4, 8), layouts={"x": "BF"}, objective=MSE)


TRACED = cache(_traced)


def _read(build, traced=None, model=None):
    """``build``'s optimizer, built on ``model``'s parameters, read against the trace."""
    model = model or MLP(4)
    return read_optimizer(build(model.parameters()), traced or TRACED(), model).optimizer


PLAIN = Identity(memory_class=MemoryClass.FIXED, form=None)
READINGS = [
    (lambda p: torch.optim.SGD(p, lr=0.1, momentum=0.9), Chain(Identity())),
    (lambda p: torch.optim.SGD(p, lr=0.1, momentum=0.9, nesterov=True), Chain(Identity(form=Momentum.NESTEROV))),
    (lambda p: torch.optim.SGD(p, lr=0.1), Chain(PLAIN)),
    (lambda p: torch.optim.SGD(p, lr=0.1, dampening=0.5), Chain(PLAIN)),     # torch reads no dampening at momentum 0
    (lambda p: torch.optim.SGD(p, lr=0.1, momentum=0.9, dampening=0.5), Chain(Identity(dampening=0.5))),
    (lambda p: torch.optim.SGD(p, lr=0.1, momentum=0.9, weight_decay=0.01, foreach=False),
     Chain(Identity(), gradient_coupled_l2=True, coupled_decay=0.01)),
    (lambda p: torch.optim.Adam(p), ADAM),
    (lambda p: torch.optim.Adam(p, weight_decay=0.1),
     Chain(Elementwise(), gradient_coupled_l2=True, coupled_decay=0.1)),
    (lambda p: torch.optim.Adam(p, weight_decay=0.1, decoupled_weight_decay=True), ADAM),
    (lambda p: torch.optim.AdamW(p, weight_decay=0.1), ADAM),
    (lambda p: torch.optim.ASGD(p, lambd=0.0, weight_decay=0.01),
     Chain(PLAIN, gradient_coupled_l2=True, coupled_decay=0.01)),
    (lambda p: torch.optim.AdamW(p, amsgrad=True), Chain(Elementwise(amsgrad=True))),
    (lambda p: torch.optim.NAdam(p), Chain(ScheduledNesterov(decay=0.004))),
    (lambda p: torch.optim.NAdam(p, weight_decay=0.1, momentum_decay=0.002),
     Chain(ScheduledNesterov(decay=0.002), gradient_coupled_l2=True, coupled_decay=0.1)),
    (lambda p: torch.optim.NAdam(p, weight_decay=0.1, decoupled_weight_decay=True), Chain(ScheduledNesterov(decay=0.004))),
    (lambda p: torch.optim.RAdam(p), Chain(Rectified())),
    (lambda p: torch.optim.RAdam(p, weight_decay=0.1), Chain(Rectified(), gradient_coupled_l2=True, coupled_decay=0.1)),
    (lambda p: torch.optim.RAdam(p, weight_decay=0.1, decoupled_weight_decay=True), Chain(Rectified())),
    (lambda p: torch.optim.Adagrad(p), Chain(Accumulated())),
    (lambda p: torch.optim.Adagrad(p, weight_decay=0.1),
     Chain(Accumulated(), gradient_coupled_l2=True, coupled_decay=0.1)),
    (lambda p: torch.optim.RMSprop(p, alpha=0.9, weight_decay=0.01),
     Chain(PostSecondMoment(PLAIN, SecondMoment.ENTRY, beta=0.9), gradient_coupled_l2=True, coupled_decay=0.01)),
]


@pytest.mark.parametrize("build, expected", READINGS)
def test_each_read_setting_gives_its_composition_of_transforms(build, expected):
    """Momentum form, no momentum (no beta read), coupled vs decoupled decay, read off the groups; execution flags
    (foreach) are not read."""
    assert _read(build) == expected.resting_on(PROBED)


REFUSALS = [
    (torch.optim.Adamax, "its state exp_inf is no linear recurrence in itself"),
    (torch.optim.Adadelta, "its state acc_delta is no linear recurrence in itself"),
    (torch.optim.Rprop, "passes a setting or a state entry as a number"),
    (torch.optim.SparseAdam, "does not run on one dense gradient"),
    (torch.optim.LBFGS, "does not run on one dense gradient .*closure"),
    (lambda p: torch.optim.SGD(p, lr=0.1, momentum=0.9, dampening=1.0), "transform sgd: dampening 1.0"),
    (lambda p: torch.optim.RMSprop(p, centered=True), r"square_avg\) \+ -1 grad_avg grad_avg.*no transform executes it"),
    (lambda p: torch.optim.RMSprop(p, momentum=0.9), r"lr times \(momentum_buffer\): no transform executes it"),
    (lambda p: torch.optim.AdamW(p, maximize=True), "no transform executes it"),      # its moments filter -g
    (lambda p: torch.optim.ASGD(p), "lr enters .* otherwise than as one factor"),
    (lambda p: torch.optim.RAdam(p, betas=(0.9, 0.6)), "rho_inf"),
    (lambda p: torch.optim.Adagrad(p, lr_decay=0.01), "lr_decay.*no transform executes it"),
    (lambda p: torch.optim.Adagrad(p, initial_accumulator_value=0.1), "no transform executes it"),
]


@pytest.mark.parametrize("build, law", REFUSALS)
def test_a_step_no_transform_executes_is_refused_with_its_law(build, law):
    """Structural refusals: a running maximum, a step sized by its own past steps, a closure, a sparse gradient, a
    schedule fixed in steps, an ascent, a filter after a normaliser: each named by the law the trace found."""
    with pytest.raises(ValueError, match=f"group 0: .*{law}"):
        _read(build)


@pytest.mark.parametrize("build, name", [
    (torch.optim.RMSprop, "sgd_no_momentum_entry_moment_beta0.99"),
    (lambda p: torch.optim.RMSprop(p, alpha=0.9), "sgd_no_momentum_entry_moment_beta0.9"),
    (torch.optim.NAdam, "nadam_decay0.004"),
    (lambda p: torch.optim.NAdam(p, momentum_decay=0.002), "nadam_decay0.002"),
])
def test_a_read_settings_name_carries_its_value_and_is_rebuilt_at_it(build, name):
    """A read group states alpha or psi, so its name carries it; `transform_named` rebuilds that transform, not the
    variant at its default."""
    read = _read(build).transform
    assert read.name == name and transform_named(name) == read


@pytest.mark.parametrize("name", ["nadam_decay0.0040", "nadam_decay", "nadam_psi0.004", "adam_beta0.9"])
def test_a_name_no_transform_carries_is_refused(name):
    with pytest.raises(ValueError, match="unknown transform name"):
        transform_named(name)


class Renamed(torch.optim.AdamW):
    """A subclass with its base's step."""


class SignedSGD(torch.optim.SGD):
    """A subclass whose step is another law: the sign of the gradient."""

    def step(self, closure=None):
        for group in self.param_groups:
            for p in group["params"]:
                p.grad.sign_()
        return super().step(closure)


def test_a_subclass_reads_the_step_it_executes():
    """Nothing reads the class: a subclass with its base's step is its base's descriptor, one overriding the step is
    read by the overriding law (a sign step no transform executes without a filter: refused, not read as SGD)."""
    assert _read(Renamed) == ADAM.resting_on(PROBED)
    with pytest.raises(ValueError, match="positive.*no transform executes it"):
        _read(lambda p: SignedSGD(p, lr=0.1))


def _hooked(p):
    optimizer = torch.optim.SGD(p, lr=0.1)

    def sign_grads(optimizer, args, kwargs):
        for group in optimizer.param_groups:
            for q in group["params"]:
                q.grad.sign_()
    optimizer.register_step_pre_hook(sign_grads)
    return optimizer


def _patched(p):
    optimizer = torch.optim.Adam(p)
    stock = optimizer.step

    def step(closure=None):
        for group in optimizer.param_groups:
            for q in group["params"]:
                q.grad.mul_(q.grad.abs())
        return stock(closure)
    optimizer.step = step
    return optimizer


@pytest.mark.parametrize("build", [_hooked, _patched], ids=["step pre-hook", "instance-patched step"])
def test_a_hook_or_a_step_replaced_on_the_instance_is_traced(build):
    """The optimizer's own step object is traced, so what a pre-hook or a patched ``step`` does to the gradient is
    part of the law: neither is read as the class's plain step."""
    with pytest.raises(ValueError, match="no transform executes it"):
        _read(build)


def _scheduled(p):
    optimizer = torch.optim.AdamW(p, lr=0.01)
    torch.optim.lr_scheduler.LinearLR(optimizer, start_factor=0.1)
    return optimizer


def _cycled(p):
    optimizer = torch.optim.SGD(p, lr=0.1, momentum=0.9)
    torch.optim.lr_scheduler.OneCycleLR(optimizer, max_lr=0.1, total_steps=10)
    return optimizer


def _negative(p):
    optimizer = torch.optim.SGD(p, lr=0.1)
    optimizer.param_groups[0]["lr"] = -0.1
    return optimizer


def _hooked_parameter(p):
    params = list(p)
    params[0].register_hook(torch.sign)
    return torch.optim.SGD(params, lr=0.1)


def _projected(p):
    params = list(p)
    optimizer = torch.optim.SGD(params, lr=0.1)
    optimizer.register_step_post_hook(lambda *_: [q.data.div_(q.norm()) for q in params])
    return optimizer


@pytest.mark.parametrize("build, reason", [
    (hand.TwiceThroughViews, "a factor of the parameter's shape .*2.0"),      # read as 2 lr g, which no class executes
    (hand.StaleView, "writes in place to memory another tensor shares"),
    (lambda p: hand.ReversedScaled(p, c=8.0), "passes a setting or a state entry as a number"),
    (lambda p: hand.NormBranch(p, max_norm=100.0), "branches in Python on a traced value .*grad"),
    (hand.GroupCounter, "writes its param group"),
    (hand.SelfCounter, "writes its own attributes"),
    (hand.SharedState, "writes state beside its parameters'"),
    (hand.GroupTrust, "reads the group's other parameters"),
    (_projected, "writes the optimizer's parameters themselves"),
    (lambda p: hand.ForeachDecay(p, wd=0.5), "writes in place and returns no tensor"),
    (lambda p: hand.AssignedData(p, wd=0.5), "assigns an attribute of a tensor"),
    (hand.DictCounter, "writes its own attributes"),
    (hand.RunningShare, "reads the group's other parameters"),
    (_scheduled, "an lr scheduler is attached"),            # read base_lr 0.001 for the user's 0.01
    (_cycled, "an lr scheduler is attached"),               # read beta1 0.95 for the user's 0.9, cycled each step
    (_hooked_parameter, "carries a gradient hook"),         # signSGD read as SGD
    (_negative, "lr is negative"),
    (hand.BufferOnParameter, "keeps memory on the parameter's object"),
    (hand.BufferInClass, "step 2 on the probe is not the same step on new tensors"),
    (hand.GlobalAccumulator, "step 1 on the probe is not the same step on new tensors"),
    (lambda p: hand.DataBranch(p, lambda g: torch.equal(g, torch.zeros_like(g))), "does not trace .*equal"),
    (lambda p: hand.DataBranch(p, lambda g: torch.allclose(g, torch.zeros_like(g))), "does not trace .*allclose"),
    (lambda p: hand.DataBranch(p, lambda g: not torch.is_nonzero(g.sum())), "does not trace .*data-dependent"),
    (lambda p: hand.DataBranch(p, lambda g: g.flatten().tolist()[0] == 0), "branches in Python on a traced value"),
    (hand.CoupledLARS, "weight-relative step .* carries an L2 term"),
], ids=lambda case: getattr(case, "__name__", None))
def test_a_step_the_trace_of_one_parameter_does_not_carry_is_refused(build, reason):
    """Each was read as plain SGD at its lr: a write lost through a second view, a stale view, rsub's alpha on the
    wrong operand, a branch on the gradient baked in, memory outside the parameter's state, a norm over the group,
    a hook projecting the model; a scheduler's point on its schedule read as the base lr or beta1, a tensor hook
    changing the gradient before the step, a negative lr's ascent; a heavy ball's buffer kept on the parameter, in a
    class dict or a module global, a branch on a Python value of the gradient's data; LARS on an L2 gradient, whose
    relative step is derived with decoupled decay only."""
    with pytest.raises(ValueError, match=f"group 0: .*{reason}"):
        _read(build)


def test_a_write_to_a_scratch_tensor_is_not_read_into_the_step():
    """An ``out=`` write is the out tensor's, not its first operand's: plain SGD beside an unread look-ahead was
    read as Nesterov."""
    assert _read(lambda p: hand.ScratchOut(p, mu=0.9)) == Chain(PLAIN).resting_on(PROBED)


def test_reading_leaves_the_optimizer_as_it_was():
    model = MLP(4)
    optimizer = torch.optim.Adam(model.parameters())
    groups, state = optimizer.param_groups, optimizer.state
    before = [p.detach().clone() for p in model.parameters()]
    read_optimizer(optimizer, TRACED(), model)
    assert optimizer.param_groups is groups and optimizer.state is state and not state
    assert all(torch.equal(p, q) for p, q in zip(model.parameters(), before))


def test_a_refused_step_that_wrote_the_model_or_the_optimizer_leaves_both_as_they_were():
    """A post-step hook halving the weights and appending to a list the optimizer holds runs on the probe steps: the
    reading is refused and both are put back."""
    model = MLP(4)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    optimizer.seen = []

    def hook(*_):
        optimizer.seen.append(None)
        for p in model.parameters():
            p.data.mul_(0.5)
    optimizer.register_step_post_hook(hook)
    before = [p.detach().clone() for p in model.parameters()]
    with pytest.raises(ValueError, match="writes its own attributes and the optimizer's parameters themselves"):
        read_optimizer(optimizer, TRACED(), model)
    assert optimizer.seen == [] and all(torch.equal(p, q) for p, q in zip(model.parameters(), before))


def test_a_group_is_read_at_its_own_place_among_the_optimizers():
    """A step reading its group's index is each group's own: the first reads SGD, the second's 3 lr g is refused."""
    model = MLP(4)
    first, *rest = model.parameters()
    optimizer = hand.LaterGroupsTripled([{"params": [first]}, {"params": rest}])
    assert read_group(optimizer, optimizer.param_groups[0])[0] == Chain(PLAIN)
    with pytest.raises(ValueError, match="group 1: .*a factor of the parameter's shape .*3.0"):
        read_optimizer(optimizer, TRACED(), model)


def test_a_read_optimizers_derivation_states_that_its_step_was_read_on_probes():
    """`PROBED` rides on the descriptor (`Optimizer.rests_on`) into `Derivation.stated`; a preset's states none."""
    reading = _read(torch.optim.AdamW)
    assert reading == ADAM.resting_on(PROBED) != ADAM
    assert PROBED in derive_for(TRACED().graph, reading).stated
    assert PROBED not in derive_for(TRACED().graph, ADAM).stated


HANDWRITTEN = [
    (hand.HandAdamW, ADAM),
    (lambda p: hand.HandMomentum(p, momentum=0.8), Chain(Identity())),
    (hand.HandLion, Chain(Elementwise(damped=False))),
    (hand.HandLARS, Chain(Relative(Identity(form=Momentum.EMA)))),
    (hand.HandLAMB, Chain(Relative(Elementwise()))),
]


@pytest.mark.parametrize("build, expected", HANDWRITTEN)
def test_a_handwritten_optimizer_reads_as_the_transform_whose_step_it_is(build, expected):
    """A step written by hand (a Python int step count, out-of-place updates, its own state names) with a
    transform's update law reads as that transform; a trust ratio as `Relative` over the law it normalises."""
    optimizer = build(nn.Linear(4, 3, bias=False).parameters())
    assert read_group(optimizer, optimizer.param_groups[0])[0] == expected


def test_a_handwritten_optimizers_base_values_are_the_settings_its_law_reads():
    model = MLP(4)
    reading = read_optimizer(hand.HandAdamW(model.parameters(), lr=3e-4, betas=(0.8, 0.95), eps=1e-6,
                                            weight_decay=0.05), TRACED(), model)
    assert reading.bases == {"base_lr": 3e-4, "base_eps": 1e-6, "base_weight_decay": 0.05, "base_betas": (0.8, 0.95)}


def _weights_and_biases(model):
    named = list(model.named_parameters())
    return ([p for n, p in named if "weight" in n], [p for n, p in named if n.endswith("bias")])


@pytest.mark.parametrize("kind, setting, first, second, values", [
    (torch.optim.SGD, "base_lr", {"lr": 0.1}, {"lr": 0.2}, (0.1, 0.2)),
    (torch.optim.SGD, "base_weight_decay", {"weight_decay": 0.01}, {}, (0.01, None)),
    (torch.optim.AdamW, "base_weight_decay", {"weight_decay": 0.1}, {"weight_decay": 0.0}, (0.1, None)),
    (torch.optim.AdamW, "base_betas", {"betas": (0.9, 0.99)}, {"betas": (0.8, 0.99)}, ((0.9, 0.99), (0.8, 0.99))),
    (torch.optim.AdamW, "base_eps", {"eps": 1e-8}, {"eps": 1e-6}, (1e-8, 1e-6)),
])
def test_groups_differing_in_a_base_value_give_each_engine_parameter_its_own(kind, setting, first, second, values):
    """Weights read the first group's base value, biases the second's (no weight decay: None)."""
    model = MLP(4)
    weights, biases = _weights_and_biases(model)
    optimizer = kind([{"params": weights, **first}, {"params": biases, **second}], lr=0.1)
    reading = read_optimizer(optimizer, TRACED(), model)
    assert reading.bases[setting] == {name: values[name.endswith("bias")] for name in TRACED().graph.params}


@pytest.mark.parametrize("momenta", [(0.5, 0.5), (0.9, 0.5), (0.0, 0.5)])
def test_sgd_momentum_is_each_groups_beta1_and_renders_as_read(momenta):
    """torch's SGD momentum is carried as each group's base beta1, so its stock groups run it, and a caller's own
    base_betas beside the reading's is a TypeError, never a silent override."""
    traced, model = TRACED(), MLP(4)
    weights, biases = _weights_and_biases(model)
    optimizer = torch.optim.SGD([{"params": weights, "momentum": momenta[0]},
                                 {"params": biases, "momentum": momenta[1]}], lr=0.1)
    reading = read_optimizer(optimizer, traced, model)
    rules = parameterize(derive_for(traced.graph, reading.optimizer), reading.optimizer)
    render = dict(reference={"width": 4}, optimizer=reading.optimizer, stock=True, **reading.bases)
    groups = traced.param_groups(model, rules, {"width": 4}, **render)
    assert {g["name"]: g["momentum"] for g in groups} == \
        {n: momenta[n.endswith("bias")] for n in traced.graph.params}
    with pytest.raises(TypeError, match="base_betas"):
        traced.param_groups(model, rules, {"width": 4}, base_betas=(0.9, 0.999), **render)


def _groups_by_form(model, nesterov_weights=True):
    weights, biases = _weights_and_biases(model)
    return torch.optim.SGD([{"params": weights, "nesterov": nesterov_weights, "momentum": 0.9}, {"params": biases}],
                           lr=0.1, momentum=0.9)


def test_groups_reading_different_descriptors_key_an_assignment_by_engine_name():
    model = MLP(4)
    descriptor = read_optimizer(_groups_by_form(model), TRACED(), model).optimizer
    assert isinstance(descriptor, Assignment)
    geometry = param_geometry(TRACED().graph)
    for name, param in TRACED().graph.params.items():
        form = Momentum.NESTEROV if name.endswith("weight") else Momentum.HEAVY_BALL
        assert descriptor.transform_for(param, geometry[name]) == Identity(form=form), name


@pytest.mark.parametrize("model_of, match", [
    (lambda model: [model.fc1.weight], "is trained in the trace but by no optimizer"),
    (lambda model: [*model.parameters(), nn.Parameter(torch.zeros(1))], "not one of model's"),
])
def test_a_parameter_the_optimizer_does_not_train_or_the_model_does_not_hold_is_refused(model_of, match):
    model = MLP(4)
    with pytest.raises(ValueError, match=match):
        read_optimizer(torch.optim.AdamW(model_of(model)), TRACED(), model)


class Adapted(MLP):
    def __init__(self, width):
        super().__init__(width)
        self.adapter = nn.Linear(2, 2)


def _unfrozen():
    model = MLP(4)
    frozen = trace(lambda width: _freeze(MLP(width)), lambda model: (torch.randn(16, 8),), widths=(4, 8),
                   layouts={"x": "BF"}, objective=MSE)
    return model, frozen


def _freeze(model):
    model.fc1.weight.requires_grad_(False)
    return model


@pytest.mark.parametrize("case, match", [
    (lambda: (Adapted(4), TRACED()), "adapter.weight is stepped by an optimizer but not in the trace"),
    (_unfrozen, "fc1.weight is stepped by an optimizer but frozen in the trace"),
], ids=["a module the trace lacks", "unfrozen after the trace"])
def test_a_parameter_stepped_without_a_derived_rule_is_refused(case, match):
    """The optimizer's trained set must be the trace's: a stepped parameter the trace holds fixed or lacks got no
    rule and no mention."""
    model, traced = case()
    with pytest.raises(ValueError, match=match):
        read_optimizer(torch.optim.AdamW(model.parameters()), traced, model)


def test_a_parameter_frozen_after_the_trace_is_refused():
    model = MLP(4)
    model.fc1.weight.requires_grad_(False)
    with pytest.raises(ValueError, match="requires_grad=False"):
        read_optimizer(torch.optim.AdamW(model.parameters()), TRACED(), model)


class Block(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.linear = nn.Linear(width, width, bias=False)

    def forward(self, x):
        return x + torch.tanh(self.linear(x))


class Stacked(nn.Module):
    def __init__(self, width, depth):
        super().__init__()
        self.inp = nn.Linear(8, width, bias=False)
        self.blocks = nn.ModuleList(Block(width) for _ in range(depth))
        self.out = nn.Linear(width, 2, bias=False)

    def forward(self, x):
        x = self.inp(x)
        for block in self.blocks:
            x = block(x)
        return self.out(x)


def _stacked_groups(model, nesterov):
    """One group per parameter; ``nesterov`` says which names run it."""
    groups = [{"params": [p], "nesterov": nesterov(n)} for n, p in model.named_parameters()]
    return torch.optim.SGD(groups, lr=0.1, momentum=0.9)


def test_a_stacks_per_block_groups_are_read_by_the_representative_blocks_name():
    """Every block's group is read, not only the traced block's: blocks that agree give one rule for the engine's
    parameter, a block that differs is refused."""
    x = torch.randn(16, 8)
    traced = trace(Stacked, lambda model: (x,), None, {"x": "BF"}, axes={"width": (4, 8), "depth": (1, 2)},
                   objective=MSE)
    model = Stacked(4, 3)
    descriptor = read_optimizer(_stacked_groups(model, lambda n: n.startswith("blocks")), traced, model).optimizer
    geometry = param_geometry(traced.graph)
    forms = {name: descriptor.transform_for(param, geometry[name]).form for name, param in traced.graph.params.items()}
    assert {name for name, form in forms.items() if form is Momentum.NESTEROV} == {
        name for name in forms if name.startswith("blocks")}
    with pytest.raises(ValueError, match="stacked block"):
        read_optimizer(_stacked_groups(model, lambda n: n == "blocks.2.linear.weight"), traced, model)
    one_block_faster = [{"params": [p], "lr": 0.2 if n == "blocks.2.linear.weight" else 0.1}
                        for n, p in model.named_parameters()]
    with pytest.raises(ValueError, match="base values .* stacked block"):
        read_optimizer(torch.optim.SGD(one_block_faster, momentum=0.9), traced, model)


class Tied(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.embed = nn.Embedding(8, width)
        self.head = nn.Linear(width, 8, bias=False)
        self.head.weight = self.embed.weight

    def forward(self, tokens):
        return self.head(self.embed(tokens))


def test_tied_weights_read_under_their_engine_name():
    """A tied weight is one parameter under two names: its group is read for the engine's one name."""
    tokens = torch.randint(0, 8, (16,))
    traced = trace(Tied, lambda model: (tokens,), widths=(4, 8), layouts={"tokens": "B"}, objective=CROSS_ENTROPY)
    model = Tied(4)
    assert read_optimizer(torch.optim.AdamW(model.parameters()), traced, model).optimizer == ADAM.resting_on(PROBED)


def test_a_parametrized_modules_stored_parameters_are_matched_by_their_original_names():
    """The engine names a parametrized tensor by its original name (`Traced.engine_name`)."""
    model = MLP(4)
    torch.nn.utils.parametrize.register_parametrization(model.fc1, "weight", nn.Identity())
    descriptor = read_optimizer(_groups_by_form(model), TRACED(), model).optimizer
    geometry = param_geometry(TRACED().graph)
    param = TRACED().graph.params["fc1.weight"]
    assert descriptor.transform_for(param, geometry["fc1.weight"]).form is Momentum.NESTEROV


def test_momentum_free_sgd_reads_no_beta1():
    """torch's momentum=0 has no buffer: the engine's step, filter and stock group ignore beta1."""
    plain = Identity(memory_class=MemoryClass.FIXED, form=None)
    g, state = torch.tensor([1.0, -2.0]), {}
    for _ in range(3):
        assert torch.equal(plain.execute(g, state, 1, (0.9, 0.99), 0.0), g)
    assert plain.momentum_filter((0.9, 0.99))(np.arange(3)).tolist() == [1.0, 0.0, 0.0]
    traced, model = TRACED(), MLP(4)
    descriptor = read_optimizer(torch.optim.SGD(model.parameters(), lr=0.1), traced, model).optimizer
    rules = parameterize(derive_for(traced.graph, descriptor), descriptor)
    groups = traced.param_groups(model, rules, {"width": 4}, 0.1, reference={"width": 4}, base_betas=(0.9, 0.99),
                                 optimizer=descriptor, stock=True)
    assert {(g["stock"], g["momentum"]) for g in groups} == {("SGD", 0.0)}


def test_first_step_readings_follow_the_momentum_form():
    """Nesterov's first step is (1 + mu) G: the first-step constants scale by it, and the certificates, which read lr G,
    certify no update coefficient for it."""
    heavy, nesterov = Identity(), Identity(form=Momentum.NESTEROV)
    law = SimpleNamespace(grad_f2=lambda: 4.0)
    betas = (0.9, 0.99)
    one, other = heavy.first_step(law, betas), nesterov.first_step(law, betas)
    assert (other.gain, other.fro) == pytest.approx((1.9 * one.gain, 1.9 * one.fro))
    assert (heavy.step_form, PLAIN.step_form, nesterov.step_form) == (StepForm.SGD, StepForm.SGD, None)
    graph = Graph()
    feature, hidden, output = graph.dim("feature"), graph.dim("channel", width=1), graph.dim("result")
    value = graph.bias(graph.linear(graph.input("sample", feature), hidden, "first"), "shift")
    graph.loss(graph.linear(value, output, "last"), CROSS_ENTROPY)
    reasons = {}
    for transform in (heavy, nesterov):
        descriptor = Chain(transform)
        spec = CertificateDerivation("Mlp", "mlp", lambda: derive_for(graph, descriptor), descriptor, MultiplierFree())
        _, _, targets, _ = certify(spec)
        reasons[transform.form] = {t.target: t for t in targets if t.target.startswith("mu[")}
    assert any(t.certified for t in reasons[Momentum.HEAVY_BALL].values())
    assert all(not t.certified and "no first-step coefficient" in t.reason
               for t in reasons[Momentum.NESTEROV].values())


def test_dampened_momentum_is_its_stationary_filter_less_its_first_step_term():
    """torch's M_1 = G, M <- mu M + (1 - d) G is the stationary filter (1 - d) mu^k on the gradients less the zero-state
    term -d mu^T on the first (`Transform.zero_state_term`, read by the capture ledger), so its first step is G."""
    torch.manual_seed(0)
    transform, betas = _read(lambda p: torch.optim.SGD(p, lr=0.1, momentum=0.9, dampening=0.3)).transform, (0.9, 0.99)
    weight = nn.Parameter(torch.zeros(5, dtype=torch.float64))
    optimizer = torch.optim.SGD([weight], lr=0.1, momentum=0.9, dampening=0.3)
    grads = torch.randn(6, 5, dtype=torch.float64)
    stationary, start = transform.momentum_filter(betas), transform.zero_state_term(betas)
    for t, grad in enumerate(grads):
        weight.grad = grad.clone()
        optimizer.step()
        expected = sum(stationary(k) * grads[t - k] for k in range(t + 1)) - start(t) * grads[0]
        torch.testing.assert_close(optimizer.state[weight]["momentum_buffer"], expected)
    law = SimpleNamespace(grad_f2=lambda: 4.0)
    assert transform.first_step(law, betas) == Identity().first_step(law, betas)


def test_nesterov_derives_heavy_balls_rules():
    """The calculus's SGD step is the gradient whatever its momentum form (`Identity.entry` reads no filter), so a
    Nesterov reading derives the heavy-ball descriptor's rules."""
    graph = TRACED().graph
    nesterov = _read(lambda p: torch.optim.SGD(p, lr=0.1, momentum=0.9, nesterov=True))
    read, shipped = parameterize(derive_for(graph, nesterov), nesterov), parameterize(derive_for(graph, SGD), SGD)
    assert {n: (r.lr, r.eps, r.weight_decay) for n, r in read.items()} == \
        {n: (r.lr, r.eps, r.weight_decay) for n, r in shipped.items()}


EXECUTED = [
    (lambda params: torch.optim.SGD(params, lr=0.01, momentum=0.9, dampening=0.5), (0.9, 0.999)),
    (lambda params: torch.optim.AdamW(params, lr=0.01, weight_decay=0.0, amsgrad=True), (0.9, 0.999)),
    (lambda params: torch.optim.RMSprop(params, lr=0.01, alpha=0.9), (0.9, 0.999)),
    (lambda params: torch.optim.NAdam(params, lr=0.01, betas=(0.8, 0.99), momentum_decay=0.04), (0.8, 0.99)),
    (lambda params: torch.optim.RAdam(params, lr=0.01, betas=(0.8, 0.9)), (0.8, 0.9)),
    (lambda params: torch.optim.Adagrad(params, lr=0.01), (0.9, 0.999)),
]


@pytest.mark.parametrize("build, betas", EXECUTED, ids=["dampening", "amsgrad", "rmsprop", "nadam", "radam",
                                                                     "adagrad"])
def test_a_reading_executes_its_class_step(build, betas):
    """The read transform's executed step is the torch class's own, a gradient spike included (the run max holds it);
    dampened momentum starts from the gradient itself; RMSprop's reads no beta (alpha is its descriptor's); NAdam's
    runs its momentum schedule (torch keeps its product of mu's in float32); RAdam's its un-rectified steps, then
    r_t times Adam's at eps / sqrt(1 - beta2^t); Adagrad's reads no beta (its sum never decays)."""
    torch.manual_seed(0)
    model = MLP(4)
    optimizer = build(model.parameters())
    transform = read_optimizer(optimizer, TRACED(), model).optimizer.transform
    weight = model.fc1.weight
    ours, state = weight.detach().clone(), {}
    for step in range(1, 9):
        grad = torch.randn_like(weight) * (10.0 if step == 3 else 1.0)
        optimizer.zero_grad()
        weight.grad = grad.clone()
        optimizer.step()
        ours -= 0.01 * transform.execute(grad, state, step, betas, optimizer.param_groups[0].get("eps", 0.0))
    torch.testing.assert_close(ours, weight.detach())


@pytest.mark.parametrize("build", [lambda p: torch.optim.AdamW(p, amsgrad=True), lambda p: torch.optim.RMSprop(p),
                                   lambda p: torch.optim.NAdam(p), lambda p: torch.optim.RAdam(p),
                                   lambda p: torch.optim.Adagrad(p)],
                         ids=["amsgrad", "rmsprop", "nadam", "radam", "adagrad"])
def test_degree_zero_readings_derive_adams_width_rules(build):
    """The calculus predicts a degree-0 step with eps on a degree-1 quantity (`noise_powers`), Adam's: so every
    parameter's lr and eps, biases included (a post-moment over an entrywise inner normalises vectors too), are Adam's.
    amsgrad states its run-max premise."""
    graph = TRACED().graph
    descriptor = _read(build)
    derivation = derive_for(graph, descriptor)
    adam = derive_for(graph, ADAM)
    for r in derivation.params.values():
        assert descriptor.noise_powers(r.param, r.geometry) == ADAM.noise_powers(r.param, r.geometry)
    read, shipped = parameterize(derivation, descriptor), parameterize(adam, ADAM)
    assert {n: (r.lr, r.eps) for n, r in read.items()} == {n: (r.lr, r.eps) for n, r in shipped.items()}
    stated = {s.name for s in derivation.stated}
    assert ("run-max second moment tracks V" in stated) is (descriptor.transform == Elementwise(amsgrad=True))
    assert ("nadam momentum schedule" in stated) is isinstance(descriptor.transform, ScheduledNesterov)
    assert ("radam rectification transient" in stated) is isinstance(descriptor.transform, Rectified)
    assert ("adagrad accumulation" in stated) is isinstance(descriptor.transform, Accumulated)


@pytest.mark.parametrize("response", [EpsilonResponse.CO_SCALED, EpsilonResponse.FIXED_DOMINANT])
def test_adagrads_duration_rule_is_rmsprops_at_its_effective_step(response):
    """Adagrad is lr t^-1/2 g / (sqrt(V_t) + t^-1/2 eps), V_t the uniform mean: under co-scaled eps its base lr, eps
    and decoupled decay are the uncorrected RMSprop's matched ones times K^1/2, K^1/2, K^-1/2 (lr times decay and the
    per-step decay unmoved); a fixed eps stops dominating the growing sqrt(S), so there they are undetermined."""
    graph = TRACED().graph
    adagrad = _read(torch.optim.Adagrad)
    rmsprop = _read(lambda p: torch.optim.RMSprop(p))
    scale = TrainingScale.noise_dominated(duration_exponent=Fraction(-1, 2))
    scale = TrainingScale(**{**scale.__dict__, "stationary_response": StationaryResponse.CENTRED,
                             "epsilon_response": response})
    clocked = parameter_schedules(derive_for(graph, adagrad), adagrad, scale)
    plain = parameter_schedules(derive_for(graph, rmsprop), rmsprop, scale)
    for name, s in clocked.items():
        r = plain[name]
        if response is EpsilonResponse.FIXED_DOMINANT:
            assert all(isinstance(x, Undetermined) for x in (s.lr, s.eps, s.weight_decay)), name
            continue
        half = s.steps / 2
        assert (s.lr, s.eps, s.weight_decay) == (r.lr + half, r.eps + half, r.weight_decay - half), name
        assert s.weight_decay_decoupled == r.weight_decay_decoupled, name
        assert "step clock reading" in {a.name for a in s.assumes}, name


@pytest.mark.parametrize("decay", [0.0, 0.004, 1.0])
def test_nadams_first_step_factor_is_torchs(decay, monkeypatch):
    """`ScheduledNesterov.first_step` scales Adam's first step (sign(G) at eps -> 0) by torch.optim.NAdam's own first
    step over it: 1 + mu_2 (1 - beta1) / (1 - mu_1 mu_2)."""
    from tensor_engine.step_constants import StepResponse
    betas = (0.8, 0.99)
    weight = nn.Parameter(torch.zeros(6, dtype=torch.float64))
    optimizer = torch.optim.NAdam([weight], lr=1.0, betas=betas, eps=1e-300, momentum_decay=decay)
    weight.grad = torch.tensor([3.0, -2.0, 0.5, -1e-3, 7.0, -4.0], dtype=torch.float64)
    optimizer.step()
    measured = -weight.detach() / weight.grad.sign()
    monkeypatch.setattr(Elementwise, "first_step", lambda self, law, betas: StepResponse(1.0, 1.0))
    factor = ScheduledNesterov(decay=decay).first_step(None, betas)
    torch.testing.assert_close(measured, torch.full_like(measured, factor.gain))
    assert factor.fro == factor.gain


@pytest.mark.parametrize("decay", [0.0, 0.004, 1.0])
@pytest.mark.parametrize("beta1", [0.5, 0.9])
def test_nadams_weights_lie_between_its_stationary_filters_half_and_the_nesterov_filter(decay, beta1):
    """Each executed numerator weight (an impulse per entry, so entry j holds lag t - j at step t) is at most the
    Nesterov filter's (1 + beta1 on g, beta1^(k+1) at lag k: its step bound) and at least half the stationary
    filter's at lag k >= 1, the g weight at least 1 - beta1 (`NADAM_SCHEDULE`: so a growing bound grows the step)."""
    betas, steps = (beta1, 0.999), 40
    transform, adam = ScheduledNesterov(decay=decay), Elementwise(memory_class=MemoryClass.FIXED)
    nesterov, stationary = Momentum.NESTEROV.filter(beta1), transform.momentum_filter(betas)
    state, inner = {}, {}
    for t in range(1, steps + 1):
        g = torch.zeros(steps, dtype=torch.float64)
        g[t - 1] = 1.0
        step = transform.execute(g, state, t, betas, 1.0)
        _, divisor = adam.moments(g, inner, betas, 1.0)
        weights = (step * divisor)[:t].flip(0).numpy()     # lag k = t - 1 - j
        lags = np.arange(t)
        assert np.all(weights <= nesterov(lags) * (1 + 1e-12))
        assert weights[0] >= 1 - beta1 - 1e-12
        assert np.all(weights[1:] >= stationary(lags[1:]) / 2 * (1 - 1e-12))
    with pytest.raises(ValueError, match="unbounded over the run"):
        check_betas(transform, (0.9, 0.8), "g")      # the Nesterov pair's ratio beta1^2 = 0.81 >= beta2
    check_betas(transform, (0.9, 0.82), "g")


def test_amsgrads_run_max_bounds_its_step_where_adams_grows():
    """At beta2 < beta1^2 Adam's step is unbounded over the run (refused); amsgrad's |m_hat| / sqrt(max V) is at most
    max_s |g_s| / sqrt(V_s) <= (1 - beta2)^-1/2, so the same betas are accepted, and the witness history that grows
    Adam's step leaves amsgrad's within that bound."""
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


TOKENS = torch.randint(0, 64, (2, 16))
GPT_TRACED = cache(lambda: trace(lambda width, depth: GPT(width, n_layer=depth), lambda model: (TOKENS,), None,
                                 {"idx": "BT"}, axes={"width": (32, 64), "depth": (1, 2)}))


def _nanogpt_adamw(model):
    """Decay on the matrices, none on biases and norms, and a faster embedding group without decay."""
    embeddings = {"wte.weight", "wpe.weight"}
    named = list(model.named_parameters())
    return torch.optim.AdamW([
        {"params": [p for n, p in named if p.dim() >= 2 and n not in embeddings], "weight_decay": 0.1},
        {"params": [p for n, p in named if p.dim() < 2], "weight_decay": 0.0},
        {"params": [p for n, p in named if n in embeddings], "weight_decay": 0.0, "lr": 3e-3},
    ], lr=1e-3, betas=(0.9, 0.95), eps=1e-8)


def test_adamw_without_decay_on_biases_and_norms_renders_each_groups_base():
    """A small transformer under nanoGPT's AdamW groups derives with Adam's rules; every rendered group (stacked blocks
    past the traced ones included) scales its own group's lr and weight decay by the engine's exponents, biases and
    norms get no decay, and the generated standalone groups are the same."""
    traced, model = GPT_TRACED(), GPT(32, n_layer=2)
    optimizer = _nanogpt_adamw(model)
    reading = read_optimizer(optimizer, traced, model)
    assert reading.optimizer == ADAM.resting_on(PROBED)
    assert reading.bases["base_betas"] == (0.9, 0.95) and reading.bases["base_eps"] == 1e-8
    derivation = derive_for(traced.graph, ADAM)
    rules = parameterize(derivation, ADAM)
    scale = {"width": 64, "depth": 3}
    target = GPT(64, n_layer=3)
    code = generate(traced, target, rules, scale, **reading.bases, reference=traced.bases,
                    premises=coefficient_premises(derivation))
    traced.apply_multipliers(target, rules, scale)
    groups = traced.param_groups(target, rules, scale, **reading.bases, reference=traced.bases, stock=True)
    ratios = traced.ratios(scale)
    own = {n: g for g in _nanogpt_adamw(target).param_groups for n, p in target.named_parameters()
           if any(p is q for q in g["params"])}
    assert {g["name"] for g in groups} == {n for n, _ in target.named_parameters()}
    for group in groups:
        rule, base = rules[traced.engine_name(group["name"])], own[group["name"]]
        assert group["lr"] == pytest.approx(base["lr"] * rule.lr.value(ratios)), group["name"]
        decay = base["weight_decay"] * rule.weight_decay.value(ratios)
        assert group["weight_decay"] == pytest.approx(decay) and (decay > 0) == (group["params"][0].dim() >= 2
                                                                                and base["lr"] == 1e-3), group["name"]
    got = code.load()["param_groups"](target)
    assert [(g["name"], g["lr"], g["weight_decay"], g["betas"], g["eps"]) for g in got] == \
        [(g["name"], g["lr"], g["weight_decay"], g["betas"], g["eps"]) for g in groups]
    torch.optim.AdamW(got)


def test_coupled_l2_on_some_groups_reads_each_groups_lambda():
    """Adam's weight_decay couples into the gradient: the decayed group reads the coupled descriptor and its own lambda,
    the other group neither, and the engine's groups carry each."""
    traced, model = TRACED(), MLP(4)
    weights, biases = _weights_and_biases(model)
    reading = read_optimizer(torch.optim.Adam([{"params": weights, "weight_decay": 0.1}, {"params": biases}]),
                             traced, model)
    training = TrainingScale(Mono.of(tokens="-1/2"), axis_ranges=(("batch", 16, 64), ("tokens", 4096, 16384)),
                             mean_noise_ratio=1, duration_exponent=Fraction(-1, 2))     # the matched horizon
    rules = parameterize(derive_for(traced.graph, reading.optimizer), reading.optimizer, training=training)
    ratios = {"width": 2, "batch": 1, "tokens": 4}
    groups = param_groups(dict(model.named_parameters()), rules, ratios, **reading.bases, optimizer=reading.optimizer,
                          graph=traced.graph)
    for group in groups:
        rule, coupled = rules[group["name"]], group["name"].endswith("weight")
        assert rule.gradient_coupled_l2 == coupled == group.get("gradient_coupled_l2", False), group["name"]
        assert group["weight_decay"] == (pytest.approx(0.1 * rule.weight_decay.value(ratios)) if coupled else 0.0)


def _muon_and_adamw(model, **settings):
    """torch.optim.Muon on ``model``'s matrices (it takes 2-d parameters only) beside AdamW on its biases."""
    weights, biases = _weights_and_biases(model)
    return [torch.optim.Muon(weights, **settings), torch.optim.AdamW(biases)]


@pytest.mark.parametrize("settings", [{}, {"nesterov": False, "momentum": 0.9}, {"adjust_lr_fn": "match_rms_adamw"},
                                      {"adjust_lr_fn": "spectral_unclamped"}], ids=str)
def test_muon_beside_adamw_executes_torchs_steps(settings):
    """torch.optim.Muon reads as its momentum's EMA (Nesterov's lerp), the bfloat16 quintic over max(||M||_F, eps) and
    its adjust_lr_fn's shape factor (`update_norms.ShapeScaled`): the read step is torch's, a spike and its decoupled
    decay lr * weight_decay (the unadjusted lr) included; AdamW's groups read Adam for the biases."""
    torch.manual_seed(0)
    model = MLP(4)
    optimizers = _muon_and_adamw(model, lr=0.01, weight_decay=0.1, **settings)
    descriptor = read_optimizer(optimizers, TRACED(), model).optimizer
    assert isinstance(descriptor, Assignment)
    for layer in (model.fc1, model.fc2):
        weight = layer.weight
        param = SimpleNamespace(name=TRACED().engine_name(_name(model, weight)), trainable=True)
        transform = next(o for applies, o, _ in descriptor.rules if applies(param, None)).transform
        ours, state = weight.detach().clone(), {}
        for step in range(1, 7):
            grad = torch.randn_like(weight) * (10.0 if step == 3 else 1.0)
            for optimizer in optimizers:
                optimizer.zero_grad()
            weight.grad = grad.clone()
            optimizers[0].step()
            ours = ours * (1 - 0.01 * 0.1) - 0.01 * transform.execute(grad, state, step, (0.9, 0.999), 1e-7)
        torch.testing.assert_close(ours, weight.detach())


def _name(model, parameter):
    return next(n for n, p in model.named_parameters() if p is parameter)


def test_muons_lr_is_its_orthogonal_steps_less_the_shape_factor():
    """A fixed per-shape factor moves only the lr: each matrix's lr is the bare bfloat16 Muon step's divided by the
    factor's exponent, sqrt(max(1, fan_out / fan_in)) by default (`claims.SHAPE_SCALED_ENTRY`); eps tracks ||M||_F as
    the float32 quintic's, and its bfloat16 premise is stated."""
    graph = TRACED().graph
    model = MLP(4)
    reading = read_optimizer(_muon_and_adamw(model), TRACED(), model).optimizer
    bare = Chain(Orthogonal(form=Momentum.NESTEROV_EMA, orthogonaliser="newton_schulz_bf16"))
    read, plain = (parameterize(derive_for(graph, o), o) for o in (reading, bare))
    factors = {"fc1.weight": Mono.of(width=Fraction(1, 2)), "fc2.weight": Mono()}     # (A, B): (hidden, 8), (2, hidden)
    for name, factor in factors.items():
        assert read[name].lr == plain[name].lr - factor and read[name].eps == plain[name].eps
    assert "orthogonal saturated Newton-Schulz branch in bfloat16" in {s.name for s in derive_for(graph, reading).stated}


class Embedded(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.embed, self.head = nn.Embedding(8, width), nn.Linear(width, 8, bias=False)

    def forward(self, tokens):
        return self.head(self.embed(tokens))


@pytest.mark.parametrize("adjust, refused", [("original", True), ("match_rms_adamw", False)])
def test_muon_on_a_table_stored_transposed_is_refused_where_its_factor_reads_the_stored_side(adjust, refused):
    """An embedding table is stored (fan-in, fan-out); torch.optim.Muon's (A, B) is the stored shape, which the
    derivation would read as (fan-out, fan-in): refused unless the factor is symmetric in the two."""
    tokens = torch.randint(0, 8, (16,))
    traced = trace(Embedded, lambda model: (tokens,), widths=(4, 8), layouts={"tokens": "B"},
                   objective=CROSS_ENTROPY)
    model = Embedded(4)
    optimizer = torch.optim.Muon(model.parameters(), adjust_lr_fn=adjust)
    if refused:
        with pytest.raises(ValueError, match="embed.weight is stored \\(fan-in, fan-out\\)"):
            read_optimizer(optimizer, traced, model)
    else:
        assert read_optimizer(optimizer, traced, model).optimizer.name


def test_a_transposed_matrix_reads_its_factor_on_the_stored_rows():
    """torch.optim.Muon's (A, B) is the stored shape: stored (in, out) (an embedding table), A is the fan-in side."""
    step = ShapeScaled(Orthogonal(), 1.0, ((0, 0), (Fraction(1, 2), Fraction(-1, 2))))
    fan_in, fan_out = Mono.of(width=1), Mono()
    assert step.transposed().entry(Mono(), fan_in, fan_out) == step.entry(Mono(), fan_out, fan_in)
    assert step.transposed().entry(Mono(), fan_in, fan_out) != step.entry(Mono(), fan_in, fan_out)


def test_a_muon_groups_unknown_adjust_lr_fn_reads_the_factor_it_executes():
    """torch checks only the constructor's adjust_lr_fn; a group's other name steps by a factor of 1, which the
    trace reads: the orthogonal step without a shape factor."""
    optimizer = torch.optim.Muon(nn.Linear(4, 4, bias=False).parameters())
    optimizer.param_groups[0]["adjust_lr_fn"] = "none"
    assert read_group(optimizer, optimizer.param_groups[0])[0] == Chain(
        Orthogonal(momentum=0.95, form=Momentum.NESTEROV_EMA, orthogonaliser="newton_schulz_bf16"))


@pytest.mark.parametrize("settings", [{"ns_steps": 6}, {"ns_coefficients": (3.0, -3.2, 1.2)}])
def test_muon_off_the_derived_quintic_is_refused(settings):
    """Its law is no orthogonaliser's executed step: the engine's are the quintic at its coefficients and steps."""
    with pytest.raises(ValueError, match="Muon group 0: .*no transform executes it"):
        model = MLP(4)
        read_optimizer(_muon_and_adamw(model, **settings), TRACED(), model)


def test_a_parameter_two_optimizers_hold_is_refused():
    model = MLP(4)
    optimizers = [torch.optim.Muon([model.fc1.weight, model.fc2.weight]), torch.optim.AdamW(model.parameters())]
    with pytest.raises(ValueError, match="held by two optimizers"):
        read_optimizer(optimizers, TRACED(), model)


class Gated(nn.Module):
    """A (1, width) gain: 2-d in torch, a vector parameter to the engine."""
    def __init__(self, width):
        super().__init__()
        self.fc = nn.Linear(8, width)
        self.gain = nn.Parameter(torch.ones(1, width))

    def forward(self, x):
        return self.fc(x) * self.gain


def test_a_two_d_parameter_the_engine_does_not_derive_as_one_matrix_is_refused_for_muon():
    """torch.optim.Muon orthogonalises every 2-d tensor whole; a gain the engine derives as entries (or a stack) has
    another executed step: refused, not read as a matrix."""
    x = torch.randn(16, 8)
    traced = trace(Gated, lambda model: (x,), widths=(4, 8), layouts={"x": "BF"}, objective=MSE)
    model = Gated(4)
    optimizers = [torch.optim.Muon([model.fc.weight, model.gain]), torch.optim.AdamW([model.fc.bias])]
    with pytest.raises(ValueError, match="gain is stepped as one matrix"):
        read_optimizer(optimizers, traced, model)


def test_radams_first_update_is_lr_g_at_its_steady_lr():
    """RAdam's first step is lr m_hat_1 = lr g (`Rectified.first_step_transform`): its first-step entry is SGD's at the
    lr its steady Adam step derives, so where the gradient vanishes with width so does its first step."""
    graph = TRACED().graph
    descriptor = _read(torch.optim.RAdam)
    derivation = derive_for(graph, descriptor)
    for r in derivation.params.values():
        first = descriptor.step_entry(r, Mono(), r.grad, first=True)
        assert first == Chain(PLAIN).step_entry(r, Mono(), r.grad) == r.grad
        assert descriptor.step_entry(r, Mono(), r.grad) == ADAM.step_entry(r, Mono(), r.grad)
