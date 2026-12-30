"""First motion and joint-support qualifications through the traced optimizer and its consumers."""
from dataclasses import replace

import pytest
import torch
from torch import nn

from tensor_engine import SGD, core, derive, derive_for, trace
from tensor_engine import nondegeneracy as nd
from tensor_engine.errors import DerivationError
from tensor_engine.objectives import CROSS_ENTROPY
from tensor_engine.onset import EARLY_DECAY, JOINT_MOTION, orders
from tensor_engine.provenance import first_steps
from tensor_engine.step_damping import damping
from tensor_engine.stock_reading import read_optimizer


class Delayed(nn.Module):
    def __init__(self, width, activate=False):
        super().__init__()
        self.z = nn.Linear(3, width, bias=False)
        self.v = nn.Linear(width, 2, bias=False)
        nn.init.zeros_(self.z.weight)
        nn.init.zeros_(self.v.weight)
        self.g = nn.Parameter(torch.ones(width))
        self.activate = activate

    def feature(self, x):
        return (self.z(x) + 1) * self.g

    def forward(self, x):
        a = self.feature(x)
        return self.v(torch.sigmoid(a) if self.activate else a)


def _step(kind, decay, activate=False, lr=.1, *, moved=True):
    torch.manual_seed(4)
    x = torch.randn(2, 3)
    model = Delayed(4, activate)
    traced = trace(lambda w: Delayed(w, activate), lambda m: (x,), (4, 8), {"x": "BF"}, objective=CROSS_ENTROPY)
    opt = kind([{"params": [model.g], "weight_decay": decay},
                {"params": [model.z.weight, model.v.weight], "weight_decay": 0.}], lr=lr)
    desc = read_optimizer(opt, traced, model).optimizer
    before = model.feature(x)
    target = torch.tensor([1, 1])  # a balanced batch of identical features would cancel V's gradient
    nn.functional.cross_entropy(model(x), target).backward()
    assert model.g.grad is not None and not model.g.grad.any()
    opt.step()
    assert torch.equal(before, model.feature(x)) is not moved
    if lr == 11.:
        assert (model.feature(x) < 0).all()
    opt.zero_grad()
    nn.functional.cross_entropy(model(x), target).backward()
    assert model.g.grad.any()
    opt.step()
    return derive_for(traced.graph, desc), desc


@pytest.mark.parametrize("kind", [torch.optim.SGD, torch.optim.AdamW])
def test_decay_motion_does_not_imply_a_full_normalized_step(kind, monkeypatch):
    # Both factors in V(a) move: a nonzero action at the old gain cannot justify the new one.
    with pytest.raises(DerivationError, match=r"v\.weight: .*step 1.*variation"):
        _step(kind, .1, lr=11.)
    # A strictly positive operand lets the structural sweep finish, not the order calculation.
    d, opt = _step(kind, .1, activate=True)
    on = nd.onset_of(d)
    assert on.update["g"] == 2 and on.moved["g"] == on.change["mul"] == 1
    with pytest.raises(DerivationError, match="decay.*order"):
        orders(d, opt)
    _without_core(d, opt, monkeypatch)


def _without_core(d, opt, monkeypatch):
    monkeypatch.setattr(core, "_LIB", None)
    fallback = replace(d)  # discard the verified orders memo
    assert core.UNAVAILABLE in nd.onset_of(fallback, strict=False).stated
    with pytest.raises(DerivationError):
        orders(fallback, opt)


def test_no_decay_waits_for_the_gradient():
    d, opt = _step(torch.optim.SGD, 0., moved=False)
    on = nd.onset_of(d)
    assert on.update["g"] == on.moved["g"] == on.change["mul"] == 2
    assert orders(d, opt).delta[0]["mul"] is None


def test_decay_that_rounds_to_identity_does_not_certify_an_executed_step():
    d, opt = _step(torch.optim.AdamW, 1e-16, activate=True, moved=False)
    on = nd.onset_of(d)
    assert on.possible_only and EARLY_DECAY in on.stated and EARLY_DECAY in d.param_stated["g"]
    with pytest.raises(DerivationError, match="decay.*order"):
        orders(d, opt)


def test_normalized_decay_reaches_every_derivation_read(monkeypatch):
    d, opt = _step(torch.optim.Adam, .1, activate=True)
    run = orders(d, opt)
    assert run.delta[0]["mul"] is not None
    on = nd.onset_of(d)
    assert on.update["g"] == 2 and on.moved["g"] == on.change["mul"] == 1
    dates = first_steps(d.graph, orders=run)
    assert dates["delta"]["mul"] == dates["update"]["g"] == 1 and set(dates.stated) == set(run.stated)
    assert JOINT_MOTION.name in str(dates)
    report = nd.report(d, [])
    assert next(p.onset for p in report if p.name == "g") == 1
    estimate = damping(d, opt)
    assert estimate.change[0]["mul"] is not None and estimate.update("g", 1).value == d.scales["g"].mu
    _without_core(d, opt, monkeypatch)


def test_moved_gain_on_arbitrary_data_does_not_certify_an_exact_cancellation(monkeypatch):
    class Mixed(nn.Module):
        def __init__(self, width):
            super().__init__()
            self.w = nn.Linear(3, width, bias=False)
            self.v = nn.Linear(width, 2, bias=False)
            self.z = nn.Linear(3, width, bias=False)
            nn.init.zeros_(self.z.weight)
            self.g = nn.Parameter(torch.ones(width))

        def features(self, x):
            a = self.w(x) * self.g
            h = self.z(x)
            return a, h, a * h + a * (h * -1.)

        def forward(self, x):
            a, h, q = self.features(x)
            return self.v(a + h + q)

    torch.manual_seed(4)
    x = torch.randn(2, 3)
    model = Mixed(4)
    traced = trace(Mixed, lambda m: (x,), (4, 8), {"x": "BF"}, objective=CROSS_ENTROPY)
    nn.functional.cross_entropy(model(x), torch.tensor([1, 0])).backward()
    torch.optim.SGD(model.parameters(), lr=.1).step()
    _, h, q = model.features(x)
    assert (model.g != 1).any() and h.any() and not q.any()
    d = derive_for(traced.graph, SGD)
    on = nd.onset_of(d)
    assert on.nonzero["add"] == on.change["add"] == 1
    assert on.possible_only and JOINT_MOTION in on.stated
    assert JOINT_MOTION in d.stated and JOINT_MOTION in orders(d, SGD).stated
    assert JOINT_MOTION in d.param_stated["g"]
    assert JOINT_MOTION.name in nd.format_report(nd.report(d, []))
    assert JOINT_MOTION in derive(traced.graph).param_stated["g"]
    monkeypatch.setattr(core, "_LIB", None)
    assert core.UNAVAILABLE.name in nd.format_report(nd.report(d, []))
    assert core.UNAVAILABLE.name in str(first_steps(d.graph))


def test_no_live_gradient_does_not_prove_an_undeclared_decay_absent():
    class Gates(nn.Module):
        def __init__(self, width):
            super().__init__()
            self.g = nn.Parameter(torch.ones(3))
            self.z = nn.Linear(3, width, bias=False)
            self.v = nn.Linear(width, 2, bias=False)
            nn.init.zeros_(self.z.weight)
            nn.init.zeros_(self.v.weight)

        def forward(self, x):
            return self.v(self.z(x * self.g))

    x = torch.ones(2, 3)
    traced = trace(Gates, lambda m: (x,), (4, 8), {"x": "BF"}, objective=CROSS_ENTROPY)
    bare = first_steps(traced.graph)
    assert "g" not in bare["update"] and EARLY_DECAY in bare.stated
    for decay in (0., .1):
        m = Gates(4)
        opt = torch.optim.AdamW(m.parameters(), lr=.1, weight_decay=decay)
        desc = read_optimizer(opt, traced, m).optimizer
        nn.functional.cross_entropy(m(x), torch.tensor([1, 1])).backward()
        assert all(p.grad is not None and not p.grad.any() for p in m.parameters())
        opt.step()
        dates = first_steps(traced.graph, optimizer=desc)
        changed = bool((m.g != 1).any())
        assert changed == bool(decay)
        assert dates["update"].get("g") == dates["delta"].get("mul") == (1 if changed else None)
