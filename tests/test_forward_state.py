"""`frontend._forward_state`, the digest `Traced.check_forward` caches on: invariant across the setup steps, moved by a
library object's own state or a patched library method, refusing state it cannot read."""
import ctypes
import functools
import random

import pytest
import torch
from torch import nn

from tensor_engine import ADAM, parameterize
from tensor_engine import frontend
from tensor_engine.errors import FrontendError
from tensor_engine.parameterization import MultiplierFree, UnitInit, factor_branches
from tests.setup_cases import CASES, SEQ, derived_case, traced_case

SCALE = {"width": 16, "depth": 4}


class Block(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.fc = nn.Linear(width, width)

    def forward(self, x):
        return x + self.fc(torch.relu(x))


class Stack(nn.Module):
    def __init__(self, width, depth):
        super().__init__()
        self.inp, self.head = nn.Linear(8, width), nn.Linear(width, 8)
        self.blocks = nn.ModuleList(Block(width) for _ in range(depth))

    def forward(self, x):
        x = self.inp(x)
        for block in self.blocks:
            x = block(x)
        return self.head(x)


@pytest.mark.parametrize("gauge", [MultiplierFree(), UnitInit()], ids=lambda g: g.name)
@pytest.mark.parametrize("name", ["mlp", "free", "marker", "tied"])
def test_init_and_apply_multipliers_leave_the_forward_state_as_it_was(name, gauge):
    d = derived_case(name)
    rules = parameterize(d, ADAM, gauge=gauge)
    scale = CASES[name][3]
    traced, model = traced_case(name), CASES[name][0](scale)
    before = frontend._forward_state(model)
    traced.init_(model, rules, scale)
    assert frontend._forward_state(model) == before
    traced.apply_multipliers(model, rules, scale, d.factors, branches=factor_branches(d),
                             **({"derivation": d, "seq_len": SEQ[name]} if gauge.unit else {}))
    assert frontend._forward_state(model) == before


class _Buffered(ctypes.Structure):
    """A value held in a C buffer: no attribute or slot reads it."""
    _fields_ = [("k", ctypes.c_double)]


def test_a_library_instances_own_state_is_read_and_its_code_by_name():
    """A torch object a block holds (its class's code is an installed distribution's: encoded by name, not walked into
    its globals): the digest repeats, and a change to the instance's own state moves it."""
    model = Stack(*SCALE.values())
    model.blocks[2].law = torch.distributions.Normal(torch.zeros(()), torch.ones(()))
    before = frontend._forward_state(model)
    assert frontend._forward_state(model) == before
    model.blocks[2].law.loc.fill_(1.0)
    assert frontend._forward_state(model) != before


def test_state_outside_attributes_and_slots_is_refused():
    model = Stack(*SCALE.values())
    model.blocks[2].opaque = _Buffered(1.0)
    with pytest.raises(FrontendError, match="tests.test_forward_state._Buffered, which holds .* bytes outside its "
                                            "attributes and slots .* no repr shows them"):
        frontend._forward_state(model)


class _Partial(functools.partial):
    pass


class _Seeded(random.Random):
    """Its generator's state lives in C, and its repr shows none of it."""


class _Failure(Exception):
    """C-level state its repr shows (the args)."""


def test_c_level_state_a_repr_shows_or_a_partial_holds_is_read_and_a_hidden_one_refused():
    model = Stack(*SCALE.values())
    model.blocks[2].call, model.blocks[2].failure = _Partial(torch.mul, 2.0), _Failure(1.0)
    before = frontend._forward_state(model)
    model.blocks[2].call, model.blocks[2].failure = _Partial(torch.mul, 3.0), _Failure(2.0)
    assert frontend._forward_state(model) != before
    model.blocks[2].failure = _Failure(1.0)
    assert frontend._forward_state(model) != before         # the partial's argument alone
    model.blocks[2].rng = _Seeded(0)
    with pytest.raises(FrontendError, match="_Seeded, which holds .* no repr shows them"):
        frontend._forward_state(model)


def test_a_patched_library_method_moves_the_digest(monkeypatch):
    model = Stack(*SCALE.values())
    before = frontend._forward_state(model)
    monkeypatch.setattr(nn.Linear, "forward", lambda self, x: 2 * x)
    assert frontend._forward_state(model) != before
