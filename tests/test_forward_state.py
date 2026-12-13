"""`frontend._forward_state`, the digest `Traced.check_forward` caches on: invariant across the setup steps, moved by a
library object's own state or a patched library method, refusing state it cannot read; and the cached check against
the fresh one over a fixed library of module mutators (the subclass overrides are the method digest's MRO order)."""
import ctypes
import functools
import random

import pytest
import torch
from torch import nn
from torch.nn.utils import parametrize

from tensor_engine import ADAM, derive_for, parameterize, trace
from tensor_engine import frontend
from tensor_engine.errors import FrontendError
from tensor_engine.parameterization import MultiplierFree, UnitInit, factor_branches
from tests.cached import cache
from tests.setup_cases import CASES, SEQ, derived_case, traced_case

SCALE = {"width": 16, "depth": 4}


class Helper:
    """A callback receiver whose bound method a block holds."""

    def __init__(self, k):
        self.k = k

    def apply(self, h):
        return h * self.k


class Slotted:
    __slots__ = ("k",)

    def __init__(self, k):
        self.k = k


class Private:
    """A receiver keeping its scale in a private slot (stored under its mangled name)."""
    __slots__ = ("__k",)

    def __init__(self, k):
        self.__k = k

    def value(self):
        return self.__k


def _scaled_call(c):
    """A ``__call__`` scaling by the slot's value times ``c``: one code object, a cell per ``c``."""
    return lambda self, h: h * self.k * c


class SlottedCall:
    """A slotted callable: its state lives in a slot, its behaviour in ``__call__``."""
    __slots__ = ("k",)
    __call__ = _scaled_call(1.0)

    def __init__(self, k):
        self.k = k


def _closure(c):
    return lambda h: h * c


class BaseBlock(nn.Module):
    GAIN = 1.0
    scale = 0.5         # shadowed by the instance's own

    def __init__(self, width):
        super().__init__()
        self.fc = nn.Linear(width, width)
        self.scale = 1.0
        self.fn, self.bound, self.slotted, self.private = _closure(1.0), Helper(1.0).apply, Slotted(1.0), Private(1.0)
        self.call = SlottedCall(1.0)

    @property
    def prop(self):
        return 1.0

    def gain(self):
        return 1.0

    def forward(self, x):
        raise NotImplementedError


class Block(BaseBlock):
    """Overrides its base's gain, property and forward: what its forward reads is the subclass's."""
    GAIN = 1.0

    @property
    def prop(self):
        return 1.0

    def gain(self):
        return super().gain()           # the base's definition, read through ``super()``

    def forward(self, x):
        h = self.fc(torch.relu(x)) * type(self).GAIN * self.scale * self.prop * self.slotted.k * self.private.value()
        return x + self.call(self.fn(self.bound(h))) * self.gain()


class Stack(nn.Module):
    def __init__(self, width, depth):
        super().__init__()
        self.inp, self.head = nn.Linear(8, width), nn.Linear(width, 8)
        self.blocks = nn.ModuleList(Block(width) for _ in range(depth))
        self.register_buffer("mix", torch.ones(2, 2))

    def forward(self, x):
        x = self.inp(x)
        for block in self.blocks:
            x = block(x)
        return self.head(x) * (self.mix.sum() / 4)


@cache
def _stack():
    traced = trace(Stack, lambda _: (torch.randn(4, 8),), None, {"x": "BF"}, axes={"width": (8, 16), "depth": (1, 2)})
    return traced, parameterize(derive_for(traced.graph, ADAM), ADAM)


def _tie(model):
    model.blocks[3].fc.weight = model.blocks[2].fc.weight


def _set_cell(block):
    block.fn.__closure__[0].cell_contents = 2.0


# mutator name -> (where: a block index or None for the model, mutate(target, monkeypatch))
MUTATORS = {
    "subclass attribute": (None, lambda m, mp: mp.setattr(Block, "GAIN", 0.5)),
    "subclass method": (None, lambda m, mp: mp.setattr(Block, "forward",
                                                       lambda self, x: x + self.fc(torch.relu(x)) * 2)),
    "subclass property": (None, lambda m, mp: mp.setattr(Block, "prop", property(lambda self: 2.0))),
    "base attribute shadowed": (None, lambda m, mp: mp.setattr(BaseBlock, "GAIN", 0.5)),
    "instance attribute deleted": (2, lambda b, mp: delattr(b, "scale")),
    "slotted receiver": (2, lambda b, mp: setattr(b.slotted, "k", 2.0)),
    "slotted callable": (2, lambda b, mp: setattr(b.call, "k", 2.0)),
    "slotted callable implementation": (None, lambda m, mp: mp.setattr(SlottedCall, "__call__",
                                                                       lambda self, h: h * self.k * 2)),
    "slotted callable closure": (None, lambda m, mp: mp.setattr(SlottedCall, "__call__", _scaled_call(2.0))),
    "base method read through super": (None, lambda m, mp: mp.setattr(BaseBlock, "gain", lambda self: 2.0)),
    "private slot": (2, lambda b, mp: setattr(b.private, "_Private__k", 2.0)),
    "closure cell": (2, lambda b, mp: _set_cell(b)),
    "bound method receiver": (2, lambda b, mp: setattr(b.bound.__self__, "k", 2.0)),
    "buffer value": (None, lambda m, mp: m.mix.fill_(2.0)),
    "buffer stride": (None, lambda m, mp: setattr(m, "mix", m.mix.t())),
    "buffer device": (None, lambda m, mp: setattr(m, "mix", m.mix.to("meta"))),
    "tying": (None, lambda m, mp: _tie(m)),
    "requires_grad": (2, lambda b, mp: b.fc.weight.requires_grad_(False)),
    "hook": (2, lambda b, mp: b.register_forward_hook(lambda module, args, out: out * 2)),
    "parametrization": (2, lambda b, mp: parametrize.register_parametrization(b.fc, "weight", nn.Identity())),
    "block attribute": (3, lambda b, mp: setattr(b, "scale", 0.5)),
}


def _verdict(traced, model) -> str | None:
    try:
        traced.check_forward(model, SCALE)
    except FrontendError as error:
        return str(error)
    return None


def _forget(traced, model):
    """The next check of ``model`` runs afresh: neither its own nor a passed state's verdict is reused."""
    traced.checked.pop(model, None)
    traced.passed.clear()


def _mutated(name, monkeypatch):
    traced, rules = _stack()
    model = Stack(*SCALE.values())
    traced.init_(model, rules, SCALE)          # a passing setup step: the target's check is cached
    where, mutate = MUTATORS[name]
    mutate(model if where is None else model.blocks[where], monkeypatch)
    return traced, model


@pytest.mark.parametrize("name", MUTATORS)
def test_the_cached_check_refuses_whatever_the_fresh_one_refuses(name, monkeypatch):
    traced, model = _mutated(name, monkeypatch)
    warm = _verdict(traced, model)
    _forget(traced, model)
    assert warm == _verdict(traced, model)


@pytest.mark.parametrize("name", [n for n in MUTATORS if n not in ("buffer stride", "base attribute shadowed")])
def test_the_fresh_check_refuses_the_mutations_that_change_the_forward(name, monkeypatch):
    """Not vacuous: the fresh check refuses every mutation that changes what the forward computes (a transposed
    buffer keeps its values; the base's gain is shadowed by the subclass's, which the forward reads)."""
    traced, model = _mutated(name, monkeypatch)
    _forget(traced, model)
    assert _verdict(traced, model) is not None


@pytest.mark.parametrize("name", [name for name, (where, _) in MUTATORS.items() if where is not None])
def test_fold_dedup_does_not_change_the_fresh_verdict(name, monkeypatch):
    """`_check_folds` skips a fold whose blocks repeat an earlier fold's literals and state; with every fold distinct
    (each block's state digest a fresh token) the verdict is the same."""
    traced, model = _mutated(name, monkeypatch)
    _forget(traced, model)
    deduped = _verdict(traced, model)
    _forget(traced, model)
    state = frontend._forward_state
    monkeypatch.setattr(frontend, "_forward_state", lambda module: object() if module is not model else state(module))
    assert _verdict(traced, model) == deduped


def test_a_passed_state_serves_another_model_and_a_changed_state_is_checked_afresh(monkeypatch):
    """`Traced.passed`: a second build of the passed state (other parameter values) tracing alike skips the fold check;
    one whose buffer differs (planted: a forward the fresh check refuses) is checked afresh and refused."""
    traced, _ = _stack()
    first = Stack(*SCALE.values())
    traced.check_forward(first, SCALE)
    calls = []
    checked_blocks = frontend.Traced._checked_blocks
    monkeypatch.setattr(frontend.Traced, "_checked_blocks", lambda self, *args: calls.append(args) or
                        checked_blocks(self, *args))
    torch.manual_seed(1)
    redrawn = Stack(*SCALE.values())
    assert _verdict(traced, redrawn) is None and calls == []
    assert traced.checked[redrawn] == traced.checked[first]
    planted = Stack(*SCALE.values())
    planted.mix.fill_(2.0)
    assert _verdict(traced, planted) is not None and len(calls) == 1


def test_a_passed_state_still_refuses_a_hook_of_the_model_it_serves(monkeypatch):
    """`Traced.passed` skips the fold check, not the per-model checks: a second build of the passed state with a hook
    is refused without it, as the fresh check refuses it."""
    traced, _ = _stack()
    traced.check_forward(Stack(*SCALE.values()), SCALE)
    model = Stack(*SCALE.values())
    model.blocks[2].register_forward_hook(lambda module, args, out: out * 2)
    calls = []
    checked_blocks = frontend.Traced._checked_blocks
    monkeypatch.setattr(frontend.Traced, "_checked_blocks", lambda self, *args: calls.append(args) or
                        checked_blocks(self, *args))
    hit = _verdict(traced, model)
    _forget(traced, model)
    assert calls == [] and hit is not None and hit == _verdict(traced, model)


def test_a_tied_build_of_a_passed_state_is_not_served_by_it():
    """Parameter sharing is in the state key, so a tied second build of a passed state is checked afresh and
    refused."""
    traced, _ = _stack()
    first = Stack(*SCALE.values())
    traced.check_forward(first, SCALE)
    tied = Stack(*SCALE.values())
    _tie(tied)
    assert frontend._forward_state(tied) != frontend._forward_state(first)
    assert _verdict(traced, tied) is not None


@pytest.mark.parametrize("gauge", [MultiplierFree(), UnitInit()], ids=lambda g: g.name)
@pytest.mark.parametrize("name", ["mlp", "free", "marker", "tied"])
def test_init_and_apply_multipliers_leave_the_forward_state_as_it_was(name, gauge, isolated_markers):
    d = derived_case(name)
    rules = parameterize(d, ADAM, gauge=gauge)
    scale = CASES[name][3]
    traced, model = traced_case(name), CASES[name][0](scale)
    traced.set_multipliers(d.factors, scale, factor_branches(d))
    before = frontend._forward_state(model)
    traced.apply_multipliers(model, rules, scale, d.factors, branches=factor_branches(d),
                             **({"derivation": d, "seq_len": SEQ[name]} if gauge.unit else {}))
    assert frontend._forward_state(model) == before
    traced.init_(model, rules, scale)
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


class Signed(nn.Module):
    """A forward baking in its first weight's sign as a gain (2 where positive, else 1), positive in every traced
    build."""

    def __init__(self, width, depth):
        super().__init__()
        self.inp, self.head = nn.Linear(8, width), nn.Linear(width, 8)
        with torch.no_grad():
            self.inp.weight[0, 0] = 1.0

    def forward(self, x):
        gain = 2.0 if float(list(self.parameters())[0][0, 0]) > 0 else 1.0
        return self.head(self.inp(x) * gain)


def test_a_passed_state_is_not_served_to_a_build_whose_trace_differs(monkeypatch):
    """Planted: a second build of the passed state whose weight's sign changes the gain its trace bakes in is checked
    afresh and refused, as the fresh check refuses it; clean: one of the same sign passes from the cache."""
    traced = trace(Signed, lambda _: (torch.randn(4, 8),), None, {"x": "BF"}, axes={"width": (8, 16), "depth": (1, 2)})
    scale = {"width": 16, "depth": 1}
    traced.check_forward(Signed(16, 1), scale)
    clean, planted = Signed(16, 1), Signed(16, 1)
    with torch.no_grad():
        planted.inp.weight[0, 0] = -1.0
    calls = []
    checked_blocks = frontend.Traced._checked_blocks
    monkeypatch.setattr(frontend.Traced, "_checked_blocks", lambda self, *args: calls.append(args) or
                        checked_blocks(self, *args))
    verdicts = [_verdict_at(traced, model, scale) for model in (clean, planted)]
    traced.passed.clear()
    assert verdicts[0] is None and len(calls) == 1
    assert verdicts[1] is not None and verdicts[1] == _verdict_at(traced, planted, scale)


def _verdict_at(traced, model, scale) -> str | None:
    try:
        traced.check_forward(model, scale)
    except FrontendError as error:
        return str(error)
    return None
