"""Setup on the target refuses a forward that is not the traced graph at the target's scale (`Traced.check_forward`)."""
import math
import types
from fractions import Fraction

import numpy as np
import pytest
import torch
import torch.nn.functional as F
from torch import nn
from torch.nn.utils import parametrize

from tensor_engine import ADAM, CROSS_ENTROPY, EngineOptimizer, derive_for, parameterize, trace
from tensor_engine.errors import FrontendError
from tensor_engine.forward_check import Law
from tensor_engine.frontend import _forward_state, _state_of
from tensor_engine.read_log import REGISTRIES
from tensor_engine.parameterization import UnitInit, factor_branches

SETUP = ("init_", "apply_multipliers", "param_groups")


def _rules(traced):
    derivation = derive_for(traced.graph, ADAM)
    return derivation, parameterize(derivation, ADAM)


def _setup(traced, derivation, rules, model, scale, step):
    if step == "init_":
        traced.init_(model, rules, scale)
    elif step == "apply_multipliers":
        traced.apply_multipliers(model, rules, scale, factors=derivation.factors)
    else:
        traced.param_groups(model, rules, scale, base_lr=1e-3, base_eps=1e-8, base_betas=(0.9, 0.99), optimizer=ADAM,
                            reference=traced.bases)


def _refused_unchanged(traced, derivation, rules, model, scale, match):
    """Every setup step refuses ``model`` and leaves its parameters, buffers, attributes (names and plain values),
    parametrizations and hooks, and the caller's RNG, as they were."""
    state = {name: value.clone() for name, value in model.state_dict().items()}
    attributes = {name: _plain(module) for name, module in model.named_modules()}
    hooks = {name: _hooks(module) for name, module in model.named_modules()}
    rng = torch.get_rng_state()
    for step in SETUP:
        with pytest.raises(FrontendError, match=match):
            _setup(traced, derivation, rules, model, scale, step)
    assert torch.equal(torch.get_rng_state(), rng)
    assert {name: _plain(module) for name, module in model.named_modules()} == attributes
    assert model.state_dict().keys() == state.keys()
    assert all(torch.equal(model.state_dict()[name], value) for name, value in state.items())
    assert {name: _hooks(module) for name, module in model.named_modules()} == hooks
    assert not any(hasattr(module, "parametrizations") for module in model.modules())


def _hooks(module):
    return [list(getattr(module, kind)) for kind in ("_forward_hooks", "_forward_pre_hooks", "_backward_hooks")]


def _plain(module):
    """Every attribute by value (private ones too; torch's registries are compared above)."""
    return {key: _state_of(value) for key, value in vars(module).items() if key not in REGISTRIES}


def _trains(traced, derivation, rules, model, scale):
    """The full setup path runs and one optimizer step changes the parameters."""
    traced.init_(model, rules, scale)
    traced.apply_multipliers(model, rules, scale, factors=derivation.factors)
    optimizer = EngineOptimizer(traced.param_groups(model, rules, scale, base_lr=1e-3, base_eps=1e-8,
                                                    base_betas=(0.9, 0.99), optimizer=ADAM, reference=traced.bases))
    before = [p.detach().clone() for p in model.parameters()]
    model(torch.randn(2, 3, 8, 8)).square().mean().backward()
    optimizer.step()
    assert any(not torch.equal(b, p) for b, p in zip(before, model.parameters()))


class Denoiser(nn.Module):
    """The review's image denoiser: a 3 -> width -> 3 convolution stack with an output gain policy."""

    def __init__(self, width, capped):
        super().__init__()
        self.inp = nn.Conv2d(3, width, 3, padding=1)
        self.mid = nn.Conv2d(width, width, 3, padding=1)
        self.head = nn.Conv2d(width, 3, 3, padding=1)
        self.output_gain = min(1.0, 128.0 / width) if capped else 1.0

    def forward(self, x):
        return self.head(torch.relu(self.mid(torch.relu(self.inp(x))))) * self.output_gain


def _denoiser(capped):
    traced = trace(lambda width: Denoiser(width, capped), lambda _: (torch.randn(2, 3, 8, 8),), (16, 32),
                   {"x": "BCHW"})
    return traced, *_rules(traced)


def test_a_constant_gain_denoiser_reaches_optimizer_setup_at_256():
    traced, derivation, rules = _denoiser(capped=False)
    _trains(traced, derivation, rules, Denoiser(256, capped=False), {"width": 256})


def test_a_capped_gain_denoiser_is_refused_at_256_before_any_change():
    """Widths 16, 32 and 64 all read gain 1; at 256 the cap halves it."""
    traced, derivation, rules = _denoiser(capped=True)
    _refused_unchanged(traced, derivation, rules, Denoiser(256, capped=True), {"width": 256},
                       r"mul: the target reads 0\.5, where the trace predicts 1 \(1\.0, 1\.0, 1\.0 at width = 16, 32, "
                       r"64\)")


class Block(nn.Module):
    def __init__(self, width, gain):
        super().__init__()
        self.conv = nn.Conv2d(width, width, 3, padding=1)
        self.gain = gain

    def forward(self, h):
        return h + torch.relu(self.conv(h)) * self.gain


class ResidualCNN(nn.Module):
    """A residual vision stack whose blocks may scale their branch by the depth or by their layer, or which may run its
    first two blocks only ("short")."""

    def __init__(self, width, depth, policy):
        super().__init__()
        self.policy = policy
        gains = {"constant": [1.0] * depth, "short": [1.0] * depth, "depth": [min(1.0, 2 / depth)] * depth,
                 "layer": [1.0 if layer < 2 else 0.5 for layer in range(depth)]}[policy]
        self.stem, self.head = nn.Conv2d(3, width, 3, padding=1), nn.Conv2d(width, 3, 3, padding=1)
        self.blocks = nn.Sequential(*(Block(width, gain) for gain in gains))

    def forward(self, x):
        h = self.stem(x)
        for block in self.blocks[:2] if self.policy == "short" else self.blocks:
            h = block(h)
        return self.head(h)


def _residual(policy):
    traced = trace(lambda width, depth: ResidualCNN(width, depth, policy), lambda _: (torch.randn(2, 3, 8, 8),),
                   None, {"x": "BCHW"}, axes={"width": (8, 16), "depth": (1, 2)})
    return traced, *_rules(traced)


def test_a_residual_cnn_reaches_optimizer_setup_at_depth_4():
    traced, derivation, rules = _residual("constant")
    _trains(traced, derivation, rules, ResidualCNN(64, 4, "constant"), {"width": 64, "depth": 4})


@pytest.mark.parametrize("policy, match", [
    ("depth", r"mul: the target reads 0\.5, where the trace predicts 1 "),
    ("layer", r"mul: the target \(with block '2' of stack 'blocks'\) reads 0\.5, where the trace predicts 1 "),
    ("short", r"stack 'blocks' registers blocks \['2', '3'\] its forward never runs")])
def test_a_residual_cnn_whose_blocks_run_unlike_the_traced_block_is_refused(policy, match):
    """Depths 1 and 2 build and run blocks with gain 1: past them a depth-capped branch halves in every block, a
    layer-capped one from the third block on, and a short forward skips the blocks past the second."""
    traced, derivation, rules = _residual(policy)
    _refused_unchanged(traced, derivation, rules, ResidualCNN(64, 4, policy), {"width": 64, "depth": 4}, match)


class Shared(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.conv = nn.Conv2d(width, width, 3, padding=1)

    def forward(self, h, bias):
        return h + torch.relu(self.conv(h + bias))


class SharedInput(nn.Module):
    """Every block reads the stream and a shared stem tensor. Past two blocks the wiring may differ: a block reads the
    stream in the shared tensor's place ("swap") or the stack's input as its stream ("parallel"), or the head reads the
    second block ("middle")."""

    def __init__(self, width, depth, wiring):
        super().__init__()
        self.stem, self.bias = nn.Conv2d(3, width, 3, padding=1), nn.Conv2d(3, width, 1)
        self.head = nn.Conv2d(width, 3, 3, padding=1)
        self.blocks = nn.ModuleList(Shared(width) for _ in range(depth))
        self.wiring = wiring

    def forward(self, x):
        h, bias = self.stem(x), self.bias(x)
        outputs = []
        for layer, block in enumerate(self.blocks):
            late = layer >= 2
            stream = outputs[0] if late and self.wiring == "parallel" else h
            outputs.append(h := block(stream, h if late and self.wiring == "swap" else bias))
        return self.head(outputs[1] if len(outputs) > 2 and self.wiring == "middle" else h)


@pytest.mark.parametrize("wiring, match", [
    ("serial", None),
    ("swap", r"add_4 \(_operator\.add of add_3\) runs where the trace has add \(_operator\.add of stem, bias\)"),
    ("parallel", r"add_4 \(_operator\.add of add_1, bias\) runs where the trace has add \(_operator\.add of stem, "
                 r"bias\)"),
    ("middle", r"head \(head of add_3\) runs where the trace has head \(head of add_1\)")])
def test_later_blocks_and_the_head_are_wired_as_the_traced_block(wiring, match):
    traced = trace(lambda width, depth: SharedInput(width, depth, wiring), lambda _: (torch.randn(2, 3, 8, 8),), None,
                   {"x": "BCHW"}, axes={"width": (8, 16), "depth": (1, 2)})
    derivation, rules = _rules(traced)
    model, scale = SharedInput(32, 4, wiring), {"width": 32, "depth": 4}
    if match is None:
        _trains(traced, derivation, rules, model, scale)
    else:
        _refused_unchanged(traced, derivation, rules, model, scale, match)


class Policy(nn.Module):
    """A convolution stack whose forward changes past width 64 in one way: an operation, a module's configuration or a
    scalar buffer."""

    def __init__(self, width, change):
        super().__init__()
        late = width > 64
        self.inp, self.head = nn.Conv2d(3, width, 3, padding=1), nn.Conv2d(width, 3, 3, padding=1)
        self.norm = nn.GroupNorm(4, width, eps=1e-6 if late and change == "module" else 1e-5)
        self.register_buffer("gain", torch.tensor(0.5 if late and change == "buffer" else 1.0))
        self.squash = late and change == "operation"

    def forward(self, x):
        h = self.norm(self.inp(x))
        return self.head(torch.tanh(h) if self.squash else torch.relu(h)) * self.gain


@pytest.mark.parametrize("change, match", [
    ("operation", r"tanh \(torch\.tanh of norm\) runs where the trace has relu \(torch\.relu of norm\)"),
    ("module", r"norm: group_norm groups or eps differ between builds: \(4, 4, 4, 4\), \(1e-05, 1e-05, 1e-05, 1e-06\)"),
    ("buffer", r"mul: the target reads 0\.5, where the trace predicts 1 ")])
def test_a_forward_changed_past_the_traced_widths_is_refused(change, match):
    _refused_unchanged(*_rules_of(Policy, change), Policy(128, change), {"width": 128}, match)


def _rules_of(kind, change):
    traced = trace(lambda width: kind(width, change), lambda _: (torch.randn(2, 3, 8, 8),), (8, 16), {"x": "BCHW"})
    return traced, *_rules(traced)


class RoundedScale(nn.Module):
    """Scales by a power of a hidden extent int(8 width / 3), optionally clamped or off by ``shift``."""

    def __init__(self, width, clamp=None, shift=0):
        super().__init__()
        hidden = int(8 * width / 3)
        self.scale = (min(hidden, clamp or hidden) + shift) ** -0.5
        self.inp, self.mid, self.out = nn.Linear(32, width), nn.Linear(width, hidden), nn.Linear(hidden, 4)

    def forward(self, x):
        return self.out(torch.relu(self.mid(torch.relu(self.inp(x)))) * self.scale)


def _rounded():
    traced = trace(RoundedScale, lambda _: (torch.randn(4, 32),), (32, 64), {"x": "BF"})
    return traced, *_rules(traced)


def test_a_rounded_extent_and_its_power_continue_their_laws_at_the_target():
    """Hidden (85, 170, 341) at widths (32, 64, 128) is one rounding of a power law, and so is 106 at 40 (the law's
    106.25); the scale 106^-1/2 is off width^-1/2 by that rounding only."""
    traced, derivation, rules = _rounded()
    _setup(traced, derivation, rules, RoundedScale(40), {"width": 40}, "param_groups")


def test_a_rounded_extent_does_not_excuse_a_changed_power_of_it():
    """A target clamping the hidden extent in its scale (unclamped where traced) reads 100^-1/2, not 106^-1/2."""
    traced, derivation, rules = _rounded()
    _refused_unchanged(traced, derivation, rules, RoundedScale(40, clamp=100), {"width": 40},
                       r"mul: the target reads 0\.1, where the trace predicts 0\.0970143 ")


class EncoderDecoder(nn.Module):
    """Two stacks on their own stems: every decoder block reads the encoder's last block, or past two blocks its
    second ("skip")."""

    def __init__(self, width, depth, skip):
        super().__init__()
        self.stem, self.head = nn.Conv2d(3, width, 3, padding=1), nn.Conv2d(width, 3, 3, padding=1)
        self.decoder_stem = nn.Conv2d(3, width, 1)
        self.encoder = nn.ModuleList(Block(width, 1.0) for _ in range(depth))
        self.decoder = nn.ModuleList(Shared(width) for _ in range(depth))
        self.skip = skip

    def forward(self, x):
        encoded = [h := self.stem(x)]
        for block in self.encoder:
            encoded.append(h := block(h))
        h = self.decoder_stem(x)
        for layer, block in enumerate(self.decoder):
            h = block(h, encoded[2] if self.skip and layer >= 2 else encoded[-1])
        return self.head(h)


@pytest.mark.parametrize("skip", [False, True])
def test_a_later_block_reads_another_stack_at_its_last_block(skip):
    traced = trace(lambda width, depth: EncoderDecoder(width, depth, skip), lambda _: (torch.randn(2, 3, 8, 8),), None,
                   {"x": "BCHW"}, axes={"width": (8, 16), "depth": (1, 2)})
    derivation, rules = _rules(traced)
    model, scale = EncoderDecoder(32, 4, skip), {"width": 32, "depth": 4}
    if skip:
        _refused_unchanged(traced, derivation, rules, model, scale,
                           r"add_8 \(_operator\.add of add_7, add_1\) runs where the trace has add_1 "
                           r"\(_operator\.add of decoder_stem, add\)")
    else:
        _trains(traced, derivation, rules, model, scale)


def test_a_forward_changed_after_passing_setup_steps_is_refused_by_the_next():
    """A check that passed is not reused once the target's forward reads another gain; the refusal leaves the
    multipliers setup registered in place."""
    traced, derivation, _ = _denoiser(capped=False)
    rules = parameterize(derivation, ADAM, UnitInit())      # multipliers on the weights
    model, scale = Denoiser(256, capped=False), {"width": 256}
    traced.apply_multipliers(model, rules, scale, factors=derivation.factors, branches=factor_branches(derivation),
                             derivation=derivation, seq_len=64)
    traced.init_(model, rules, scale)
    x = torch.randn(2, 3, 8, 8)
    model.output_gain = 0.5
    before, scaled = model(x), [path for path, module in model.named_modules() if parametrize.is_parametrized(module)]
    with pytest.raises(FrontendError, match=r"mul: the target reads 0\.5, where the trace predicts 1 "):
        _setup(traced, derivation, rules, model, scale, "param_groups")
    assert scaled and [path for path, module in model.named_modules() if parametrize.is_parametrized(module)] == scaled
    assert torch.equal(model(x), before)


class Consumed(nn.Module):
    """An MLP whose output gain is read from a hidden extent or a one-entry buffer, or whose hidden dropout rate is set
    by a policy: each the same law at the traced widths, a policy may change it past them."""

    def __init__(self, width, reading, policy):
        super().__init__()
        self.inp, self.head = nn.Linear(8, width), nn.Linear(width, 8)
        late = policy == "capped" and width > 64
        self.register_buffer("gain", torch.tensor([0.5 if reading == "buffer" and late else 1.0]))
        self.drop = nn.Dropout(0.5 if late else 1 / (width + 1))
        self.reading = reading

    def forward(self, x):
        h = torch.relu(self.inp(x))
        if self.reading == "extent":
            return self.head(h) * (1 + h.shape[-1] // 128)
        if self.reading == "buffer":
            return self.head(h) * self.gain
        return self.head(self.drop(h))


@pytest.mark.parametrize("reading, policy, match", [
    ("extent", "capped", r"mul: the target reads 3\.0, where the trace predicts 1 "),
    ("buffer", "capped", r"mul: the target reads 0\.5, where the trace predicts 1 "),
    ("dropout", "capped", r"drop: the target reads 1\.0, where the trace predicts 0\.0625 "),
    ("dropout", "law", None)])
def test_a_value_the_builder_consumes_is_checked_at_the_target(reading, policy, match):
    """A gain computed from a shape (1 + width // 128), read from a one-entry buffer, and a training dropout's rate,
    read as sqrt(p / (1 - p)), width^-1/2 when p = 1 / (width + 1): each is checked as the builder reads it."""
    traced = trace(lambda width: Consumed(width, reading, policy), lambda _: (torch.randn(4, 8),), (16, 32),
                   {"x": "BF"})
    derivation, rules = _rules(traced)
    model, scale = Consumed(256, reading, policy), {"width": 256}
    if match is None:
        for step in SETUP:
            _setup(traced, derivation, rules, model, scale, step)
    else:
        _refused_unchanged(traced, derivation, rules, model, scale, match)


class Normed(nn.Module):
    """A convolution stack with a batch norm and per-block dropouts at ``rates``: the first two blocks' and the later
    ones'."""

    def __init__(self, width, depth, rates):
        super().__init__()
        self.inp, self.head = nn.Conv2d(3, width, 3, padding=1), nn.Conv2d(width, 3, 3, padding=1)
        self.norm = nn.BatchNorm2d(width)
        self.drops = nn.ModuleList(Dropped(width, rates[layer >= 2]) for layer in range(depth))

    def forward(self, x):
        h = self.norm(self.inp(x))
        for block in self.drops:
            h = block(h)
        return self.head(h)


class Dropped(nn.Module):
    def __init__(self, width, rate):
        super().__init__()
        self.conv, self.drop = nn.Conv2d(width, width, 3, padding=1), nn.Dropout(rate)

    def forward(self, h):
        return h + self.drop(torch.relu(self.conv(h)))


def _normed(mode, rates):
    traced = trace(lambda width, depth: Normed(width, depth, rates).train(mode == "train"),
                   lambda _: (torch.randn(2, 3, 8, 8),), None, {"x": "BCHW"},
                   axes={"width": (8, 16), "depth": (1, 2)})
    return traced, *_rules(traced)


def test_a_batch_norm_target_in_another_mode_than_traced_is_refused():
    """The trace's builds use batch statistics; the target in eval mode uses running ones."""
    traced, derivation, rules = _normed("train", (0.0, 0.0))
    _refused_unchanged(traced, derivation, rules, Normed(32, 4, (0.0, 0.0)).eval(), {"width": 32, "depth": 4},
                       r"norm: BatchNorm2d uses batch statistics in some builds only")


def test_eval_mode_dropout_rates_are_not_read():
    """In eval mode every dropout is the identity: the later blocks' other rates and in-place flags are consumed by no
    reading."""
    traced, derivation, rules = _normed("eval", (0.1, 0.3))
    model = Normed(32, 4, (0.1, 0.3)).eval()
    for block in model.drops[2:]:
        block.drop.inplace = True
    for step in SETUP:
        _setup(traced, derivation, rules, model, {"width": 32, "depth": 4}, step)


class Settings(nn.Module):
    """An MLP whose layer norm epsilon, or the length of a feature slice it sums, changes past width 64."""

    def __init__(self, width, change):
        super().__init__()
        late = width > 64
        self.inp, self.head = nn.Linear(8, width), nn.Linear(1, 8)
        self.norm = nn.LayerNorm(width, eps=1e-2 if late and change == "eps" else 1e-5)
        self.kept = width // 2 + (late and change == "slice")

    def forward(self, x):
        return self.head(self.norm(torch.relu(self.inp(x)))[..., :self.kept].sum(-1, keepdim=True))


@pytest.mark.parametrize("change, match", [
    ("eps", r"norm\.eps: the target reads 0\.01, where the trace predicts 1e-05 "),
    ("slice", r"getitem: the slice keeps a different part of its axis in different builds")])
def test_a_module_setting_or_a_slice_off_its_law_at_the_target_is_refused(change, match):
    """The norm's epsilon is a module setting the builder reads per build; the slice keeps half the features at the
    probes and one more at width 256."""
    traced = trace(lambda width: Settings(width, change), lambda _: (torch.randn(4, 8),), (16, 32), {"x": "BF"})
    _refused_unchanged(traced, *_rules(traced), Settings(256, change), {"width": 256}, match)


class Late(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.proj, self.drop = nn.Linear(width, width), nn.Dropout(0.1)

    def forward(self, h):
        return h + self.drop(torch.relu(self.proj(h)))


class Modes(nn.Module):
    """A residual MLP stack with a dropout per block, its blocks past the second optionally in eval mode."""

    def __init__(self, width, depth, late_eval=False):
        super().__init__()
        self.inp, self.head = nn.Linear(8, width), nn.Linear(width, 8)
        self.blocks = nn.ModuleList(Late(width).train(not (late_eval and layer >= 2)) for layer in range(depth))

    def forward(self, x):
        h = self.inp(x)
        for block in self.blocks:
            h = block(h)
        return self.head(h)


def test_a_later_block_in_another_mode_than_the_traced_one_is_refused():
    """Its literals and parameters are the first block's; only its dropout's mode differs."""
    traced = trace(Modes, lambda _: (torch.randn(4, 8),), None, {"x": "BF"},
                   axes={"width": (8, 16), "depth": (1, 2)})
    _refused_unchanged(traced, *_rules(traced), Modes(32, 4, late_eval=True), {"width": 32, "depth": 4},
                       r"blocks_0_drop: the training flag differs between builds")


def test_a_power_of_a_rounded_extent_is_read_at_the_targets_extent():
    """The target's hidden extent is 106; a scale of 107^-1/2 is a power of another rounding of the law (107 is a
    nearest rounding too), not of the extent the target has."""
    traced, derivation, rules = _rounded()
    _refused_unchanged(traced, derivation, rules, RoundedScale(40, shift=1), {"width": 40},
                       r"mul: the target reads 0\.0966\d*, where the trace predicts 0\.0970143 ")


def test_an_integer_exact_over_the_probes_continues_exactly():
    """64, 128, 256 at widths 16, 32, 64 are exactly 4 width: 4097 at width 1024 (321 at 80) is off by one, not a
    rounding; int(8 width / 3) (85, 170, 341 at 32, 64, 128) is one rounding, and continues as one (106 at 40)."""
    exact, points = Law((64, 128, 256), {"width": Fraction(1)}, {}), [{"width": 16}, {"width": 32}, {"width": 64}]
    assert exact.holds(4096, points, {"width": 1024}) and not exact.holds(4097, points, {"width": 1024})
    assert exact.holds(320, points, {"width": 80}) and not exact.holds(321, points, {"width": 80})
    rounded = Law((85, 170, 341), {"width": Fraction(1)}, {})
    assert rounded.holds(106, [{"width": 32}, {"width": 64}, {"width": 128}], {"width": 40})


class Classy(nn.Module):
    """A convolution pair whose output gain is a class attribute, and which holds a computed (non-leaf) tensor and a
    string array."""
    GAIN = 1.0

    def __init__(self, width):
        super().__init__()
        self.inp, self.head = nn.Conv2d(3, width, 3, padding=1), nn.Conv2d(width, 3, 3, padding=1)
        self.scaled = self.inp.weight * 2
        self.labels = np.array(["inp", "head"])

    def forward(self, x):
        return self.head(torch.relu(self.inp(x))) * type(self).GAIN


def test_a_class_attribute_changed_after_a_passing_setup_step_is_refused_by_the_next():
    """The check is copied off a target holding a non-leaf tensor and a string array, passes, and is redone once the
    class's gain changes."""
    traced = trace(Classy, lambda _: (torch.randn(2, 3, 8, 8),), (16, 32), {"x": "BCHW"},
                   check=False)     # the trace's own graph check cannot copy the non-leaf tensor
    derivation, rules = _rules(traced)
    model, scale = Classy(256), {"width": 256}
    traced.init_(model, rules, scale)
    try:
        Classy.GAIN = 0.5
        with pytest.raises(FrontendError, match=r"mul: the target reads 0\.5, where the trace predicts 1 "):
            _setup(traced, derivation, rules, model, scale, "param_groups")
    finally:
        Classy.GAIN = 1.0


def test_a_target_with_tensors_on_the_meta_device_is_refused_even_after_a_passing_check():
    """Its forward cannot run there and its entries cannot be verified: a gain buffer changed and then moved to meta
    does not reuse the check its old value passed."""
    traced, derivation, rules = _rules_of(Policy, "none")
    scale = {"width": 128}
    model = Policy(128, "none")
    traced.init_(model, rules, scale)
    model.gain.fill_(0.5)
    model.gain = model.gain.to("meta")
    for target in (model, Policy(128, "none").to("meta")):
        with pytest.raises(FrontendError, match="the target has tensors on the meta device"):
            _setup(traced, derivation, rules, target, scale, "param_groups")


class Activated(nn.Module):
    """An MLP whose GELU approximates past width 64 (or past 16), or whose leaky slope is 1 / (width + 1) or, past
    width 64, 1."""

    def __init__(self, width, setting):
        super().__init__()
        self.inp, self.head = nn.Linear(8, width), nn.Linear(width, 8)
        late = width > {"approximate": 64, "probes": 16}.get(setting, width)
        slope = {"slope": 1 / (width + 1), "member": 1.0 if width > 64 else 0.01}.get(setting)
        self.act = nn.LeakyReLU(slope) if slope is not None else nn.GELU("tanh" if late else "none")

    def forward(self, x):
        return self.head(self.act(self.inp(x)))


def _activated(setting):
    return trace(lambda width: Activated(width, setting), lambda _: (torch.randn(4, 8),), (16, 32), {"x": "BF"})


def test_a_module_setting_that_is_no_number_is_the_base_builds_at_the_target():
    """The GELU rule reads ``approximate`` off the base build's module alone: at the target it is held to it."""
    traced = _activated("approximate")
    _refused_unchanged(traced, *_rules(traced), Activated(256, "approximate"), {"width": 256},
                       r"act activation: the target reads 'gelu_tanh', the base build 'gelu'")


def test_a_module_setting_the_rule_reads_with_no_power_law_over_the_probes_is_refused():
    """1 / 17, 1 / 33, 1 / 65 at widths 16, 32, 64 is no power law of the width."""
    with pytest.raises(FrontendError, match=r"act negative_slope: \(0\.0588.*\) is not a power law along width"):
        _activated("slope")


def test_a_module_setting_the_rule_reads_differing_between_probes_is_refused():
    """The probes' forms are not compared with each other: the GELU rule's read of ``approximate`` is."""
    with pytest.raises(FrontendError, match=r"act activation: a probe build reads 'gelu_tanh', the base build 'gelu'"):
        _activated("probes")


class Leaky(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.conv = nn.Conv2d(width, width, 3, padding=1)

    def forward(self, h):
        return h + torch.relu(self.conv(h))


class Slots(nn.Module):
    """A residual stack whose blocks past depth 2 feed the next block their branch run again outside them ("leak"), or
    whose last slot holds the third block's object again and is skipped ("shared")."""

    def __init__(self, width, depth, wiring):
        super().__init__()
        self.stem, self.head = nn.Conv2d(3, width, 3, padding=1), nn.Conv2d(width, 3, 3, padding=1)
        blocks = [Leaky(width) for _ in range(depth)]
        if wiring == "shared" and depth > 2:
            blocks[-1] = blocks[-2]
        self.blocks = nn.ModuleList(blocks)
        self.leak, self.skip = wiring == "leak" and depth > 2, wiring == "shared" and depth > 2

    def forward(self, x):
        h = self.stem(x)
        for layer, block in enumerate(self.blocks[:-1] if self.skip else self.blocks):
            out = block(h)
            h = torch.relu(block.conv(h)) if self.leak else out
        return self.head(h)


@pytest.mark.parametrize("wiring, match", [
    ("leak", r"it runs 12 operations outside its stacks' later blocks, the trace 7"),
    ("shared", r"stack 'blocks' registers blocks \['3'\] its forward never runs")])
def test_a_later_block_reads_the_traced_output_and_every_slot_runs(wiring, match):
    """Past the traced depths a block may hand on its inner value rather than its output, or the stack may hold one
    block object in two slots and run it once."""
    traced = trace(lambda width, depth: Slots(width, depth, wiring), lambda _: (torch.randn(2, 3, 8, 8),), None,
                   {"x": "BCHW"}, axes={"width": (8, 16), "depth": (1, 2)})
    _refused_unchanged(traced, *_rules(traced), Slots(32, 4, wiring), {"width": 32, "depth": 4}, match)


class Pair(nn.Module):
    """A block taking (stream, gate) and returning (stream, a per-position gate of its update): the gate lacks the
    stream's shape and features, which a second output read after the stack must (`_check_stack_edges`,
    `refuse_other_feedback`)."""

    def __init__(self, width):
        super().__init__()
        self.conv = nn.Conv2d(width, width, 3, padding=1)

    def forward(self, pair):
        r = torch.relu(self.conv(pair[0]))
        return pair[0] + r, r.mean(1, keepdim=True)


class Carried(nn.Module):
    """A stack of `Pair` blocks, the last one's both outputs read after it. Past two blocks every later block may be fed
    the stream the block before read, skipping its update ("stale"); ``tied``: past two blocks the blocks'
    convolutions share block 0's weight ("parameter") or its storage ("storage")."""

    def __init__(self, width, depth, wiring="serial", tied=None):
        super().__init__()
        self.stem, self.head = nn.Conv2d(3, width, 3, padding=1), nn.Conv2d(width, 3, 3, padding=1)
        self.blocks = nn.ModuleList(Pair(width) for _ in range(depth))
        if tied and depth > 2:
            first = self.blocks[0].conv.weight
            for block in self.blocks[1:]:
                block.conv.weight = first if tied == "parameter" else nn.Parameter(first.detach())
        self.stale = wiring == "stale" and depth > 2

    def forward(self, x):
        h = self.stem(x)
        fed = (h, h.mean(1, keepdim=True))
        for layer, block in enumerate(self.blocks):
            out = block(fed)
            fed = fed if self.stale and layer >= 2 else out
        return self.head(out[0] * torch.sigmoid(out[1]))


@pytest.mark.parametrize("wiring, match", [
    ("serial", None),
    ("stale", r"blocks_3_conv \(blocks\.0\.conv of add_1\) runs where the trace has blocks_0_conv \(blocks\.0\.conv "
              r"of stem\)")])
def test_a_later_block_reads_the_output_the_deeper_build_carries(wiring, match):
    """The traced block's two outputs are both read after the stack: only the deeper build shows which one a later
    block reads as its stream (without one, `test_a_declared_stack_with_two_outputs_...` is refused)."""
    traced = trace(lambda width, depth: Carried(width, depth, wiring), lambda _: (torch.randn(2, 3, 8, 8),), None,
                   {"x": "BCHW"}, axes={"width": (8, 16), "depth": (1, 2)})
    derivation, rules = _rules(traced)
    model, scale = Carried(32, 4, wiring), {"width": 32, "depth": 4}
    if match is None:
        _trains(traced, derivation, rules, model, scale)
    else:
        _refused_unchanged(traced, derivation, rules, model, scale, match)


def test_a_declared_stack_with_two_outputs_read_after_it_and_no_deeper_build_is_refused_past_one_block():
    traced = trace(lambda width: Carried(width, 1), lambda _: (torch.randn(2, 3, 8, 8),), (8, 16), {"x": "BCHW"},
                   stacks={"blocks": "depth"})
    _refused_unchanged(traced, *_rules(traced), Carried(32, 4), {"width": 32, "depth": 4},
                       r"stack 'blocks': no deeper build shows which of its traced block's outputs read outside it "
                       r"\(\[\d+, \d+\]\) a later block reads; trace its depth axis")


class Side(nn.Module):
    """A declared stack whose blocks feed only each other: nothing outside it reads a block."""

    def __init__(self, width, depth):
        super().__init__()
        self.stem, self.head = nn.Conv2d(3, width, 3, padding=1), nn.Conv2d(width, 3, 3, padding=1)
        self.blocks = nn.ModuleList(Leaky(width) for _ in range(depth))

    def forward(self, x):
        h = side = self.stem(x)
        for block in self.blocks:
            side = block(side)
        return self.head(h)


def test_a_declared_stack_no_operation_outside_reads_is_refused_at_the_trace():
    with pytest.raises(FrontendError, match=r"stacks \['blocks'\]: nothing outside them reads a value their blocks "
                                            r"compute, so no residual stream leaves them"):
        trace(lambda width: Side(width, 1), lambda _: (torch.randn(2, 3, 8, 8),), (8, 16), {"x": "BCHW"},
              stacks={"blocks": "depth"})


@pytest.mark.parametrize("tied", ["parameter", "storage"])
def test_a_weight_tied_across_blocks_is_refused(tied):
    """Distinct modules in different blocks sharing one weight (or its storage): each fold holds one block and setup's
    copy one storage per parameter, so the target itself is checked; ALBERT-style sharing in every build is refused at
    the trace."""
    traced = trace(lambda width, depth: Carried(width, depth), lambda _: (torch.randn(2, 3, 8, 8),), None,
                   {"x": "BCHW"}, axes={"width": (8, 16), "depth": (1, 2)})
    _refused_unchanged(traced, *_rules(traced), Carried(32, 4, tied=tied), {"width": 32, "depth": 4},
                       r"parameter 'blocks\.\*\.conv\.weight' is its own storage in the base build but one storage "
                       r"with (blocks\.\*\.conv\.weight, ){3}blocks\.\*\.conv\.weight in the target")
    with pytest.raises(FrontendError, match=r"parameter .blocks\.1\.conv\.weight. is shared between repeated blocks"):
        trace(lambda width, depth: Carried(width, depth, tied=tied), lambda _: (torch.randn(2, 3, 8, 8),), None,
              {"x": "BCHW"}, axes={"width": (8, 16), "depth": (1, 3)})


def test_a_target_with_a_hook_is_refused():
    """A hook runs code the trace does not see."""
    traced, derivation, rules = _denoiser(capped=False)
    model = Denoiser(256, capped=False)
    model.mid.register_forward_hook(lambda module, args, output: output * 2)
    _refused_unchanged(traced, derivation, rules, model, {"width": 256},
                       r"mid: module hooks run code the trace does not see")


class Mixed(nn.Module):
    """A convolution pair whose hidden map is weighted by a square table over its positions."""

    def __init__(self, width):
        super().__init__()
        self.inp, self.head = nn.Conv2d(3, width, 3, padding=1), nn.Conv2d(width, 3, 3, padding=1)
        self.register_buffer("mix", torch.ones(8, 8))

    def forward(self, x):
        return self.head(torch.relu(self.inp(x)) * self.mix)


def test_a_buffer_whose_layout_changed_after_a_passing_check_is_checked_again(monkeypatch):
    """The cache holds only what the check verified: the same entries stored transposed are a new layout."""
    traced = trace(Mixed, lambda _: (torch.randn(2, 3, 8, 8),), (16, 32), {"x": "BCHW"})
    derivation, rules = _rules(traced)
    model, scale = Mixed(64), {"width": 64}
    _setup(traced, derivation, rules, model, scale, "param_groups")
    checks = []
    monkeypatch.setattr(type(traced), "_check_folds", lambda self, *args: checks.append(args))
    _setup(traced, derivation, rules, model, scale, "param_groups")
    model.mix = model.mix.t()
    _setup(traced, derivation, rules, model, scale, "param_groups")
    assert not model.mix.is_contiguous() and len(checks) == 1


class Reflected(nn.Module):
    """A reflect-padded convolution pair."""

    def __init__(self, width):
        super().__init__()
        self.inp = nn.Conv2d(3, width, 3, padding=1, padding_mode="reflect")
        self.head = nn.Conv2d(width, 3, 3, padding=1)

    def forward(self, x):
        return self.head(torch.relu(self.inp(x)))


def test_a_private_padding_setting_changed_at_the_target_is_refused():
    """Reflect padding shifted to one side keeps every shape but moves the forward."""
    traced = trace(Reflected, lambda _: (torch.randn(2, 3, 8, 8),), (16, 32), {"x": "BCHW"})
    model = Reflected(64)
    model.inp._reversed_padding_repeated_twice = [0, 2, 1, 1]
    _refused_unchanged(traced, *_rules(traced), model, {"width": 64},
                       r"inp\._reversed_padding_repeated_twice: the target reads 0, where the trace predicts 1 ")


class Writing(Denoiser):
    """The denoiser, its forward writing a parameter's storage in place (out of the traced graph)."""

    def forward(self, x):
        with torch.no_grad():
            self.mid._parameters["weight"].add_(1.0)
        return super().forward(x)


@pytest.mark.parametrize("capped", [False, True])
def test_a_forward_writing_a_parameter_leaves_the_target_as_it_was(capped):
    """Setup traces and runs copies of the target's tensors, on the accepting path and the refusing one (the trace
    refuses such a forward itself: `_check_forward_writes`)."""
    traced = trace(lambda width: Denoiser(width, capped), lambda _: (torch.randn(2, 3, 8, 8),), (16, 32),
                   {"x": "BCHW"}, check=False)
    derivation, rules = _rules(traced)
    model = Writing(256, capped)
    if capped:
        _refused_unchanged(traced, derivation, rules, model, {"width": 256}, r"mul: the target reads 0\.5")
    else:
        before = {name: value.clone() for name, value in model.state_dict().items()}
        _setup(traced, derivation, rules, model, {"width": 256}, "param_groups")
        assert all(torch.equal(model.state_dict()[name], value) for name, value in before.items())


class Sloped(nn.Module):
    """An MLP with a functional leaky ReLU whose slope, and positions per example, may change past width 64."""

    def __init__(self, width, change):
        super().__init__()
        late = width > 64
        self.inp, self.head = nn.Linear(8, width), nn.Linear(width, 8)
        self.slope = 0.5 if late and change == "slope" else 0.1
        self.positions = 5 if late and change == "positions" else 4

    def forward(self, x):
        return self.head(F.leaky_relu(self.inp(x), negative_slope=self.slope))


@pytest.mark.parametrize("change, match", [
    ("slope", r"leaky_relu negative_slope: the target reads 0\.5, where the trace predicts 0\.1 "),
    ("positions", r"the target reads 5, where the trace predicts 4 ")])
def test_a_functional_option_or_a_position_count_off_its_law_is_refused(change, match):
    """A function's keyword option is read off its call; the example's positions, a count the probes hold fixed."""
    traced = trace(lambda width: Sloped(width, change), lambda m: (torch.randn(2, m.positions, 8),), (16, 32),
                   {"x": "BTF"})
    _refused_unchanged(traced, *_rules(traced), Sloped(256, change), {"width": 256}, match)


def test_the_read_log_holds_each_reading_with_its_probe_values_and_law():
    """The settings and options the builder read, as the probes hold them: the norm's eps, fixed; the slope, fixed;
    the input projection's width, its first power."""
    eps = trace(lambda width: Settings(width, "none"), lambda _: (torch.randn(4, 8),), (16, 32), {"x": "BF"}).reads
    slope = trace(lambda width: Sloped(width, "none"), lambda m: (torch.randn(2, m.positions, 8),), (16, 32),
                  {"x": "BTF"}).reads
    assert ("norm.eps", (1e-05, 1e-05, 1e-05), Law((1e-05, 1e-05, 1e-05), {}, {})) in eps
    assert ("leaky_relu negative_slope", (0.1, 0.1, 0.1), Law((0.1, 0.1, 0.1), {}, {})) in slope
    assert ("inp", (16, 32, 64), Law((16, 32, 64), {"width": Fraction(1)}, {})) in eps


class MatmulBlock(nn.Module):
    """A residual block whose parameter matmul the trace rewrites to a linear (`parameter_matmuls_as_linear`)."""

    def __init__(self, width):
        super().__init__()
        self.w = nn.Parameter(torch.randn(width, width) / width ** 0.5)

    def forward(self, h):
        return h + F.relu(h @ self.w.T)


class MatmulStack(nn.Module):
    def __init__(self, width, depth):
        super().__init__()
        self.inp, self.out = nn.Linear(8, width), nn.Linear(width, 8)
        self.blocks = nn.ModuleList(MatmulBlock(width) for _ in range(depth))

    def forward(self, x):
        h = self.inp(x)
        for block in self.blocks:
            h = block(h)
        return self.out(h)


@pytest.mark.parametrize("depth", [1, 4])
def test_a_target_whose_blocks_the_trace_rewrites_finds_its_stream_where_the_deeper_build_carries_it(depth):
    """A one-block target shows no carried position itself: it takes the deeper build's, read in the trace's own
    spelling (before `parameter_matmuls_as_linear`), not the canonical graph's."""
    traced = trace(MatmulStack, lambda _: (torch.randn(4, 8),), None, {"x": "BF"},
                   axes={"width": (16, 32), "depth": (1, 2)})
    derivation, rules = _rules(traced)
    model, scale = MatmulStack(64, depth), {"width": 64, "depth": depth}
    for step in SETUP:
        _setup(traced, derivation, rules, model, scale, step)
    assert traced.checked[model][1] == {"blocks": tuple(str(k) for k in range(depth))}


class Conjugated(Mixed):
    """`Mixed` holding a complex table as a conjugate view (a rotary table's form), which no entry digest reads."""

    def __init__(self, width):
        super().__init__(width)
        self.register_buffer("table", torch.randn(4, dtype=torch.cfloat).conj())


def test_a_tensor_whose_entries_cannot_be_read_sets_up_and_always_reads_as_changed():
    """Its state never keys a cached pass, so every setup checks the target again. (Traced without the trace's graph
    check, which reads every buffer in float64.)"""
    traced = trace(Conjugated, lambda _: (torch.randn(2, 3, 8, 8),), (16, 32), {"x": "BCHW"}, check=False)
    derivation, rules = _rules(traced)
    model = Conjugated(64)
    for step in SETUP:
        _setup(traced, derivation, rules, model, {"width": 64}, step)
    assert _forward_state(model) != _forward_state(model)


def test_a_setting_that_selects_another_member_at_the_target_is_refused():
    """A leaky slope of 1 at the target: the identity, not a leaky ReLU."""
    traced = _activated("member")
    _refused_unchanged(traced, *_rules(traced), Activated(1024, "member"), {"width": 1024},
                       r"act activation: the target reads 'identity', the base build 'leaky_relu'")


class Twin(nn.Module):
    """Two same-shaped projections, ``b`` tied to ``a`` or its own, ``a`` frozen or trained."""

    def __init__(self, width, tied=True, frozen=False):
        super().__init__()
        self.inp, self.a, self.b, self.head = (nn.Linear(8, width), nn.Linear(width, width), nn.Linear(width, width),
                                               nn.Linear(width, 8))
        if tied:
            self.b.weight = self.a.weight
        self.a.weight.requires_grad_(not frozen)

    def forward(self, x):
        return self.head(self.b(torch.relu(self.a(torch.relu(self.inp(x))))))


@pytest.mark.parametrize("change, target, match", [
    ("untied", dict(tied=False), r"a\.weight tied: the target reads \('a\.weight',\), the base build \('a\.weight', "),
    ("tied", dict(tied=True), r"a\.weight tied: the target reads \('a\.weight', 'b\.weight'\), the base build "),
    ("unfrozen", dict(frozen=False), r"a\.weight requires_grad: the target reads True, the base build False"),
    ("frozen", dict(frozen=True), r"a\.weight requires_grad: the target reads False, the base build True")])
def test_parameter_sharing_and_trainability_are_the_probes_at_the_target(change, target, match):
    """Proxy and target trained with different frozen sets, or one tying what the other unties."""
    probes = {"untied": dict(tied=True), "tied": dict(tied=False), "unfrozen": dict(frozen=True),
              "frozen": dict(frozen=False)}[change]
    traced = trace(lambda width: Twin(width, **probes), lambda _: (torch.randn(4, 8),), (16, 32), {"x": "BF"})
    _refused_unchanged(traced, *_rules(traced), Twin(64, **{**probes, **target}), {"width": 64}, match)


def test_untying_after_a_passing_check_is_checked_again():
    """Sharing is part of the cached state: a weight untied after setup passed is checked again, and refused."""
    traced = trace(Twin, lambda _: (torch.randn(4, 8),), (16, 32), {"x": "BF"})
    derivation, rules = _rules(traced)
    model = Twin(64)
    _setup(traced, derivation, rules, model, {"width": 64}, "param_groups")
    model.b.weight = nn.Parameter(model.a.weight.detach().clone())
    with pytest.raises(FrontendError, match=r"a\.weight tied: the target reads \('a\.weight',\)"):
        _setup(traced, derivation, rules, model, {"width": 64}, "param_groups")


def test_a_target_with_a_tensor_hook_is_refused():
    """A gradient hook on a weight can mask its gradient: setup refuses it as it does module hooks."""
    traced, derivation, rules = _denoiser(capped=False)
    model = Denoiser(256, capped=False)
    model.mid.weight.register_hook(lambda grad: grad * 0)
    _refused_unchanged(traced, derivation, rules, model, {"width": 256},
                       r"mid\.weight: tensor hooks run code the trace does not see")


class ClassTabled(nn.Module):
    """A growing offset table whose family the class declares."""
    tensor_engine_buffer_families = None        # set by the test: one family per run

    def __init__(self, width):
        super().__init__()
        self.proj = nn.Linear(4, width)
        self.register_buffer("table", torch.linspace(1.0, 2.0, width))

    def forward(self, x):
        return self.proj(x) + self.table


def test_a_class_level_buffer_family_carries_to_the_target(monkeypatch):
    from tensor_engine.buffers import BufferFamily

    family = BufferFamily("linspace profile", lambda op, ctx: torch.linspace(1.0, 2.0, ctx.size(op.inputs[0].dims[-1])))
    monkeypatch.setattr(ClassTabled, "tensor_engine_buffer_families", {"table": family})
    traced = trace(ClassTabled, lambda _: (torch.randn(2, 3, 4),), (8, 16), {"x": "BTF"}, objective=CROSS_ENTROPY)
    derivation, rules = _rules(traced)
    for step in SETUP:
        _setup(traced, derivation, rules, ClassTabled(64), {"width": 64}, step)


class TwoRounded(nn.Module):
    """Two hidden extents equal at the probes (int(8 width / 3)), the second rounding up at a width divisible by 5,
    scaled by its own power."""

    def __init__(self, width):
        super().__init__()
        first = int(8 * width / 3)
        second = math.ceil(8 * width / 3) if width % 5 == 0 else first
        self.scale = second ** -0.5
        self.inp = nn.Linear(32, width)
        self.a, self.b = nn.Linear(width, first), nn.Linear(width, second)
        self.oa, self.ob = nn.Linear(first, 4), nn.Linear(second, 4)

    def forward(self, x):
        h = torch.relu(self.inp(x))
        return self.oa(torch.relu(self.a(h))) + self.ob(torch.relu(self.b(h)) * self.scale)


def test_a_rounded_extent_two_places_hold_differently_at_the_target_is_refused():
    """At width 40 the two hidden extents (85, 170, 341 at the probes, both) are 106 and 107: which one the scale's
    law rounds is undetermined."""
    traced = trace(TwoRounded, lambda _: (torch.randn(4, 32),), (32, 64), {"x": "BF"})
    _refused_unchanged(traced, *_rules(traced), TwoRounded(40), {"width": 40},
                       r"the target holds \(85, 170, 341\) \(the extent its law rounds at the probes\) as 106 at .*, "
                       r"107 at .*: which one it reads is ambiguous")


class Gain:
    """A callback's receiver: its scale a class attribute."""
    k = 0.5

    def apply(self, h):
        return h * self.k


class Called(nn.Module):
    def __init__(self, width, receiver=Gain):
        super().__init__()
        self.inp, self.out = nn.Linear(8, width), nn.Linear(width, 8)
        self.gain = receiver().apply

    def forward(self, x):
        return self.out(self.gain(torch.relu(self.inp(x))))


def test_a_callback_receivers_class_state_changed_after_a_passing_check_is_checked_again(monkeypatch):
    traced = trace(Called, lambda _: (torch.randn(4, 8),), (16, 32), {"x": "BF"})
    derivation, rules = _rules(traced)
    model = Called(64)
    _setup(traced, derivation, rules, model, {"width": 64}, "param_groups")
    monkeypatch.setattr(Gain, "k", 2.0)
    with pytest.raises(FrontendError, match=r"mul: the target reads 2\.0, where the trace predicts 0\.5 "):
        _setup(traced, derivation, rules, model, {"width": 64}, "param_groups")


class ModuleGain(nn.Module):
    """A callback's receiver that is a module the target never registers."""

    def __init__(self):
        super().__init__()
        self.k = 0.5

    def apply(self, h):
        return h * self.k


def test_an_unregistered_module_receivers_state_changed_after_a_passing_check_is_checked_again():
    traced = trace(lambda width: Called(width, ModuleGain), lambda _: (torch.randn(4, 8),), (16, 32), {"x": "BF"})
    derivation, rules = _rules(traced)
    model = Called(64, ModuleGain)
    _setup(traced, derivation, rules, model, {"width": 64}, "param_groups")
    model.gain.__self__.k = 2.0
    with pytest.raises(FrontendError, match=r"mul: the target reads 2\.0, where the trace predicts 0\.5 "):
        _setup(traced, derivation, rules, model, {"width": 64}, "param_groups")


class Shift(nn.Module):
    def __init__(self):
        super().__init__()
        self.k = 0.5

    def forward(self, weight):
        return weight + self.k


def test_a_parametrization_steps_state_is_in_the_fingerprint():
    """Setup refuses a target with a parametrization other than its own, so such a step is only fingerprinted: a changed
    step reads as a changed state."""
    model = nn.Linear(4, 4)
    parametrize.register_parametrization(model, "weight", Shift())
    before = _forward_state(model)
    model.parametrizations.weight[0].k = 2.0
    assert _forward_state(model) != before


class Slotted:
    """A callback's receiver keeping its scale in a slot, outside any ``__dict__`` (the fingerprint reads slots)."""
    __slots__ = ("k",)

    def __init__(self):
        self.k = 0.5

    def apply(self, h):
        return h * self.k


def test_a_slotted_callback_receivers_state_changed_after_a_passing_check_is_checked_again():
    traced = trace(lambda width: Called(width, Slotted), lambda _: (torch.randn(4, 8),), (16, 32), {"x": "BF"})
    derivation, rules = _rules(traced)
    model = Called(64, Slotted)
    _setup(traced, derivation, rules, model, {"width": 64}, "param_groups")
    model.gain.__self__.k = 2.0
    with pytest.raises(FrontendError, match=r"mul: the target reads 2\.0"):
        _setup(traced, derivation, rules, model, {"width": 64}, "param_groups")


class ClassStored(nn.Module):
    """A forward writing a tensor its class holds, shared by every instance and so by setup's copies."""
    table = torch.zeros(4)

    def __init__(self, width):
        super().__init__()
        self.inp, self.out = nn.Linear(8, width), nn.Linear(width, 4)

    def forward(self, x):
        with torch.no_grad():
            type(self).table.add_(1.0)
        return self.out(torch.relu(self.inp(x)))


def test_a_forward_writing_class_storage_is_refused_by_the_trace(monkeypatch):
    """Setup copies a target's own tensors only (a write to storage its class shares would reach the caller's): the
    trace refuses such a forward before any setup (`_check_forward_writes`)."""
    monkeypatch.setattr(ClassStored, "table", torch.zeros(4))
    with pytest.raises(FrontendError, match="the forward changes its module's state"):
        trace(ClassStored, lambda _: (torch.randn(4, 8),), (16, 32), {"x": "BF"})


class TiedHead(nn.Module):
    """A head tied to the embedding and read through it (`F.linear` on the embedding's weight): the head module is
    never called, so a fold holds no copy of it."""

    def __init__(self, width):
        super().__init__()
        self.embed, self.mid = nn.Embedding(32, width), nn.Linear(width, width)
        self.head = nn.Linear(width, 32, bias=False)
        self.head.weight = self.embed.weight

    def forward(self, ids):
        return F.linear(torch.relu(self.mid(self.embed(ids))), self.embed.weight)


def test_a_tied_alias_the_graph_never_calls_is_no_untying():
    traced = trace(TiedHead, lambda _: (torch.randint(0, 32, (2, 4)),), (16, 32), {"ids": "BT"})
    derivation, rules = _rules(traced)
    for step in SETUP:
        _setup(traced, derivation, rules, TiedHead(64), {"width": 64}, step)


def test_a_tie_kept_by_storage_alone_where_the_trace_ties_the_parameter_is_refused():
    """The head is never called, so no fold holds it: the target itself is checked, by `nn.Parameter` as well as by
    storage (two parameters on one storage would be two optimizer groups)."""
    traced = trace(TiedHead, lambda _: (torch.randint(0, 32, (2, 4)),), (16, 32), {"ids": "BT"})
    model = TiedHead(64)
    model.head.weight = nn.Parameter(model.embed.weight.detach())
    _refused_unchanged(traced, *_rules(traced), model, {"width": 64},
                       r"parameter 'embed\.weight' is one parameter with embed\.weight, head\.weight in the base build "
                       r"but its own parameter in the target")


def test_retying_by_storage_alone_after_a_passing_check_is_checked_again():
    traced = trace(TiedHead, lambda _: (torch.randint(0, 32, (2, 4)),), (16, 32), {"ids": "BT"})
    derivation, rules = _rules(traced)
    model = TiedHead(64)
    _setup(traced, derivation, rules, model, {"width": 64}, "param_groups")
    model.head.weight = nn.Parameter(model.embed.weight.detach())
    with pytest.raises(FrontendError, match=r"parameter 'embed\.weight' is one parameter with embed\.weight, "
                                            r"head\.weight in the base build but its own parameter in the target"):
        _setup(traced, derivation, rules, model, {"width": 64}, "param_groups")


def _set_up(traced, derivation, rules, model, scale, before=lambda model: None):
    """An `EngineOptimizer` on ``model`` set up at ``scale``, after ``before(model)`` and one passing step."""
    traced.init_(model, rules, scale)
    traced.apply_multipliers(model, rules, scale, factors=derivation.factors)
    optimizer = EngineOptimizer(traced.param_groups(model, rules, scale, base_lr=1e-3, base_eps=1e-8,
                                                    base_betas=(0.9, 0.99), optimizer=ADAM, reference=traced.bases))
    before(model)
    model(torch.randn(2, 3, 8, 8)).square().mean().backward()
    optimizer.step()
    return optimizer


def _tempered(model):
    model.temperature = 0.5        # a trainer's schedule: the trace read 1.0 as a constant


def _hooked(model):
    model.head.register_forward_hook(lambda module, args, output: output * 2)


@pytest.mark.parametrize("change, match", [
    (lambda model: model.eval(), r"norm: stepped with training=False, traced with training=True"),
    (_tempered, "the model.s forward state changed since setup"),
    (_hooked, "head: module hooks run code the trace does not see"),
    (lambda model: model.inp.weight.requires_grad_(False), "the model.s forward state changed since setup"),
    (lambda model: model.drops[0].eval(), "the model.s forward state changed since setup"),
    (lambda model: model.double(), "the model.s forward state changed since setup"),
], ids=["batch_norm_mode", "trainer_attribute", "hook_after_setup", "grad_flag", "dropout_mode", "dtype"])
def test_a_set_up_model_changed_before_a_step_is_refused_by_the_step(change, match):
    """Running statistics the training forward writes do not count as a change; a mode, an attribute the forward reads,
    a hook or a grad flag changed by the trainer after setup does, and the next step refuses before any update."""
    traced, derivation, rules = _normed("train", (0.0, 0.0))
    model, scale = Normed(32, 4, (0.0, 0.0)), {"width": 32, "depth": 4}
    model.temperature = 1.0
    optimizer = _set_up(traced, derivation, rules, model, scale)
    model(torch.randn(2, 3, 8, 8)).square().mean().backward()
    optimizer.step()        # the running statistics moved
    change(model)
    before = [p.detach().clone() for p in model.parameters()]
    with pytest.raises(FrontendError, match=match):
        optimizer.step()
    assert all(torch.equal(b, p) for b, p in zip(before, model.parameters()))


def _configured(model):
    model.config.temperature = 0.5      # a schedule's write to a config object, before the first step


class Tempered(Normed):
    """`Normed` with a class-level setting and a class-level cache slot."""
    temperature, cache = 1.0, None


def _shadowed(model):
    model.temperature = 100.0       # an instance override of the class's setting, before the first step


@pytest.mark.parametrize("before, refused", [(_shadowed, True), (lambda model: setattr(model, "cache", 2.0), False)],
                         ids=["class_setting_overridden", "class_cache_filled"])
def test_an_instance_attribute_shadowing_its_class_is_a_change_unless_the_class_held_none(before, refused):
    traced, derivation, rules = _normed("train", (0.0, 0.0))
    model, scale = Tempered(32, 4, (0.0, 0.0)), {"width": 32, "depth": 4}
    if refused:
        with pytest.raises(FrontendError, match="the model.s forward state changed since setup \\( attribute temperature"):
            _set_up(traced, derivation, rules, model, scale, before)
    else:
        _set_up(traced, derivation, rules, model, scale, before)


def test_a_change_before_the_first_step_is_refused_and_a_filled_cache_is_not():
    traced, derivation, rules = _normed("train", (0.0, 0.0))
    model, scale = Normed(32, 4, (0.0, 0.0)), {"width": 32, "depth": 4}
    model.config, model.cache = types.SimpleNamespace(temperature=1.0), None
    with pytest.raises(FrontendError, match="the model.s forward state changed since setup"):
        _set_up(traced, derivation, rules, model, scale, _configured)
    model = Normed(32, 4, (0.0, 0.0))
    model.cache = None
    optimizer = _set_up(traced, derivation, rules, model, scale, lambda model: setattr(model, "cache", 2.0))
    model(torch.randn(2, 3, 8, 8)).square().mean().backward()
    optimizer.step()


def test_an_engine_optimizer_with_a_step_hook_is_refused():
    traced, derivation, rules = _normed("train", (0.0, 0.0))
    optimizer = _set_up(traced, derivation, rules, Normed(32, 4, (0.0, 0.0)), {"width": 32, "depth": 4})
    optimizer.register_step_pre_hook(lambda opt, args, kwargs: None)
    with pytest.raises(ValueError, match="EngineOptimizer: a step hook"):
        optimizer.step()


def test_an_engine_optimizer_under_torchs_lr_scheduler_steps():
    """The scheduler wraps the instance's step to flag its call: the class's update still runs, and only it."""
    traced, derivation, rules = _normed("train", (0.0, 0.0))
    model = Normed(32, 4, (0.0, 0.0))
    optimizer = _set_up(traced, derivation, rules, model, {"width": 32, "depth": 4})
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, 1)
    model(torch.randn(2, 3, 8, 8)).square().mean().backward()
    optimizer.step()
    scheduler.step()
