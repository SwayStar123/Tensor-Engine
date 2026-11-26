"""The third build per axis (`frontend._third_value`) that checks each exponent read from the traced pair."""
import math
from fractions import Fraction

import pytest
import torch
from torch import nn

from tensor_engine.assumptions import structural_depth, traced_power_law
from tensor_engine.errors import FrontendError
from tensor_engine.exponents import Mono
from tensor_engine.frontend import trace


class Hidden(nn.Module):
    def __init__(self, width, hidden):
        super().__init__()
        self.inp, self.mid = nn.Linear(32, width), nn.Linear(width, hidden(width))
        self.out = nn.Linear(hidden(width), 4)

    def forward(self, x):
        return self.out(torch.relu(self.mid(torch.relu(self.inp(x)))))


def _trace(hidden, widths):
    return trace(lambda width: Hidden(width, hidden), lambda _: (torch.randn(4, 32),), widths, {"x": "BF"})


def _exponents(traced, parameter):
    param = traced.graph.params[parameter]
    return [dict(dim.size.powers) for dim in (*param.out_dims, *param.in_dims)]


@pytest.mark.parametrize("hidden", [lambda width: max(width, 128), lambda width: min(width, 128)], ids=["max", "min"])
def test_a_clamped_width_refuses(hidden):
    """At widths 64 and 128 the pair reads a clean exponent (0 for max, 1 for min); the build at 256 is off it."""
    with pytest.raises(FrontendError, match=r"values \(\d+, \d+, \d+\) at width = \(64, 128, 256\) are not one power "
                                            r"law: the pair reads width\^[01]"):
        _trace(hidden, (64, 128))


def test_a_clamped_head_count_refuses():
    class Attention(nn.Module):
        def __init__(self, width):
            super().__init__()
            self.attn = nn.MultiheadAttention(width, min(width // 8, 4), batch_first=True)

        def forward(self, x):
            return self.attn(x, x, x, need_weights=False)[0]

    with pytest.raises(FrontendError, match=r"values \(2, 4, 4\) at width = \(16, 32, 64\) are not one power law"):
        trace(Attention, lambda model: (torch.randn(2, 3, model.attn.embed_dim),), (16, 32), {"x": "BTF"})


def test_a_clamped_scalar_refuses():
    class Scaled(nn.Module):
        def __init__(self, width):
            super().__init__()
            self.width, self.fc, self.head = width, nn.Linear(32, width), nn.Linear(width, 4)

        def forward(self, x):
            return self.head(self.fc(x) * max(1 / self.width, 1 / 32))

    with pytest.raises(FrontendError, match=r"at width = \(16, 32, 64\) are not one power law: the pair reads "
                                            r"width\^-1"):
        trace(Scaled, lambda _: (torch.randn(4, 32),), (16, 32), {"x": "BF"})


class RoundedScale(nn.Module):
    """Scales by a power of a hidden extent floored off the pair's exact multiples (``int(8 * width / 3)``)."""
    def __init__(self, width, clamp=None):
        super().__init__()
        self.hidden = int(8 * width / 3)
        self.scale = (min(self.hidden, clamp) if clamp else self.hidden) ** -0.5
        self.inp, self.mid = nn.Linear(32, width), nn.Linear(width, self.hidden)
        self.out = nn.Linear(self.hidden, 4)

    def forward(self, x):
        return self.out(torch.relu(self.mid(torch.relu(self.inp(x)))) * self.scale)


def test_a_power_of_a_rounded_extent_traces():
    """(85, 170, 341)^-1/2 at widths (32, 64, 128): the third build is off width^-1/2 by the extent's own rounding."""
    traced = trace(RoundedScale, lambda _: (torch.randn(4, 32),), (32, 64), {"x": "BF"})
    hidden = dict(traced.graph.params["mid.weight"].out_dims[0].size.powers)
    (scale,) = [op for op in traced.graph.ops if op.kind == "scale"]
    assert hidden == {"width": 1}
    assert scale.factor == Mono.from_dict({axis: -power / 2 for axis, power in hidden.items()})


def test_a_clamped_power_of_a_rounded_extent_refuses():
    """min(hidden, 200)^-1/2: the pair reads width^-1/2, the third build is off it by far more than one rounding."""
    with pytest.raises(FrontendError, match=r"at width = \(32, 64, 128\) are not one power law: the pair reads "
                                            r"width\^-1/2"):
        trace(lambda width: RoundedScale(width, clamp=200), lambda _: (torch.randn(4, 32),), (32, 64), {"x": "BF"})


def test_a_coarse_rounded_extent_does_not_excuse_a_clamped_scalar():
    """An unrelated int(width / 24) layer (1, 2, 5) is off width^1 by ln(5/4); min(width, 115)^-1/2 is no power of
    it, so it still refuses."""
    class Coarse(nn.Module):
        def __init__(self, width):
            super().__init__()
            self.scale = min(width, 115) ** -0.5
            self.inp, self.mid = nn.Linear(32, width), nn.Linear(width, int(width / 24))
            self.out = nn.Linear(int(width / 24), 4)

        def forward(self, x):
            return self.out(torch.relu(self.mid(torch.relu(self.inp(x))))) * self.scale

    with pytest.raises(FrontendError, match=r"at width = \(32, 64, 128\) are not one power law: the pair reads "
                                            r"width\^-1/2"):
        trace(Coarse, lambda _: (torch.randn(4, 32),), (32, 64), {"x": "BF"})


def test_a_buffer_whose_rms_is_clamped_refuses():
    """A loaded table's RMS equal in the pair and halved at the third build (no sampling noise: a constant table)."""
    class Table(nn.Module):
        def __init__(self, width):
            super().__init__()
            self.fc, self.head = nn.Linear(32, width), nn.Linear(width, 4)
            self.register_buffer("table", torch.ones(width) * min(1.0, 256 / width))

        def forward(self, x):
            return self.head(self.fc(x) + self.table)

    with pytest.raises(FrontendError, match="the growing buffer 'table' has RMS .* that changes with width"):
        trace(Table, lambda _: (torch.randn(4, 32),), (128, 256), {"x": "BF"})


def test_a_clamped_init_std_is_not_a_reading():
    """The module's init enters only through the base build (`init_law.base_law`): a std clamped above the base
    widths changes no traced quantity, so there is nothing to refuse."""
    def built(clamp):
        def hidden(width):
            return width

        class Clamped(Hidden):
            def __init__(self, width):
                super().__init__(width, hidden)
                nn.init.normal_(self.mid.weight, std=min(width, 32) ** -0.5 if clamp else width ** -0.5)
        return trace(Clamped, lambda _: (torch.randn(4, 32),), (16, 32), {"x": "BF"})

    clamped, plain = built(True), built(False)
    assert clamped.base_init == plain.base_init
    assert _exponents(clamped, "mid.weight") == _exponents(plain, "mid.weight") == [{"width": 1}, {"width": 1}]


@pytest.mark.parametrize("hidden, widths, exponent", [
    (lambda width: width, (16, 32), 1),
    (math.isqrt, (16, 64), Fraction(1, 2)),
    (lambda width: width * width // 16, (16, 32), 2),
    (lambda width: int(8 * width / 3), (32, 64), 1),     # floored off the pair's exact multiples at the third build
    (lambda width: 24, (16, 32), 0),
], ids=["linear", "sqrt", "square", "floored", "fixed"])
def test_power_laws_trace(hidden, widths, exponent):
    traced = _trace(hidden, widths)
    reads = {"width": exponent} if exponent else {}
    assert _exponents(traced, "mid.weight") == [reads, {"width": 1}]
    assert _exponents(traced, "inp.weight") == [{"width": 1}, {}]


def test_each_axis_gets_its_own_third_build():
    class Two(nn.Module):
        def __init__(self, a, b):
            super().__init__()
            self.fc, self.mid, self.head = nn.Linear(8, a), nn.Linear(a, min(b, 40)), nn.Linear(min(b, 40), 4)

        def forward(self, x):
            return self.head(self.mid(self.fc(x)))

    example = lambda _: (torch.randn(4, 8),)
    traced = trace(Two, example, None, {"x": "BF"}, axes={"a": (4, 8), "b": (6, 12)})
    assert _exponents(traced, "mid.weight") == [{"b": 1}, {"a": 1}]
    with pytest.raises(FrontendError, match=r"at b = \(6, 18, 54\) are not one power law"):
        trace(Two, example, None, {"x": "BF"}, axes={"a": (4, 8), "b": (6, 18)})


def test_small_counts_are_read_up_to_one_rounding():
    """(2, 4, 9) at widths (16, 32, 64) is floor(0.15 width); (2, 4, 10) is no single rounding of c * width."""
    traced = _trace({16: 2, 32: 4, 64: 9}.get, (16, 32))
    assert _exponents(traced, "mid.weight") == [{"width": 1}, {"width": 1}]
    with pytest.raises(FrontendError, match=r"values \(2, 4, 10\) at width = \(16, 32, 64\) are not one power law"):
        _trace({16: 2, 32: 4, 64: 10}.get, (16, 32))


def test_width_axes_state_their_three_builds_and_depth_axes_their_structural_reading():
    class Block(nn.Module):
        def __init__(self, width):
            super().__init__()
            self.fc = nn.Linear(width, width)

        def forward(self, h):
            return h + torch.relu(self.fc(h))

    class Deep(nn.Module):
        def __init__(self, width, depth, fixed):
            super().__init__()
            self.inp, self.out = nn.Linear(8, width), nn.Linear(width, fixed)
            self.blocks = nn.Sequential(*(Block(width) for _ in range(depth)))

        def forward(self, x):
            return self.out(self.blocks(self.inp(x)))

    traced = trace(Deep, lambda _: (torch.randn(4, 8),), None, {"x": "BF"},
                   axes={"width": (8, 16), "depth": (1, 2), "fixed": (3, 3)})
    stated = [s for s in traced.graph.stated if s.name.startswith(("traced power laws", "structural depth"))]
    assert stated == [traced_power_law("width", (8, 16, 32)), structural_depth("depth", 2)]
