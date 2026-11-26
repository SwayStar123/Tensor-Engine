"""Confirmed architecture-fuzzer conformance misses not yet fixed: each is a strict xfail on a plain-PyTorch module
(PR #464's fixtures) that passes once the miss is fixed."""
import pytest
import torch
import torch.nn.functional as F
from torch import nn

from tensor_engine import ADAM, MUON, derive_for, parameterize, trace, validate

BAND = 0.25     # the fuzzer's gate band (`experiments.archfuzz.gate.BAND`), tighter than the init-law module band (0.4)
SEEDS, FIRST_SEED = 24, 100
RATIOS = (2, 4, 8)


class _ReluResidual(nn.Module):
    """A series stem, then x + down(relu(up x + b) + c) at a hidden width of its own, then a readout; biases zero."""

    def __init__(self, width, hidden):
        super().__init__()
        self.stem = nn.Conv1d(12, width, 3, padding=1, bias=False)
        self.up, self.down = nn.Linear(width, hidden), nn.Linear(hidden, width)
        self.head = nn.Linear(width, 32, bias=False)
        nn.init.zeros_(self.up.bias)
        nn.init.zeros_(self.down.bias)

    def forward(self, x):
        x = self.stem(x).transpose(1, 2)
        return self.head(x + self.down(torch.relu(self.up(x))))


class _Glu(nn.Module):
    """image stem, a global-average pool, a bare residual SwiGLU at its own (fixed) hidden width, a readout."""

    def __init__(self, width, hidden):
        super().__init__()
        self.stem = nn.Conv2d(3, width, 3, padding=1)
        self.gate, self.up = nn.Linear(width, hidden, bias=False), nn.Linear(width, hidden, bias=False)
        self.down = nn.Linear(hidden, width, bias=False)
        self.head = nn.Linear(width, 8, bias=False)
        nn.init.zeros_(self.stem.bias)

    def forward(self, x):
        x = self.stem(x).mean((2, 3))
        return self.head(x + self.down(F.silu(self.gate(x)) * self.up(x)))


def _width_checks(model, example, layout, optimizer):
    traced = trace(lambda **sizes: model(sizes["width"], sizes["hidden"]), lambda m: (torch.randn(*example),), None,
                   {"x": layout}, axes={"width": (8, 16), "hidden": (16, 32)})
    derivation = derive_for(traced.graph, optimizer)
    checks = validate.module_conformance(
        lambda **sizes: model(sizes["width"], sizes["hidden"]), lambda m: (torch.randn(*example),), traced, derivation,
        parameterize(derivation, optimizer), optimizer, ratios={"width": RATIOS}, seeds=SEEDS, first_seed=FIRST_SEED,
        gradient_scale="init", allow_unobservable=True, axes=["width"])
    return checks["width"]


class PoweredMiss(Exception):
    """An intended delta row failing below its exponent with power: the one failure each strict xfail admits."""


def _powered_miss(model, example, layout, optimizer, names):
    """Raise `PoweredMiss` where one of the delta rows ``names`` fails below its exponent at `BAND` (`gate`'s level);
    any other outcome (a row missing, undetermined or underpowered, a failure above) is a hard error."""
    rows = [c for c in _width_checks(model, example, layout, optimizer) if c.quantity == "delta" and c.name in names]
    assert {c.name for c in rows} == names
    level = validate.ERROR_RATE / validate.n_tests(rows)
    for c in rows:
        assert c.undetermined is None, c
        assert c.seeds_needed(BAND, level) is None, f"{c}: underpowered"
    failing = [c for c in rows if c.failure(BAND, level) is not None]
    assert all(c.error < 0 for c in failing), failing
    if failing:
        raise PoweredMiss("; ".join(map(str, failing)))


@pytest.mark.slow
@pytest.mark.xfail(strict=True, raises=PoweredMiss, reason="fix lead 1976ea9b (attention, GLU, first step); todo "
                   "'Fixed position counts in crossovers': the pool's position count delays the W0·dx vs dW·x0 "
                   "crossover to width ~2000, which the engine reads at a unit constant")
def test_glu_at_a_fixed_hidden_width_conforms_in_its_delta_rows_along_width():
    _powered_miss(_Glu, (4, 3, 8, 8), "BCHW", MUON, {"up.weight", "mul", "down.weight"})


@pytest.mark.slow
@pytest.mark.xfail(strict=True, raises=PoweredMiss, reason="fix lead 1976ea9b; todo 'Architecture fuzzer': ReLU MLP "
                   "(fixed hidden) first-step delta rows -0.4 vs 0 at the referee's widths")
def test_relu_mlp_at_a_fixed_hidden_width_conforms_in_its_delta_rows_along_width():
    _powered_miss(_ReluResidual, (4, 12, 8), "BCT", ADAM, {"up.weight", "down.weight"})
