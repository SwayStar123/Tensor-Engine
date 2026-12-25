"""`default_eps.default_eps`: the epsilon torch executes for a norm given none, measured on the installed torch per
dtype, and read by the trace, the executors, the validators and the roles."""
import math
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F
from torch import nn

from tensor_engine import ADAM, MSE, Graph, derive_for, trace
from tensor_engine.default_eps import default_eps, largest_default_eps
from tensor_engine.defn.memo import term_for
from tensor_engine.defn.normalise import row_statistic
from tensor_engine.primitives import of
from tensor_engine.primitives.base import other_eps
from tensor_engine.primitives.norm import _eps
from tensor_engine.roles import _above_floor
from tensor_engine.validate import executed_eps

DETERMINED = [torch.float16, torch.bfloat16, torch.float32, torch.float64]
RMS_NORMS = {"F.rms_norm": lambda dtype: lambda x: F.rms_norm(x, x.shape[-1:], eps=None),
             "nn.RMSNorm": lambda dtype: nn.RMSNorm(8, eps=None, dtype=dtype)}
HALF = [torch.float16, torch.bfloat16]


def _implied_eps(norm, dtype: torch.dtype, at: float) -> float:
    """The epsilon ``norm`` adds to a constant row's mean square ``at``: out = x / sqrt(x^2 + eps), read in float64."""
    x = torch.full((1, 8), math.sqrt(at), dtype=dtype)
    with torch.no_grad():
        out = norm(x)
    assert out.dtype == dtype
    x, out = x[0, 0].double().item(), out[0, 0].double().item()
    return (x / out) ** 2 - x ** 2


@pytest.mark.parametrize("entry", RMS_NORMS)
@pytest.mark.parametrize("dtype", DETERMINED, ids=str)
def test_the_default_eps_is_the_one_torch_executes(dtype, entry):
    """Measured where the row's mean square is the claimed epsilon (out = x / sqrt(2 eps)): another epsilon moves the
    output by its ratio to the claimed one. The output's rounding (eps(dtype) / 2 relative) moves the reading by
    2 eps(dtype) relative."""
    claimed = default_eps("rms", dtype)
    implied = _implied_eps(RMS_NORMS[entry](dtype), dtype, claimed)
    assert implied == pytest.approx(claimed, rel=4 * torch.finfo(dtype).eps)


def test_the_measurement_tells_the_documented_eps_from_the_executed_one():
    """The differential check's power: torch's documented `finfo(dtype).eps` is not what a half-precision input reads."""
    for dtype in HALF:
        documented = torch.finfo(dtype).eps
        implied = _implied_eps(RMS_NORMS["F.rms_norm"](dtype), dtype, documented)
        assert implied != pytest.approx(documented, rel=4 * torch.finfo(dtype).eps)


class _Floored(nn.Module):
    """fc1 -> a default-eps RMS norm on rows at 1e-2 of fc1's (between the half-precision machine epsilons and the
    one torch executes) -> fc2; ``cast``: the norm's input is cast to it inside forward."""

    def __init__(self, width, entry="nn.RMSNorm", cast=None):
        super().__init__()
        self.entry, self.cast = entry, cast
        self.fc1 = nn.Linear(8, width, bias=False)
        self.norm = nn.RMSNorm(width, eps=None, elementwise_affine=False)
        self.fc2 = nn.Linear(width, 2, bias=False)

    def forward(self, x):
        h = self.fc1(x) * 0.01
        if self.cast is not None:
            h = h.to(self.cast)
        h = self.norm(h) if self.entry == "nn.RMSNorm" else F.rms_norm(h, (h.shape[-1],))
        return self.fc2(h.to(self.fc2.weight.dtype))


def _trace(build):
    def example(model):
        return (torch.randn(6, 8, dtype=model.fc1.weight.dtype),)
    return trace(build, example, widths=(4, 8), layouts={"x": "BF"}, objective=MSE)


def _norm(traced):
    return next(op for op in traced.graph.ops if op.kind == "norm")


@pytest.mark.parametrize("entry", RMS_NORMS)
@pytest.mark.parametrize("dtype", HALF, ids=str)
def test_a_trace_records_the_eps_torch_executes_on_a_half_precision_input(dtype, entry):
    norm = _norm(_trace(lambda width: _Floored(width, entry, cast=dtype)))
    assert norm.attrs["default_eps"] and norm.attrs["eps"] == torch.finfo(torch.float32).eps


def _floor_branches(traced):
    return [(s.name, s.statement) for s in derive_for(traced.graph, ADAM).stated if "floored divisor" in s.name]


def test_a_bfloat16_trace_states_the_float32_traces_eps_branch():
    """torch executes one epsilon in both, so the base moment is read on one branch."""
    single = _trace(_Floored)
    half = _trace(lambda width: _Floored(width).bfloat16())
    assert _norm(half).attrs["eps"] == _norm(single).attrs["eps"] == torch.finfo(torch.float32).eps
    assert _floor_branches(half) == _floor_branches(single) != []


@pytest.mark.parametrize("dtype", DETERMINED, ids=str)
def test_the_executors_and_validators_read_the_eps_torch_executes_in_the_run_dtype(dtype):
    traced = _trace(_Floored)
    norm, torchs = _norm(traced), default_eps("rms", dtype)
    assert _eps(norm, SimpleNamespace(dtype=dtype)) == torchs
    assert row_statistic(term_for(of(norm), norm).out).eps(SimpleNamespace(dtype=dtype)) == torchs
    assert executed_eps(norm, dtype, norm.attrs["eps"]) == torchs
    off_branch = other_eps(norm, derive_for(traced.graph, ADAM), dtype)
    assert (off_branch is None) == (torchs == norm.attrs["eps"])


def test_a_fixed_gain_is_above_the_floor_at_the_largest_default_eps_torch_executes():
    """The floor is g^2 against the largest executed default epsilon (float32's), not half precision's machine one."""
    def graph(gain):
        g = Graph()
        h = g.linear(g.input("x", g.dim("in"), encoding="dense"), g.dim("hidden", width=1), "W_in")
        g.loss(g.linear(g.norm(h, "norm", gain=False, default_eps=True, constant_gain=gain), g.dim("out"), "W_out"), MSE)
        return g, next(op for op in g.ops if op.output.name == "norm")
    floor = math.sqrt(largest_default_eps("rms"))
    assert largest_default_eps("rms") == max(default_eps("rms", dtype) for dtype in DETERMINED)
    assert _above_floor(*graph(2 * floor)) and not _above_floor(*graph(floor / 2))
