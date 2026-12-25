"""`tensor_engine.rounding_bound` on a small residual network: recording changes no bit of a value, and the derived
bound holds between two precisions of one program (the graph check's and the Lean runner's use of it)."""
import pytest
import torch
import torch.nn.functional as F

from tensor_engine import rounding_bound


def _network(x, weights):
    for weight in weights:
        x = x + F.silu(F.layer_norm(x, x.shape[-1:]) @ weight) / len(weights)
    return F.softmax(x, -1)


def _evaluated(dtype, record=True):
    """(recording, output, weight gradients) of `_network` at fixed float64 draws rounded to ``dtype``."""
    generator = torch.Generator().manual_seed(0)
    x = torch.randn(4, 16, generator=generator, dtype=torch.float64).to(dtype)
    weights = [torch.randn(16, 16, generator=generator, dtype=torch.float64).to(dtype).requires_grad_()
               for _ in range(6)]
    probe = torch.randn(4, 16, generator=generator, dtype=torch.float64).to(dtype)
    recording = rounding_bound.Recording()
    with recording if record else torch.enable_grad():
        out = _network(x, weights)
        gradients = torch.autograd.grad(out, weights, probe)
    return recording, out, gradients


@pytest.fixture(scope="module")
def compared():
    """Per value (the output, then each gradient): its float32 - float64 difference and both sides' `Values`."""
    single, double = _evaluated(torch.float32), _evaluated(torch.float64)
    values = [(single[1], double[1]), *zip(single[2], double[2], strict=True)]
    return [(low.detach().double() - high.detach(),
             [rounding_bound.Values(single[0], low), rounding_bound.Values(double[0], high)]) for low, high in values]


def test_recording_changes_no_bit_of_a_value():
    assert torch.equal(_evaluated(torch.float32)[1], _evaluated(torch.float32, record=False)[1])


def test_two_precisions_of_one_program_differ_within_the_bound(compared):
    assert all(decision.roundoff for decision in rounding_bound.decide(compared))


def test_every_entry_s_own_bound_covers_its_difference(compared):
    """The exact per-entry bound (no cheaper lower limit decides here) on the entries farthest apart."""
    scalars = sum(difference.numel() for difference, _ in compared)
    for difference, sides in compared:
        entry = int(difference.abs().argmax())
        bounds = [side.bound(entry) for side in sides]
        tau, _ = rounding_bound.tolerance(sum(b[0] for b in bounds), sum(b[1] for b in bounds), scalars)
        assert abs(float(difference.reshape(-1)[entry])) <= tau


@pytest.mark.parametrize("which", [0, 3])
def test_a_difference_three_bounds_wide_is_refused(compared, which):
    difference, sides = compared[which]
    entry = int(difference.abs().argmax())
    bounds = [side.bound(entry) for side in sides]
    tau, _ = rounding_bound.tolerance(sum(b[0] for b in bounds), sum(b[1] for b in bounds), difference.numel())
    planted = difference.clone()
    planted.reshape(-1)[entry] = 3 * tau
    (decision,) = rounding_bound.decide([(planted, sides)])
    assert not decision.roundoff and not decision.within.reshape(-1)[entry]
