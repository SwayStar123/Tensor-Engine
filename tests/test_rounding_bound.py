"""`tensor_engine.rounding_bound` on a small residual network: recording changes no bit of a value, and the derived
bound holds between two precisions of one program (the graph check's and the Lean runner's use of it); a vacuous
bound accepts nothing; each reference program is its kernel within rounding."""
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


def _cancelled(scale):
    """(recording, softmax of scores that cancel exactly): the scores' rounding term grows with ``scale``."""
    x = torch.linspace(-1.0, 1.0, 8, dtype=torch.float64)
    with rounding_bound.Recording() as recording:
        scores = scale * x
        return recording, F.softmax(scores - scores.detach(), -1)


@pytest.mark.parametrize("scale, roundoff", [(1.0, True), (1e30, False)])
def test_a_bound_as_large_as_the_values_accepts_nothing(scale, roundoff):
    """Half the entry's own bound is roundoff where the bound is small; where it exceeds the values it is refused."""
    recording, out = _cancelled(scale)
    sides = [rounding_bound.Values(recording, out)] * 2
    tau, _ = rounding_bound.tolerance(*(2 * term for term in sides[0].bound(0)), out.numel())
    planted = torch.zeros_like(out)
    planted[0] = tau / 2
    (decision,) = rounding_bound.decide([(planted, sides)])
    assert decision.roundoff is roundoff and (tau < float(out.detach().max())) is roundoff
    assert roundoff or decision.form == "vacuous"


def test_a_vacuous_comparison_beside_a_huge_one_is_refused():
    """A larger value compared in the same call, or earlier on the recording, lends a vacuous bound nothing."""
    recording, out = _cancelled(1e30)
    with recording:
        huge = 1e40 * out
    sides, beside = [rounding_bound.Values(recording, out)] * 2, [rounding_bound.Values(recording, huge)] * 2
    tau, _ = rounding_bound.tolerance(*(2 * term for term in sides[0].bound(0)), 2 * out.numel())
    planted = torch.zeros_like(out)
    planted[0] = tau / 2
    together = rounding_bound.decide([(torch.zeros_like(huge), beside), (planted, sides)])
    assert together[0].roundoff and not together[1].roundoff and together[1].form == "vacuous"
    (after,) = rounding_bound.decide([(planted, sides)], 2 * out.numel())
    assert not after.roundoff and after.form == "vacuous"


X = torch.linspace(-1.5, 2.0, 24, dtype=torch.float64).reshape(2, 3, 4)
Y, GAIN, WIDE = X.flip(-1) * 0.7, torch.linspace(0.5, 1.5, 3, dtype=torch.float64), torch.linspace(0.5, 1.5, 4, dtype=torch.float64)
# per reference: the kernel it stands for and the arguments after the differentiated operand
KERNELS = {
    "norm": (torch.Tensor.norm, (2, -1)), "square": (torch.square, ()), "leaky_relu": (F.leaky_relu, (0.1,)),
    "log_sigmoid": (F.logsigmoid, ()), "var": (torch.var, (-1,)), "baddbmm": (torch.baddbmm, (Y, Y.mT)),
    "hardsigmoid": (F.hardsigmoid, ()), "hardswish": (F.hardswish, ()), "lerp": (torch.lerp, (Y, 0.3)),
    "batch_norm": (F.batch_norm, (None, None, GAIN, GAIN, True)), "group_norm": (F.group_norm, (3, GAIN, GAIN)),
    "softmax": (F.softmax, (-1,)), "log_softmax": (F.log_softmax, (-1,)), "rms_norm": (F.rms_norm, ((4,), WIDE)),
    "layer_norm": (F.layer_norm, ((4,), WIDE, WIDE)), "linalg_vector_norm": (torch.linalg.vector_norm, (3, -1)),
    "normalize": (F.normalize, (2.0, -1)),
    "silu": (F.silu, ()), "gelu": (F.gelu, ()), "softplus": (F.softplus, ()),
    "scaled_dot_product_attention": (F.scaled_dot_product_attention, (Y[0], Y[0])),
    "cross_entropy": (F.cross_entropy, (torch.tensor([[0, 3, 1], [2, 2, 0]]),)), "mse_loss": (F.mse_loss, (Y,)),
}


def test_every_reference_program_has_its_kernel():
    assert set(KERNELS) == set(rounding_bound.REFERENCES)


@pytest.mark.parametrize("name", sorted(KERNELS))
def test_a_reference_program_is_its_kernel_within_rounding(name):
    """The kernel's value and gradient against its reference program's, each side by its own recorded bound (the
    kernel's is the reference's, the premise; the reference's is its primitives')."""
    kernel, rest = KERNELS[name]
    x = (X[0] if name == "scaled_dot_product_attention" else X.transpose(1, 2) if name == "cross_entropy" else
         X.matmul(X.mT) if name == "baddbmm" else X).clone().requires_grad_()
    with rounding_bound.Recording() as recording:
        values = [kernel(x, *rest), rounding_bound.REFERENCES[name](x, *rest)]
        gradients = [torch.autograd.grad(value.sum() if name in ("norm", "var") else (value * value).sum(), x)[0]
                     for value in values]
    assert [call.name for call in recording.calls if call.aux is not None][:1] == [name]
    compared = [(got - reference, [rounding_bound.Values(recording, got), rounding_bound.Values(recording, reference)])
                for got, reference in (values, gradients)]
    if name == "hardsigmoid":       # torch has no derivative of its backward: its gradient has no bound
        with pytest.raises(rounding_bound.Refusal, match="hardsigmoid_backward"):
            rounding_bound.decide(compared[1:])
        compared.pop()
    assert all(decision.roundoff for decision in rounding_bound.decide(compared))
