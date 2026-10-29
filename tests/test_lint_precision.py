"""`lint`'s precision checks (`precision.lint`): the four analyses' exponents against a run's formats, as findings."""
import math
from fractions import Fraction

import pytest

from tensor_engine import ADAM, Chain, Elementwise, Graph, Precision, TrainingScale, derive_for, lint
from tensor_engine.formats import BF16, E4M3, FP16, FP32
from tensor_engine.lint import KINDS
from tensor_engine.model_zoo.models import gpt, mlp
from tensor_engine.parameterize import UnitInit
from tensor_engine.precision.accumulation import Rounding
from tensor_engine.precision.rounding import rounding_noise

pytestmark = pytest.mark.usefixtures("one_thread")

ANALYSES = ("stagnation", "range", "accumulation", "rounding")      # also the precision kinds
WEAK = TrainingScale.weak_force()
AT_BASE = {"width": 1.0, "batch": 1.0, "tokens": 1.0}


def of_kind(found, kind):
    return [f for f in found if f.kind == kind]


def range_finding(found, what):
    (finding,) = [f for f in of_kind(found, "range") if f.reason.startswith(f"stored {what} entries")]
    return finding


def test_without_precision_nothing_changes():
    """``precision=None`` is today's lint; with formats the other findings are unchanged and only appended."""
    graph = mlp()
    plain = lint(graph, ADAM)
    assert lint(graph, ADAM, precision=None) == plain
    found = lint(graph, ADAM, precision=Precision(BF16, FP16, BF16))
    assert [f.kind for f in found] == sorted((f.kind for f in found), key=KINDS.index)
    assert [f for f in found if f.kind not in ANALYSES and not f.reason.startswith(ANALYSES)] == plain
    assert {f.kind for f in found} == {"unchecked", "stagnation", "range", "accumulation"}


def test_stagnation_of_the_hidden_weight_only():
    """muP Adam on an MLP: the hidden weight has init RMS n^-1/2 (fan-in n) and steps of RMS lr ~ n^-1 (sign-like), so
    step / weight ~ n^-1/2 shrinks; the input weight (fan-in fixed: both Theta(1)) and the readout (init and lr both
    n^-1) keep a Theta(1) ratio and get no finding."""
    found = lint(mlp(), ADAM, precision=Precision(BF16, FP32))
    (stall,) = of_kind(found, "stagnation")
    assert stall.params == ("W_h1",)
    assert stall.scaling == "step / weight RMS like n^(-1/2), shrinking along width"
    assert "bf16 (u = 2^-8)" in stall.reason
    assert stall.fix.startswith("fp32 master weights; Kahan-compensated update; stochastic rounding")
    from tensor_engine.precision.stagnation import ratio      # a cross-check against the analysis
    d = derive_for(mlp(), ADAM)
    assert ratio(d, ADAM)["W_h1"][0].exponent.get("width") == Fraction(-1, 2)


def test_stagnation_needs_round_to_nearest():
    found = lint(mlp(), ADAM, training=WEAK, precision=Precision(BF16, FP32, rounding=Rounding.STOCHASTIC))
    assert not of_kind(found, "stagnation")


def test_range_follows_the_gauge():
    """muP storage keeps the hidden weight at its init RMS n^-1/2 (drifting toward underflow) and its gradient at
    x delta^T ~ n^-1; unit storage divides the weight by the multiplier n^-1/2 (Theta(1), no drift) and multiplies the
    gradient by it (n^-3/2), while the materialised effective weight keeps n^-1/2."""
    mup = lint(mlp(), ADAM, precision=Precision(BF16, FP16))
    unit = lint(mlp(), ADAM, precision=Precision(BF16, FP16, gauge=UnitInit()))
    weight = [f for f in of_kind(mup, "range") if f.reason.startswith("stored weight entries (init, trained)")
              and "W_h1" in f.params]
    assert [f.scaling for f in weight] == ["entries like n^(-1/2): toward underflow along width"]
    assert not [f for f in of_kind(unit, "range") if f.reason.startswith("stored weight entries")
                and "W_h1" in f.params]
    assert not [f for f in of_kind(mup, "range") if f.reason.startswith("stored effective weight")]
    (effective,) = [f for f in of_kind(unit, "range") if f.reason.startswith("stored effective weight")
                    and "W_h1" in f.params]
    assert effective.scaling == "entries like n^(-1/2): toward underflow along width"
    (mup_grad,) = [f for f in of_kind(mup, "range") if f.reason.startswith("stored gradient") and "W_h1" in f.params]
    (unit_grad,) = [f for f in of_kind(unit, "range") if f.reason.startswith("stored gradient") and "W_h1" in f.params]
    assert mup_grad.scaling == "entries like n^-1: toward underflow along width"
    assert unit_grad.scaling == "entries like n^(-3/2): toward underflow along width"
    assert "in fp16 over" in mup_grad.reason and "in bf16 over" in effective.reason


@pytest.mark.parametrize("fmt, maximum, overflow, normal, subnormal, binades", [
    (FP16, 65504, 65504 + 16, 2 ** -14, 2 ** -24, "30.0"),             # IEEE binary16: ulp(max) = 2^(15-10)
    (BF16, (2 - 2 ** -7) * 2 ** 127, 2 ** 128 - 2 ** 119, 2 ** -126, 2 ** -133, "254.0"),
    (E4M3, 448, 448 + 16, 2 ** -6, 2 ** -9, "15.0"),                   # OCP E4M3: ulp(448) = 2^(8-3)
])
def test_binades_are_the_format_spec_range(fmt, maximum, overflow, normal, subnormal, binades):
    """A scale fixed at the base holds a tensor over log2(overflow / normal) binades: the round-to-nearest boundaries
    above max (max + ulp/2) and below the smallest normal (min_normal - min_subnormal / 2), from literal spec values."""
    assert (fmt.max, fmt.min_normal, fmt.min_subnormal) == (maximum, normal, subnormal)
    assert f"{math.log2(overflow) - math.log2(normal - subnormal / 2):.1f}" == binades
    found = lint(mlp(), ADAM, precision=Precision(fmt, fmt))
    assert f"in {fmt.name} over at most {binades} binades" in range_finding(found, "backward").reason


def test_shared_loss_scale():
    """Backward tensors and gradients are n^-1 in the hidden groups and Theta(1) at the readout: one shared loss scale's
    window closes along width, while each group's own spread is zero. With a training scale the per-token backward
    tensors carry 1/B (mean loss) and the minibatch-mean gradients B^-1/2 (noise-dominated): every group spreads along
    batch, so no per-group scale keeps a window open."""
    (width,) = [f for f in of_kind(lint(mlp(), ADAM, precision=Precision(BF16, FP16)), "range")
                if f.reason.startswith("one loss scale")]
    assert width.params == ("W_h1", "W_in", "W_out", "b_h1", "b_in", "b_out")
    assert width.scaling == "their powers along width span -1 to 0" and "fp16 is at most 30.0 binades" in width.reason
    trained = [f for f in lint(mlp(), ADAM, training=WEAK, precision=Precision(BF16, FP16))
               if f.reason.startswith("one loss scale")]
    (batch,) = [f for f in trained if "along batch" in f.scaling]
    assert batch.params == () and batch.scaling == "their powers along batch span -1 to -1/2"
    assert batch.fix.startswith("no group's own window stays open")


def test_rounding_grows_where_both_pieces_grow():
    """SR variance over batch diffusion is bounded by min(small, large) monomials: it grows along an axis iff both
    powers are positive (else it is bounded or shrinks). Checked against `RoundingNoise.ratio` at sizes 2^40 and 2^60
    times the base (base values: weight 1, step and diffusion 1e-3)."""
    found = lint(mlp(), ADAM, training=WEAK, precision=Precision(BF16, FP32, rounding=Rounding.STOCHASTIC))
    flagged = {(param, axis) for f in of_kind(found, "rounding") for param in f.params
               for axis in f.scaling.split("growing along ")[1].split(", ")}
    d = derive_for(mlp(), ADAM)
    noise = rounding_noise(d, ADAM, WEAK, BF16, {name: (1.0, 1e-3, 1e-3) for name in d.params})
    grows = set()
    for name, record in noise.items():
        for axis in ("width", "batch", "tokens"):
            near, far = (record.ratio({**AT_BASE, axis: 2.0 ** k}) for k in (40, 60))
            if far > 2 * near:
                grows.add((name, axis))
            else:
                assert far <= near * (1 + 1e-12), (name, axis)      # bounded or shrinking
    assert flagged == grows == {("W_h1", "width")}
    (rounding,) = of_kind(found, "rounding")
    assert rounding.scaling == "bound like min(n^(1/2), B^-1 D n), growing along width"


def dense_mlp() -> Graph:
    g = Graph()
    hidden = g.dim("hidden", width=1)
    h = g.act(g.linear(g.input("x", g.dim("in"), encoding="dense"), hidden, "W_in"), "relu", name="h")
    g.loss(g.linear(h, g.dim("out"), "W_out"))
    return g


def test_accumulation_of_growing_sums():
    """A dense-input MLP: weight gradients sum K ~ B independent terms (gain K^1/2: swamping from u^-2 = 2^16 terms in
    bf16); the readout's forward sums K ~ n aligned terms of the trained input (gain K: from u^-1 = 2^8); the input
    layer's forward sum has a fixed length and no finding."""
    found = of_kind(lint(dense_mlp(), ADAM, precision=Precision(FP32, FP32, BF16)), "accumulation")
    by_what = {f.reason.split(" sums")[0]: f for f in found}
    assert set(by_what) == {"weight gradient", "forward"}
    assert by_what["weight gradient"].params == ("W_in", "W_out")
    assert by_what["weight gradient"].scaling == "K like B" and "from K = 2^16" in by_what["weight gradient"].reason
    assert by_what["forward"].params == ("W_out",)
    assert by_what["forward"].scaling == "K like n" and "from K = 2^8" in by_what["forward"].reason
    assert not of_kind(lint(dense_mlp(), ADAM, precision=Precision(FP32, FP32)), "accumulation")


def test_analyses_that_cannot_run_are_unchecked():
    """Undeclared sums (a trainable lookup), SR without a training scale, a missing training scale for batch and
    tokens, and exponents open along batch / tokens: each an unchecked finding naming the analysis and why."""
    found = lint(gpt(), ADAM, sizes={"ctx": 9, "d_model": 16},
                 precision=Precision(BF16, BF16, BF16, Rounding.STOCHASTIC))
    unchecked = sorted((f.reason, f.params) for f in of_kind(found, "unchecked"))
    assert len(unchecked) == 4
    lookup = "accumulation: linear: accumulation of a lookup's weight gradient"
    assert [params for reason, params in unchecked[:2] if reason.startswith(lookup)] == [("wpe",), ("wte",)]
    assert unchecked[2][0] == "range: no training scale, so batch and tokens are not checked"
    assert unchecked[3][0].startswith("rounding: stochastic rounding is weighed against the batch noise")
    # the other ops' sums are still checked: the attention and MLP matrices' forward sums over the width
    (forward,) = [f for f in of_kind(found, "accumulation") if f.reason.startswith("forward") and "W_q0" in f.params]
    assert forward.scaling == "K like n"
    training = TrainingScale(stationary_response="skewed", skew_batch_regime="below_sqrt_duration")
    found = lint(mlp(biases=False), Chain(Elementwise(memory_class="fixed")), training=training,
                 precision=Precision(BF16, BF16))
    (stall,) = [f for f in of_kind(found, "unchecked") if f.reason.startswith("stagnation")]
    assert stall.params == ("W_h1", "W_in", "W_out") and stall.scaling == "not checked along batch, tokens"
    assert stall.reason == "stagnation: batch, tokens: skewed response below sqrt(duration) has no scalar transfer rule"
    assert [f.params for f in of_kind(found, "stagnation")] == [("W_h1",)]     # width is still checked
