"""`lint`'s precision checks (`precision.lint`): the four analyses' exponents against a run's formats, as findings."""
from tensor_engine.objectives import CROSS_ENTROPY
from fractions import Fraction

import pytest
import torch
from torch import nn
from torch.utils._python_dispatch import TorchDispatchMode

from tensor_engine import (ADAM, SGD, Chain, Elementwise, Graph, Mono, Precision, TrainingScale, core, derive_for,
                           lint, trace)
from tensor_engine.exponents import mono_max, mono_min
from tensor_engine.assumptions import (BOUNDED_PARTIAL_SUMS, MEAN_INDEPENDENT_ROUNDING, SHARED_BATCH_MEAN,
                                       FIXED_ID_LAW, ROW_MEMORY, ROW_STEP_HITS, SWAMPING_AT_RMS_VALUES,
                                       TRAINED_GAIN_READING)
from tensor_engine.findings import KINDS
from tensor_engine.formats import BF16, E4M3, FP16, FP32, MXFP8_E4M3
from tensor_engine.graph import Count, Reduction
from tensor_engine.model_zoo.models import gpt, hdit_graph, mlp, multi_stream
from tensor_engine.parameterization import UnitInit
from tensor_engine.precision.accumulation import Rounding, op_errors
from tensor_engine.precision import lint as precision_lint
from tensor_engine.precision.lint import AUTOCAST_CAST, _loss_scale, _rays
from tensor_engine.param_geometry import casts_param
from tensor_engine.precision.quantity import Open
from tensor_engine.precision.range import (MEAN_LOSS, ZERO_INIT, Kind, Regime, Stored, at_regime, loss_scale,
                                          stored_tensors)
from tensor_engine.precision.rounding import rounding_noise
from tensor_engine.precision.stagnation import DOMINANT_PART
from tensor_engine.primitives.depth_read import attnres_graph
from tensor_engine.primitives.route import moe_block
from tensor_engine.sde import Undetermined, parameter_schedules
from tests.cached import cache, copied

pytestmark = pytest.mark.usefixtures("one_thread")

PRECISION_KINDS = ("stagnation", "range", "accumulation", "rounding", "precision unchecked")
WEAK = TrainingScale.noise_dominated(duration_exponent=Fraction(-1, 2))
AT_BASE = {"width": 1.0, "batch": 1.0, "tokens": 1.0}


def of_kind(found, kind):
    return [f for f in found if f.kind == kind]


@cache
def _mlp_adam():
    graph = mlp()
    return graph, derive_for(graph, ADAM)


@cache
def _mlp_findings(precision, training=None):
    graph, d = _mlp_adam()
    return lint(graph, ADAM, derivation=d, training=training, precision=precision)


def test_without_precision_nothing_changes():
    """``precision=None`` is today's lint; with formats the other findings are unchanged and only appended, and the
    precision notes rank below every other kind but the informational exposure."""
    graph, d = _mlp_adam()
    plain = lint(graph, ADAM, derivation=d)
    assert lint(graph, ADAM, derivation=d, precision=None) == plain
    found = _mlp_findings(Precision(BF16, FP16, BF16))
    assert [f.kind for f in found] == sorted((f.kind for f in found), key=KINDS.index)
    assert [f for f in found if f.kind not in PRECISION_KINDS] == plain
    assert {f.kind for f in found if f.kind in PRECISION_KINDS} == {"stagnation", "range", "accumulation",
                                                                     "precision unchecked"}
    assert KINDS[-2:] == ("precision unchecked", "exposure") and KINDS.index("unchecked") < KINDS.index("dead")


def test_stagnation_of_the_hidden_weight_only():
    """muP Adam on an MLP: the hidden weight has init RMS n^-1/2 (fan-in n) and steps of RMS lr ~ n^-1 (sign-like), so
    step / weight ~ n^-1/2 shrinks; the input weight (fan-in fixed: both Theta(1)) and the readout (init and lr both
    n^-1) keep a Theta(1) ratio and get no finding. Without a training scale the exponent rests on the dominant weight
    part only."""
    found = _mlp_findings(Precision(BF16, FP32))
    (stall,) = of_kind(found, "stagnation")
    assert stall.params == ("W_h1",)
    assert stall.scaling == "step / weight RMS like n^(-1/2), shrinking along width"
    assert "bf16 (u = 2^-8)" in stall.reason
    assert stall.fix.startswith("fp32 master weights; Kahan-compensated update; stochastic rounding")
    assert stall.assumes == (DOMINANT_PART,) and str(stall).endswith("; assumes: dominant weight part")


def test_stagnation_needs_round_to_nearest():
    found = _mlp_findings(training=WEAK, precision=Precision(BF16, FP32, rounding=Rounding.STOCHASTIC))
    assert not of_kind(found, "stagnation")


def test_range_follows_the_gauge():
    """muP storage keeps the hidden weight at its init RMS n^-1/2 (drifting toward underflow) and its gradient at
    x delta^T ~ n^-1; unit storage divides the weight by the multiplier n^-1/2 (Theta(1), no drift) and multiplies the
    gradient by it (n^-3/2), while the materialised effective weight keeps n^-1/2. A fixed scale leaves a format of W
    binades within a size ratio 2^(W/|p|): fp16 spans 30 binades, so n^-1/2 leaves it within 2^60."""
    mup = _mlp_findings(Precision(FP16, FP16))
    unit = _mlp_findings(Precision(FP16, FP16, gauge=UnitInit()))
    weight = [f for f in of_kind(mup, "range") if f.reason.startswith("stored weight entries (init, trained) drift")
              and "W_h1" in f.params]
    assert [f.params for f in weight] == [("W_h1",)]
    assert [f.scaling for f in weight] == ["entries like n^(-1/2): toward underflow along width; out of any fixed "
                                           "scale within a size ratio of 2^60.0 along width"]
    assert not [f for f in of_kind(unit, "range") if f.reason.startswith("stored weight entries")
                and "W_h1" in f.params]
    assert not [f for f in of_kind(mup, "range") if f.reason.startswith("stored effective weight")]
    (effective,) = [f for f in of_kind(unit, "range") if f.reason.startswith("stored effective weight")
                    and "W_h1" in f.params]
    assert effective.scaling.startswith("entries like n^(-1/2): toward underflow along width;")
    (mup_grad,) = [f for f in of_kind(mup, "range") if f.reason.startswith("stored gradient") and "W_h1" in f.params]
    (unit_grad,) = [f for f in of_kind(unit, "range") if f.reason.startswith("stored gradient") and "W_h1" in f.params]
    assert mup_grad.scaling.startswith("entries like n^-1: toward underflow along width;")
    assert mup_grad.scaling.endswith("within a size ratio of 2^30.0 along width")       # fp16: 30 binades
    assert unit_grad.scaling.startswith("entries like n^(-3/2): toward underflow along width;")
    assert "in fp16 over" in mup_grad.reason and "in fp16 over" in effective.reason


def test_autocast_weight_reads_are_range_checked():
    """Standard AMP stores the weights in fp32 but autocast hands each matrix product an fp16 copy, so W_h1 (n^-1/2) and
    W_out (n^-1) drift out of fp16 as they do when stored in fp16; the fp32 master alone does not. The token embedding's
    lookup is an index read, not cast."""
    def drifting(precision):
        return {f.params: f for f in of_kind(_mlp_findings(precision), "range")
                if "weight entries" in f.reason or "weight copy entries" in f.reason}
    stored, cast = drifting(Precision(FP16, FP16)), drifting(Precision(FP32, FP16))
    assert set(cast) == set(stored) == {("W_h1",), ("W_out",)}
    for params, finding in cast.items():
        assert finding.scaling == stored[params].scaling and "in fp16" in finding.reason
        assert AUTOCAST_CAST in finding.assumes
    assert not drifting(Precision(FP32, FP32))


def test_the_cast_reads_are_torchs():
    """Each op's `casts_param` is what torch autocast does to a traced module: the parameters it copies to fp16."""
    class Kernels(nn.Module):
        def __init__(self, width):
            super().__init__()
            self.embed = nn.Embedding(16, width)
            self.conv = nn.Conv1d(width, width, 3, groups=width, padding=2)
            self.gain = nn.Parameter(torch.ones(width))
            self.mix = nn.Linear(width, width, bias=False)
            self.free = nn.Parameter(torch.zeros(width))
            self.norm = nn.LayerNorm(width)
            self.shift = nn.Parameter(torch.zeros(width))
            self.head = nn.Linear(width, 16)

        def forward(self, ids):
            x = self.conv(self.embed(ids).transpose(1, 2))[..., :ids.shape[1]].transpose(1, 2)
            x = nn.functional.layer_norm(self.mix(self.norm(x * self.gain)) + self.free, (x.shape[-1],), None, self.shift)
            return self.head(x)

    example = lambda _: (torch.randint(0, 16, (2, 4)),)  # noqa: E731
    graph = trace(Kernels, example, (8, 16), {"ids": "BT"}, objective=CROSS_ENTROPY).graph
    declared = {op.param.name for op in graph.ops if op.param is not None
                and (op.param.kernel_bias or casts_param(op))}
    model, copied_params = Kernels(8), set()

    class Copies(TorchDispatchMode):
        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            if func is torch.ops.aten._to_copy.default:
                copied_params.update(n for n, p in model.named_parameters() if args[0].data_ptr() == p.data_ptr())
            return func(*args, **(kwargs or {}))

    with torch.autocast("cpu", dtype=torch.float16), Copies():
        model(*example(model))
    assert declared == copied_params == {"conv.weight", "conv.bias", "mix.weight", "head.weight", "head.bias"}


def test_a_query_read_against_computed_keys_is_not_cast():
    """`depth_read` sums its query against normalised keys it computes (`torch_ops`: an entrywise product, then a sum),
    which autocast runs in the stored format."""
    graph = attnres_graph(1, zero_init=False)
    assert [casts_param(op) for op in graph.ops if op.kind == "depth_read"] == [False] * 3


def test_eps_against_the_state_format():
    """torch adds eps in the state's dtype (the weights' unless ``state`` says otherwise). Adam's 1e-8 is below half of
    fp16's smallest subnormal (2^-25 ~ 3e-8), so a zero second moment divides 0 by 0; in fp32 it is safe at every
    reachable width. Adam's eps shrinks like n^-1: from 1e-3 it reaches 2^-25 at a size ratio of 1e-3 * 2^25 ~
    2^15.0. Without the base eps a narrow state is reported unchecked."""
    def eps(precision):
        return [f for f in _mlp_findings(precision) if f.reason.startswith("eps")]
    (vanished,) = eps(Precision(FP32, FP16, state=FP16, eps=1e-8))
    assert vanished.scaling == "already at the base sizes" and "fp16 (2^-25)" in vanished.reason
    assert vanished.params == ("W_h1", "W_in", "W_out", "b_h1", "b_in", "b_out")
    assert not eps(Precision(FP32, FP16, eps=1e-8))
    shrinking = eps(Precision(FP16, FP16, eps=1e-3))
    assert {p for f in shrinking for p in f.params} == {"W_h1", "W_in", "b_h1", "b_in"}
    assert {f.scaling for f in shrinking} == {"eps like n^-1: vanishes within a size ratio of 2^15.0 along width"}
    (unchecked,) = eps(Precision(FP16, FP16))
    assert unchecked.kind == "precision unchecked" and not eps(Precision(BF16, FP16))


def test_without_the_core_rounding_is_unchecked(monkeypatch):
    """The schedule is undetermined without the compiled core: each rounding record says so instead of adding its
    undetermined clocks."""
    graph, d = _mlp_adam()
    monkeypatch.setattr(core, "_LIB", None)
    found = lint(graph, ADAM, derivation=d, training=WEAK,
                 precision=Precision(BF16, FP16, rounding=Rounding.STOCHASTIC))
    rounding = [f for f in of_kind(found, "precision unchecked") if f.reason.startswith("rounding")]
    assert {p for f in rounding for p in f.params} == set(graph.params)
    assert all(core.UNAVAILABLE.statement in f.reason for f in rounding)


def test_range_toward_overflow():
    """muP Adam under the weak-force schedule: a bias's step has RMS lr (Theta(1) in width) times the schedule's
    B D^-1, so its stored update grows along batch (toward overflow) and shrinks along tokens; the exponent rests on the
    schedule's assumptions and its members' premises (`Derivation.param_stated`), not on the entry law."""
    _, d = _mlp_adam()
    schedule = parameter_schedules(d, ADAM, WEAK)["b_in"]
    assert schedule.update == Mono.of(batch=1, tokens=-1) and d.params["b_in"].mu == Mono()
    found = _mlp_findings(training=WEAK, precision=Precision(FP16, FP16))
    (update,) = [f for f in of_kind(found, "range") if f.reason.startswith("stored update entries (trained) drift")
                 and "b_in" in f.params]
    assert update.params == ("W_in", "b_h1", "b_in", "b_out")       # every group of lr Theta(1) in width: one finding
    assert update.scaling == ("entries like B D^-1: toward overflow along batch; toward underflow along tokens; out of "
                              "any fixed scale within a size ratio of 2^30.0 along batch, 2^30.0 along tokens")
    premises = {s for name in update.params for s in d.param_stated.get(name, ())}
    assert set(update.assumes) == set(schedule.assumes) | premises | {ROW_MEMORY, ROW_STEP_HITS} and premises  # W_in


def test_zero_init_rows_are_skipped():
    """A zero-init bias's init weight is exact zeros, inside every format: the analysis marks it `ZERO_INIT` and lint
    reports no unchecked row for it. The lookup gradient and v read the dense batch law under `ROW_STEP_HITS` and
    `ROW_MEMORY`; only their entry law stays unchecked."""
    _, d = _mlp_adam()
    tensors, _ = stored_tensors(d, ADAM)
    assert {t.key: t for t in tensors}[Kind.WEIGHT, "b_in", Regime.INIT].rms is ZERO_INIT
    found = _mlp_findings(training=WEAK, precision=Precision(BF16, FP16))
    unchecked = [f for f in of_kind(found, "precision unchecked") if f.params and "batch, tokens:" in f.reason]
    assert unchecked == []
    laws = [f for f in of_kind(found, "precision unchecked") if "sparse-support-range" in f.reason]
    assert {(f.params, f.reason.split(":")[0], f.scaling) for f in laws} == {
        (("W_in",), "range (gradient entries, trained)", "not checked"),
        (("W_in",), "range (second moment entries, trained)", "not checked")}
    assert not [f for f in found if "zero init" in f.reason]


@pytest.mark.parametrize("fmt, overflow, normal, binades", [
    (FP16, Fraction(65504) + 16, Fraction(2) ** -14 - Fraction(2) ** -25, "30.0"),   # ulp(65504) = 2^(15-10)
    (E4M3, Fraction(448) + 16, Fraction(2) ** -6 - Fraction(2) ** -10, "15.0"),      # OCP E4M3: ulp(448) = 2^(8-3)
])
def test_binades_are_the_format_spec_range(fmt, overflow, normal, binades):
    """A scale fixed at the base holds a tensor over W = log2(overflow / normal) binades: the round-to-nearest
    boundaries max + ulp(max)/2 and min_normal - min_subnormal/2, from spec literals (fp16 max 65504, min normal 2^-14,
    min subnormal 2^-24; e4m3 max 448, 2^-6, 2^-9)."""
    assert (fmt.overflow, fmt.normal) == (overflow, normal)
    found = [f for f in of_kind(_mlp_findings(Precision(fmt, fmt)), "range")
             if f.reason.startswith("stored")]
    assert found and all(f"in {fmt.name} over at most {binades} binades (between the normal boundary and overflow)"
                         in f.reason for f in found)


def test_unreachable_ratios_are_dropped():
    """bf16 spans 254 binades (max (2 - 2^-7) 2^127 + ulp/2 with ulp(max) = 2^120, normal boundary 2^-126 - 2^-134) and
    fp32 254 too: an mlp's exponents (|p| <= 2 along width, 1 along batch and tokens) leave them only past a size ratio
    of 2^127 > 2^63, which no int64-indexed axis reaches, so no range finding; fp16 (30 binades) still reports."""
    assert (BF16.overflow, BF16.normal) == ((2 - Fraction(2) ** -7) * Fraction(2) ** 127 + Fraction(2) ** 119,
                                            Fraction(2) ** -126 - Fraction(2) ** -134)
    for fmt in (BF16, FP32):
        assert not of_kind(_mlp_findings(training=WEAK, precision=Precision(fmt, fmt)), "range")
    assert of_kind(_mlp_findings(training=WEAK, precision=Precision(FP32, FP16)), "range")


def test_unreachable_axes_leave_the_bound(monkeypatch):
    """fp16 spans 30 binades: entries B^(1/4) n^-1 leave a fixed scale within 2^30 along width but only past 2^120
    along batch, which no int64-indexed axis reaches, so batch is in neither the direction nor the bound; entries
    B^(1/4) alone have no reachable axis and no finding."""
    rows = (Stored("W", Kind.WEIGHT, Regime.INIT, Mono.of(width=-1, batch=Fraction(1, 4)), "W"),
            Stored("V", Kind.WEIGHT, Regime.INIT, Mono.of(batch=Fraction(1, 4)), "V"))
    monkeypatch.setattr(precision_lint, "stored_tensors", lambda *args: (rows, ()))
    (found,) = precision_lint._range(None, ADAM, None, Precision(FP16, FP16), None)
    assert found[1] == ("W",)
    assert found[3] == ("entries like B^(1/4) n^-1: toward underflow along width; out of any fixed scale within a size "
                        "ratio of 2^30.0 along width")


def test_range_open_axes_keep_width():
    """A fixed-memory optimizer under a skewed stationary response: the gradient and v carry the batch-noise factor b,
    whose A/sigma is not stated, and the update the step factor, which has no transfer rule. The hidden gradient
    (n^-1, fp16: 2^30) remains checked along width; the input lookup has no whole-tensor entry law."""
    training = TrainingScale(stationary_response="skewed", skew_batch_regime="below_sqrt_duration",
                             innovations=None)
    found = lint(mlp(biases=False), Chain(Elementwise(memory_class="fixed")), training=training,
                 precision=Precision(FP16, FP16))
    unchecked = {f.reason: (f.params, f.scaling) for f in of_kind(found, "precision unchecked")
                 if f.reason.startswith("range")}
    every = ("W_h1", "W_in", "W_out"), "not checked along batch, tokens"
    noise = "batch, tokens: root second moment b: A/sigma at the base point is not stated"
    assert {reason: value for reason, value in unchecked.items()
            if "sparse-support-range" not in reason and "temporal-second-moment-law" not in reason} == {
                         f"range (gradient entries, trained): {noise}": every,
                         f"range (second moment entries, trained): {noise}": every,
                         "range (update entries, trained): batch, tokens: skewed response below sqrt(duration) has no "
                         "scalar transfer rule": every}
    assert {value for reason, value in unchecked.items() if "temporal-second-moment-law" in reason} == {
        (("W_h1",), "not checked"), (("W_out",), "not checked")}
    (gradient,) = [f for f in of_kind(found, "range") if f.reason.startswith("stored gradient entries")]
    assert gradient.params == ("W_h1",)
    assert gradient.scaling == ("entries like n^-1: toward underflow along width; out of any fixed scale within a size "
                                "ratio of 2^30.0 along width")


def test_piecewise_range_reads_each_axis():
    """HDiT under SGD: the mapping network conditions the AdaRMSNorms of both the outer stacks (depth_outer) and the
    middle one (depth_mid), so its init gradient sums two branches, max(depth_mid^(-1/2), depth_outer^(-1/2)) n^-1.
    Along one axis alone a max takes its largest power: width -1, either depth max(-1/2, 0) = 0. Both depths growing
    together give max(-1/2, -1/2) = -1/2, not 0 + 0: that ray drifts too (width with both: -3/2 = -1 + -1/2, a sum of
    parts, not listed). So the eight mapping parameters' init gradients drift toward underflow along width (fp16
    W = 30: 2^30) and along both depths together (2^(30 / (1/2)) = 2^60), flagged as piecewise, with no crossing-size
    pointer."""
    found = [f for f in of_kind(lint(hdit_graph(), SGD, precision=Precision(FP16, FP16)), "range")
             if f.reason.startswith("stored gradient entries (init)")]
    mapping = ("time_in", "map_in", "map.norm", "map.up", "map.norm2", "map.gate", "map.down", "map_out")
    (piecewise,) = [f for f in found if f.params == tuple(sorted(mapping))]
    assert piecewise.scaling == ("entries like max(depth_mid^(-1/2) n^-1, depth_outer^(-1/2) n^-1): toward underflow "
                                 "along width; along depth_mid and depth_outer together (power -1/2); out of any fixed "
                                 "scale within a size ratio of 2^30.0 along width, 2^60.0 along depth_mid and "
                                 "depth_outer together (piecewise: with unequal piece constants these powers hold only "
                                 "past the kink)")
    assert piecewise.fix.endswith("wider-range format; no sizes: a crossing size needs one power law, and the scale "
                                  "is piecewise")


def test_rays_of_a_piecewise_scale():
    """`_rays` by hand. max(L1^-1/2 n^-1, L2^-1/2 n^-1): alone L1 0, L2 0, n -1; L1 with L2 -1/2 (not 0 + 0); L1 with n
    max(-3/2, -1) = -1 = 0 + -1 and the triple -3/2 = -1/2 + -1 are sums of parts. min(E^-1/2 G^-1/2 n^-1/2,
    E^-1/2 n^-1): alone E -1/2, G min(-1/2, 0) = -1/2, n min(-1/2, -1) = -1; G with n min(-1, -1) = -1, not -3/2; E with
    G -1 and E with n -3/2 are sums, and so is the triple (-3/2 = -1/2 + -1). A power law has its axes only."""
    half = Fraction(1, 2)
    hdit = mono_max([Mono.of(depth_mid=-half, width=-1), Mono.of(depth_outer=-half, width=-1)])
    assert _rays(hdit) == {("depth_mid",): 0, ("depth_outer",): 0, ("width",): -1,
                           ("depth_mid", "depth_outer"): -half}
    gate = mono_min([Mono.of(experts=-half, granularity=-half, width=-half), Mono.of(experts=-half, width=-1)])
    assert _rays(gate) == {("experts",): -half, ("granularity",): -half, ("width",): -1, ("granularity", "width"): -1}
    assert _rays(Mono.of(width=-1, depth=half)) == {("depth",): half, ("width",): -1}


def test_shared_loss_scale_reads_joint_rays():
    """A backward row max(L1^-1/2, L2^-1/2) against a Theta(1) one: no spread along either depth alone (0 and 0), but
    along both together -1/2 against 0: fp16's window (30 binades) closes within 2^(30 / (1/2)) = 2^60. The two groups
    tie (one vote each), so both are blamed; the piecewise group's window has no crossing size."""
    half = Fraction(1, 2)
    rows = (Stored("A", Kind.BACKWARD, Regime.TRAINED, mono_max([Mono.of(depth_mid=-half), Mono.of(depth_outer=-half)]),
                   "A"),
            Stored("C", Kind.BACKWARD, Regime.TRAINED, Mono(), "C"))
    (finding,) = _loss_scale(rows, FP16, None)
    assert finding[1] == ("A", "C")
    assert finding[3] == "their powers along depth_mid and depth_outer together span -1/2 to 0: closed within a size " \
                         "ratio of 2^60.0"
    assert finding[4] == ("per-group loss scales keep A, C open; no sizes: a crossing size needs one power law, and "
                          "the scale is piecewise")


def test_loss_scale_leaves_out_rows_open_along_the_axis():
    """A row open along width has no width power: along width it neither votes nor spreads. B open along width leaves
    A (-1) against C (0), a tie that blames both; B open along batch only keeps its 0 along width, so B and C outvote
    A, which alone is blamed."""
    why = Undetermined("open")

    def rows(open_axes):
        return (Stored("A", Kind.BACKWARD, Regime.TRAINED, Mono.of(width=-1), "A"),
                Stored("B", Kind.GRADIENT, Regime.TRAINED, Mono(), "B", open=Open(frozenset(open_axes), why)),
                Stored("C", Kind.BACKWARD, Regime.TRAINED, Mono(), "C"))
    (finding,) = _loss_scale(rows({"width"}), FP16, None)
    assert finding[1] == ("A", "C")
    (finding,) = _loss_scale(rows({"batch"}), FP16, None)
    assert finding[1] == ("A",)


def test_shared_loss_scale():
    """Backward tensors and gradients are n^-1 in the hidden groups and the activations' (no parameter: h0, h1), and
    Theta(1) at the readout: one shared loss scale's window closes along width (spread 1: within 2^(30/1) in fp16), the
    readout being off the common power, while each group's own spread is zero. With a training scale the per-token
    backward tensors carry 1/B (mean loss) and the minibatch-mean gradients B^-1/2 (noise-dominated): every parameter
    group spreads along batch (within 2^(30 / (1/2))). The activations' backward tensors are all 1/B, but tensors of
    no parameter have no per-group scale (`loss_scale(group=None)` is every group), so no group's window stays open.
    The lookup W_in has no whole-tensor entry law, so its group has no checked window on any axis."""
    (width,) = [f for f in of_kind(_mlp_findings(Precision(BF16, FP16)), "range")
                if f.reason.startswith("one loss scale")]
    assert width.params == ("W_out", "b_out")
    assert width.reason.endswith("; tensors of no parameter: h0, h1") and "fp16 is at most 30.0 binades" in width.reason
    assert width.scaling == "their powers along width span -1 to 0: closed within a size ratio of 2^30.0"
    assert width.fix == ("per-group loss scales (`precision.range.loss_scale(group=...)`) keep W_h1, W_out, "
                         "b_h1, b_in, b_out open; W_in unchecked (entry law not derived)")
    trained = [f for f in _mlp_findings(training=WEAK, precision=Precision(BF16, FP16))
               if f.reason.startswith("one loss scale")]
    (batch,) = [f for f in trained if "along batch" in f.scaling]
    assert batch.params == ("W_h1", "W_out", "b_h1", "b_in", "b_out")
    assert batch.scaling == "their powers along batch span -1 to -1/2: closed within a size ratio of 2^60.0"
    assert batch.fix == ("no group's own window stays open: per-tensor scales or a wider-range format; "
                         "W_in unchecked (entry law not derived)")
    assert MEAN_LOSS in batch.assumes


def test_lint_refuses_sparse_group_windows_without_training():
    """A fixed vocabulary still has exact-zero columns; its constant support exponent cannot certify a window."""
    found = _mlp_findings(Precision(BF16, FP16))
    unchecked = [f for f in of_kind(found, "precision unchecked") if "sparse-support-range" in f.reason]
    assert {(f.params, f.reason.split(":")[0]) for f in unchecked} == {
        (("W_in",), "range (gradient entries, trained)"),
        (("W_in",), "range (second moment entries, trained)")}
    assert all(f.scaling == "not checked" for f in unchecked)
    assert not [f for f in of_kind(found, "range") if f.reason.startswith(("stored gradient", "stored second moment"))
                and "W_in" in f.params]


@pytest.mark.parametrize("law, support", [(Undetermined("unproved entry law"), Mono()),
                                        (None, Mono.of(width=-1)), (None, Undetermined("unknown occupancy"))])
def test_lint_refuses_the_entire_group_with_an_unproved_range_law(monkeypatch, law, support):
    bad = Stored("bad", Kind.GRADIENT, Regime.TRAINED, Mono.of(width=-1), "blocked", law=law, support=support)
    sibling = Stored("sibling", Kind.BACKWARD, Regime.TRAINED, Mono.of(width=-1), "blocked")
    good = Stored("good", Kind.GRADIENT, Regime.TRAINED, Mono(), "safe")
    unowned = Stored("unowned", Kind.BACKWARD, Regime.TRAINED, Mono.of(width=-1))
    rows = (bad, sibling, good, unowned)
    monkeypatch.setattr(precision_lint, "stored_tensors", lambda *args: (rows, ()))
    findings = precision_lint._range(None, ADAM, None, Precision(BF16, FP16), lambda _: ())
    assert any(f[0] == "precision unchecked" and bad.range_law.reason in f[2] for f in findings)
    assert not any(f[0] == "range" and f[2].startswith("stored gradient") for f in findings)
    (shared,) = [f for f in findings if f[2].startswith("one loss scale")]
    assert shared[4].startswith("per-group loss scales (`precision.range.loss_scale(group=...)`) keep safe open;")
    assert shared[4].endswith("blocked unchecked (entry law not derived)")


def normed_graph() -> Graph:
    """W_r between two norms over its fixed output dim: its input is n^-1/2 at init (onset's step 1)."""
    g = Graph()
    vocab, d_model, k = g.dim("vocab"), g.dim("d_model", width=1), g.dim("k")
    h = g.linear(g.input("tokens", vocab), d_model, "embed")
    g.loss(g.linear(g.norm(g.linear(g.norm(h, "ln"), k, "W_r"), "ln_r"), vocab, "unembed"))
    return g


def test_loss_scale_per_regime():
    """Init and trained gradients never meet in one step, so each regime's window is its own. SGD on `normed_graph`:
    trained, ln has backward and gradient n^-1, W_r, ln_r and unembed Theta(1) (ln off; spread 1, 2^30 in fp16). At
    init only the stored gradients have a reading (backward tensors are derived at the training scale only): ln's is
    n^-1/2, W_r's n^(1/2), ln_r's and unembed's their trained 1 (equal, so no init row); ln and W_r are off the common
    power 0, spread 1, 2^30. The unread backward tensors are reported. The lookup embed has no whole-tensor entry law,
    so it is unchecked in both."""
    d = derive_for(normed_graph(), SGD)
    tensors, _ = stored_tensors(d, SGD)
    init = {t.name: t.rms for t in tensors if t.kind is Kind.GRADIENT and t.regime is Regime.INIT}
    assert init == {"embed": Mono.of(width=Fraction(-1, 2)), "ln": Mono.of(width=Fraction(-1, 2)),
                    "W_r": Mono.of(width=Fraction(1, 2))}
    found = {f.reason.split(":")[0]: f for f in of_kind(lint(normed_graph(), SGD, precision=Precision(FP16, FP16)),
                                                        "range") if f.reason.startswith("one loss scale")}
    trained, at_init = found["one loss scale shared by checked groups (trained)"], found[
        "one loss scale shared by checked groups (init)"]
    assert set(found) == {"one loss scale shared by checked groups (trained)",
                          "one loss scale shared by checked groups (init)"}
    assert trained.params == ("ln",)
    assert trained.scaling == "their powers along width span -1 to 0: closed within a size ratio of 2^30.0"
    assert trained.fix == ("per-group loss scales (`precision.range.loss_scale(group=...)`) keep W_r, ln, ln_r, "
                           "unembed open; embed unchecked (entry law not derived)")
    assert at_init.params == ("W_r", "ln")
    assert at_init.scaling == "their powers along width span -1/2 to 1/2: closed within a size ratio of 2^30.0"
    assert at_init.fix == ("per-group loss scales (`precision.range.loss_scale(group=...)`) keep W_r, ln, ln_r, unembed "
                           "open; embed unchecked (entry law not derived); backward tensors not checked (init: no "
                           "reading)")
    (unread_,) = [f for f in of_kind(lint(normed_graph(), SGD, precision=Precision(FP16, FP16)), "precision unchecked")
                  if f.reason.startswith("loss scale (init)")]
    assert unread_.scaling == "not checked"
    scale = loss_scale(tensors, FP16, {t.key: 1.0 for t in tensors}, {}, {"width": 64}, 1e-3, 0.05, Regime.INIT, "ln")
    assert (scale.low, scale.high) == (None, None) and "no init reading" in scale.why


def test_an_exact_zero_init_gradient_is_not_read_as_the_trained_one():
    """Upstream of a zero-init output layer a gradient is exactly zero at step 1: its init row says so, so the init
    window holds no trained power for it."""
    g = Graph()
    hidden = g.dim("hidden", width=1)
    h = g.act(g.linear(g.input("x", g.dim("in"), encoding="dense"), hidden, "W_in"), "relu", name="h")
    g.loss(g.linear(h, g.dim("out"), "W_out", zero_init=True))
    tensors, _ = stored_tensors(derive_for(g, SGD), SGD)
    init = {t.name: t.rms for t in at_regime(tensors, Regime.INIT) if t.kind is Kind.GRADIENT}
    assert init["W_in"] == ZERO_INIT and init["W_out"] != ZERO_INIT


def test_loss_scale_blames_groups_not_rows():
    """One vote per group: B's three rows do not outvote A and C (one row each); a tie blames every group. Tensors of
    no parameter off the common power are blamed through the parameters upstream of them."""
    def rows(*spec):
        return tuple(Stored(name, kind, Regime.TRAINED, Mono.of(width=p), param) for name, kind, p, param in spec)
    upstream = {"h": ("C",)}.__getitem__
    tied = rows(("A", Kind.BACKWARD, -1, "A"), ("C", Kind.BACKWARD, -1, "C"), ("B", Kind.BACKWARD, 0, "B"),
                ("B", Kind.GRADIENT, 0, "B"), ("b", Kind.BACKWARD, 0, "B"))
    (finding,) = _loss_scale(tied, FP16, upstream)
    assert finding[1] == ("B",)          # A and C vote -1 (two groups), B votes 0 once
    unowned = rows(("A", Kind.BACKWARD, -1, "A"), ("A", Kind.GRADIENT, -1, "A"), ("B", Kind.GRADIENT, -1, "B"),
                   ("h", Kind.BACKWARD, 0, None))
    (finding,) = _loss_scale(unowned, FP16, upstream)
    assert finding[1] == ("C",)
    assert finding[4] == ("per-group loss scales (`precision.range.loss_scale(group=...)`) keep A, B open; the tensors "
                          "of no parameter need per-tensor scales")
    (finding,) = _loss_scale(rows(("A", Kind.GRADIENT, -1, "A"), ("B", Kind.GRADIENT, 0, "B")), FP16, upstream)
    assert finding[1] == ("A", "B")


def test_precision_checks_its_fields():
    assert Precision(BF16, FP16, rounding="stochastic").rounding is Rounding.STOCHASTIC
    with pytest.raises(ValueError):
        Precision(BF16, FP16, rounding="stochastc")
    with pytest.raises(TypeError, match="weights: .* lint checks per-tensor formats"):
        Precision(MXFP8_E4M3, FP16)
    with pytest.raises(TypeError, match="state"):
        Precision(BF16, FP16, state=MXFP8_E4M3)


def test_rounding_grows_where_both_pieces_grow():
    """SR variance over batch diffusion is bounded by min(small, large) monomials: it grows along an axis iff both
    powers are positive (else it is bounded or shrinks). For W_h1 (muP Adam, weak force): w ~ n^-1/2; one step's RMS
    du ~ lr n^-1 times the schedule's B D^-1; one step's lifetime diffusion s ~ n^-1 B^(1/2) D^(-1/2). Small piece
    w du / s^2 = n^-1/2 n^-1 B D^-1 / (n^-2 B D^-1) = n^(1/2); large piece w^2 / s^2 = n^-1 / (n^-2 B D^-1) = B^-1 D n:
    both grow along width only. Checked against `RoundingNoise.ratio` at sizes 2^40 and 2^60 times the base (base
    values: weight 1, step and diffusion 1e-3)."""
    _, d = _mlp_adam()
    schedule = parameter_schedules(d, ADAM, WEAK)["W_h1"]
    assert (schedule.update, schedule.step_diffusion) == (Mono.of(batch=1, tokens=-1),
                                                          Mono.of(batch=Fraction(1, 2), tokens=Fraction(-1, 2)))
    found = _mlp_findings(training=WEAK, precision=Precision(BF16, FP32, rounding=Rounding.STOCHASTIC))
    flagged = {(param, axis) for f in of_kind(found, "rounding") for param in f.params
               for axis in f.scaling.split("growing along ")[1].split(", ")}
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
    assert rounding.assumes == noise["W_h1"].assumes
    assert rounding.fix.startswith("fp32 master weights")


def test_rounding_open_axes_keep_width():
    """A fixed-memory optimizer under a skewed stationary response has no transfer rule along batch and tokens: SR is
    unchecked along those axes only, and the width growth (n^(1/2) and n: both positive) is still reported."""
    training = TrainingScale(stationary_response="skewed", skew_batch_regime="below_sqrt_duration",
                             innovations=None)
    found = lint(mlp(biases=False), Chain(Elementwise(memory_class="fixed")), training=training,
                 precision=Precision(BF16, BF16, rounding=Rounding.STOCHASTIC))
    (open_,) = [f for f in of_kind(found, "precision unchecked") if f.reason.startswith("rounding")]
    assert open_.params == ("W_h1", "W_in", "W_out") and open_.scaling == "not checked along batch, tokens"
    assert open_.fix == "resolve the undetermined exponent the reason names"
    (rounding,) = of_kind(found, "rounding")
    assert rounding.params == ("W_h1",) and rounding.scaling == "bound like min(n^(1/2), n), growing along width"


def dense_mlp(graph: Graph | None = None) -> Graph:
    g = graph or Graph()
    hidden = g.dim("hidden", width=1)
    h = g.act(g.linear(g.input("x", g.dim("in"), encoding="dense"), hidden, "W_in"), "relu", name="h")
    g.loss(g.linear(h, g.dim("out"), "W_out"))
    return g


def test_accumulation_of_growing_sums():
    """A dense-input MLP: weight gradients sum K ~ B independent terms (gain K^1/2: swamping may start from
    u^-2 = 2^16 terms in bf16, swamps it from (2/u)^2 = 2^18); the readout's forward sums K ~ n aligned terms of the
    trained input (gain K, an upper-bound reading: from u^-1 = 2^8, swamps it from 2^9); the input layer's forward sum
    has a fixed length and no finding."""
    found = of_kind(lint(dense_mlp(), ADAM, precision=Precision(FP32, FP32, BF16)), "accumulation")
    by_what = {f.reason.split(" sums")[0]: f for f in found}
    assert set(by_what) == {"weight gradient", "forward"}
    gradient, forward = by_what["weight gradient"], by_what["forward"]
    assert gradient.params == ("W_in", "W_out") and gradient.scaling == "K like B"
    assert gradient.reason.endswith("from K = 2^16, swamps it from 2^18")
    assert gradient.assumes == (BOUNDED_PARTIAL_SUMS, MEAN_INDEPENDENT_ROUNDING, SWAMPING_AT_RMS_VALUES)
    assert forward.params == ("W_out",) and forward.scaling == "K like n"
    assert forward.reason.endswith("from K = 2^8, swamps it from 2^9")
    assert forward.assumes == (TRAINED_GAIN_READING, BOUNDED_PARTIAL_SUMS, MEAN_INDEPENDENT_ROUNDING,
                               SWAMPING_AT_RMS_VALUES)
    assert forward.fix.startswith("an fp32 accumulator;")
    assert not of_kind(lint(dense_mlp(), ADAM, precision=Precision(FP32, FP32)), "accumulation")


def test_swamping_without_a_power_of_the_length():
    """Hard uses growing like seq beyond P_eff = 1: the weight gradient sums K = B seq terms independent only over the
    batch (gain B^(1/2) seq, `weight_gradient`), not a power of K, so no single swamping onset."""
    found = of_kind(lint(dense_mlp(Graph(uses=Mono.of(seq=1))), ADAM, precision=Precision(FP32, FP32, BF16)),
                    "accumulation")
    (gradient,) = [f for f in found if f.reason.startswith("weight gradient")]
    assert gradient.scaling == "K like B seq"
    assert gradient.reason.endswith("swamping: gain B^(1/2) seq is not a power of K = B seq")


def test_fp32_fixes_do_not_suggest_fp32():
    """Everything in fp32: stagnation keeps only the fixes whose sure-stall bound is below u/2 (Kahan, u^2/4) and SR;
    accumulation suggests pairwise summation, SR a format with more significand bits."""
    found = lint(dense_mlp(), ADAM, precision=Precision(FP32, FP32, FP32))
    assert all("fp32 master" not in f.fix and "fp32 accumulator" not in f.fix for f in found)
    assert {f.fix.split(";")[0] for f in of_kind(found, "accumulation")} == {
        "pairwise (tree) summation: a term meets about log2 K roundings, not up to K (`docs/papers/higham_mary.md`)"}
    (stall,) = of_kind(_mlp_findings(Precision(FP32, FP32)), "stagnation")
    assert stall.fix.startswith("Kahan-compensated update; stochastic rounding;")
    found = _mlp_findings(training=WEAK, precision=Precision(FP32, FP32, rounding=Rounding.STOCHASTIC))
    (rounding,) = of_kind(found, "rounding")
    assert rounding.fix.startswith("a format with more significand bits (the bound scales with u);")


def test_fp8_precision():
    """e4m3 everywhere (t = 4, W = 15 binades): the hidden step stalls below u|w|/2 with u = 2^-4; the readout's
    aligned forward sum (gain K) may swamp from K = 2^4, swamps it from 2^5; running moments have no range law."""
    found = lint(dense_mlp(), ADAM, precision=Precision(E4M3, E4M3, E4M3))
    (forward,) = [f for f in of_kind(found, "accumulation") if f.reason.startswith("forward")]
    assert "e4m3 accumulator (u = 2^-4)" in forward.reason and "from K = 2^4, swamps it from 2^5" in forward.reason
    checked = _mlp_findings(Precision(E4M3, E4M3))
    assert not [f for f in of_kind(checked, "range") if f.reason.startswith("stored second moment")]
    (moment,) = [f for f in of_kind(checked, "precision unchecked")
                 if f.reason.startswith("range (second moment") and f.params == ("W_h1",)]
    assert "temporal-second-moment-law" in moment.reason and moment.scaling == "not checked"
    (stall,) = of_kind(_mlp_findings(Precision(E4M3, E4M3)), "stagnation")
    assert "e4m3 (u = 2^-4)" in stall.reason


@pytest.mark.parametrize("memory_class", ["fixed", "slow", "hybrid"])
def test_lint_refuses_temporal_second_moment_windows(memory_class):
    optimizer = Chain(Elementwise(memory_class=memory_class))
    graph = dense_mlp()
    found = lint(graph, optimizer, precision=Precision(FP16, FP16))    # refused before any format is read
    assert not [f for f in of_kind(found, "range") if f.reason.startswith("stored second moment")]
    refused = [f for f in of_kind(found, "precision unchecked") if f.reason.startswith("range (second moment")]
    assert {param for f in refused for param in f.params} == set(graph.params)
    assert all("temporal-second-moment-law" in f.reason and f.scaling == "not checked" for f in refused)


def batch_norm_graph(uses: Mono = Mono.of(seq=1)) -> Graph:
    """A LayerNorm-kind norm whose statistics run over the batch and the positions (BatchNorm); every op is used at
    each of the seq positions (``uses``)."""
    g = Graph(seq=Mono.of(seq=1), uses=uses)
    h = g.linear(g.input("x", g.dim("in"), encoding="dense"), g.dim("hidden", width=1), "W_in")
    over = Reduction.of(g, (Count(Mono.of(batch=1), "batch"), Count(g.counts.seq)), "nrm", ((0, 1), 3))
    g.loss(g.linear(g.norm(h, "nrm", kind="layer", over=over), g.dim("out"), "W_out"), CROSS_ENTROPY)
    return g


def test_batch_statistics_sums():
    """BatchNorm sums its statistics over K = B seq entries (one per example and position): the mean (a shared
    per-feature mean: aligned, K, `SHARED_BATCH_MEAN`, an upper bound), the mean square (nonnegative: K), and backward
    the mean and radial gradients (at the training gradient scale: aligned, K, an upper-bound reading). The
    per-feature gain multiplies all B seq entries, so its weight gradient sums K = B seq terms, independent over the
    batch only (P_eff = 1): gain B^(1/2) seq, a trained reading."""
    g = batch_norm_graph()
    d = derive_for(g, ADAM)
    (op,) = [op for op in g.ops if op.output.name == "nrm"]
    k = Mono.of(batch=1, seq=1)
    errors = op_errors(d, op, BF16, "nearest")
    sums = {e.sum.what: (e.sum.length, e.sum.gain, e.sum.assumes) for e in errors}
    trained = (k, k, (TRAINED_GAIN_READING,))
    assert sums == {"mean": (k, k, (SHARED_BATCH_MEAN,)), "mean square": (k, k, ()),
                    "mean gradient": trained, "radial gradient": trained,
                    "weight gradient": (k, Mono.of(batch=Fraction(1, 2), seq=1), (TRAINED_GAIN_READING,))}
    found = [f for f in of_kind(lint(g, ADAM, precision=Precision(FP32, FP32, BF16)), "accumulation")
             if f.params == ("nrm",)]
    assert {f.reason.split(" sums")[0]: f.scaling for f in found} == dict.fromkeys(
        ("mean", "mean square", "mean gradient", "radial gradient"), "K like B seq")
    (mean,) = [f for f in found if f.reason.startswith("mean sums")]
    assert mean.assumes == (SHARED_BATCH_MEAN, BOUNDED_PARTIAL_SUMS, MEAN_INDEPENDENT_ROUNDING,
                            SWAMPING_AT_RMS_VALUES)
    assert mean.reason.endswith("from K = 2^8, swamps it from 2^9")
    (square,) = [f for f in found if f.reason.startswith("mean square sums")]
    assert square.reason.endswith("from K = 2^8, swamps it from 2^9")


def test_batch_statistics_need_declared_uses():
    """A gain used once per example while its statistic spans every position: the declared uses undercount it."""
    g = batch_norm_graph(uses=Mono())
    d = derive_for(g, ADAM)
    (op,) = [op for op in g.ops if op.output.name == "nrm"]
    with pytest.raises(ValueError, match="nrm: the weight gradient sums B hard terms, fewer than the B seq batch / position slots"):
        op_errors(d, op, BF16, "nearest")


def test_gpt_sums_are_all_declared():
    """Every sum of the model zoo's GPT is declared, its lookups' row gradients too: no accumulation is unchecked; the
    token table's (K like B: B x uses / vocab, both fixed) rests on `FIXED_ID_LAW`, the position table's (one position
    per sequence) on nothing."""
    found = lint(gpt(), ADAM, sizes={"ctx": 9, "d_model": 16}, precision=Precision(BF16, BF16, BF16))
    assert not [f for f in of_kind(found, "precision unchecked") if f.reason.startswith("accumulation:")]
    rows = {f.params: f for f in of_kind(found, "accumulation") if f.reason.startswith("row gradient")}
    assert set(rows) == {("wte",), ("wpe",)} and {f.scaling for f in rows.values()} == {"K like B"}
    assert FIXED_ID_LAW in rows[("wte",)].assumes and FIXED_ID_LAW not in rows[("wpe",)].assumes


def test_analyses_that_cannot_run_are_unchecked():
    """Undeclared sums (mHC's Sinkhorn backward) and a missing training scale (batch and tokens, and SR at all, in one
    note): each an unchecked finding naming the analysis and why. Exponents open along batch / tokens leave width
    checked."""
    found = lint(multi_stream(), ADAM, precision=Precision(BF16, BF16, BF16, Rounding.STOCHASTIC))
    unchecked = sorted((f.reason, f.params) for f in of_kind(found, "precision unchecked")
                       if f.reason.startswith(("accumulation:", "range: no training scale")))
    undeclared = "accumulation: sinkhorn: accumulation of its backward normalisation sums"
    # named by the nearest scaling parameter, as every lint finding (`findings.nearest_params`: past the bias S_res)
    assert [params for reason, params in unchecked[:3] if reason.startswith(undeclared)] == [("W_res0",), ("W_res1",),
                                                                                              ("W_res2",)]
    assert unchecked[3][0] == ("range: no training scale, so batch and tokens are not checked; rounding: weighed "
                               "against the batch noise, so not checked at all")
    # the other ops' sums are still checked: the MLP matrices' forward sums over the width
    (forward,) = [f for f in of_kind(found, "accumulation") if f.reason.startswith("forward") and "W_up0" in f.params]
    assert forward.scaling == "K like n"
    training = TrainingScale(stationary_response="skewed", skew_batch_regime="below_sqrt_duration",
                             innovations=None)
    found = lint(mlp(biases=False), Chain(Elementwise(memory_class="fixed")), training=training,
                 precision=Precision(BF16, BF16))
    (stall,) = [f for f in of_kind(found, "precision unchecked") if f.reason.startswith("stagnation")]
    assert stall.params == ("W_h1", "W_in", "W_out") and stall.scaling == "not checked along batch, tokens"
    assert stall.reason == "stagnation: batch, tokens: skewed response below sqrt(duration) has no scalar transfer rule"
    assert [f.params for f in of_kind(found, "stagnation")] == [("W_h1",)]     # width is still checked


@copied
def _moe_derivation():
    return derive_for(moe_block(), ADAM)


def test_piecewise_moe_scales_read_each_axis():
    """An MoE block (Adam): W_gate's backward is experts^(-1/2) min(granularity^(-1/2) n^(-1/2), n^-1); along one axis
    alone a min takes its smallest power: experts -1/2, granularity min(-1/2, 0) = -1/2, width min(-1/2, -1) = -1, so
    it drifts toward underflow along all three (fp16 W = 30: 2^60, 2^60, 2^30); granularity and width together give
    min(-1, -1) = -1, not -3/2 (2^30). W_down's step / weight ratio min(1, granularity^(1/2) n^(-1/2)) shrinks along
    width (-1/2) but not granularity (min(0, 1/2) = 0) nor both together (min(0, 0)): it stalls along width only, and
    no piecewise row is left unchecked."""
    derivation = _moe_derivation()
    found = lint(derivation.source, ADAM, derivation=derivation, precision=Precision(BF16, FP16))
    (gate,) = [f for f in of_kind(found, "range") if f.reason.startswith("stored backward") and "W_gate" in f.params]
    assert gate.scaling == ("entries like min(experts^(-1/2) granularity^(-1/2) n^(-1/2), experts^(-1/2) n^-1): toward "
                            "underflow along experts, granularity, width; along granularity and width together (power "
                            "-1); out of any fixed scale within a size ratio of 2^60.0 along experts, 2^60.0 along "
                            "granularity, 2^30.0 along width, 2^30.0 along granularity and width together (piecewise: "
                            "with unequal piece constants these powers hold only past the kink)")
    (down,) = [f for f in of_kind(found, "stagnation") if f.params == ("W_down",)]
    assert down.scaling == "step / weight RMS like min(1, granularity^(1/2) n^(-1/2)), shrinking along width"
    assert down.fix.endswith("; no sizes: a crossing size needs one power law, and the scale is piecewise")
    assert not [f for f in of_kind(found, "precision unchecked") if "piecewise" in f.reason]


def test_piecewise_rounding_reads_each_axis():
    """The MoE block under Adam with stochastic rounding and a training scale: W_down's piecewise weight and step (its lr
    carrying the batch / duration factor (B / D)^1/2, read at the experts' exposure) give a piecewise bound
    min(max(1, granularity^(-1/2) n^(1/2)), max(B^-1 granularity^-1 D n, B^-1 D)), read per axis: width min(1/2, 1) > 0
    grows, granularity min(max(0, -1/2), max(0, -1)) = 0, tokens min(0, 1) = 0 and batch min(0, -1) < 0 do not. It
    is a rounding finding with no crossing size, not an unchecked piecewise row."""
    derivation = _moe_derivation()
    found = lint(derivation.source, ADAM, derivation=derivation, training=WEAK,
                 precision=Precision(BF16, FP16, rounding=Rounding.STOCHASTIC))
    (down,) = [f for f in of_kind(found, "rounding") if f.params == ("W_down",)]
    assert down.scaling == ("bound like min(max(1, granularity^(-1/2) n^(1/2)), max(B^-1 granularity^-1 D n, B^-1 D)), "
                            "growing along width")
    assert down.fix == ("fp32 master weights or a format with more significand bits; no sizes: a crossing size needs "
                        "one power law, and the scale is piecewise")
    assert not [f for f in of_kind(found, "precision unchecked") if "piecewise" in f.reason]
