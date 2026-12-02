"""A normalised residual's write uncorrelated with its stream at init (`residual.UNCORRELATED_WRITES_AT_INIT`): derived
where the write is centred over every dim its stream is renormalised over (`centred_write`), else stated and checked
(`validate.uncorrelated_writes`), executed through `ShippedModel`. A write cancelling the stream (b = -x + u, break-it #427) moves the renormalised output off its derived
exponent; its premise is stated and refuted."""
import pytest
import torch

from tensor_engine import ADAM, Graph, derive_for, validate
from tensor_engine.assumptions import Decision
from tensor_engine.exponents import Mono
from tensor_engine.model_zoo import models as M
from tensor_engine.objectives import CROSS_ENTROPY
from tensor_engine.primitives.residual import UNCORRELATED_WRITES, UNCORRELATED_WRITES_AT_INIT
from tensor_engine.validate import ERROR_RATE, SMALL_SIZES, ShippedModel, uncorrelated_writes
from tests import bands
from tests.slope_checks import slope_check
from tests.test_gradient_checks import Edited

BASE, DEPTH = {"vocab": 16, "d": 64}, {"s": 2}
RATIOS, SEEDS = (1, 2, 4), 3


def _minus_stream(g, h, d, u_base=1.0):
    """b = -h + u, u a fresh write shrinking as width^-1/2 from ``u_base`` at the base build."""
    u = g.scale(g.norm(g.linear(h, d, "W"), "nb", gain=False), Mono.of(width=-0.5), "u", base_factor=u_base)
    return g.add(g.scale(h, Mono(), "minus", base_factor=-1.0), u, "b")


def _shared_draw(g, h, d):
    """The stream's start drawn again: its embedding read through a shared table."""
    return g.norm(g.linear(g.tensors["tokens"], d, "again", shared="embed"), "nb", gain=False)


WRITES = {
    "fresh": lambda g, h, d: g.norm(g.linear(h, d, "W"), "nb", gain=False),
    "detached": lambda g, h, d: g.norm(g.linear(g.stop_gradient(h, "held"), d, "W"), "nb", gain=False),
    "gained": lambda g, h, d: g.norm(g.linear(h, d, "W"), "nb"),
    "minus_stream": _minus_stream,
    "aligned": lambda g, h, d: g.norm(h, "nb"),
    "shared_draw": _shared_draw,
}


def graph(write: str, tie: bool = False, freeze: bool = False, u_base: float = 1.0) -> Graph:
    """tokens -> embed -> norm -> stream of normalised residuals writing ``WRITES[write]`` -> head; ``tie``: W shared
    by every layer, ``freeze``: W pretrained."""
    g = Graph()
    vocab, d = g.dim("vocab", base_size=16), g.dim("d", width=1)
    h = g.stream(g.norm(g.linear(g.input("tokens", vocab), d, "embed"), "n0", gain=False), "s", depth=Mono.of(depth=1))
    b = _minus_stream(g, h, d, u_base) if write == "minus_stream" else WRITES[write](g, h, d)
    g.loss(g.linear(g.residual(h, b, "res", normalized="step"), vocab, "head"), CROSS_ENTROPY)
    if tie:
        g.tie_depth("W")
    if freeze:
        g.freeze("W", pretrained=True)
    return g


def _minus_identity(model):
    """Every copy of W set to -I: the write -h / rms(h), cancelling the stream at c = 1/2."""
    for key, p in model.params.items():
        if validate._layer_name(key) == "W":
            p.copy_(-torch.eye(p.shape[-1], dtype=p.dtype))


def shipped(write: str, edit=lambda model: None, base=BASE, **kwargs) -> ShippedModel:
    return Edited(derive_for(graph(write, **kwargs), ADAM), ADAM, base, DEPTH, edit=edit)


def small_block(gain: bool = False, whole_row: bool = False) -> Graph:
    """A write through one fixed-size hd x hd draw shared by every `heads` position (``whole_row``: a draw over every
    stream dim instead), the stream of dims (heads, hd) with `heads` the width."""
    g = Graph()
    vocab, heads, hd = g.dim("vocab"), g.dim("heads", width=1), g.dim("hd")
    h = g.stream(g.norm(g.linear(g.input("tokens", vocab), (heads, hd), "embed"), "n0", gain=False), "s",
                 depth=Mono.of(depth=1))
    write = g.linear(h, (heads, hd), "W") if whole_row else g.linear(h, hd, "W", over=(hd,))
    g.loss(g.linear(g.residual(h, g.norm(write, "nb", gain=gain), "res", normalized="step"), vocab, "head"),
           CROSS_ENTROPY)
    return g


def small_shipped(hd: int, heads: int = 64, **kwargs) -> ShippedModel:
    return ShippedModel(derive_for(small_block(**kwargs), ADAM), ADAM, {"vocab": 16, "heads": heads, "hd": hd}, DEPTH)


def _premise(d) -> tuple[bool, list[Decision]]:
    """(whether the init premise is stated, the outcomes deciding it)."""
    return (UNCORRELATED_WRITES_AT_INIT in d.stated,
            [o.outcome for o in d.decided if o.name == UNCORRELATED_WRITES_AT_INIT.name])


def _forward_check(g):
    """The residual output's measured width slope against its derived one."""
    d = derive_for(g, ADAM)
    _, _, data, _ = validate.measure(g, ADAM, "width", RATIOS, BASE, DEPTH, seeds=SEEDS, derivation=d,
                                     gradient_scale="init")
    engine = validate.engine_slope(d.forward["res"], "width", RATIOS)
    return slope_check("forward", "res", engine, RATIOS, [data[r]["forward", "res"] for r in RATIOS], varying=False)


@pytest.mark.parametrize("write, fires", [("minus_stream", True), ("fresh", False)])
def test_a_cancelling_write_moves_the_renormalised_output_off_its_derived_exponent(write, fires):
    """At c = 1/2 the cancelling row h = u / 2 sits below the renormalisation's eps (u ~ 1e-6 width^-1/2), so the output
    follows u (measured -0.45 on master) where the rule reads unit RMS; the same u written alone does not cancel."""
    check = _forward_check(graph(write, u_base=1e-6))
    assert bool(validate.fired([check], SMALL_SIZES)) is fires


@pytest.mark.parametrize("write", ["fresh", "detached"])
def test_a_fresh_write_derives_its_premise(write):
    d = derive_for(graph(write), ADAM)
    assert _premise(d) == (False, [Decision.DERIVED])
    reading = uncorrelated_writes(ShippedModel(d, ADAM, BASE, DEPTH))
    assert not reading.margins and not reading.unmeasured      # nothing left to check
    assert UNCORRELATED_WRITES in d.stated                     # its trained writes stay stated


def test_the_zoo_ngpt_derives_its_premise_at_every_residual():
    d = derive_for(M.deep_transformer(stream="normalized"), ADAM)
    assert _premise(d) == (False, [Decision.DERIVED])
    reason = next(o.reason for o in d.decided if o.name == UNCORRELATED_WRITES_AT_INIT.name)
    assert reason.startswith("res_attn: ") and "; res_mlp: " in reason


def test_a_write_through_a_gain_is_stated_and_its_check_confirms():
    """A gain (a constant parameter) ends the lineage `centred_write` follows: stated, and the uncorrelated write
    confirms."""
    model = shipped("gained")
    assert _premise(model.derivation) == (True, [])
    assert uncorrelated_writes(model).confirmed


@pytest.mark.parametrize("write, kwargs, edit", [
    ("aligned", {}, None),                                  # a parameter-free path: b = norm(h)
    ("minus_stream", {}, None),                             # a parameter-free path: b = -h + u
    ("shared_draw", {}, None),                              # the write's draw is the stream's
    ("fresh", {"freeze": True}, _minus_identity),           # a pretrained write: W = -I
    ("fresh", {"tie": True}, None),                         # W shared by every layer: the stream holds its writes
], ids=["aligned", "minus_stream", "shared_draw", "pretrained", "depth_tied"])
def test_just_outside_the_guard_the_premise_is_stated_and_refuted(write, kwargs, edit):
    """Stated with its remainder (other sizes, training), and refuted where it fails."""
    model = shipped(write, edit or (lambda model: None), **kwargs)
    assert _premise(model.derivation) == (True, []) and UNCORRELATED_WRITES in model.derivation.stated
    reading = uncorrelated_writes(model)
    assert reading.refuted == ("res",) and "res" in reading.failures


def test_a_draw_covering_the_whole_row_derives_and_a_fixed_size_one_is_stated_and_refuted():
    """One hd x hd draw shared by every head is centred in expectation, but x . b does not self-average over its
    heads (cos = +-1 at hd = 1, 0.2 at hd = 4 at every width): stated, and refuted executed. A draw over every dim
    the renormalisation sums over derives."""
    assert _premise(derive_for(small_block(whole_row=True), ADAM)) == (False, [Decision.DERIVED])
    fixed = small_shipped(1)
    assert _premise(fixed.derivation) == (True, []) and UNCORRELATED_WRITES in fixed.derivation.stated
    assert uncorrelated_writes(fixed).refuted == ("res",)


def test_a_stated_fixed_size_draw_is_refuted():
    """Through a gain (lineage ended), the same shared draw: its realised cross term is +-1 times |x| |b| per seed,
    not within the noise of independent units, which the premise asserts: a true refutation."""
    model = small_shipped(1, gain=True)
    assert _premise(model.derivation) == (True, [])
    assert uncorrelated_writes(model).refuted == ("res",)


@pytest.mark.parametrize("width, seeds", [(2, 3), (8, 1)])
def test_a_sample_that_cannot_reject_is_unmeasured(width, seeds):
    """n units give p >= 2 exp(-n / 2): above the level, even a write cancelling the stream (the plant's) would
    read as confirmed."""
    reading = uncorrelated_writes(shipped("minus_stream", base={**BASE, "d": width}), seeds=seeds)
    assert reading.unmeasured["res"].startswith("the sample cannot reject") and not reading.margins


def test_the_check_holds_its_level_on_uncorrelated_writes():
    """Calibration at the operating point: on the gained write (stated, odd in its draw's rows) the refutations over
    independent runs stay within the binomial band of `ERROR_RATE`."""
    model, runs = shipped("gained"), 40
    refuted = sum(bool(uncorrelated_writes(model, first_seed=SEEDS * k).refuted) for k in range(runs))
    assert refuted / runs <= ERROR_RATE + bands.proportion(runs, ERROR_RATE)
