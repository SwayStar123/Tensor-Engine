"""Adam's eps where a zero-init matrix gates a gradient at init (blind test P155, HDiT): a conditioning vector every
block reads through a zero-init matrix (AdaRMSNorm's), and a lerp factor read out through a zero-init readout. The
init (CLT) reading of those gradients rests on the gate's randomness, which a zero-init matrix lacks: its value is its
updates, built from what it reads (`solve._built_repeated_reads`, `provenance.read_out`). Each case has negative
controls, where the init reading is the first steps' regime and sets eps, and an executed check of the gradient's width
and depth exponents against the derived eps on the shipped path."""
import math

import numpy as np
import pytest
import torch

from experiments.eps_onset_check import group_states
from tensor_engine import ADAM, Graph, Mono, derive_for, parameterize, provenance, solve
from tensor_engine.assumptions import BUILT_READ_COHERENCE, RANDOM_READER_CLT
from tensor_engine.objectives import CROSS_ENTROPY
from tensor_engine.torch_model import GraphModel, Shape, param_groups
from tensor_engine.torch_optim import DEFAULT_BETAS, EngineOptimizer
from tensor_engine.validate import BASE_EPS, _inputs, _ratios, at_measurement, mean_loss
from tests.conftest import torch_threads
from tests.slope_null import SETS, Mean

BASE = {"c_in": 8, "in": 8, "hidden": 16, "out": 4}
STREAMS = {"enc": 1, "dec": 1}
BATCH, SEQ, STEPS, LR = 8, 4, 8, 1e-3
# per axis checked: the base width, the ratios it is executed at and the seeds (fac's width sum leaves its finite-width
# mix of the two readings from n ~ 100; the depth sum is clean from width 32)
RUNS = {"depth": (32, (1, 2, 4, 8, 16), 32), "width": (128, (1, 2, 4, 8), 32)}
# calibrated over three disjoint seed sets: zero gates' slopes within 0.06 of the derived eps; random gates' at
# -0.29..-0.35 (W_c) and -0.39..-0.53 (fac), tied W_mod's -0.37..-0.39, zero exits behind a random W_mod -0.47..-0.48
TOL = 0.15
# the classes: a fixed linear teacher of x, so the loss gradient keeps its direction across steps
TEACHER = torch.randn(BASE["in"], BASE["out"], generator=torch.Generator().manual_seed(0))


def conditioned(zero: bool, silu: bool = False, tied: tuple[str, ...] = (), zero_exits: bool = False,
                gain: str | None = None) -> Graph:
    """HDiT's skeleton: an encoder and a decoder stream whose blocks read a conditioning vector c through AdaRMSNorm
    (rms(h) (1 + W_mod c)), joined by a learned lerp between the encoder's output and a projection of its relu, then a
    normalised readout. ``zero``: W_mod and the readout W_out zero at init (HDiT's), else random (the negative
    control); ``silu``: W_mod reads silu(c) (DiT's adaLN-zero); ``tied``: these block parameters depth-tied;
    ``zero_exits``: the blocks' W_down zero at init; ``gain``: W_mod reads c through a gain alpha, "scalar" or per "feature"."""
    g = Graph()
    n, out = g.dim("hidden", width=1), g.dim("out")
    c = g.norm(g.linear(g.input("c", g.dim("c_in"), encoding="dense"), n, "W_c"), "c_norm")

    def stream(h, name):
        h = g.stream(h, name, depth=Mono.of(depth=1))
        read = g.act(c, "silu", f"{name}.silu") if silu else c
        if gain is not None:
            read = g.gain(read, f"{name}.alpha", () if gain == "scalar" else (n,))
        scale = g.offset(g.linear(read, n, f"{name}.W_mod", zero_init=zero), f"{name}.one_plus", 1.0)
        a = g.mul(g.norm(h, f"{name}.rms", gain=False), scale, f"{name}.ada")
        branch = g.linear(g.act(g.linear(a, n, f"{name}.W_up"), "relu", f"{name}.u"), n, f"{name}.W_down",
                          zero_init=zero_exits)
        return g.residual(h, branch, f"{name}.res")

    enc = stream(g.linear(g.input("x", g.dim("in"), encoding="dense"), n, "W_in"), "enc")
    dec = stream(g.lerp(enc, g.linear(g.act(enc, "relu", "r"), n, "W_mix"), "skip", "fac"), "dec")
    g.loss(g.linear(g.norm(dec, "out_norm"), out, "W_out", zero_init=zero), CROSS_ENTROPY)
    g.tie_depth(*(f"{stream}.{name}" for stream in ("enc", "dec") for name in tied))
    return g


def derived(graph: Graph, base=BASE, init=None):
    return derive_for(at_measurement(graph, base, STREAMS, batch=BATCH, seq=SEQ), ADAM, init=init)


GATES = ("enc.W_mod", "dec.W_mod", "W_out")
ZERO_GATED = {"linear": lambda: derived(conditioned(True)),
              "silu": lambda: derived(conditioned(True, silu=True)),
              "override": lambda: derived(conditioned(False), init=dict.fromkeys(GATES, "zero")),   # zero at derive
              "tied_up": lambda: derived(conditioned(True, tied=("W_up",)))}
# negative controls, with the parameters whose init reading is the CLT one
CLT_GATED = {"random": (lambda: derived(conditioned(False)), ("W_c", "c_norm", "fac")),
             "tied": (lambda: derived(conditioned(True, tied=("W_mod",))), ("W_c", "c_norm")),
             "zero_exits": (lambda: derived(conditioned(False, zero_exits=True)), ("W_c", "c_norm"))}


@pytest.mark.parametrize("case", ZERO_GATED)
def test_zero_gated_eps_tracks_the_trained_gradient(case):
    """Gated by zero-init matrices (directly, through DiT's SiLU, zeroed at derive time, or beside a depth-tied W_up),
    the conditioning network's and fac's init readings are their trained gradients and eps sits there. The depth
    sums' coherence is stated, and fac's copies' mean is read at init too (not training-built)."""
    d = ZERO_GATED[case]()
    at_init = solve._at_other_scale(d)      # the init-scale reading eps reads
    for name in ("W_c", "c_norm", "fac"):
        r = d.params[name]
        assert r.eps_gradient == r.grad == at_init.params[name].grad, name
    assert BUILT_READ_COHERENCE in d.stated and RANDOM_READER_CLT not in d.stated
    assert not dict(d.assumptions.broadcast_means)["skip"].training_only


@pytest.mark.parametrize("case", CLT_GATED)
def test_clt_gated_eps_keeps_the_init_reading(case):
    """Negative controls. Random W_mod and readout: the conditioning's depth sum is a CLT sum at init and fac's width
    sum too (Stein's mean zero through the random readout). A depth-tied zero W_mod is built from every block's
    gradients at once, and zero exits behind a random W_mod gate it through a random matrix: the blocks' terms stay a
    CLT sum. Eps sits at the init reading, below the trained one."""
    build, names = CLT_GATED[case]
    d = build()
    at_init = solve._at_other_scale(d)      # the init-scale reading eps reads
    for name in names:
        r = d.params[name]
        assert r.eps_gradient == at_init.params[name].grad != r.grad and r.eps_gradient.le(r.grad), name
    assert (RANDOM_READER_CLT in d.stated) == (case == "zero_exits")


@pytest.mark.parametrize("gain, built", [("feature", True), ("scalar", False)])
def test_a_gate_is_built_only_along_every_growing_dim(gain, built):
    """A zero gain gating c (zeroed at derive time: gains have no zero init) builds each block's term entrywise,
    coherent over depth, when it varies along c's features; a scalar one moves each block's random backward by one
    sign, a CLT sum."""
    graph = conditioned(False, gain=gain)
    reads = {(id(op), 0) for op in graph.ops if op.kind == "gain"}
    with provenance.memoized({"enc.alpha": "zero", "dec.alpha": "zero"}):
        found = solve._built_repeated_reads(graph)
    assert len(reads) == 2 and (reads <= found if built else not reads & found), (reads, found)


def slopes(graph: Graph, name: str, axis: str) -> tuple[float, Mean]:
    """The log-log slopes along ``axis`` (`RUNS`) of ``name``'s executed eps and, after `STEPS` steps, of the quantity
    Adam adds it to (the RMS of sqrt(v_hat) over entries, averaged over the seeds of each of `SETS` disjoint seed sets;
    the `Mean` of the sets' slopes), on the shipped path."""
    hidden, ratios, seeds = RUNS[axis]
    per_set = seeds // SETS
    base = BASE | {"hidden": hidden}
    d = derived(graph, base)
    rules = parameterize(d, ADAM)
    eps, q = [], []
    for ratio in ratios:
        shape, v = Shape(base, _ratios(axis, ratio), STREAMS), np.zeros(SETS)
        for seed in range(seeds):
            torch.manual_seed(seed)
            model = GraphModel(d.graph, d, rules, shape)
            opt = EngineOptimizer(param_groups(model, LR, BASE_EPS / SEQ, optimizer=ADAM, base_betas=DEFAULT_BETAS))
            (group,) = [g for g in opt.param_groups if g["name"].rsplit("__", 1)[0] == name]
            for _ in range(STEPS):
                inputs = _inputs(d.graph, shape, BATCH, SEQ)
                opt.zero_grad()
                mean_loss(d.graph, model(None, inputs=inputs)[0], (inputs["x"] @ TEACHER).argmax(-1), BATCH).backward()
                opt.step()
            states, _ = group_states(opt, group)
            second = torch.cat([(s["v"] / (1 - s["v_beta_product"])).flatten() for s in states]).mean().item()
            v[seed // per_set] += second / per_set
        eps.append(math.log(group["eps"]))
        q.append(0.5 * np.log(v))
    x = np.log(ratios)
    return np.polyfit(x, eps, 1)[0], Mean.of([np.polyfit(x, curve, 1)[0] for curve in np.array(q).T])


# since #469's derived bands: fac's width slope (se 0.155 over `SETS` sets) leaves a 0.686 band, above TOL (~60 sets)
UNDERPOWERED = pytest.mark.xfail(strict=True, raises=AssertionError, reason="fac along width is underpowered at SETS "
                                 "seed sets under #469's derived band (todo)")


@pytest.mark.slow
@pytest.mark.parametrize("name, axis", [("W_c", "depth"), pytest.param("fac", "width", marks=UNDERPOWERED)])
def test_executed_gradient_exponents_match_the_derived_eps(name, axis):
    """Over the first `STEPS` steps (v_hat pools them), the executed gradient's exponent along the axis the gates' init
    reading differs on is the derived eps's with zero-init gates. With random gates it falls clearly below that (the
    detector fires), within TOL of or above the CLT eps derived for them."""
    with torch_threads(1):
        eps, measured = slopes(conditioned(True), name, axis)
        random_eps, random_measured = slopes(conditioned(False), name, axis)
    assert measured.conforms(eps), (eps, measured)
    assert random_eps - TOL < random_measured.value < eps - TOL, (random_eps, random_measured)


@pytest.mark.slow
@pytest.mark.parametrize("case", ["tied", "zero_exits"])
def test_executed_clt_controls_fall_with_depth(case):
    """The executed conditioning gradient of the CLT controls falls with depth clearly below the zero gates' derived
    reading, within TOL of or above the CLT eps derived for them."""
    graph = conditioned(True, tied=("W_mod",)) if case == "tied" else conditioned(False, zero_exits=True)
    flat = derived(conditioned(True)).params["W_c"].eps_gradient.get("depth")     # the zero gates' reading
    with torch_threads(1):
        eps, measured = slopes(graph, "W_c", "depth")
    assert eps - TOL < measured.value < flat - TOL, (eps, measured, flat)
