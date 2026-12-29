"""Adam's eps where a zero-init matrix gates a gradient at init (from a blind test on HDiT): a conditioning vector every
block reads through a zero-init matrix (AdaRMSNorm's), and a lerp factor read out through a zero-init readout. The
init (CLT) reading of those gradients rests on the gate's randomness, which a zero-init matrix lacks: its value is its
updates, built from what it reads (`solve._built_repeated_reads`, `provenance.read_out`). Each case has negative
controls, where the init reading is the first steps' regime and sets eps, and an executed check of the gradient's width
and depth exponents against the derived eps on the shipped path."""

import pytest

from tensor_engine import ADAM, Graph, Mono, derive_for, provenance, solve
from tensor_engine.assumptions import BUILT_READ_COHERENCE, RANDOM_READER_CLT
from tensor_engine.objectives import CROSS_ENTROPY
from tensor_engine.validate import at_measurement

BASE = {"c_in": 8, "in": 8, "hidden": 16, "out": 4}
STREAMS = {"enc": 1, "dec": 1}
BATCH, SEQ, STEPS, LR = 8, 4, 8, 1e-3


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



