"""`solve.evaluate`'s stream loop: a slowly converging stream is reported as unconverged, not as divergent."""
from tensor_engine import Assumptions, Graph, Mono, Propagation
from tensor_engine import solve
from tensor_engine.rules import ParamScales

n = Mono.of
WHOLE_CHANGE_BUILT = Assumptions(propagation=Propagation())


def slow_stream() -> tuple[Graph, dict]:
    """A stream at scale n^-1/4 (embedding init) whose embedding moves it by n^-5 per step, and one block
    norm -> W_in (n -> fixed fan-out) -> W_out (fixed fan-in -> n) -> residual. The norm passes the stream's relative
    change (S + 1/4, saturating at 0), W_in's random part acts on it with the operator-norm gain n (fan_in > fan_out: the whole change
    built through W_in^T, `Propagation()`; the derived share of this hand-written parameterization is smaller and converges
    faster), so with
    the inits below each sweep raises the stream's change by n^1/8 until the norm saturates: the fixed point n^-1/8 is
    reached after ~40 sweeps (hand-specified scales, every check satisfied but one: the norm reads the vanishing
    stream in its linear regime)."""
    g = Graph()
    vocab, d, m = g.dim("vocab"), g.dim("d", width=1), g.dim("m")
    h = g.stream(g.linear(g.input("tokens", vocab), d, "embed"), "stream", depth=Mono())
    y = g.linear(g.linear(g.norm(h, "ln", gain=False), m, "W_in"), d, "W_out")
    g.loss(g.linear(g.residual(h, y, "res", scale=Mono()), vocab, "head"))

    def scales(sigma, mu):
        return ParamScales(n(width=sigma), n(width=mu), n(width=mu))
    return g, {"embed": scales("-1/4", -5), "W_in": scales(-1, -7), "W_out": scales("-1/8", -7),
               "head": scales(-1, -1)}


def test_the_slow_stream_converges_within_the_cap():
    """It needs ~40 sweeps, which the default cap allows."""
    g, scales = slow_stream()
    d = solve.evaluate(g, scales, WHOLE_CHANGE_BUILT)
    assert d.issues == ["degenerate: norm ln reads its input stream below its own O(1) scale on the ray width=1: the read "
                        "(trained: init scale or change) n^(-1/8) vanishes there"]
    (note,) = d.assumed         # its norm's fixed eps outgrows the n^-1/2 input
    assert note.startswith("ln adds a fixed eps") and "along width" in note
    assert d.delta["stream"] == n(width="-1/8")


def test_a_slow_stream_is_reported_unconverged_not_divergent(monkeypatch):
    """Below the sweeps it needs, evaluate reports no fixed point within the cap, not divergence."""
    monkeypatch.setattr(solve, "MAX_STREAM_ITERATIONS", 20)
    g, scales = slow_stream()
    d = solve.evaluate(g, scales, WHOLE_CHANGE_BUILT)
    message = [i for i in d.issues if "fixed point" in i]
    assert message and "within 20 sweeps" in message[0]
    assert not any("without bound" in i for i in d.issues)
