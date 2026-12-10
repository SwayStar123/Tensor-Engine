"""Depth-tied blocks (engine finding 8): the stated depth-coherence policy reads propagated changes as aligned for tied
blocks and independent otherwise. The tied/untied selector is derived from the graph (`roles.depth_tied_streams`).

Measured at init on the executor in `experiments/tied_blocks.py` (L = 2 .. 32, 3 seeds, slopes of the log-log fit along depth):
  response of the final stream to an upstream change: branch L^-1: -0.23 untied, +0.01 tied; branch L^-1/2: 0.00 untied, +0.51
    tied (where the stated-policy reading finds no stable parameterization);
  (a) forward sum of the branches: L^-1: -0.52 untied, +0.01 tied; L^-1/2: 0.00 untied, +0.53 tied (coherent);
  (b) the tied weight's gradient accumulation (tied W_q / one untied layer's): L^-1: +0.90 (the engine's coherent 1);
    L^-1/2: +0.49, rejecting the coherent 1, which rests on the violated forward bound (`Derivation.unsound`).
`Assumptions.depth_tied` records the structurally derived selector (the residual ops of tied streams); `residual.py` and
`solve._tied_gradient_gains` apply the selected stated policy to changes and tied-weight gradients.
"""
import functools
import statistics
from dataclasses import replace
from fractions import Fraction

import pytest

from tensor_engine.errors import DerivationError
from tensor_engine import ADAM, SGD, Assumptions, Graph, Mono, derive_for, parameterize, roles, rules
from tensor_engine.objectives import CROSS_ENTROPY
from tensor_engine.assumptions import Decision, GradientScale, NotMaximal
from tensor_engine.solve import evaluate
from tensor_engine.model_zoo import models as M
from tensor_engine.primitives import differs_at_init, of
from tensor_engine.primitives.base import BUFFERS_DIFFER, IDENTICAL_PART, identical_share
from tests.patching import patch_depth_coherence
from tests.cached import copied
from tests import bands, slope_null
from tests.known_misses import listed
from tests.slope_null import SEEDS_PER_SET, SETS

HALF = Mono.of(depth="-1/2")
ONE_VECTOR = ("coherent: the writes read as one vector in every block (`Assumptions.depth_tied`: identical writes, or "
              "depth-tied blocks' near-identical ones, stated)")


@copied
def _deep(tied, optimizer=ADAM, assumptions=Assumptions()):
    return derive_for(M.deep_transformer(tied_depth=tied), optimizer, assumptions, init_independent_of=("depth",))


def test_a_tied_block_is_one_whose_every_weight_is_shared_across_depth():
    assert roles.depth_tied_streams(M.deep_transformer()) == []
    assert roles.depth_tied_streams(M.deep_transformer(tied_depth=True)) == ["stream"]
    g = M.deep_transformer()
    g.tie_depth("W_o")                  # one shared weight among independent ones: the Jacobians still differ per layer
    assert roles.depth_tied_streams(g) == []
    with pytest.raises(ValueError, match="unknown parameters"):
        g.tie_depth("nope")


@pytest.mark.parametrize("opt", [ADAM, SGD])
def test_depth_tied_is_derived_from_the_tie_per_stream(opt):
    for tied, expected in ((False, ()), (True, ("res_attn", "res_mlp"))):
        assert _deep(tied, opt).assumptions.depth_tied == expected
    d = _deep(True, opt, Assumptions(depth_tied=()))
    assert d.assumptions.depth_tied == ()                             # given: not derived


def test_a_tied_graph_derives_what_the_hand_set_worst_case_gave(monkeypatch):
    """The pre-registered `transformer_tied_blocks` case read the prop channel coherently by hand on an untied graph;
    the structurally derived tied selector chooses the same stated-policy reading, so the same parameterization."""
    patch_depth_coherence(monkeypatch, prop="aligned")
    by_hand = derive_for(M.deep_transformer(), ADAM, init_independent_of=("depth",))
    monkeypatch.undo()
    derived = _deep(True)
    assert {n: (r.sigma, r.mu) for n, r in derived.params.items()} == {n: (r.sigma, r.mu) for n, r in by_hand.params.items()}
    assert derived.delta == by_hand.delta and derived.factors == by_hand.factors


def test_at_branch_multiplier_one_over_L_tied_and_untied_agree_and_at_one_over_sqrt_L_the_tied_stack_has_no_parameterization():
    """alpha = 1: the two readings give the same exponents. alpha = 1/2: independent blocks are stable; tied blocks are
    not (the coherent sum L * L^-1/2 grows): `derive` reports that no stable parameterization exists."""
    tied1 = derive_for(M.deep_transformer(branch_scale=Mono.of(depth=-1), tied_depth=True), ADAM, init_independent_of=("depth",))
    untied1 = derive_for(M.deep_transformer(branch_scale=Mono.of(depth=-1)), ADAM, init_independent_of=("depth",))
    assert {n: (r.sigma, r.mu) for n, r in tied1.params.items()} == {n: (r.sigma, r.mu) for n, r in untied1.params.items()}
    assert derive_for(M.deep_transformer(branch_scale=HALF), ADAM, init_independent_of=("depth",)).issues == []
    with pytest.raises(DerivationError, match="no stable parameterization"):
        derive_for(M.deep_transformer(branch_scale=HALF, tied_depth=True), ADAM, init_independent_of=("depth",))


def test_the_executor_shares_a_tied_weight_across_layers():
    import torch

    from tensor_engine import parameterize
    from tensor_engine.torch_model import GraphModel, Shape
    from tensor_engine.validate import _inputs, _ratios
    base = {"vocab": 16, "d_model": 16, "heads": 2, "head_dim": 8, "d_ff": 32}
    for tied in (False, True):
        g = M.deep_transformer(tied_depth=tied)
        d = derive_for(g, ADAM, init_independent_of=("depth",))
        shape = Shape(base, _ratios("depth", 1), {"stream": 3})
        model = GraphModel(g, d, parameterize(d, ADAM), shape)
        layers = {k for k in model.params if k.startswith("W_q__")}
        assert layers == ({"W_q__0"} if tied else {"W_q__0", "W_q__1", "W_q__2"})
        logits, _ = model(None, inputs=_inputs(g, shape, 2, 4))
        assert torch.isfinite(logits[0]).all()


def test_the_tied_weights_gradient_sums_coherently_over_depth_and_the_reading_is_stated():
    """A weight shared by every layer of a tied block sums the L layers' gradients coherently: L times the per-layer
    gradient, so its gradient exponent loses the untied stack's L^-1 (the branch multiplier). The assumption is stated."""
    tied, untied = _deep(True), _deep(False)
    for name in ("W_q", "W_o"):
        assert untied.params[name].grad == Mono.of(depth=-1, width=-1)
        assert tied.params[name].grad == Mono.of(width=-1)
    assert tied.assumptions.depth_tied == ("res_attn", "res_mlp")
    assert any(s.name == "depth-tied blocks" for s in tied.stated)
    assert not any(s.name == "depth-tied blocks" for s in untied.stated)
    # the tie declared but the writes not read as one vector: the shared weight's L contributions read the stream, which
    # evolves with depth, through no per-layer draw, so neither identical nor mean zero: coherent as a stated upper bound
    # (`provenance.depth_copy_sums`), not a code path
    off = _deep(True, ADAM, Assumptions(depth_tied=()))
    assert off.params["W_q"].grad == Mono.of(width=-1)
    assert not any(s.name == "depth-tied blocks" for s in off.stated)
    (use,) = [op.output.name for op in off.graph.ops if op.param is not None and op.param.name == "W_q"]
    assert f"coherent copies at {use}" in {s.name for s in off.stated}


def test_the_tied_reading_qualifies_the_residual_forward_claim_the_derivation_still_reads():
    """A tied stack still reads claims.RESIDUAL_FORWARD (`summed_forward` keeps its term) whose independent-writes premise
    the tie breaks: the `depth-tied blocks` Stated names it as its consequence, so its credit is conditional."""
    tied = _deep(True)
    assert "residual_forward" in tied.claims_read
    (stated,) = [s for s in tied.stated if s.name == "depth-tied blocks"]
    assert stated.consequence == ("residual_forward",)


def test_a_tied_stream_is_read_per_stream_not_by_one_global_flag():
    """The hourglass has three streams; tying the weights of only the middle one changes only its readings (a global flag
    would have changed the outer ones too)."""
    g = M.hdit_graph()
    g.tie_depth(*[op.param.name for op in roles.blocks(g)["mid"].ops if op.param is not None])
    assert roles.depth_tied_streams(g) == ["mid"]
    assert roles.depth_tied_residuals(g) == ["mid.res_attn", "mid.res_ff"]
    tied, untied = derive_for(g, ADAM), derive_for(M.hdit_graph(), ADAM)
    assert tied.assumptions.depth_tied == ("mid.res_attn", "mid.res_ff")
    assert tied.params["mid.wq"].grad != untied.params["mid.wq"].grad
    for name in ("enc.wq", "enc.up", "dec.wq", "dec.down"):
        assert tied.params[name].grad == untied.params[name].grad
    assert tied.factors == untied.factors
    stated = [s for s in tied.stated if s.name == "depth-tied blocks"]
    assert len(stated) == 1 and "mid" in stated[0].statement and "enc" not in stated[0].statement


def _added_every_block(write: str, scale: Mono) -> Graph:
    """A pre-norm MLP stream whose every block also adds, at the fixed ``scale``, a write built from the input ``c``: its
    RMS norm without ("free") or with a gain (ones in every block), or a projection of it shared across depth ("tied")
    or each block's own ("per block"), optionally plus each block's own zero-initialised bias (", zero bias")."""
    g = Graph()
    d = g.dim("d", width=1)
    h = g.stream(g.linear(g.input("x", g.dim("in"), encoding="dense"), d, "W_in"), "stream", depth=Mono.of(depth=1))
    h = g.residual(h, g.linear(g.act(g.linear(g.norm(h, "ln"), d, "W_a"), "relu", name="act"), d, "W_b"), "res_mlp")
    if write in ("free", "gain"):
        w = g.norm(g.input("c", d, encoding="dense"), "c_norm", gain=write == "gain")
    else:
        w = g.linear(g.input("c", g.dim("cond"), encoding="dense"), d, "W_c")
    if write.endswith(", zero bias"):
        w = g.bias(w, "b_c")
    h = g.residual(h, w, "res_c", scale=scale)
    g.loss(g.linear(g.norm(h, "ln_f"), g.dim("out"), "W_out"))
    if write.startswith("tied"):
        g.tie_depth("W_c")
    return g


@pytest.mark.parametrize("write", ["free", "gain", "tied", "tied, zero bias"])
def test_writes_identical_in_every_block_add_coherently(write):
    """A write built from nothing that differs across blocks at init (no stream, no per-block random parameter: a
    gain's ones and a zero bias are the same in every block) is one vector in every block: derived as depth-tied with
    no weight tie on the stream, it sums coherently, L. At the factor L^-1 the L writes are Theta(1) of the stream at
    init (`depth_share`); at L^-1/2 they would outgrow it (L^1/2), which the forward rule's bound rejects, also with
    the writes left out of ``depth_tied`` (their part identical in every block, here all of them, adds coherently)."""
    g = _added_every_block(write, Mono.of(depth=-1))
    assert roles.identical_writes(g) == ["res_c"] and roles.depth_tied_streams(g) == []
    d = derive_for(g, ADAM)
    assert d.assumptions.depth_tied == ("res_c",)
    op = g.tensors["res_c"].producer
    share = of(op).depth_share(op, d)
    assert (share.init - d.forward["stream"], share.init_reading) == (Mono(), ONE_VECTOR)
    with pytest.raises(DerivationError, match="'res_c' has imposed scale on input 1.*cannot be honoured"):
        derive_for(_added_every_block(write, HALF), ADAM)
    with pytest.raises(DerivationError, match="'res_c' has imposed scale on input 1.*cannot be honoured"):
        derive_for(_added_every_block(write, HALF), ADAM, Assumptions(depth_tied=()))


@pytest.mark.parametrize("write", ["per block", "per block, zero bias"])
def test_per_block_writes_of_the_same_input_stay_a_clt_sum(write):
    """The silent twins: each block's own random projection of the same input (with or without a zero bias) writes
    independent vectors, a CLT sum: L^-1/2 of the stream at L^-1, and L^-1/2 is stable."""
    g = _added_every_block(write, Mono.of(depth=-1))
    assert roles.identical_writes(g) == []
    d = derive_for(g, ADAM)
    assert d.assumptions.depth_tied == ()
    op = g.tensors["res_c"].producer
    share = of(op).depth_share(op, d)
    assert (share.init - d.forward["stream"], share.init_reading) == (
        HALF, "a CLT sum: independent mean-zero writes, claims.RESIDUAL_FORWARD")
    assert derive_for(_added_every_block(write, HALF), ADAM).issues == []


def test_a_pretrained_per_block_gain_is_read_coherently_as_a_bound():
    """The norm's gain pretrained per block (frozen, `pretrained=True`): no longer its ones in every block, so the writes
    are not identical, but their mean over the blocks is not known: the part it carries is read coherently, the upper
    bound, and stated."""
    g = _added_every_block("gain", Mono.of(depth=-1))
    g.freeze("c_norm", pretrained=True)
    assert roles.identical_writes(g) == []
    d = derive_for(g, ADAM)
    op = g.tensors["res_c"].producer
    share = of(op).depth_share(op, d)
    assert (d.assumptions.depth_tied, share.init - d.forward["stream"]) == ((), Mono())
    assert "c_norm, whose value differs per block" in roles.unproved_writes(g)["res_c"]
    assert any(s.name == "writes mean zero over depth" for s in d.stated)


@pytest.mark.parametrize("source", ["table", "buffer", "noise"])
def test_a_per_layer_buffer_or_noise_draw_makes_writes_differ(source):
    """The parameter-free write shifted by a fixed table (one vector in every block) or by a per-layer fixed buffer (as
    the frontend records BatchNorm's running mean, `GraphModel.fixed_buffer`), or masked by a fresh dropout draw per
    block. The buffer's values are not in the graph, so it is read as coinciding across blocks, the coherent upper
    bound, reported as not maximal and, where a divisor reads it as attained, stated (a user's `depth_tied` leaving the
    write out is the stated CLT reading); the noise draw is not one vector."""
    g = Graph()
    d = g.dim("d", width=1)
    h = g.stream(g.linear(g.input("x", g.dim("in"), encoding="dense"), d, "W_in"), "stream", depth=Mono.of(depth=1))
    w = g.norm(g.input("c", d, encoding="dense"), "c_norm", gain=False)
    if source == "noise":
        w = g.dropout(w, name="c_drop")
    else:
        w = g.offset(w, "c_shift", table="shift")
        if source == "buffer":
            w.producer.attrs.update(buffer="shift", buffer_axis=-1)
    h = g.residual(h, w, "res_c", scale=Mono.of(depth=-1))
    h_res = h
    g.loss(g.linear(g.norm(h, "ln_f"), g.dim("out"), "W_out"))
    assert roles.identical_writes(g) == ([] if source == "noise" else ["res_c"])
    assert roles.buffered_writes(g) == (["res_c"] if source == "buffer" else [])
    d = derive_for(g, ADAM)
    assert d.assumptions.depth_tied == tuple(roles.identical_writes(g))
    assert "per-layer buffers differ" not in [item.name for item in d.stated]
    coherent = [issue for issue in d.issues if isinstance(issue, NotMaximal) and issue.startswith("res_c: the per-layer")]
    # (the write reads no parameter: the issue names those reading the stream it writes)
    reading = tuple(o.param.name for o in g.ops if o.param is not None and roles.depends_on(o.output, h_res))
    assert [issue.params for issue in coherent] == ([reading] if source == "buffer" else [])
    # ln_f divides by the stream the coherent sum sets: an attained reading of it, stated
    attained = [s.statement for s in d.stated if s.name == "per-layer buffers coincide"]
    assert [a.split(":")[0] for a in attained] == (["res_c"] if source == "buffer" else [])
    assert source != "buffer" or "divisor" in attained[0]
    if source == "buffer":
        clt = derive_for(g, ADAM, Assumptions(depth_tied=()))
        assert "per-layer buffers differ" in [item.name for item in clt.stated]
        assert not any(isinstance(issue, NotMaximal) and issue.startswith("res_c") for issue in clt.issues)


def _left_out(write) -> Graph:
    """``write(g, c_norm)`` written L times into a stream at a derived multiplier."""
    g = Graph()
    d = g.dim("d", width=1)
    h = g.stream(g.linear(g.input("x", g.dim("in"), encoding="dense"), d, "W_in"), "stream", depth=Mono.of(depth=1))
    h = g.residual(h, write(g, g.norm(g.input("c", d, encoding="dense"), "c_norm", gain=False)), "res_c", scale=None,
                   free_axes=("depth",))
    g.loss(g.linear(g.norm(h, "ln_f"), g.dim("out"), "W_out"))
    return g


def _shifted(scale: Mono):
    """norm(c) at ``scale`` plus a per-layer buffer."""
    def write(g, x):
        w = g.offset(g.scale(x, scale, "c_scaled"), "c_shift", table="shift")
        w.producer.attrs.update(buffer="shift", buffer_axis=-1, physical_rank=3)
        return w
    return write


def _stream_slope(g: Graph, derivation, coincide: bool | None = None) -> float:
    """The executed stream's RMS, its log-slope along depth (L = 16 .. 256); per-layer buffers drawn per block
    (sign-symmetric), or one draw every block shares (``coincide``)."""
    import math
    import torch
    from tensor_engine import parameterize
    from tensor_engine.torch_model import AxisRatios, GraphModel, Shape
    from tensor_engine.validate import _inputs
    rms = []
    for depth in (16, 256):
        torch.manual_seed(0)
        shape = Shape({"in": 8, "d": 256, "out": 4}, AxisRatios({"depth": depth}), {"stream": 1})
        model = GraphModel(g, derivation, parameterize(derivation, ADAM), shape).double()
        shared = torch.randn(256, dtype=torch.float64)
        for (name, layer), storage in model._fixed_buffer_names.items():
            setattr(model, storage, shared if coincide else torch.randn(256, dtype=torch.float64))
        inputs = {k: v.double() for k, v in _inputs(g, shape, 4, 2).items()}
        _, recorded = model(None, record=True, inputs=inputs)
        rms.append(recorded["res_c"][-1].pow(2).mean().sqrt().item())
    return math.log(rms[1] / rms[0]) / math.log(16)


@pytest.mark.parametrize("kind", ["identical", "buffered"])
def test_a_write_left_out_of_depth_tied_keeps_its_part_identical_whatever_the_buffers_hold(kind):
    """norm(c), or norm(c) + b_l, written L times with a derived multiplier, `Assumptions.depth_tied` leaving it out
    (for the buffered one the stated `per-layer buffers differ`): what is the same in every block (norm(c)) still adds
    coherently, so the derived multiplier is L^-1 and the executed stream (buffers drawn per block, that statement's
    premise) stays within the derivation's forward exponent."""
    g = _left_out((lambda g, x: x) if kind == "identical" else _shifted(Mono()))
    derivation = derive_for(g, ADAM, Assumptions(depth_tied=()))
    assert ("per-layer buffers differ" in [s.name for s in derivation.stated]) == (kind == "buffered")
    assert derivation.factors["res_c"] == derive_for(g, ADAM).factors["res_c"]
    assert _stream_slope(g, derivation) < float(derivation.forward["res_c"].get("depth")) + 0.1


def test_per_layer_buffers_differ_fails_where_they_coincide_and_stays_stated():
    """Negative control: L^-1 norm(c) + b_l left out of `depth_tied`, the buffer dominating the write. Read as a
    sign-symmetric per-block draw (stated `per-layer buffers differ`), its sum is sqrt L and the derived multiplier
    L^-1/2 keeps the executed stream within its exponent; coinciding buffers add as L, so the stream grows (+1/2)."""
    g = _left_out(_shifted(Mono.of(depth=-1)))
    derivation = derive_for(g, ADAM, Assumptions(depth_tied=()))
    assert "per-layer buffers differ" in [s.name for s in derivation.stated]
    forward = float(derivation.forward["res_c"].get("depth"))
    assert _stream_slope(g, derivation, coincide=False) < forward + 0.1
    assert _stream_slope(g, derivation, coincide=True) > forward + 0.4


def _centred(slopes, exponent: float, tests: int) -> bool:
    """The slopes' mean within its band (over independent seeds) of ``exponent``."""
    return abs(statistics.fmean(slopes) - exponent) < bands.mean(slopes, tests)


def _buffered_branch() -> Graph:
    """Frozen blocks writing L^-1 (W_l c + b_l): a per-block random branch shifted by a per-layer buffer."""
    g = Graph()
    d = g.dim("d", width=1)
    h = g.stream(g.linear(g.input("x", g.dim("in"), encoding="dense"), d, "W_in"), "stream", depth=Mono.of(depth=1))
    w = g.offset(g.linear(g.input("c", g.dim("cond"), encoding="dense"), d, "W"), "b_shift", table="shift")
    w.producer.attrs.update(buffer="shift", buffer_axis=-1, physical_rank=3)
    g.loss(g.linear(g.norm(g.residual(h, w, "res", scale=Mono.of(depth=-1)), "ln_f"), g.dim("out"), "W_out"))
    g.freeze("W")
    return g


def _buffered_sum_slope(g: Graph, d, coincide: bool, seed: int = 0) -> float:
    """The executed blocks' write sum's RMS, its log-slope along depth (L = 16 .. 256), per-layer buffers drawn per
    block (sign-symmetric) or one draw shared by every block, from ``seed``."""
    import math
    import torch
    from tensor_engine import parameterize
    from tensor_engine.torch_model import AxisRatios, GraphModel, Shape
    from tensor_engine.validate import _inputs
    rms = []
    for depth in (16, 256):
        torch.manual_seed(seed)
        shape = Shape({"in": 8, "d": 256, "cond": 8, "out": 4}, AxisRatios({"depth": depth}), {"stream": 1})
        model = GraphModel(g, d, parameterize(d, ADAM), shape).double()
        shared = torch.randn(256, dtype=torch.float64)
        for layer in range(depth):
            setattr(model, model._fixed_buffer_names["shift", layer],
                    shared if coincide else torch.randn(256, dtype=torch.float64))
        inputs = {k: v.double() for k, v in _inputs(g, shape, 4, 2).items()}
        _, recorded = model(None, record=True, inputs=inputs)
        rms.append((recorded["res"][-1] - recorded["stream"][0]).pow(2).mean().sqrt().item())
    return math.log(rms[1] / rms[0]) / math.log(16)


def test_a_buffered_part_of_a_random_write_is_a_bound_and_its_fading_is_reported():
    """The coherent sum of per-layer buffers read as coinciding is the bound the stability rows read, not attained:
    executed, sign-symmetric per-block buffers sum as sqrt L (the blocks' share Theta(L^-1/2), the attained reading
    `depth_share` gives, so the fading is reported), coinciding ones as L (the bound, Theta(1)); its reading by ln_f is
    stated and the rows are reported not maximal."""
    from tensor_engine.linting import lint
    g = _buffered_branch()
    d = derive_for(g, ADAM)
    op = g.tensors["res"].producer
    attained = of(op).depth_share(op, d).init - d.forward["stream"]
    bound = identical_share(op, d) - d.forward["stream"]
    assert attained.strictly_below(bound)
    assert roles.buffered_parts(g) == ["res"]
    for coincide, exponent in ((False, attained), (True, bound)):
        slopes = [_buffered_sum_slope(g, d, coincide, seed) for seed in range(SETS)]
        assert _centred(slopes, float(exponent.get("depth")), tests=2), (coincide, slopes)
    (fading,) = [f for f in lint(g, derivation=d) if f.kind == "fading"]
    assert fading.params == ("W",)
    assert any(s.name == "per-layer buffers coincide" and "divisor" in s.statement for s in d.stated)
    assert any(isinstance(i, NotMaximal) and i.startswith("res: the per-layer") for i in d.issues)
    assert [(o.outcome, o.reason.split(":")[0]) for o in d.decided if o.name == "per-layer buffers differ"] == [
        (Decision.BOUNDED, "res")]


def _buffer_scaled_branch(buffered: bool) -> Graph:
    """Frozen blocks writing W_l c, times a per-layer buffer b_l where ``buffered``, at a derived multiplier."""
    g = Graph()
    d = g.dim("d", width=1)
    h = g.stream(g.linear(g.input("x", g.dim("in"), encoding="dense"), d, "W_in"), "stream", depth=Mono.of(depth=1))
    w = g.linear(g.input("c", g.dim("cond"), encoding="dense"), d, "W")
    if buffered:
        w = g.scale(w, Mono(), "w_buf")
        w.producer.attrs.update(buffer="scale", buffer_axis=-1, physical_rank=3)
    h = g.residual(h, w, "res", scale=None, free_axes=("depth",))
    g.loss(g.linear(g.norm(h, "ln_f"), g.dim("out"), "W_out"))
    g.freeze("W")
    return g


def _scaled_sum_slope(g: Graph, d, correlated: bool) -> float:
    """The executed blocks' write sum's RMS over 4 seeds, its log-slope along depth (L = 16 .. 256), each block's buffer
    sign(W_l[:, 0]) (set from its own weight draw) or an independent sign draw."""
    import math
    import torch
    from tensor_engine import parameterize
    from tensor_engine.torch_model import AxisRatios, GraphModel, Shape
    from tensor_engine.validate import _inputs
    rms = []
    for depth in (16, 256):
        total = 0.0
        for seed in range(4):
            torch.manual_seed(seed)
            shape = Shape({"in": 8, "d": 256, "cond": 8, "out": 4}, AxisRatios({"depth": depth}), {"stream": 1})
            model = GraphModel(g, d, parameterize(d, ADAM), shape).double()
            params = dict(model.named_parameters())
            for layer in range(depth):
                draw = params[f"params.W__{layer}"][:, 0] if correlated else torch.randn(256, dtype=torch.float64)
                setattr(model, model._fixed_buffer_names["scale", layer], torch.sign(draw.detach()))
            inputs = {k: v.double() for k, v in _inputs(g, shape, 4, 2).items()}
            _, recorded = model(None, record=True, inputs=inputs)
            total += (recorded["res"][-1] - recorded["stream"][0]).pow(2).mean().sqrt().item()
        rms.append(total / 4)
    return math.log(rms[1] / rms[0]) / math.log(16)


def test_a_mean_zero_write_through_a_per_layer_buffer_states_its_independence():
    """W_l c times a per-layer buffer b_l: odd in the block's own draw W_l, so read mean zero given the earlier blocks
    (a CLT sum, multiplier L^-1/2), which holds only if b_l is independent of W_l. Executed, independent sign buffers
    keep the sum within the derived exponent, buffers set from W_l (sign of its first column) add coherently above it;
    so the CLT reading is stated (`writes mean zero over depth`, naming the buffer). Control: without the buffer the
    same write is mean zero whatever, and nothing is stated."""
    g = _buffer_scaled_branch(True)
    d = derive_for(g, ADAM)
    engine = float(d.forward["res"].get("depth") - d.forward["stream"].get("depth"))
    assert roles.mean_zero_writes(g) == ["res"] and d.factors["res"] == Mono.of(depth=Fraction(-1, 2))
    assert _scaled_sum_slope(g, d, False) < engine + 0.1
    assert _scaled_sum_slope(g, d, True) > engine + 0.4
    stated = [s.statement for s in d.stated if s.name == "writes mean zero over depth"]
    assert len(stated) == 1 and "per-layer buffers w_buf" in stated[0]
    plain = _buffer_scaled_branch(False)
    assert roles.mean_zero_writes(plain) == ["res"] and roles.unproved_writes(plain) == {}
    assert "writes mean zero over depth" not in [s.name for s in derive_for(plain, ADAM).stated]


def _buffer_weighed_writes() -> Graph:
    """A multi-stream residual writing L^-1 C_l (norm(c) + W r) (W frozen, per block), its write weights C_l = L^-1 V e
    + b_l (V depth-tied) shifted by a per-layer buffer: the writes' part identical in every block is weighed by it."""
    g = Graph()
    vocab, d, n = g.dim("vocab"), g.dim("d", width=1), g.dim("n")
    x = g.stream(g.expand(g.linear(g.input("tokens", vocab), d, "embed"), (n, d), "copies", new=(0,)), "stream",
                 depth=Mono.of(depth=1))
    e = g.norm(g.input("e", g.dim("ein"), encoding="dense"), "e_n", gain=False)
    mixing = g.sinkhorn(g.bias(g.linear(e, (n, n), "W_res"), "S_res", zero_init=True), n, n, "B")
    weights = g.offset(g.scale(g.linear(e, (n,), "V"), Mono.of(depth=-1), "C_scaled"), "C", table="shift")
    weights.producer.attrs.update(buffer="shift", buffer_axis=-1, physical_rank=3)
    g.tie_depth("W_res", "V")
    r = g.linear(g.norm(g.input("r", g.dim("rin"), encoding="dense"), "r_n", gain=False), d, "W")
    w = g.add(g.norm(g.input("c", d, encoding="dense"), "c_norm", gain=False), r, "w")
    x = g.hyper_residual(x, mixing, weights, w, "res", scale=Mono.of(depth=-1))
    g.loss(g.linear(g.norm(g.mix(g.input("p", n, encoding="dense"), x, n, "collapse"), "ln_f"), vocab, "head"))
    g.freeze("W")
    return g


def _weighed_sum_slopes(g: Graph, d, coincide: bool, seeds) -> list[float]:
    """One log-slope per seed of the executed blocks' write sum's mean square along depth (L = 16 .. 256), the write
    weights' buffers (one value over the streams: the uniform mixing keeps only their mean) drawn per block
    (sign-symmetric) or one draw shared by every block."""
    import math
    import torch
    from tensor_engine import parameterize
    from tensor_engine.torch_model import AxisRatios, GraphModel, Shape
    from tensor_engine.validate import _inputs
    slopes = []
    for seed in seeds:
        ms = []
        for depth in (16, 256):
            torch.manual_seed(seed)
            shape = Shape({"vocab": 16, "d": 256, "n": 4, "ein": 8, "rin": 8}, AxisRatios({"depth": depth}),
                          {"stream": 1})
            model = GraphModel(g, d, parameterize(d, ADAM), shape).double()
            draws = torch.Generator().manual_seed(seed)
            shared = torch.randn(1, dtype=torch.float64, generator=draws).expand(4)
            for layer in range(depth):
                setattr(model, model._fixed_buffer_names["shift", layer],
                        shared if coincide else torch.randn(1, dtype=torch.float64, generator=draws).expand(4))
            inputs = {k: v.double() if v.is_floating_point() else v for k, v in _inputs(g, shape, 4, 2).items()}
            _, recorded = model(None, record=True, inputs=inputs)
            ms.append((recorded["res"][-1] - recorded["stream"][0]).pow(2).mean().item())
        slopes.append(math.log(ms[1] / ms[0]) / 2 / math.log(16))
    return slopes


def test_a_buffer_in_the_write_weights_makes_the_coherent_part_a_bound_and_is_reported():
    """The writes' identical part weighed by per-layer buffers: read coherently, it is the bound the stability rows
    read, attained only by coinciding buffers (executed); a sign-symmetric per-block draw sums it as sqrt L, the
    attained reading `depth_share` gives. The bound's reading by the nondegenerate rows is stated (`per-layer buffers
    coincide`) and the rows are reported not maximal."""
    g = _buffer_weighed_writes()
    d = derive_for(g, ADAM)
    op = g.tensors["res"].producer
    attained = float((of(op).depth_share(op, d).init - d.forward["stream"]).get("depth"))
    bound = float((identical_share(op, d) - d.forward["stream"]).get("depth"))
    seeds = range(SETS)
    assert _centred(_weighed_sum_slopes(g, d, True, seeds), bound, tests=2)
    assert _centred(_weighed_sum_slopes(g, d, False, seeds), attained, tests=2) and attained < bound - 0.4
    assert "nondegenerate" in d.assumptions.desiderata
    assert any(s.name == "per-layer buffers coincide" for s in d.stated)
    assert any(isinstance(i, NotMaximal) and i.startswith("res: the per-layer") for i in d.issues)


def _two_streams(b_first: bool) -> Graph:
    """Stream ``sb`` adds the normalised ``sb`` itself (its own evolving write ``res_b``); stream ``sa`` adds a projection
    of ``res_b`` shared across depth, so ``res_b`` is an op of ``sa``'s block. Both streams start from parameter-free
    inputs, so nothing but the other stream's evolution makes ``res_a`` differ across blocks."""
    g = Graph()
    d = g.dim("d", width=1)
    starts = {}
    for name in (("b", "a") if b_first else ("a", "b")):
        x = g.norm(g.input(f"x_{name}", d, encoding="dense"), f"norm_x_{name}", gain=False)
        starts[name] = g.stream(x, f"s{name}", depth=Mono.of(depth=1))
    res_b = g.residual(starts["b"], g.norm(starts["b"], "ln_b"), "res_b", scale=Mono.of(depth=-1))
    res_a = g.residual(starts["a"], g.linear(res_b, d, "W_x"), "res_a", scale=Mono.of(depth=-1))
    g.loss(g.linear(g.norm(res_a, "ln_f"), g.dim("out"), "W_out"))
    g.tie_depth("W_x")
    return g


@pytest.mark.parametrize("b_first", [True, False])
def test_another_streams_updates_evolve_with_depth_inside_a_block(b_first):
    """``res_b`` is read by ``sa``'s block, but it is another stream's update, whose value changes with depth: it is
    neither listed as ``sa``'s write nor a constant input to it (``res_a`` reads it through the tied ``W_x``: not
    the same vector in every block). Neither write is derived as one vector. With ``sb`` started first ``res_b`` is
    an update of the other stream; with ``sa`` first ``sb``'s start is also inside ``sa``'s block."""
    g = _two_streams(b_first)
    assert "res_b" in {op.output.name for op in roles.blocks(g)["sa"].ops}
    assert [op.output.name for op in roles.blocks(g)["sa"].updates] == ["res_a"]
    assert roles.identical_writes(g) == []
    assert roles.depth_tied_residuals(g) == []
    assert derive_for(g, ADAM).assumptions.depth_tied == ()


def test_a_stream_finished_before_this_one_starts_is_read_once_by_every_block():
    """``res_b`` is computed before ``sa`` starts, so every block of ``sa`` reads the same ``res_b`` (through a gain's
    ones): ``res_a`` is one vector in every block and adds coherently, while ``sb``'s own write still evolves."""
    g = Graph()
    d = g.dim("d", width=1)
    inp = g.dim("in")
    sb = g.stream(g.linear(g.input("x_b", inp, encoding="dense"), d, "W_b"), "sb", depth=Mono.of(depth=1))
    res_b = g.residual(sb, g.norm(sb, "ln_b"), "res_b", scale=Mono.of(depth=-1))
    sa = g.stream(g.linear(g.input("x_a", inp, encoding="dense"), d, "W_a"), "sa", depth=Mono.of(depth=1))
    res_a = g.residual(sa, g.norm(res_b, "ln_c"), "res_a", scale=Mono.of(depth=-1))
    g.loss(g.linear(g.norm(res_a, "ln_f"), g.dim("out"), "W_out"))
    assert "res_b" not in {op.output.name for op in roles.blocks(g)["sa"].ops}
    assert roles.identical_writes(g) == ["res_a"]
    assert derive_for(g, ADAM).assumptions.depth_tied == ("res_a",)


def test_an_explicit_depth_tied_assumption_overrides_the_derived_one():
    g = M.deep_transformer(tied_depth=True)
    d = derive_for(g, ADAM, Assumptions(depth_tied=("res_mlp",)), init_independent_of=("depth",))
    assert d.assumptions.depth_tied == ("res_mlp",)
    assert roles.tied_params(g)["W_q"] == "stream"


# ----- measured on the executor (experiments/tied_blocks.py): the sums the tie makes coherent ------------------------------

def _graphs(alpha):
    """{tied: the zoo transformer at branch L^alpha}, and the untied graph's derivation both run at."""
    graphs = {tied: M.deep_transformer(branch_scale=Mono.of(depth=alpha), tied_depth=tied) for tied in (False, True)}
    return graphs, derive_for(graphs[False], ADAM, init_independent_of=("depth",))


@functools.cache
def _forward_curves(alpha, tied, first=0):
    """SETS seed sets from seed set ``first``."""
    from experiments.tied_blocks import forward_sum
    return [forward_sum(alpha, tied, SEEDS_PER_SET, SEEDS_PER_SET * k) for k in range(first, first + SETS)]


# the tied stack's last slope (L = 16 .. 32) off its exponent beyond the band, measured on held-out seed sets
# (`_forward_curves(alpha, True, SETS)`): `tests/known_misses.py`
FORWARD_OFFSETS = listed("depth tied forward offsets")


@pytest.mark.slow
@pytest.mark.parametrize("alpha, tied", [("-1", False), ("-1", True), ("-1/2", False), ("-1/2", True)])
def test_measured_forward_sum_of_tied_branches(alpha, tied):
    """(a) The forward sum of the L branches' writes at init (RMS of final stream - stream input, depth 2 .. 32): its
    last slope along depth is the engine's (`slope_null.stream_sum`: coherent when tied, a CLT sum otherwise), the tied
    stack's at its recorded offset (`FORWARD_OFFSETS`), and rejects the other graph's reading with power."""
    from experiments.tied_blocks import DEPTHS
    graphs, d = _graphs(alpha)
    last = slope_null.windows(_forward_curves(alpha, tied), DEPTHS)[-1]
    derived, other = (slope_null.stream_sum(d, graphs[t]) for t in (tied, not tied))
    assert last.rejects(other, at=derived), (last, derived, other)
    offsets = {"sum": FORWARD_OFFSETS[alpha, tied]} if (alpha, tied) in FORWARD_OFFSETS else {}
    assert not slope_null.misses({"sum": last}, {"sum": derived}, offsets)


@functools.cache
def _gradient_curves(alpha):
    from experiments.tied_blocks import gradient_accumulation
    return [gradient_accumulation(alpha, SEEDS_PER_SET, first_seed=SEEDS_PER_SET * k) for k in range(SETS)]


def _tied_at_init(alpha):
    """The tied stack evaluated at the untied stack's derived point, the gradient at init like the measurement's, its tie
    read coherently (`roles.depth_tied_residuals`)."""
    graphs, d = _graphs(alpha)
    tied = tuple(roles.depth_tied_residuals(graphs[True]))
    at_init = replace(d.assumptions, gradient_scale=GradientScale.INIT, depth_tied=tied)
    return evaluate(graphs[True], d.scales, at_init, d.evaluated_factors)


def _tied_gradient_gains(alpha):
    """The engine's init-scale gain of the tied W_q's gradient over one untied layer's, the tied stack read coherently
    (`Assumptions.depth_tied` derived: `solve._tied_gradient_gains`' L) and, the competing reading, the same sum read
    as a CLT sum (`rules.sum_gains`)."""
    from tensor_engine.exponents import mono_max
    graphs, d = _graphs(alpha)
    at_init = replace(d.assumptions, gradient_scale=GradientScale.INIT)
    untied = evaluate(graphs[False], d.scales, at_init, d.evaluated_factors).params["W_q"].grad
    coherent = float((_tied_at_init(alpha).params["W_q"].grad - untied).get("depth"))
    clt = (mono_max(rules.sum_gains(Mono.of(depth=1), how)) for how in ("independent", "aligned"))
    return coherent, coherent + float((next(clt) - next(clt)).get("depth"))


def test_at_one_over_sqrt_L_the_tied_weights_gradient_rests_on_the_violated_forward_bound():
    """At L^-1/2 (no stable parameterization for the tied stack) the coherent reading violates each residual's forward
    bound by its coherent init sum over the stream (`depth_share`, the growth `test_measured_forward_sum_of_tied_branches`
    measures), and the tied W_q's gradient exponent rests on exactly those violations (`Derivation.unsound`): the engine
    claims no gain there. At L^-1 the gain rests on none."""
    assert ("grad", "W_q") not in _tied_at_init("-1").unsound
    e = _tied_at_init("-1/2")
    excess = {}
    for name in roles.depth_tied_residuals(e.graph):
        op = e.graph.tensors[name].producer
        excess[name] = of(op).depth_share(op, e).init - e.forward[op.inputs[0].name]
    assert excess and not any(ex.le(Mono()) for ex in excess.values()), excess        # the sum outgrows the stream
    assert {(v.tensor, v.quantity): v.excess for v in e.unsound["grad", "W_q"]} == {
        (name, "forward"): ex for name, ex in excess.items()}


@pytest.mark.slow
@pytest.mark.parametrize("alpha", ["-1", "-1/2"])
def test_measured_tied_gradient_accumulation_is_coherent(alpha):
    """(b) The tied W_q's gradient over one untied layer's at init (depth 2 .. 32), against the engine's coherent and
    independent gains (`_tied_gradient_gains`: 1 and 1/2 at both branch scales). Where the coherent gain is sound (L^-1)
    the last slope is at it and rejects the independent one with power. Where it rests on the violated forward bound
    (L^-1/2, `Derivation.unsound`: the stream grows L^1/2 and its final norm shrinks every gradient, which the
    requirement-conditioned forward does not render) the slope rejects it with power, and missing it is expected."""
    from experiments.tied_blocks import DEPTHS
    last = slope_null.windows(_gradient_curves(alpha), DEPTHS)[-1]
    coherent, independent = _tied_gradient_gains(alpha)
    missed = slope_null.misses({"gain": last}, {"gain": coherent})
    if ("grad", "W_q") not in _tied_at_init(alpha).unsound:
        assert last.rejects(independent, at=coherent), (last, coherent, independent)
        assert not missed, (last, coherent)
    else:
        assert last.rejects(coherent, at=independent), (last, coherent, independent)
        slope_null.expected_miss(missed, "the coherent gain rests on the violated forward bound (`Derivation.unsound`)")


def _split_write(kind: str, scale: Mono = Mono.of(depth=-1)) -> Graph:
    """A pre-norm stream whose block writes ``kind``'s write: a dense input projected before the stream ("injected", the
    same vector in every block) or by each block's own matrix ("projected"), each beside the block's W norm(stream);
    that input under a fresh dropout mask per block ("dropped") or the block's projection under one ("dropped
    projection"); a gain of the normalised stream ("stream"); a zero-init writer ("zero"); the input shifted by a
    per-layer buffer ("buffer"); at the fixed multiplier ``scale``."""
    g = Graph()
    d = g.dim("d", width=1)
    c = g.input("c", g.dim("cond"), encoding="dense")
    before = g.linear(c, d, "W_c") if kind == "injected" else None
    h = g.stream(g.linear(g.input("x", g.dim("in"), encoding="dense"), d, "W_in"), "stream", depth=Mono.of(depth=1))
    rest = g.linear(g.norm(h, "ln", gain=False), d, "W")
    write = {"injected": lambda: g.add(before, rest, "w"),
             "projected": lambda: g.add(g.linear(c, d, "W_c"), rest, "w"),
             "dropped": lambda: g.add(g.dropout(g.norm(g.input("e", d, encoding="dense"), "e_norm", gain=False),
                                                name="e_drop"), rest, "w"),
             "dropped projection": lambda: g.dropout(rest, name="w"),
             "stream": lambda: g.gain(g.norm(h, "ln_s", gain=False), "w", dims=()),
             "zero": lambda: g.linear(g.norm(h, "ln_z", gain=False), d, "W_z", zero_init=True),
             "buffer": lambda: g.add(rest, g.offset(g.norm(g.input("e", d, encoding="dense"), "e_norm", gain=False),
                                                   "e_shift", table="shift"), "w")}[kind]()
    if kind == "buffer":
        write.producer.inputs[1].producer.attrs.update(buffer="shift", buffer_axis=-1)
    h = g.residual(h, write, "res", scale=scale)
    g.loss(g.linear(g.norm(h, "ln_f"), g.dim("out"), "W_out"))
    return g


@pytest.mark.parametrize("kind, carries, mean_zero, unproved", [
    ("injected", True, False, None), ("dropped", True, False, None), ("projected", False, True, None),
    ("dropped projection", False, True, None),
    ("zero", False, True, None), ("stream", False, False, "the stream evolves with depth"),
    ("buffer", True, False, "per-layer buffers e_shift")])
def test_a_write_splits_into_its_part_identical_in_every_block_and_a_mean_zero_rest(kind, carries, mean_zero, unproved):
    """`roles.write_means`: a tensor computed before the stream is read whole by every block, a dropout mask passes its
    mean, each block's own sign-symmetric draw (or a zero init) leaves its product mean zero; a per-layer buffer, whose
    values the graph does not hold, is read as the same in every block (the coherent upper bound: the attained init sum
    reads the buffers differing, and ln_f's division by the bound is stated); the stream itself is not shown either, and
    is stated. The buffered write's mean-zero part (W_l's) sits beside a per-layer buffer, which the parity reads as
    independent of W_l: stated, conservatively, though here the buffer only adds (`writes mean zero over depth`)."""
    g = _split_write(kind)
    op = g.tensors["res"].producer
    mean = roles.write_means(g, op)[id(op.inputs[1])]
    assert mean.carries == carries
    assert (op.output.name in roles.mean_zero_writes(g)) == mean_zero
    why = roles.unproved_writes(g).get("res")
    assert (why is None) == (unproved is None) and (unproved is None or unproved in why), why
    d = derive_for(g, ADAM)
    stated = [s.statement for s in d.stated if s.name == "writes mean zero over depth"]
    assert bool(stated) == (unproved is not None)
    buffered = kind == "buffer"
    assert roles.buffered_parts(g) == (["res"] if buffered else [])
    assert any(s.name == "per-layer buffers coincide" for s in d.stated) == buffered
    share = of(op).depth_share(op, d)
    assert (BUFFERS_DIFFER in share.init_reading) == buffered
    # the shifted input e_norm is the same in every block whatever the buffers hold: its coherent part stays attained
    assert not buffered or share.init == identical_share(op, d)


@pytest.mark.parametrize("kind", ["injected", "projected"])
def test_an_injected_input_adds_coherently_its_per_block_projection_does_not(kind):
    """At the multiplier L^-1/2: the input projected before the stream is written L times coherently, so its init
    shrinks until the sum attains the stream; each block's own projection is a CLT sum that attains it at unit init."""
    g = _split_write(kind, HALF)
    d = derive_for(g, ADAM)
    depth = g.tensors["res"].producer.attrs["depth"]
    assert d.forward["W_c"] + HALF + (depth if kind == "injected" else rules.init_gain(depth)) == d.forward["stream"]
    assert not d.issues


def test_a_dropped_out_input_keeps_its_mean_in_every_block():
    """A unit input under a fresh dropout mask per block keeps its mean: L coherent writes, held within the stream at
    the multiplier L^-1, refused at L^-1/2."""
    assert not derive_for(_split_write("dropped"), ADAM).issues
    with pytest.raises(DerivationError, match="'res' has imposed scale on input 1.*cannot be honoured"):
        derive_for(_split_write("dropped", HALF), ADAM)


@pytest.mark.parametrize("law, differs", [(None, False), ("const", False), ("normal", True), ("rescaled", True)])
def test_a_traced_init_law_decides_whether_a_gain_differs_across_blocks(law, differs):
    """A gain starts at its ones unless a traced module drew it otherwise (`Param.init_law`)."""
    g = Graph()
    if law is not None:
        g.init_laws["gate"] = law
    x = g.input("x", g.dim("d", width=1), encoding="dense")
    assert differs_at_init(g.gain(x, "gated", dims=(), param_name="gate").producer) == differs


def _reused_draw(kind: str) -> Graph:
    """A block write of a draw read by more than one op: a lookup of a table also read outside the block ("shared"), a
    random gain applied twice ("gain twice": g^2 has a mean), a matrix and its transpose ("transpose": E[A^T A c] = c)."""
    g = Graph()
    d, vocab = g.dim("d", width=1), g.dim("vocab")
    tokens = g.input("tokens", vocab)
    rows = g.linear(tokens, d, "E")
    h = g.stream(g.linear(g.input("x", g.dim("in"), encoding="dense"), d, "W_in"), "stream", depth=Mono.of(depth=1))
    rest = g.linear(g.norm(h, "ln", gain=False), d, "W")
    if kind == "shared":
        part = g.linear(tokens, d, "E_b", shared="E")
    elif kind == "gain twice":
        g.init_laws["gate"] = "normal"
        part = g.gain(g.gain(g.norm(rows, "e_norm", gain=False), "g1", dims=(), param_name="gate"), "g2", dims=(),
                      param_name="gate")
    else:
        part = g.linear(g.linear(g.norm(rows, "e_norm", gain=False), d, "A"), d, "A_t", shared="A",
                        parameter_transpose=True)
    h = g.residual(h, g.add(part, rest, "w"), "res", scale=Mono.of(depth=-1))
    g.loss(g.linear(g.norm(h, "ln_f"), vocab, "head", shared="E", scale=None))
    return g


@pytest.mark.parametrize("kind", ["shared", "gain twice", "transpose"])
def test_a_draw_read_by_more_than_one_op_is_not_read_as_mean_zero(kind):
    """A sign flip of a draw another op also reads need not negate the write: not mean zero, stated."""
    g = _reused_draw(kind)
    assert roles.mean_zero_writes(g) == [] and "res" in roles.unproved_writes(g)


def test_an_exactly_unit_stream_with_a_repeated_write_derives():
    """A unit stream (`Graph.require_unit`) whose write has a part identical in every block: one of its forward terms is
    unit."""
    g = _split_write("injected")
    g.require_unit(g.tensors["res"])
    d = derive_for(g, ADAM)
    assert d.forward["res"] == Mono() and not d.issues


@pytest.mark.parametrize("kind", ["table", "const bias", "kept bias", "tied bias", "tied bias, gain", "zero bias",
                                  "random bias"])
def test_a_term_identical_in_every_block_added_to_a_mean_zero_write_adds_coherently(kind):
    """A fixed table, or a bias of constant traced law or tied across depth (also before a gain), added in every block
    to each block's own projection: the added term is the same vector in every block, read coherently at its op's
    output scale (an upper bound, stated): held within the stream at L^-1, refused at L^-1/2. A zero or per-block
    random bias adds no such term; a kept law's (traced "rescaled") is unproved, stated."""
    def graph(scale):
        g = Graph()
        d = g.dim("d", width=1)
        h = g.stream(g.linear(g.input("x", g.dim("in"), encoding="dense"), d, "W_in"), "stream", depth=Mono.of(depth=1))
        rest = g.linear(g.norm(h, "ln", gain=False), d, "W")
        if kind == "table":
            w = g.offset(rest, "w", table="shift")
        else:
            g.init_laws["b"] = {"const bias": "const", "zero bias": "const", "kept bias": "rescaled"}.get(kind)
            w = g.bias(rest, "w", zero_init=kind == "zero bias", param_name="b")
            if kind.startswith("tied bias"):
                g.tie_depth("b")
            if kind.endswith("gain"):
                w = g.gain(w, "w_gain", dims=())
        g.loss(g.linear(g.norm(g.residual(h, w, "res", scale=scale), "ln_f"), g.dim("out"), "W_out"))
        return g
    g = graph(Mono.of(depth=-1))
    if kind == "kept bias":         # a kept law's per-block values are not known: neither identical nor mean zero
        assert roles.mean_zero_writes(g) == [] and "whose value differs per block" in roles.unproved_writes(g)["res"]
        return
    if kind.endswith(("zero bias", "random bias")):
        assert roles.mean_zero_writes(g) == ["res"] and not derive_for(graph(HALF), ADAM).issues
        return
    assert roles.mean_zero_writes(g) == [] and "adds a term identical in every block" in roles.unproved_writes(g)["res"]
    assert not derive_for(g, ADAM).issues
    with pytest.raises(DerivationError, match="'res' has imposed scale on input 1.*cannot be honoured"):
        derive_for(graph(HALF), ADAM)


def test_a_hyper_residual_reads_its_branchs_identical_part_coherently():
    """A hyper-residual branch adding the stream's input (computed before it) to each block's MLP: its write's identical
    part is summed coherently in the forward and in the blocks' share, and its per-block write weights are stated."""
    g = Graph()
    vocab, d, n, d_ff = g.dim("vocab"), g.dim("d", width=1), g.dim("n"), g.dim("d_ff", width=1)
    x = g.linear(g.input("tokens", vocab), d, "embed")
    h = g.stream(g.expand(x, (n, d), "copies", new=(0,)), "stream", depth=Mono.of(depth=1))
    c = g.act(g.bias(g.linear(x, (n,), "W_post"), "S_post", zero_init=True), "sigmoid", name="C")
    b = g.sinkhorn(g.bias(g.linear(x, (n, n), "W_res"), "S_res", zero_init=True), n, n, "B")
    branch = g.add(x, g.linear(g.act(g.linear(x, d_ff, "W_up"), "relu", name="act"), d, "W_down"), "w")
    h = g.hyper_residual(h, b, c, branch, "res", scale=Mono.of(depth=-1))
    pre = g.act(g.bias(g.linear(g.norm(h, "xf", gain=False), (n,), "W_head_pre"), "S_head_pre", zero_init=True),
                "sigmoid", name="head_pre")
    g.loss(g.linear(g.norm(g.mix(pre, h, n, "collapse"), "ln_f"), vocab, "head"))
    d = derive_for(g, ADAM)
    op = g.tensors["res"].producer
    share = of(op).depth_share(op, d)
    clt = d.forward["W_down"] + Mono.of(depth=-1) + rules.init_gain(op.attrs["depth"])
    assert share.init_reading == IDENTICAL_PART and not share.init.le(clt)
    assert "weighs its writes by inputs that differ per block" in roles.unproved_writes(g)["res"]


def _drawn_parameters(law, init_law):
    """The stored gain, norm gain and normalised residual step of a GraphModel built at ``init_law``, their traced law
    ``law`` (None: none)."""
    import torch
    from tensor_engine import parameterize
    from tensor_engine.torch_model import AxisRatios, GraphModel, Shape
    g = Graph()
    d = g.dim("d", width=1)
    if law is not None:
        g.init_laws.update(gate=law, ln=law, step=law)
    h = g.stream(g.linear(g.input("x", g.dim("in"), encoding="dense"), d, "W_in"), "st", depth=Mono.of(depth=1))
    h = g.residual(h, g.gain(g.norm(h, "ln"), "a", dims=(d,), param_name="gate"), "r", normalized="step")
    g.loss(g.linear(g.norm(h, "ln_f", gain=False), g.dim("out"), "W_out"))
    derivation = derive_for(g, ADAM)
    torch.manual_seed(0)
    model = GraphModel(g, derivation, parameterize(derivation, ADAM),
                       Shape({"in": 4, "d": 16, "out": 4}, AxisRatios({"width": 256}), {"st": 1}), init_law=init_law)
    return g, {name: model.params[GraphModel.key(name, 0)].detach().flatten() for name in ("gate", "ln", "step")}


@pytest.mark.parametrize("law, init_law", [(None, "gaussian"), ("normal", "gaussian"), ("normal", "uniform"),
                                           ("normal", "orthogonal")])
def test_a_traced_normal_law_draws_a_constant_parameter_at_init(law, init_law):
    """Through `GraphModel`: a gain, a norm's gain and a normalised residual's step start at one value, or, under a
    traced "normal" law, are drawn from the selected init law at that value's RMS (kurtosis 3 Gaussian, 9/5 uniform;
    an orthogonal draw is a random direction), as `differs_at_init` reads them."""
    from tensor_engine.init_law import ENTRY_KURTOSIS, InitLaw
    g, params = _drawn_parameters(law, init_law)
    _, constant = _drawn_parameters(None, init_law)
    tests = 3 * len(params)                             # mean, rms and kurtosis of each parameter
    for name, p in params.items():
        op = next(o for o in g.ops if o.param is not None and o.param.name == name)
        assert differs_at_init(op) == (law == "normal")
        if law is None:
            assert (p == p[0]).all()
            continue
        assert abs(p.mean()) < bands.mean(p.double().numpy(), tests=tests)
        if InitLaw(init_law) == InitLaw.ORTHOGONAL:     # one random direction: its norm is exactly the scale's
            assert abs(p.norm() / (constant[name][0] * len(p) ** 0.5) - 1) < 1e-4, name
        else:
            entry = ENTRY_KURTOSIS[InitLaw(init_law)]
            # the mean square of iid entries about the known mean 0: its exact law (chi^2_n / n for a Gaussian)
            n = len(p)
            low, high = (bands.uniform_mean_square(n, tests) if InitLaw(init_law) == InitLaw.UNIFORM
                         else bands.variance_ratio(n + 1, tests))
            assert low <= p.pow(2).mean() / constant[name][0] ** 2 <= high, name
            standard = ((p - p.mean()) / p.std(unbiased=False)).double()
            kurtosis = standard.pow(4).mean().item()
            influence = standard.pow(4) - 2 * kurtosis * standard.pow(2) + kurtosis    # the kurtosis' delta-method draws
            assert abs(kurtosis - entry) < bands.mean(influence, tests), (name, kurtosis)


def test_a_drawn_gain_refuses_the_readings_of_a_known_value():
    """First-step coefficients read a gain as a known value, and a norm with a drawn gain has no Gaussian law (an
    independent Gaussian gain times a normalised Gaussian has kurtosis 9), only a steady mean square."""
    g = Graph()
    g.init_laws.update(gate="normal", ln="normal")
    x = g.input("x", g.dim("d", width=1), encoding="dense")
    for op in (g.gain(x, "a", dims=(), param_name="gate").producer, g.norm(x, "ln").producer):
        with pytest.raises(DerivationError, match="random draw at init, read as a known value"):
            of(op).first_step(op, None, None, None)
    from types import SimpleNamespace
    norm = g.tensors["ln"].producer
    assert of(norm).law(norm, ["gaussian"], SimpleNamespace()) == "steady"       # not Gaussian: a scale mixture


@pytest.mark.parametrize("again", [True, False])
def test_a_random_bias_read_again_leaves_no_mean_zero_certificate(again):
    """(A x + b) * g with b a per-block random bias and g = b read again: its mean given the earlier blocks is E[b^2],
    not zero, so b is a source of its own (`provenance.reread_params`) and the write is stated; with g a draw of its
    own the product is odd under A's flip and mean zero."""
    g = Graph()
    d = g.dim("d", width=1)
    h = g.stream(g.linear(g.input("x", g.dim("in"), encoding="dense"), d, "W_in"), "stream", depth=Mono.of(depth=1))
    t = g.bias(g.linear(g.norm(h, "ln", gain=False), d, "A"), "t", zero_init=False, param_name="b")
    if not again:
        g.init_laws["g"] = "normal"
    w = g.gain(t, "w", dims=(d,), param_name="b" if again else "g")
    g.loss(g.linear(g.norm(g.residual(h, w, "res", scale=Mono.of(depth=-1)), "ln_f"), g.dim("out"), "W_out"))
    assert (roles.mean_zero_writes(g) == ["res"]) != again
    assert ("bias t reads b, whose value differs per block" in roles.unproved_writes(g).get("res", "")) == again


def test_a_bias_read_by_two_uses_makes_their_contraction_coherent():
    """contract(A n + b, C n + b) over a growing dim sums b_i^2: coherent (LLN), not the CLT sum of odd operands."""
    from tensor_engine.provenance import init_coherence
    g = Graph()
    d = g.dim("d", width=1)
    n = g.input("n", g.dim("in"), encoding="dense")
    a = g.bias(g.linear(n, d, "A"), "a", zero_init=False, param_name="b")
    c = g.bias(g.linear(n, d, "C"), "c", zero_init=False, param_name="b")
    g.loss(g.contract(a, c, (d,), "s"))
    (found,) = init_coherence(g)
    assert found.coherent == found.over and found.reason == "operands share b"
    a.producer.param.zero_init = True           # a zero b: the operands are odd under A and C
    (found,) = init_coherence(g)
    assert not found.coherent

@pytest.mark.parametrize("law", [None, "normal"])
def test_own_rows_refuse_a_gain_of_unknown_value_on_their_path(law):
    """A tied use's own rows read through a gain: a constant gain's ones are a known coefficient; a drawn one's sum over
    the rows is a CLT sum, not the coherent one, so `own_rows` has no rule there."""
    from tensor_engine import provenance
    from tensor_engine.own_rows import own_rows
    g = Graph()
    hidden, code = g.dim("hidden", width=1), g.dim("code")
    if law is not None:
        g.init_laws["gg"] = law
    a = g.gain(g.linear(g.linear(g.input("x", g.dim("in")), code, "V1"), hidden, "Wt"), "ga", dims=(hidden,),
               param_name="gg")
    g.loss(g.linear(a, code, "Wf", shared="Wt"))
    missing = own_rows(g, provenance.init_provenance(g))["Wf"].missing
    assert (missing is not None and "gg is a random draw at init" in missing) == (law == "normal")


def test_slices_of_a_reread_bias_are_read_coherently_as_a_bound():
    """`nn.MultiheadAttention` with a random packed `in_proj_bias`: its q, k and v uses each add all of it before
    slicing, so its entries are read again and it is a source of its own, and the scores' contraction is read coherent
    (an upper bound: the slices read apart entries; a joint flip of apart sources is not modelled). PyTorch's zero
    `in_proj_bias` is untouched. Pins the conservative choice."""
    import torch
    from torch import nn
    from tensor_engine import trace
    from tensor_engine.provenance import init_coherence, reread_params

    class Net(nn.Module):
        def __init__(self, w, random):
            super().__init__()
            self.inp, self.out = nn.Linear(8, w), nn.Linear(w, 4)
            self.attn = nn.MultiheadAttention(w, 4, batch_first=True)
            if random:
                nn.init.normal_(self.attn.in_proj_bias)

        def forward(self, x):
            h = self.inp(x)
            return self.out(self.attn(h, h, h, need_weights=False)[0])

    for random in (False, True):
        torch.manual_seed(0)
        g = trace(lambda w: Net(w, random), lambda m: (torch.randn(4, 3, 8),), (16, 32), {"x": "BTF"},
                  check=False).graph
        scores = next(c for c in init_coherence(g) if c.op.endswith("scores"))
        assert "attn.in_proj_bias" in reread_params(g) and (scores.coherent == scores.over) == random


def test_an_evaluation_of_buffered_writes_states_their_attainment_premise():
    """`evaluate` keeps the buffered writes' coherent bound (its `NotMaximal`) and, unable to see which readings take
    it as attained, states `per-layer buffers coincide`, as the derivation does."""
    from tensor_engine.solve import evaluate
    d = derive_for(_buffered_branch(), ADAM)
    e = evaluate(d.graph, d.scales, d.assumptions, d.evaluated_factors)
    assert any(isinstance(i, NotMaximal) and "read as coinciding" in i for i in e.issues)
    assert "per-layer buffers coincide" in {s.name for s in d.stated} & {s.name for s in e.stated}


SHARED = {"bias": "b", "gain": "s", "conditioned": "s", "scalar": "s"}     # kind -> the parameter shared across depth
SHARED_DEPTHS = (2, 4, 8, 16)
SHARED_STEPS = 2        # Adam steps of the trained weights before the trained reading is measured
SHARED_LR = 1e-2        # their base lr (at 1 the readout's and embedding's steps decorrelate the shared cotangent)
# kind, frozen weights, zero-init weights -> (identical copies, a training-built common part): s is odd in W_l (or zero
# with a zero-init W_l), so only the training of what the layer computes s's input from (W_l, the norm's gain ln, a
# per-layer gain a after W_l) builds a part common to the layers; a scalar a shared across depth ("scalar") does not
# (its update sums every layer's); the readout's moves only the cotangent they share
SHARED_CASES = {("bias", (), ()): (True, False), ("bias", ("W",), ()): (True, False),
                ("bias", ("head",), ()): (True, False), ("bias", (), ("W",)): (True, False),
                ("gain", (), ()): (False, True), ("gain", ("W",), ()): (False, True),
                ("gain", ("W", "ln"), ()): (False, False), ("gain", ("head",), ()): (False, True),
                ("gain", (), ("W",)): (False, True), ("conditioned", ("W", "ln"), ()): (False, True),
                ("conditioned", ("W", "ln", "a"), ()): (False, False), ("scalar", ("W", "ln"), ()): (False, False)}


def _shared_parameter_stack(kind: str, tied: bool = True, frozen: tuple[str, ...] = (),
                            zero: tuple[str, ...] = ()) -> Graph:
    """h + L^-1 (W_l norm(h) + b) ("bias": b added on the identity path), h + L^-1 s * W_l norm(h) ("gain": s
    multiplying the layer's own projection) or h + L^-1 s * a_l * W_l norm(h) ("conditioned": a_l the layer's own gain,
    at one; "scalar": a one scalar shared across depth), each layer's W_l, a_l and norm gain ln its own, b or s shared
    across depth where ``tied``, ``frozen`` held at their init, ``zero`` initialised at zero."""
    g = Graph()
    vocab, d = g.dim("vocab"), g.dim("d", width=1)
    h = g.stream(g.linear(g.input("tokens", vocab), d, "embed"), "stream", depth=Mono.of(depth=1))
    u = g.linear(g.norm(h, "ln"), d, "W")
    if kind in ("conditioned", "scalar"):
        u = g.gain(u, "a", (d,) if kind == "conditioned" else ())
    h = g.residual(h, g.bias(u, "b") if kind == "bias" else g.gain(u, "s", (d,)), "res", scale=Mono.of(depth=-1))
    g.loss(g.linear(g.norm(h, "ln_f"), vocab, "head"), CROSS_ENTROPY)
    if tied:
        g.tie_depth(SHARED[kind])
    if kind == "scalar":
        g.tie_depth("a")
    g.freeze(*frozen)
    for name in zero:
        g.params[name].zero_init = True
    return g


def _at_scale(graph: Graph, scale: GradientScale):
    return derive_for(graph, ADAM, Assumptions(gradient_scale=scale))


def _shared_gain(kind: str, frozen: tuple[str, ...], zero: tuple[str, ...], scale: GradientScale) -> Mono:
    """The engine's gain of the shared parameter's gradient sum over depth at ``scale`` (`solve._tied_gradient_gains`)."""
    from tensor_engine.solve import _tied_gradient_gains
    g = _shared_parameter_stack(kind, frozen=frozen, zero=zero)
    return _tied_gradient_gains(g, _at_scale(g, scale).assumptions)[SHARED[kind]]


@pytest.mark.parametrize("kind, frozen, zero", list(SHARED_CASES))
def test_a_shared_parameters_gradient_adds_over_depth_as_its_copies_do(kind, frozen, zero):
    """b's use reads no input and its write reaches the stream unweighted, so every layer's contribution is the stream's
    cotangent, which the identity path carries alike to every write: identical copies, coherent (L). s multiplies each
    layer's own projection, odd in W_l: mean zero at init, a CLT sum (sqrt L), and at the training scale too unless a
    parameter of the layer's own it is computed from trains (W_l, ln, a_l), whose update, built from the cotangent the
    layers share, gives them a common part (coherent); a zero-init W_l likewise, its value being that update; a scalar
    shared across depth does not. The coherent reading is an upper bound, stated on the shared parameter. The gain is
    the shared gradient's over one layer's (the untied graph's)."""
    from tensor_engine import provenance
    from tensor_engine.exponents import mono_max
    from tensor_engine.solve import unattained_paths
    identical, common = SHARED_CASES[kind, frozen, zero]
    tied, untied = _shared_parameter_stack(kind, frozen=frozen, zero=zero), _shared_parameter_stack(kind, False, frozen,
                                                                                                    zero)
    (c, updates), = [(c, u) for c, u in provenance.depth_copy_sums(tied) if c.site == SHARED[kind]]
    assert (c.site, c.identical, c.common, c.bound, updates) == (SHARED[kind], identical, common, None, ("res",))
    for scale in GradientScale:
        bounded = common and scale == GradientScale.TRAINING      # coherent, an upper bound on the common part
        how = "aligned" if identical or bounded else "independent"
        d, u = _at_scale(tied, scale), _at_scale(untied, scale)
        assert _shared_gain(kind, frozen, zero, scale) == mono_max(rules.sum_gains(Mono.of(depth=1), how))
        own = {s.name for s in d.param_stated.get(SHARED[kind], ())}
        assert (f"common part of depth copies at {SHARED[kind]}" in own) == bounded
        assert (SHARED[kind] in unattained_paths(tied, d.assumptions, set()).uses) == bounded     # one-sided
        assert d.params[SHARED[kind]].grad == u.params[SHARED[kind]].grad + _shared_gain(kind, frozen, zero, scale)


def _tied_source_stack(order: str) -> Graph:
    """h + L^-1 (shared s and a) W_l norm(h), W_l and ln frozen: "before": s * (a * u), "after": a * (s * u) (a a scalar
    shared across depth), "matrix": s * (A u) (A a matrix shared across depth)."""
    g = Graph()
    vocab, d = g.dim("vocab"), g.dim("d", width=1)
    h = g.stream(g.linear(g.input("tokens", vocab), d, "embed"), "stream", depth=Mono.of(depth=1))
    u = g.linear(g.norm(h, "ln"), d, "W")
    if order == "after":
        written = g.gain(g.gain(u, "s", (d,)), "a", ())
    else:
        written = g.gain(g.gain(u, "a", ()) if order == "before" else g.linear(u, d, "A"), "s", (d,))
    g.loss(g.linear(g.norm(g.residual(h, written, "res", scale=Mono.of(depth=-1)), "ln_f"), vocab, "head"))
    g.tie_depth("s", "A" if order == "matrix" else "a")
    g.freeze("W", "ln")
    return g


@pytest.mark.parametrize("order, optimizer", [("before", "ADAM"), ("before", "SGD"), ("after", "ADAM"), ("after", "SGD"),
                                              ("matrix", "SHAMPOO2"), ("matrix", "SGD")])
def test_a_depth_tied_source_is_decided_by_its_steps_gradient_degree(order, optimizer):
    """A source shared across depth sums every layer's contributions S into its update, of gradient degree e: the part
    it builds over the layers is ~ S^(e+1) ~ L^((e+1)/2), at most the CLT sum's for e <= 0 (Adam's 0, SHAMPOO2's -1
    on a matrix: stated on s with the degree), coherent for SGD's 1 (s not derived), whichever side of s it sits."""
    from tensor_engine import calculus
    from tensor_engine.assumptions import NotDerived
    from tensor_engine.solve import param_geometry
    g, opt = _tied_source_stack(order), getattr(calculus, optimizer)
    source = "A" if order == "matrix" else "a"
    degree = opt.homogeneity_for(g.params[source], param_geometry(g)[source]).gradient
    assert degree == {"ADAM": 0, "SHAMPOO2": -1, "SGD": 1}[optimizer]      # the cases cover e = 0, e < 0, e > 0
    refused = degree > 0
    d = derive_for(g, opt, Assumptions(gradient_scale=GradientScale.TRAINING))
    stated = [s.statement for s in d.param_stated["s"] if s.name == "depth-tied source of degree at most 0 at s"]
    unresolved = [i.params for i in d.issues if isinstance(i, NotDerived) and f"depth-tied {source} " in i]
    assert (unresolved, stated == []) == (([("s",)], True) if refused else ([], False))
    assert refused or f"{source} (gradient degree {degree})" in stated[0]


def test_a_trainable_gain_after_the_shared_one_makes_its_depth_sum_a_stated_bound():
    """h + L^-1 a_l * (s * W_l norm(h)): s's contributions reach the write through a_l, trained per layer, so their
    Jacobian differs per block: neither identical nor shown mean zero, read coherent as a stated bound at either
    gradient scale (never a silent CLT sum)."""
    from tensor_engine import provenance
    g = Graph()
    vocab, d = g.dim("vocab"), g.dim("d", width=1)
    h = g.stream(g.linear(g.input("tokens", vocab), d, "embed"), "stream", depth=Mono.of(depth=1))
    u = g.gain(g.gain(g.linear(g.norm(h, "ln"), d, "W"), "s", (d,)), "a", (d,))
    g.loss(g.linear(g.norm(g.residual(h, u, "res", scale=Mono.of(depth=-1)), "ln_f"), vocab, "head"))
    g.tie_depth("s")
    g.freeze("W")
    (c, _), = provenance.depth_copy_sums(g)
    assert "gain a's Jacobian reads values that differ per block" in c.bound and not c.identical
    for scale in GradientScale:
        assert "coherent copies at s" in {s.name for s in _at_scale(g, scale).param_stated["s"]}


def test_a_shared_gain_reading_the_stream_is_read_coherent_as_a_bound_and_stated():
    """h + L^-1 (s * norm(h) + W_l norm(h)): s's contributions read the normalised stream, which evolves with depth, so
    they are neither identical in every layer nor mean zero: read coherent at either scale, an upper bound, its use's
    gradient unattained, and s's own stated premises say its gradient and the eps sized from it rest on that bound."""
    from tensor_engine.exponents import mono_max
    from tensor_engine.provenance import BOUND_ERRS
    from tensor_engine.solve import _tied_gradient_gains, unattained_paths
    g = Graph()
    vocab, d = g.dim("vocab"), g.dim("d", width=1)
    h = g.stream(g.linear(g.input("tokens", vocab), d, "embed"), "stream", depth=Mono.of(depth=1))
    x = g.norm(h, "ln")
    h = g.residual(h, g.add(g.gain(x, "s", (d,)), g.linear(x, d, "W"), "w"), "res", scale=Mono.of(depth=-1))
    g.loss(g.linear(g.norm(h, "ln_f"), vocab, "head"))
    g.tie_depth("s")
    for scale in GradientScale:
        derived = _at_scale(g, scale)
        assert _tied_gradient_gains(g, derived.assumptions)["s"] == mono_max(rules.sum_gains(Mono.of(depth=1),
                                                                                            "aligned"))
        (stated,) = [s.statement for s in derived.stated if s.name == "coherent copies at s"]
        assert "an upper bound" in stated and "evolves with depth" in stated and BOUND_ERRS in stated
        assert "coherent copies at s" in {s.name for s in derived.param_stated["s"]}
        assert "s" in unattained_paths(g, derived.assumptions, set()).uses


@functools.cache
def _shared_executor(kind: str, frozen: tuple[str, ...], zero: tuple[str, ...]):
    from tensor_engine import parameterize
    graph = _shared_parameter_stack(kind, frozen=frozen, zero=zero)
    d = derive_for(graph, ADAM)
    return graph, d, parameterize(d, ADAM)


def _shared_contribution_gains(kind: str, frozen: tuple[str, ...], zero: tuple[str, ...], depth: int,
                               seed: int) -> list[float]:
    """On the executor (`GraphModel`, `EngineOptimizer` at the derived rules), the tied stack with b's or s's lr held
    at zero: |its gradient| (checked to be the sum of the L layers' contributions, read off each layer's recorded use)
    over the RMS of those contributions, at init and after `SHARED_STEPS` Adam steps of the trained weights."""
    import torch
    from tensor_engine.torch_model import GraphModel, Shape, param_groups
    from tensor_engine.torch_optim import EngineOptimizer
    from tensor_engine.validate import BASE_EPS, DEFAULT_BETAS, _classes, _inputs, _ratios, mean_loss
    graph, d, rules_ = _shared_executor(kind, frozen, zero)
    use = graph.tensors[SHARED[kind]].producer
    torch.manual_seed(seed)
    shape = Shape({"vocab": 32, "d": 256}, _ratios("depth", depth / SHARED_DEPTHS[0]), {"stream": SHARED_DEPTHS[0]})
    model = GraphModel(graph, d, rules_, shape)
    groups = param_groups(model, SHARED_LR, BASE_EPS, optimizer=ADAM, base_betas=DEFAULT_BETAS)
    for group in groups:
        group["lr"] *= group["name"].rsplit("__", 1)[0] != SHARED[kind]
    opt = EngineOptimizer(groups)
    inputs, targets = _inputs(graph, shape, 4, 8), torch.randint(0, _classes(graph, shape), (4, 8))
    out = []
    for _ in range(SHARED_STEPS + 1):
        opt.zero_grad()
        logits, rec = model(None, record=True, retain_grad=True, inputs=inputs)
        mean_loss(graph, logits, targets, 4).backward()
        parts = []
        for layer, y in enumerate(rec[use.output.name]):
            g = y.grad if kind == "bias" else y.grad * rec[use.inputs[0].name][layer]
            parts.append(g.detach().reshape(-1, g.shape[-1]).sum(0))
        parts = torch.stack(parts)
        assert torch.allclose(parts.sum(0), model.params[SHARED[kind] + "__0"].grad.flatten(), rtol=1e-4, atol=1e-7)
        out.append(float(parts.sum(0).norm() / parts.norm(dim=1).pow(2).mean().sqrt()))
        opt.step()
    return [out[0], out[-1]]


@pytest.mark.parametrize("kind, frozen, zero", list(SHARED_CASES))
def test_measured_shared_parameter_gradient_gains_are_the_derived_ones(kind, frozen, zero):
    """The shared parameter's gradient over one layer's contribution at L = 2 .. 16, at init and after training steps.
    Where the engine's gain at that gradient scale is exact (identical copies, or a CLT sum) the last slope along depth
    passes the conformance gate at it (`validate.gate` at its finite-size allowance: a coherent sum is L (1 - O(1/L))),
    rejects the competing reading with power and resolves the two (`Mean.resolves`: a mixture between them fails).
    Where it is the coherent upper bound on a training-built common part (`CopySum.common`), the slope, its band within
    the allowance (`Mean.narrow`), lies between the CLT sum, which that part adds to, and the bound: the part's size is
    not derived (a per-layer gain's, eta |G| against the CLT part's L^-1/2 |G|, overtakes it
    only at L ~ eta^-2). A gain behind a zero-init W_l has an exactly zero gradient at init: its trained reading alone
    is measured."""
    from tensor_engine.exponents import mono_max
    from tensor_engine.validate import SMALL_SIZES, Check, gate
    from tensor_engine.provenance import depth_copy_sums
    copies, = [c for c, _ in depth_copy_sums(_shared_executor(kind, frozen, zero)[0]) if c.site == SHARED[kind]]
    runs = [[[_shared_contribution_gains(kind, frozen, zero, depth, SEEDS_PER_SET * k + s)
              for s in range(SEEDS_PER_SET)] for depth in SHARED_DEPTHS] for k in range(SETS)]
    for i, scale in enumerate((GradientScale.INIT, GradientScale.TRAINING)):
        if scale == GradientScale.INIT and kind == "gain" and zero:
            continue
        curves = [[sum(seed[i] for seed in at) / SEEDS_PER_SET for at in run] for run in runs]
        last = slope_null.windows(curves, SHARED_DEPTHS)[-1]
        derived = float(_shared_gain(kind, frozen, zero, scale).get("depth"))
        other, = {float(mono_max(rules.sum_gains(Mono.of(depth=1), how)).get("depth"))
                  for how in ("aligned", "independent")} - {derived}
        if scale == GradientScale.TRAINING and copies.common:      # between the CLT sum and its coherent bound
            assert last.narrow().value - last.band <= derived and last.value + last.band >= other, (last, derived)
            continue
        assert last.rejects(other, at=derived) and last.resolves(derived, other), (scale, last, derived, other)
        assert gate([Check(slope_null.SLOPE, "gain", derived, last.value, last.se, round(last.df) + 1)],
                    SMALL_SIZES) == ([], []), (scale, last, derived)


def _act_write(fn: str, projected: bool, **params) -> Graph:
    """x + act(W x) written into the stream at a unit multiplier, or x + V act(W x) (``projected``)."""
    g = Graph()
    d = g.dim("d", width=1)
    h = g.stream(g.linear(g.input("x", g.dim("in"), encoding="dense"), d, "W_in"), "stream", depth=Mono.of(depth=1))
    w = g.act(g.linear(h, d, "W"), fn, name="act", **params)
    h = g.residual(h, g.linear(w, d, "V") if projected else w, "res", scale=Mono())
    g.loss(g.linear(h, g.dim("out"), "head"))
    return g


def _refuted_writes(g: Graph) -> list[str]:
    """The stream updates read as possibly mean zero over depth (`roles.unproved_writes`) for a summed write whose
    producer has a derived mean on its centred inputs (`Primitive.centred_mean`): a premise the engine refutes."""
    out = []
    for name, why in roles.unproved_writes(g).items():
        op = g.tensors[name].producer
        means = roles.write_means(g, op)
        for i in roles.summed_writes(op):
            p = op.inputs[i].producer
            if (p is not None and of(p).centred_mean(p) is not None and p.output.name in why
                    and all(means.get(id(t)) == roles.ZERO_MEAN for t in p.inputs)):
                out.append(name)
    return out


@pytest.mark.parametrize("fn, params", [("relu", {}), ("abs", {}), ("leaky_relu", {"negative_slope": 0.1})])
@pytest.mark.parametrize("desiderata", [("non_lazy", "nondegenerate"), ("nondegenerate",)])
def test_a_bare_homogeneous_write_adds_its_mean_coherently(fn, params, desiderata):
    """relu(W x) written straight into the stream at a unit multiplier has a positive mean in every block
    (claims.ACT_HOMOGENEOUS_MEAN: (phi(1) + phi(-1)) sqrt(v / 2 pi)), so its L writes add coherently and W's init is
    L^-1 (was L^-1/2, under which the stream grows like cosh(sqrt(L / 2 pi))), with or without the non-laziness
    desideratum; nothing about its mean is stated. A V after it is odd in V: still a CLT sum. (The executed counterpart:
    test_module_conformance's ReluStack depth sweep.)"""
    for projected in (False, True):
        g = _act_write(fn, projected, **params)
        d = derive_for(g, ADAM, Assumptions(desiderata=desiderata))
        assert roles.unproved_writes(g) == {} and _refuted_writes(g) == []
        assert (roles.mean_zero_writes(g) == ["res"]) == projected
        assert "writes mean zero over depth" not in [s.name for s in d.stated]
    init = parameterize(derive_for(_act_write(fn, False, **params), ADAM, Assumptions(desiderata=desiderata)),
                        ADAM)["W"].init_std
    assert init.get("depth") == -1, init


def test_the_engine_never_states_a_mean_it_refutes():
    """A bare relu or abs write is read by its mean, not stated mean zero; gelu's mean is derived only at a Theta(1)
    input, so its write stays stated. A layer norm after the relu, directly or past an entrywise op, may centre the
    mean, and two means meeting may cancel (relu(z) - abs(z) / 2 = z / 2): read coherently, an upper bound, and
    stated as one."""
    graphs = [_act_write(fn, False) for fn in ("relu", "abs", "gelu")]
    assert [_refuted_writes(g) for g in graphs] == [[]] * len(graphs)
    assert list(roles.unproved_writes(graphs[2])) == ["res"]
    for between in ("", "scale", "cancel"):
        g = Graph()
        d = g.dim("d", width=1)
        h = g.stream(g.linear(g.input("x", g.dim("in"), encoding="dense"), d, "W_in"), "stream",
                     depth=Mono.of(depth=1))
        w = g.act(g.linear(h, d, "W"), "relu", name="act")
        if between == "scale":
            w = g.scale(w, Mono(), "half")
        elif between == "cancel":       # relu(z) - abs(z) / 2 = z / 2: mean zero
            w = g.add(w, g.scale(g.act(w.producer.inputs[0], "abs", name="abs"), Mono(), "half", base_factor=-0.5), "w")
        h = g.residual(h, w if between == "cancel" else g.norm(w, "ln", kind="layer"), "res", scale=Mono())
        g.loss(g.linear(h, g.dim("out"), "head"))
        assert "carries act's mean as unchanged, an upper bound" in roles.unproved_writes(g)["res"], between
        assert "writes mean zero over depth" in [s.name for s in derive_for(g, ADAM).stated]
