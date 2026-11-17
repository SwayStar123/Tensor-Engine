"""`solve._check_depth_feedback`: a block's feedback into its stream's gradient compounds over the L blocks, so the
stream gradient's fixed point (one block's feedback per sweep) must hold with that feedback summed over them."""
from dataclasses import replace
from fractions import Fraction

import pytest

from tensor_engine import SGD, Mono, derive, roles, solve
from tensor_engine.assumptions import DEPTH_COHERENCE
from tensor_engine.exponents import ONE
from tensor_engine.model_zoo.models import deep_transformer, prenorm_mlp_stack
from tensor_engine.primitives.hyper_residual import conformance_graph
from tensor_engine.rules import Channel

CHECK = "gradient holds over depth"
HALF = Mono.of(depth="-1/2")


def _depth_issues(scale: Mono, tied: bool, channel: Channel | None) -> list[str]:
    """The depth check's issues on the ReLU stack of `prenorm_mlp_stack` with branch multiplier ``scale``, its gradients
    read at unit activations (a stream whose scale does not grow with depth) with the scales of its alpha = 1/2
    derivation: one block's feedback is then ``scale``. ``channel``: the change the stream carries (None: none).
    ``tied``: its writes read as one vector over depth (`Assumptions.depth_tied`)."""
    base = derive(prenorm_mlp_stack(branch_scale=HALF))
    graph = prenorm_mlp_stack(branch_scale=scale)
    assumptions = solve.resolve_assumptions(graph, replace(base.assumptions, depth_tied=("res",) if tied else ()))
    ctx = solve._EvalContext(graph, assumptions, base.evaluated_factors)
    ctx.streams = {start: ({} if channel is None else {channel: ONE}) for start in roles.blocks(graph)}
    solve._backward(graph, {t: ONE for t in graph.tensors.values()}, base.scales, ctx)
    assert ctx.settled         # the per-block fixed point settles: every gain below is at most 1
    return [issue for issue in ctx.issues if CHECK in issue]


@pytest.mark.parametrize("alpha", ["1/4", "1/2", "3/4", "1"])
@pytest.mark.parametrize("tied", [False, True])
@pytest.mark.parametrize("channel", [Channel.PROP, Channel.PROP_GROWN, None], ids=str)
def test_a_feedback_the_blocks_compound_fails_the_depth_check(alpha, tied, channel):
    """Each block feeds back c = L^-alpha; the fixed point settles for every alpha >= 0, the unrolled stack only where
    c L (coherent) or c^2 L (independent) stays bounded: alpha >= 1, or alpha >= 1/2. The feedback is the transposed
    propagated change (`rules.depth_coherence`): coherent through tied blocks, or through grown maps only (the stream
    carries a grown-map change and no init-map one); through untied init maps (an init-map change, or none: a frozen
    stack) independent."""
    coherent = tied or channel == Channel.PROP_GROWN
    compounds = Fraction(alpha) < (1 if coherent else Fraction(1, 2))
    issues = _depth_issues(Mono.of(depth=f"-{alpha}"), tied, channel)
    assert bool(issues) == compounds, issues


def test_a_frozen_random_stack_derives_with_its_feedback_read_independently():
    """Only the readout trained: no change enters the stream, its blocks' feedback runs through their random init maps."""
    graph = prenorm_mlp_stack()
    for name in ("W_e", "W_a", "W_b"):
        graph.params[name].trainable = False
    assert not [i for i in derive(graph, optimizer=SGD).issues if CHECK in i]


def test_alpha_half_derives_with_its_feedback_read_independently():
    """Depth-muP's alpha = 1/2 feeds back L^-1/2 per block: within the independent sum, stated as `DEPTH_COHERENCE`."""
    d = derive(deep_transformer(branch_scale=HALF), init_independent_of=("depth",))
    assert d.settled and not [i for i in d.issues if CHECK in i] and DEPTH_COHERENCE in d.stated


def test_a_training_state_read_without_copy_symmetry_is_refused_where_its_feedback_compounds():
    """Conservative by construction: the multi-stream residual's training-state reading (`solve.state`, onset's) reads no
    copy symmetry, so through the mixing gates' logits each block feeds back the whole stream gradient, which the L
    blocks would compound; the state is refused rather than read at a fixed point its own reading does not support
    (executed, the stack's stream gradient stays flat: findings 2026-11-17, todo O18 b). The evaluation with copy
    symmetry centres that path and passes."""
    d = derive(conformance_graph())
    assert not [i for i in d.issues if CHECK in i]
    with pytest.raises(solve.InvalidState, match=f"stream's {CHECK}"):
        solve.state(d, d.scales, d.assumptions)
