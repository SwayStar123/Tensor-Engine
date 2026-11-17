"""`solve._check_depth_feedback`: a block's feedback into its stream's gradient compounds over the L blocks, so the
stream gradient's fixed point (one block's feedback per sweep) must hold with that feedback summed over them."""
from dataclasses import replace

import pytest

from tensor_engine import Mono, derive, solve
from tensor_engine.assumptions import DEPTH_COHERENCE
from tensor_engine.exponents import ONE
from tensor_engine.model_zoo.models import deep_transformer, prenorm_mlp_stack
from tensor_engine.primitives.hyper_residual import conformance_graph

CHECK = "gradient holds over depth"
HALF = Mono.of(depth="-1/2")


def _depth_issues(scale: Mono, tied: bool) -> list[str]:
    """The depth check's issues of a pre-norm ReLU stack whose branch multiplier is ``scale``, its gradients read at unit
    activations with the scales of its alpha = 1/2 derivation: one block's feedback is then ``scale`` (W_b^T at unit
    gain), each block read once. ``tied``: its writes read as one vector over depth (`Assumptions.depth_tied`)."""
    base = derive(prenorm_mlp_stack(branch_scale=HALF))
    graph = prenorm_mlp_stack(branch_scale=scale)
    assumptions = solve.resolve_assumptions(graph, replace(base.assumptions, depth_tied=("res",) if tied else ()))
    ctx = solve._EvalContext(graph, assumptions, base.evaluated_factors)
    solve._backward(graph, {t: ONE for t in graph.tensors.values()}, base.scales, ctx)
    assert ctx.settled         # the per-block fixed point settles: every gain below is at most 1
    return [issue for issue in ctx.issues if CHECK in issue]


@pytest.mark.parametrize("alpha, tied, compounds", [
    ("1/4", False, True),       # independent: (1 + L^-1/2)^(L/2) = e^(L^1/2 / 2)
    ("1/2", False, False),      # independent: (1 + L^-1)^(L/2), bounded
    ("1/2", True, True),        # coherent: (1 + L^-1/2)^L = e^(L^1/2)
    ("1", True, False),         # coherent: (1 + L^-1)^L, bounded
])
def test_a_feedback_the_blocks_compound_fails_the_depth_check(alpha, tied, compounds):
    """Each block feeds back c = L^-alpha; the fixed point settles for every alpha >= 0, the unrolled stack only for
    c^2 L (independent blocks) or c L (tied blocks) bounded. The check sums the feedback over depth as the transposed
    propagated change (`rules.depth_coherence`): independent through untied blocks' init maps, aligned where tied."""
    issues = _depth_issues(Mono.of(depth=f"-{alpha}"), tied)
    assert bool(issues) == compounds, issues


def test_alpha_half_derives_with_its_feedback_read_independently():
    """Depth-muP's alpha = 1/2 feeds back L^-1/2 per block: within the independent sum, stated as `DEPTH_COHERENCE`."""
    d = derive(deep_transformer(branch_scale=HALF), init_independent_of=("depth",))
    assert d.settled and not [i for i in d.issues if CHECK in i] and DEPTH_COHERENCE in d.stated


def test_a_training_state_read_without_copy_symmetry_is_refused_where_its_feedback_compounds():
    """The multi-stream residual's training-state reading (`solve.state`, onset's) reads no copy symmetry: through the
    mixing gates' logits each block feeds back the whole stream gradient, which the L blocks compound (L^1/2 over
    the gradient), so the state is refused instead of read at the per-block fixed point. The evaluation with copy
    symmetry centres that path and passes."""
    d = derive(conformance_graph())
    assert not [i for i in d.issues if CHECK in i]
    with pytest.raises(solve.InvalidState, match=rf"stream's {CHECK}.*\(scale L\^\(1/2\) n\^-1\)"):
        solve.state(d, d.scales, d.assumptions)
