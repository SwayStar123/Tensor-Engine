"""Tests for suspected bugs found by the stale-PR salvage review (no fix here): each asserts the shipped behaviour
through the public API and names the PR that reported it. Failing on master: #309, #559, #580, #605. Passing: #578
(master states the premise)."""
import math
from fractions import Fraction

import pytest
import torch

from tensor_engine import (ADAM, CROSS_ENTROPY, Assumptions, DerivationError, Graph, Mono, TrainingScale, derive_for,
                           parameterize, rules, trace)
from tensor_engine import finite_width as fw
from tensor_engine.effective_positions import declared
from tensor_engine.model_zoo import models as M
from tensor_engine.model_zoo.torch_models import MLP

from .test_depthmix import _Ctx, _small_stack


def _tied_stack(gain: bool):
    graph = M.prenorm_mlp_stack(branch_scale=Mono.of(depth="-1/2"), gain=gain)
    graph.tie_depth("W_a", "W_b")
    return graph


def test_an_untied_gain_the_same_in_every_block_at_init_does_not_untie_a_tied_block():
    """#309: weights shared across depth beside an untied norm gain (ones in every block) give every layer the same
    Jacobian at init, so the imposed alpha = 1/2 has no stable parameterization, as without the gain (executed, the
    stream gradient grows alike with depth, 1.74 -> 9.18)."""
    with pytest.raises(DerivationError):
        derive_for(_tied_stack(gain=False), ADAM)
    with pytest.raises(DerivationError):
        derive_for(_tied_stack(gain=True), ADAM)


def test_a_zero_init_depth_query_s_trained_logits_are_required_o1_at_every_step():
    """#605: claims.DEPTHMIX_SPREAD_WEIGHTS reads the weights at the trained logits, so a zero-init query's grown part
    on the unit keys (Adam: gain d) is required O(1) whether or not the query moves this step."""
    read = _small_stack(partial=False)[3].producer
    grown = Mono.of(width=-Fraction(1, 2))
    for mu in (Mono.of(width=-1), None):
        ctx = _Ctx()
        ctx.assumptions = Assumptions(update_alignment="sign")
        rules.delta(read, [Mono()], [None], rules.ParamScales(None, mu, grown), ctx)
        assert Mono.of(width=Fraction(1, 2)) in [expr for expr, _ in ctx.required]


def test_a_fan_in_shrinking_along_an_axis_reads_no_crossover_there():
    """#580: a fan-in falling along an axis (128 x width / compression) never reaches the law's meeting as the axis
    grows: `report` and `declare` leave its step-one crossover along it undetermined, not placed at a ratio."""
    g = Graph()
    d = g.dim("d", base_size=128, width=1, compression=-1)
    h = g.linear(g.input("x", d, encoding="dense"), g.dim("ff", width=1, base_size=64), "W", base_uses=200)
    g.loss(g.linear(h, g.dim("out", base_size=10), "head", base_uses=200))
    derived = derive_for(g, ADAM)
    given = {"W": declared(40.0, "a test's")}
    (read,) = fw.report(derived, ADAM, given, "compression", (1, 2), damping=0.0)
    assert read.crossover is None and read.undetermined is not None
    first = {c for cs in fw.declare(derived, ADAM, given, damping=0.0).crossovers.values() for c in cs
             if c.tensor == "W" and c.axis == "compression" and c.span is not None}
    assert first and all(c.crossover is None and c.span == (0, math.inf) for c in first)


def test_a_traced_build_outside_the_ranges_a_side_was_compared_over_is_refused():
    """#559: Adam's mean side compared over batch in [8, 16] only renders a build inside that range: batch 32
    is refused, as is a reference (base build) at batch 32, never rendered with exponents whose
    side was not compared there."""
    t = trace(MLP, lambda m: (torch.randn(2, 32),), (32, 64), {"x": "BF"},
              scale_bases={"batch": 8, "tokens": 1_000}, objective=CROSS_ENTROPY)
    training = TrainingScale(Mono.of(tokens="-1/2"), axis_ranges=(("batch", 8, 16), ("tokens", 1_000, 1_000)),
                             mean_noise_ratio=100)
    rules = parameterize(derive_for(t.graph, ADAM), ADAM, training=training)

    def groups(batch, reference=t.bases):
        return t.param_groups(MLP(64), rules, {"width": 64, "batch": batch, "tokens": 1_000}, base_lr=0.2,
                              base_eps=1e-6, base_betas=(0.9, 0.99), reference=reference, stock=True)
    assert len(groups(16)) == len(rules)
    with pytest.raises(DerivationError, match="batch"):
        groups(32)
    with pytest.raises(DerivationError, match="batch"):
        groups(16, t.bases | {"batch": 32})


def test_attained_score_gradient_states_a_noncancelling_cotangent():
    """#578 (passes): a causal softmax's score gradient read attained (W_q / W_k not upper-only) states the lower
    side's premise: the output gradient is noncancelling along the keys (a key-constant cotangent has zero score
    gradient)."""
    d = derive_for(M.attention_block(), ADAM)
    assert not {"scores", "W_q", "W_k"} & (d.unattained_grads[0] | d.unattained_grads[1])
    stated = [*d.stated, *(s for ss in d.param_stated.values() for s in ss)]
    premise = [s.name for s in stated if "softmax derivative" in s.statement
               and "output gradient noncancelling, |v - mean(v) 1| >= eps |v|" in s.statement]
    assert premise, "the score gradient is read attained with no cotangent-spread premise"
