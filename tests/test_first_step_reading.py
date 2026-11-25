"""A first step's readings (findings 2026-11-25): an aligned activation sum is an upper bound, its independent reading
the floor (`bounds._unbuilt_alignment`), and a step linear in the gradient moves its own output at its step-1 update
(`validate.first_update`). The random-architecture fuzzer's attention-scores bucket, shrunk: SGD, an un-normed residual
attention with d_head growing with the width."""
from dataclasses import replace
from functools import cache

import torch
import torch.nn.functional as F
from torch import nn

from tensor_engine import SGD, derive_for, parameterize, trace
from tensor_engine.assumptions import Coherence
from tensor_engine.bounds import UPPER
from tensor_engine.provenance import scoped, zero_set
from tensor_engine.solve import evaluate_resolved
from tensor_engine.validate import (ERROR_RATE, SMALL_SIZES, engine_slope, first_update, module_conformance, n_tests,
                                    own_change, param_uses)

SEEDS = 12
SCORES = ("scaled_dot_product_attention_scores", "scaled_dot_product_attention_probs")


class Attention(nn.Module):
    def __init__(self, width, heads=2):
        super().__init__()
        self.heads = heads
        self.embed, self.head = nn.Embedding(32, width), nn.Linear(width, 32, bias=False)
        self.q, self.k, self.v, self.o = (nn.Linear(width, width, bias=False) for _ in range(4))

    def forward(self, tokens):
        x = self.embed(tokens)
        B, T, C = x.shape
        q, k, v = (m(x).view(B, T, self.heads, C // self.heads).transpose(1, 2) for m in (self.q, self.k, self.v))
        y = F.scaled_dot_product_attention(q, k, v)
        return self.head(x + self.o(y.transpose(1, 2).contiguous().view(B, T, C)))


EXAMPLE = lambda model: (torch.randint(0, 32, (4, 8)),)  # noqa: E731


@cache
def _measured():
    traced = trace(Attention, EXAMPLE, (8, 16), {"tokens": "BT"})
    derivation = derive_for(traced.graph, SGD)
    result = module_conformance(Attention, EXAMPLE, traced, derivation, parameterize(derivation, SGD), SGD,
                                seeds=SEEDS)
    return derivation, result


def test_a_first_step_bounds_the_aligned_score_change_by_its_independent_reading():
    """The scores' change reads dq . k aligned (Theta(1)); at the first step no training has aligned them, so it is
    an upper bound, floored at the independent reading's change, and the measured slope falls between."""
    derivation, result = _measured()
    with scoped(zero_set(derivation)):
        independent = evaluate_resolved(derivation.graph, derivation.scales, replace(
            derivation.assumptions, activation_alignment=Coherence.INDEPENDENT), derivation.evaluated_factors)
    checks = {(c.quantity, c.name): c for c in result["width"]}
    level = ERROR_RATE / n_tests(result["width"])
    for name in SCORES:
        check = checks["delta", name]
        floor = engine_slope(independent.delta[name], "width", result.ratios["width"])
        assert check.bound.side == UPPER and check.floor == floor < check.engine, check
        assert check.failure(SMALL_SIZES, level) is None, check


def test_a_first_step_moves_a_gradient_linear_weights_own_output_at_its_step_one_update():
    """W_q's and W_k's first SGD step is sized by their init-scale gradient, below the training-scale one their lr is
    set for: their own change is read at that update and conforms; read at the trained update it fails."""
    derivation, result = _measured()
    checks = {(c.quantity, c.name): c for c in result["width"]}
    level = ERROR_RATE / n_tests(result["width"])
    ratios = result.ratios["width"]
    for name in ("q.weight", "k.weight"):
        uses = [op.output.name for op in param_uses(derivation.graph, name)]
        first, trained = (engine_slope(own_change(derivation, name, "width", uses, scales), "width", ratios)
                          for scales in (first_update(derivation, name, SGD), None))
        check = checks["own", name]
        assert check.engine == first < trained, check
        assert check.failure(SMALL_SIZES, level) is None, check
        assert replace(check, engine=trained).failure(SMALL_SIZES, level) is not None, check
