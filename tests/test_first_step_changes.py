"""A first step's changes read every update at its step-1 order (`validate.first_updates`, findings 2026-11-25): a
fixed-rank bottleneck's SGD step is sized by its init-scale gradient (a CLT backward sum over the fixed fan-in up's
transpose), below the training-scale one its lr is set for. The random-architecture fuzzer's fixed-rank bottleneck
buckets (#464, seeds 557 and 591), shrunk."""
from dataclasses import replace
from functools import cache

import torch
import torch.nn.functional as F
from torch import nn

from tensor_engine import SGD, derive_for, parameterize, trace
from tensor_engine.validate import (ERROR_RATE, SMALL_SIZES, engine_slope, first_updates, module_conformance, n_tests,
                                    reading)

SEEDS = 32
RATIOS = (1, 2, 4, 8)
RANK = 4


class Bottleneck(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.embed, self.head = nn.Linear(12, width, bias=False), nn.Linear(width, 8, bias=False)
        self.down, self.up = nn.Linear(width, RANK, bias=False), nn.Linear(RANK, width, bias=False)

    def forward(self, x):
        x = self.embed(x)
        return self.head(x + self.up(F.silu(self.down(F.rms_norm(x, (x.shape[-1],))))))


EXAMPLE = lambda model: (torch.randn(4, 12),)  # noqa: E731


@cache
def _measured():
    traced = trace(Bottleneck, EXAMPLE, (16, 32), {"x": "BF"})
    derivation = derive_for(traced.graph, SGD)
    result = module_conformance(Bottleneck, EXAMPLE, traced, derivation, parameterize(derivation, SGD), SGD,
                                ratios=RATIOS, seeds=SEEDS)
    return derivation, result


def test_a_first_step_reads_the_bottlenecks_changes_at_their_step_one_updates():
    """The rank-4 code's change (down's output, silu) is read at the step-1 updates and conforms; read at the
    training-scale updates it fails."""
    derivation, result = _measured()
    first = reading(derivation, first_updates(derivation, SGD))
    checks = {(c.quantity, c.name): c for c in result["width"]}
    level = ERROR_RATE / n_tests(result["width"])
    ratios = result.ratios["width"]
    for name in ("down.weight", "silu"):
        check = checks["delta", name]
        step_one, trained = (engine_slope(d.delta[name], "width", ratios) for d in (first, derivation))
        assert check.engine == step_one < trained, check
        assert check.failure(SMALL_SIZES, level) is None, check
        assert replace(check, engine=trained, bound=None, floor=None).failure(SMALL_SIZES, level) is not None, check
