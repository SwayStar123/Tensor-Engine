"""An update linear in the gradient is sized by the largest gradient of the run (`ParamResult.grad_peak`).

Kimi attributions are unchecked; paper sources absent.

A normaliser divides its gradient by the size of its input, which is smaller at init than after training has grown it
(a projection whose output feeds the normaliser starts at its init scale, n^-1/2, and its first update makes it Theta(1)).
So the init-scale gradient can exceed the training-scale one, and an lr sized from the training scale over-steps the first
SGD step: the one-step change of the projection's output grows like n^1/2 (the same mechanism as Kimi's per-head q / k / v
projections feeding the delta rule's head-wise RMSNorm, `docs/findings_log.md`). Adam and Muon normalise the step: no change.
"""
import math

import pytest
import torch

from tensor_engine import ADAM, MUON, SGD, Graph, derive_for, parameterize
from tensor_engine.geometry import PRESETS
from tensor_engine.tp.finite import finite_trace

from .models import deep_transformer

GAUGE = PRESETS["mup"].gauge


def normalised_projection() -> Graph:
    """tokens -> embed (width) -> norm -> W_r (to a fixed dim k, output-like: init n^-1) -> norm over k -> unembed."""
    g = Graph()
    vocab, d, k = g.dim("vocab"), g.dim("d_model", width=1), g.dim("k")
    h = g.linear(g.input("tokens", vocab), d, "embed")
    y = g.norm(g.linear(g.norm(h, "ln"), k, "W_r"), "ln_r")
    g.loss(g.linear(y, vocab, "unembed"))
    return g


def width(m):
    return m.get("width")


def test_init_gradient_above_the_training_gradient_sizes_the_sgd_lr():
    d = derive_for(normalised_projection(), SGD)
    r = d.params["W_r"]
    assert width(r.grad_init) == 0.5 and width(r.grad) == 0          # the normaliser amplifies the init gradient
    assert r.grad_peak == r.grad_init
    rules = parameterize(d, SGD, GAUGE)
    assert width(rules["W_r"].lr) == -1.5                            # mu - entry(init gradient) = -1 - 1/2 (was -1)
    for name in ("unembed", "ln_r"):                                 # init gradient not above the training one: unchanged
        assert d.params[name].grad_peak == d.params[name].grad


def test_the_training_gradient_sizes_sgd_where_it_is_the_larger():
    """A pre-norm transformer: aligned training sums make the training-scale gradient the larger one everywhere, so the
    rule is the training-scale one."""
    d = derive_for(deep_transformer(), SGD)
    assert all(r.grad_init is not None and r.grad_init.le(r.grad) for r in d.params.values())


@pytest.mark.parametrize("optimizer", [ADAM, MUON])
def test_normalised_steps_do_not_read_the_init_gradient(optimizer):
    d = derive_for(normalised_projection(), optimizer)
    assert all(r.grad_init is None for r in d.params.values())


def first_step_slope(optimizer, quantity, peak=True, ratios=(1, 4, 16, 64), seeds=3, positions=4) -> float:
    """Log-log slope along the width ratio of the RMS change of ``quantity`` after the first step (mean of ``seeds``)."""
    g = normalised_projection()
    d = derive_for(g, optimizer)
    if not peak:
        for r in d.params.values():
            r.grad_init = None
    rules = parameterize(d, optimizer, GAUGE)
    base, changes = {"vocab": 16, "d_model": 16, "k": 8}, []
    for ratio in ratios:
        runs = []
        for seed in range(seeds):
            gen = torch.Generator().manual_seed(seed)
            tokens = torch.randint(0, 16, (2, positions), generator=gen)
            targets = torch.randint(0, 16, (2, positions), generator=gen)
            trace = finite_trace(g, d, rules, optimizer, base, {"width": float(ratio)}, tokens, targets, 1, base_lr=0.02,
                                 seed=seed)
            change = trace["values"][1][(quantity, 0)] - trace["values"][0][(quantity, 0)]
            runs.append(change.double().pow(2).mean().sqrt().item())
        changes.append(sum(runs) / seeds)
    xs, ys = [math.log(r) for r in ratios], [math.log(c) for c in changes]
    n = len(xs)
    return (n * sum(a * b for a, b in zip(xs, ys)) - sum(xs) * sum(ys)) / (n * sum(a * a for a in xs) - sum(xs) ** 2)


@pytest.mark.slow
@pytest.mark.parametrize("quantity", ["W_r", "embed"])
def test_the_first_sgd_step_is_flat_in_width_under_the_peak_rule(quantity):
    assert abs(first_step_slope(SGD, quantity)) < 0.15
    assert first_step_slope(SGD, quantity, peak=False) > 0.35         # sized by the training gradient: n^1/2 too large


@pytest.mark.slow
@pytest.mark.parametrize("optimizer", [ADAM, MUON])
def test_adam_and_muon_first_steps_are_the_same_with_or_without_the_peak_rule(optimizer):
    assert first_step_slope(optimizer, "W_r") == first_step_slope(optimizer, "W_r", peak=False)
