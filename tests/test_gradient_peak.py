"""An update linear in the gradient is sized by the largest gradient of the run (`ParamResult.grad_peak`).


A normaliser divides its gradient by the size of its input, which is smaller at init than after training has grown it
(a projection whose output feeds the normaliser starts at its init scale, n^-1/2, and its first update makes it Theta(1)).
So the init-scale gradient can exceed the training-scale one, and an lr sized from the training scale over-steps the first
SGD step: the one-step change of the projection's output grows like n^1/2 (the same mechanism as Kimi's per-head q / k / v
projections feeding the delta rule's head-wise RMSNorm, `docs/findings_log.md`). Adam and Muon normalise the step: no change.
"""
import math

import numpy as np
import pytest
import torch

from tensor_engine import ADAM, MUON, SGD, Graph, derive_for, parameterize, rules
from tensor_engine.assumptions import GradientScale, Stated
from tensor_engine.claims.core import read_under
from tensor_engine.geometry import PRESETS
from tensor_engine.tp.finite import finite_trace
from tests.slope_null import SETS, Mean, predicted, shifted

from tensor_engine.model_zoo.models import deep_transformer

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


def test_a_falling_step_is_sized_by_the_training_gradient():
    """`Optimizer.step_gradient` reads the peak only for a step growing with the gradient (degree > 0): Shampoo's
    inverse-root step (degree -1) is sized at the training scale even where the init gradient is the larger."""
    from tensor_engine.calculus import SHAMPOO2
    r = derive_for(normalised_projection(), SGD).params["W_r"]
    assert SHAMPOO2.noise_powers(r.param, r.geometry)[0] < 0 and r.grad_peak != r.grad
    assert SHAMPOO2.step_gradient(r) == r.grad and SGD.step_gradient(r) == r.grad_peak


def test_a_regime_read_only_at_init_reaches_the_parameters_whose_sgd_step_compares_the_init_gradient(monkeypatch):
    """A regime the readout's backward reads at the init gradient scale only reaches the parameters upstream whose SGD
    step is sized by the peak max(training, init gradient): those whose init gradient exceeds the training one (embed,
    ln, W_r) and ln_r, whose equal peak rests on the init reading too; not unembed (not upstream of its own backward),
    nor any parameter under a normalised step (Adam)."""
    probe = Stated("init-only probe", "read by the readout's backward at the init gradient scale only")
    backward = rules.backward

    def probed(op, xs, g, p, factor, a):
        if op.param is not None and op.param.name == "unembed" and a.gradient_scale == GradientScale.INIT:
            read_under(probe)
        return backward(op, xs, g, p, factor, a)

    monkeypatch.setattr(rules, "backward", probed)
    d = derive_for(normalised_projection(), SGD)
    assert d.params["ln_r"].grad_init == d.params["ln_r"].grad
    assert {name for name, stated in d.param_stated.items() if probe in stated} == {"embed", "ln", "W_r", "ln_r"}
    assert probe in d.stated
    adam = derive_for(normalised_projection(), ADAM)
    assert probe not in adam.stated and not any(probe in stated for stated in adam.param_stated.values())


def first_step_slope(optimizer, quantity, peak=True, ratios=(1, 4, 16, 64), seeds=3, positions=4, first_seed=0) -> float:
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
        for seed in range(first_seed, first_seed + seeds):
            gen = torch.Generator().manual_seed(seed)
            tokens = torch.randint(0, 16, (2, positions), generator=gen)
            targets = torch.randint(0, 16, (2, positions), generator=gen)
            trace = finite_trace(g, d, rules, optimizer, base, {"width": float(ratio)}, tokens, targets, 1, base_lr=0.02,
                                 seed=seed)
            change = trace["values"][1][(quantity, 0)] - trace["values"][0][(quantity, 0)]
            runs.append(change.double().pow(2).mean().sqrt().item())
        changes.append(sum(runs) / seeds)
    return float(np.polyfit([math.log(r) for r in ratios], [math.log(c) for c in changes], 1)[0])


def sized_by_training_gradient(d) -> dict:
    """The scales of ``d`` with each lr sized by the training gradient instead of the peak (`ParamResult.grad_peak`)."""
    scales = {}
    for name, r in d.params.items():
        scales.update(shifted(d, name, r.grad_peak - r.grad))
    return scales


@pytest.mark.slow
@pytest.mark.parametrize("quantity", ["W_r", "embed"])
def test_the_first_sgd_step_is_flat_in_width_under_the_peak_rule(quantity):
    """The first step's change has the derived exponent under the peak rule and rejects the exponent derived for the lr
    sized by the training gradient, with power. Without the peak rule it is not flat (rejects the peak rule's exponent,
    with power against the training one) and stays within the exponent derived for that lr: the derived exponent bounds
    a change, which the init-scale gradient's excess may not all reach (W_r's: its input's change enters through its
    n^-1 init)."""
    d = derive_for(normalised_projection(), SGD)
    key = ("delta", quantity)
    peak, training = predicted(d, {})[key], predicted(d, sized_by_training_gradient(d))[key]
    sets = {peaked: Mean.of([first_step_slope(SGD, quantity, peaked, first_seed=3 * k) for k in range(SETS)])
            for peaked in (True, False)}
    assert sets[True].within(peak) and sets[True].rejects(training, at=peak), (sets[True], peak, training)
    assert sets[False].rejects(peak, at=training), (sets[False], peak, training)
    assert sets[False].within(training) or sets[False].value < training, (sets[False], training)


@pytest.mark.slow
@pytest.mark.parametrize("optimizer", [ADAM, MUON])
def test_adam_and_muon_first_steps_are_the_same_with_or_without_the_peak_rule(optimizer):
    assert first_step_slope(optimizer, "W_r") == first_step_slope(optimizer, "W_r", peak=False)
