"""Calibrated finite-width check of the aligned attention-score change premise."""
from __future__ import annotations

import numpy as np
import pytest
import torch

from tensor_engine import ADAM, LION, MUON, SGD, derive_for, parameterize
from tensor_engine.tp import BASE_EPS
from tensor_engine.tp.finite import finite_trace, rms
from tests.tp_models import attention_graph

# Predeclared operating point.  The largest model has d_head=128 and d_model=256.
RATIOS = np.array((1.0, 4.0, 16.0))
STEP = 4
SEEDS = range(3)
BASE = {"vocab": 16, "d_model": 16, "heads": 2, "head_dim": 8, "d_ff": 32, "ctx": 4}
LR = {SGD: 0.5, ADAM: 0.02, LION: 0.02, MUON: 0.02}


def _slope(values) -> float:
    return float(np.polyfit(np.log(RATIOS), np.log(values), 1)[0])


@pytest.mark.slow
@pytest.mark.parametrize(
    "optimizer, aligned",
    [(SGD, False), (ADAM, False), (LION, False), (MUON, True)],
    ids=lambda value: value.name if hasattr(value, "name") else str(value),
)
def test_trained_attention_logit_slope_is_calibrated(optimizer, aligned):
    """At step 4 over d_head=8..128, only Muon accepts the stated zero-slope regime.

    The null is the width slope of the initial value-projection activation, whose engine exponent is zero.  Three
    independent initialisations give its finite-width seed variation; three times the largest absolute null slope is the
    acceptance threshold.  Multiplying the measured changes by width^-1/2 is the preregistered wrong-exponent power
    control and must be rejected by that same threshold.
    """
    graph = attention_graph(scale_heads=False)
    derivation = derive_for(graph, optimizer)
    rules = parameterize(derivation, optimizer)
    generator = torch.Generator().manual_seed(0)
    tokens = torch.randint(0, BASE["vocab"], (2, 4), generator=generator)
    targets = torch.randint(0, BASE["vocab"], (2, 4), generator=generator)
    trained_slopes = []
    null_slopes = []
    wrong_slopes = []

    for seed in SEEDS:
        changes = []
        nulls = []
        for ratio in RATIOS:
            values = finite_trace(
                graph,
                derivation,
                rules,
                optimizer,
                BASE,
                {"width": ratio},
                tokens,
                targets,
                STEP,
                base_lr=LR[optimizer],
                base_eps=BASE_EPS,
                seed=seed,
            )["values"]
            changes.append(rms(values[STEP][("scores", 0)] - values[0][("scores", 0)]))
            nulls.append(rms(values[0][("W_v", 0)]))
        trained_slopes.append(_slope(changes))
        null_slopes.append(_slope(nulls))
        wrong_slopes.append(_slope(np.asarray(changes) * RATIOS ** -0.5))

    threshold = 3 * max(abs(slope) for slope in null_slopes)
    measured = float(np.mean(trained_slopes))
    assert threshold < 0.5, (optimizer.name, null_slopes, threshold)
    assert (abs(measured) <= threshold) is aligned, (optimizer.name, trained_slopes, null_slopes, threshold)

    assert abs(float(np.mean(wrong_slopes))) > threshold, (optimizer.name, wrong_slopes, threshold)
