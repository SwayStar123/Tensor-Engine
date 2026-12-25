"""Failing-test snippet (F200-V07) for `StepConstants.function_space`: two groups on one use join by their overlap.

Protects: the joint first-step RMS logit change of {W_in, W_out} under SGD at batch 1. Each group's lr is divided by
the engine's own single-group rms, so the engine predicts rms 1 per group; the joint is then 1.414 by quadrature (what
the engine returns) and 2 if the changes are aligned (measured 1.98). Fails on master bbf02df.
"""
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from joint_step import BASE, changes, predicted  # noqa: E402

from tensor_engine import SGD  # noqa: E402
from tensor_engine.model_zoo.models import mlp  # noqa: E402

SGD_BAND = 0.30     # the module docstring's SGD model error for single-group gains


def test_two_groups_on_one_use_join_by_overlap():
    graph, ratios, seeds = mlp(depth=1, act="relu", biases=False), {"width": 256 / BASE["hidden"]}, 24
    groups = {"A": {"W_in"}, "B": {"W_out"}, "AB": {"W_in", "W_out"}}
    single = predicted(graph, SGD, ratios, groups)
    scale = {"W_in": 1 / single["A"]["rms"], "W_out": 1 / single["B"]["rms"]}
    joint = predicted(graph, SGD, ratios, groups, scale)["AB"]["rms"]
    runs = [changes(graph, SGD, ratios, groups, s)[0] for s in range(seeds)]
    sq = {g: np.array([np.mean((scale[p] * r[g]) ** 2) for r in runs]) for g, p in (("A", "W_in"), ("B", "W_out"))}
    both = np.array([np.mean((scale["W_in"] * r["A"] + scale["W_out"] * r["B"]) ** 2) for r in runs])
    for g in sq:                                                   # the singles are right: the miss is the join
        assert abs(1 / math.sqrt(sq[g].mean()) - 1) < SGD_BAND
    measured_join = math.sqrt(both.mean() / (sq["A"].mean() + sq["B"].mean()))
    se = np.std([math.sqrt(both[i].mean() / (sq["A"][i].mean() + sq["B"][i].mean()))
                 for i in np.random.default_rng(0).integers(0, seeds, (200, seeds))])
    predicted_join = joint / math.sqrt(2)                          # both predicted singles are 1
    assert abs(predicted_join - measured_join) < 0.05 + 3 * se, (predicted_join, measured_join, se)
