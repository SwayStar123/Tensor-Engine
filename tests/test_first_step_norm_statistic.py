"""`Norm.first_step`'s backward averages 1/(m + eps) over the law of its statistic m (`step_constants.gamma_mean`), not
at m's mean: over n Gaussian entries E 1/m = n / (n - 2) / E m, a third more at QK-norm's head_dim 8 (findings
2026-11-12). Checked on the executed op and, through a per-head norm, on the shipped first step's paired gain ratio,
each with the concentration step (1 / (E m + eps)) as a mutant that must fail."""
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from tensor_engine import ADAM, SGD, Graph, derive_for
from tensor_engine import step_constants
from tensor_engine.errors import FirstStepRefused
from tensor_engine.primitives.norm import NORM_STATISTIC_LAW, Norm
from tensor_engine.validate import measure_first_step
from tests.step_constants_cases import hashed_seeds, predict, sampling_sds

SEED_BLOCK = 13                     # `hashed_seeds` block of this file
BASE = {"feats": 32, "heads": 4, "head": 8, "d": 32, "out": 16}
BATCH, SEQ, SEEDS = 4, 8, 32
# the model error left in the per-head graph's gains: the readout's signals are coherent across the K = 32 uses, which
# the gain law reads as independent (measured: the graph without the norm 2-7% low, with it 0-4%)
GAIN_BUDGET, RATIO_BUDGET = 0.08, 0.04


def concentrated(monkeypatch):
    """The mutant: the statistic at its mean (the rule before findings 2026-11-12)."""
    monkeypatch.setattr(step_constants, "gamma_mean", lambda h, ms, dof, kurt, pole: h(ms))


def backward_factor(kind, n, stated):
    """The rule's ms(dx) / ms(u) for unit-RMS Gaussian input entries and eps = 0."""
    graph = Graph()
    op = graph.norm(graph.input("x", graph.dim("d", width=1)), "norm", gain=False, kind=kind, eps=0.0).producer
    sc = SimpleNamespace(ctx=SimpleNamespace(numel=lambda dims: n), state=stated.append)
    return Norm().first_step(op, [step_constants.Stat(1.0)], None, sc).backward(step_constants.Stat(1.0))[0].rms ** 2


@pytest.mark.parametrize("kind", ["rms", "layer"])
def test_the_backward_averages_the_inverse_statistic_over_its_law(kind, monkeypatch):
    """Exact for Gaussian entries and an independent isotropic cotangent: E ms(dx) / ms(u) = (1 - removed) E 1/m,
    m ~ chi^2_dof / n (dof n, LayerNorm n - 1); the mutant misses it by dof / (dof - 2)."""
    n, rows = 8, 400_000
    generator = torch.Generator().manual_seed(5)
    x = torch.randn(rows, n, dtype=torch.float64, generator=generator, requires_grad=True)
    u = torch.randn(rows, n, dtype=torch.float64, generator=generator)
    out = F.rms_norm(x, (n,), eps=0.0) if kind == "rms" else F.layer_norm(x, (n,), eps=0.0)
    out.backward(u)
    per_row = x.grad.square().mean(-1).numpy()
    margin = sampling_sds(rows, 2) * per_row.std() / np.sqrt(rows)
    stated = []
    assert abs(backward_factor(kind, n, stated) - per_row.mean()) <= margin
    assert stated == [NORM_STATISTIC_LAW]
    concentrated(monkeypatch)
    assert abs(backward_factor(kind, n, []) - per_row.mean()) > margin


def test_an_infinite_inverse_moment_is_refused():
    """Two Gaussian entries without eps: m ~ chi^2_2 / 2 is exponential, E 1/m diverges."""
    with pytest.raises(FirstStepRefused, match="infinite"):
        backward_factor("rms", 2, [])


def per_head(norm):
    """x -> W (heads x head) -> [RMSNorm over each head] -> merged -> readout."""
    g = Graph()
    feats, heads, head, d, out = g.dim("feats"), g.dim("heads"), g.dim("head", width=1), g.dim("d", width=1), g.dim("out")
    q = g.linear(g.input("x", feats, encoding="dense"), (heads, head), "W")
    if norm:
        q = g.norm(q, "head_norm", over=(head,), gain=False)
    g.loss(g.linear(g.reshape(q, (d,), "merge"), out, "readout"))
    return g


@pytest.mark.parametrize("optimizer", [ADAM, SGD], ids=["adam", "sgd"])
def test_a_per_head_norm_raises_the_gain_of_the_map_before_it(optimizer, monkeypatch):
    """W's first-step gain with the per-head norm over without it, paired by seed (QK-norm's sign flip, findings
    2026-11-12), and with it absolutely; the mutant predicts the ratio below 1."""
    graphs = {norm: per_head(norm) for norm in (True, False)}
    measured = {}
    for norm, g in graphs.items():
        derivation = derive_for(g, optimizer, init_independent_of=("depth",))
        measured[norm] = np.array([measure_first_step(g, optimizer, BASE, {}, batch=BATCH, seq=SEQ, seed=s,
                                                      derivation=derivation).gain[("W", 0)]
                                   for s in hashed_seeds(SEEDS, SEED_BLOCK)])
    paired = measured[True] / measured[False]
    k = sampling_sds(SEEDS, 2)

    def beyond(predicted, values, budget):
        return abs(predicted / values.mean() - 1) > budget + k * values.std() / np.sqrt(SEEDS) / values.mean()

    def misses():
        gains = {norm: predict(g, optimizer, BASE, {"width": 1.0}, BATCH, SEQ).params[("W", 0)].gain
                 for norm, g in graphs.items()}
        return (beyond(gains[True] / gains[False], paired, RATIO_BUDGET),
                beyond(gains[True], measured[True], GAIN_BUDGET))
    assert misses() == (False, False)
    concentrated(monkeypatch)
    assert misses() == (True, True)
