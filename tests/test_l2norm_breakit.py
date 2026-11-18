"""Break-it regressions for the first-step rules of PR #320 (clamped L2 norms, the unbounded-E 1/m refusal confined to
the backward, refusals confined to the uses that read them): graphs that pass the guards but whose derived first step
of a use that is not refused misses the shipped step (`validate.measure_first_step`), each beyond the gain budget of
`test_first_step_l2_norm` plus its sampling margin."""
import numpy as np
import pytest

from tensor_engine import ADAM, SGD, Graph, derive_for
from tensor_engine.validate import measure_first_step
from tests.step_constants_cases import hashed_seeds, predict, sampling_sds
from tests.test_first_step_l2_norm import BATCH, BASE, GAIN_BUDGET, SEQ

SEED_BLOCK = 23                     # `hashed_seeds` block of this file
SEEDS = 48


def assert_within_budget(graph, optimizer, base, name):
    """``name``'s derived first-step gain is within `GAIN_BUDGET` plus sampling of the shipped step's."""
    predicted = predict(graph, optimizer, base, {"width": 1.0}, BATCH, SEQ).params[(name, 0)].gain
    derivation = derive_for(graph, optimizer, init_independent_of=("depth",))
    values = np.array([measure_first_step(graph, optimizer, base, {}, batch=BATCH, seq=SEQ, seed=s,
                                          derivation=derivation).gain[(name, 0)]
                       for s in hashed_seeds(SEEDS, SEED_BLOCK)])
    margin = sampling_sds(SEEDS, 2) * values.std() / np.sqrt(SEEDS) / values.mean()
    assert abs(predicted / values.mean() - 1) <= GAIN_BUDGET + margin, (
        f"{name}: derived {predicted:.4g}, measured {values.mean():.4g} (relative margin {GAIN_BUDGET + margin:.3f})")


def heads(norm, act_before=None, act_after=None):
    """x -> RMSNorm -> W (heads x head) -> [act] -> ``norm`` over each head -> [act] -> merged -> readout."""
    g = Graph()
    feats, heads_, head, d, out = (g.dim("feats"), g.dim("heads"), g.dim("head", width=1), g.dim("d", width=1),
                                   g.dim("out"))
    q = g.linear(g.norm(g.input("x", feats, encoding="dense"), "in_norm", gain=False), (heads_, head), "W")
    if act_before:
        q = g.act(q, act_before, "before")
    q = g.norm(q, "head_norm", over=(head,), gain=False, **norm)
    if act_after:
        q = g.act(q, act_after, "after")
    g.loss(g.linear(g.reshape(q, (d,), "merge"), out, "readout"))
    return g


def test_an_at_mean_clamp_at_the_statistic_misses_the_readout_gain():
    """tanh rows are neither Gaussian nor of a fixed statistic, so the clamped L2 norm reads its statistic at the mean
    (`NORM_STATISTIC_AT_MEAN`, which states an O(1/n) Jensen gap). With the clamp at E m (eps^2 = n E m) the kink of
    max(m, eps^2 / n) leaves an O(n^-1/2) gap: the rule reads t = 1 at every row (output mean square 1/n), while the
    rows below E m are clamped, and the readout's SGD gain is ~11% high at head 8 (measured 0.106, derived 0.118)."""
    ms = predict(heads({"kind": "l2", "clamp": True}, "tanh"), SGD, BASE, {"width": 1.0}, BATCH,
                 SEQ).forward["before"][0].rms ** 2
    graph = heads({"kind": "l2", "clamp": True, "eps": float(np.sqrt(BASE["head"] * ms))}, "tanh")
    assert_within_budget(graph, SGD, BASE, "readout")


@pytest.mark.parametrize("optimizer", [ADAM, SGD], ids=["adam", "sgd"])
def test_a_one_entry_norm_feeding_an_activation_misses_the_readout_gain(optimizer):
    """An RMS norm over one Gaussian entry (eps 1e-12) outputs sign(x): its backward is refused (E 1/m infinite), its
    forward is now derived, and W is the only refused use. The tanh after it reads its input as Gaussian of that RMS
    (E tanh(z)^2 = 0.394 at z ~ N(0, 1)) where it is +-1 (tanh(1)^2 = 0.580), and no statement says so: the readout's
    gain is ~21% low under Adam, ~35% under SGD."""
    base = {**BASE, "head": 1, "heads": 32, "d": 32}
    graph = heads({"kind": "rms", "eps": 1e-12}, act_after="tanh")
    assert set(predict(graph, optimizer, base, {"width": 1.0}, BATCH, SEQ).refused) == {("W", 0)}
    assert_within_budget(graph, optimizer, base, "readout")
