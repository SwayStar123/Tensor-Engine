"""Break-it regressions for the first-step rules of PR #320 (clamped L2 norms, the unbounded-E 1/m refusal confined to
the backward, refusals confined to the uses that read them): graphs that passed the guards while the derived first step
of a use missed the shipped step (`validate.measure_first_step`) beyond the gain budget of `test_first_step_l2_norm`
plus its sampling margin. The guards are narrowed: each is now refused; the controls just inside them stay derived and
within budget."""
import numpy as np
import pytest

from tensor_engine import ADAM, SGD, Graph, Mono, derive_for
from tensor_engine.primitives.base import UnsupportedFirstStepError
from tensor_engine.step_constants import NORMALISED_COORDINATES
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
    rows below E m are clamped, and the readout's SGD gain was ~11% high at head 8 (measured 0.106, derived 0.118): a
    clamp within 1/FIXED_EPS of E m is refused on the at-mean path. At eps 1e-12 (the clamp binds at no use) the
    readout stays within budget."""
    ms = predict(heads({"kind": "l2", "clamp": True}, "tanh"), SGD, BASE, {"width": 1.0}, BATCH,
                 SEQ).forward["before"][0].rms ** 2
    graph = heads({"kind": "l2", "clamp": True, "eps": float(np.sqrt(BASE["head"] * ms))}, "tanh")
    with pytest.raises(UnsupportedFirstStepError, match=r"head_norm: its clamp at .* within a factor 1/FIXED_EPS"):
        predict(graph, SGD, BASE, {"width": 1.0}, BATCH, SEQ)
    assert_within_budget(heads({"kind": "l2", "clamp": True}, "tanh"), SGD, BASE, "readout")


@pytest.mark.parametrize("optimizer", [ADAM, SGD], ids=["adam", "sgd"])
def test_a_one_entry_norm_feeding_an_activation_misses_the_readout_gain(optimizer):
    """An RMS norm over one Gaussian entry (eps 1e-12) outputs sign(x): its backward is refused (E 1/m infinite), its
    forward is now derived, and W is the only refused use. The tanh after it reads its input as Gaussian of that RMS
    (E tanh(z)^2 = 0.394 at z ~ N(0, 1)) where it is +-1 (tanh(1)^2 = 0.580), and no statement says so: the readout's
    gain was ~21% low under Adam, ~35% under SGD (at 4 entries 15% under SGD). A norm over Gaussian rows marks its
    entries as a direction's coordinates (`Stat.direction`): an activation refuses them over at most 2 degrees of
    freedom and states its Gaussian reading's O(1/n) error above; the norm alone, read by the readout, stays derived."""
    graph = heads({"kind": "rms", "eps": 1e-12}, act_after="tanh")
    with pytest.raises(UnsupportedFirstStepError, match=r"coordinates of a uniform direction over 1 degrees"):
        predict(graph, optimizer, {**BASE, "head": 1, "heads": 32, "d": 32}, {"width": 1.0}, BATCH, SEQ)
    assert NORMALISED_COORDINATES in predict(graph, optimizer, {**BASE, "head": 4, "heads": 8, "d": 32},
                                             {"width": 1.0}, BATCH, SEQ).stated
    assert_within_budget(heads({"kind": "rms", "eps": 1e-12}), optimizer, {**BASE, "head": 1, "heads": 32, "d": 32},
                         "readout")


@pytest.mark.parametrize("optimizer", [ADAM, SGD], ids=["adam", "sgd"])
def test_a_fixed_group_norm_feeding_an_activation_is_refused(optimizer):
    """Over a fixed head of 8 the coordinates' gap from a Gaussian stays at every width: refused."""
    g = Graph()
    feats, heads_, head = g.dim("feats"), g.dim("heads", width=1), g.dim("head")
    d, out = g.dim("d", width=1), g.dim("out")
    q = g.linear(g.norm(g.input("x", feats, encoding="dense"), "in_norm", gain=False), (heads_, head), "W")
    q = g.act(g.norm(q, "head_norm", over=(head,), gain=False), "tanh", "after")
    g.loss(g.linear(g.reshape(q, (d,), "merge"), out, "readout"))
    with pytest.raises(UnsupportedFirstStepError, match=r"over 8 degrees of freedom \(`Stat.direction`\), a fixed"):
        predict(g, optimizer, {**BASE, "heads": 4, "head": 8, "d": 32}, {"width": 1.0}, BATCH, SEQ)


def qk_normalised(head_grows):
    """Attention whose q and k are L2-normalised over each head (`F.normalize`, GDN's form), scores q . k over it."""
    g = Graph()
    vocab, d = g.dim("vocab"), g.dim("d", width=1)
    heads_, head = (g.dim("heads"), g.dim("head", width=1)) if head_grows else (g.dim("heads", width=1), g.dim("head"))
    x = g.norm(g.linear(g.input("tokens", vocab), d, "embed"), "x_norm", gain=False)
    q, k = (g.norm(g.linear(x, (heads_, head), f"W_{c}"), f"{c}_norm", over=(head,), gain=False, kind="l2", clamp=True)
            for c in "qk")
    scores = g.contract(q, k, over=head, name="scores", scale=Mono.of(width=-1) if head_grows else Mono())
    o = g.attend(g.softmax(scores, "probs"), g.linear(x, (heads_, head), "W_v"), "attn")
    g.loss(g.linear(g.reshape(o, (d,), "merge"), vocab, "readout"))
    return g


@pytest.mark.parametrize("optimizer", [ADAM, SGD], ids=["adam", "sgd"])
def test_scores_of_normalised_q_k_over_a_fixed_head_are_refused(optimizer):
    """q . k over a fixed head of 8 normalised coordinates is not Gaussian at any width: the scores' rule (which reads
    its operands' entries as Gaussian) refuses, and with the logits reading it every use is refused. Over a growing
    head the reading is stated (O(1/n)) and every use derived."""
    base = {"vocab": 64, "d": 32, "heads": 4, "head": 8}
    with pytest.raises(UnsupportedFirstStepError, match=r"op kind 'contract'.*over 8 degrees of freedom .*a fixed"):
        predict(qk_normalised(False), optimizer, base, {"width": 1.0}, 2, 4)
    constants = predict(qk_normalised(True), optimizer, base, {"width": 1.0}, 2, 4)
    assert NORMALISED_COORDINATES in constants.stated and not constants.refused
    assert set(constants.params) == {(n, 0) for n in ("embed", "W_q", "W_k", "W_v", "readout")}
