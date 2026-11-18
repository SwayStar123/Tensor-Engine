"""Break-it regressions for the norm first-step rules (clamped L2 norms, the unbounded-E 1/m refusal confined to the
backward, refusals confined to the uses that read them, the `Stat.direction` mark): graphs that passed the guards
while a derived first step missed the shipped one (`validate.measure_first_step`) beyond the gain budget plus its
sampling margin, or a carried statistic missed the executed op. Each guard is narrowed or the rule fixed; the controls
just inside them are measured within budget, and readings the rules state are checked stated."""
import numpy as np
import pytest
import torch
import torch.nn.functional as F

from tensor_engine import ADAM, MUON, SGD, Graph, Mono, derive_for, torch_ops
from tensor_engine.init_law import orthogonal_, uniform_
from tensor_engine.primitives.base import UnsupportedFirstStepError
from tensor_engine.step_constants import NORMALISED_COORDINATES, POPULATION_GRADIENT
from tensor_engine.torch_ops import rope
from tensor_engine.validate import measure_first_step
from tests.step_constants_cases import (HEAD_NORM_BASE as BASE, HEAD_NORM_BATCH as BATCH,
                                        HEAD_NORM_GAIN_BUDGET as GAIN_BUDGET, HEAD_NORM_SEQ as SEQ, hashed_seeds,
                                        predict, sampling_sds)

SEED_BLOCK = 23                     # `hashed_seeds` block of this file
SEEDS = 48


def ratio(graph, optimizer, base, name):
    """``name``'s derived first-step gain over the shipped step's mean, and the ratio's relative sampling margin."""
    predicted = predict(graph, optimizer, base, {"width": 1.0}, BATCH, SEQ).params[(name, 0)].gain
    derivation = derive_for(graph, optimizer, init_independent_of=("depth",))
    values = np.array([measure_first_step(graph, optimizer, base, {}, batch=BATCH, seq=SEQ, seed=s,
                                          derivation=derivation).gain[(name, 0)]
                       for s in hashed_seeds(SEEDS, SEED_BLOCK)])
    return predicted, values, sampling_sds(SEEDS, 2) * values.std() / np.sqrt(SEEDS) / values.mean()


def assert_within_budget(graph, optimizer, base, name):
    """``name``'s derived first-step gain is within `GAIN_BUDGET` plus sampling of the shipped step's."""
    predicted, values, margin = ratio(graph, optimizer, base, name)
    assert abs(predicted / values.mean() - 1) <= GAIN_BUDGET + margin, (
        f"{name}: derived {predicted:.4g}, measured {values.mean():.4g} (relative margin {GAIN_BUDGET + margin:.3f})")


def head_graph(norm, act_before=None, act_after=None):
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
    ms = predict(head_graph({"kind": "l2", "clamp": True}, "tanh"), SGD, BASE, {"width": 1.0}, BATCH,
                 SEQ).forward["before"][0].rms ** 2
    graph = head_graph({"kind": "l2", "clamp": True, "eps": float(np.sqrt(BASE["head"] * ms))}, "tanh")
    with pytest.raises(UnsupportedFirstStepError, match=r"head_norm: its clamp at .* within a factor 1/FIXED_EPS"):
        predict(graph, SGD, BASE, {"width": 1.0}, BATCH, SEQ)
    assert_within_budget(head_graph({"kind": "l2", "clamp": True}, "tanh"), SGD, BASE, "readout")


@pytest.mark.parametrize("optimizer", [ADAM, SGD], ids=["adam", "sgd"])
def test_a_one_entry_norm_feeding_an_activation_misses_the_readout_gain(optimizer):
    """An RMS norm over one Gaussian entry (eps 1e-12) outputs sign(x): its backward is refused (E 1/m infinite), its
    forward is now derived, and W is the only refused use. The tanh after it reads its input as Gaussian of that RMS
    (E tanh(z)^2 = 0.394 at z ~ N(0, 1)) where it is +-1 (tanh(1)^2 = 0.580), and no statement says so: the readout's
    gain was ~21% low under Adam, ~35% under SGD (at 4 entries 15% under SGD). A norm over Gaussian rows marks its
    entries as a direction's coordinates (`Stat.direction`): a rule reading them as Gaussian refuses them over at most
    2 degrees of freedom and states its O(1/n) error above; the norm alone, read by the readout, stays derived."""
    graph = head_graph({"kind": "rms", "eps": 1e-12}, act_after="tanh")
    with pytest.raises(UnsupportedFirstStepError, match=r"coordinates of a uniform direction over 1 degrees"):
        predict(graph, optimizer, {**BASE, "head": 1, "heads": 32, "d": 32}, {"width": 1.0}, BATCH, SEQ)
    assert NORMALISED_COORDINATES in predict(graph, optimizer, {**BASE, "head": 4, "heads": 8, "d": 32},
                                             {"width": 1.0}, BATCH, SEQ).stated
    assert_within_budget(head_graph({"kind": "rms", "eps": 1e-12}), optimizer,
                         {**BASE, "head": 1, "heads": 32, "d": 32}, "readout")


@pytest.mark.parametrize("optimizer", [ADAM, SGD], ids=["adam", "sgd"])
def test_a_fixed_group_norm_feeding_an_activation_is_stated(optimizer):
    """Over a fixed head of 8 the coordinates' gap from a Gaussian is a constant factor at every width, O(1/8): read as
    Gaussian and stated, every use derived."""
    g = Graph()
    feats, heads_, head = g.dim("feats"), g.dim("heads", width=1), g.dim("head")
    d, out = g.dim("d", width=1), g.dim("out")
    q = g.linear(g.norm(g.input("x", feats, encoding="dense"), "in_norm", gain=False), (heads_, head), "W")
    q = g.act(g.norm(q, "head_norm", over=(head,), gain=False), "tanh", "after")
    g.loss(g.linear(g.reshape(q, (d,), "merge"), out, "readout"))
    constants = predict(g, optimizer, {**BASE, "heads": 4, "head": 8, "d": 32}, {"width": 1.0}, BATCH, SEQ)
    assert NORMALISED_COORDINATES in constants.stated and not constants.refused
    assert set(constants.params) == {("W", 0), ("readout", 0)}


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
def test_scores_of_normalised_q_k_are_stated(optimizer):
    """q . k over a head of 8 normalised coordinates (fixed, GDN's form) or a growing one is not Gaussian: the scores'
    rule reads it as Gaussian and states so (`NORMALISED_COORDINATES`); every use is derived."""
    base = {"vocab": 64, "d": 32, "heads": 4, "head": 8}
    for head_grows in (False, True):
        constants = predict(qk_normalised(head_grows), optimizer, base, {"width": 1.0}, 2, 4)
        assert NORMALISED_COORDINATES in constants.stated and not constants.refused
        assert set(constants.params) == {(n, 0) for n in ("embed", "W_q", "W_k", "W_v", "readout")}


def test_the_stated_size_of_reading_normalised_coordinates_as_gaussian():
    """`NORMALISED_COORDINATES`' calibration point: a tanh after an RMS norm over 4 Gaussian entries puts the readout's
    SGD gain at 0.85 of the executed step, within sampling."""
    graph = head_graph({"kind": "rms", "eps": 1e-12}, act_after="tanh")
    predicted, values, margin = ratio(graph, SGD, {**BASE, "head": 4, "heads": 8, "d": 32}, "readout")
    assert abs(predicted / values.mean() - 0.85) <= 0.85 * margin


def test_a_norm_read_at_its_mean_keeps_its_input_mark():
    """A norm over 2 Gaussian entries, merged, then RMS-normalised over the growing width (read at its mean: a rescale
    by a near-constant), then tanh: the mark survives the second norm and the tanh refuses at 2 degrees of freedom."""
    g = Graph()
    feats, heads_, head = g.dim("feats"), g.dim("heads"), g.dim("head", width=1)
    d, out = g.dim("d", width=1), g.dim("out")
    q = g.linear(g.norm(g.input("x", feats, encoding="dense"), "in_norm", gain=False), (heads_, head), "W")
    q = g.reshape(g.norm(q, "head_norm", over=(head,), gain=False), (d,), "merge")
    g.loss(g.linear(g.act(g.norm(q, "d_norm", gain=False), "tanh", "after"), out, "readout"))
    for optimizer in (ADAM, SGD):
        with pytest.raises(UnsupportedFirstStepError, match=r"op kind 'act'.*over 2 degrees of freedom"):
            predict(g, optimizer, {**BASE, "heads": 16, "head": 2, "d": 32}, {"width": 1.0}, BATCH, SEQ)


ROWS = 200_000
DRAWS = 48


def coordinates(n, rows):
    """RMS-normalised Gaussian rows of ``n`` entries: a uniform direction's coordinates times n^1/2."""
    x = torch.randn(rows, n, dtype=torch.float64)
    return x / x.square().mean(-1, keepdim=True).sqrt()


def entry_law(samples):
    """(E|y| / RMS, kurtosis) per sample tensor: their means and the sampling margin of each mean."""
    laws = np.array([[(y.abs().mean() / y.square().mean().sqrt()).item(),
                      (y.pow(4).mean() / y.square().mean() ** 2).item()] for y in samples])
    return laws.mean(0), sampling_sds(len(samples), 4) * laws.std(0) / np.sqrt(len(samples))


def projected(n, outputs, init):
    """An RMS norm over each head of ``n`` Gaussian entries, then a linear over the head to ``outputs``: P's law."""
    g = Graph()
    heads_, head, e, d, out = g.dim("heads", width=1), g.dim("head"), g.dim("e"), g.dim("d", width=1), g.dim("out")
    q = g.norm(g.input("x", (heads_, head), encoding="dense"), "head_norm", over=(head,), gain=False)
    g.loss(g.linear(g.reshape(g.linear(q, e, "P", over=(head,)), (d,), "merge"), out, "readout"))
    return predict(g, SGD, {"heads": 8, "head": n, "e": outputs, "d": 8 * outputs, "out": 16}, {"width": 1.0}, BATCH,
                   SEQ, init_law=init)


def executed_projection(n, outputs, init):
    """The shipped init laws' maps of RMS-normalised rows over ``n`` entries, one sample per weight draw."""
    torch.manual_seed(outputs)
    samples = []
    for _ in range(DRAWS):
        w = torch.empty(outputs, n, dtype=torch.float64)
        orthogonal_(w, 1.0, 1, outputs) if init == "orthogonal" else uniform_(w, 1.0)
        samples.append(coordinates(n, ROWS // DRAWS) @ w.T)
    return entry_law(samples)


@pytest.mark.parametrize(("outputs", "init"), [(3, "orthogonal"), (16, "orthogonal"), (3, "uniform"),
                                               (16, "uniform")])
def test_a_fixed_fan_in_keeps_a_directions_law_only_through_orthogonal_rows(outputs, init):
    """Orthonormal rows (3 <= 4 outputs) give each output the direction's coordinate law, rescaled (E|y| / RMS, kurtosis
    as executed); 16 rows of orthonormal columns or uniform entries mix it (executed kurtosis ~2.4-2.6, not the
    coordinates' 2.0, which the rule carried): read as Gaussian, the mark kept, and stated."""
    constants = projected(4, outputs, init)
    stat = constants.forward["P"][0]
    law, margin = executed_projection(4, outputs, init)
    assert stat.direction == 4
    carried = constants.forward["head_norm"][0]
    if (outputs, init) == (3, "orthogonal"):
        assert np.all(abs(np.array([stat.abs / stat.rms, stat.kurt]) - law) <= margin)
        assert NORMALISED_COORDINATES not in constants.stated
    else:
        assert stat.abs_mean is None and stat.kurt == 3.0 and NORMALISED_COORDINATES in constants.stated
        assert abs(carried.kurt - law[1]) > margin[1]


def test_a_layer_norm_of_an_input_with_a_mean_reads_its_output_as_gaussian():
    """linear -> offset 2 -> LayerNorm over the growing d: centring removes the mean that the input's raw moments
    (kurtosis 1.72, E|x| / RMS 0.902, which the rule carried) include. Read as Gaussian, within the centred
    coordinates' O(1/n) gap (kurtosis 3 (n - 1) / (n + 1)) plus sampling of the executed op."""
    g = Graph()
    feats, d, out = g.dim("feats"), g.dim("d", width=1), g.dim("out")
    h = g.linear(g.norm(g.input("x", feats, encoding="dense"), "in_norm", gain=False), d, "W")
    h = g.norm(g.offset(h, "off", value=2.0), "ln", kind="layer", gain=False)
    g.loss(g.linear(g.act(h, "tanh", "t"), out, "readout"))
    n = 64
    constants = predict(g, SGD, {"feats": 32, "d": n, "out": 16}, {"width": 1.0}, BATCH, SEQ)
    stat, offset = constants.forward["ln"][0], constants.forward["off"][0]
    torch.manual_seed(0)
    law, margin = entry_law([F.layer_norm(torch.randn(ROWS // DRAWS, n, dtype=torch.float64) + 2.0, (n,))
                             for _ in range(DRAWS)])
    gap = 3 - 3 * (n - 1) / (n + 1)
    assert stat.abs_mean is None and stat.kurt == 3.0
    assert abs(stat.abs / stat.rms - law[0]) <= gap + margin[0] and abs(stat.kurt - law[1]) <= gap + margin[1]
    assert abs(offset.kurt - law[1]) > gap + margin[1]


def roped(kind):
    """A ``kind`` norm over each head of 4 Gaussian entries, rotated pairwise (rope over the head), tanh, readout."""
    g = Graph()
    feats, heads_, head, d, out = (g.dim("feats"), g.dim("heads", width=1), g.dim("head"), g.dim("d", width=1),
                                   g.dim("out"))
    q = g.linear(g.norm(g.input("x", feats, encoding="dense"), "in_norm", gain=False), (heads_, head), "W")
    q = g.rope(g.norm(q, "head_norm", over=(head,), gain=False, kind=kind), "rot", over=head)
    g.loss(g.linear(g.act(g.reshape(q, (d,), "merge"), "tanh", "t"), out, "readout"))
    return predict(g, ADAM, {"feats": 32, "heads": 4, "head": 4, "d": 16, "out": 16}, {"width": 1.0}, BATCH, SEQ)


@pytest.mark.parametrize("kind", ["rms", "layer"])
def test_rope_keeps_a_directions_law_only_where_its_rotation_preserves_it(kind):
    """An RMS norm's direction is uniform over the head: rotating its pairs keeps the coordinate law (as executed by the
    shipped rope). LayerNorm's lies in the centred subspace, which the rotation moves: executed, the coordinates' law
    is a position-dependent mixture (not the carried 1.8), read as Gaussian and stated."""
    constants = roped(kind)
    stat, normed = constants.forward["rot"][0], constants.forward["head_norm"][0]
    torch.manual_seed(1)
    rows = (ROWS // DRAWS) // SEQ
    law, margin = entry_law([rope(torch_ops.norm(torch.randn(rows, SEQ, 1, 4, dtype=torch.float64), (-1,), kind=kind),
                                  1) for _ in range(DRAWS)])
    assert stat.direction == normed.direction
    if kind == "rms":
        assert np.all(abs(np.array([stat.abs / stat.rms, stat.kurt]) - law) <= margin)
    else:
        assert stat.abs_mean is None and stat.kurt == 3.0 and NORMALISED_COORDINATES in constants.stated
        assert abs(normed.kurt - law[1]) > margin[1]


def drawn(head):
    """A norm over each head of ``head`` Gaussian entries (eps 0.5), merged, then a hidden map P and the readout."""
    g = Graph()
    feats, heads_, size, d, out = (g.dim("feats"), g.dim("heads"), g.dim("head", width=1), g.dim("d", width=1),
                                   g.dim("out"))
    q = g.linear(g.norm(g.input("x", feats, encoding="dense"), "in_norm", gain=False), (heads_, size), "W")
    q = g.reshape(g.norm(q, "head_norm", over=(size,), gain=False, eps=0.5), (d,), "merge")
    g.loss(g.linear(g.linear(q, d, "P"), out, "readout"))
    return predict(g, MUON, {"feats": 32, "heads": 8, "head": head, "d": 8 * head, "out": 16}, {"width": 1.0}, BATCH,
                   SEQ)


def test_a_drawn_step_reads_a_directions_coordinates_as_gaussian():
    """Muon's step on P is read on a draw of i.i.d. Gaussian inputs (`DRAWN_STEP`): over a head of 2 the coordinates'
    law is not derived, so P's step is refused (only it, and W through the head norm's unbounded E 1/m); over 4 it is
    stated."""
    two = drawn(2)
    why = str(two.refused[("P", 0)])
    assert "drawn first step" in why and "over 2 degrees of freedom" in why
    assert set(two.refused) == {("P", 0), ("W", 0)} and set(two.params) == {("readout", 0)}
    four = drawn(4)
    assert not four.refused and NORMALISED_COORDINATES in four.stated


def gained_heads():
    """x -> RMSNorm -> W (heads x head) -> RMS norm with a gain over each head -> merged -> readout."""
    g = Graph()
    feats, heads_, head, d, out = (g.dim("feats"), g.dim("heads"), g.dim("head", width=1), g.dim("d", width=1),
                                   g.dim("out"))
    q = g.linear(g.norm(g.input("x", feats, encoding="dense"), "in_norm", gain=False), (heads_, head), "W")
    g.loss(g.linear(g.reshape(g.norm(q, "head_norm", over=(head,)), (d,), "merge"), out, "readout"))
    return g


POPULATION_SIZE = (1.03, 1.15)          # `POPULATION_GRADIENT`'s stated Adam over-estimate


@pytest.mark.parametrize("optimizer", [ADAM, SGD], ids=["adam", "sgd"])
def test_a_norm_gain_reads_its_population_gradient(optimizer):
    """Every entry of a constant-init gain adds gain |xhat|^2 per use to the expected loss's gradient, of one sign
    (`population_gradient`), which the per-head gain's step lacked (0.72 (Adam) / 0.49 (SGD) of measured). Now within
    budget under SGD and within `POPULATION_GRADIENT`'s stated over-estimate under Adam, which it states. Its
    gradient's input carries the normalised coordinates' E|x|."""
    graph = gained_heads()
    constants = predict(graph, optimizer, BASE, {"width": 1.0}, BATCH, SEQ)
    assert POPULATION_GRADIENT in constants.stated
    xhat, normed = constants.params[("head_norm", 0)].law.x, constants.forward["head_norm"][0]
    assert xhat.abs == pytest.approx(normed.abs, rel=1e-12)
    if optimizer is SGD:
        assert_within_budget(graph, optimizer, BASE, "head_norm")
        return
    predicted, values, margin = ratio(graph, optimizer, BASE, "head_norm")
    low, high = POPULATION_SIZE
    assert low - margin <= predicted / values.mean() <= high + margin
