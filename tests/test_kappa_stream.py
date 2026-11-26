"""Next-token streams (`DataLaw.stream`): targets are the inputs shifted, and the first step reads the dependence."""
import math

import pytest
import torch

from tensor_engine import ADAM, SGD, Graph
from tensor_engine.assumptions import DataLaw
from tensor_engine.errors import UnsupportedMeasurementError
from tensor_engine.tp import kappa, strata
from tensor_engine.tp.kappa import FirstStep, executed, first_steps
from tensor_engine.validate import draw_targets

from .tp_kappa_helpers import PROBE, REPLICAS, Z, _model, readout, zipf_stream

BASE = {"vocab": 8, "d_model": 16}
PERIODIC = DataLaw(stream=(0, 1, 2) * 20, vocab=8)      # each token determines the next
WALK = DataLaw(stream=torch.randint(0, 8, (40,), generator=torch.Generator().manual_seed(1)), vocab=8)
SEQ = PROBE["seq_len"]
COVERED = {**PROBE, "batch": 4}     # the periodic stream's strata each weigh >= 1/81: 64 replicas cover them


def _lookup_net() -> Graph:
    """Token ids -> embedding -> tanh -> W -> tanh -> a spherical readout onto the vocabulary (b_perp 0)."""
    g = Graph()
    vocab, d = g.dim("vocab"), g.dim("d_model", width=1)
    h = g.act(g.linear(g.input("tokens", vocab), d, "embed"), "tanh", name="h")
    g.loss(readout(g, g.act(g.linear(h, d, "W"), "tanh", name="h1"), vocab, "unembed"))
    return g


def _limit(optimizer, data: DataLaw, group: str, seed: int = 0, probe: dict = COVERED) -> FirstStep:
    (found,) = first_steps(_model(_lookup_net(), optimizer, BASE), optimizer, **{**probe, "data": data},
                           replicas=REPLICAS, groups={group}, seed=seed).values()
    assert isinstance(found, FirstStep), found
    return found


def _independent(data: DataLaw) -> DataLaw:
    """The stream's own unigram laws with the targets drawn independently of the inputs."""
    return DataLaw(*data.laws)


def test_a_stream_batch_is_windows_whose_targets_are_the_inputs_shifted():
    stream = torch.from_numpy(WALK.stream.ids.copy())
    windows = torch.stack([stream[(s + torch.arange(SEQ + 1)) % len(stream)] for s in range(len(stream))])
    tokens, targets, _ = kappa.probe(_lookup_net(), BASE, 64, SEQ, WALK, torch.Generator().manual_seed(0))
    assert torch.equal(targets[:, :-1], tokens[:, 1:])
    rows = torch.cat((tokens, targets[:, -1:]), 1)
    assert all(bool((windows == row).all(1).any()) for row in rows)        # each row a window of the circular stream
    with pytest.raises(ValueError, match="not the probe's"):
        kappa.probe(_lookup_net(), {**BASE, "vocab": 16}, 2, 2, WALK, torch.Generator())
    with pytest.raises(UnsupportedMeasurementError, match="stream"):
        draw_targets(WALK, 2, 2, 8)


def test_windows_cross_the_seam_and_repeat_starts_as_the_direct_calculation_reads_them():
    """Distinct ids 0..4 over vocab 8: a row's first token is its start s, and the whole window is (s + i) mod 5, the
    seam crossed by every s > 0 (seq_len + 1 = 5 tokens); 64 rows over 5 starts repeat starts, identically."""
    data = DataLaw(stream=range(5), vocab=8)
    tokens, targets, _ = kappa.probe(_lookup_net(), BASE, 64, SEQ, data, torch.Generator().manual_seed(3))
    rows = torch.cat((tokens, targets[:, -1:]), 1)
    assert torch.equal(rows, (rows[:, :1] + torch.arange(SEQ + 1)) % 5)
    assert (rows[:, 0] > 0).any() and len(torch.unique(rows[:, 0])) < len(rows)


def test_a_held_target_outside_the_step_classes_reads_the_direct_gain():
    """On the reduced classes a held-out target outside C (here one the stream never holds) reads (e_y - 1/K)^T fdot
    of the full fdot, whose classes outside C all take the rest row's alpha."""
    k, gen = 8, torch.Generator().manual_seed(4)
    step, held = torch.tensor([0, 1, 1, 0]), torch.tensor([1, 5, 0, 7])
    classes = kappa._classes(torch.full((k,), 1 / k, dtype=torch.float64), step, 4, False, gen, held)
    f, beta = torch.randn(4, 3, generator=gen, dtype=torch.float64), torch.zeros(4, dtype=torch.float64)
    full = (f[:, 2:] / (k - 2)).expand(4, k).clone()
    full[:, :2] = f[:, :2]
    direct = full[torch.arange(4), held] - full.mean(1)
    assert torch.allclose(classes.gain(f, beta), direct, rtol=0, atol=1e-14)
    with pytest.raises(ValueError, match="held-out targets for"):
        classes.gain(f[:3], beta[:3])


def test_a_streams_controls_have_mean_zero_exactly_under_window_sampling():
    """Every pair of one-row step and held-out windows enumerated: each kept control's mean is 0 to rounding (the
    multinomial dispersion is dropped: a window's positions are dependent)."""
    stream = torch.from_numpy(WALK.stream.ids.copy())
    windows = [stream[(s + torch.arange(SEQ + 1)) % len(stream)][None] for s in range(len(stream))]
    batches = [(w[:, :-1], w[:, 1:], {}) for w in windows]
    controls = torch.stack([kappa._controls(_lookup_net(), BASE, WALK, [step, held])
                            for step in batches for held in batches])
    assert controls.shape[1] == 2 and controls.abs().max() > 1e-3
    assert torch.allclose(controls.mean(0), torch.zeros(2, dtype=torch.float64), rtol=0, atol=1e-15)


@pytest.mark.parametrize("optimizer", [SGD, ADAM], ids=["sgd", "adam"])
def test_the_limit_bounds_the_executed_first_step_on_a_periodic_stream_and_an_independent_law_does_not(optimizer):
    """On the periodic stream the executed first step (held-out loss on the drawn next tokens) at width ratio 16 lies
    within the limit's error bounds plus Z of its own standard errors, in a and kappa. Negative control: the limit
    under the same unigram laws with independent targets puts a outside that band. W sits behind the spherical
    readout's norm, whose b_perp zero is derived under a pure sign step only (`kappa._perp`): Adam at eps 0."""
    probe = {**COVERED, "run": kappa.Run(eps=0.0)}
    if optimizer is SGD:
        (refused,) = first_steps(_model(_lookup_net(), SGD, BASE), SGD, **{**probe, "data": PERIODIC},
                                 replicas=2, groups={"W"}).values()
        assert "column response 1" in refused.reason, refused
    for group in ("W", "unembed") if optimizer is ADAM else ("unembed",):     # disjoint seeds: independent estimates
        found = _limit(optimizer, PERIODIC, group, probe=probe)
        independent = _limit(optimizer, _independent(PERIODIC), group, 2000, probe)
        run = executed(_model(_lookup_net(), optimizer, BASE, 16.0), optimizer, group, **{**probe, "data": PERIODIC},
                       seeds=range(1000, 1064))
        assert abs(run.a - found.a) <= Z * run.a_se + found.a_error, (group, run, found)
        assert abs(run.kappa - found.kappa) - Z * run.se <= found.error, (group, run, found)
        assert abs(run.a - independent.a) > Z * run.a_se + independent.a_error, (group, run, independent)


def test_a_stream_whose_tokens_determine_the_next_moves_the_held_out_gain_and_an_iid_one_does_not():
    """Witness: on the periodic stream the held-out a (its targets the actual next tokens) is beyond Z joint standard
    errors of the a under the same unigram laws drawn independently; on a stream of two tokens drawn i.i.d. the two
    agree within them (disjoint seeds: independent estimates). Each at a batch whose strata the replicas cover (the
    i.i.d. stream's at one window weigh >= 0.015)."""
    iid = DataLaw(stream=torch.randint(0, 2, (20000,), generator=torch.Generator().manual_seed(2)), vocab=8)
    for data, apart, probe in ((PERIODIC, True, COVERED), (iid, False, {**PROBE, "batch": 1})):
        stream = _limit(ADAM, data, "unembed", probe=probe)
        law = _limit(ADAM, _independent(data), "unembed", 2000, probe)
        assert (abs(stream.a - law.a) > Z * math.hypot(stream.a_se, law.a_se)) is apart, (stream, law)


def test_a_streams_first_step_reports_each_strata_weight_and_contribution():
    """`FirstStep.strata`: per stratum its weight (summing to 1) and its contributions to a and b at 2V, Richardson in
    the step, summing to the replicas' post-stratified a and b; none under a law."""
    stream, law = _limit(ADAM, PERIODIC, "unembed"), _limit(ADAM, _independent(PERIODIC), "unembed", 2000)
    m = stream.replicas.mean(0)
    assert stream.strata[:, 0].sum().item() == pytest.approx(1, abs=1e-12) and law.strata is None
    assert stream.strata[:, 1:].sum(0).tolist() == pytest.approx([((4 * m[10] - m[8]) / 3).item(),
                                                                  ((4 * m[11] - m[9]) / 3).item()])


def test_a_partition_left_uncovered_refuses_the_limit_and_the_executed_step(monkeypatch):
    """At two replicas the walk's cells merge into one bin both replicas hold, and the limit computes (unbounded at
    two replicas, by its own error, not refused). Kept unmerged (its strata include weights near 4e-7 and 7e-5), some
    go uncovered; even with the weights' error radius taken as 1, far above that weight, no neighbour's mean stands
    in for them: the limit's first step and the executed comparator refuse, naming the uncovered weight
    (`strata.uncovered`)."""
    probe = {**PROBE, "run": kappa.Run(eps=0.0), "data": WALK}
    (found,) = first_steps(_model(_lookup_net(), ADAM, BASE), ADAM, **probe, replicas=2, groups={"unembed"}).values()
    assert isinstance(found, kappa.Unbounded) and (found.estimate.strata[:, 0] > 0).sum() == 1, found
    weights = strata.weights
    monkeypatch.setattr(strata, "weights", lambda data, rows, seq_len: (weights(data, rows, seq_len)[0], 1.0))
    monkeypatch.setattr(strata, "bins", lambda weight, *_: (torch.arange(weight.size), weight, 1.0))
    (found,) = first_steps(_model(_lookup_net(), ADAM, BASE), ADAM, **probe, replicas=2, groups={"unembed"}).values()
    assert "fewer than 2 effective replicas" in found.reason, found
    with pytest.raises(UnsupportedMeasurementError, match="fewer than 2 effective replicas"):
        executed(_model(_lookup_net(), ADAM, BASE, 16.0), ADAM, "unembed", **probe, seeds=range(2))


def test_a_repeated_seed_is_refused_before_it_counts_as_two_replicas():
    """seeds (0, 0) would draw one replica twice: two identical contributors to every bin, a spread of 0."""
    with pytest.raises(ValueError, match="repeated seed"):
        executed(_model(_lookup_net(), ADAM, BASE, 16.0), ADAM, "unembed", **{**PROBE, "data": WALK}, seeds=[0, 0])


def test_the_bins_are_fixed_by_the_exact_weights_before_any_sample():
    """Two seeds' replicas on the walk at 64 replicas: the same bins and weights, those `strata.bins` draws from the
    exact weights alone (4 windows of SEQ held positions), with more than one bin."""
    seen = [_limit(ADAM, WALK, "unembed", seed).strata[:, 0] for seed in (0, 1)]
    weight, radius = strata.weights(WALK, 4, SEQ)
    binned = torch.as_tensor(strata.bins(weight, radius, 64, 4 * SEQ)[1].reshape(-1))
    assert torch.equal(seen[0], seen[1]) and torch.equal(seen[0], binned) and (binned > 0).sum() > 1


@pytest.mark.slow
def test_a_zipf_stream_over_the_gpt2_vocabulary_reads_kappa_on_its_bins_at_192_replicas():
    """Arm (d)'s operating point, 1 window of 32 positions over K = 50304 (`zipf_stream`): its 12 cells, the lightest
    below 1e-6, merge into the two bins `strata.bins` draws at 192 replicas (each with two effective replicas except
    with probability within FAILURE), and the limit's first step bounds kappa away from 0 on them."""
    data = zipf_stream()
    (found,) = first_steps(_model(_lookup_net(), ADAM, {"vocab": data.vocab, "d_model": 16}), ADAM,
                           **{**PROBE, "batch": 1, "seq_len": 32, "data": data}, replicas=192,
                           groups={"unembed"}).values()
    assert isinstance(found, FirstStep), found
    weight, radius = strata.weights(data, 1, 32)
    _, binned, failure = strata.bins(weight, radius, 192, 32)
    assert (weight > 0).sum() == 12 and (binned > 0).sum() == 2 and failure <= strata.FAILURE
    assert torch.equal(found.strata[:, 0], torch.as_tensor(binned.reshape(-1)))
