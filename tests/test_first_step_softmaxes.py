"""First-step rules of `feature_softmax` and `sink_softmax` (`Primitive.first_step`) against the shipped execution.

Gains: predictions from the primitives' rules (`step_constants.step_constants`), measurements from the shipped path
(`validate.measure_first_step`: `GraphModel`, `EngineOptimizer`, float64) at hashed seeds. Error budget per gain: the
model error `TOLERANCES` states per configuration (at most 25%, the documented accuracy of the covered primitives'
first-step rules, `NEW_PRIMITIVES` in `tests/step_constants_cases.py`) plus the sampling margin of the seed sample (`assert_gains_within`). Each rule has a
mutant the comparison catches. Op-level statistics: the rule's moments against the executed op by Monte Carlo, at a
stated sampling tolerance.
"""
from tensor_engine.objectives import CROSS_ENTROPY
import copy
import dataclasses
import functools
import math
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from tensor_engine import ADAM, SGD, Graph, Mono, derive_for
from tensor_engine.claims import SINK_SOFTMAX_BACKWARD_SECOND_MOMENT
from tensor_engine.graph import DENSE
from tensor_engine.primitives import feature_softmax, sink_softmax, softmax
from tensor_engine.primitives.base import UnsupportedFirstStepError
from tensor_engine.primitives.softmax import row_law
from tensor_engine.softmax_moments import BUDGET, PowerSums, Row, power_sum
from tensor_engine.step_constants import Stat, StepContext
from tensor_engine.validate import _backward_pass, measure_first_step
from tests import bands
from tests.cached import cache
from tests.known_misses import listed
from tests.step_constants_cases import assert_gains_within, hashed_seeds, predict

GATE_BASE = {"vocab": 64, "d": 64, "n": 8}
SCORE_ENERGY_BUDGET = 0.10  # budget: the score-row law's row-energy error, unbounded (findings 2026-11-25)
SINK_BASE = {"feats": 16, "vocab": 16, "d": 32, "heads": 8, "head_dim": 2, "classes": 8}
# Model error per configuration (the sampling margin comes on top). Achieved |predicted / measured - 1| at 100 seeds
# (theory leaves the first-step model's finite-batch error open, so these are measured bounds just above the worst
# parameter): gate Adam 8x4 worst 0.115 (readout); gate SGD 8x4 0.058; sink Adam 4x8 0.132 (the sink logit's own
# gradient). The rest stay at 0.25 because the worst parameter is near it: gate Adam 1x1 0.244 (W_gate: one use,
# non-Gaussian rows), sink SGD 4x8 0.233 (W_k); the 16x8 SGD pins sit beyond it.
TOLERANCE = 0.25
TOLERANCES = {("gate", ADAM, 8, 4): 0.15, ("gate", SGD, 8, 4): 0.10, ("sink", ADAM, 4, 8): 0.15}
SEED_BLOCK = 5          # `hashed_seeds` block; 0-3 are step_constants_cases'


def gated_mlp() -> Graph:
    """A feature-softmax gate over n fixed entries on an MLP branch: out(softmax(W_gate h) * W_val h)."""
    g = Graph()
    vocab, d, n = g.dim("vocab"), g.dim("d", width=1), g.dim("n")
    h = g.norm(g.linear(g.input("tokens", vocab), d, "embed"), "ln", gain=False)
    gate = g.feature_softmax(g.linear(h, n, "W_gate"), n, "gate")
    g.loss(g.linear(g.mul(gate, g.linear(h, n, "W_val"), "gated"), vocab, "out"), CROSS_ENTROPY)
    return g


def sink_attention(keys: str = "dense", values: str = "dense", zero_init: bool = True, sink: bool = True) -> Graph:
    """Causal attention with a learned sink per head (``sink``; else a plain softmax, the control); queries from dense
    inputs, keys and values from dense inputs (uncorrelated across positions) or a token lookup (``"tokens"``: two
    positions share a token, so correlated)."""
    g = Graph()
    feats, vocab, d = g.dim("feats"), g.dim("vocab"), g.dim("d", width=1)
    heads, hd = g.dim("heads"), g.dim("head_dim", width=1)
    dense = g.linear(g.input("x", feats, encoding=DENSE), d, "W_in")
    embed = g.linear(g.input("tokens", vocab), d, "embed") if "tokens" in (keys, values) else None
    source = {"dense": dense, "tokens": embed}
    q, k, v = (g.linear(x, (heads, hd), name) for x, name in ((dense, "W_q"), (source[keys], "W_k"),
                                                              (source[values], "W_v")))
    scores = g.contract(q, k, over=hd, name="scores", scale=Mono.of(width=-1))
    probs = (g.sink_softmax(scores, "probs", sink="sink", mask="causal", zero_init=zero_init) if sink
             else g.softmax(scores, "probs"))
    g.loss(g.linear(g.attend(probs, v, "attended"), g.dim("classes"), "W_out"), CROSS_ENTROPY)
    return g


GRAPHS = {"gate": (gated_mlp, GATE_BASE), "sink": (sink_attention, SINK_BASE),
          "plain": (functools.partial(sink_attention, sink=False), SINK_BASE)}


@cache
def _measurement_setup(name, optimizer):
    build, base = GRAPHS[name]
    graph = build()
    return graph, base, derive_for(graph, optimizer, init_independent_of=("depth",))


@cache
def _measured(name, optimizer, batch, seq, count):
    graph, base, derivation = _measurement_setup(name, optimizer)
    return tuple(measure_first_step(graph, optimizer, base, {"width": 1.0}, batch=batch, seq=seq, seed=s,
                                    derivation=derivation) for s in hashed_seeds(count, SEED_BLOCK))


def _check(name, optimizer, batch, seq, count=100, keep=lambda key: True, gaps=()):
    graph, base = GRAPHS[name]
    sc = predict(graph(), optimizer, base, {"width": 1.0}, batch, seq)
    assert_gains_within(sc, _measured(name, optimizer, batch, seq, count), keep,
                       lambda key: TOLERANCES.get((name, optimizer, batch, seq), TOLERANCE), gaps)
    return sc


# ----- feature_softmax ------------------------------------------------------------------------------------------------

@pytest.mark.slow
@pytest.mark.parametrize("optimizer, batch, seq", [(ADAM, 8, 4), (SGD, 8, 4), (ADAM, 1, 1)])
def test_a_feature_softmax_gate_has_the_measured_first_step(optimizer, batch, seq):
    sc = _check("gate", optimizer, batch, seq)
    assert feature_softmax.LOGIT_LAW in sc.rules_stated


@pytest.mark.slow
def test_an_uncentred_feature_softmax_backward_fails_the_comparison(monkeypatch):
    """Mutant: dx = p g (dropping -p <p, g>): the backward energy E Sum p^2 in place of the claim's."""
    true = feature_softmax.member_moments

    def uncentred(n, rms):
        m = true(n, rms)
        return feature_softmax.MemberMoments(m.sum_p2, m.sum_p4, m.sum_p2, m.root, m.energy_sq)
    monkeypatch.setattr(feature_softmax, "member_moments", uncentred)
    with pytest.raises(AssertionError, match="W_gate"):
        _check("gate", SGD, 8, 4)


def _normal_components(rng, samples, n, chunk):
    """Start one RNG cursor at each original full-sample component without storing its draws."""
    streams = []
    for _ in range(3):
        streams.append(copy.deepcopy(rng))
        for start in range(0, samples, chunk):
            rng.standard_normal((min(chunk, samples - start), n))
    return (*streams, rng)


def _correlated_logits(streams, samples, n, rms, rho):
    first, second = streams
    a = first.standard_normal((samples, n))
    b = rho * a + math.sqrt(1 - rho * rho) * second.standard_normal((samples, n))
    return torch.tensor(np.stack([a, b], axis=1) * rms)


def _moment_sums(x):
    return np.array([np.abs(x).sum(), (x ** 2).sum(), (x ** 4).sum(), (x[:, 0] * x[:, 1]).sum()])


@pytest.mark.parametrize("n, rms, rho, rho_g", [(8, 1.0, 0.5, 0.3), (4, 2.0, 0.9, -0.4), (16, 0.5, 0.0, 0.6)])
def test_the_feature_softmax_rule_has_the_executed_ops_moments(n, rms, rho, rho_g):
    """Two uses' logits correlated rho entry by entry, their weights' gradients rho_g, independent of the logits: the
    rule's statistics against `FeatureSoftmax.run` and its autograd, over 500k draws in chunks. The forward mean follows
    from normalization, with other moments within 2% and correlations within 0.01 (several standard errors)."""
    g = Graph()
    over = g.dim("n")
    gate = g.feature_softmax(g.input("x", over, encoding=DENSE), over, "gate")
    op = gate.producer
    sc = StepContext(SimpleNamespace(size=lambda dim: n), batch=1, seq_len=2, tracked=frozenset())
    primitive = feature_softmax.FeatureSoftmax()
    rule = primitive.first_step(op, [Stat(rms, rho)], None, sc)
    back = rule.backward(Stat(1.0, rho_g))[0]
    samples, chunk = 500_000, 10_000
    streams = _normal_components(np.random.default_rng(11), samples, n, chunk)
    p_sums, dx_sums = np.zeros(4), np.zeros(4)
    for start in range(0, samples, chunk):
        count = min(chunk, samples - start)
        x = _correlated_logits(streams[:2], count, n, rms, rho).requires_grad_(True)
        p = primitive.run(op, [x], None, None)
        p.backward(_correlated_logits(streams[2:], count, n, 1.0, rho_g))
        p_sums += _moment_sums(p.detach().numpy())
        dx_sums += _moment_sums(x.grad.numpy())
        del x, p
    p_abs, ms, p_fourth, p_cross = p_sums / (2 * samples * n)
    dx_abs, dms, dx_fourth, dx_cross = dx_sums / (2 * samples * n)
    assert rule.abs_mean == pytest.approx(p_abs, rel=1e-9)
    assert rule.kurt == pytest.approx(p_fourth / ms ** 2, rel=0.02)
    assert back.rms ** 2 == pytest.approx(dms, rel=0.02)
    assert back.abs == pytest.approx(dx_abs, rel=0.02)
    assert back.kurt == pytest.approx(dx_fourth / dms ** 2, rel=0.02)
    # Each cross-moment averages one product per pair, while its denominator averages both squares.
    assert rule.uses.within[0, 1] == pytest.approx(2 * p_cross / ms, abs=0.01)
    assert back.uses.within[0, 1] == pytest.approx(2 * dx_cross / dms, abs=0.01)


def test_a_grouped_feature_softmax_is_still_refused():
    grouped = SimpleNamespace(kind="feature_softmax", attrs={"over": (), "axis": 1, "groups": (0, 0, 1)})
    with pytest.raises(UnsupportedFirstStepError, match="groups of a position axis"):
        feature_softmax.FeatureSoftmax().first_step(grouped, [Stat(1.0)], None, None)


# ----- sink_softmax ---------------------------------------------------------------------------------------------------

@pytest.mark.slow
@pytest.mark.parametrize("optimizer", [ADAM, SGD])
def test_sink_attention_has_the_measured_first_step(optimizer):
    sc = _check("sink", optimizer, 4, 8)
    assert sink_softmax.SINK_ROWS in sc.rules_stated


@pytest.mark.slow
@pytest.mark.parametrize("name", ["sink", "plain"])
def test_the_attention_layers_open_sgd_gap_at_16_by_8_is_pinned(name):
    """The attention layer's open SGD gap at 16 x 8 uses, not the sink's: its listed gaps (`tests/known_misses.py`)
    beyond the budget, so that it shows when it closes."""
    _check(name, SGD, 16, 8, 150, gaps={key for case, key in listed("softmax attention sgd gaps") if case == name})


@cache
def _score_energy(sink, count=300):
    """The executed E Sum_k dS_tk^2 (per row) over E dP_tk^2 (per entry) at the attention layer (``sink``; else the
    plain-softmax control), 4 x 8 uses: the per-seed (rows, entries)."""
    graph, base, derivation = _measurement_setup("sink" if sink else "plain", ADAM)
    rows, entries = [], []
    for seed in hashed_seeds(count, SEED_BLOCK + 1):
        _, _, _, rec, _ = _backward_pass(graph, ADAM, base, {"width": 1.0}, batch=4, seq=8, seed=seed,
                                         base_depth=None, data=None, derivation=derivation,
                                         init_independent_of=("depth",))
        rows.append(float((rec["scores"][0].grad ** 2).sum(2).mean()))
        entries.append(float((rec["probs"][0].grad ** 2).mean()))
        del rec
    return rows, entries


def _check_score_energy(sink):
    """The engine's score-gradient row energy per unit weight-gradient variance (`ScoreRows.energy`: the claims' row
    energy over the row law) against the executed one, within `SCORE_ENERGY_BUDGET` plus the sampling margin (the plain
    softmax's measured error on this quantity here is 4%, the sink's 6.5%)."""
    sc = predict(sink_attention(sink=sink), ADAM, SINK_BASE, {"width": 1.0}, 4, 8)
    rows, entries = _score_energy(sink)
    predicted = sc.backward["scores"][0] / sc.backward["probs"][0]
    ratio, error = np.mean(rows) / np.mean(entries), bands.ratio_rel(rows, entries, predicted)
    assert abs(ratio / predicted - 1) <= SCORE_ENERGY_BUDGET + error, (predicted, ratio, error)


@pytest.mark.slow
@pytest.mark.parametrize("sink", [True, False])
def test_the_score_rows_energy_is_the_executed_one(sink):
    _check_score_energy(sink)


@pytest.mark.slow
def test_score_rows_without_the_sink_slot_fail_the_energy_check(monkeypatch):
    """Mutant: the rows' energy averaged over rows without the sink slot (17% above the sink rows' here)."""
    true = PowerSums.expect
    monkeypatch.setattr(PowerSums, "expect", lambda energy, row: true(energy, dataclasses.replace(row, sink=None)))
    with pytest.raises(AssertionError):
        _check_score_energy(True)


@pytest.mark.slow
def test_a_sink_gradient_without_its_population_part_fails_the_comparison(monkeypatch):
    """Mutant: the sink's population gradient (it shrinks every weight, coherently over the uses) dropped. At 16 x 8
    uses it is most of the sink's SGD gain: the rule passes there (the other gains: the pinned gap above) and the
    mutant does not."""
    def sink(key):
        return key[0] == "sink"
    _check("sink", SGD, 16, 8, 150, sink)
    monkeypatch.setattr(sink_softmax, "sink_shrink", lambda law, values: np.zeros(len(law.visible)))
    with pytest.raises(AssertionError, match="'sink'"):
        _check("sink", SGD, 16, 8, 150, sink)


@pytest.mark.parametrize("keys, values, zero_init, reason", [
    ("tokens", "dense", True, "keys correlated across positions"),
    ("dense", "tokens", True, "values correlated across positions"),
    ("dense", "dense", False, "a drawn sink logit")])
def test_sink_attention_refuses_what_its_row_law_does_not_carry(keys, values, zero_init, reason):
    with pytest.raises(UnsupportedFirstStepError, match=reason):
        predict(sink_attention(keys, values, zero_init), ADAM, SINK_BASE, {"width": 1.0}, 2, 4)


def test_the_sink_claim_is_the_executed_ops_backward():
    """`sink_softmax`'s autograd Jacobian J (scores and sink): for uncorrelated unit weight gradients E dS_k^2 = Sum_j
    J_jk^2 is the claim's per-key form, summed its row energy, and E db^2 its part 2, exactly."""
    s, b = torch.tensor([0.3, -1.2, 0.8, 2.0], dtype=torch.float64), torch.tensor(0.4, dtype=torch.float64)

    def weights(scores, sink):
        return sink_softmax.sink_softmax(scores.view(1, 1, 4), sink.view(()))[0, 0]
    js, jb = torch.autograd.functional.jacobian(weights, (s, b))
    p = weights(s, b).numpy()
    sink_weight = 1 - p.sum()
    keys = (js.numpy() ** 2).sum(axis=0)
    assert keys == pytest.approx(p ** 2 * (1 - 2 * p + (p ** 2).sum()), rel=1e-12)
    assert keys.sum() == pytest.approx(SINK_SOFTMAX_BACKWARD_SECOND_MOMENT.formula(p), rel=1e-12)
    assert (jb.numpy() ** 2).sum() == pytest.approx(sink_weight ** 2 * (p ** 2).sum(), rel=1e-12)


def _diagonal(visible, keep=None):
    """`sink_moments`' M_tt at independent unit values, the row law's moment tables kept at the keys ``keep`` (None:
    all) and zero elsewhere."""
    tables = softmax.row_moments.__wrapped__

    def kept(*args):
        return {key: value if keep is None or key == keep else 0.0 for key, value in tables(*args).items()}
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(softmax, "row_moments", kept)
        return np.diag(sink_softmax.sink_moments(row_law(visible, 1.3, 4, sink=0.0), np.eye(len(visible)))[0])


def test_the_sink_moments_diagonal_is_the_claims_part_two_on_the_row_law():
    """`sink_moments`' M_tt at independent unit values is E[p_sink^2 Sum p^2] (claim part 2), p_sink = 1 - Sum p: the row
    law's patterns against the polynomial's exact expectation. M is linear in the moment tables, each within `BUDGET` of
    its value, so it lies within BUDGET Sum_k |M(table k alone)| of the exact law's; the polynomial within its bound."""
    visible = np.tril(np.ones((5, 5), dtype=bool))
    within = _diagonal(visible)
    keys = softmax.row_moments(5, 0, 1.3, 4, 0.0)
    spread = BUDGET * sum(np.abs(_diagonal(visible, key)) for key in keys)
    sink_weight = PowerSums(((1.0, ()),)) - power_sum(1)
    for t in range(5):
        exact = (sink_weight * sink_weight * power_sum(2)).expect(Row(t + 1, 0, 1.3, 0.0))
        assert abs(within[t] - exact.value) <= spread[t] + exact.bound
