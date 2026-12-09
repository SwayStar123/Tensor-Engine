"""First-step comparisons for the at-mean reading and its controls."""
import dataclasses
import importlib
import math

import numpy as np
import pytest
import torch

from tensor_engine import ADAM, Graph
from tensor_engine.along import Along
from tensor_engine.latent import Latent, valued
from tensor_engine.primitives import PRIMITIVES
from tensor_engine.step_constants import GAUSSIAN_ROWS, SCALED_ROWS, Stat, StepContext
from tensor_engine.torch_model import GraphModel
from tensor_engine.torch_ops import act
from tests import bands
from tests.first_step_mhc_cases import (BASE, BATCH, BUDGET, LOST_DIRECTIONS, SEED_BLOCK, SEQ, _assert_listed_misses,
                                        _back, _latent_rule, _local, _misses, _model, _predict)
from tests.step_constants_cases import hashed_seeds, refused

step_constants_module = importlib.import_module("tensor_engine.step_constants")


@pytest.mark.parametrize("name", ["sgd", "adam"])
def test_fresh_summands_carry_normalisation_orthogonality_with_nonzero_mean(name):
    case = "summed_fresh"
    assert _misses(case, name, _predict(case, name)) == []


def test_a_shifted_activation_input_matches_the_executed_step():
    """A shifted activation input keeps independent entries, so Muon is not refused."""
    assert _misses("offset_act", "muon", _predict("offset_act", "muon")) == []


@pytest.mark.parametrize("case", ["offset_act"])
def test_graphs_without_correlated_streams_keep_their_muon_constants(monkeypatch, case):
    """Without copies along a fixed axis the along changes nothing for Muon: the constants equal those with the law
    guard switched off, and nothing is refused."""
    predicted = {key: step.gain for key, step in _predict(case, "muon").params.items()}
    monkeypatch.setattr(step_constants_module, "_law_entries", lambda op, law, entrywise: None)
    assert predicted == {key: step.gain for key, step in _predict(case, "muon").params.items()}


def _at_mean(monkeypatch):
    """Mutant: the normalisation reads a statistic of per-use factors or atoms at its mean (the rule before the latent
    reading)."""
    norm = PRIMITIVES["norm"]
    rule = type(norm).first_step
    monkeypatch.setattr(type(norm), "first_step", lambda self, op, xs, y, sc: rule(
        self, op, [dataclasses.replace(x, gated=False, atom=None) for x in xs], y, sc))


@pytest.mark.parametrize("name", ["sgd", "adam"])
def test_the_latent_reading_matches_sharpened_gates_where_the_at_mean_reading_misses(name):
    """Conditioning resolves the sharpened gates' direction and matches execution."""
    assert _misses("written_sharp", name, _predict("written_sharp", name, 8, 16), None, 8, 16) == []


def test_a_source_read_from_gaussian_rows_carries_their_chi2_scale():
    """`SCALED_ROWS`: W_post reads the embedding's i.i.d. Gaussian rows, so its outputs are Gaussian of a variance a
    chi^2_d / d scales, kurtosis 3 (1 + 2 / d) = 3.19 at d = 32: the conditioned draws have it within their sampling
    band, as the executed outputs over 64 seeds do; without the scale (mutant) they have a Gaussian's 3."""
    model = _model("written_sharp", ADAM)
    op = model.graph.tensors["W_post"].producer
    sc = StepContext(model.ctx, batch=8, seq_len=16, tracked=frozenset())
    source, row = Stat(1.0, along=Along(0.0), row=SCALED_ROWS), Stat(1.0, row=GAUSSIAN_ROWS)
    normals = np.random.default_rng(0).standard_normal((20000, 5))

    def kurtosis(fourth, second):
        """The kurtosis of the pooled draws and its relative half-width over the independent units' own fourth and
        second moments (the delta method: the draw of kurtosis - 1 is linear in them)."""
        linear = fourth / fourth.mean() - 2 * second / second.mean()
        return fourth.mean() / second.mean() ** 2, bands.mean(linear, tests=3)

    def conditioned(stat):
        values = [Latent({0: 0}, 4, {"e": 4}, z, np.zeros(4)).condition(0, op, [row], stat, sc, "e").value
                  for z in normals]
        return kurtosis(np.array([np.mean(v ** 4) for v in values]), np.array([np.mean(v ** 2) for v in values]))
    fourths, seconds = [], []
    for seed in hashed_seeds(64, SEED_BLOCK):
        torch.manual_seed(seed)
        seeded = GraphModel(model.graph, model.derivation, model.rules, model.shape).double()
        _, recorded = seeded(torch.randint(0, BASE["vocab"], (8, 16)), record=True)
        executed = recorded["W_post"][0].detach().numpy().ravel()
        fourths.append(np.mean(executed ** 4))
        seconds.append(np.mean(executed ** 2))
    measured, measured_band = kurtosis(np.array(fourths), np.array(seconds))
    chi2_kurtosis = 3 * (1 + 2 / BASE["d"])
    latent, latent_band = conditioned(source)
    assert latent == pytest.approx(chi2_kurtosis, rel=latent_band)
    assert measured == pytest.approx(chi2_kurtosis, rel=measured_band)
    gaussian, gaussian_band = conditioned(dataclasses.replace(source, row=GAUSSIAN_ROWS))
    assert gaussian == pytest.approx(3.0, rel=gaussian_band)


@pytest.mark.parametrize("case", ["norm_stack", "norm_stack_vocab4"])
@pytest.mark.parametrize("batch, seq", [(8, 16), (2, 32)])
@pytest.mark.parametrize("name", ["adam", "sgd"])
def test_a_plain_norm_stack_pins_its_listed_misses(case, name, batch, seq):
    """No streams: every gain within budget of the executed step but the listed misses (`tests/known_misses.py`),
    which pin all of vocab 4's under SGD."""
    _assert_listed_misses(case, name, _predict(case, name, batch, seq), batch, seq)


@pytest.mark.parametrize("name", ["adam", "sgd"])
def test_the_at_mean_reading_misses_the_sharpened_gate_step(name):
    """On a draw of small gates, substituting the population power misses even with the exact copy projector."""
    from tensor_engine.constants import act_rms

    graph = Graph()
    n, d = graph.dim("n"), graph.dim("d", width=1)
    gates = graph.act(graph.input("logits", n, encoding="dense"), "sigmoid", "gates")
    copies = graph.expand(gates, (n, d), "copies", new=(1,))
    norm = graph.norm(copies, "norm", gain=False, eps=0.0)
    sharp = 4.0
    logits = sharp * torch.tensor([-1.0, -0.5, -1.5, -2.0], dtype=torch.float64)
    sc = _local({n: logits.numel(), d: 8})
    normal = Stat(1.0, along=Along(0.0))
    conditioned = valued(act(logits, "sigmoid").numpy(), normal, sc, (n,))
    rows = dataclasses.replace(conditioned, row=frozenset(copies.dims))
    gate_rule = _latent_rule(gates, [logits.numpy()], sc)

    def covariance(rms):
        (dy,) = _back(norm, [dataclasses.replace(rows, rms=rms)], normal, sc)
        (dg,) = _back(copies, [conditioned], dy, sc)
        (dl,) = gate_rule.backward(dg)
        return dl.rms ** 2 * dl.stored_second(logits.numel())

    def execute(z):
        value = z.reshape(1, 1, -1)
        for t in (gates, copies, norm):
            op = t.producer
            value = PRIMITIVES[op.kind].run(op, [value], None, sc.ctx)
        return value.flatten()

    j = torch.autograd.functional.jacobian(execute, logits).numpy()
    actual = j.T @ j
    np.testing.assert_allclose(covariance(rows.rms), actual, rtol=1e-12)
    at_mean = covariance(act_rms("sigmoid", sharp))

    def gain(cov):
        variances = cov.diagonal()
        return variances.sum() if name == "sgd" else np.sqrt((2 / math.pi) * variances).sum()

    assert abs(gain(at_mean) / gain(actual) - 1) > BUDGET[name]


@pytest.mark.parametrize("case", ["summed_sigmoids", "summed_sigmoids_shifted"])
@pytest.mark.parametrize("name", ["sgd", "adam"])
def test_shared_nonlinear_summands_refuse_normalisation_orthogonality(case, name):
    """Every use before the add is refused; the head after it is derived."""
    _refuses_all_but_the_head(_predict(case, name), r"op kind 'add'.*lost directions for shared summands are not "
                              r"derived \(summand freshness is not established\)$")


def _refuses_all_but_the_head(constants, reason):
    assert {key[0] for key in constants.refused} == refused(constants, reason) != set()
    assert set(constants.params) == {("head", 0)}


@pytest.mark.parametrize(("case", "batch", "seq"), [
    *((case, BATCH, SEQ) for case in ("written_tanh", "written_tanh_two", "tanh_read", "written_tanh_relu",
                                     "written_relu", "written_shifted_gaussian", "lin_read",
                                     "written_tanh_offset_0.05", "written_sharp")),
    ("lin_read", 8, 32), ("written_tanh_offset_0.05", 8, 16), ("written_sharp", 8, 16),
])
@pytest.mark.parametrize("name", ["adam", "sgd"])
def test_an_at_mean_norm_cannot_supply_conditioned_directions(case, batch, seq, name, monkeypatch):
    _at_mean(monkeypatch)
    reason = (r"op kind 'act'.*lost directions are not derived \(the activation's per-use factors are unconditioned\)$"
              if case == "written_tanh_relu" else LOST_DIRECTIONS)
    _refuses_all_but_the_head(_predict(case, name, batch, seq), reason)
