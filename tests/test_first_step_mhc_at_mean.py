"""First-step comparisons for the at-mean reading and its controls."""
import dataclasses
import importlib

import numpy as np
import pytest
import torch

from tensor_engine import ADAM
from tensor_engine.along import Along
from tensor_engine.latent import Latent
from tensor_engine.primitives import PRIMITIVES
from tensor_engine.step_constants import GAUSSIAN_ROWS, SCALED_ROWS, Stat, StepContext
from tensor_engine.torch_model import GraphModel
from tests import bands
from tests.first_step_mhc_cases import BASE, BATCH, SEED_BLOCK, SEQ, _assert_listed_misses, _misses, _model, _predict
from tests.step_constants_cases import hashed_seeds

step_constants_module = importlib.import_module("tensor_engine.step_constants")


@pytest.mark.parametrize("case", ["summed_sigmoids", "summed_sigmoids_shifted"])
@pytest.mark.parametrize("name", ["sgd", "adam"])
def test_summands_of_nonzero_mean_carry_a_normalisation_orthogonality(case, name):
    """Each summand of the normalised sum takes its share of the orthogonality by its cosine with the sum, the means'
    cross term included: every gain within budget (no gated read, so the at-mean reading of the norm stands)."""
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
    """Sigmoid gates of pre-activation std x4 written into four streams (8 sequences of 16): conditioned on the latent
    every gain is within budget, where the at-mean reading misses W_post (0.60 SGD, 0.79 Adam:
    `test_the_at_mean_reading_of_a_gated_statistic_misses_the_executed_step`)."""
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
        """The kurtosis of the pooled draws and its relative half-width over the independent units' own fourth and second
        moments (the delta method: the draw of kurtosis - 1 is linear in them)."""
        return fourth.mean() / second.mean() ** 2, bands.mean(fourth / fourth.mean() - 2 * second / second.mean(), tests=3)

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


@pytest.mark.parametrize(("case", "name", "params", "batch", "seq"), [
    *((case, name, None, BATCH, SEQ) for case in ("written_tanh", "written_tanh_two", "tanh_read", "written_tanh_relu")
      for name in ("sgd", "adam")),
    ("written_relu", "adam", None, BATCH, SEQ),
    *(("written_shifted_gaussian", name, None, BATCH, SEQ) for name in ("sgd", "adam")),
    *(("lin_read", name, {"W_pre"}, 8, 32) for name in ("sgd", "adam")),
    *(("written_tanh_offset_0.05", name, None, 8, 16) for name in ("sgd", "adam")),
    *(("written_sharp", name, None, 8, 16) for name in ("sgd", "adam"))])
def test_the_at_mean_reading_of_a_gated_statistic_misses_the_executed_step(case, name, params, batch, seq,
                                                                           monkeypatch):
    """Negative control for the latent reading and its refusals: read at its mean, tanh-gated writes over four streams
    predict W_post 0.47 (SGD) and 0.74 (Adam) of measured. A read of copies by a gate sum reaching 0 predicts no gate
    gradient where uses whose sum nears 0 leave one (bare linear gates, 256 uses per seed). A 0.05 shift of tanh-gated
    writes: W_post 0.49 (SGD), 0.72 (Adam); sigmoid gates of pre-activation std x4: 0.60, 0.79. Not listed: relu gates
    under SGD (W_post 0.37) and sigmoid gates over two streams (0.75, SGD), inside their budget at 48 seeds."""
    _at_mean(monkeypatch)
    assert _misses(case, name, _predict(case, name, batch, seq), params, batch, seq) != []
