"""First-step comparisons for the at-mean reading and its controls."""
import importlib

import pytest

from tests.first_step_mhc_cases import _assert_listed_misses, _misses, _predict

step_constants_module = importlib.import_module("tensor_engine.step_constants")


@pytest.mark.parametrize("case", ["summed_sigmoids"])     # shifted: E|x + c| is not determined (offset)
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


@pytest.mark.parametrize("case", ["norm_stack", "norm_stack_vocab4"])
@pytest.mark.parametrize("batch, seq", [(8, 16), (2, 32)])
@pytest.mark.parametrize("name", ["adam", "sgd"])
def test_a_plain_norm_stack_pins_its_listed_misses(case, name, batch, seq):
    """No streams: every gain within budget of the executed step but the listed misses (`tests/known_misses.py`),
    which pin all of vocab 4's under SGD."""
    _assert_listed_misses(case, name, _predict(case, name, batch, seq), batch, seq)
