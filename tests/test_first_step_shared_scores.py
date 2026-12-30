"""First step of zero-slot attention whose keys share a random bias (`softmax.classified`: the shared score part is its
own Gaussian against the zero key) against the executed step, by the shipped path (`step_constants`, `measure_first_step`)."""
from tensor_engine import ADAM, derive_for, parameterize, validate
from tensor_engine.validate import measure_first_step
from tests.known_misses import listed
from tests.step_constants_cases import (ATTENTION_BASE, _attention_graph, assert_gains_within, hashed_seeds, predict,
                                        ratios_of_gain)

BASE = {**ATTENTION_BASE, "width": 16, "head": 16}
SEEDS = 800                         # the relative SE of every gain is then at most 0.03: k SE < the 0.08 band
MISSES = listed("shared key bias first step")


def test_zero_slot_attention_with_a_shared_key_bias_matches_the_executed_gains(monkeypatch):
    """W_out and W_v read the weights' moments at the row's two Gaussians and agree within 8%; the key side (W_k, W_q,
    b_k) is over-predicted 20% as plain attention is (`tests/known_misses.py`, pinned to 1.1-1.35). The shared part moves only the key side,
    by 2 to 5%, below that miss: a mutant dropping it is not seen here (`test_score_row_law` sees it)."""
    graph = _attention_graph(mask="none", zero_slot=True, key_bias=True)
    derivation = derive_for(graph, ADAM, init_independent_of=("depth",))
    rules = parameterize(derivation, ADAM)

    def rendered(d, optimizer):
        # The seed only changes draws. validate._unrefused copies the rendered rules for each model.
        assert d is derivation and optimizer is ADAM
        return rules

    with monkeypatch.context() as patch:
        patch.setattr(validate, "parameterize", rendered)
        measured = [measure_first_step(graph, ADAM, BASE, {}, batch=3, seq=3, seed=seed, derivation=derivation)
                    for seed in hashed_seeds(SEEDS, 7)]
    predicted = predict(graph, ADAM, BASE, {}, 3, 3)
    assert_gains_within(predicted, measured, lambda key: True, lambda key: 0.08, gaps=MISSES)
    # the listed miss stays the plain attention's (1.15 to 1.30 over heads 8 to 32), not a factor 2 or a wrong exponent
    for key in MISSES:
        assert 1.1 < ratios_of_gain(predicted, measured)[key][0] < 1.35, key
