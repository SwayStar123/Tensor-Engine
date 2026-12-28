"""Scope of the premises' statements; this file is not exported."""
from tensor_engine.assumptions import GAUSSIAN_SCORE_MOMENT_REGIME, HEAD_AVERAGED_SCORES, SPREAD_ATTENTION_BEYOND_SAMPLE

# the hypotheses SPREAD_ATTENTION_BEYOND_SAMPLE's readings and its trained persistence rest on (P42 open, P49)
SPREAD_HYPOTHESES = ("every weight in [a/keys, b/keys]", "a score range bounded independently of the scaling axes",
                     "noncancelling", "realizable normalised Grams (PSD, unit diagonal, rank <= width)",
                     "|l'(0)| <= 1 and a common Lipschitz constant L on l'", "converged scores need not spread",
                     "eps > 0 fixed independently of the scaling axes", "sharpness learned through q.k is not covered",
                     "ordinary attention", "frozen tokens", "simultaneous plain SGD", "fixed rate exponent", "fixed T",
                     "are sufficient", "not necessary: identical tokens")
# P43 (external derivation P43, items 4, 8, 1, 4): the smallest weight's regimes and scope
SMALLEST_WEIGHT_REGIMES = ("at init, H^(-beta_p + o_P(1))", "(p + 1)^-1 exp(-O_P(ln^k_t H))",
                           "Theta_P(ln^3 H) at t = 1", "Theta_P(ln^5 H) at t = 2", "fixed positions S, d and T",
                           "frozen tokens", "canonical-rate SGD")


def test_the_head_averaged_scores_premise_names_each_regime_of_the_smallest_weight():
    """It guards against dropped hypotheses, not wrong values, which the source-anchored lists and the review cover."""
    assert [s for s in SMALLEST_WEIGHT_REGIMES if s not in " ".join(HEAD_AVERAGED_SCORES.statement.split())] == []


def test_spread_attention_states_its_operative_hypotheses():
    text = " ".join(SPREAD_ATTENTION_BEYOND_SAMPLE.statement.split())
    assert [s for s in SPREAD_HYPOTHESES if s not in text] == []


def test_attention_prose_keeps_the_gaussian_head_bound():
    """Guard the corrected mathematical scope against reverting to the earlier unconditional prose."""
    from tensor_engine.claims import ATTENTION_SCORE_SCALE_MOMENT
    for text in (GAUSSIAN_SCORE_MOMENT_REGIME.statement, ATTENTION_SCORE_SCALE_MOMENT.statement):
        assert "lambda <= s_0" in text and "head_dim > 32 s_0 eventually" in text
    claim = ATTENTION_SCORE_SCALE_MOMENT.statement
    assert "exactly E[o_j^2] = sigma_v^2 (m + lambda A)" in claim
    assert "not m + lambda P" in claim and "for every draw" in claim
