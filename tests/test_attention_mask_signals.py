"""First-step attention statistics for single-part fixed masks, against the executed backward signals.

Rectangular causal (torch's top-left tril), unequal-length cross-attention, sliding windows and a longer sequence, on the
square cases' scale and budgets (`step_constants_cases`: `SIGNAL_MODEL_ERROR` plus three jackknife standard errors on the
covariances, `RMS_MODEL_ERROR` plus three standard errors on the per-entry mean square). Every comparison runs on three
disjoint blocks of `SIGNAL_SEEDS` seeds and each block passes on its own. The null of every mask case, on the first block,
is the prediction of the same graph with the mask's structure ignored (and, for covariances, the identity): it fails every
comparison except where it has no power (measured: `IDENTITY_IS_NOT_A_NULL`, `RMS_NULL_POWERLESS`,
`COHERENCE_NULL_POWERLESS`).
"""
from types import SimpleNamespace

import numpy as np
import pytest

from tests.step_constants_cases import (RMS_MODEL_ERROR, SIGNAL_SEEDS, SKEWED_TARGETS, _assert_matches_executed,
                                   _assert_shared_matches_executed, _executed_passes, _executed_signal_kernels,
                                   _predict_case, _query_parts, _rms_ratio)

BLOCKS = [range(i * SIGNAL_SEEDS, (i + 1) * SIGNAL_SEEDS) for i in range(3)]
BLOCK_IDS = ["seeds0", "seeds1", "seeds2"]
# case -> the graph keywords that ignore its mask's structure at the same extents: causal -> unmasked, unmasked -> causal,
# window -> unmasked
MASK_CASES = {
    "causal_4q_6k": {"mask": "none"},
    "causal_6q_4k": {"mask": "none"},
    "cross_4q_6k": {"mask": "causal"},
    "window3_T8": {"window": None},
    "window3_4q_6k": {"window": None},
    "window3_6q_4k": {"window": None},
}
CASES = [*MASK_CASES, "T16"]
LAWS = [("uses", None), ("uses", SKEWED_TARGETS), ("loss_kernel", SKEWED_TARGETS)]
COHERENCE_LAWS = [("W_k", SKEWED_TARGETS), ("W_v", SKEWED_TARGETS), ("W_v", None), ("W_q", SKEWED_TARGETS), ("W_q", None)]
LAW_IDS = ["uses-iid", "uses-skewed", "loss_kernel-skewed"]
NAMES = ["W_q", "W_k", "W_v"]


# Open at T = 16 (square causal; findings 2026-10-24, pinned below): W_q's and W_v's RMS deficit and W_v's between-sequence
# kernel at the skewed law
OPEN_T16_RMS = {"W_q": 0.764, "W_v": 0.777}
OPEN_T16_VALUE_ACROSS = 0.217       # relative Frobenius distance of W_v's between-sequence kernel (engine 1.22x in norm)


def _parts(name, data, case=None):
    # open at the skewed law: W_q's between-sequence part (`_query_parts`), at T16 also W_v's (`OPEN_T16_VALUE_ACROSS`)
    if case == "T16" and name == "W_v" and data is SKEWED_TARGETS:
        return ("within",)
    return _query_parts(data) if name == "W_q" else ("within", "across")


def _law(case, data, name, keywords=None):
    """The engine's first-step law of ``name``; ``keywords``: graph keywords overriding the case's."""
    return _predict_case(case, data, keywords=keywords).params[(name, 0)].law


def _delta(case, data, name):
    return _law(case, data, name).delta


@pytest.mark.slow
@pytest.mark.parametrize("seeds", BLOCKS, ids=BLOCK_IDS)
@pytest.mark.parametrize("field,data", LAWS, ids=LAW_IDS)
@pytest.mark.parametrize("name", NAMES)
@pytest.mark.parametrize("case", CASES)
def test_signal_kernels_match_the_executed_backward_signals(case, name, field, data, seeds):
    """The engine's within- and between-sequence kernels of each projection's gradient against the executed covariance
    (W_q's between-sequence part at the skewed law is the known open finite-width term: excluded as in the square cases)."""
    _assert_matches_executed(getattr(_delta(case, data, name), field),
                             _executed_signal_kernels(name, data, case=case, seeds=seeds), _parts(name, data, case))


@pytest.mark.slow
@pytest.mark.parametrize("seeds", BLOCKS, ids=BLOCK_IDS)
@pytest.mark.parametrize("case,name", [(c, n) for c in CASES for n in NAMES if not (c == "T16" and n in OPEN_T16_RMS)])
def test_signal_rms_matches_the_executed_backward_signals(case, name, seeds):
    """The per-entry mean square of the gradient at each projection's output, within `RMS_MODEL_ERROR` plus three standard
    errors of the executed one."""
    ratio, error = _rms_ratio(case, name, seeds)
    assert abs(ratio - 1) <= RMS_MODEL_ERROR + 3 * error, (ratio, error)


@pytest.mark.slow
@pytest.mark.parametrize("seeds", BLOCKS, ids=BLOCK_IDS)
@pytest.mark.parametrize("name", OPEN_T16_RMS)
def test_pins_the_open_t16_rms_deficit(name, seeds):
    """Pins the open T = 16 RMS deficit (todo P0.10.3), both ways: a fix or a further degradation shows."""
    ratio, error = _rms_ratio("T16", name, seeds)
    assert abs(ratio - OPEN_T16_RMS[name]) <= 3 * error, (ratio, error)


@pytest.mark.slow
@pytest.mark.parametrize("seeds", BLOCKS, ids=BLOCK_IDS)
def test_pins_the_open_t16_value_between_sequence_gap(seeds):
    """Pins the open T = 16 gap of W_v's between-sequence kernel at the skewed law (todo P0.10.3), both ways."""
    measured, error = _executed_signal_kernels("W_v", SKEWED_TARGETS, case="T16", seeds=seeds)(lambda within, across: across)
    for field in ("uses", "loss_kernel"):
        predicted = getattr(_delta("T16", SKEWED_TARGETS, "W_v"), field).across_matrix
        distance = np.linalg.norm(predicted - measured) / np.linalg.norm(measured)
        assert abs(distance - OPEN_T16_VALUE_ACROSS) <= 3 * np.linalg.norm(error) / np.linalg.norm(measured), distance


@pytest.mark.slow
@pytest.mark.parametrize("seeds", BLOCKS, ids=BLOCK_IDS)
@pytest.mark.parametrize("name,data", COHERENCE_LAWS, ids=["W_k-skewed", "W_v-skewed", "W_v-iid", "W_q-skewed", "W_q-iid"])
@pytest.mark.parametrize("case", CASES)
def test_step_coherence_matches_the_executed_signals(case, name, data, seeds):
    """`Coherence.shared` of each projection's step against the coherence formula on the executed covariances (as the square
    cases' step-coherence tests): the engine's covariances feed it at the case's own input positions."""
    _assert_shared_matches_executed(_law(case, data, name).coherence.shared, name, data, name != "W_k", case, seeds)


@pytest.mark.slow
@pytest.mark.parametrize("case", ["causal_4q_6k", "window3_4q_6k"])
@pytest.mark.parametrize("data", [None, SKEWED_TARGETS], ids=["iid", "skewed"])
@pytest.mark.parametrize("name", ["W_k", "W_v"])
def test_keys_no_query_sees_have_exactly_zero_signal(case, name, data):
    """Keys 4 and 5 are visible to none of the four queries (top-left tril; a window of 3 ending at the query): the
    executed gradient at those positions is exactly zero for every seed (and the others' is not), and so are the engine's
    kernels' rows and columns there, in every field."""
    signals = _executed_passes(data, case, BLOCKS[0])[name]
    assert signals.shape[2] == 6
    assert np.all(signals[:, :, 4:] == 0.0) and np.all(np.abs(signals[:, :, :4]).sum(axis=(0, 1, 3)) > 0)
    delta = _delta(case, data, name)
    for kernel in (delta.uses, delta.loss_kernel):
        for matrix in (kernel.within, kernel.across_matrix):
            assert np.all(matrix[4:] == 0.0) and np.all(matrix[:, 4:] == 0.0), matrix
        assert np.all(np.diag(kernel.within)[:4] > 0)       # the between-sequence part may vanish (W_k's, W_v's at i.i.d.)


def _identity(case, data, name, field):
    n = _executed_passes(data, case, BLOCKS[0])[name].shape[2]
    return SimpleNamespace(within=np.eye(n), across_matrix=np.zeros((n, n)))


def _mask_ignored(case, data, name, field):
    return getattr(_law(case, data, name, MASK_CASES[case]).delta, field)


# The unmasked rectangle's W_q covariance at the i.i.d. law is the identity's within the budget (measured: 0.3 of it), so the
# identity null has no power there; every other (case, law, name) has some (>= 1.2 of the budget, measured). Its loss-kernel
# null would repeat its uses null: both compare against the same executed covariance
IDENTITY_IS_NOT_A_NULL = {("cross_4q_6k", None, "W_q")}
NULLS = [(case, name, data, field, mutant)
         for case in MASK_CASES for name in NAMES for field, data in LAWS
         for mutant in (_mask_ignored, _identity)
         if not (mutant is _identity and ((case, data, name) in IDENTITY_IS_NOT_A_NULL or field == "loss_kernel"))]


@pytest.mark.slow
@pytest.mark.parametrize("case,name,data,field,mutant", NULLS,
                         ids=[f"{c}-{n}-{'skewed' if d else 'iid'}-{f}-{m.__name__.strip('_')}" for c, n, d, f, m in NULLS])
def test_a_prediction_ignoring_the_masks_structure_fails_the_executed_comparison(case, name, data, field, mutant):
    """The null: the case's executed kernels against the prediction with the mask's structure ignored (same extents), and
    against the identity covariance, on the first seed block: it fails the comparison the shipped rule passes."""
    predicted = mutant(case, data, name, field)
    executed = _executed_signal_kernels(name, data, case=case, seeds=BLOCKS[0])
    with pytest.raises(AssertionError, match=r"^\('(within|across)'"):         # the comparison's own assert
        _assert_matches_executed(predicted, executed, _parts(name, data))


# Measured on the first block, |ratio - 1| over the budget: causal_6q_4k's W_q 0.30, window3_T8's W_q 0.92 (no power)
RMS_NULL_POWERLESS = {("causal_6q_4k", "W_q"), ("window3_T8", "W_q")}


@pytest.mark.slow
@pytest.mark.parametrize("case,name", [(c, n) for c in MASK_CASES for n in NAMES if (c, n) not in RMS_NULL_POWERLESS])
def test_an_rms_ignoring_the_masks_structure_fails_the_executed_comparison(case, name):
    ratio, error = _rms_ratio(case, name, BLOCKS[0], keywords=MASK_CASES[case])
    assert abs(ratio - 1) > RMS_MODEL_ERROR + 3 * error, (ratio, error)


# The step coherence is one number; ignoring the mask leaves it within the budget (each cell measured on the first block)
COHERENCE_NULL_POWERLESS = ({("window3_T8", n, d) for n, d in COHERENCE_LAWS}
                            | {("window3_6q_4k", n, d) for n, d in COHERENCE_LAWS if n != "W_q"}
                            | {("causal_6q_4k", n, d) for n, d in COHERENCE_LAWS if n != "W_v"})


@pytest.mark.slow
@pytest.mark.parametrize("case,name,data", [(c, n, d) for c in MASK_CASES for n, d in COHERENCE_LAWS
                                            if (c, n, d) not in COHERENCE_NULL_POWERLESS])
def test_a_step_coherence_ignoring_the_masks_structure_fails_the_executed_comparison(case, name, data):
    shared = _law(case, data, name, MASK_CASES[case]).coherence.shared
    _executed_passes(data, case, BLOCKS[0])                         # executed outside the check (cached)
    with pytest.raises(AssertionError, match=r"^\((np\.float64\()?-?[0-9]"):  # the comparison's (shared, measured, error)
        _assert_shared_matches_executed(shared, name, data, name != "W_k", case, BLOCKS[0])
