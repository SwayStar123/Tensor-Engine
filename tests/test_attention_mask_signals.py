"""First-step attention statistics for single-part fixed masks, against the executed backward signals.

Rectangular causal (torch's top-left tril), unequal-length cross-attention, sliding windows, an appended zero key /
value slot (add_zero_attn: a constant key of the score rows, `softmax.ScoreClasses`) and a longer sequence, on the
square cases' scale and budgets (`step_constants_cases`: `SIGNAL_MODEL_ERROR` plus three jackknife standard errors on
the covariances, `RMS_MODEL_ERROR` plus three standard errors on the per-entry mean square; cells outside it pinned
two-sided, `OPEN_RMS`: regression pins pooled over the same blocks they are checked on, not accuracy claims). Every
comparison runs on three disjoint blocks of `SIGNAL_SEEDS` seeds and each block passes on its own. The null of every
mask case, on the first block, is the prediction of the same graph with the mask's structure ignored (and, for
covariances, the identity): it fails every comparison except where it has no power (measured: `IDENTITY_IS_NOT_A_NULL`,
`RMS_NULL_POWERLESS`, `COHERENCE_NULL_POWERLESS`). A slot case's null reads the slot as an ordinary Gaussian key (no
score classes) and runs on the RMS (`SLOT_NULL_POWERLESS`): one slot among 5 or 7 keys leaves every kernel (at most 0.55
of the budget), every step coherence and W_k's and W_v's RMS within budget, so those checks cannot tell it apart.
"""
from types import SimpleNamespace

import pickle

import numpy as np
import pytest

from tensor_engine import ADAM, derive_for, parameterize
from tensor_engine.primitives import contract
from tensor_engine.validate import measure_signals
from tests import step_constants_cases
from tests.step_constants_cases import (ATTENTION_BASE, RMS_MODEL_ERROR, SIGNAL_SEEDS, SKEWED_TARGETS,
                                   _assert_matches_executed, _assert_shared_matches_executed, _attention_graph,
                                   _executed_covariances, _executed_passes, _executed_signal_kernels,
                                   _fresh_predictions, _pooled_leave_groups_out, _predict_case, _predict_fresh,
                                   _query_parts, _rms_ratio)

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
SLOT_CASES = ["zero_slot_T4", "zero_slot_cross_4q_6k"]      # one zero key and value appended (4 + 1, 6 + 1 keys)
CASES = [*MASK_CASES, *SLOT_CASES, "T16"]
LAWS = [("uses", None), ("uses", SKEWED_TARGETS), ("loss_kernel", SKEWED_TARGETS)]
COHERENCE_LAWS = [("W_k", SKEWED_TARGETS), ("W_v", SKEWED_TARGETS), ("W_v", None), ("W_q", SKEWED_TARGETS), ("W_q", None)]
LAW_IDS = ["uses-iid", "uses-skewed", "loss_kernel-skewed"]
NAMES = ["W_q", "W_k", "W_v"]


# (case, target) -> the engine-over-executed per-entry mean square of a projection's (W_*) or a slot's ("k", "v") gradient
# outside `RMS_MODEL_ERROR`, pooled over the three blocks and pinned on each (todo P0.10.3): W_q's deficit and T = 16's W_v
# (findings 2026-10-24, 2026-10-29, 2026-10-31). Inside the budget at the edge: 4 x 6's key slot (0.802)
OPEN_RMS = {("T16", "W_q"): 0.764, ("T16", "W_v"): 0.777, ("causal_4q_6k", "W_q"): 0.792, ("cross_4q_6k", "W_q"): 0.772,
            ("window3_4q_6k", "W_q"): 0.788, ("zero_slot_T4", "W_q"): 0.785, ("zero_slot_cross_4q_6k", "W_q"): 0.775,
            ("zero_slot_T4", "k"): 0.776}
# Open at T = 16 (square causal, findings 2026-10-24): W_v's between-sequence kernel at the skewed law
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


def _same(a, b):
    return all(_same(x, y) for x, y in zip(a, b, strict=True)) if isinstance(a, (list, tuple)) else np.array_equal(a, b)


@pytest.mark.parametrize("cached,args,variants", [
    (_executed_covariances, ("W_k", SKEWED_TARGETS, "T4", range(60)),
     [("W_v", SKEWED_TARGETS, "T4", range(60)), ("W_k", None, "T4", range(60)),
      ("W_k", SKEWED_TARGETS, "causal_4q_6k", range(60)), ("W_k", SKEWED_TARGETS, "T4", range(1, 61))]),
    (_pooled_leave_groups_out, ("W_k", (SKEWED_TARGETS, None), "T4", range(60)),
     [("W_v", (SKEWED_TARGETS, None), "T4", range(60)), ("W_k", (None, SKEWED_TARGETS), "T4", range(60)),
      ("W_k", (SKEWED_TARGETS, None), "causal_4q_6k", range(60)), ("W_k", (SKEWED_TARGETS, None), "T4", range(1, 61))]),
], ids=["covariances", "pooled"])
def test_the_executed_statistics_caches_equal_a_fresh_computation_and_key_every_input(cached, args, variants):
    """A hit returns the fresh computation's arrays; the name, law, case and seeds each change the key and the result."""
    first = cached(*args)
    assert cached(*args) is first and _same(first, cached.__wrapped__(*args))
    for changed in variants:
        assert cached(*changed) is not first and not _same(cached(*changed), first)


def test_the_prediction_cache_equals_a_fresh_computation_keys_every_input_and_ignores_patched_runs(monkeypatch):
    """A hit is the fresh prediction (byte-identical) without recomputing; the case, law, batch and graph keywords each miss;
    a run with a patched engine neither reads nor writes the cache."""
    calls = []
    predict = step_constants_cases.predict

    def counted(*args, **kwargs):
        calls.append(1)
        return predict(*args, **kwargs)

    monkeypatch.setattr(step_constants_cases, "predict", counted)
    base = dict(case="zero_slot_T4", data=None, batch=4, keywords={})

    def fresh(**kw):
        return pickle.dumps(_predict_fresh(*(kw.get(k, v) for k, v in base.items() if k != "keywords"),
                                           tuple(kw.get("keywords", {}).items())))

    def cached(**kw):
        return pickle.dumps(_predict_case(**{**base, **kw}))

    reference = fresh()
    cached()                                                     # warm (a miss, unless another test cached it)
    calls.clear()
    assert cached() == reference and not calls                   # a hit is the fresh computation, without computing
    for changed in [dict(case="T4"), dict(data=SKEWED_TARGETS), dict(batch=3), dict(keywords={"mask": "causal"})]:
        expected = fresh(**changed)
        assert expected != reference, changed                    # the changed input changes the prediction
        calls.clear()
        assert cached(**changed) == expected == cached(**changed), changed
        assert len(calls) <= 1, changed                          # a miss at most, then a hit
    with monkeypatch.context() as patched:
        patched.setattr(contract, "_score_classes", lambda *a: None)
        _fresh_predictions(patched)
        patched_run = fresh()
        calls.clear()
        assert patched_run != reference and cached() == patched_run and len(calls) == 1      # computed, not read
    calls.clear()
    assert cached() == reference and not calls                   # nothing patched was written


def test_measured_signals_with_shared_rules_equal_those_with_their_own():
    graph = _attention_graph(mask="none")
    derivation = derive_for(graph, ADAM, init_independent_of=("depth",))
    shared = parameterize(derivation, ADAM)
    for seed in range(3):
        kwargs = dict(batch=4, seq=4, seed=seed, data=SKEWED_TARGETS, derivation=derivation)
        own = measure_signals(graph, ADAM, ATTENTION_BASE, {}, **kwargs)
        reused = measure_signals(graph, ADAM, ATTENTION_BASE, {}, rules=shared, **kwargs)
        assert _same(list(own.values()), list(reused.values()))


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


def _check_rms(case, target, seeds, keywords=None):
    """The cell's check on one block: a pinned ratio (`OPEN_RMS`) within three standard errors both ways, else
    `RMS_MODEL_ERROR` plus three standard errors around one (``keywords``: graph keywords overriding the case's)."""
    ratio, error = (_slot_rms_ratio(case, target, seeds) if target in ("k", "v")
                    else _rms_ratio(case, target, seeds, keywords=keywords))
    pin, budget = (OPEN_RMS[case, target], 0.0) if (case, target) in OPEN_RMS else (1.0, RMS_MODEL_ERROR)
    assert abs(ratio - pin) <= budget + 3 * error, (ratio, error)


@pytest.mark.slow
@pytest.mark.parametrize("seeds", BLOCKS, ids=BLOCK_IDS)
@pytest.mark.parametrize("case,name", [(c, n) for c in CASES for n in NAMES if (c, n) not in OPEN_RMS])
def test_signal_rms_matches_the_executed_backward_signals(case, name, seeds):
    """The per-entry mean square of the gradient at each projection's output, within `RMS_MODEL_ERROR` plus three standard
    errors of the executed one."""
    _check_rms(case, name, seeds)


@pytest.mark.slow
@pytest.mark.parametrize("seeds", BLOCKS, ids=BLOCK_IDS)
@pytest.mark.parametrize("case,target", OPEN_RMS)
def test_pins_the_open_rms_deficits(case, target, seeds):
    """Pins the open RMS deficits (todo P0.10.3), both ways: a fix or a further degradation shows."""
    _check_rms(case, target, seeds)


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


def _slot_rms_ratio(case, label, seeds):
    """The engine's per-entry gradient mean square at the appended slot (``label`` "k" or "v") over the executed one (the
    appended tensor's last position), and its standard error, as `_rms_ratio`."""
    executed = (_executed_passes(None, case, seeds)[f"{label}_appended"][:, :, -1] ** 2).mean(axis=(1, 2))
    ratio = _predict_case(case).backward[f"{label}_slot"][-1] / executed.mean()
    return ratio, ratio * executed.std() / np.sqrt(len(executed)) / executed.mean()


@pytest.mark.slow
@pytest.mark.parametrize("seeds", BLOCKS, ids=BLOCK_IDS)
@pytest.mark.parametrize("case,label", [(c, x) for c in SLOT_CASES for x in "kv" if (c, x) not in OPEN_RMS])
def test_the_slots_gradient_rms_matches_the_executed(case, label, seeds):
    """The gradient at the appended zero key (a constant key: its score gradient under the row law) and zero value (Sum_t
    p_t,slot g_t: the constant key's weight), which no parameter reads, within `RMS_MODEL_ERROR` plus three standard
    errors of the executed one."""
    _check_rms(case, label, seeds)


@pytest.mark.slow
@pytest.mark.parametrize("case", SLOT_CASES)
def test_the_projections_step_on_their_own_positions(case):
    """W_k's and W_v's executed gradients are the appended tensors' on the projected positions, exactly, the slot's gradient
    is not zero, and the engine's kernels are on the projected positions (the source extent, not the keys)."""
    passes = _executed_passes(None, case, BLOCKS[0])
    for name, label in (("W_k", "k"), ("W_v", "v")):
        signals, appended = passes[name], passes[f"{label}_appended"]
        n = signals.shape[2]
        assert appended.shape[2] == n + 1 and np.array_equal(appended[:, :, :n], signals)
        assert np.abs(appended[:, :, n]).sum() > 0
        delta = _delta(case, None, name)
        assert delta.positions == n and delta.uses.within.shape == delta.loss_kernel.within.shape == (n, n)


def _identity(case, data, name, field):
    n = _executed_passes(data, case, BLOCKS[0])[name].shape[2]
    return SimpleNamespace(within=np.eye(n), across_matrix=np.zeros((n, n)))


def _mask_ignored(case, data, name, field):
    return getattr(_law(case, data, name, MASK_CASES[case]).delta, field)


# The unmasked rectangles' W_q covariance at the i.i.d. law is the identity's within the budget (measured: 0.3 of it; the
# zero-slot cases' 0.36 / 0.34), so the identity null has no power there; every other (case, law, name) has some (>= 1.2 of
# the budget, measured). Its loss-kernel null would repeat its uses null: both compare against the same executed covariance
IDENTITY_IS_NOT_A_NULL = {("cross_4q_6k", None, "W_q"), ("zero_slot_T4", None, "W_q"),
                          ("zero_slot_cross_4q_6k", None, "W_q")}
NULLS = [(case, name, data, field, mutant)
         for case in [*MASK_CASES, *SLOT_CASES] for name in NAMES for field, data in LAWS
         for mutant in (_mask_ignored, _identity)
         if not (mutant is _identity and ((case, data, name) in IDENTITY_IS_NOT_A_NULL or field == "loss_kernel"))
         and not (mutant is _mask_ignored and case in SLOT_CASES)]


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
    with pytest.raises(AssertionError, match=r"^\((np\.float64\()?-?[0-9]"):     # the check's (ratio, error)
        _check_rms(case, name, BLOCKS[0], keywords=MASK_CASES[case])


# The slot read as a Gaussian key, engine over executed on the first block (|ratio - 1| over the budget in brackets):
# the value slot 3.8x (5.8) at T = 4 and 8.7x (8.6) for 4 x 6, 4 x 6's key slot 2.6x (2.7), W_q 0.69 (1.2, 1.25); no
# power: T = 4's key slot 1.15x (0.39), W_k / W_v 0.93 / 0.78 (0.27 / 0.96) at T = 4 and 1.00 / 0.80 (0.01 / 0.88) for 4 x 6
SLOT_NULL_POWERLESS = {("zero_slot_T4", "k"), *((c, n) for c in SLOT_CASES for n in ("W_k", "W_v"))}


@pytest.mark.slow
@pytest.mark.parametrize("case,target", [(c, x) for c in SLOT_CASES for x in ("k", "v", *NAMES)
                                         if (c, x) not in SLOT_NULL_POWERLESS])
def test_a_slot_read_as_a_gaussian_key_fails_the_executed_rms(case, target, monkeypatch):
    """The slot's gradient (``target`` "k" / "v") or a projection's, against the executed, with no score classes."""
    monkeypatch.setattr(contract, "_score_classes", lambda *args: None)
    _fresh_predictions(monkeypatch)
    with pytest.raises(AssertionError, match=r"^\((np\.float64\()?-?[0-9]"):     # the check's (ratio, error)
        _check_rms(case, target, BLOCKS[0])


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
