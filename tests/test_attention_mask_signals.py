"""First-step attention statistics for single-part fixed masks, against the executed backward signals.

Rectangular causal (torch's top-left tril), unequal-length cross-attention, sliding windows, an appended zero key /
value slot (add_zero_attn: a constant key of the score rows, `softmax.ScoreClasses`) and a longer sequence, on the
square cases' model-error budgets (`step_constants_cases`: `SIGNAL_MODEL_ERROR` on the normalised covariances,
`RMS_MODEL_ERROR` on the per-entry mean square).

Sampling. Each (case, target law) runs `SEEDS` seeds of the shipped model in one batched pass
(`validate.measure_signals_batched`) on the checked block `TEST_SEEDS`; pins, the sets of powerless nulls and the table
below come from the independent block `CALIBRATION_SEEDS`. Every statistic is a smooth function of per-seed moments; its
value and standard deviation sd are the delete-a-group jackknife's over `GROUPS` equal groups of seeds (`_jackknife`).
The hashed seeds are i.i.d. (consecutive integer seeds are not: findings 2026-11-02), so for a mean the jackknife variance
is the batch-means one, unbiased; for a smooth statistic it is unbiased to first order (biased upwards at second,
Efron-Stein), and the bias-corrected value removes the O(1/n) bias (a norm's noise inflation, a ratio's). A check is
z = (statistic - its limit) / sd against `Z`:

  kernel    d = |engine - executed|_F / |executed|_F per part: d - SIGNAL_MODEL_ERROR <= Z sd. A part the engine
            predicts exactly zero (between sequences, independent targets) is checked entry by entry: max |entry| / sd
            <= the Sidak limit of its m distinct entries at the same per-check rate (5.7 for m = 10, 6.2 for 136);
            entries of zero sd (keys no query sees) must be exactly zero.
  rms       r = engine / executed per-entry gradient mean square: |r - 1| - RMS_MODEL_ERROR <= Z sd.
  coherence c = the coherence formula on the executed covariances: |shared - c| - SIGNAL_MODEL_ERROR c <= Z sd.
  pins      cells over their budget on the calibration block (d > SIGNAL_MODEL_ERROR, |r - 1| > RMS_MODEL_ERROR, a zero
            part failing its check), keyed on the statistic's kind (`OPEN_KERNELS`, `OPEN_RMS`; each open in todo
            P0.10.3): |stat - pin| <= Z sqrt(2) sd (the pin an independent estimate of the same mean); those over it at
            calibration z >= Z (`OVER_THE_BUDGET`) must also stay over, d > SIGNAL_MODEL_ERROR. Every other cell, also
            one just inside its budget, gets the budget's check.
  nulls     a wrong prediction must fail the check the shipped rule passes. Tested where its calibration z - limit >=
            norm.ppf(POWER) = 3.09 (z >= 8.3 against Z), so it fails on the test block with probability >= 0.999; the
            others are powerless (`POWERLESS`).
`python -m tests.test_attention_mask_signals` reruns `_checks` and `_nulls` on `CALIBRATION_SEEDS` and prints the pins and
powerless sets to paste (2-3 min).

False failures (normal tails throughout; the sd's 499 jackknife degrees of freedom would raise them by at most 1.5x). Per
check: 1.0e-7 at the budget's edge and per zero part (Sidak), 2.0e-7 per pin, < 1e-80 for the over-budget checks
(calibration z >= 20.7). File-wide (plug-in sum): 7.7e-6, from the 45 zero parts (4.5e-6) and the 16 pins (3.2e-6). The
exception is W_k's between-sequence part at the skewed law, predicted zero and measured nonzero (open, todo P0.10.3):
for a window of 3 over 8 keys it is 0.76 / 0.71 sd under its Sidak limit (calibration / test block), so it is pinned
like the open kernels (measured 0.4591% of the within-sequence part's norm); at T = 16 it is 3.1 / 2.3 sd under and stays
budget-checked (0.4-0.5% nonzero).

Calibration (n = 10,000 per (case, law); z = (statistic - limit) / sd, calibration / test block):
  shipped: kernels 91 budget d parts (z <= -1.6 / -1.3), 45 zero parts, 8 pinned (T = 16's six over at z >= 20.7; 6 x 4
           causal W_v between sequences, d 0.117 / 0.101); RMS 23 budget (z <= -0.10 / 1.78, 6 x 4 window W_q), 8 pinned
           (W_q in six rectangle and slot cases, T = 16's W_q and W_v); coherence 45, z <= -19.0 / -17.2.
  nulls (tested / candidates, smallest calibration z, the weakest one's power):
           kernels with the mask ignored or the identity covariance 99 / 102, z >= 28.6, 1 - 1e-120; powerless: the
             identity at i.i.d. targets for W_q of cross_4q_6k, zero_slot_T4, zero_slot_cross_4q_6k (z 1.4 / 1.5 / 1.3:
             not a null).
           RMS with the mask ignored 16 / 18, z >= 13.7, 1 - 1e-17; powerless: causal_6q_4k W_k 7.8 (tested before the
             10,000-seed blocks), window3_T8 W_q 4.7.
           coherence with the mask ignored 18 / 30: window3_4q_6k W_q i.i.d. z 9.75 (1 - 2.6e-6), causal_6q_4k W_v
             i.i.d. 10.1 (1 - 5e-7), causal_4q_6k W_q i.i.d. 11.3 (1 - 6e-10), the others z >= 12.6 (1 - 1e-13);
             powerless: causal_6q_4k W_v skewed 7.7 (tested before the 10,000-seed blocks), 11 more at z <= -35.8.
           slot read as a Gaussian key 5 / 10, z >= 11.0, 1 - 3e-9; powerless: T = 4's key slot -1.8 (within its
             budget now, so unpinned), W_v 7.5 / -0.5, W_k -10.9 / -12.9.
           uncentred score rows (key centring) 18 / 18, z >= 48 (W_q's kernels are blind to it at the unmasked
             rectangles, z 1.4; its RMS is not); an RMS scale error of (T_k / T_q)^1/2 6 / 6, z >= 20.0, and of T_k / T_q
             6 / 6, z >= 74.9.
"""
import functools
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.stats import norm

from tensor_engine import ADAM, derive_for, parameterize
from tensor_engine.primitives import contract, softmax
from tensor_engine.validate import measure_signals, measure_signals_batched
from tests import step_constants_cases
from tests.step_constants_cases import (ATTENTION_BASE, RMS_MODEL_ERROR, SIGNAL_CASES, SIGNAL_MODEL_ERROR, SKEWED_TARGETS,
                                        _attention_graph, _executed_covariances, _fresh_predictions,
                                        _pooled_leave_groups_out, _predict_case, _predict_fresh, _query_parts)

SEEDS = 10_000


def _seed_block(block):
    """`SEEDS` torch seeds, hashed (`numpy.random.SeedSequence`): consecutive integer seeds of torch's generator give
    statistics correlated over thousands of seeds (findings 2026-11-02)."""
    return tuple(int(seed) for seed in np.random.SeedSequence(block).generate_state(SEEDS, np.uint64))


TEST_SEEDS = _seed_block(0)
CALIBRATION_SEEDS = _seed_block(1)
GROUPS = 500                    # of 20 seeds
Z = 5.2
FALSE_FAILURE = norm.sf(Z)      # per check (the Sidak limits keep it for the zero parts)
POWER = 0.999                   # a null is tested where its calibration z - limit >= norm.ppf(POWER)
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
RECTANGLES = [case for case in CASES if "keys" in SIGNAL_CASES[case][0]]      # keys from a memory of another length
LAWS = [("uses", None), ("uses", SKEWED_TARGETS), ("loss_kernel", SKEWED_TARGETS)]
COHERENCE_LAWS = [("W_k", SKEWED_TARGETS), ("W_v", SKEWED_TARGETS), ("W_v", None), ("W_q", SKEWED_TARGETS), ("W_q", None)]


def _law_id(field, data):
    return f"{field}-{'skewed' if data else 'iid'}"


LAW_IDS = [_law_id(*law) for law in LAWS]
COHERENCE_IDS = [_law_id(*law) for law in COHERENCE_LAWS]
NAMES = ["W_q", "W_k", "W_v"]
PARTS = ("within", "across")
RMS_TARGETS = [*((c, n) for c in CASES for n in NAMES), *((c, x) for c in SLOT_CASES for x in "kv")]

# Pins: the cells over their budget on the calibration block (todo P0.10.3; findings 2026-10-24, 2026-10-29, 2026-10-31,
# 2026-11-02), printed by the module's `__main__`.
# (case, target) -> the engine-over-executed per-entry mean square of a projection's (W_*) or a slot's ("k") gradient
OPEN_RMS = {("causal_4q_6k", "W_q"): 0.7973, ("causal_6q_4k", "W_q"): 0.7979, ("cross_4q_6k", "W_q"): 0.7815,
            ("window3_4q_6k", "W_q"): 0.7999, ("zero_slot_T4", "W_q"): 0.7873, ("zero_slot_cross_4q_6k", "W_q"): 0.7853,
            ("T16", "W_q"): 0.7593, ("T16", "W_v"): 0.7776}
# (case, name, law, part, kind) -> `_statistic` of a kernel part: d ("d"), or for a part predicted exactly zero ("zero")
# the measured part's norm over the within-sequence part's
OPEN_KERNELS = {(case, name, law, part, "d"): d for case, name, part, d in [
    ("causal_6q_4k", "W_v", "across", 0.1173), ("T16", "W_q", "within", 0.2001), ("T16", "W_v", "within", 0.1509),
    ("T16", "W_v", "across", 0.2189)] for law in ("uses-skewed", "loss_kernel-skewed")}
# W_k's between-sequence part at the skewed law, predicted zero and measured nonzero, under its Sidak limit (z - limit
# -0.76 at calibration) but pinned: a window of 3 over 8 keys; T16's (-3.1) keeps the zero check (`__main__` omits this)
OPEN_KERNELS |= {("window3_T8", "W_k", law, "across", "zero"): 0.004591 for law in ("uses-skewed", "loss_kernel-skewed")}
OVER_THE_BUDGET = [key for key in OPEN_KERNELS if key[0] == "T16"]      # the pinned d parts at calibration z >= Z


@functools.lru_cache(maxsize=1)
def _passes(case, data, seeds):
    """Per seed of ``seeds``, every backward signal of the shipped model (`validate.measure_signals_batched`) at ``data``
    (None: i.i.d. targets), as arrays (seed, batch, positions, feature)."""
    keywords, base, seq = SIGNAL_CASES[case]
    graph = _attention_graph(**keywords)
    derivation = derive_for(graph, ADAM, init_independent_of=("depth",))
    signals = measure_signals_batched(graph, ADAM, base, {}, batch=4, seq=seq, seeds=seeds, data=data,
                                      derivation=derivation, rules=parameterize(derivation, ADAM))
    return {name: values[0] for name, values in signals.items() if values}


@functools.cache
def _moments(case, data, seeds):
    """Per group of consecutive seeds, the group's mean of each projection's executed within- and between-sequence position
    covariance per entry (name -> (within, across)) and of each appended slot's gradient mean square at the slot ("k",
    "v"): arrays with a leading `GROUPS` axis."""
    passes = _passes(case, data, seeds)
    out = {}
    for name in NAMES:
        x = passes[name]                            # (seed, batch, positions, features)
        batch, features = x.shape[1], x.shape[3]
        same = np.einsum("sbth,sbuh->stu", x, x)
        total = x.sum(axis=1)
        within = same / (batch * features)
        across = (np.einsum("sth,suh->stu", total, total) - same) / (batch * (batch - 1) * features)
        out[name] = (_grouped(within), _grouped(across))
    for label in "kv":
        if f"{label}_appended" in passes:
            out[label] = _grouped((passes[f"{label}_appended"][:, :, -1] ** 2).mean(axis=(1, 2)))
    return out


def _grouped(per_seed):
    return per_seed.reshape(GROUPS, -1, *per_seed.shape[1:]).mean(axis=1)


def _jackknife(stat, *groups):
    """``stat`` of the pooled means of ``groups`` (arrays with a leading group axis): its jackknife bias-corrected value and
    standard deviation over the groups left out one at a time."""
    count = len(groups[0])
    full = stat(*(g.mean(axis=0) for g in groups))
    leave_out = np.array([stat(*((g.sum(axis=0) - g[i]) / (count - 1) for g in groups)) for i in range(count)])
    mean = leave_out.mean(axis=0)
    return count * full - (count - 1) * mean, np.sqrt((count - 1) * ((leave_out - mean) ** 2).mean(axis=0))


def _kernels(name, laws, case, seeds):
    """``jackknife(stat)``: `_jackknife` of ``stat(within, across, ...)`` on the executed covariances at ``name``'s output
    at unit mean variance, a pair per law in ``laws`` (None: i.i.d.)."""
    groups = [m for data in laws for m in _moments(case, data, seeds)[name]]

    def normalised(*pooled):
        scales = [np.diag(within).mean() for within in pooled[::2]]
        return [m / scales[i // 2] for i, m in enumerate(pooled)]
    return lambda stat: _jackknife(lambda *pooled: stat(*normalised(*pooled)), *groups)


def _law(case, data, name, keywords=None):
    """The engine's first-step law of ``name``; ``keywords``: graph keywords overriding the case's."""
    return _predict_case(case, data, keywords=keywords).params[(name, 0)].law


def _delta(case, data, name):
    return _law(case, data, name).delta


def _parts(name, data):
    # W_q's between-sequence part at the skewed law is the open finite-width term of the square cases (`_query_parts`)
    return _query_parts(data) if name == "W_q" else PARTS


def _statistic(predicted, part):
    """d of a part (index ``part``); for a predicted zero matrix the measured part's norm over the within-sequence part's."""
    if predicted.any():
        return lambda *kernels: np.linalg.norm(predicted - kernels[part]) / np.linalg.norm(kernels[part])
    return lambda *kernels: np.linalg.norm(kernels[part]) / np.linalg.norm(kernels[0])


def _kernel_checks(engine, case, name, field, data, seeds):
    """{part: (pin key, statistic, sd, the budget's z - limit)} of a predicted kernel (``engine``: within, across_matrix)
    against the executed one: d against `SIGNAL_MODEL_ERROR`; a predicted zero matrix, its largest measured entry over its
    sd against the Sidak limit of its distinct entries of nonzero sd (those of zero sd, keys no query sees, must be exactly
    zero)."""
    jackknife = _kernels(name, (data,), case, seeds)
    out = {}
    for part in _parts(name, data):
        index = PARTS.index(part)
        predicted = (engine.within, engine.across_matrix)[index]
        value, sd = jackknife(_statistic(predicted, index))
        if predicted.any():
            kind, budget = "d", (value - SIGNAL_MODEL_ERROR) / sd - Z
        else:
            measured, sds = jackknife(lambda *kernels: kernels[index])
            upper = np.triu(np.ones(measured.shape, dtype=bool))
            live = upper & (sds > 0)
            assert not measured[upper & ~live].any(), measured
            kind, budget = "zero", np.max(np.abs(measured[live]) / sds[live]) - norm.isf(FALSE_FAILURE / (2 * live.sum()))
        out[part] = (case, name, _law_id(field, data), part, kind), value, sd, budget
    return out


def _excess(pin, value, sd, budget):
    """z - limit: a pin's two-sided check (the pin an independent estimate of the same mean), else ``budget``."""
    return budget if pin is None else abs(value - pin) / (np.sqrt(2) * sd) - Z


def _kernel_excess(engine, case, name, field, data, seeds=TEST_SEEDS):
    """{part: z - limit} of `_kernel_checks`, a part pinned in `OPEN_KERNELS` checked against its pin."""
    return {part: _excess(OPEN_KERNELS.get(key), value, sd, budget)
            for part, (key, value, sd, budget) in _kernel_checks(engine, case, name, field, data, seeds).items()}


def _rms(case, target, seeds=TEST_SEEDS, keywords=None):
    """(r, sd): the engine's per-entry gradient mean square at a projection's output (``target`` W_*) or an appended slot
    ("k", "v") over the executed one; ``keywords``: the prediction's graph keywords overriding the case's."""
    moments = _moments(case, None, seeds)
    if target in NAMES:
        engine = _predict_case(case, keywords=keywords).backward[target][-1]
        return _jackknife(lambda within: engine / np.diag(within).mean(), moments[target][0])
    engine = _predict_case(case).backward[f"{target}_slot"][-1]
    return _jackknife(lambda ms: engine / ms, moments[target])


def _rms_excess(case, target, r, sd):
    """z - limit of a ratio ``r`` (sd ``sd``): its pin's check (`OPEN_RMS`), else the budget's around one."""
    return _excess(OPEN_RMS.get((case, target)), r, sd, (abs(r - 1) - RMS_MODEL_ERROR) / sd - Z)


def _coherence_excess(shared, case, name, data, seeds=TEST_SEEDS):
    """z - limit of `Coherence.shared` against the coherence formula (`use_kernels.coherence`) on the executed covariances:
    this tests the covariances the engine feeds it, not the formula (the weight's inputs independent positions, as many as
    the executed signal has). The Jacobian's Gram matrix is the i.i.d. law's for W_v and W_q (their Jacobians read the
    attention output's), the loss kernel for W_k."""
    from tensor_engine.use_kernels import Uses, coherence

    positions = _moments(case, data, seeds)[name][0].shape[-1]

    def excess(within, across, *iid):
        kernel = Uses(within, across)
        measured = coherence(Uses(np.eye(positions), 0.0), kernel, 4, mixing=Uses(*iid) if iid else None,
                             inputs=ATTENTION_BASE["width"], gamma=kernel).shared
        return abs(shared - measured) - SIGNAL_MODEL_ERROR * measured
    statistic, sd = _kernels(name, (data, None) if name != "W_k" else (data,), case, seeds)(excess)
    return statistic / sd - Z


def _same(a, b):
    return all(_same(x, y) for x, y in zip(a, b, strict=True)) if isinstance(a, (list, tuple)) else np.array_equal(a, b)


def _values(table):
    return [table[key] for key in sorted(table)]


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


@pytest.mark.parametrize("cached", [_passes, _moments])
def test_the_batched_caches_equal_a_fresh_computation_and_key_every_input(cached):
    """A hit returns the fresh computation's arrays; the case, law and seeds each change the result."""
    args = ("zero_slot_T4", SKEWED_TARGETS, range(GROUPS))
    first = cached(*args)
    assert cached(*args) is first and _same(_values(first), _values(cached.__wrapped__(*args)))
    for changed in [("causal_4q_6k", SKEWED_TARGETS, range(GROUPS)), ("zero_slot_T4", None, range(GROUPS)),
                    ("zero_slot_T4", SKEWED_TARGETS, range(1, GROUPS + 1))]:
        assert not _same(cached(*changed)["W_k"], first["W_k"])


def test_the_prediction_cache_equals_a_fresh_computation_keys_every_input_and_ignores_patched_runs(monkeypatch):
    """A hit is the fresh prediction (byte-identical) without recomputing; the case, law, batch and graph keywords each miss;
    a run with a patched engine neither reads nor writes the cache."""
    import pickle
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


def test_the_jackknife_of_a_mean_is_the_mean_and_its_batch_means_standard_error():
    groups = np.random.default_rng(0).normal(size=(GROUPS, 3))
    value, sd = _jackknife(lambda mean: mean, groups)
    assert np.allclose(value, groups.mean(axis=0)) and np.allclose(sd, groups.std(axis=0, ddof=1) / np.sqrt(GROUPS))


@pytest.mark.slow
@pytest.mark.parametrize("field,data", LAWS, ids=LAW_IDS)
@pytest.mark.parametrize("name", NAMES)
@pytest.mark.parametrize("case", CASES)
def test_signal_kernels_match_the_executed_backward_signals(case, name, field, data):
    """The engine's within- and between-sequence kernels of each projection's gradient against the executed covariance,
    each part within `SIGNAL_MODEL_ERROR` (`OPEN_KERNELS`: its pin, both ways)."""
    excess = _kernel_excess(getattr(_delta(case, data, name), field), case, name, field, data)
    assert max(excess.values()) <= 0, excess


@pytest.mark.slow
@pytest.mark.parametrize("case,name,law,part,kind", OVER_THE_BUDGET)
def test_the_open_kernels_are_over_the_budget(case, name, law, part, kind):
    """An open kernel (todo P0.10.3) that came within the budget is a fix: the test demands its move out of `OPEN_KERNELS`."""
    field, data = LAWS[LAW_IDS.index(law)]
    _, d, sd, _ = _kernel_checks(getattr(_delta(case, data, name), field), case, name, field, data, TEST_SEEDS)[part]
    assert d > SIGNAL_MODEL_ERROR, (d, sd)


@pytest.mark.slow
@pytest.mark.parametrize("case,target", RMS_TARGETS)
def test_signal_rms_matches_the_executed_backward_signals(case, target):
    """The per-entry mean square of the gradient at each projection's output, and at an appended slot (Sum_t p_t,slot g_t at
    the zero value; the constant key's score gradient under the row law at the zero key, which no parameter reads), within
    `RMS_MODEL_ERROR` of the executed one (`OPEN_RMS`: its pin, both ways)."""
    r, sd = _rms(case, target)
    assert _rms_excess(case, target, r, sd) <= 0, (r, sd)


@pytest.mark.slow
@pytest.mark.parametrize("name,data", COHERENCE_LAWS, ids=COHERENCE_IDS)
@pytest.mark.parametrize("case", CASES)
def test_step_coherence_matches_the_executed_signals(case, name, data):
    """`Coherence.shared` of each projection's step against the coherence formula on the executed covariances (as the square
    cases' step-coherence tests): the engine's covariances feed it at the case's own input positions."""
    assert _coherence_excess(_law(case, data, name).coherence.shared, case, name, data) <= 0


@pytest.mark.slow
@pytest.mark.parametrize("case", ["causal_4q_6k", "window3_4q_6k"])
@pytest.mark.parametrize("data", [None, SKEWED_TARGETS], ids=["iid", "skewed"])
@pytest.mark.parametrize("name", ["W_k", "W_v"])
def test_keys_no_query_sees_have_exactly_zero_signal(case, name, data):
    """Keys 4 and 5 are visible to none of the four queries (top-left tril; a window of 3 ending at the query): the
    executed gradient at those positions is exactly zero for every seed (and the others' is not), and so are the engine's
    kernels' rows and columns there, in every field."""
    signals = _passes(case, data, TEST_SEEDS)[name]
    assert signals.shape[2] == 6
    assert np.all(signals[:, :, 4:] == 0.0) and np.all(np.abs(signals[:, :, :4]).sum(axis=(0, 1, 3)) > 0)
    delta = _delta(case, data, name)
    for kernel in (delta.uses, delta.loss_kernel):
        for matrix in (kernel.within, kernel.across_matrix):
            assert np.all(matrix[4:] == 0.0) and np.all(matrix[:, 4:] == 0.0), matrix
        assert np.all(np.diag(kernel.within)[:4] > 0)       # the between-sequence part may vanish (W_k's, W_v's at i.i.d.)


@pytest.mark.slow
@pytest.mark.parametrize("case", SLOT_CASES)
def test_the_projections_step_on_their_own_positions(case):
    """W_k's and W_v's executed gradients are the appended tensors' on the projected positions, exactly, the slot's gradient
    is not zero, and the engine's kernels are on the projected positions (the source extent, not the keys)."""
    passes = _passes(case, None, TEST_SEEDS)
    for name, label in (("W_k", "k"), ("W_v", "v")):
        signals, appended = passes[name], passes[f"{label}_appended"]
        n = signals.shape[2]
        assert appended.shape[2] == n + 1 and np.array_equal(appended[:, :, :n], signals)
        assert np.abs(appended[:, :, n]).sum() > 0
        delta = _delta(case, None, name)
        assert delta.positions == n and delta.uses.within.shape == delta.loss_kernel.within.shape == (n, n)


# ----- nulls: wrong predictions fail the check the shipped rule passes -----------------------------------------------------

def _kernel_null(case, name, law, mutant, seeds=TEST_SEEDS):
    """The kernels with the mask's structure ignored (same extents), or the identity covariance."""
    field, data = LAWS[LAW_IDS.index(law)]
    if mutant == "identity":
        n = _delta(case, data, name).positions
        predicted = SimpleNamespace(within=np.eye(n), across_matrix=np.zeros((n, n)))
    else:
        predicted = getattr(_law(case, data, name, MASK_CASES[case]).delta, field)
    return max(_kernel_excess(predicted, case, name, field, data, seeds).values())


def _rms_null(case, name, seeds=TEST_SEEDS):
    return _rms_excess(case, name, *_rms(case, name, seeds, keywords=MASK_CASES[case]))


def _coherence_null(case, law, seeds=TEST_SEEDS):
    name, data = COHERENCE_LAWS[COHERENCE_IDS.index(law)]
    return _coherence_excess(_law(case, data, name, MASK_CASES[case]).coherence.shared, case, name, data, seeds)


def _slot_null(case, target, seeds=TEST_SEEDS):
    return _rms_excess(case, target, *_rms(case, target, seeds))


def _centring_null(case, name, seeds=TEST_SEEDS):
    kernels = (z for field, data in LAWS
               for z in _kernel_excess(getattr(_delta(case, data, name), field), case, name, field, data, seeds).values())
    return max(*kernels, _rms_excess(case, name, *_rms(case, name, seeds)))


def _scale_null(case, power, seeds=TEST_SEEDS):
    moments = _moments(case, None, seeds)
    factor = (moments["W_k"][0].shape[-1] / moments["W_q"][0].shape[-1]) ** (2 * {"sqrt": 0.5, "linear": 1.0}[power])
    return max(_rms_excess(case, name, factor * r, factor * sd) for name in NAMES for r, sd in [_rms(case, name, seeds)])


# family -> (z - limit of a candidate, the candidates). The identity's loss-kernel null would repeat its uses null (both
# compare against the same executed covariance); the slot cases have no mask to ignore.
NULLS = {
    "kernel": (_kernel_null, [(c, n, law, m) for c in [*MASK_CASES, *SLOT_CASES] for n in NAMES for law in LAW_IDS
                              for m in ("mask_ignored", "identity") if not (m == "identity" and law.startswith("loss_kernel"))
                              and not (m == "mask_ignored" and c in SLOT_CASES)]),
    "rms": (_rms_null, [(c, n) for c in MASK_CASES for n in NAMES]),
    "coherence": (_coherence_null, [(c, law) for c in MASK_CASES for law in COHERENCE_IDS]),
    "slot": (_slot_null, [(c, x) for c in SLOT_CASES for x in ("k", "v", *NAMES)]),
    "centring": (_centring_null, [(c, n) for c in CASES for n in ("W_q", "W_k")]),
    "scale": (_scale_null, [(c, p) for c in RECTANGLES for p in ("sqrt", "linear")]),
}
# family -> the candidates powerless on the calibration block (`calibrate`): z - limit < norm.ppf(POWER)
POWERLESS = {
    "kernel": {(case, "W_q", "uses-iid", "identity") for case in ("cross_4q_6k", "zero_slot_T4", "zero_slot_cross_4q_6k")},
    "rms": {("causal_6q_4k", "W_k"), ("window3_T8", "W_q")},
    "coherence": ({("window3_T8", law) for law in COHERENCE_IDS} | {("window3_6q_4k", law) for law in COHERENCE_IDS[:3]}
                  | {("causal_6q_4k", law) for law in ("W_k-skewed", "W_v-skewed", "W_q-skewed", "W_q-iid")}),
    "slot": {("zero_slot_T4", "k"), *((case, name) for case in SLOT_CASES for name in ("W_k", "W_v"))},
    "centring": set(),
    "scale": set(),
}
# family -> the engine patch its null runs under, after executing the signals
PATCHES = {"slot": (contract, "_score_classes", lambda *args: None), "centring": (softmax, "_SANDWICH", softmax._SANDWICH[:1])}


def _tested(family):
    return pytest.mark.parametrize("candidate", [c for c in NULLS[family][1] if c not in POWERLESS[family]], ids="-".join)


def _patch(monkeypatch, family, cases, seeds):
    """Executes ``cases`` at ``seeds``, then applies ``family``'s patch (`PATCHES`) with predictions uncached."""
    if family in PATCHES:
        for case in cases:
            for data in (None, SKEWED_TARGETS):
                _moments(case, data, seeds)
        monkeypatch.setattr(*PATCHES[family])
        _fresh_predictions(monkeypatch)


@pytest.mark.slow
@_tested("kernel")
def test_a_prediction_ignoring_the_masks_structure_fails_the_executed_comparison(candidate):
    """The null: the case's executed kernels against the prediction with the mask's structure ignored (same extents), and
    against the identity covariance: it fails the comparison the shipped rule passes."""
    assert _kernel_null(*candidate) > 0


@pytest.mark.slow
@_tested("rms")
def test_an_rms_ignoring_the_masks_structure_fails_the_executed_comparison(candidate):
    assert _rms_null(*candidate) > 0


@pytest.mark.slow
@_tested("slot")
def test_a_slot_read_as_a_gaussian_key_fails_the_executed_rms(candidate, monkeypatch):
    """The slot's gradient ("k" / "v") or a projection's, against the executed, with no score classes."""
    _patch(monkeypatch, "slot", candidate[:1], TEST_SEEDS)
    assert _slot_null(*candidate) > 0


@pytest.mark.slow
@_tested("coherence")
def test_a_step_coherence_ignoring_the_masks_structure_fails_the_executed_comparison(candidate):
    assert _coherence_null(*candidate) > 0


@pytest.mark.slow
@_tested("centring")
def test_score_rows_without_their_key_centring_fail_the_executed_comparison(candidate, monkeypatch):
    """The key-centring mutant: the score gradient's rows uncentred, A_t = diag P_t for diag P_t - P_t P_t^T
    (`softmax._SANDWICH`'s first term): the projection reading the score gradient fails a kernel or its RMS check."""
    _patch(monkeypatch, "centring", candidate[:1], TEST_SEEDS)
    assert _centring_null(*candidate) > 0


@pytest.mark.slow
@_tested("scale")
def test_a_key_over_query_length_scale_error_fails_the_executed_rms(candidate):
    """The T-scaling mutants: every projection's predicted gradient RMS times (T_k / T_q)^power, its mean square times the
    square. The kernels are normalised (unit mean variance), so a scale error is invisible to them by construction; the
    RMS ratio sees it (r and its sd scale by the factor): a projection's RMS check fails."""
    assert _scale_null(*candidate) > 0


def _checks(seeds):
    """On ``seeds``: every shipped kernel part's and RMS ratio's (pin key, statistic, sd, the budget's z - limit), and every
    coherence's z - limit."""
    kernels = [check for case in CASES for name in NAMES for field, data in LAWS
               for check in _kernel_checks(getattr(_delta(case, data, name), field), case, name, field, data, seeds).values()]
    rms = [((case, target), r, sd, (abs(r - 1) - RMS_MODEL_ERROR) / sd - Z)
           for case, target in RMS_TARGETS for r, sd in [_rms(case, target, seeds)]]
    coherence = {(case, law): _coherence_excess(_law(case, data, name).coherence.shared, case, name, data, seeds)
                 for case in CASES for law, (name, data) in zip(COHERENCE_IDS, COHERENCE_LAWS)}
    return kernels, rms, coherence


def _nulls(seeds):
    """On ``seeds``: family -> {candidate: z - limit} under the module's pins."""
    out = {}
    for family, (excess, candidates) in NULLS.items():
        with pytest.MonkeyPatch.context() as monkeypatch:
            _patch(monkeypatch, family, {c[0] for c in candidates}, seeds)
            out[family] = {c: excess(*c, seeds) for c in candidates}
    return out


if __name__ == "__main__":      # python -m tests.test_attention_mask_signals: the pins and powerless sets to paste
    kernels, rms, coherence = _checks(CALIBRATION_SEEDS)
    assert max(coherence.values()) <= -Z, coherence                 # no coherence over its budget: no pins
    over = [(key, value, budget) for key, value, _, budget in kernels
            if (value > SIGNAL_MODEL_ERROR if key[-1] == "d" else budget > 0)]
    OPEN_KERNELS = {key: float(f"{value:.4g}") for key, value, _ in over}
    OPEN_RMS = {key: float(f"{r:.4g}") for key, r, _, _ in rms if abs(r - 1) > RMS_MODEL_ERROR}
    OVER_THE_BUDGET = [key for key, _, budget in over if key[-1] == "d" and budget >= 0]
    nulls = _nulls(CALIBRATION_SEEDS)
    POWERLESS = {family: {c for c, z in zs.items() if z < norm.ppf(POWER)} for family, zs in nulls.items()}
    print(f"{OPEN_RMS = }\n{OPEN_KERNELS = }\n{OVER_THE_BUDGET = }\n{POWERLESS = }")
    for family, zs in nulls.items():
        print(family, "z:", {c: round(float(z + Z), 2) for c, z in zs.items()})
