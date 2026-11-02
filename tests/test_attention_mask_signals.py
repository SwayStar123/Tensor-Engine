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
  pins      cells over their budget or within 2 sd of its edge on the calibration block (`OPEN_RMS`, `OPEN_KERNELS`):
            |stat - pin| <= Z sqrt(2) sd (the pin is an independent estimate of the same mean); the open kernels proper
            (`OVER_THE_BUDGET`) also stay over it, d > SIGNAL_MODEL_ERROR.
  nulls     a wrong prediction must fail the check the shipped rule passes. Tested where its calibration z >= 2 Z, so
            its miss rate Phi(Z - z) is at most the checks' false-failure rate; the others are listed as powerless.

False failures (sd from 499 jackknife degrees of freedom: P(t_499 > 5.2) = 1.5e-7). Per check: 1.5e-7 at the budget's
edge (every unpinned cell is >= 2 sd inside it: calibration z <= -2.2, plug-in rate <= 1e-12), the same for each zero
part (Sidak), 2.9e-7 per pin (two-sided), < 1e-60 for the open kernels' over-budget checks (z >= 20.7). Nulls miss at
<= 7e-9 each (smallest z 11.0). File-wide (plug-in sum over the 346 tests' checks): 1.3e-5, from the 41 zero parts
(6e-6) and the 24 pins (7e-6).

Calibration (n = 10,000 per (case, law), z = (statistic - limit) / sd; for nulls, the smallest z of the tested ones):
  shipped: kernels 89 budget parts z <= -2.2, 41 zero parts max entry <= limit - 1.9, 14 pinned; RMS 21 budget z <= -2.2,
           10 pinned; coherence 45, z <= -19.0; open kernels over the budget at z 20.7 (T16 W_v within) to 27.6.
  nulls:   mask ignored, kernels 54 (z >= 28.6); identity 45 (z >= 30.0; not a null: cross_4q_6k, zero_slot_T4,
           zero_slot_cross_4q_6k W_q at i.i.d., z 1.4 / 1.5 / 1.3); mask ignored, RMS 16 (z >= 13.7; powerless:
           causal_6q_4k W_k 7.8, window3_T8 W_q 4.7) and coherence 16 (z >= 12.6; powerless: 14 cells z <= -35, and
           causal_6q_4k W_v 7.7 / 10.1, window3_4q_6k W_q i.i.d. 9.8); slot read as a Gaussian key, RMS 5 (z >= 11.0;
           powerless: T = 4's key slot 8.6, W_v 7.5 / -0.5, W_k -10.9 / -12.9); uncentred score rows (key centring) 18
           (z >= 48: the RMS, the kernels too except W_q's at the unmasked rectangles); an RMS scale error of
           (T_k / T_q)^1/2 6 (z >= 20.0) and of T_k / T_q 6 (z >= 74.9). Power is 1 - 7e-9 or more for each.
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
FALSE_FAILURE = norm.sf(Z)      # per check at a normal sd (the Sidak limits keep it for the zero parts)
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
LAW_IDS = ["uses-iid", "uses-skewed", "loss_kernel-skewed"]
COHERENCE_IDS = ["W_k-skewed", "W_v-skewed", "W_v-iid", "W_q-skewed", "W_q-iid"]
NAMES = ["W_q", "W_k", "W_v"]
PARTS = ("within", "across")

# Cells over their budget, or within 2 sd of its edge (where the budget's check would be a coin flip), on the calibration
# block are pinned two-sided at their calibration value instead (todo P0.10.3).
# (case, target) -> the engine-over-executed per-entry mean square of a projection's (W_*) or a slot's ("k") gradient: W_q's
# deficit, T = 16's W_v, T = 4's key slot (findings 2026-10-24, 2026-10-29, 2026-10-31, 2026-11-02)
OPEN_RMS = {("causal_4q_6k", "W_q"): 0.797, ("causal_6q_4k", "W_q"): 0.798, ("cross_4q_6k", "W_q"): 0.781,
            ("window3_4q_6k", "W_q"): 0.800, ("window3_6q_4k", "W_q"): 0.801, ("zero_slot_T4", "W_q"): 0.787,
            ("zero_slot_cross_4q_6k", "W_q"): 0.785, ("T16", "W_q"): 0.759, ("T16", "W_v"): 0.778,
            ("zero_slot_T4", "k"): 0.806}
# (case, name, field, part) -> `_statistic` of a kernel part at the skewed law (findings 2026-10-24, 2026-11-02): T = 16's
# W_q and W_v within sequences and W_v between them (open, over the budget at z >= 20); W_v between sequences for 6 x 4
# causal and 4 x 6 with a zero slot (d at the budget's edge); W_k's between-sequence part, predicted zero, measured at
# 0.4-0.5% of the within-sequence part's norm (> 5 sd) on both blocks at T = 16 and for a window of 3 over 8 keys
OPEN_KERNELS = {("T16", "W_q", "uses", "within"): 0.200, ("T16", "W_q", "loss_kernel", "within"): 0.200,
                ("T16", "W_v", "uses", "within"): 0.151, ("T16", "W_v", "loss_kernel", "within"): 0.151,
                ("T16", "W_v", "uses", "across"): 0.219, ("T16", "W_v", "loss_kernel", "across"): 0.219,
                ("causal_6q_4k", "W_v", "uses", "across"): 0.117, ("causal_6q_4k", "W_v", "loss_kernel", "across"): 0.117,
                ("zero_slot_cross_4q_6k", "W_v", "uses", "across"): 0.089,
                ("zero_slot_cross_4q_6k", "W_v", "loss_kernel", "across"): 0.089,
                ("T16", "W_k", "uses", "across"): 0.0035, ("T16", "W_k", "loss_kernel", "across"): 0.0035,
                ("window3_T8", "W_k", "uses", "across"): 0.0046, ("window3_T8", "W_k", "loss_kernel", "across"): 0.0046}
OVER_THE_BUDGET = [key for key in OPEN_KERNELS if key[0] == "T16" and key[1] != "W_k"]     # the open kernels proper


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
    """d of a part (index ``part``); for a predicted zero matrix (pinned, `OPEN_KERNELS`) the measured part's norm over the
    within-sequence part's."""
    if predicted.any():
        return lambda *kernels: np.linalg.norm(predicted - kernels[part]) / np.linalg.norm(kernels[part])
    return lambda *kernels: np.linalg.norm(kernels[part]) / np.linalg.norm(kernels[0])


def _kernel_excess(engine, case, name, field, data, seeds=TEST_SEEDS):
    """{part: z - limit} of a predicted kernel (``engine``: within, across_matrix) against the executed one: its pin's
    two-sided check (`OPEN_KERNELS`, at the skewed law), else d's budget; a predicted zero matrix: its largest measured
    entry over its sd against the Sidak limit of its distinct entries of nonzero sd (those of zero sd, keys no query sees,
    must be exactly zero)."""
    jackknife = _kernels(name, (data,), case, seeds)
    out = {}
    for part in _parts(name, data):
        index = PARTS.index(part)
        predicted = (engine.within, engine.across_matrix)[index]
        pin = OPEN_KERNELS.get((case, name, field, part)) if data is SKEWED_TARGETS else None
        if pin is not None:
            value, sd = jackknife(_statistic(predicted, index))
            out[part] = abs(value - pin) / (np.sqrt(2) * sd) - Z
        elif predicted.any():
            d, sd = jackknife(_statistic(predicted, index))
            out[part] = (d - SIGNAL_MODEL_ERROR) / sd - Z
        else:
            measured, sd = jackknife(lambda *kernels: kernels[index])
            upper = np.triu(np.ones(measured.shape, dtype=bool))
            live = upper & (sd > 0)
            assert not measured[upper & ~live].any(), measured
            out[part] = np.max(np.abs(measured[live]) / sd[live]) - norm.isf(FALSE_FAILURE / (2 * live.sum()))
    return out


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
    """z - limit of a ratio ``r`` (sd ``sd``): its pin's two-sided check (`OPEN_RMS`), else the budget's around one."""
    if (case, target) in OPEN_RMS:
        return abs(r - OPEN_RMS[case, target]) / (np.sqrt(2) * sd) - Z
    return (abs(r - 1) - RMS_MODEL_ERROR) / sd - Z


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
@pytest.mark.parametrize("case,name,field,part", OVER_THE_BUDGET)
def test_the_open_kernels_are_over_the_budget(case, name, field, part):
    """An open kernel (todo P0.10.3) that came within the budget is a fix: the test demands its move out of `OPEN_KERNELS`."""
    kernel = getattr(_delta(case, SKEWED_TARGETS, name), field)
    d, sd = _kernels(name, (SKEWED_TARGETS,), case, TEST_SEEDS)(
        _statistic((kernel.within, kernel.across_matrix)[PARTS.index(part)], PARTS.index(part)))
    assert d > SIGNAL_MODEL_ERROR, (d, sd)


@pytest.mark.slow
@pytest.mark.parametrize("case,target", [*((c, n) for c in CASES for n in NAMES), *((c, x) for c in SLOT_CASES for x in "kv")])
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

def _identity(case, data, name, field):
    n = _moments(case, data, TEST_SEEDS)[name][0].shape[-1]
    return SimpleNamespace(within=np.eye(n), across_matrix=np.zeros((n, n)))


def _mask_ignored(case, data, name, field):
    return getattr(_law(case, data, name, MASK_CASES[case]).delta, field)


# (case, law, name) whose identity covariance passes the check (calibration z in the module docstring). The loss-kernel null
# would repeat the uses null: both compare against the same executed covariance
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
    against the identity covariance: it fails the comparison the shipped rule passes."""
    excess = _kernel_excess(mutant(case, data, name, field), case, name, field, data)
    assert max(excess.values()) > 0, excess


# (case, name) whose RMS with the mask ignored passes the check (calibration z in the module docstring)
RMS_NULL_POWERLESS = {("causal_6q_4k", "W_k"), ("window3_T8", "W_q")}


@pytest.mark.slow
@pytest.mark.parametrize("case,name", [(c, n) for c in MASK_CASES for n in NAMES if (c, n) not in RMS_NULL_POWERLESS])
def test_an_rms_ignoring_the_masks_structure_fails_the_executed_comparison(case, name):
    r, sd = _rms(case, name, keywords=MASK_CASES[case])
    assert _rms_excess(case, name, r, sd) > 0, (r, sd)


# The slot read as a Gaussian key passes these checks (calibration z in the module docstring): one slot among 5 or 7 keys
SLOT_NULL_POWERLESS = {("zero_slot_T4", "k"), *((c, n) for c in SLOT_CASES for n in ("W_k", "W_v"))}


@pytest.mark.slow
@pytest.mark.parametrize("case,target", [(c, x) for c in SLOT_CASES for x in ("k", "v", *NAMES)
                                         if (c, x) not in SLOT_NULL_POWERLESS])
def test_a_slot_read_as_a_gaussian_key_fails_the_executed_rms(case, target, monkeypatch):
    """The slot's gradient (``target`` "k" / "v") or a projection's, against the executed, with no score classes."""
    _moments(case, None, TEST_SEEDS)                                # executed before the patch
    monkeypatch.setattr(contract, "_score_classes", lambda *args: None)
    _fresh_predictions(monkeypatch)
    r, sd = _rms(case, target)
    assert _rms_excess(case, target, r, sd) > 0, (r, sd)


# The step coherence is one number; ignoring the mask passes its check here (calibration z in the module docstring)
COHERENCE_NULL_POWERLESS = ({("window3_T8", n, d) for n, d in COHERENCE_LAWS}
                            | {("window3_6q_4k", n, d) for n, d in COHERENCE_LAWS if n != "W_q"}
                            | {("causal_6q_4k", n, d) for n, d in COHERENCE_LAWS} | {("window3_4q_6k", "W_q", None)})


@pytest.mark.slow
@pytest.mark.parametrize("case,name,data", [(c, n, d) for c in MASK_CASES for n, d in COHERENCE_LAWS
                                            if (c, n, d) not in COHERENCE_NULL_POWERLESS])
def test_a_step_coherence_ignoring_the_masks_structure_fails_the_executed_comparison(case, name, data):
    assert _coherence_excess(_law(case, data, name, MASK_CASES[case]).coherence.shared, case, name, data) > 0


def _key_centring_excess(case, name):
    """The checks' z - limit of ``name``'s kernels (each law) and RMS (current engine: the caller patches it)."""
    return [*(z for field, data in LAWS
              for z in _kernel_excess(getattr(_delta(case, data, name), field), case, name, field, data).values()),
            _rms_excess(case, name, *_rms(case, name))]


@pytest.mark.slow
@pytest.mark.parametrize("name", ["W_q", "W_k"])
@pytest.mark.parametrize("case", CASES)
def test_score_rows_without_their_key_centring_fail_the_executed_comparison(case, name, monkeypatch):
    """The key-centring mutant: the score gradient's rows uncentred, A_t = diag P_t for diag P_t - P_t P_t^T
    (`softmax._SANDWICH`'s first term): the projection reading the score gradient fails a kernel or its RMS check."""
    for data in (None, SKEWED_TARGETS):
        _moments(case, data, TEST_SEEDS)                            # executed before the patch
    monkeypatch.setattr(softmax, "_SANDWICH", softmax._SANDWICH[:1])
    _fresh_predictions(monkeypatch)
    excess = _key_centring_excess(case, name)
    assert max(excess) > 0, excess


@pytest.mark.slow
@pytest.mark.parametrize("power", [0.5, 1.0], ids=["sqrt", "linear"])
@pytest.mark.parametrize("case", RECTANGLES)
def test_a_key_over_query_length_scale_error_fails_the_executed_rms(case, power):
    """The T-scaling mutants: every projection's predicted gradient RMS times (T_k / T_q)^power, its mean square times the
    square. The kernels are normalised (unit mean variance), so a scale error is invisible to them by construction; the
    RMS ratio sees it (r and its sd scale by the factor): a projection's RMS check fails."""
    moments = _moments(case, None, TEST_SEEDS)
    factor = (moments["W_k"][0].shape[-1] / moments["W_q"][0].shape[-1]) ** (2 * power)
    excess = [_rms_excess(case, name, factor * r, factor * sd) for name in NAMES for r, sd in [_rms(case, name)]]
    assert max(excess) > 0, excess
