"""First-step attention statistics for single-part fixed masks, against the executed backward signals.

Rectangular causal (torch's top-left tril), unequal-length cross-attention, sliding windows, an appended zero key /
value slot (add_zero_attn: a constant key of the score rows, `softmax.ScoreClasses`) and a longer sequence, on the
square cases' unverified budgets for the score-row law's error (`step_constants_cases`: `UNVERIFIED_SIGNAL_BUDGET`,
`UNVERIFIED_RMS_BUDGET`; `softmax.SCORE_ROWS`).

Method. Each (case, law) runs `SEEDS` hashed seeds of the shipped model in one batched pass
(`validate.measure_signals_batched`) on the checked block `TEST_SEEDS`; pins and unresolved nulls come from the
independent block `CALIBRATION_SEEDS`. A statistic's value and sd are the delete-a-group jackknife's over `GROUPS`
groups (`_jackknife`). A check is z = (statistic - its limit) / sd against `Z`:

  kernel    d = |engine - executed|_F / |executed|_F per part: d - UNVERIFIED_SIGNAL_BUDGET <= Z sd. A part the engine
            predicts exactly zero is checked entry by entry: max |entry| / sd <= the Bonferroni limit of its m distinct
            entries at the per-check rate; entries of zero sd (keys no query sees) must be exactly zero.
  rms       r = engine / executed per-entry gradient mean square: |r - 1| - UNVERIFIED_RMS_BUDGET <= Z sd.
  coherence the coherence formula on the executed covariances: |shared - c| - UNVERIFIED_SIGNAL_BUDGET c <= Z sd.
  pins      open cells on the calibration block (`OPEN_KERNELS`, `OPEN_RMS`; todo P0.10.3): a d or r over its budget
            (`_over`), a zero part not consistent with zero (`_open_level`); each rule equalises its two misclassification
            rates. The pin is an independent estimate of the same mean: a d or r is checked |stat - pin| <= Z sqrt(2) sd
            and must not be inside its budget by Z sd, so a fix fails; a zero part is pinned by its entries (linear
            statistics: its jackknifed norm is not normal-tailed near zero), max |t_i - c_i| / (sqrt(2) sd_i) <= the
            Bonferroni limit of its m entries. Every pin must key a check.
  nulls     a wrong prediction must fail the check the shipped rule passes, or the execution must lie on the shipped
            prediction's side of the midpoint between it and the mutant's (`_nearer`: the signed distance, noise the
            executed statistic's only), counted only where half their gap exceeds the shipped's measured residual (else
            its sign is the model error's). Calibration classes each null (`_calibration`): resolved at z - limit >=
            `LINE` = norm.ppf(POWER) sqrt(2) (predictive power POWER on an independent block), else contradicted
            (`CONTRADICTED`, pinned), unresolved (`UNRESOLVED`) or equal to the shipped prediction (`EQUAL`); an
            unresolved, contradicted or equal null's rule must state so where it fires. None is skipped.
`python -m tests.test_attention_mask_signals` prints every pin and null class from `CALIBRATION_SEEDS`; the sets
and dicts below are equivalent to its output.

False failures on a fresh block (normal tails; findings 2026-11-03), with the 40 zero parts kept checked exact zeros
(1.0e-7 each, 4.0e-6 together). Per pin, unconditionally (any mean; pin and statistic two independent estimates): 2.0e-7
per d or r, 1.0e-7 per zero part. With the calibration values as the means: 2 sf(Z sqrt 2) = 1.9e-13 per d or r band,
< 1e-14 per zero part, plus Phi(-z_b - Z) for leaving the budget's outside (9.4e-8 at the RMS pin nearest it); at most
1.0e-7 per budget check (a cell at its edge exceeds it: window3_6q_4k's W_q RMS, z -0.10 / 1.78). The checks: 4.2e-6
with the calibration values as means, 7.9e-6 with the pins' unconditional rates. The nulls (`_report`): 2.4e-4 summed,
Phi(-(z - limit) / sqrt 2) per resolved null at its calibration value, sf(Z) per unresolved band, dominated by the
nulls nearest `LINE` (at most 1e-3 each). File-wide: 2.5e-4. These read the jackknife z as normal, which it is only
approximately in its tails. Without the exact zeros it is not
bounded below percent level: read as means, those parts' calibration entries give up to 3.6e-2 (an upper estimate: an
exact zero's noise read as signal), and a nonzero part the calibration passed fails with probability up to
`_open_level` (1.0-1.6%). A d or r pin tolerates Z sqrt(2) sd around its own noisy value, so at the budget's edge it
accepts 2.15 sd more degradation than the budget check (`causal_4q_6k` W_q, 0.25 sd inside the edge: 2.40 sd, r >=
0.717 against 0.743); the budget bound alone fails pinned edge cells on the test block (cross_4q_6k's W_q, z 5.59).
"""
import dataclasses
import functools
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.optimize import brentq
from scipy.stats import norm

from tensor_engine import ADAM, derive_for
from tensor_engine.primitives import contract, softmax
from tensor_engine.validate import measure_signals_batched
from tests import step_constants_cases
from tests.cached import cache
from tests.step_constants_cases import (ATTENTION_BASE, SIGNAL_CASES, SKEWED_TARGETS, UNVERIFIED_RMS_BUDGET,
                                        UNVERIFIED_SIGNAL_BUDGET, _attention_graph, _executed_covariances,
                                        _fresh_predictions, _pooled_leave_groups_out, _predict_case, _predict_fresh,
                                        _query_parts, hashed_seeds)

SEEDS = 10_000
TEST_SEEDS = hashed_seeds(SEEDS, 0)
CALIBRATION_SEEDS = hashed_seeds(SEEDS, 1)
GROUPS = 500                    # of 20 seeds
Z = 5.2
FALSE_FAILURE = norm.sf(Z)      # per check (the Bonferroni limits keep it for the zero parts)
POWER = 0.999                   # a null is tested where its calibration z - limit >= norm.ppf(POWER) sqrt(2)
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
INVISIBLE_KEY_CASES = ("causal_4q_6k", "window3_4q_6k")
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

# Pins: the open cells of the calibration block (todo P0.10.3; findings 2026-11-02, 2026-11-03), `__main__`'s output.
# (case, target) -> the engine-over-executed per-entry mean square of a projection's (W_*) or a slot's ("k") gradient
OPEN_RMS = {("causal_4q_6k", "W_q"): 0.7973,
            ("causal_6q_4k", "W_q"): 0.7979,
            ("cross_4q_6k", "W_q"): 0.7815,
            ("window3_4q_6k", "W_q"): 0.7999,
            ("zero_slot_T4", "W_q"): 0.7873,
            ("zero_slot_cross_4q_6k", "W_q"): 0.7853,
            ("T16", "W_q"): 0.7593,
            ("T16", "W_v"): 0.7776}
# (case, name, law, part, kind) -> a kernel part's d ("d"), or for a part predicted exactly zero ("zero") its measured
# entries (`_kernel_checks`)
OPEN_KERNELS = {
    ("causal_6q_4k", "W_v", "uses-skewed", "across", "d"): 0.1173,
    ("causal_6q_4k", "W_v", "loss_kernel-skewed", "across", "d"): 0.1173,
    ("window3_T8", "W_k", "uses-skewed", "across", "zero"): (
        0.009584, -0.00162, 0.002037, -0.002009, 0.0007526, -0.002195, -0.003838, -0.002711, 0.003271, -0.002646,
        0.004377, -0.001522, -0.001549, 0.002601, -0.002912, -0.002325, 0.0008534, -0.000701, 0.003906, -0.001017,
        -0.0001073, -0.006441, 0.002916, 0.000235, 0.0003257, -0.0002579, 4.557e-05, -4.393e-05, -0.001918,
        0.0004701, 0.001557, -0.0003217, -0.001588, 0.002011, 0.002157, 0.004949
    ),
    ("window3_T8", "W_k", "loss_kernel-skewed", "across", "zero"): (
        0.009584, -0.00162, 0.002037, -0.002009, 0.0007526, -0.002195, -0.003838, -0.002711, 0.003271, -0.002646,
        0.004377, -0.001522, -0.001549, 0.002601, -0.002912, -0.002325, 0.0008534, -0.000701, 0.003906, -0.001017,
        -0.0001073, -0.006441, 0.002916, 0.000235, 0.0003257, -0.0002579, 4.557e-05, -4.393e-05, -0.001918,
        0.0004701, 0.001557, -0.0003217, -0.001588, 0.002011, 0.002157, 0.004949
    ),
    ("window3_T8", "W_v", "uses-iid", "across", "zero"): (
        0.00652, 0.003322, 0.007486, 0.001259, 0.007284, -0.0005672, 0.002467, 0.006887, 0.004794, 0.002482,
        0.002351, 0.0005897, 0.001497, 0.0001732, 0.003047, 0.00203, 0.003152, 0.003132, 0.003866, 0.002145,
        -0.0007706, 0.007562, 0.007283, 0.002999, 0.003977, 0.00139, 0.002472, 0.003806, 0.001963, 0.002637,
        0.002548, 0.001664, 0.002166, -0.000784, 0.001203, 0.0007621
    ),
    ("window3_4q_6k", "W_v", "uses-iid", "across", "zero"): (
        0.03416, 0.01003, 0.003679, 0.002299, 3.768e-05, 0.0009036, 0.001474, 0.001811, -0.0006932, -0.0009462
    ),
    ("T16", "W_q", "uses-skewed", "within", "d"): 0.2001,
    ("T16", "W_q", "loss_kernel-skewed", "within", "d"): 0.2001,
    ("T16", "W_v", "uses-iid", "across", "zero"): (
        0.03701, 0.03275, 0.02834, 0.01184, 0.01713, 0.01402, 0.01334, 0.0106, -0.0009182, 0.001315, 0.001706,
        0.004881, 0.005222, 0.0008892, -0.001445, -0.0001656, 0.02403, 0.01692, 0.007465, 0.009949, 0.01394,
        0.006719, 0.006577, 0.00646, 0.005406, -0.002415, 0.002358, 0.001768, 0.00252, 0.0009266, 0.0004823,
        0.01388, 0.003384, 0.002562, 0.007626, 0.005286, 0.002687, 0.002323, 0.004349, 0.001992, 0.004271, 0.003569,
        -0.0004214, -0.0003853, -0.0002543, -0.0004557, 0.002245, 0.004904, 0.002223, -0.000435, 0.003748, 0.002525,
        0.001565, 0.0005903, 0.0007328, -0.000981, 0.000896, 0.0001229, 0.00664, 0.005226, 0.008372, 0.005364,
        0.0005045, 0.003785, 0.003735, 0.001593, 0.001216, 0.001043, 0.0009271, -5.737e-05, 0.00159, 0.001389,
        0.003047, 0.0009802, 0.0007759, 0.003004, 0.001512, -7.221e-05, -0.0004342, 0.0003706, 0.0004616, 0.0007285,
        0.0009051, 0.002589, 0.001707, 0.001613, 0.0004288, 0.000217, 0.001454, 0.00141, -7.242e-05, 0.003508,
        0.0004711, 9.406e-05, 7.379e-05, 6.442e-05, 0.0003748, 0.0005316, 0.001084, -0.0001547, 0.0006063,
        0.0001683, 0.001054, -0.0003149, 0.0008882, 0.0004387, 0.001014, -0.000141, 0.002331, 0.001211, 0.001175,
        0.0009318, 0.000865, 0.0001655, 0.000124, 8.355e-05, 0.00111, 0.0005197, -4.156e-05, 7.654e-05, 0.0002829,
        0.0002994, 0.0002206, 0.0003153, 0.000642, 0.0002949, -0.0003145, 0.0006461, -0.0002646, -1.024e-05,
        0.0005414, -0.0001544, -0.000135, -0.0001961, 6.508e-05, 0.0002176
    ),
    ("T16", "W_v", "uses-skewed", "within", "d"): 0.1509,
    ("T16", "W_v", "uses-skewed", "across", "d"): 0.2189,
    ("T16", "W_v", "loss_kernel-skewed", "within", "d"): 0.1509,
    ("T16", "W_v", "loss_kernel-skewed", "across", "d"): 0.2189,
}


@functools.lru_cache(maxsize=1)
def _passes(case, data, seeds):
    """Per seed of ``seeds``, every backward signal of the shipped model (`validate.measure_signals_batched`) at ``data``
    (None: i.i.d. targets), as arrays (seed, batch, positions, feature)."""
    keywords, base, seq = SIGNAL_CASES[case]
    graph = _attention_graph(**keywords)
    derivation = derive_for(graph, ADAM, init_independent_of=("depth",))
    signals = measure_signals_batched(graph, ADAM, base, {}, batch=4, seq=seq, seeds=seeds, data=data,
                                      derivation=derivation)
    return {name: values[0] for name, values in signals.items() if values}


@cache
def _moments(case, data, seeds):
    """Grouped projection covariances and slot mean squares, plus the exact visibility and slot checks on the raw signals."""
    passes = _passes(case, data, seeds)
    _passes.cache_clear()
    passes = {name: x for name, x in passes.items() if name in NAMES or name in ("k_appended", "v_appended")}
    out = {}
    for name in NAMES:
        x = passes[name]                            # (seed, batch, positions, features)
        batch, features = x.shape[1], x.shape[3]
        same = np.einsum("sbth,sbuh->stu", x, x)
        total = x.sum(axis=1)
        within = same / (batch * features)
        across = (np.einsum("sth,suh->stu", total, total) - same) / (batch * (batch - 1) * features)
        out[name] = (_grouped(within), _grouped(across))
        if case in INVISIBLE_KEY_CASES and name in ("W_k", "W_v"):
            hidden_zero = np.all(x[:, :, 4:] == 0.0)
            visible_nonzero = np.all(np.abs(x[:, :, :4]).sum(axis=(0, 1, 3)) > 0)
            out[f"{name}_visibility"] = x.shape[2], hidden_zero and visible_nonzero
    for name, label in (("W_k", "k"), ("W_v", "v")):
        if f"{label}_appended" in passes:
            signals, appended = passes[name], passes[f"{label}_appended"]
            out[label] = _grouped((appended[:, :, -1] ** 2).mean(axis=(1, 2)))
            n = signals.shape[2]
            aligned = appended.shape[2] == n + 1 and np.array_equal(appended[:, :, :n], signals)
            out[f"{label}_positions"] = n, aligned, aligned and np.abs(appended[:, :, n]).sum() > 0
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


def _bonferroni(m):
    """The two-sided limit of the largest of ``m`` normal z's at the per-check rate."""
    return norm.isf(FALSE_FAILURE / (2 * m))


@functools.cache
def _open_level(m):
    """The p-value under which a predicted-zero part of ``m`` entries is open: where its two errors are equal, an exact zero
    called open and a nonzero part passing the calibration (max |entry| / sd < x) then failing the zero check (limit L);
    the latter, for one dominant entry of mean mu, Phi(x - mu) Phi(mu - L), is largest at mu = (x + L) / 2."""
    limit = _bonferroni(m)

    def gap(log_level):
        return log_level - 2 * norm.logcdf((norm.isf(np.exp(log_level) / (2 * m)) - limit) / 2)
    return float(np.exp(brentq(gap, np.log(FALSE_FAILURE), np.log(0.5))))


def _kernel_checks(engine, case, name, field, data, seeds):
    """{part: (pin key, statistic, sd, the budget's z - limit, open)} of a predicted kernel (``engine``: within,
    across_matrix) against the executed one: d against `UNVERIFIED_SIGNAL_BUDGET`, open over it (`_over`); a predicted
    zero matrix, its distinct entries of nonzero sd (upper triangle, row-major; those of zero sd, keys no query sees,
    must be exactly zero), the largest over its sd against `_bonferroni`, open where its p-value is under
    `_open_level`."""
    jackknife = _kernels(name, (data,), case, seeds)
    out = {}
    for part in _parts(name, data):
        index = PARTS.index(part)
        predicted = (engine.within, engine.across_matrix)[index]
        if predicted.any():
            value, sd = jackknife(lambda *k: np.linalg.norm(predicted - k[index]) / np.linalg.norm(k[index]))
            kind, budget = "d", (value - UNVERIFIED_SIGNAL_BUDGET) / sd - Z
            is_open = _over(budget)
        else:
            measured, sds = jackknife(lambda *kernels: kernels[index])
            upper = np.triu(np.ones(measured.shape, dtype=bool))
            live = upper & (sds > 0)
            assert not measured[upper & ~live].any(), measured
            value, sd = measured[live], sds[live]
            m, largest = value.size, np.max(np.abs(value) / sd)
            kind, budget = "zero", largest - _bonferroni(m)
            is_open = 2 * m * norm.sf(largest) < _open_level(m)
        out[part] = (case, name, _law_id(field, data), part, kind), value, sd, budget, is_open
    return out


def _over(budget):
    """A d or r is open where it is over its budget (z_b = budget + Z > 0), and a pinned one must keep z_b >= -Z (not
    inside the budget by Z sd, so a fix fails). Deciding at z_b = t, a cell of mean mu wrongly passes the calibration and
    then fails the test block with probability Phi(t - mu) sf(Z - mu) unpinned, sf(t - mu) Phi(-Z - mu) pinned, at most
    sf((Z - t) / 2)^2 and sf((Z + t) / 2)^2: equal, 2.2e-5, at t = 0."""
    return budget + Z > 0


def _excess(pin, value, sd, budget, kind="d"):
    """z - limit: unpinned, ``budget``; pinned, the pin's two-sided check (the pin an independent estimate of the same
    mean): a d or r within Z sqrt(2) sd and z_b >= -Z (`_over`); a zero part's entries (``kind`` "zero") each within
    sqrt(2) sd times their `_bonferroni` limit."""
    if pin is None:
        return budget
    pin = np.asarray(pin)
    assert pin.shape == np.shape(value), (pin.shape, np.shape(value))
    z = np.abs(value - pin) / (np.sqrt(2) * sd)
    if kind == "zero":
        return z.max() - _bonferroni(z.size)
    return max(z - Z, -(budget + 2 * Z))


def _kernel_excess(engine, case, name, field, data, seeds=TEST_SEEDS):
    """{part: z - limit} of `_kernel_checks`, a part pinned in `OPEN_KERNELS` checked against its pin."""
    return {part: _excess(OPEN_KERNELS.get(key), value, sd, budget, key[-1])
            for part, (key, value, sd, budget, _) in _kernel_checks(engine, case, name, field, data, seeds).items()}


def _engine_rms(case, target, keywords=None):
    """The engine's per-entry gradient mean square at a projection's output (``target`` W_*) or an appended slot ("k",
    "v"); ``keywords``: the prediction's graph keywords overriding the case's."""
    return _prediction_rms(_predict_case(case, keywords=keywords if target in NAMES else None), target)


def _prediction_rms(prediction, target):
    name = target if target in NAMES else f"{target}_slot"
    return prediction.backward[name][-1]


def _executed_rms(case, target, seeds):
    """``jackknife(stat)``: `_jackknife` of ``stat`` of the executed per-entry gradient mean square at ``target``."""
    moments = _moments(case, None, seeds)
    if target in NAMES:
        return lambda stat: _jackknife(lambda within: stat(np.diag(within).mean()), moments[target][0])
    return lambda stat: _jackknife(stat, moments[target])


def _rms(case, target, seeds=TEST_SEEDS, keywords=None):
    """(r, sd): `_engine_rms` over the executed one."""
    engine = _engine_rms(case, target, keywords)
    return _executed_rms(case, target, seeds)(lambda executed: engine / executed)


def _rms_budget(r, sd):
    return (abs(r - 1) - UNVERIFIED_RMS_BUDGET) / sd - Z


def _rms_excess(case, target, r, sd):
    """z - limit of a ratio ``r`` (sd ``sd``): its pin's check (`OPEN_RMS`), else the budget's around one."""
    return _excess(OPEN_RMS.get((case, target)), r, sd, _rms_budget(r, sd))


def _coherence_formula(positions):
    """The coherence formula (`use_kernels.coherence`) of a kernel (within, across) at ``positions`` independent input
    positions; a second kernel (``iid``), the Jacobian's Gram matrix, else the kernel itself."""
    from tensor_engine.use_kernels import Uses, coherence

    def formula(within, across, *iid):
        kernel = Uses(within, across)
        return coherence(Uses(np.eye(positions), 0.0), kernel, 4, mixing=Uses(*iid) if iid else None,
                         inputs=ATTENTION_BASE["width"], gamma=kernel).shared
    return formula


def _mixed(name):
    """W_v's and W_q's Jacobians read the attention output's: their Gram matrix is the i.i.d. law's kernel."""
    return name != "W_k"


def _executed_coherence(case, name, data, seeds):
    """``jackknife(stat)``: `_jackknife` of ``stat`` of the coherence formula on the executed covariances: the weight's
    inputs independent positions, as many as the executed signal has; the Jacobian's Gram matrix the i.i.d. law's for
    W_v and W_q (their Jacobians read the attention output's), the loss kernel for W_k."""
    formula = _coherence_formula(_moments(case, data, seeds)[name][0].shape[-1])
    jackknife = _kernels(name, (data, None) if _mixed(name) else (data,), case, seeds)
    return lambda stat: jackknife(lambda *pooled: stat(formula(*pooled)))


def _coherence_excess(shared, case, name, data, seeds=TEST_SEEDS):
    """z - limit of `Coherence.shared` against `_executed_coherence`: this tests the covariances the engine feeds the
    formula, not the formula."""
    statistic, sd = _executed_coherence(case, name, data, seeds)(
        lambda measured: abs(shared - measured) - UNVERIFIED_SIGNAL_BUDGET * measured)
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
def test_the_batched_caches_equal_a_fresh_computation_and_key_every_input(cached, request):
    """A hit returns the fresh computation's results; the case, law and seeds each change the result."""
    request.addfinalizer(_passes.cache_clear)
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


def test_the_jackknife_of_a_mean_is_the_mean_and_its_batch_means_standard_error():
    groups = np.random.default_rng(0).normal(size=(GROUPS, 3))
    value, sd = _jackknife(lambda mean: mean, groups)
    assert np.allclose(value, groups.mean(axis=0)) and np.allclose(sd, groups.std(axis=0, ddof=1) / np.sqrt(GROUPS))


def test_the_comparison_is_the_distance_from_the_midpoint_toward_the_shipped_prediction():
    """On groups drawn around the shipped prediction `_nearer`'s z is half their gap over the mean's standard error and
    flips sign with the predictions swapped; the ratios are half the gap over each prediction's residual."""
    shipped, mutant = np.array([1.0, 0.2]), np.array([1.0, 0.3])
    groups = shipped + np.random.default_rng(0).normal(scale=0.1, size=(GROUPS, 2))
    mean = groups.mean(axis=0)

    def compare(p, q):
        return _compare(lambda stat: _jackknife(stat, groups), p, q)
    expected = (0.05 - (mean[1] - 0.2)) / (groups[:, 1].std(ddof=1) / np.sqrt(GROUPS))
    forward, backward = compare(shipped, mutant), compare(mutant, shipped)
    assert np.isclose(forward.z, expected) and np.isclose(backward.z, -expected) and forward.z > Z
    assert np.isclose(forward.shipped_ratio, 0.05 / np.linalg.norm(shipped - mean))
    assert np.isclose(forward.mutant_ratio, 0.05 / np.linalg.norm(mutant - mean)) and compare(shipped, shipped) is None


@pytest.mark.slow
@pytest.mark.parametrize("field,data", LAWS, ids=LAW_IDS)
@pytest.mark.parametrize("name", NAMES)
@pytest.mark.parametrize("case", CASES)
def test_signal_kernels_match_the_executed_backward_signals(case, name, field, data):
    """The engine's within- and between-sequence kernels of each projection's gradient against the executed covariance,
    each part within `UNVERIFIED_SIGNAL_BUDGET` (`OPEN_KERNELS`: its pin, both ways)."""
    excess = _kernel_excess(getattr(_delta(case, data, name), field), case, name, field, data)
    assert max(excess.values()) <= 0, excess


def test_every_pin_keys_a_shipped_check():
    """A pin or unresolved null no check reads (an engine fix that changed a part's kind, a renamed case) fails instead
    of vanishing."""
    kernel_keys = set()
    for case in CASES:
        for name in NAMES:
            for field, data in LAWS:
                kernel = getattr(_delta(case, data, name), field)
                for part in _parts(name, data):
                    predicted = (kernel.within, kernel.across_matrix)[PARTS.index(part)]
                    kernel_keys.add((case, name, _law_id(field, data), part, "d" if predicted.any() else "zero"))
    assert set(OPEN_KERNELS) <= kernel_keys and set(OPEN_RMS) <= set(RMS_TARGETS)
    assert all(candidate in NULLS[family][1] for family, candidate in {*EQUAL, *UNRESOLVED, *CONTRADICTED})


@pytest.mark.slow
@pytest.mark.parametrize("case,target", RMS_TARGETS)
def test_signal_rms_matches_the_executed_backward_signals(case, target):
    """The per-entry mean square of the gradient at each projection's output, and at an appended slot (Sum_t p_t,slot g_t at
    the zero value; the constant key's score gradient under the row law at the zero key, which no parameter reads), within
    `UNVERIFIED_RMS_BUDGET` of the executed one (`OPEN_RMS`: its pin, both ways)."""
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
@pytest.mark.parametrize("case", INVISIBLE_KEY_CASES)
@pytest.mark.parametrize("data", [None, SKEWED_TARGETS], ids=["iid", "skewed"])
@pytest.mark.parametrize("name", ["W_k", "W_v"])
def test_keys_no_query_sees_have_exactly_zero_signal(case, name, data):
    """Keys 4 and 5 are visible to none of the four queries (top-left tril; a window of 3 ending at the query): the
    executed gradient at those positions is exactly zero for every seed (and the others' is not), and so are the engine's
    kernels' rows and columns there, in every field."""
    positions, visibility = _moments(case, data, TEST_SEEDS)[f"{name}_visibility"]
    assert positions == 6
    assert visibility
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
    moments = _moments(case, None, TEST_SEEDS)
    for name, label in (("W_k", "k"), ("W_v", "v")):
        n, aligned, nonzero = moments[f"{label}_positions"]
        assert aligned
        assert nonzero
        delta = _delta(case, None, name)
        assert delta.positions == n and delta.uses.within.shape == delta.loss_kernel.within.shape == (n, n)


# ----- nulls: wrong predictions fail the checks the shipped rule passes -----------------------------------------------

# a calibration z - limit at which an independent block's fails w.p. under 1 - POWER
LINE = norm.ppf(POWER) * np.sqrt(2)


def _nearer(shipped, mutant, measured):
    """``measured``'s signed distance from the midpoint of two predictions along their difference, positive on the
    shipped's side."""
    direction = (mutant - shipped) / np.linalg.norm(mutant - shipped)
    return float(np.sum(direction * ((shipped + mutant) / 2 - measured)))


@dataclasses.dataclass(frozen=True)
class Comparison:
    """`_nearer` on the executed statistic (``value``, ``sd``), and half the mutant's displacement over the shipped's
    and over the mutant's measured residual (``shipped_ratio``, ``mutant_ratio``): where a ratio is under one the
    execution is farther from that prediction than half their gap, so `_nearer`'s sign is the model error's, not the
    rule's."""
    value: float
    sd: float
    shipped_ratio: float
    mutant_ratio: float

    @property
    def z(self):
        return self.value / self.sd


def _compare(jackknife, shipped, mutant, measure=lambda executed: executed):
    """The `Comparison` of two predictions on the executed statistic ``measure(*pooled)`` (``jackknife``: over its
    groups); None where they are equal (only the mutant's own check can fire)."""
    shipped, mutant = np.asarray(shipped, dtype=float), np.asarray(mutant, dtype=float)
    if np.array_equal(shipped, mutant):
        return None

    def stat(*pooled):
        executed = np.asarray(measure(*pooled), dtype=float)
        return np.append(_nearer(shipped, mutant, executed), executed)
    values, sds = jackknife(stat)
    executed = values[1:].reshape(shipped.shape)
    half = np.linalg.norm(mutant - shipped) / 2
    return Comparison(float(values[0]), float(sds[0]), half / np.linalg.norm(shipped - executed),
                      half / np.linalg.norm(mutant - executed))


def _kernels_null(shipped, mutant, case, name, field, data, seeds):
    """(z - limit of the mutant kernels' check (`_kernel_excess`), the `Comparison` of each part they change)."""
    jackknife = _kernels(name, (data,), case, seeds)
    comparisons = []
    for part in _parts(name, data):
        index = PARTS.index(part)
        s, m = ((k.within, k.across_matrix)[index] for k in (shipped, mutant))
        comparisons.append(_compare(jackknife, s, m, lambda *kernels, i=index: kernels[i]))
    return max(_kernel_excess(mutant, case, name, field, data, seeds).values()), comparisons


def _rms_null_of(case, target, shipped, mutant, seeds):
    """(z - limit of the mutant mean square's check (`_rms_excess`), [its `Comparison`])."""
    jackknife = _executed_rms(case, target, seeds)
    return (_rms_excess(case, target, *jackknife(lambda executed: mutant / executed)),
            [_compare(jackknife, shipped, mutant)])


def _joined(nulls):
    """Several (budget, comparisons) as one: the largest budget, every comparison."""
    budgets, comparisons = zip(*nulls, strict=True)
    return max(budgets), [c for cs in comparisons for c in cs]


@cache
def _patched_prediction(case, data, patch):
    """Share the read-only prediction for an explicit mutant, computed outside the shipped prediction cache."""
    with pytest.MonkeyPatch.context() as monkeypatch:
        monkeypatch.setattr(*patch)
        _fresh_predictions(monkeypatch)
        return _predict_case(case, data)


SLOT_PATCH = (contract, "_score_classes", lambda *args: None)     # the zero slot read as a Gaussian key
CENTRING_PATCH = (softmax, "_SANDWICH", softmax._SANDWICH[:1])    # omit the score rows' key centring


def _kernel_null(case, name, law, mutant, seeds):
    """The kernels with the mask's structure ignored (same extents), or the identity covariance."""
    field, data = LAWS[LAW_IDS.index(law)]
    shipped = getattr(_delta(case, data, name), field)
    if mutant == "identity":
        n = shipped.within.shape[0]
        predicted = SimpleNamespace(within=np.eye(n), across_matrix=np.zeros((n, n)))
    else:
        predicted = getattr(_law(case, data, name, MASK_CASES[case]).delta, field)
    return _kernels_null(shipped, predicted, case, name, field, data, seeds)


def _rms_null(case, name, seeds):
    return _rms_null_of(case, name, _engine_rms(case, name), _engine_rms(case, name, MASK_CASES[case]), seeds)


def _coherence_null(case, law, mutant, seeds):
    """The coherence with the mask's structure ignored (same extents), with the zero slot read as a Gaussian key, or the
    formula's at identity covariances."""
    name, data = COHERENCE_LAWS[COHERENCE_IDS.index(law)]
    shipped = _law(case, data, name).coherence.shared
    if mutant == "identity":
        n = _moments(case, data, seeds)[name][0].shape[-1]
        identity = (np.eye(n), 0.0)
        predicted = _coherence_formula(n)(*identity, *(identity if _mixed(name) else ()))
    elif mutant == "gaussian_slot":
        predicted = _patched_prediction(case, data, SLOT_PATCH).params[(name, 0)].law.coherence.shared
    else:
        predicted = _law(case, data, name, MASK_CASES[case]).coherence.shared
    return (_coherence_excess(predicted, case, name, data, seeds),
            [_compare(_executed_coherence(case, name, data, seeds), shipped, predicted)])


def _slot_null(case, target, seeds):
    mutant = _prediction_rms(_patched_prediction(case, None, SLOT_PATCH), target)
    return _rms_null_of(case, target, _engine_rms(case, target), mutant, seeds)


def _centring_null(case, name, seeds):
    kernels = [getattr(_patched_prediction(case, data, CENTRING_PATCH).params[(name, 0)].law.delta, field)
               for field, data in LAWS]
    rms = _prediction_rms(_patched_prediction(case, None, CENTRING_PATCH), name)
    return _joined([*(_kernels_null(getattr(_delta(case, data, name), field), mutant, case, name, field, data, seeds)
                      for (field, data), mutant in zip(LAWS, kernels, strict=True)),
                    _rms_null_of(case, name, _engine_rms(case, name), rms, seeds)])


def _scale_null(case, power, seeds):
    moments = _moments(case, None, seeds)
    factor = (moments["W_k"][0].shape[-1] / moments["W_q"][0].shape[-1]) ** (2 * {"sqrt": 0.5, "linear": 1.0}[power])
    return _joined([_rms_null_of(case, name, engine, factor * engine, seeds)
                    for name in NAMES for engine in [_engine_rms(case, name)]])


# family -> ((budget z - limit, comparisons) of a candidate at seeds, the candidates). The identity's loss-kernel null
# would repeat its uses null (both compare against the same executed covariance); the slot cases have no mask to ignore.
NULLS = {
    "kernel": (_kernel_null, [(c, n, law, m) for c in [*MASK_CASES, *SLOT_CASES] for n in NAMES for law in LAW_IDS
                              for m in ("mask_ignored", "identity") if not (m == "identity" and law.startswith("loss_kernel"))
                              and not (m == "mask_ignored" and c in SLOT_CASES)]),
    "rms": (_rms_null, [(c, n) for c in MASK_CASES for n in NAMES]),
    "coherence": (_coherence_null, [(c, law, m) for c in [*MASK_CASES, *SLOT_CASES] for law in COHERENCE_IDS
                                    for m in (("identity", "gaussian_slot") if c in SLOT_CASES else
                                              ("mask_ignored", "identity"))]),
    "slot": (_slot_null, [(c, x) for c in SLOT_CASES for x in ("k", "v", *NAMES)]),
    "centring": (_centring_null, [(c, n) for c in CASES for n in ("W_q", "W_k")]),
    "scale": (_scale_null, [(c, p) for c in RECTANGLES for p in ("sqrt", "linear")]),
}
# (family, candidate) whose mutant equals the shipped prediction on every statistic it is compared on: no null
EQUAL = {*(("coherence", (case, f"W_q-{law}", "identity")) for case in ("cross_4q_6k", *SLOT_CASES)
           for law in ("skewed", "iid")),
         *(("coherence", (case, f"W_q-{law}", "gaussian_slot")) for case in SLOT_CASES for law in ("skewed", "iid"))}
# (family, candidate): the nulls neither resolved nor contradicted on the calibration block
UNRESOLVED = {("coherence", ("causal_6q_4k", "W_v-skewed", "mask_ignored")),
              *(("coherence", (case, f"W_v-{law}", "mask_ignored")) for case in ("window3_T8", "window3_6q_4k")
                for law in ("skewed", "iid")),
              *(("kernel", (case, "W_q", "uses-iid", "identity")) for case in ("cross_4q_6k", *SLOT_CASES)),
              ("rms", ("window3_T8", "W_q")),
              ("coherence", ("zero_slot_T4", "W_k-skewed", "gaussian_slot")),
              *(("coherence", (case, f"W_v-{law}", "gaussian_slot"))
                for case in SLOT_CASES for law in ("skewed", "iid")),
              ("slot", ("zero_slot_T4", "k")), ("slot", ("zero_slot_T4", "W_k")),
              ("slot", ("zero_slot_cross_4q_6k", "W_k"))}
# (family, candidate) -> (comparison index, `_nearer`): the nulls the calibration block contradicts
CONTRADICTED = {}


def _rule_statement(family, candidate):
    """The statement the rule a null mutates makes where it fires (`softmax.ScoreRows.unconfirmed`)."""
    # the slot mutants drop the constant key's class, the identity drops the rows' correlation, the rest drop the mask
    if family == "slot" or candidate[-1] == "gaussian_slot":
        return softmax.CONSTANT_KEY_UNCONFIRMED
    if candidate[-1] == "identity":
        return softmax.QUERY_CORRELATION_UNCONFIRMED
    if family in ("rms", "kernel", "coherence"):
        return softmax.MASKED_ROWS_UNCONFIRMED
    raise KeyError(family)


def _fired(budget, comparisons, gates):
    """z - limit: the larger of the mutant's own check and `_nearer` of each comparison ``gates`` admits."""
    return max([budget, *(c.z - Z for c, gate in zip(comparisons, gates, strict=True) if gate)])


@functools.cache
def _calibration(family, candidate):
    """On `CALIBRATION_SEEDS`: (class, the comparisons' gates, the null's z - limit under them, the contradicting
    comparison's index). A comparison's `_nearer` counts where the execution is within half the gap of the shipped
    prediction (`Comparison.shipped_ratio` > 1); it contradicts the rule where the execution is within half the gap of
    the mutant's and its reversed z - limit reaches `LINE`. Class: "equal" (no comparison: the mutant is the shipped
    prediction), "resolved" (z - limit >= `LINE`), "contradicted", else "unresolved"."""
    budget, comparisons = NULLS[family][0](*candidate, CALIBRATION_SEEDS)
    gates = [c is not None and c.shipped_ratio > 1 for c in comparisons]
    fired = _fired(budget, comparisons, gates)
    contradicting = [i for i, c in enumerate(comparisons) if c is not None and c.mutant_ratio > 1 and -c.z - Z >= LINE]
    if fired >= LINE:
        return "resolved", gates, fired, None
    if all(c is None for c in comparisons):
        return "equal", gates, fired, None
    return ("contradicted", gates, fired, contradicting[0]) if contradicting else ("unresolved", gates, fired, None)


def _null_cases(family):
    return pytest.mark.parametrize("candidate", [pytest.param(c, id="-".join(c)) for c in NULLS[family][1]])


def _assert_null(family, candidate):
    """Calibration decides a null's class (`_calibration`), which must be the declared one. Resolved: it fails a check
    on the test block. Contradicted: the contradicting `_nearer` matches its pin within Z sqrt(2) sd. Unresolved: the
    test block's z - limit is not above calibration's by Z sqrt(2). Equal: no comparison on either block. All but
    resolved: the rule it mutates states it is unconfirmed where it fires (`_rule_statement`)."""
    kind, gates, calibration, contradicting = _calibration(family, candidate)
    key = (family, candidate)
    declared = ("equal" if key in EQUAL else "unresolved" if key in UNRESOLVED else
                "contradicted" if key in CONTRADICTED else "resolved")
    assert kind == declared, (kind, calibration)
    budget, comparisons = NULLS[family][0](*candidate, TEST_SEEDS)
    test = _fired(budget, comparisons, gates)
    if kind == "resolved":
        assert test > 0, test
    elif kind == "equal":
        assert all(c is None for c in comparisons) and test < 0, test
    elif kind == "unresolved":
        assert test - calibration <= Z * np.sqrt(2), (test, calibration)
    else:
        index, pin = CONTRADICTED[key]
        assert index == contradicting and abs(comparisons[index].value - pin) <= Z * np.sqrt(2) * comparisons[index].sd
    if kind != "resolved":
        assert _rule_statement(family, candidate) in _predict_case(candidate[0]).stated


@pytest.mark.slow
@_null_cases("kernel")
def test_a_prediction_ignoring_the_masks_structure_fails_the_executed_comparison(candidate):
    """The null: the case's executed kernels against the prediction with the mask's structure ignored (same extents), and
    against the identity covariance."""
    _assert_null("kernel", candidate)


@pytest.mark.slow
@_null_cases("rms")
def test_an_rms_ignoring_the_masks_structure_fails_the_executed_comparison(candidate):
    _assert_null("rms", candidate)


@pytest.mark.slow
@_null_cases("slot")
def test_a_slot_read_as_a_gaussian_key_fails_the_executed_rms(candidate):
    """The slot's gradient ("k" / "v") or a projection's, against the executed, with no score classes."""
    _assert_null("slot", candidate)


@pytest.mark.slow
@_null_cases("coherence")
def test_a_step_coherence_ignoring_the_masks_structure_fails_the_executed_comparison(candidate):
    """The coherence with the mask's structure ignored, and the formula's at identity covariances (uncorrelated
    positions)."""
    _assert_null("coherence", candidate)


@pytest.mark.slow
@_null_cases("centring")
def test_score_rows_without_their_key_centring_fail_the_executed_comparison(candidate):
    """The key-centring mutant: the score gradient's rows uncentred, A_t = diag P_t for diag P_t - P_t P_t^T
    (`softmax._SANDWICH`'s first term): the projection reading the score gradient fails a kernel or its RMS check."""
    _assert_null("centring", candidate)


@pytest.mark.slow
@_null_cases("scale")
def test_a_key_over_query_length_scale_error_fails_the_executed_rms(candidate):
    """The T-scaling mutants: every projection's predicted gradient RMS times (T_k / T_q)^power, its mean square times the
    square. The kernels are normalised (unit mean variance), so a scale error is invisible to them by construction; the
    RMS ratio sees it: a projection's RMS check fails."""
    _assert_null("scale", candidate)


def _checks(seeds):
    """On ``seeds``: every shipped kernel part's and RMS ratio's (pin key, statistic, sd, the budget's z - limit, open), and
    every coherence's z - limit."""
    kernels = [check for case in CASES for name in NAMES for field, data in LAWS
               for check in _kernel_checks(getattr(_delta(case, data, name), field), case, name, field, data, seeds).values()]
    rms = [((case, target), r, sd, _rms_budget(r, sd), _over(_rms_budget(r, sd)))
           for case, target in RMS_TARGETS for r, sd in [_rms(case, target, seeds)]]
    coherence = {(case, law): _coherence_excess(_law(case, data, name).coherence.shared, case, name, data, seeds)
                 for case in CASES for law, (name, data) in zip(COHERENCE_IDS, COHERENCE_LAWS)}
    return kernels, rms, coherence


def _report():
    """Every null's calibration class; per family the nulls powered only by `_nearer`, with their gates' ratios; the
    summed test-block failure rate (normal tails): a resolved null's Phi(-(z - limit) / sqrt 2), sf(Z) per unresolved
    band, 2 sf(Z) per contradicted pin."""
    classes, rate = {}, 0.0
    for family, (null, candidates) in NULLS.items():
        only = []
        for candidate in candidates:
            kind, gates, fired, contradicting = _calibration(family, candidate)
            budget, comparisons = null(*candidate, CALIBRATION_SEEDS)
            classes[(family, candidate)] = kind, contradicting, comparisons
            rate += {"resolved": norm.cdf(-fired / np.sqrt(2)), "unresolved": norm.sf(Z),
                     "contradicted": 2 * norm.sf(Z), "equal": 0.0}[kind]
            if kind == "resolved" and budget < LINE:
                only.append((candidate, [round(float(c.shipped_ratio), 2) for c, g in zip(comparisons, gates) if g]))
        print(family, "powered only by _nearer:", len(only), only)
    return classes, rate


if __name__ == "__main__":      # python -m tests.test_attention_mask_signals: every pin and null class, to paste
    kernels, rms, coherence = _checks(CALIBRATION_SEEDS)
    assert max(coherence.values()) <= -Z, coherence                 # no coherence over its budget (`_over`): no pins
    OPEN_KERNELS = {key: tuple(float(f"{v:.4g}") for v in value) if key[-1] == "zero" else float(f"{value:.4g}")
                    for key, value, _, _, is_open in kernels if is_open}
    OPEN_RMS = {key: float(f"{r:.4g}") for key, r, _, _, is_open in rms if is_open}
    classes, rate = _report()
    EQUAL, UNRESOLVED = ({key for key, (kind, _, _) in classes.items() if kind == k} for k in ("equal", "unresolved"))
    CONTRADICTED = {key: (i, float(f"{comparisons[i].value:.4g}"))
                    for key, (kind, i, comparisons) in classes.items() if kind == "contradicted"}
    print(f"{OPEN_RMS = }\n{OPEN_KERNELS = }\n{EQUAL = }\n{UNRESOLVED = }\n{CONTRADICTED = }\nnull failures {rate:.2g}")
