"""P300 (8)'s finite-width law of the first sign step against the executed step on the shipped path: released models at
CPU sizes (`experiments.release_models`), each normed-input matrix stepped alone by `EngineOptimizer`, its own output's
change against lr(n) A(n) at the P_eff read from its own init kernels (`effective_positions.from_kernels`,
`finite_width.SignAction`), and the shipped prediction (`finite_width.counted`, a width limit past the norm) on
the reads it covers. Premise: Adam at `DEFAULT_EPS` is in the sign limit, asserted per matrix: every moving output row's
first-step u = eps / RMS(g), eps its executed group's, is below SIGN_LIMIT (a negative control shows the check fails on
damped rows).

The statistic is the per-seed paired slope gap over widths, averaged over seeds. Its null (the law exact) is measured,
not assumed: per seed and width, NULLS `finite_width_measure.null_step` draws give the same group's executed step on
inputs drawn to the law's premises at that step's own kernels (Gaussian coordinates with its Gram, its cotangents), so
the null's gap is the law's own finite-sample offset and spread at the operating point. A prediction's gap is the
executed one less the null draws' mean, per seed; its se is the null's pooled per-seed spread (S (NULLS - 1) df) for
S seeds, inflated by 1 + 1/NULLS for the subtracted null mean. The band is Student's t at family-wise two-sided
coverage LEVEL (`slope_null`), Bonferroni over the checks of a family; every null draw in the executed role passes it
(the band is not too narrow there), and wrong predictions clear it by REJECT_SE se (it is not too wide). Nothing is
fitted; the stated choices are LEVEL, NULLS, REJECT_SE and SEEDS. Assumed, not shown: the executed gap's spread over
seeds is the null's (the null conditions on each executed step's kernels)."""
import math
from dataclasses import replace
from functools import cache

import numpy as np
import pytest
import torch
from scipy import stats

from tensor_engine import ADAM
from tensor_engine.assumptions import DataLaw
from tensor_engine.graph import ONE_HOT
from tensor_engine.effective_positions import WHITE_COTANGENTS, collisions, declared
from tensor_engine.finite_width import AFTER, SignAction, counted
from tensor_engine.torch_optim import DEFAULT_EPS
from tests.finite_width_measure import (_row_damping, first_steps, law_change, lookup_matrices, normed_input_matrices,
                                        paired_slopes)
from tests import bands
from tests.slope_null import LEVEL, Mean

pytestmark = [pytest.mark.slow, pytest.mark.torch_threads(2)]

# Covered: dense and KDA at 128 tokens, dense at 32 and 16. Omitted: dense at 1024 tokens and GDN (cost)
NULLS = 5               # null draws per seed and width
REJECT_SE = 3           # a wrong prediction is rejected when its gap exceeds the band by this many se
SIGN_LIMIT = 1e-6       # largest first-step u = eps / RMS(g_i) read as the sign limit: the law's terms move by O(u)
SEQ, VOCAB = 16, 256
BATCH = 8               # 128 tokens: widths 32-512 cross every matrix's meeting
CROSSING = (1, 4, 16)
SOME = 2                # 32 tokens: widths 32-512 start at the meeting and end past it
FEW = 1                 # 16 tokens: widths 256-1024 are past every matrix's meeting
PAST = (8, 16, 32)
SEEDS = range(12)       # power: at 8 a wrong prediction (KDA b_proj, no 1/n) fell inside band + REJECT_SE se
READS = range(64)       # kernel-read seeds: their 1/P_eff is skewed (~1 at 12 seeds), the bootstrap's minimum
HELD = range(1000, 1064)    # the reads past token mixing: seeds none of their probes saw


@cache
def _release(name):
    from experiments.release_models import CPU, release
    assert CPU["vocab"] == VOCAB
    return release(name, cpu=True)


@cache
def _steps(name, batch, ratios):
    r = _release(name)
    names = normed_input_matrices(r.traced.graph)
    return names, {q: {seed: first_steps(r, q, seed, names, batch=batch, seq=SEQ, nulls=NULLS) for seed in SEEDS}
                   for q in ratios}


@pytest.fixture(params=["llama dense", "llama kda"])
def crossing(request):
    return request.param, *_steps(request.param, BATCH, CROSSING)


def _slopes(steps, name, measured, predicted) -> np.ndarray:
    ratios = tuple(sorted(steps))
    return paired_slopes({q: {seed: by[name] for seed, by in steps[q].items()} for q in ratios}, ratios, measured,
                         predicted)


def _gap(steps, name, predicted) -> Mean:
    """The executed paired slope gap to ``predicted`` less the null's (to the law at its own kernels), averaged over
    seeds, with the null's se (module docstring)."""
    draws = len(steps[min(steps)][min(SEEDS)][name].nulls)
    null = np.array([_slopes({q: {seed: {name: by[name].nulls[k]} for seed, by in at.items()}
                              for q, at in steps.items()}, name, _measured, law_change)
                     for k in range(draws)])
    df = null.shape[1] * (draws - 1)
    se = math.sqrt(((null - null.mean(0)) ** 2).sum() / df * (1 + 1 / draws) / null.shape[1])
    gap = _slopes(steps, name, _measured, predicted)
    return Mean(float((gap - null.mean(0)).mean()), se, df)


def _band(gap: Mean, checks: int) -> float:
    """The two-sided t band at family-wise coverage LEVEL, Bonferroni over ``checks``."""
    return float(stats.t.ppf(1 - (1 - LEVEL) / (2 * checks), gap.df)) * gap.se


def _off(steps, names, predicted=law_change) -> dict:
    gaps = {name: _gap(steps, name, predicted) for name in names}
    return {name: g for name, g in gaps.items() if abs(g.value) > _band(g, len(names))}


def _rejected(gap: Mean, checks: int) -> bool:
    return abs(gap.value) > _band(gap, checks) + REJECT_SE * gap.se


def _as_null(steps, k):
    """``steps`` with null draw ``k`` in the executed role and the other draws as its null."""
    return {q: {seed: {name: replace(s.nulls[k], nulls=(*s.nulls[:k], *s.nulls[k + 1:])) for name, s in by.items()}
                for seed, by in at.items()} for q, at in steps.items()}


def _meetings(steps, name):
    """At the first and the last width: ``name``'s fan there and the seeds' median meeting fan h read from that
    width's own kernels."""
    return [(next(iter(by.values()))[name].n, float(np.median([SignAction(s[name].kernels).meeting
                                                               for s in by.values()])))
            for by in (steps[min(steps)], steps[max(steps)])]


def _sign_limit(steps, names) -> bool:
    return all(by[name].damping < SIGN_LIMIT for q in steps.values() for by in q.values() for name in names)


def _measured(step):
    return step.change


def _flat(step):
    return 1.0


def test_normed_input_class_leaves_out_the_head():
    graph = _release("llama dense").traced.graph
    heads = {t.name for t in graph.loss_inputs}
    readers = {op.param.name for op in graph.ops if op.kind == "linear" and op.param is not None
               and op.inputs[0].producer is not None and op.inputs[0].producer.kind == "norm"}
    assert readers - set(normed_input_matrices(graph)) == {op.param.name for op in graph.ops if op.output.name in heads}


def test_executed_slope_follows_the_law_across_the_meeting(crossing):
    _, names, steps = crossing
    assert _sign_limit(steps, names)
    assert all(n0 < h0 and h1 < n1 for (n0, h0), (n1, h1) in (_meetings(steps, name) for name in names))
    assert not _off(steps, names)


def test_every_null_draw_passes_the_band(crossing):
    """Calibration: each null draw in the executed role, the others its null, is within the band at every matrix."""
    _, names, steps = crossing
    assert not {k: off for k in range(NULLS) if (off := _off(_as_null(steps, k), names))}


def test_executed_slope_follows_the_law_at_32_tokens():
    """Widths 32-512 at 32 tokens: every matrix past its meeting at the last width."""
    names, steps = _steps("llama dense", SOME, CROSSING)
    assert _sign_limit(steps, names)
    assert all(h1 < n1 for _, (n1, h1) in (_meetings(steps, name) for name in names))
    assert not _off(steps, names)


def test_the_damping_is_the_weakest_rows_not_the_median_entrys():
    """`_row_damping` on a synthetic gradient (stored transposed, times 3): one weak row among strong ones has
    u = eps / RMS above SIGN_LIMIT where the median entry's is below it; a gradient that is no multiple of the rows is
    refused."""
    rng = np.random.default_rng(0)
    rows = rng.normal(size=(10, 64))
    rows[3] *= 1e-4
    eps = 1e-8
    grad = torch.from_numpy(3 * rows.T.copy())
    assert eps / float(grad.abs().median()) < SIGN_LIMIT
    u = _row_damping(eps, grad, rows)
    assert u == pytest.approx(eps / (3 * np.sqrt((rows[3] ** 2).mean())), rel=1e-12) and u > SIGN_LIMIT
    with pytest.raises(AssertionError, match="not a multiple"):
        _row_damping(eps, grad + 1.0, rows)


def test_the_sign_limit_check_fails_on_damped_rows():
    """Negative control: the same first steps at a base eps putting the most damped matrix's weakest moving row at
    u = 1 fail the sign-limit check; u is the executed group's eps over the row's RMS, linear in the base eps."""
    r = _release("llama dense")
    names = normed_input_matrices(r.traced.graph)
    sign = first_steps(r, 1, 0, names, batch=BATCH, seq=SEQ)
    eps = DEFAULT_EPS / max(s.damping for s in sign.values())
    damped = first_steps(r, 1, 0, names, batch=BATCH, seq=SEQ, eps=eps)
    assert max(s.damping for s in damped.values()) == pytest.approx(1, rel=1e-9)
    assert not _sign_limit({1: {0: damped}}, names)


def test_the_shipped_collision_prediction_follows_the_reads_it_covers(crossing):
    """Under declared white cotangents and data law (uniform tokens and targets) `finite_width.counted` derives the
    collision P_eff for exactly the lookup reads (an id law, `IdScope`), as the width limit past their RMSNorm
    (`EffectivePositions.limit`: no finite-width certificate); the executed slope follows its law (lr(n) A(n)) across
    the widths, a regression check of the limit at these widths, not a certificate."""
    model, _, steps = crossing
    r = _release(model)
    (ids,) = {t.name for t in r.traced.graph.tensors.values() if t.producer is None and t.encoding == ONE_HOT}
    uniform = (1 / VOCAB,) * VOCAB
    derived = counted(r.derivation, DataLaw(tokens=uniform, targets=uniform, tokens_of=ids), WHITE_COTANGENTS)
    reads = {op.param.name: derived[op.output.name] for op in r.traced.graph.ops
             if op.param is not None and op.output.name in derived and derived[op.output.name].scope is not None}
    assert all(law.limit for law in reads.values())
    assert set(reads) == set(lookup_matrices(r.traced.graph)) and _sign_limit(steps, reads)
    p = collisions(BATCH, SEQ, vocab=VOCAB)
    for name, law in reads.items():
        assert law.inverse == p.inverse and law.span is None
        gap = _gap(steps, name, lambda s: law_change(s, p))
        assert abs(gap.value) <= _band(gap, 2 * len(reads)), (name, gap)


@pytest.mark.parametrize("wrong", ["no 1/n correction", "coherent from the base", "P_eff = uses"])
def test_detector_rejects_wrong_predictions(crossing, wrong):
    model, names, steps = crossing
    uses = declared(BATCH * SEQ, "every use its own position: no token collisions or shared directions")
    predicted = {"no 1/n correction": lambda s: law_change(s, s.plug_in),
                 "coherent from the base": lambda s: s.lr * s.n,
                 "P_eff = uses": lambda s: law_change(s, uses)}[wrong]
    # P_eff = uses differs from the kernels' by collisions alone where the input is a function of the id
    tested = lookup_matrices(_release(model).traced.graph) if wrong == "P_eff = uses" else names
    assert tested
    kept = {name: g for name in tested if not _rejected(g := _gap(steps, name, predicted), len(tested))}
    assert not kept, f"{wrong} not rejected: {kept}"


def test_past_the_meeting_the_slope_follows_the_law_and_drifts_less_than_across_it():
    """Negative control: with 16 tokens every matrix is past its meeting from width 256. The executed slope there
    follows the law's small residual and is flatter than the same matrix's across the meeting at 128 tokens."""
    _, across = _steps("llama dense", BATCH, CROSSING)
    names, steps = _steps("llama dense", FEW, PAST)
    assert _sign_limit(steps, names)
    assert all(SignAction(by[name].kernels).side(by[name].n) == AFTER
               for by in steps[PAST[0]].values() for name in names)
    assert not _off(steps, names)
    steep = {}
    for name in names:
        drift = Mean.of(_slopes(steps, name, _measured, _flat)) - Mean.of(_slopes(across, name, _measured, _flat))
        if drift.value <= REJECT_SE * drift.se:
            steep[name] = drift
    assert not steep, f"no less drift past the meeting: {steep}"


@pytest.mark.parametrize("model", ["llama dense", "llama kda"])
def test_block_zero_p_eff_is_the_collision_count(model):
    """The lookup reads' kernel 1/P_eff (the law is an expectation of the inverse), averaged over READS seeds, is the
    collision count's (`finite_width.counted`'s conditional value, its cotangent law undeclared) within the
    bootstrap-t band of the mean (the reads are skewed), and the hard count's band excludes it."""
    release = _release(model)
    names = lookup_matrices(release.traced.graph)
    derived = counted(release.derivation)
    (expected,) = {derived[op.output.name].conditional.inverse for op in release.traced.graph.ops
                   if op.param is not None and op.param.name in names}
    assert names and expected == collisions(BATCH, SEQ, vocab=VOCAB).inverse
    steps = [first_steps(release, CROSSING[-1], seed, names, batch=BATCH, seq=SEQ) for seed in READS]
    ones = np.ones(len(READS))      # the bootstrap-t of mean(read) / 1: of the mean
    for name in names:
        read = np.array([by[name].kernels.inverse for by in steps])
        lo, hi = bands.ratio_bootstrap(read, ones, expected, len(names))
        assert lo <= read.mean() <= hi, (name, lo, hi, read.mean())
        lo, hi = bands.ratio_bootstrap(read, ones, 1 / (BATCH * SEQ), len(names))
        assert not lo <= read.mean() <= hi, (name, lo, hi, read.mean())


def test_reads_past_token_mixing_sit_in_their_conditional_interval_and_some_below_the_collision_count():
    """Dense Llama, held-out seeds: every normed-input read past attention gets `correlated`'s P_eff >= 1 from
    `finite_width.counted` (cotangents undeclared) as the width limit past its norm, the interval up to T conditional,
    and its kernel 1/P_eff (averaged
    over HELD seeds) is not below that interval's lower end 1/T (P_eff <= T, under isotropic cotangents) within the
    bootstrap-t band. Planted wrong counts: the hard count T (`routed`, uncorrelated uses) is rejected at every read,
    and the collision count at some (token mixing correlates the uses beyond repeated ids), so neither may stand in."""
    release = _release("llama dense")
    graph = release.traced.graph
    names = [name for name in normed_input_matrices(graph) if name not in lookup_matrices(graph)]
    derived = counted(release.derivation)
    reads = {op.param.name: derived[op.output.name] for op in graph.ops if op.param is not None and op.param.name in names}
    uses, collision = 1 / (BATCH * SEQ), collisions(BATCH, SEQ, vocab=VOCAB).inverse
    assert names and all(r.limit and r.bracket == (0.0, 1.0) and r.conditional.span == (uses, 1.0)
                         for r in reads.values())
    steps = [first_steps(release, CROSSING[1], seed, names, batch=BATCH, seq=SEQ) for seed in HELD]
    ones = np.ones(len(HELD))
    below = []
    for name in names:
        read = np.array([by[name].kernels.inverse for by in steps])
        lo, hi = bands.ratio_bootstrap(read, ones, uses, len(names))
        assert hi < read.mean(), (name, lo, hi, read.mean())      # above 1/T (in the interval), and T rejected
        lo, hi = bands.ratio_bootstrap(read, ones, collision, len(names))
        if hi < read.mean():
            below.append(name)
    assert below, "the collision count stands at every read past token mixing"
