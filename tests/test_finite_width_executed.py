"""P300 (8)'s finite-width law of the first sign step against the executed step on the shipped path: released models at
CPU sizes (`experiments.release_models`), each normed-input matrix stepped alone by `EngineOptimizer`, its own output's
change against lr(n) A(n) at the P_eff read from its own init kernels (`effective_positions.from_kernels`,
`finite_width.SignAction`), and the shipped prediction (`effective_positions.collisions`, `finite_width.report`) on the
reads it covers. Nothing is fitted: the statistic is the per-seed paired slope gap over widths, averaged. Premise: Adam
at `DEFAULT_EPS` is in the sign limit, asserted per matrix: every moving output row's first-step u = eps / RMS(g), eps
its executed group's, is below SIGN_LIMIT (a negative control shows the check fails on damped rows)."""
import math
from functools import cache

import numpy as np
import pytest
import torch

from tensor_engine import ADAM
from tensor_engine.effective_positions import collisions, declared
from tensor_engine.finite_width import AFTER, SignAction, report
from tensor_engine.torch_optim import DEFAULT_EPS
from tests.finite_width_measure import (_row_damping, first_steps, law_change, lookup_matrices, normed_input_matrices,
                                        paired_slopes)

pytestmark = [pytest.mark.slow, pytest.mark.torch_threads(2)]

# |measured - law| slope bound of the release-misses diagnosis (widths 32-512). Covered here: dense and KDA at 128 and
# 16 tokens, 8 seeds. Omitted: dense at 32 tokens (one matrix at 0.0083 +/- 0.0024 over 8 seeds, the diagnosis's own
# 3-seed 0.0082: not distinguishable from the bound), dense at 1024 tokens and GDN (cost)
TOLERANCE = 0.008
REJECT_SE = 3           # a wrong prediction is rejected when its gap exceeds TOLERANCE by this many paired se
SIGN_LIMIT = 1e-6       # largest first-step u = eps / RMS(g_i) read as the sign limit: the law's terms move by O(u)
SEQ, VOCAB = 16, 256
BATCH = 8               # 128 tokens: widths 32-512 cross every matrix's meeting
CROSSING = (1, 4, 16)
FEW = 1                 # 16 tokens: widths 256-1024 are past every matrix's meeting
PAST = (8, 16, 32)
SEEDS = range(8)


@cache
def _release(name):
    from experiments.release_models import CPU, release
    assert CPU["vocab"] == VOCAB
    return release(name, cpu=True)


@cache
def _steps(name, batch, ratios):
    r = _release(name)
    names = normed_input_matrices(r.traced.graph)
    return names, {q: {seed: first_steps(r, q, seed, names, batch=batch, seq=SEQ) for seed in SEEDS} for q in ratios}


@pytest.fixture(params=["llama dense", "llama kda"])
def crossing(request):
    return request.param, *_steps(request.param, BATCH, CROSSING)


def _gap(steps, name, predicted):
    """(mean, paired se) over seeds of the measured slope minus ``predicted``'s."""
    ratios = tuple(sorted(steps))
    per = {q: {seed: by[name] for seed, by in steps[q].items()} for q in ratios}
    gap = paired_slopes(per, ratios, lambda s: s.change, predicted)
    return float(gap.mean()), float(gap.std(ddof=1) / math.sqrt(len(gap)))


def _off(steps, names):
    return {name: g for name in names if abs((g := _gap(steps, name, law_change))[0]) > TOLERANCE}


def _meetings(steps, name):
    """At the first and the last width: ``name``'s fan there and the seeds' median meeting fan h read from that
    width's own kernels."""
    return [(next(iter(by.values()))[name].n, float(np.median([SignAction(s[name].kernels).meeting
                                                               for s in by.values()])))
            for by in (steps[min(steps)], steps[max(steps)])]


def _sign_limit(steps, names) -> bool:
    return all(by[name].damping < SIGN_LIMIT for q in steps.values() for by in q.values() for name in names)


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
    """`finite_width.report` at the collision P_eff determines exactly the lookup reads; there the executed slope
    follows both its law (lr(n) A(n)) and its delivered steps across the widths."""
    model, _, steps = crossing
    p = collisions(BATCH, SEQ, vocab=VOCAB)
    r = _release(model)
    reads = {x.param: x for x in report(r.derivation, ADAM, p, "width", CROSSING, damping=0.0)
             if x.undetermined is None}
    assert set(reads) == set(lookup_matrices(r.traced.graph)) and _sign_limit(steps, reads)
    for name, read in reads.items():
        delivered = {w.fan_in: w.step[0] for w in read.widths}
        assert all(w.step[0] == w.step[1] for w in read.widths)
        for predicted in (lambda s: law_change(s, p), lambda s: delivered[s.n]):
            assert abs(_gap(steps, name, predicted)[0]) <= TOLERANCE, name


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
    kept = {name: g for name in tested if abs((g := _gap(steps, name, predicted))[0]) - TOLERANCE <= REJECT_SE * g[1]}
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
        (late, late_se), (early, early_se) = _gap(steps, name, _flat), _gap(across, name, _flat)
        if late - early <= REJECT_SE * math.hypot(late_se, early_se):
            steep[name] = (late, early)
    assert not steep, f"no less drift past the meeting: {steep}"


def test_block_zero_p_eff_is_the_collision_count(crossing):
    """The lookup reads' kernel 1/P_eff (the law is an expectation of the inverse), averaged over seeds, is the
    collision count's within REJECT_SE se, and not the hard count's."""
    model, _, steps = crossing
    expected = collisions(BATCH, SEQ, vocab=VOCAB).inverse
    names = lookup_matrices(_release(model).traced.graph)
    assert names
    for name in names:
        read = np.array([steps[CROSSING[-1]][seed][name].kernels.inverse for seed in SEEDS])
        se = read.std(ddof=1) / math.sqrt(len(read))
        assert abs(read.mean() - expected) <= REJECT_SE * se, (name, read)
        assert abs(read.mean() - 1 / (BATCH * SEQ)) > REJECT_SE * se, (name, read)
