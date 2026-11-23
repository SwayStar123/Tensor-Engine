"""P300 (8)'s finite-width law of the first sign step against the executed step on the shipped path: released models at
CPU sizes (`experiments.release_models`), each normed-input matrix stepped alone by `EngineOptimizer`, its own output's
change against lr(n) A(n) at the P_eff read from its own init kernels (`finite_width_measure.sample_corrected`,
`finite_width.SignAction`), and the shipped prediction (`effective_positions.collisions`, `finite_width.report`) on the
reads it covers. Nothing is fitted: the statistic is the per-seed paired slope gap over widths, averaged. Premise: Adam
at `DEFAULT_EPS` is in the sign limit, asserted per matrix: every moving output row's first-step u = eps / RMS(g), eps
its executed group's, is below SIGN_LIMIT (a negative control shows the check fails on damped rows). Negative control
for drift: at one token the law and the executed step are flat, where the 128-token step is not.

Acceptance is a bound on the seeds' mean gap, |mean| <= TOLERANCE, with no standard-error allowance: it holds at each
run's seed count (8 at 128 and 1024 tokens, 16 at 32, 128 at one token), not as a test against the paired se. The last
two counts were raised from 8, whose means read 0.0083 +/- 0.0024 (one matrix, 32 tokens) and -0.0086 +/- 0.0043 (one
token). Rejection asks a wrong prediction's |mean gap| to exceed TOLERANCE by REJECT_SE paired se."""
import math
from dataclasses import replace
from functools import cache

import numpy as np
import pytest
import torch

from tensor_engine import ADAM
from tensor_engine.effective_positions import collisions, declared
from tensor_engine.finite_width import AFTER, SignAction, report
from tensor_engine.torch_optim import DEFAULT_EPS
from tests.finite_width_measure import (_row_damping, first_steps, law_change, lookup_matrices, normed_input_matrices,
                                        paired_slopes, still_matrices)

pytestmark = [pytest.mark.slow, pytest.mark.torch_threads(2)]

# the release-misses diagnosis' |measured - law| slope bound (widths 32-512; it ran 8 seeds at 128 tokens and 3 at 32
# and at 1024), asserted here on its five runs' shapes at this file's seed counts: dense, GDN and KDA at 128 tokens and
# dense at 1024 (8), dense at 32 (16); and on one token (flat, 128). The shipped collision prediction is read at the
# traced 128 tokens only: at 1024 the engine refuses it, as it must
TOLERANCE = 0.008
REJECT_SE = 3           # a wrong prediction is rejected when its gap exceeds TOLERANCE by this many paired se
SIGN_LIMIT = 1e-6       # largest first-step u = eps / RMS(g_i) read as the sign limit: the law's terms move by O(u)
SEQ, VOCAB = 16, 256
BATCH = 8               # 128 tokens, the release's traced count: widths 32-512 cross every matrix's meeting
MANY = 64               # 1024 tokens: as well
FEW = 2                 # 32 tokens: widths 32-512 end past every matrix's meeting
FEW_SEEDS = range(16)   # 8 seeds put one matrix at 0.0083 +/- 0.0024; 16 at most 0.0043 +/- 0.0027
CROSSING = (1, 4, 16)
SEEDS = range(8)
ONE = 1                 # one token: one sequence of one position, every matrix past its meeting from width 32
ONE_SEEDS = range(128)  # 8 seeds put a mean at -0.0086 +/- 0.0043 (law -0.003); 128 at most -0.0049 +/- 0.0014
ONE_EPS = DEFAULT_EPS * SIGN_LIMIT  # one token: a row gradient is cotangent x input; at DEFAULT_EPS the max u is 2e-4


@cache
def _release(name, seq=SEQ):
    """``name`` as released, retraced at sequence length ``seq`` (positions are the traced extent)."""
    from experiments.release_models import CPU, config, release
    assert CPU["vocab"] == VOCAB and CPU["seq"] == SEQ
    return release(replace(config(name), seq=seq))


@cache
def _steps(name, batch, ratios, seq=SEQ, seeds=SEEDS, eps=DEFAULT_EPS, left_out=()):
    r = _release(name, seq)
    names = [m for m in normed_input_matrices(r.traced.graph) if m not in left_out]
    return names, {q: {seed: first_steps(r, q, seed, names, batch=batch, seq=seq, eps=eps) for seed in seeds}
                   for q in ratios}


@pytest.fixture(params=[("llama dense", BATCH), ("llama gdn", BATCH), ("llama kda", BATCH), ("llama dense", MANY)],
                ids=lambda run: f"{run[0]}-{run[1] * SEQ}")
def crossing(request):
    return *request.param, *_steps(*request.param, CROSSING)


def _gap(steps, name, predicted, measured=lambda s: s.change):
    """(mean, paired se) over seeds of the ``measured`` slope (default: the executed change's) minus ``predicted``'s."""
    ratios = tuple(sorted(steps))
    per = {q: {seed: by[name] for seed, by in steps[q].items()} for q in ratios}
    gap = paired_slopes(per, ratios, measured, predicted)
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


def _softmax_only(graph) -> set[str]:
    """The normed-input matrices every path from whose output to a loss input passes a softmax."""
    consumers = {}
    for op in graph.ops:
        for t in op.inputs:
            consumers.setdefault(t.name, []).append(op)
    heads = {t.name for t in graph.loss_inputs}

    @cache
    def free(name):
        return name in heads or any(op.kind != "softmax" and free(op.output.name) for op in consumers.get(name, ()))
    outputs = {op.param.name: op.output.name for op in graph.ops if op.param is not None}
    return {name for name in normed_input_matrices(graph) if not free(outputs[name])}


def test_normed_input_class_leaves_out_the_head():
    graph = _release("llama dense").traced.graph
    heads = {t.name for t in graph.loss_inputs}
    readers = {op.param.name for op in graph.ops if op.kind == "linear" and op.param is not None
               and op.inputs[0].producer is not None and op.inputs[0].producer.kind == "norm"}
    assert readers - set(normed_input_matrices(graph)) == {op.param.name for op in graph.ops if op.output.name in heads}


def test_executed_slope_follows_the_law_across_the_meeting(crossing):
    *_, names, steps = crossing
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
    """`finite_width.report` at the collision P_eff determines exactly the lookup reads at the traced token count, and
    none at another (the release is traced at BATCH sequences); there the executed slope follows both its law
    (lr(n) A(n)) and its delivered steps at both ends of their span across the widths."""
    model, batch, _, steps = crossing
    p = collisions(batch, SEQ, vocab=VOCAB)
    r = _release(model)
    lookups = set(lookup_matrices(r.traced.graph))
    found = report(r.derivation, ADAM, p, "width", CROSSING, damping=0.0)
    if batch != BATCH:
        assert {x.param for x in found if f"not the T = {batch * SEQ}" in (x.undetermined or "")} == lookups
        assert all(x.undetermined is not None for x in found)
        return
    reads = {x.param: x for x in found if x.undetermined is None}
    assert set(reads) == lookups and _sign_limit(steps, reads)
    for name, read in reads.items():
        assert abs(_gap(steps, name, lambda s: law_change(s, p))[0]) <= TOLERANCE, name
        for end in (0, 1):
            delivered = {w.fan_in: w.step[end] for w in read.widths}
            assert abs(_gap(steps, name, lambda s: delivered[s.n])[0]) <= TOLERANCE, (name, end)


@pytest.mark.parametrize("wrong", ["no 1/n correction", "coherent from the base", "P_eff = uses"])
def test_detector_rejects_wrong_predictions(crossing, wrong):
    model, batch, names, steps = crossing
    uses = declared(batch * SEQ, "every use its own position: no token collisions or shared directions")
    predicted = {"no 1/n correction": lambda s: law_change(s, s.plug_in),
                 "coherent from the base": lambda s: s.lr * s.n,
                 "P_eff = uses": lambda s: law_change(s, uses)}[wrong]
    # P_eff = uses differs from the kernels' by collisions alone where the input is a function of the id
    tested = lookup_matrices(_release(model).traced.graph) if wrong == "P_eff = uses" else names
    assert tested
    kept = {name: g for name in tested if abs((g := _gap(steps, name, predicted))[0]) - TOLERANCE <= REJECT_SE * g[1]}
    assert not kept, f"{wrong} not rejected: {kept}"


def test_at_32_tokens_the_slope_follows_the_law_into_the_meeting():
    """Dense at 32 tokens: some matrices meet below width 32, every one by width 512; the slope follows the law."""
    names, steps = _steps("llama dense", FEW, CROSSING, seeds=FEW_SEEDS)
    assert _sign_limit(steps, names)
    assert all(h1 < n1 for _, (n1, h1) in (_meetings(steps, name) for name in names))
    assert not _off(steps, names)


def test_one_token_gives_no_drift():
    """Negative control: one token, the model retraced at sequence length 1 with the released rules, the crossing's
    widths. Every matrix is past its meeting at width 32 and the law's own slope is within TOLERANCE of flat; the
    executed slope is flat and follows the law within TOLERANCE, where the same flat prediction is rejected at 128
    tokens. Matrices reaching the loss only through a softmax (Q, K: the causal softmax over one key is constant) have
    exactly zero gradient and are left out by that structure. The base eps is ONE_EPS so the sign-limit premise
    holds."""
    r = _release("llama dense", ONE)
    assert r.rules == _release("llama dense").rules
    still = still_matrices(r, normed_input_matrices(r.traced.graph), batch=ONE, seq=ONE)
    assert still and set(still) == _softmax_only(r.traced.graph)
    names, steps = _steps("llama dense", ONE, CROSSING, ONE, ONE_SEEDS, ONE_EPS, tuple(still))
    across_names, across = _steps("llama dense", BATCH, CROSSING)
    assert _sign_limit(steps, names)
    assert all(SignAction(by[name].kernels).side(by[name].n) == AFTER
               for by in steps[CROSSING[0]].values() for name in names)
    law = {name: g for name in names if abs((g := _gap(steps, name, _flat, law_change))[0]) >= TOLERANCE}
    assert not law, f"the law predicts drift: {law}"
    drift = {name: g for name in names if abs((g := _gap(steps, name, _flat))[0]) > TOLERANCE}
    assert not drift, f"drift past the meeting: {drift}"
    assert not _off(steps, names)
    kept = {name: g for name in across_names
            if abs((g := _gap(across, name, _flat))[0]) - TOLERANCE <= REJECT_SE * g[1]}
    assert not kept, f"flat not rejected across the meeting: {kept}"


def test_block_zero_p_eff_is_the_collision_count(crossing):
    """The lookup reads' kernel 1/P_eff (the law is an expectation of the inverse), averaged over seeds, is the
    collision count's within REJECT_SE se, and not the hard count's."""
    model, batch, _, steps = crossing
    expected = collisions(batch, SEQ, vocab=VOCAB).inverse
    names = lookup_matrices(_release(model).traced.graph)
    assert names
    for name in names:
        read = np.array([steps[CROSSING[-1]][seed][name].kernels.inverse for seed in SEEDS])
        se = read.std(ddof=1) / math.sqrt(len(read))
        assert abs(read.mean() - expected) <= REJECT_SE * se, (name, read)
        assert abs(read.mean() - 1 / (batch * SEQ)) > REJECT_SE * se, (name, read)
