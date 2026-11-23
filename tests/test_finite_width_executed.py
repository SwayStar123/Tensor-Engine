"""P300 (8)'s finite-width law of the first sign step against the executed step on the shipped path: released models at
CPU sizes (`experiments.release_models`), each normed-input matrix stepped alone by `EngineOptimizer`, its own output's
change against lr(n) A(n) at the P_eff read from its own init kernels (`effective_positions.from_kernels`,
`finite_width.SignAction`). Nothing is fitted: the statistic is the per-seed paired slope gap over widths, averaged."""
import math
from functools import cache

import numpy as np
import pytest

from tensor_engine.effective_positions import collisions, declared
from tensor_engine.finite_width import AFTER, SignAction
from tests.finite_width_measure import first_steps, law_change, lookup_matrices, normed_input_matrices, paired_slopes

pytestmark = [pytest.mark.slow, pytest.mark.torch_threads(2)]

TOLERANCE = 0.008       # |measured - law| slope bound of the release-misses diagnosis (32-512, 78 matrices)
REJECT_SE = 3           # a wrong prediction is rejected when its gap exceeds TOLERANCE by this many paired se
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
    """The seeds' median meeting fan h of ``name`` and its fan at the first and last width."""
    first, last = (next(iter(steps[q].values()))[name].n for q in (min(steps), max(steps)))
    return float(np.median([SignAction(by[name].kernels).meeting for by in steps[max(steps)].values()])), first, last


def test_normed_input_class_leaves_out_the_head():
    graph = _release("llama dense").traced.graph
    heads = {t.name for t in graph.loss_inputs}
    readers = {op.param.name for op in graph.ops if op.kind == "linear" and op.param is not None
               and op.inputs[0].producer is not None and op.inputs[0].producer.kind == "norm"}
    assert readers - set(normed_input_matrices(graph)) == {op.param.name for op in graph.ops if op.output.name in heads}


def test_executed_slope_follows_the_law_across_the_meeting(crossing):
    _, names, steps = crossing
    assert all(first < h < last for h, first, last in (_meetings(steps, name) for name in names))
    assert not _off(steps, names)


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


def test_drift_vanishes_past_the_meeting():
    """Negative control: with 16 tokens every matrix is past its meeting from width 256. The executed slope there
    follows the law's small residual and is shallower than the same matrix's across the meeting at 128 tokens."""
    _, across = _steps("llama dense", BATCH, CROSSING)
    names, steps = _steps("llama dense", FEW, PAST)
    assert all(SignAction(by[name].kernels).side(by[name].n) == AFTER
               for by in steps[PAST[0]].values() for name in names)
    assert not _off(steps, names)
    flat = lambda s: 1.0  # noqa: E731
    steep = {}
    for name in names:
        (late, late_se), (early, early_se) = _gap(steps, name, flat), _gap(across, name, flat)
        if late - early <= REJECT_SE * math.hypot(late_se, early_se):
            steep[name] = (late, early)
    assert not steep, f"no less drift past the meeting: {steep}"


def test_block_zero_p_eff_is_the_collision_count(crossing):
    model, _, steps = crossing
    expected = collisions(BATCH, SEQ, vocab=VOCAB).value
    names = lookup_matrices(_release(model).traced.graph)
    assert names
    for name in names:
        read = np.array([steps[CROSSING[-1]][seed][name].kernels.value for seed in SEEDS])
        assert read.min() <= expected <= read.max(), (name, read)
        assert not read.min() <= BATCH * SEQ <= read.max() and not read.min() <= 1 <= read.max(), (name, read)
