"""`solve.least_swept`'s sweep phase against the Lean model `sweepPhase` (formal/TensorEngine/Proofs/Fixpoint/Defs.lean,
theorem `sweep_phase_terminates`): on arbitrary, non-monotone maps over a small finite state space the phase ends
within `SOLVE_AFTER * (unreached leaves + 1)` sweeps (the proved bound's last `+ 1` is the loop iteration that
does not sweep), hands the solve exactly the state the model stops at, and reads the same states in the same
order. The Lean model is tied to the Python loop by these comparisons and by reading, not by a differential exe."""
import itertools
import random

import pytest

from tensor_engine import solve
from tests.sweep_context import SweepContext

LEAVES = ("a", "b", "c")
STATES = [dict(zip(LEAVES, values)) for values in itertools.product((None, 0, 1), repeat=len(LEAVES))]


def _key(state):
    return tuple(state[leaf] for leaf in LEAVES)


def _support(state):
    return frozenset(leaf for leaf, value in state.items() if value is not None)


def lean_sweep_phase(step, k, state):
    """Python transcription of Lean `sweepPhase` (fuel `k * (leaves + 1) + 1`), as (result or None, the states
    swept, in order)."""
    fuel, count, seen, swept = k * (len(LEAVES) + 1) + 1, 0, _support(state), []
    while fuel:
        fuel -= 1
        if k <= count:
            return (state, False), swept
        swept.append(state)
        following = step(state)
        if following == state:
            return (state, True), swept
        new = _support(following) - seen
        count, seen, state = (0 if new else count + 1), seen | new, following
    return None, swept


def _run(monkeypatch, step, start):
    """(`least_swept`'s answer, the states it swept, the state it passed the solve or None)."""
    swept, solved = [], []

    def sweep(state, checking):
        assert checking
        swept.append(state)
        return SweepContext(unsettled=[], issues=[], certified_map=True), step(state)

    def stub(sweep_, state):
        solved.append(state)
        return solve.Unsolved("stub")

    monkeypatch.setattr(solve, "_solved", stub)
    answer = solve.least_swept(sweep, dict(start))
    return answer, swept, (solved[0] if solved else None)


def _compare(monkeypatch, step, start):
    k = solve.SOLVE_AFTER
    (results, state, why), swept, handed = _run(monkeypatch, step, start)
    model, model_swept = lean_sweep_phase(step, k, start)
    assert model is not None, "the proved fuel is never exhausted"
    assert swept == model_swept
    assert len(swept) <= k * (len(LEAVES) - len(_support(start)) + 1)
    if model[1]:
        assert handed is None and why is None and step(state) == state == model[0]
    else:
        assert handed == state == model[0] and why.why.endswith(f"last iterate: {state}")
    return handed


@pytest.mark.parametrize("seed", range(40))
def test_the_sweep_phase_matches_the_lean_model_on_random_maps(monkeypatch, seed):
    """Random transition tables (no monotonicity): the sweeps run, the state at the solve and the settled case equal
    the model's, within its bound."""
    rng = random.Random(seed)
    table = {_key(s): rng.choice(STATES) for s in STATES}
    if seed % 4 == 0:   # some tables with a fixed point reachable
        table[_key(rng.choice(STATES))] = fixed = rng.choice(STATES)
        table[_key(fixed)] = fixed
    for start in rng.sample(STATES, 6):
        _compare(monkeypatch, lambda s: dict(table[_key(s)]), start)


def test_random_maps_reach_both_outcomes(monkeypatch):
    """The comparison is not vacuous: over the seeds some phases settle and some go to the solve."""
    outcomes = set()
    for seed in range(40):
        rng = random.Random(seed)
        table = {_key(s): rng.choice(STATES) for s in STATES}
        for start in STATES:
            outcomes.add(_compare(monkeypatch, lambda s: dict(table[_key(s)]), start) is None)
    assert outcomes == {True, False}


def test_a_leaf_that_appears_and_disappears_forever_reaches_the_solve(monkeypatch):
    """b is alive every other sweep: the first sweep reaches it (a new leaf, not counted), after that none, so the
    solve gets it after `SOLVE_AFTER` + 1 sweeps."""
    def oscillating(state):
        return {"a": 1, "b": None if state["b"] is not None else 1, "c": None}

    handed = _compare(monkeypatch, oscillating, {"a": 1, "b": None, "c": None})
    assert handed is not None
