"""`solve.least_swept`'s sweep phase against the Lean model `sweepPhase` (formal/TensorEngine/Proofs/Fixpoint/Defs.lean,
theorem `sweep_phase_terminates`): on arbitrary, non-monotone maps over a small finite state space the phase ends
within `SOLVE_AFTER * (unreached leaves + 1)` sweeps and hands the solve the state it stops at. The Lean side is the
`sweepphasecheck` executable running `sweepPhase` itself, compared state by state with the shipped loop."""
import itertools
import random

import pytest

from tensor_engine import solve
from tests.lean_runner import build_exe, requires_lean, run_exe
from tests.sweep_context import SweepContext

LEAVES = ("a", "b", "c")
STATES = [dict(zip(LEAVES, values)) for values in itertools.product((None, 0, 1), repeat=len(LEAVES))]


def _key(state):
    return tuple(state[leaf] for leaf in LEAVES)


def _support(state):
    return frozenset(leaf for leaf, value in state.items() if value is not None)


def _run(monkeypatch, step, start):
    """(`least_swept`'s answer, the states it swept, the state it passed the solve or None)."""
    swept, solved = [], []

    def sweep(state, checking):
        assert checking
        swept.append(state)
        return SweepContext(issues=[], certified_map=True), step(state)

    def stub(sweep_, state):
        solved.append(state)
        return solve.Unsolved("stub")

    monkeypatch.setattr(solve, "_solved", stub)
    answer = solve.least_swept(sweep, dict(start))
    return answer, swept, (solved[0] if solved else None)


def _compare(monkeypatch, step, start):
    """The phase's bound and outcome on one map; the state handed to the solve, or None where it settled."""
    (results, state, why), swept, handed = _run(monkeypatch, step, start)
    assert len(swept) <= solve.SOLVE_AFTER * (len(LEAVES) - len(_support(start)) + 1)
    if handed is None:
        assert why is None and step(state) == state
    else:
        assert handed == state and why.why.endswith(f"last iterate: {state}")
    return handed


def _tables(seeds):
    """Random transition tables (no monotonicity), some with a reachable fixed point, with their start states."""
    for seed in seeds:
        rng = random.Random(seed)
        table = {_key(s): rng.choice(STATES) for s in STATES}
        if seed % 4 == 0:
            table[_key(rng.choice(STATES))] = fixed = rng.choice(STATES)
            table[_key(fixed)] = fixed
        yield table, rng.sample(STATES, 6)


@pytest.mark.parametrize("seed", range(40))
def test_the_sweep_phase_stays_within_its_bound_on_random_maps(monkeypatch, seed):
    """The sweeps run within the proved bound and the state at the solve and the settled case are the phase's."""
    for table, starts in _tables([seed]):
        for start in starts:
            _compare(monkeypatch, lambda s: dict(table[_key(s)]), start)


def test_random_maps_reach_both_outcomes(monkeypatch):
    """The comparisons are not vacuous: over the seeds some phases settle and some go to the solve."""
    outcomes = set()
    for table, _ in _tables(range(40)):
        for start in STATES:
            outcomes.add(_compare(monkeypatch, lambda s: dict(table[_key(s)]), start) is None)
    assert outcomes == {True, False}


@requires_lean
def test_the_sweep_phase_equals_the_lean_model_state_by_state(monkeypatch):
    """`sweepPhase` run by `sweepphasecheck` on the same maps and starts: for each count limit, the states swept in
    order (hence the count after every sweep) and how the phase ended (settled, or the limit's counted sweeps) are
    the shipped loop's."""
    limits = range(1, solve.SOLVE_AFTER + 1)
    cases, queries = [], []
    for table, starts in _tables(range(40)):
        for start in starts:
            cases.append((table, start))
            rows = [f"{STATES.index(table[_key(s)])} {len(_support(s))} "
                    + " ".join(str(LEAVES.index(leaf)) for leaf in LEAVES if s[leaf] is not None) for s in STATES]
            queries.append(f"{len(LEAVES)} {len(STATES)} {STATES.index(start)} {len(limits)} " + " ".join(rows))
    answers = run_exe(build_exe("sweepphasecheck"), queries)
    assert len(answers) == len(cases)
    outcomes = set()
    for (table, start), answer in zip(cases, answers):
        phases = answer.split(" | ")
        assert len(phases) == len(limits), answer
        for limit, lean in zip(limits, phases):
            monkeypatch.setattr(solve, "SOLVE_AFTER", limit)
            (_, state, _), swept, handed = _run(monkeypatch, lambda s: dict(table[_key(s)]), start)
            how = "settled" if handed is None else "counted"
            expected = [how, str(STATES.index(state)), *(str(STATES.index(s)) for s in swept)]
            assert lean.split() == expected, (limit, lean)
            outcomes.add(how)
    assert outcomes == {"settled", "counted"}


def test_a_leaf_that_appears_and_disappears_forever_reaches_the_solve(monkeypatch):
    """b is alive every other sweep: the first sweep reaches it (a new leaf, not counted), after that none, so the
    solve gets it after `SOLVE_AFTER` + 1 sweeps."""
    def oscillating(state):
        return {"a": 1, "b": None if state["b"] is not None else 1, "c": None}

    handed = _compare(monkeypatch, oscillating, {"a": 1, "b": None, "c": None})
    assert handed is not None
