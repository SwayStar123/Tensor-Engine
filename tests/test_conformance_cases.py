"""Each primitive's conformance case (`primitives.conformance_cases`, measured as in `tests/test_conformance.py`):
every run conforms, its deviations are seen and listed. A unit per case (`tests/conftest.py`): its tests share its
runs."""
import math
from contextlib import contextmanager
from dataclasses import replace

import numpy as np
import pytest
import torch

from tensor_engine import parameterize, primitives, validate
from tensor_engine.assumptions import FIRST_STEP_ALIGNMENT
from tensor_engine.calculus import ADAM, MUON
from tensor_engine.exponents import ONE
from tensor_engine.primitives import of
from tensor_engine.solve import derive_for
from tensor_engine.validate import UPPER_ONLY_EPS, gate, powered_seeds, stale
from tests import primchecked
from tests.cached import cache, copied
from tests.known_misses import listed
from tests.lean_runner import LAKE
from tests.rank_counts import damped_crossed, first_step_crossed, first_step_unverified
from tests.slope_null import expected_miss


def gate_rows(checks, allowance: float, missed: frozenset = frozenset(), refuted: frozenset = frozenset()) -> None:
    """`gate` at one level over every check, a hard failure on any row but ``missed``'s and ``refuted``'s ((quantity,
    name), listed in tests/known_misses.py); those rows each detected (failing, not only underpowered; ``refuted``'s
    by a refuted premise) are a strict expected failure (`expected_miss`); any of them conforming, or a ``refuted``
    one no longer refuted, fails (XPASS), any only underpowered or undetermined fails, so labelled."""
    level = validate.ERROR_RATE / max(validate.n_tests(checks), 1)
    missed |= refuted
    failed, underpowered, undetermined = {}, {}, {}
    for c in checks:
        failing, weak = gate([c], allowance, level)
        failed.setdefault((c.quantity, c.name), []).extend(failing)
        (undetermined if c.undetermined is not None else underpowered).setdefault((c.quantity, c.name), []).extend(weak)
    unresolved = {key: underpowered.get(key, []) + undetermined.get(key, []) for key in failed}
    assert {key: found + unresolved[key] for key, found in failed.items()
            if key not in missed and (found or unresolved[key])} == {}
    if missed:
        if stale_rows := sorted(refuted - {(c.quantity, c.name) for c in checks if c.refuted is not None}):
            pytest.fail(f"XPASS(strict): {stale_rows} not refuted: remove them from tests/known_misses.py")
        if conforming := sorted(key for key in missed if not failed.get(key) and not unresolved.get(key)):
            pytest.fail(f"XPASS(strict): {conforming} conform: remove them from tests/known_misses.py")
        assert not (weak := sorted(key for key in missed if not failed.get(key) and underpowered.get(key))), \
            f"underpowered, the diagnosed miss not detected: {weak}"
        assert not (open_rows := sorted(key for key in missed if not failed.get(key))), \
            f"undetermined, the diagnosed miss not detected: {open_rows}"
        expected_miss([m for key in sorted(missed) for m in failed[key]], "listed in tests/known_misses.py")


def _missed_rows(kind, axis, opt) -> tuple[frozenset, frozenset]:
    """The (quantity, name) rows of a case's run listed as known misses: numeric ones, and refuted ones."""
    run = (kind, axis, opt)
    return (frozenset((quantity, name) for *at, quantity, name in listed("primitive first step") if tuple(at) == run),
            frozenset(("own", name) for *at, name in listed("primitive refuted alignment") if tuple(at) == run))


def _optimizer(name):
    from tensor_engine.calculus import SGD
    from tensor_engine.geometry import HYPERP
    return {"adam": ADAM, "muon": MUON, "sgd": SGD, "hyperp": HYPERP}[name]


def _runs(case):
    return [(axis, opt) for axis in case.axes for opt in case.optimizers]


ATTNRES_QUERIES = ("read_attn0", "read_mlp0", "read_attn1", "read_mlp1")


# the damped rows `test_primitive_case`'s runs leave undetermined below their eps reading's depth range
# (`solve.EARLIEST_DEPTH`; checked from 8 blocks by `test_attnres_query_eps_holds_from_eight_blocks`), by run.
# Not in tests/known_misses.py: no check is beyond its band
SHALLOW = {run: {("damped", query) for query in ATTNRES_QUERIES}
           for run in (("depth_push", "depth", "adam"), ("depth_stack", "depth", "muon"))}


# the own rows of `test_primitive_case` its first steps leave undecided on `FIRST_STEP_ALIGNMENT` (too few seeds to
# place the overlaps' shift against the allowance), by run: a new one is a failure, a removed one a diff. Not in
# tests/known_misses.py: no check is beyond its band
UNDECIDED = {("grouped", "width", "adam"): {"W_block", "W_o", "unembed"}}


def retired(kind) -> bool:
    """A case retires once every claim its kind declares is Lean-credited and its op is primcheck-checked (CLAUDE.md,
    `tests.primchecked`): in a run that has Lean, where that check runs."""
    from tensor_engine import claims
    from tensor_engine.verification import credited
    declared = primitives.PRIMITIVES[kind].claims
    return (LAKE is not None and bool(primchecked.checked(type(primitives.PRIMITIVES[kind]).run)) and bool(declared)
            and all(credited(getattr(claims, c).name) for c in declared))


def _case_ids():
    return [(kind, axis, opt) for kind, case in sorted(_cases().items()) for axis, opt in _runs(case)]


@cache
def _cases():
    """The unretired cases once, so that cases built from a lambda keep one builder (the key of `_case_derivation`); a
    derived offset's derivation of a case's graph as built is shared on disk (`tests.derive_cache`)."""
    from tensor_engine.primitives import conformance_cases
    return {kind: case for kind, case in conformance_cases().items() if not retired(kind)}


def _counts(case):
    """A case's measurement counts, hashable: its base sizes and depths, batch and positions."""
    k = dict(case.kwargs)
    return (tuple(k["base"].items()), tuple((k.get("base_depth") or {}).items()), k.get("batch", validate.BATCH),
            k.get("seq", validate.SEQ))


def _at_measurement(build, counts):
    """A case's graph at its measurement's ``counts`` (`validate.at_measurement`)."""
    base, depth, batch, seq = counts
    return validate.at_measurement(build(), dict(base), dict(depth), batch=batch, seq=seq)


@copied
def _case_derivation(build, opt, counts, arguments, options):
    """`derive_for` of a case's graph at its measurement's counts, rebuilt so that one entry serves every axis and
    every primitive sharing the builder and the counts."""
    return derive_for(_at_measurement(build, counts), _optimizer(opt), *arguments, **dict(options))


@contextmanager
def _deriving(derive, module=validate):
    """``module``'s `derive_for` routed through ``derive``; yields the list of the derivations it returns."""
    derived = []

    def record(*args, **kwargs):
        derived.append(derive(*args, **kwargs))
        return derived[-1]

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(module, "derive_for", record)
        yield derived


def _shared_derivation(case, opt):
    """A `derive_for` for a case's graph under ``opt``, answered from `_case_derivation`."""
    def shared(graph, optimizer, *arguments, **options):
        assert optimizer is _optimizer(opt)
        assert _structure(graph) == _structure(_at_measurement(case.graph, _counts(case))), \
            "the cache key does not stand for the graph run built"
        return _case_derivation(case.graph, opt, _counts(case), arguments, tuple(sorted(options.items())))
    return shared


@cache
def _case_run(kind, axis, opt):
    """One run of a case (`ConformanceCase.measure`): its checks and its derivation, shared across the case's runs."""
    case = _cases()[kind]
    graph = case.graph()
    assert kind in {op.kind for op in graph.ops}, f"{kind}'s conformance graph does not use it"
    case.deviations()       # built before the patch below, so that their derivations are shared on disk
    with _deriving(_shared_derivation(case, opt)) as derived:
        # Measure the graph just checked; keep the original builder for the independent cache-key check.
        run = replace(case, graph=lambda: graph)
        checks = tuple(run.measure(axis, _optimizer(opt)))
    (derivation,) = derived
    return checks, derivation


def _case_checks(kind, axis, opt):
    return _case_run(kind, axis, opt)[0]


@pytest.mark.parametrize("kind,axis,opt", _case_ids(), ids=lambda v: str(v))
def test_primitive_case(kind, axis, opt):
    """The run conforms: no check fails or is underpowered. The only rows without an exponent are the first
    displacements and own changes whose first step crosses a crossover inside the ratios (`first_step_crossed`), the
    first-step rows resting on a count no one step shows (`first_step_unverified`), the own rows whose first steps do
    not decide `FIRST_STEP_ALIGNMENT` (`validate.aligned_rows`; pinned in `UNDECIDED`; a refuted one is gated and
    fails unless listed in tests/known_misses.py), and
    the damped rows the engine reports undetermined (an eps sized on a gradient it only bounds above, naming the
    unattained claims, across an eps crossover, its premise, or on an earliest layer's reading measured below its depth
    range: exactly those of `SHALLOW`)."""
    checks, d = _case_run(kind, axis, opt)
    case = _cases()[kind]
    crossed = first_step_crossed(d, _optimizer(opt), axis, dict(case.kwargs).get("ratios", validate.DEFAULT_RATIOS))
    labels = {c.name: _alignment_label(c) for c in checks if c.quantity == "own" and FIRST_STEP_ALIGNMENT in c.stated}
    unaligned = {("own", name) for name, label in labels.items() if label == "undecided"}
    assert {name for name, label in labels.items() if label == "undecided"} == UNDECIDED.get((kind, axis, opt), set())
    unverified = first_step_unverified(d, _optimizer(opt), case.graph())
    damped = [c for c in checks if c.quantity == "damped" and c.undetermined is not None]
    shallow = {(c.quantity, c.name) for c in damped
               if c.undetermined.startswith("outside the asymptotic claim's depth range")}
    assert shallow == SHALLOW.get((kind, axis, opt), set())
    assert all("rests on the unattained `" in c.undetermined or " under [" in c.undetermined
               or (c.quantity, c.name) in shallow for c in damped)
    assert {(c.quantity, c.name) for c in checks if c.undetermined is not None and c.refuted is None} == \
        crossed | unverified | unaligned | {(c.quantity, c.name) for c in damped}
    gate_rows([c for c in checks if c.undetermined is None or c.refuted is not None], case.allowance,
              *_missed_rows(kind, axis, opt))


def _blocks(d, name):
    """(members, contracted) of class ``name``'s one use where its input ends in its members then its contracted dims
    (members the input does not carry read the same rows), else None."""
    uses = validate.param_uses(d.graph, name)
    if len(uses) != 1:
        return None
    (op,) = uses
    roles = list(zip(op.param.shape, of(op).param_roles(op)))
    contracted = tuple(dim for dim, role in roles if role == "in")
    members = tuple(dim for dim, role in roles if role == "diag" and dim in op.inputs[0].dims)
    dims = op.inputs[0].dims
    return (members, contracted) if dims[len(dims) - len(members) - len(contracted):] == members + contracted else None


def _executed_overlaps(d, case, axis, opt, names) -> dict:
    """Per class of ``names`` (`_blocks`), nu per ratio and seed from its use's input on each executed first step: per
    member block, the explicit overlap matrix less its mean over the own terms, the largest over the blocks; the graph
    built and fed as `validate.measure` builds it."""
    kwargs = dict(case.kwargs)
    graph, rules = d.graph, parameterize(d, _optimizer(opt))
    found = {name: [] for name in names}
    for ratio in kwargs.get("ratios", validate.DEFAULT_RATIOS):
        shape = validate.Shape(kwargs["base"], validate._ratios(axis, ratio), kwargs.get("base_depth", {}))
        batch, seq = kwargs.get("batch", validate.BATCH), kwargs.get("seq", validate.SEQ)
        T = validate._positions(seq, kwargs.get("positions", ONE), shape.ratios)
        by_seed = {name: [] for name in names}
        for seed in range(kwargs.get("seeds", 3)):
            torch.manual_seed(seed)
            model = validate.GraphModel(graph, d, rules, shape)
            inputs = validate._inputs(graph, shape, batch, T)
            with torch.no_grad():
                _, rec = model(None, record=True, inputs=inputs)
            for name in names:
                members, contracted = _blocks(d, name)
                x = validate.param_uses(graph, name)[0].inputs[0]
                values = [inputs[x.name]] if x.producer is None else rec[x.name]
                block = len(members) + len(contracted)
                rows = torch.cat([v.reshape(-1, math.prod(v.shape[v.dim() - block:v.dim() - len(contracted)]),
                                            math.prod(v.shape[v.dim() - len(contracted):])).double() for v in values])
                nus = []
                for member in rows.unbind(1):
                    overlaps = member @ member.T
                    cross = overlaps[~torch.eye(len(member), dtype=torch.bool)]
                    nus.append(((cross - cross.mean()).pow(2).sum() / overlaps.diagonal().pow(2).sum()).item())
                by_seed[name].append(max(nus))
        for name in names:
            found[name].append(tuple(by_seed[name]))
    return found


def _alignment_label(check) -> str | None:
    """A stating own row's alignment verdict: held (determined), refuted or undecided; None: undetermined otherwise."""
    if check.undetermined is None:
        return "held"
    return next((v for v in ("refuted", "undecided") if f"`{FIRST_STEP_ALIGNMENT.name}`, {v}" in check.undetermined),
                None)


@pytest.mark.parametrize("kind,axis,opt,labels", [
    ("pool", "compression", "adam", {"W_out": "refuted"}),
    ("grouped", "width", "adam", {"W_block": "undecided"}),
    ("delta_rule", "width", "adam", {"W_q": "held"})])
def test_primitive_case_alignment_verdicts_are_the_executed_inputs(kind, axis, opt, labels):
    """The own rows' `FIRST_STEP_ALIGNMENT` verdicts (refuted, undecided, held) of a case's classes, members included,
    are those read from nu recomputed on the executed first steps' inputs (plain torch, per member block) at the gate's
    level and the case's allowance. Only nu is independent: the slope, margin and thresholds are the shared
    `_alignment_verdict`'s. ``labels`` pins the classes the cases exist for (pool's refuted readout, grouped's member
    matrix, a held class)."""
    checks, d = _case_run(kind, axis, opt)
    case = _cases()[kind]
    own = {c.name: c for c in checks if c.quantity == "own" and FIRST_STEP_ALIGNMENT in c.stated
           and _alignment_label(c) is not None}
    names = [name for name in own if _blocks(d, name) is not None]
    ratios = dict(case.kwargs).get("ratios", validate.DEFAULT_RATIOS)
    nus = _executed_overlaps(d, case, axis, opt, names)
    level = validate.ERROR_RATE / max(validate.n_tests(checks), 1)

    def verdict(name):
        margin, why = validate._alignment_verdict(nus[name], tuple(np.log(ratios)), level, case.allowance)
        return "undecided" if margin is None else "refuted" if why else "held"
    expected = {name: verdict(name) for name in names}
    assert {name: _alignment_label(own[name]) for name in names} == expected
    assert labels.items() <= expected.items()


@pytest.mark.parametrize("kind", [kind for kind, case in sorted(_cases().items())
                                  if case.known or case.derived is not tuple])
def test_primitive_case_deviations_are_seen(kind):
    """Each deviation of a case but those derived under premises is seen, beyond the allowance on its side, in some run
    of the case (`stale`)."""
    case = _cases()[kind]
    assert stale([_case_checks(kind, axis, opt) for axis, opt in _runs(case)], case.deviations(), case.allowance) == []


def _other_runs(case_has) -> list:
    """(kind, optimizer) of every case ``case_has`` holds, each optimizer it runs but Adam, whose init its derived
    offsets render (`depth_read.final_gain_mean`, `depth_read.state_direction_bends`)."""
    return [(kind, opt) for kind, case in sorted(_cases().items()) if case.derived is not tuple and case_has(case)
            for opt in case.optimizers if opt != "adam"]


def _flat(inputs: dict) -> dict:
    """`depth_read.bend_inputs` as numbers keyed by their place."""
    flat = {}
    for query, (per_ratio, exponent) in inputs.items():
        flat[query, "exponent"] = exponent
        for i, (moments, features) in enumerate(per_ratio):
            flat[query, i, "features"] = features
            for j, (gradient, sources) in enumerate(moments):
                flat |= {(query, i, j, "gradient"): gradient, (query, i, j, "sources"): len(sources)}
                flat |= {(query, i, j, k): x for k, x in enumerate(sources)}
    return flat


STATE_BEND_RUNS = _other_runs(lambda case: "depth" in case.axes)
FINAL_GAIN_RUNS = _other_runs(lambda case: "width" in case.axes and any(
    op.param is not None and op.param.name == "ln_f" for op in case.graph().ops))     # `final_gain_mean`'s gain


def test_some_case_renders_a_derived_offset_under_another_optimizer():
    assert STATE_BEND_RUNS and FINAL_GAIN_RUNS


@pytest.mark.parametrize("kind,opt", STATE_BEND_RUNS, ids=str)
def test_state_direction_bend_inputs_are_adams(kind, opt):
    """A case's `STATE_SHARE` offsets render Adam's init for all its runs: under each other optimizer it runs, every
    input of the bends (`bend_inputs`) is Adam's, so the bends (`bends`, a function of them alone) are too."""
    from tensor_engine.primitives.depth_read import STATE_SHARE, bend_inputs
    case = _cases()[kind]
    assert any(d.why == STATE_SHARE for d in case.derived()), "the case carries no query's finite-depth bend"
    adam, other = (_flat(bend_inputs(case.graph(), o, dict(case.kwargs))) for o in (ADAM, _optimizer(opt)))
    assert adam and other == pytest.approx(adam, rel=1e-12, abs=0)


@pytest.mark.parametrize("kind,opt", FINAL_GAIN_RUNS, ids=str)
def test_final_gain_bend_is_adams(kind, opt):
    """A case's `FINAL_GAIN_MEAN` offset renders Adam's init for all its runs: the bend is the same under each other
    optimizer it runs."""
    from tensor_engine.primitives.depth_read import FINAL_GAIN_MEAN, final_gain_mean
    case = _cases()[kind]
    (dev,) = {d.offset for d in case.derived() if d.why == FINAL_GAIN_MEAN}
    bend = final_gain_mean(case.graph(), _optimizer(opt), dict(case.kwargs))[0].offset
    assert bend == pytest.approx(dev, abs=1e-9)


def test_primitive_case_misses_are_listed():
    """A case's measured deviations (`ConformanceCase.known`, none derived: `ConformanceCase`) are known misses: exactly
    tests/known_misses.py's, at its caps."""
    misses = {(kind, d.axis, d.quantity, d.name): d.cap for kind, case in _cases().items() for d in case.known}
    known = listed("primitive deviations")
    assert sorted(misses.keys() - known.keys(), key=str) == [], "unlisted: add them to tests/known_misses.py"
    assert sorted(known.keys() - misses.keys(), key=str) == [], "closed: remove them from tests/known_misses.py"
    assert {key: cap for key, cap in misses.items() if known[key] != cap} == {}, "caps differ from the list's"


# seeds of the fast routed run: the power rule's need on route experts / Muon
ROUTED_FAST_SEEDS = powered_seeds(56)


@pytest.mark.parametrize("kind", ["route"])     # route's unit (`tests/conftest.py`): its experts / Muon run
def test_routed_experts_run_in_the_fast_tier(kind):
    """Route's full runs and its `stale` are slow: its experts / Muon run at ROUTED_FAST_SEEDS conforms, its members'
    first-step rows undetermined (their rank reads a routing share no one step shows: `first_step_unverified`), and
    the damped rows its ratios cross or whose eps is sized on a one-sided gradient."""
    case = _cases()[kind]
    assert dict(case.kwargs)["seeds"] == ROUTED_FAST_SEEDS
    checks, d = _case_run(kind, "experts", "muon")
    crossed = first_step_crossed(d, _optimizer("muon"), "experts", dict(case.kwargs)["ratios"])
    unverified = first_step_unverified(d, _optimizer("muon"), case.graph())
    assert {("own", name) for name in ("W_gate", "W_up", "W_down")} <= unverified
    # the damped rows whose crossovers its experts' ratios cross, its eps operand's selection tail among them: at
    # P k / N = 16 the bound admits no expert move (`route.SelectionTail`)
    selected = damped_crossed(d, _optimizer("muon"), "experts", dict(case.kwargs)["ratios"])
    assert {("damped", name) for name in ("W_gate", "W_up", "W_down")} <= selected
    # a damped row is open where it crosses, or where its eps is sized on an upper-only gradient (`validate._checks`)
    open_damped = {(c.quantity, c.name): c.undetermined for c in checks
                   if c.undetermined is not None and c.quantity == "damped"}
    assert selected <= open_damped.keys() and all(key in selected or why.startswith(UPPER_ONLY_EPS)
                                                  for key, why in open_damped.items())
    assert {(c.quantity, c.name) for c in checks if c.undetermined is not None} == \
        crossed | unverified | open_damped.keys()
    assert gate([c for c in checks if c.undetermined is None], case.allowance) == ([], [])


def _structure(graph):
    return repr(vars(graph))
