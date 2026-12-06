"""`attained step magnitude` follows each executed step's damping (`calculus.Transform.needs_attained_step`), checked
against the executed step; `Transform.keeps_row_space` and `Transform.unit_rows` are checked against it too."""
import dataclasses

import numpy as np
import pytest
import torch

import tensor_engine
from tensor_engine.torch_optim import DEFAULT_EPS
from tensor_engine import ADAMUON, DUAL, LION, MUON, NORMUON, SGD, SHAMPOO, SOAP, Sphere, derive_for
from tensor_engine.assumptions import ATTAINED_STEP_MAGNITUDE, ExactRank, Stated
from tensor_engine.calculus import (ADAM, MOMENTUM, ORTHOGONAL_INPUT_CAPTURE, UNCERTIFIED_INPUT_CAPTURE, _TRANSFORMS,
                                    Chain, Elementwise, Grafted, Identity, Kronecker, Optimizer, Orthogonal, Rotated,
                                    Wrapper, executed_transforms, uncertified_capture, with_settings)
from tensor_engine.capture import ROW_SPACE_SHARE, Outcome
from tensor_engine.claims import NEWTON_SCHULZ_BAND
from tensor_engine.exponents import ONE, Mono
from tensor_engine.grades import Grade
from tensor_engine.dual import Dual
from tensor_engine.filter_transforms import AdEMAMix, Corrected
from tensor_engine.model_zoo.models import deep_transformer, mlp
from tensor_engine.newton_schulz import spectrum_status
from tensor_engine.param_geometry import ParamGeometry, param_geometry
from tensor_engine.relative import Relative
from tensor_engine.torch_optim import EngineOptimizer
from tensor_engine.update_norms import (ADAFACTOR, ADAMUON_STEP, NORMUON_STEP, UNIT_ROW_MOMENT, Balanced, Clipped,
                                        PostSecondMoment, SignOrthogonal, UnitRMS)

pytestmark = pytest.mark.on_change("tensor_engine/calculus.py", "tensor_engine/update_norms.py",
                                   "tensor_engine/capture.py")

SHIPPED = tuple(v for v in (getattr(tensor_engine, name) for name in tensor_engine.__all__) if isinstance(v, Optimizer))
VARIANTS = executed_transforms()
BETAS = (0.9, 0.99)
BLOCKS = ("entry", "rows", "columns")
FIXED_ADAM = Elementwise(memory_class="fixed")
ROWS_MOMENT = Chain(PostSecondMoment(Orthogonal(), "rows"), "rows_moment")     # over a full-rank Newton-Schulz step


def _attained(stated):
    return {name for name, s in stated.items() if ATTAINED_STEP_MAGNITUDE in s}


def test_the_decision_per_executed_variant():
    """Resting on it: damped (eps enters the step) or gradient-free (a sign or normalised step of degree 0, undamped
    Lion, LARS), unless an assumption of its own entails attainment (Muon's input capture, about its executed damped
    step; NorMuon's and AdaMuon's post-moment eps is a damping of their own that it does not cover). Only a step
    that scales with the gradient (SGD) is exempt."""
    undamped = {t.name for t in VARIANTS if t.damping is None}
    entailed = {t.name for t in VARIANTS if t.damping is not None and not t.needs_attained_step()}
    needs = {t.name for t in VARIANTS if t.needs_attained_step()}
    assert undamped == {"sgd", "lion", "sgd_trust", "balanced", "mars_lion"}
    assert entailed == {"muon", "muon_rms", "mars_muon"}
    assert needs == {"adam", "adam_factored", "adam_mini_rows", "adam_mini_columns", "shampoo", "soap", "adam_trust",
                     "adam_factored_clipped_relative", "muon_rows_moment_rms", "sign_muon_entry_moment_rms",
                     "adam_factored_clipped", "ademamix_adam", "mars_adam", "lion", "sgd_trust", "balanced",
                     "mars_lion"}
    assert {t.name for t in VARIANTS if not t.gradient_free_step and t.damping is None} == {"sgd"}


def _walk():
    """(graph, optimizer) for every shipped optimizer and every executed variant on a small MLP, a rows moment with a
    unit-row head (`test_a_unit_row_moment_is_its_own_guard`), and DUAL on a transformer (its sign, spectral and columns
    kinds)."""
    small = mlp()
    yield from ((small, optimizer) for optimizer in SHIPPED + tuple(Chain(t) for t in VARIANTS) + (ROWS_MOMENT,))
    yield deep_transformer(biases=True), DUAL


def _step(transform, scale=1.0, eps=1e-8):
    """The executed (8, 6) step after two float64 gradients, from a fresh state."""
    gen = torch.Generator().manual_seed(0)
    gradients = [torch.randn(8, 6, generator=gen, dtype=torch.float64) for _ in range(2)]
    weight = torch.randn(8, 6, generator=gen, dtype=torch.float64)
    state = {}
    for t, g in enumerate(gradients, 1):
        u = transform.execute(scale * g, state, t, BETAS, eps, weight=weight)
    return u


def _eps_enters(transform) -> bool:
    reference = _step(transform)
    return bool((_step(transform, eps=1e3) - reference).norm() > 1e-2 * reference.norm())


def _gradient_free(transform) -> bool:
    """The executed step does not scale with the gradient (float64, powers of two scale exactly; eps negligible)."""
    return bool(torch.allclose(_step(transform, 2.0 ** 20), _step(transform), rtol=1e-6))


def _discharged(transform, entailing):
    """``transform`` with every part whose own assumptions include one of ``entailing`` executed at eps = 0 (an
    entailing assumption covers its owner's damping), so only the other parts' damping can reach the step. A graft's
    norm part has the uncertified capture (its shape is not executed)."""
    if isinstance(transform, Grafted):
        norm = _discharged(transform.norm, entailing & set(uncertified_capture(transform.norm.assumes)))
        return Grafted(norm, _discharged(transform.direction, entailing))
    own = transform.own_assumptions if isinstance(transform, Wrapper) else transform.assumes
    if set(own) & entailing:
        covered = dataclasses.replace(transform)        # a fresh instance: the shipped one stays untouched
        execute = type(covered).execute
        object.__setattr__(covered, "execute", lambda g, state, t, betas, eps, weight=None:
                           execute(covered, g, state, t, betas, 0.0, weight=weight))
        return covered
    if isinstance(transform, Wrapper):
        return dataclasses.replace(transform, inner=_discharged(transform.inner, entailing))
    return transform


def _check_attainment(graph, optimizer) -> set:
    """Each parameter states `attained step magnitude` iff eps still reaches its executed step once the parts covered
    by a stated assumption entailing attainment run undamped, or the step is gradient-free and none entails it.
    Returns the (expected, entailing stated) pairs seen."""
    geometry = param_geometry(graph)
    stated = derive_for(graph, optimizer).param_stated
    assert stated, optimizer.name
    seen = set()
    for name, assumptions in stated.items():
        transform = optimizer.transform_for(graph.params[name], geometry[name])
        entailing = {s for s in assumptions if ATTAINED_STEP_MAGNITUDE in s.entails}
        expected = (_eps_enters(transform) and _eps_enters(_discharged(transform, entailing))
                    or _gradient_free(transform) and not entailing)
        assert (ATTAINED_STEP_MAGNITUDE in assumptions) == expected, (optimizer.name, name)
        seen.add((expected, bool(entailing)))
    return seen


def test_every_executed_step_states_attainment_exactly_when_its_executed_damping_is_uncovered():
    """Computed from the execution and the stated assumptions, not from the transforms' declarations, so a mis-declared
    transform fails (`test_the_checks_catch_mis_declarations`)."""
    seen = set().union(*(_check_attainment(graph, optimizer) for graph, optimizer in _walk()))
    assert seen == {(True, True), (True, False), (False, True), (False, False)}


def _executed_transforms():
    """Every executed variant and every executable per-parameter transform the shipped optimizers select."""
    out = list(VARIANTS)
    for graph in (mlp(), deep_transformer(biases=True)):
        geometry = param_geometry(graph)
        for optimizer in SHIPPED:
            for name, param in graph.params.items():
                transform = optimizer.transform_for(param, geometry[name])
                if transform.executable and transform not in out:
                    out.append(transform)
    return out


def _check_damped(transform):
    """Undamped: the group's eps never enters the step and the step is exactly homogeneous of its declared degree in the
    gradient (powers of two scale float64 exactly). Damped: eps changes the step, and where the damped quantity scales
    with the gradient, a gradient far below eps changes it beyond that degree."""
    degree = float(transform.output.grade.gradient)
    reference = _step(transform)
    if transform.damping is None:
        assert torch.equal(_step(transform, eps=1e3), reference)
        for scale in (2.0 ** -40, 2.0 ** 40):
            assert torch.equal(_step(transform, scale), scale ** degree * reference)
        return
    assert _eps_enters(transform)
    if any(grade.gradient > 0 for quantity in transform.damping for grade in quantity.grades):
        scale = 2.0 ** -40
        expected = scale ** degree * reference
        assert (_step(transform, scale) - expected).norm() > 1e-2 * expected.norm()


@pytest.mark.parametrize("transform", _executed_transforms(), ids=lambda t: t.name)
def test_damped_is_what_the_executed_step_does(transform):
    """A mis-declared transform fails (`test_the_checks_catch_mis_declarations`)."""
    _check_damped(transform)


def test_attainment_follows_the_damping_through_wrappers_and_grafts():
    """A wrapper needs it if its inner or its own damping does, and only its own assumptions discharge it; a graft if
    either part does (the norm sizes the step, the direction shapes it). Normalising afterwards (sphere, update RMS)
    does not discharge it. Defined for every composition: a graft the rules reject (mixed damping scales) and a graft
    part's entailing assumption, which covers that part only, do not leak through a wrapper. A graft's norm has the
    uncertified capture whatever its direction (its shape is not executed), so Muon's norm damping rests on attainment;
    a Newton-Schulz direction keeps its own certified capture."""
    small = mlp()
    every = set(small.params)
    vectors = {name for name, p in small.params.items() if not p.is_matrix}
    for optimizer in (ADAM, ADAFACTOR, SHAMPOO, SOAP, ADAMUON, Sphere(ADAM), Sphere(MUON),
                      Chain(Grafted(FIXED_ADAM, Orthogonal()))):
        assert _attained(derive_for(small, optimizer).param_stated) == every, optimizer.name
    for optimizer in (ROWS_MOMENT, NORMUON):        # their unit-row head (`test_a_unit_row_moment_...`)
        assert _attained(derive_for(small, optimizer).param_stated) == every - {"W_out"}, optimizer.name
    for optimizer in (MUON, Chain(UnitRMS(Orthogonal(), 0.2), "rms"),
                      Chain(UnitRMS(Orthogonal(), 0.2, "actual"), "rms_actual")):
        stated = derive_for(small, optimizer).param_stated
        assert _attained(stated) == vectors, optimizer.name      # the vectors run Adam
        assert all(ORTHOGONAL_INPUT_CAPTURE in stated[name] for name in every - vectors), optimizer.name
    assert _attained(derive_for(small, SGD).param_stated) == set()
    for optimizer in (LION, Sphere(LION)):
        assert _attained(derive_for(small, optimizer).param_stated) == every, optimizer.name  # a sign may cancel to zero
    # grafts the rules accept: both parts damp alike, or one part is undamped
    for graft, attained in ((Grafted(FIXED_ADAM, Elementwise(moment="rows", memory_class="fixed")), every),
                            (Grafted(FIXED_ADAM, Rotated(rank="one", spread=1, memory_class="fixed")), every),
                            (Grafted(FIXED_ADAM, Elementwise(damped=False)), every),
                            (Grafted(Orthogonal(), Orthogonal(rank="one")), every),
                            (Grafted(Orthogonal(), Identity(memory_class="fixed")), every),
                            (Grafted(Identity(memory_class="fixed"), Orthogonal()), set())):
        for optimizer in (Chain(graft), Chain(UnitRMS(graft, by="actual"), "rms")):
            assert _attained(derive_for(small, optimizer).param_stated) == attained, optimizer.name
    columns = Grafted(Orthogonal(), Dual(kind="columns"))
    assert UNCERTIFIED_INPUT_CAPTURE in UnitRMS(columns).assumes and ORTHOGONAL_INPUT_CAPTURE not in columns.assumes
    assert columns.needs_attained_step() and UnitRMS(columns).needs_attained_step()
    mixed = Grafted(Orthogonal(), FIXED_ADAM)
    # one eps added to ||M||_F (first-moment grade 1) and sqrt(v) (second-moment grade 1)
    assert [quantity.grade for quantity in mixed.damping] == [Grade(first=1), Grade(second=1)]
    assert UnitRMS(mixed).needs_attained_step()
    graph = deep_transformer(biases=True)
    kinds = {name: geometry.norm.kind for name, geometry in param_geometry(graph).items()}
    assert {"sign", "spectral", "columns"} <= set(kinds.values())
    # sign: gradient-free
    stated = derive_for(graph, DUAL).param_stated
    assert _attained(stated) == {name for name, kind in kinds.items() if kind != "spectral"}
    assert all(ORTHOGONAL_INPUT_CAPTURE in stated[name] for name, kind in kinds.items() if kind == "spectral")


def test_a_wrappers_own_entailing_assumption_discharges_its_inner(monkeypatch):
    """Only a wrapper's own assumptions discharge its need: one entailing attainment covers the damped Adam it clips."""
    entailing = Stated("test step attained", "the clipped step is attained", entails=(ATTAINED_STEP_MAGNITUDE,))
    clipped = Clipped(FIXED_ADAM)
    assert clipped.needs_attained_step()
    monkeypatch.setattr(Clipped, "own_assumptions", (entailing,))
    assert not clipped.needs_attained_step() and not UnitRMS(clipped, by="actual").needs_attained_step()
    stated = derive_for(mlp(), Chain(clipped, "clipped")).param_stated
    assert all(entailing in s and ATTAINED_STEP_MAGNITUDE not in s for s in stated.values())


def test_a_unit_row_moment_is_its_own_guard():
    """A rows moment over Newton-Schulz of literal full row rank has a deterministic V, so its eps is a guard
    (`unit_row_moment`, entailing attainment). On the MLP that is only the full-rank step's head, fan_out fixed below a
    growing fan_in (NorMuon's too, at its default full rank). W_h1's equal fan exponents (d_ff against d in a
    transformer) and a rank-one NorMuon's head, a fixed fan_out against a fixed rank cap, are not decided: they rest on
    attainment."""
    graph = mlp()
    matrices = {name for name, p in graph.params.items() if p.is_matrix}
    normuon_one = Chain(with_settings(NORMUON_STEP, rank="one"), "normuon_rank_one")
    for optimizer, unit in ((ROWS_MOMENT, {"W_out"}), (NORMUON, {"W_out"}), (normuon_one, set())):
        stated = derive_for(graph, optimizer).param_stated
        assert {name for name in matrices if UNIT_ROW_MOMENT in stated[name]} == unit, optimizer.name
        assert {name for name in matrices if ATTAINED_STEP_MAGNITUDE in stated[name]} == matrices - unit, optimizer.name
    geometry = param_geometry(graph)
    assert not PostSecondMoment(Orthogonal(), "entry").resolved(geometry["W_out"]).inner_unit_rows
    with pytest.raises(ValueError, match="unit inner rows"):
        PostSecondMoment(Orthogonal(), "entry", inner_unit_rows=True)
    assert not PostSecondMoment(Orthogonal(), "rows").unit_rows(geometry["W_out"])     # the hook: D Q is no multiple
    for wrapper in (UnitRMS(Orthogonal()), Clipped(Orthogonal()), Relative(Orthogonal()), Corrected(Orthogonal())):
        assert wrapper.unit_rows(geometry["W_out"]) and not wrapper.unit_rows(geometry["W_h1"]), wrapper.name


POLAR_BAND = tuple(float(NEWTON_SCHULZ_BAND.value(k)) for k in ("lo", "hi"))    # the saturated branch's band


def _newton_schulz_rows(fan_out, fan_in, rank):
    """Muon's executed first step on a rank-``rank`` Gaussian (fan_out, fan_in) gradient: its rows' squared norms, and
    whether the counted singular values pass the saturated branch (`orthogonal_saturated_branch`)."""
    gen = torch.Generator().manual_seed(0)
    g = torch.randn(fan_out, rank, generator=gen, dtype=torch.float64) @ torch.randn(rank, fan_in, generator=gen,
                                                                                     dtype=torch.float64)
    counted = torch.linalg.svdvals(g)[:min(rank, fan_out, fan_in)]
    u = Orthogonal().execute(g, {}, 1, BETAS, 1e-8)
    return u.square().sum(1), spectrum_status((counted / counted.norm()).numpy()).polar_like


def _in_band(rows) -> bool:
    low, high = POLAR_BAND
    return bool(((rows >= low ** 2) & (rows <= high ** 2)).all())


@pytest.mark.parametrize("rank", (1, 3, 12, 48))
def test_newton_schulz_rows_are_unit_exactly_at_full_row_rank(rank):
    """Saturated, every counted singular value lies in the band [lo, hi]: at counted rank = fan_out the rows
    (orthonormal left vectors weighted by those values) have squared norms in [lo^2, hi^2]; below it the squared norms
    sum to at most rank hi^2, so some row falls under lo^2 once rank / fan_out < (lo / hi)^2 = 0.32 (1/12, 3/12)."""
    rows, saturated = _newton_schulz_rows(12, 96, rank)
    assert saturated
    assert _in_band(rows) == (rank >= 12)


WIDTH, BATCH = Mono.of(width=1), Mono.of(batch=1)
# (fan_in, fan_out, uses, rank); rank "auto": read at the base counts of `_geometry` (R = uses, below both fans)
UNIT_ROW_CASES = [(WIDTH, ONE, ONE, "auto"), (WIDTH, ONE, BATCH, "auto"), (WIDTH, ONE, ONE, "full"),
                  (WIDTH, WIDTH, ONE, "full")]


BASES = {"fan_out": 12, "fan_in": 3, "uses": 2}


def _geometry(fan_in, fan_out, uses, rank) -> ParamGeometry:
    return ParamGeometry(fan_in, fan_out, uses=uses, base_fan_in=BASES["fan_in"], base_fan_out=BASES["fan_out"],
                         base_uses=BASES["uses"])


def _worst_sizes(fan_in, fan_out, uses, rank) -> tuple[int, int, int]:
    """(fan_out, fan_in, gradient rank) at the worst sizes a unit-row case's exponents allow: the `BASES` sizes, each
    growing axis at 32; "full": R above both fans."""
    def size(mono, base):
        return round(base * mono.value({"width": 32, "batch": 32}))

    fo, fi = size(fan_out, BASES["fan_out"]), size(fan_in, BASES["fan_in"])
    return fo, fi, size(uses, BASES["uses"]) if rank == "auto" else fo + fi


def _check_unit_rows():
    """Each geometry `Orthogonal.unit_rows` declares has unit rows executed at the worst sizes its exponents allow."""
    declared = [case for case in UNIT_ROW_CASES
                if Orthogonal(rank=case[3]).unit_rows(_geometry(*case))]
    assert declared
    for case in declared:
        rows, saturated = _newton_schulz_rows(*_worst_sizes(*case))
        assert saturated and _in_band(rows), case


def test_unit_rows_is_what_the_executed_step_does():
    """Declared only where fan_out grows strictly slower than fan_in and R: a mis-declared rule fails
    (`test_the_checks_catch_mis_declarations`)."""
    _check_unit_rows()


def _forwarding(inner):
    """Steps that forward an inner Newton-Schulz step's unit rows: the scalar wrappers (`Wrapper.scalar_multiple`) and
    grafts onto it, by a norm with fixed rows or by SGD's (whose norm moves with the gradient: not declared)."""
    return (UnitRMS(inner), UnitRMS(inner, by="actual"), Clipped(inner), Relative(inner), Corrected(inner),
            Grafted(inner, inner), Grafted(Identity(memory_class="fixed"), inner))


def _check_forwarded_unit_rows():
    """Where a forwarding step declares unit rows, its executed rows' squared norms stay within the band's ratio (hi /
    lo)^2 of each other over two steps and gradient scales 2^-10 .. 2^10 (fixed: neither the step nor the gradient's
    scale moves them), at `_worst_sizes`."""
    low, high = POLAR_BAND
    declared = 0
    for case in UNIT_ROW_CASES:
        fo, fi, rank = _worst_sizes(*case)
        geometry = _geometry(*case)
        for step in _forwarding(Orthogonal(rank=case[3])):
            if not step.unit_rows(geometry):
                continue
            declared += 1
            gen = torch.Generator().manual_seed(0)
            weight = torch.randn(fo, fi, generator=gen, dtype=torch.float64)
            grads = [torch.randn(fo, rank, generator=gen, dtype=torch.float64)
                     @ torch.randn(rank, fi, generator=gen, dtype=torch.float64) for _ in range(2)]
            rows = []
            for scale in (2.0 ** -10, 1.0, 2.0 ** 10):
                state = {}
                rows += [step.execute(scale * g, state, t, BETAS, 1e-8, weight=weight).square().sum(1)
                         for t, g in enumerate(grads, 1)]
            rows = torch.cat(rows)
            assert rows.max() / rows.min() <= (high / low) ** 2, (step.name, case)
    assert declared


def test_forwarded_unit_rows_are_what_the_executed_step_does():
    """A mis-declared forwarding (a graft keeping its direction's unit rows whatever its norm) fails
    (`test_the_checks_catch_mis_declarations`)."""
    _check_forwarded_unit_rows()


# ----- the row space ---------------------------------------------------------------------------------------------------

WRAPPED = [UnitRMS(Orthogonal()), UnitRMS(FIXED_ADAM, by="actual"), Clipped(Orthogonal()), Clipped(),
           *(PostSecondMoment(Orthogonal(), block) for block in BLOCKS),
           *(UnitRMS(PostSecondMoment(Orthogonal(), block), by="actual") for block in BLOCKS),
           Relative(Orthogonal()), Relative(Orthogonal(), normalised=False), Relative(FIXED_ADAM),
           Corrected(Orthogonal()), Corrected(), AdEMAMix()]
ROW_SPACE_CASES = [*VARIANTS, *WRAPPED, SignOrthogonal(), *(Dual(kind=k) for k in ("spectral", "rows", "columns", "sign")),
                   NORMUON_STEP, ADAMUON_STEP, Grafted(Identity(memory_class="fixed"), Orthogonal()),
                   Grafted(Orthogonal(), Elementwise(damped=False)), Grafted(Orthogonal(), Dual(kind="columns")),
                   Grafted(FIXED_ADAM, Identity(memory_class="fixed"))]
# declared False although the executed rows keep the filtered gradient's row space (conservative, not exact)
CONSERVATIVE = {"adam_mini_rows": "a per-row second moment is a left diagonal map, but `Elementwise.transposed` swaps "
                                  "its moment to columns, so the stored instance could not declare it (Adam-mini "
                                  "states no capture to keep)"}
STEPS = 11      # Kronecker's and SOAP's statistics refresh at steps 1 and 11 (``every=10``)


def _outside_row_space(transform) -> float:
    """The executed step's share outside the row space of its executed filtered gradient M = sum_k h_k g_(t-k) - e_T g_1
    (h: the executed `momentum_filter`, e its first-step term, `zero_state_term`: MARS's c_1 = g_1), for full-rank
    (8, 12) gradients (a bias correction rescales M, leaving its row space). A bias correction weighting a filter's
    parts differently (AdEMAMix's fast part) moves M off it; AdEMAMix divides per entry, leaving any row space."""
    gen = torch.Generator().manual_seed(1)
    gradients = [torch.randn(8, 12, generator=gen, dtype=torch.float64) for _ in range(STEPS)]
    weight = torch.randn(8, 12, generator=gen, dtype=torch.float64)
    state = {}
    for t, g in enumerate(gradients, 1):
        u = transform.execute(g, state, t, BETAS, 1e-8, weight=weight)
    taps = transform.momentum_filter(BETAS)(np.arange(STEPS))
    start = transform.zero_state_term(BETAS)
    m = sum(float(h) * g for h, g in zip(taps, reversed(gradients)))
    if start is not None:
        m = m - float(start(np.arange(STEPS))[-1]) * gradients[0]
    basis = torch.linalg.svd(m, full_matrices=False)[2]      # rank 8 of fan-in 12
    return float((u - u @ basis.T @ basis).norm() / u.norm())


def _check_row_space(transform):
    outside = _outside_row_space(transform)
    if transform.keeps_row_space or transform.name in CONSERVATIVE:
        assert outside < 1e-10, outside
    else:
        assert outside > 1e-2, outside


@pytest.mark.parametrize("transform", ROW_SPACE_CASES, ids=lambda t: t.name)
def test_keeps_row_space_is_what_the_executed_step_does(transform):
    """Declared True: the executed rows stay in M's row space; declared False: they leave it, except the listed
    conservative declarations (each with its reason)."""
    _check_row_space(transform)


def test_every_wrapper_class_is_checked():
    """A wrapper keeps the row space only where it opts in (`Wrapper.scalar_multiple`, or a rows post-moment's left
    diagonal map). Every wrapper class is in the row-space check."""
    wrappers = {cls for cls in _TRANSFORMS if issubclass(cls, Wrapper) and cls is not Wrapper}
    assert wrappers <= {type(t) for t in WRAPPED}
    assert not Wrapper.scalar_multiple


def test_a_rows_post_moment_stored_transposed_is_the_same_left_rescaling():
    """`transposed` (a matrix stored (in, out)) executes the same rows (left) rescaling and declares the same row space:
    the block stays the logical one."""
    gen = torch.Generator().manual_seed(2)
    rows = PostSecondMoment(Orthogonal(), "rows")
    stored, plain = {}, {}
    for t in range(1, 4):
        g = torch.randn(8, 6, generator=gen, dtype=torch.float64)
        u = rows.execute(g, plain, t, BETAS, 1e-8)
        v = rows.transposed().execute(g.T, stored, t, BETAS, 1e-8)
    torch.testing.assert_close(v.T, u)
    for block in BLOCKS:
        moment = PostSecondMoment(Orthogonal(), block)
        assert moment.transposed().keeps_row_space == moment.keeps_row_space == (block == "rows")
        assert moment.transposed().transposed() == moment


def test_capture_uses_rules_a_and_b_only_where_the_row_space_is_kept():
    """Muon's capture certificates: where the executed rows leave the Newton-Schulz output's row space (AdaMuon's
    Sign(M), an entry or column post-moment) only the flat saturated branch applies (fan-in <= fan-out: a flat update
    of full column rank spans the input space); rules A and B, and the depth descent, are undetermined. A rows
    post-moment (NorMuon, D Q) keeps them all."""
    graph = mlp()
    matrices = {name for name, p in graph.params.items() if p.is_matrix}
    geometry = param_geometry(graph)
    cases = ((NORMUON, True), (ADAMUON, False),
             *((Chain(PostSecondMoment(Orthogonal(), block), block), block == "rows") for block in BLOCKS))
    for optimizer, kept in cases:
        d = derive_for(graph, optimizer)
        assert set(d.capture) == matrices, optimizer.name
        for name in matrices:
            assert ORTHOGONAL_INPUT_CAPTURE in d.param_stated[name], (optimizer.name, name)
            flat = geometry[name].read_fan_in.le(geometry[name].fan_out)
            for obligation in (d.capture[name].own, d.capture[name].population):
                assert (obligation.outcome is Outcome.CONDITIONAL) == (kept or flat), (optimizer.name, name)
                if not kept:
                    assert (ROW_SPACE_SHARE in obligation.stated) == flat, (optimizer.name, name)
    transformer = deep_transformer(biases=True)
    adamuon, normuon = derive_for(transformer, ADAMUON), derive_for(transformer, NORMUON)
    depth = {name for name, c in normuon.capture.items() if c.depth is not None}
    assert depth and all(normuon.capture[n].depth.outcome is Outcome.CONDITIONAL for n in depth)
    assert all(adamuon.capture[n].depth.outcome is Outcome.UNDETERMINED for n in depth)
    assert not UNCERTIFIED_INPUT_CAPTURE.entails and not SignOrthogonal().needs_attained_step()
    assert {t.name for t in VARIANTS if t.keeps_row_space} == {"sgd", "sgd_trust", "muon", "muon_rms",
                                                               "muon_rows_moment_rms", "mars_muon"}


def test_a_graft_states_one_capture_its_directions():
    """The graft's executed shape is its direction's: the norm part's capture is the uncertified one, which a direction
    stating Muon's capture entails (`reduced`), so one capture is stated. Attainment still follows each part's own
    damping."""
    assert ORTHOGONAL_INPUT_CAPTURE.entails == (ATTAINED_STEP_MAGNITUDE, UNCERTIFIED_INPUT_CAPTURE)
    sign_norm = Grafted(SignOrthogonal(), Orthogonal())
    assert ORTHOGONAL_INPUT_CAPTURE in sign_norm.assumes and UNCERTIFIED_INPUT_CAPTURE not in sign_norm.assumes
    assert sign_norm.needs_attained_step()
    onto_sgd = Grafted(Orthogonal(), Identity(memory_class="fixed"))
    assert UNCERTIFIED_INPUT_CAPTURE in onto_sgd.assumes and ORTHOGONAL_INPUT_CAPTURE not in onto_sgd.assumes
    assert onto_sgd.keeps_row_space


# ----- manifolds -------------------------------------------------------------------------------------------------------

MANIFOLD_GROUPS = [{"sphere": True, "per": "matrix", "step": "normalized"},
                   {"sphere": True, "per": "matrix", "step": "raw"},
                   *({"sphere": True, "per": "row", "side": side, "step": step}
                     for side in ("in", "out") for step in ("normalized", "raw")),
                   {"sphere": True, "per": "matrix", "step": "raw", "constraint": "stiefel"},
                   {"sphere": False, "step": "raw", "constraint": "spectral_ball"}]


def _executed_change(group, size, retract=True):
    """One Muon step (lr 1) of a random (rows, cols) matrix, put on its manifold first, whose gradient's rows lie in a
    ``k``-dimensional subspace S, ``size`` = (rows, cols, k): (the matrix after the step, before it, S's projector, the
    spectral norm's ratio after to before). Without ``retract`` the retraction after the step is skipped."""
    rows, cols, k = size
    gen = torch.Generator().manual_seed(3)
    basis = torch.linalg.qr(torch.randn(cols, k, generator=gen, dtype=torch.float64))[0]
    p = torch.nn.Parameter(torch.randn(rows, cols, generator=gen, dtype=torch.float64))
    p.grad = torch.randn(rows, k, generator=gen, dtype=torch.float64) @ basis.T
    optimizer = EngineOptimizer([{"optimizer": MUON, "betas": (0.9, 0.99), "eps": DEFAULT_EPS, "params": [p], "lr": 1.0, "transform": Orthogonal(),
                                  **group}])
    start = p.detach().clone()
    if not retract:
        optimizer._retract = lambda m, group, state: None
    optimizer.step()
    ratio = torch.linalg.matrix_norm(p.detach(), ord=2) / torch.linalg.matrix_norm(start, ord=2)
    return p.detach(), start, basis @ basis.T, float(ratio)


def _outside(change, projector) -> float:
    return float((change - change @ projector).norm() / change.norm())


def _left_map(group) -> bool:
    """Whether the retraction multiplies the stepped matrix A on the left: a sphere's scalar, a per-row sphere's row norms
    (in side), Stiefel's (A A^T)^-1/2 A, the ball's clip U min(S, r) S^-1 U^T A; a per-row sphere's out side rescales
    the columns (A D), a right map."""
    return group.get("per") != "row" or group["side"] == "in"


@pytest.mark.parametrize("size", [(8, 12, 3), (12, 18, 4)], ids=str)
@pytest.mark.parametrize("group", MANIFOLD_GROUPS, ids=lambda g: "-".join(str(v) for v in g.values()))
def test_a_manifolds_retraction_leaves_the_row_space(group, size):
    """The executed change is the free step's -U plus the retraction's term T. U lies in S but for a per-row sphere's
    normalised out side (U D, column norms), whose step leaves S itself. A left map T = K (W - U) with U in S has
    outside part K W_perp, so its share of T is at least sigma_min(W_perp) / sigma_max(W - U), derived for any K and
    checked on the instance; a right map's term has no such bound. At both sizes the clip binds and T is material: above
    1e-2 (measured minimum 0.019, the raw per-matrix sphere, whose term is second order in ||U|| / ||W|| ~ 0.2 and
    moved by <W, U>), and so is the change's share outside S (measured minimum 0.016); the seed (3) and the sizes change
    those margins, so a new seed or size needs its floors re-measured. With no manifold it stays in S."""
    after, start, projector, ratio = _executed_change(group, size)
    free = _executed_change(group, size, retract=False)[0]
    term, change = after - free, after - start
    assert float(term.norm() / change.norm()) > 1e-2
    assert _outside(change, projector) > 1e-2
    normalised_out = group.get("per") == "row" and group["side"] == "out" and group["step"] == "normalized"
    assert (_outside(free - start, projector) > 1e-2) == normalised_out
    if _left_map(group):
        perp = start - start @ projector
        bound = torch.linalg.svdvals(perp)[-1] / torch.linalg.svdvals(free)[0]
        assert float((term - term @ projector).norm()) == pytest.approx(float((change - change @ projector).norm()))
        assert float((term - term @ projector).norm() / term.norm()) >= float(bound) > 0
    if group.get("constraint") == "spectral_ball":
        assert ratio == pytest.approx(1.0)          # the clip binds
    after, start, projector, _ = _executed_change({"sphere": False, "step": "raw"}, size)
    assert _outside(after - start, projector) < 1e-10


def test_a_parameter_on_a_manifold_states_the_uncertified_capture():
    """Sphere(MUON) (per matrix or per row, either step): every matrix on the sphere states the uncertified capture and
    attainment and gets no capture certificate."""
    graph = deep_transformer(biases=True)
    geometry = param_geometry(graph)
    for optimizer in (Sphere(MUON), Sphere(MUON, per="row"), Sphere(MUON, per="row", step="raw")):
        d = derive_for(graph, optimizer)
        on = {name for name, p in graph.params.items() if optimizer.manifold_for(p, geometry[name]) is not None}
        assert on and not set(d.capture) & on, optimizer.name
        for name in on:
            assert UNCERTIFIED_INPUT_CAPTURE in d.param_stated[name] and ATTAINED_STEP_MAGNITUDE in d.param_stated[name]
            assert ORTHOGONAL_INPUT_CAPTURE not in d.param_stated[name]


# ----- the checks catch mis-declarations -------------------------------------------------------------------------------

def _unit_rows_at_equal_exponents(transform, geometry) -> bool:
    """`Orthogonal.unit_rows` mis-declared: equal exponents (`le`) taken as unit rows, everything else as declared."""
    cap = transform.resolved(geometry).cap
    if isinstance(cap, ExactRank):
        return False
    return geometry.fan_out.le(geometry.read_fan_in) and (cap is None or geometry.fan_out.le(cap))


MUTATIONS = [
    (Balanced, "damping", (MOMENTUM,), lambda: _check_damped(Balanced())),
    (Rotated, "damping", None, lambda: _check_damped(Rotated())),
    (Kronecker, "keeps_row_space", True, lambda: _check_row_space(Kronecker())),
    (SignOrthogonal, "keeps_row_space", True, lambda: _check_row_space(SignOrthogonal())),
    (Identity, "keeps_row_space", False, lambda: _check_row_space(Identity())),
    (PostSecondMoment, "needs_attained_step", lambda self, capture_kept=True: self.inner.needs_attained_step(),
     lambda: _check_attainment(mlp(), NORMUON)),
    (Orthogonal, "unit_rows", lambda self, geometry: _unit_rows_at_equal_exponents(self, geometry), _check_unit_rows),
    (Grafted, "unit_rows", lambda self, geometry: self.direction.unit_rows(geometry), _check_forwarded_unit_rows),
    (Corrected, "zero_state_term", lambda self, betas: None, lambda: _check_row_space(Corrected(Orthogonal()))),
]


@pytest.mark.parametrize("cls, name, value, check", MUTATIONS, ids=[f"{m[0].__name__}.{m[1]}" for m in MUTATIONS])
def test_the_checks_catch_mis_declarations(monkeypatch, cls, name, value, check):
    """Each declaration mutated alone makes its execution check fail (and the check passes unmutated)."""
    check()
    monkeypatch.setattr(cls, name, value)
    with pytest.raises(AssertionError):
        check()


def test_a_sign_step_on_a_bias_or_gain_states_attainment_and_sgd_does_not():
    """Lion's sign argument may cancel to zero, so every parameter (a bias and a norm gain included, which carry no
    matrix noncancellation) states it; SGD's step scales with the gradient and does not."""
    graph = deep_transformer(biases=True)
    vectors = {name for name, p in graph.params.items() if not p.is_matrix}
    assert vectors
    assert _attained(derive_for(graph, LION).param_stated) == set(graph.params)
    assert not _attained(derive_for(graph, SGD).param_stated)
