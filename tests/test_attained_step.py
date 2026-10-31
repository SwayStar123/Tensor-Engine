"""`attained step magnitude` follows each executed step's damping (`calculus.Transform.needs_attained_step`): stated
for a damped step unless an assumption of its own entails it, for every transform and composition the calculus
executes, and "damped" checked against the executed step. `Transform.keeps_row_space` (the executed rows stay in the
filtered gradient's row space) is checked both ways against the executed step; Muon's capture certificates use rules A
and B only where it holds, and a manifold's retraction makes the capture uncertified.

Decision table (variants): undamped sgd, lion, sgd_trust, balanced, mars_lion; entailed by Muon's capture muon,
muon_rms, mars_muon; the rest rest on attainment. Per parameter: a graft's norm part has no capture of its own (its
shape is not executed), so Muon's damping in a graft norm rests on attainment even onto a Newton-Schulz direction;
a parameter on a manifold states the uncertified capture and attainment; NorMuon's rows moment over a Newton-Schulz
step of full row rank (fan_out <= fan_in, rank cap >= fan_out) states `unit_row_moment` instead of attainment."""
import dataclasses

import numpy as np
import pytest
import torch

import tensor_engine
from tensor_engine import ADAMUON, DUAL, LION, MUON, NORMUON, SGD, SHAMPOO, SOAP, Sphere, derive_for
from tensor_engine.assumptions import ATTAINED_STEP_MAGNITUDE, Stated
from tensor_engine.calculus import (ADAM, ORTHOGONAL_INPUT_CAPTURE, UNCERTIFIED_INPUT_CAPTURE, _TRANSFORMS, Chain,
                                    Elementwise, Grafted, Identity, Kronecker, Manifold, Optimizer, Orthogonal,
                                    Rotated, SpectralBall, Stiefel, Wrapper, executed_transforms, uncertified_capture)
from tensor_engine.capture import ROW_SPACE_SHARE, Outcome
from tensor_engine.dual import Dual
from tensor_engine.filter_transforms import AdEMAMix, Corrected
from tensor_engine.model_zoo.models import deep_transformer, mlp
from tensor_engine.param_geometry import param_geometry
from tensor_engine.relative import Relative
from tensor_engine.torch_optim import EngineOptimizer
from tensor_engine.update_norms import (ADAFACTOR, ADAMUON_STEP, NORMUON_STEP, UNIT_ROW_MOMENT, Balanced, Clipped,
                                        PostSecondMoment, SignOrthogonal, UnitRMS)

SHIPPED = tuple(v for v in (getattr(tensor_engine, name) for name in tensor_engine.__all__) if isinstance(v, Optimizer))
VARIANTS = executed_transforms()
BETAS = (0.9, 0.99)
BLOCKS = ("entry", "rows", "columns")
FIXED_ADAM = Elementwise(memory_class="fixed")


def _attained(graph, optimizer):
    return {name for name, s in derive_for(graph, optimizer).param_stated.items() if ATTAINED_STEP_MAGNITUDE in s}


def test_the_decision_per_executed_variant():
    """Undamped (eps never enters the step), damped with an assumption of its own that entails attainment (Muon's input
    capture, about its executed damped step), or damped and resting on it: NorMuon's and AdaMuon's post-moment eps is
    a damping of their own that Muon's capture does not cover."""
    undamped = {t.name for t in VARIANTS if t.damping_homogeneity is None}
    entailed = {t.name for t in VARIANTS if t.damping_homogeneity is not None and not t.needs_attained_step()}
    needs = {t.name for t in VARIANTS if t.needs_attained_step()}
    assert undamped == {"sgd", "lion", "sgd_trust", "balanced", "mars_lion"}
    assert entailed == {"muon", "muon_rms", "mars_muon"}
    assert needs == {"adam", "adam_factored", "adam_mini_rows", "adam_mini_columns", "shampoo", "soap", "adam_trust",
                     "adam_factored_clipped_relative", "muon_rows_moment_rms", "sign_muon_entry_moment_rms",
                     "adam_factored_clipped", "ademamix_adam", "mars_adam"}
    assert not needs & undamped


def _walk():
    """(graph, optimizer) for every shipped optimizer and every executed variant on a small MLP, and DUAL and NorMuon
    on a transformer (DUAL's sign, spectral and columns kinds; NorMuon's unit-row head)."""
    small = mlp()
    yield from ((small, optimizer) for optimizer in SHIPPED + tuple(Chain(t) for t in VARIANTS))
    yield deep_transformer(biases=True), DUAL
    yield deep_transformer(biases=True), NORMUON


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
    by a stated assumption entailing attainment run undamped. Returns the (expected, entailing stated) pairs seen."""
    geometry = param_geometry(graph)
    stated = derive_for(graph, optimizer).param_stated
    assert stated, optimizer.name
    seen = set()
    for name, assumptions in stated.items():
        transform = optimizer.transform_for(graph.params[name], geometry[name])
        entailing = {s for s in assumptions if ATTAINED_STEP_MAGNITUDE in s.entails}
        expected = _eps_enters(transform) and _eps_enters(_discharged(transform, entailing))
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
    degree = float(sum(transform.output_homogeneity))
    reference = _step(transform)
    if transform.damping_homogeneity is None:
        assert torch.equal(_step(transform, eps=1e3), reference)
        for scale in (2.0 ** -40, 2.0 ** 40):
            assert torch.equal(_step(transform, scale), scale ** degree * reference)
        return
    assert _eps_enters(transform)
    if sum(transform.damping_homogeneity) > 0:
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
        assert _attained(small, optimizer) == every, optimizer.name
    assert _attained(small, NORMUON) == every - {"W_out"}      # its unit-row head (`test_a_unit_row_moment_...`)
    for optimizer in (MUON, Chain(UnitRMS(Orthogonal(), 0.2), "rms"),
                      Chain(UnitRMS(Orthogonal(), 0.2, "actual"), "rms_actual")):
        assert _attained(small, optimizer) == vectors, optimizer.name      # the vectors run Adam
        stated = derive_for(small, optimizer).param_stated
        assert all(ORTHOGONAL_INPUT_CAPTURE in stated[name] for name in every - vectors), optimizer.name
    for optimizer in (SGD, LION, Sphere(LION)):
        assert _attained(small, optimizer) == set(), optimizer.name
    # grafts the rules accept: both parts damp alike, or one part is undamped
    for graft, attained in ((Grafted(FIXED_ADAM, Elementwise(moment="rows", memory_class="fixed")), every),
                            (Grafted(FIXED_ADAM, Rotated(spread=1, memory_class="fixed")), every),
                            (Grafted(FIXED_ADAM, Elementwise(damped=False)), every),
                            (Grafted(Orthogonal(), Orthogonal(rank="one")), every),
                            (Grafted(Orthogonal(), Identity(memory_class="fixed")), every),
                            (Grafted(Identity(memory_class="fixed"), Orthogonal()), set())):
        for optimizer in (Chain(graft), Chain(UnitRMS(graft, by="actual"), "rms")):
            assert _attained(small, optimizer) == attained, optimizer.name
    columns = Grafted(Orthogonal(), Dual(kind="columns"))
    assert UNCERTIFIED_INPUT_CAPTURE in UnitRMS(columns).assumes and ORTHOGONAL_INPUT_CAPTURE not in columns.assumes
    assert columns.needs_attained_step() and UnitRMS(columns).needs_attained_step()
    mixed = Grafted(Orthogonal(), FIXED_ADAM)
    with pytest.raises(ValueError, match="incompatible damping scales"):
        mixed.damping_homogeneity
    assert UnitRMS(mixed).needs_attained_step()
    graph = deep_transformer(biases=True)
    kinds = {name: geometry.norm.kind for name, geometry in param_geometry(graph).items()}
    assert {"sign", "spectral", "columns"} <= set(kinds.values())
    assert _attained(graph, DUAL) == {name for name, kind in kinds.items() if kind not in ("sign", "spectral")}
    stated = derive_for(graph, DUAL).param_stated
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
    """NorMuon's rows moment over Newton-Schulz of full row rank: every row of Q has a fixed norm (the saturated
    branch's band), so V is deterministic and its eps a guard (`unit_row_moment`, entailing attainment). A wider output
    (fan_out > fan_in) or a rank cap below fan_out (here R = uses, fixed while the fans grow) leaves it on attainment."""
    graph = mlp()
    geometry = param_geometry(graph)
    matrices = [name for name, p in graph.params.items() if p.is_matrix]
    resolved = {name: NORMUON.transform_for(graph.params[name], geometry[name]).inner for name in matrices}
    unit = {name for name in matrices if resolved[name].unit_rows}
    full_row_rank = {name for name in matrices if geometry[name].fan_out.le(geometry[name].read_fan_in)
                     and geometry[name].fan_out.le(resolved[name].inner.cap)}
    assert unit == full_row_rank == {"W_out"}
    stated = derive_for(graph, NORMUON).param_stated
    for name in matrices:
        assert (UNIT_ROW_MOMENT in stated[name]) == (name in unit)
        assert (ATTAINED_STEP_MAGNITUDE in stated[name]) == (name not in unit)
    full = PostSecondMoment(Orthogonal(), "rows").resolved(geometry["W_h1"])      # rank "full", fan_out = fan_in
    assert full.unit_rows and not PostSecondMoment(Orthogonal(), "entry").resolved(geometry["W_out"]).unit_rows
    with pytest.raises(ValueError, match="unit_rows"):
        PostSecondMoment(Orthogonal(), "entry", unit_rows=True)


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
    """The executed step's share outside the row space of its filtered gradient M = sum_k h_k g_(t-k) (h: the
    executed `momentum_filter`), for full-rank (8, 12) gradients after a zero first one (so a first step that is not
    the stationary filter's, MARS's c_1 = g_1, agrees with it). A bias correction weighting a filter's parts
    differently (AdEMAMix's fast part) moves M off it; AdEMAMix divides per entry, leaving any row space."""
    gen = torch.Generator().manual_seed(1)
    gradients = [torch.zeros(8, 12, dtype=torch.float64)] + [torch.randn(8, 12, generator=gen, dtype=torch.float64)
                                                             for _ in range(STEPS - 1)]
    weight = torch.randn(8, 12, generator=gen, dtype=torch.float64)
    state = {}
    for t, g in enumerate(gradients, 1):
        u = transform.execute(g, state, t, BETAS, 1e-8, weight=weight)
    taps = transform.momentum_filter(BETAS)(np.arange(STEPS))
    m = sum(float(h) * g for h, g in zip(taps, reversed(gradients)))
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
    """`Wrapper.keeps_row_space` defaults to False: a wrapper opts in only where its step is a positive multiple of the
    inner's (or, a rows post-moment, a left diagonal map of it). Every wrapper class is in the row-space check."""
    wrappers = {cls for cls in _TRANSFORMS if issubclass(cls, Wrapper) and cls is not Wrapper}
    assert wrappers <= {type(t) for t in WRAPPED}
    assert not Wrapper.keeps_row_space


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


def _executed_change(group):
    """One Muon step (lr 1) of a random (8, 12) matrix whose gradient's rows lie in a 3-dimensional subspace: the
    executed change's share outside that subspace, and the matrix's spectral norm over its init's."""
    gen = torch.Generator().manual_seed(3)
    basis = torch.linalg.qr(torch.randn(12, 3, generator=gen, dtype=torch.float64))[0]
    p = torch.nn.Parameter(torch.randn(8, 12, generator=gen, dtype=torch.float64))
    p.grad = torch.randn(8, 3, generator=gen, dtype=torch.float64) @ basis.T
    init = p.detach().clone()
    EngineOptimizer([{"params": [p], "lr": 1.0, "transform": Orthogonal(), **group}]).step()
    change = p.detach() - init
    ratio = torch.linalg.matrix_norm(p.detach(), ord=2) / torch.linalg.matrix_norm(init, ord=2)
    return float((change - change @ basis @ basis.T).norm() / change.norm()), float(ratio)


@pytest.mark.parametrize("group", MANIFOLD_GROUPS, ids=lambda g: "-".join(str(v) for v in g.values()))
def test_a_manifolds_retraction_leaves_the_row_space(group):
    """Every manifold's retraction adds a term along the weight (the sphere's radial term, Stiefel's polar term, the
    ball's clip, binding here), outside the step's row space: `keeps_row_space` is False on every manifold, and with
    no manifold the change stays in it."""
    outside, ratio = _executed_change(group)
    assert outside > 1e-2, outside
    if group.get("constraint") == "spectral_ball":
        assert ratio == pytest.approx(1.0)          # the clip binds
    assert _executed_change({"sphere": False, "step": "raw"})[0] < 1e-10
    assert not (Manifold.keeps_row_space or Stiefel.keeps_row_space or SpectralBall.keeps_row_space)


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

MUTATIONS = [
    (Balanced, "damping_homogeneity", (1, 0), lambda: _check_damped(Balanced())),
    (Rotated, "damping_homogeneity", None, lambda: _check_damped(Rotated())),
    (Kronecker, "keeps_row_space", True, lambda: _check_row_space(Kronecker())),
    (SignOrthogonal, "keeps_row_space", True, lambda: _check_row_space(SignOrthogonal())),
    (Identity, "keeps_row_space", False, lambda: _check_row_space(Identity())),
    (PostSecondMoment, "needs_attained_step", lambda self, capture_kept=True: self.inner.needs_attained_step(),
     lambda: _check_attainment(mlp(), NORMUON)),
]


@pytest.mark.parametrize("cls, name, value, check", MUTATIONS, ids=[f"{m[0].__name__}.{m[1]}" for m in MUTATIONS])
def test_the_checks_catch_mis_declarations(monkeypatch, cls, name, value, check):
    """Each declaration mutated alone makes its execution check fail (and the check passes unmutated)."""
    check()
    monkeypatch.setattr(cls, name, value)
    with pytest.raises(AssertionError):
        check()
