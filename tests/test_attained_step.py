"""`attained step magnitude` follows each executed step's damping (`calculus.Transform.needs_attained_step`): stated
for a damped step unless an assumption of its own entails it, for every transform and composition the calculus
executes, and "damped" checked against the executed step. Muon's certified capture holds only where the executed
rows stay in the Newton-Schulz output's row space (`Transform.keeps_row_space`)."""
import dataclasses

import pytest
import torch

import tensor_engine
from tensor_engine import (ADAMUON, DUAL, HYPERP, LION, MUON, NORMUON, SGD, SHAMPOO, SOAP, Manifold, SpectralBall, Sphere,
                           Stiefel, derive_for)
from tensor_engine.assumptions import ATTAINED_STEP_MAGNITUDE, Stated
from tensor_engine.calculus import (ADAM, ORTHOGONAL_INPUT_CAPTURE, UNCERTIFIED_INPUT_CAPTURE, Assignment, Blocks,
                                    Chain, Elementwise, Grafted, Identity, ManifoldPer, ManifoldStep, Optimizer,
                                    Orthogonal, Rotated, Wrapper, executed_transforms)
from tensor_engine.dual import Dual
from tensor_engine.model_zoo.models import deep_transformer, mlp
from tensor_engine.param_geometry import param_geometry
from tensor_engine.torch_optim import EngineOptimizer, update_config
from tensor_engine.update_norms import (ADAFACTOR, ADAMUON_STEP, NORMUON_STEP, Clipped, PostSecondMoment,
                                        SignOrthogonal, UnitRMS)

SHIPPED = tuple(v for v in (getattr(tensor_engine, name) for name in tensor_engine.__all__) if isinstance(v, Optimizer))
VARIANTS = executed_transforms()
BETAS = (0.9, 0.99)


def _attained(graph, optimizer):
    return {name for name, s in derive_for(graph, optimizer).param_stated.items() if ATTAINED_STEP_MAGNITUDE in s}


def test_the_decision_per_executed_variant():
    """Undamped (eps never enters the step), damped with an assumption of its own that entails attainment (Muon's input
    capture, about its executed damped step), or damped and resting on it: NorMuon's and AdaMuon's post-moment eps is
    a damping of their own that Muon's capture does not cover."""
    undamped = {t.name for t in VARIANTS if t.damping_homogeneity is None}
    entailed = {t.name for t in VARIANTS if t.damping_homogeneity is not None and not t.needs_attained_step}
    needs = {t.name for t in VARIANTS if t.needs_attained_step}
    assert undamped == {"sgd", "lion", "sgd_trust", "balanced", "mars_lion"}
    assert entailed == {"muon", "muon_rms", "mars_muon"}
    assert needs == {"adam", "adam_factored", "adam_mini_rows", "adam_mini_columns", "shampoo", "soap", "adam_trust",
                     "adam_factored_clipped_relative", "muon_rows_moment_rms", "sign_muon_entry_moment_rms",
                     "adam_factored_clipped", "ademamix_adam", "mars_adam"}
    assert not needs & undamped


def _walk():
    """(graph, optimizer) for every shipped optimizer and every executed variant on a small MLP, and DUAL on a
    transformer (whose norms give it its sign, spectral and columns kinds)."""
    small = mlp()
    yield from ((small, optimizer) for optimizer in SHIPPED + tuple(Chain(t) for t in VARIANTS))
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


def _discharged(transform, entailing):
    """``transform`` with every part whose own assumptions include one of ``entailing`` executed at eps = 0 (an
    entailing assumption covers its owner's damping), so only the other parts' damping can reach the step."""
    own = (transform.own_assumptions if isinstance(transform, Wrapper) else () if isinstance(transform, Grafted)
           else transform.assumes)
    if set(own) & entailing:
        covered = dataclasses.replace(transform)        # a fresh instance: the shipped one stays untouched
        execute = type(covered).execute
        object.__setattr__(covered, "execute", lambda g, state, t, betas, eps, weight=None:
                           execute(covered, g, state, t, betas, 0.0, weight=weight))
        return covered
    if isinstance(transform, Wrapper):
        return dataclasses.replace(transform, inner=_discharged(transform.inner, entailing))
    if isinstance(transform, Grafted):
        return Grafted(_discharged(transform.norm, entailing), _discharged(transform.direction, entailing))
    return transform


def test_every_executed_step_states_attainment_exactly_when_its_executed_damping_is_uncovered():
    """Each parameter states `attained step magnitude` iff eps still reaches its executed step once the parts covered
    by a stated assumption entailing attainment run undamped: computed from the execution and the stated assumptions,
    not from the transforms' declarations, so a mis-declared transform fails."""
    seen = set()
    for graph, optimizer in _walk():
        geometry = param_geometry(graph)
        stated = derive_for(graph, optimizer).param_stated
        assert stated, optimizer.name
        for name, assumptions in stated.items():
            transform = optimizer.transform_for(graph.params[name], geometry[name])
            entailing = {s for s in assumptions if ATTAINED_STEP_MAGNITUDE in s.entails}
            expected = _eps_enters(transform) and _eps_enters(_discharged(transform, entailing))
            assert (ATTAINED_STEP_MAGNITUDE in assumptions) == expected, (optimizer.name, name)
            seen.add((expected, bool(entailing)))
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


@pytest.mark.parametrize("transform", _executed_transforms(), ids=lambda t: t.name)
def test_damped_is_what_the_executed_step_does(transform):
    """Undamped: the group's eps never enters the step and the step is exactly homogeneous of its declared degree in the
    gradient (powers of two scale float64 exactly). Damped: eps changes the step, and where the damped quantity scales
    with the gradient, a gradient far below eps changes it beyond that degree. A mis-declared transform fails."""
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


def test_attainment_follows_the_damping_through_wrappers_and_grafts():
    """A wrapper needs it if its inner or its own damping does, and only its own assumptions discharge it; a graft if
    either part does (the norm sizes the step, the direction shapes it). Normalising afterwards (sphere, update RMS)
    does not discharge it. Defined for every composition: a graft the rules reject (mixed damping scales) and a graft
    part's entailing assumption, which covers that part only, do not leak through a wrapper. Muon's capture entails it
    only where it stays certified: a graft onto a direction without Newton-Schulz (SGD, Dual's columns) states the
    uncertified capture, so Muon's norm damping rests on attainment."""
    small = mlp()
    every = set(small.params)
    vectors = {name for name, p in small.params.items() if not p.is_matrix}
    for optimizer in (ADAM, ADAFACTOR, SHAMPOO, SOAP, NORMUON, ADAMUON, Sphere(ADAM),
                      Chain(Grafted(Elementwise(), Orthogonal()))):
        assert _attained(small, optimizer) == every, optimizer.name
    for optimizer in (MUON, Chain(UnitRMS(Orthogonal(), 0.2), "rms"),
                      Chain(UnitRMS(Orthogonal(), 0.2, "actual"), "rms_actual")):
        assert _attained(small, optimizer) == vectors, optimizer.name      # the vectors run Adam
        stated = derive_for(small, optimizer).param_stated
        assert all(ORTHOGONAL_INPUT_CAPTURE in stated[name] for name in every - vectors), optimizer.name
    for optimizer in (SGD, LION, Sphere(LION)):
        assert _attained(small, optimizer) == set(), optimizer.name
    # grafts the rules accept: both parts damp alike, or one part is undamped
    for graft, attained in ((Grafted(Elementwise(), Elementwise(moment="rows")), every),
                            (Grafted(Elementwise(), Rotated(spread=1)), every),
                            (Grafted(Elementwise(), Elementwise(damped=False)), every),
                            (Grafted(Orthogonal(), Orthogonal(rank="one")), vectors),
                            (Grafted(Orthogonal(), Identity()), every),
                            (Grafted(Identity(), Orthogonal()), set())):
        for optimizer in (Chain(graft), Chain(UnitRMS(graft, by="actual"), "rms")):
            assert _attained(small, optimizer) == attained, optimizer.name
    columns = Grafted(Orthogonal(), Dual(kind="columns"))
    assert UNCERTIFIED_INPUT_CAPTURE in UnitRMS(columns).assumes and ORTHOGONAL_INPUT_CAPTURE not in columns.assumes
    assert columns.needs_attained_step and UnitRMS(columns).needs_attained_step
    mixed = Grafted(Orthogonal(), Elementwise())
    with pytest.raises(ValueError, match="incompatible damping scales"):
        mixed.damping_homogeneity
    assert UnitRMS(mixed).needs_attained_step
    graph = deep_transformer(biases=True)
    kinds = {name: geometry.norm.kind for name, geometry in param_geometry(graph).items()}
    assert {"sign", "spectral", "columns"} <= set(kinds.values())
    assert _attained(graph, DUAL) == {name for name, kind in kinds.items() if kind not in ("sign", "spectral")}
    stated = derive_for(graph, DUAL).param_stated
    assert all(ORTHOGONAL_INPUT_CAPTURE in stated[name] for name, kind in kinds.items() if kind == "spectral")


def test_a_wrappers_own_entailing_assumption_discharges_its_inner(monkeypatch):
    """Only a wrapper's own assumptions discharge its need: one entailing attainment covers the damped Adam it clips."""
    entailing = Stated("test step attained", "the clipped step is attained", entails=(ATTAINED_STEP_MAGNITUDE,))
    clipped = Clipped(Elementwise())
    assert clipped.needs_attained_step
    monkeypatch.setattr(Clipped, "own_assumptions", (entailing,))
    assert not clipped.needs_attained_step and not UnitRMS(clipped, by="actual").needs_attained_step
    stated = derive_for(mlp(), Chain(clipped, "clipped")).param_stated
    assert all(entailing in s and ATTAINED_STEP_MAGNITUDE not in s for s in stated.values())


# executed steps computing Newton-Schulz of a filtered gradient, or grafting onto one (data)
NEWTON_SCHULZ_STEPS = [Orthogonal(), SignOrthogonal(), Dual(kind="spectral"),
                       *(PostSecondMoment(Orthogonal(), block) for block in Blocks),
                       *(UnitRMS(PostSecondMoment(Orthogonal(), block), by="actual") for block in Blocks),
                       NORMUON_STEP, ADAMUON_STEP, Grafted(Identity(), Orthogonal()),
                       Grafted(Orthogonal(), Elementwise(damped=False)), Grafted(Orthogonal(), Dual(kind="columns"))]


def _outside_input_span(transform) -> float:
    """Gradients delta x^T with inputs x in a 3-dimensional subspace of fan-in 12: the executed update's share outside
    it (zero for Newton-Schulz of the filtered gradient up to a left map)."""
    gen = torch.Generator().manual_seed(1)
    basis = torch.linalg.qr(torch.randn(12, 3, generator=gen, dtype=torch.float64))[0]
    state = {}
    for t in range(1, 5):
        x = basis @ torch.randn(3, 1, generator=gen, dtype=torch.float64)
        g = torch.randn(8, 1, generator=gen, dtype=torch.float64) @ x.T
        u = transform.execute(g, state, t, BETAS, 1e-8, weight=torch.ones_like(g))
    return float((u - u @ basis @ basis.T).norm() / u.norm())


@pytest.mark.parametrize("transform", NEWTON_SCHULZ_STEPS, ids=lambda t: t.name)
def test_keeps_row_space_is_what_the_executed_step_does(transform):
    """On steps computing Newton-Schulz: the rows stay in the input span iff the transform declares it."""
    outside = _outside_input_span(transform)
    assert (outside < 1e-10) if transform.keeps_row_space else (outside > 1e-2), outside


@pytest.mark.parametrize("transform", VARIANTS, ids=lambda t: t.name)
def test_every_variant_declaring_the_row_space_keeps_it(transform):
    """Soundness on every executed variant: a declared row space is kept (a step computing no Newton-Schulz, e.g.
    SGD's, may keep it and is declared False: it has no certified capture to keep)."""
    if transform.keeps_row_space:
        assert _outside_input_span(transform) < 1e-10


def test_a_rows_post_moment_stored_transposed_is_the_same_left_rescaling():
    """`transposed` swaps the block for a matrix stored (in, out): it executes the same rows (left) rescaling."""
    gen = torch.Generator().manual_seed(2)
    rows = PostSecondMoment(Orthogonal(), "rows")
    stored, plain = {}, {}
    for t in range(1, 4):
        g = torch.randn(8, 6, generator=gen, dtype=torch.float64)
        u = rows.execute(g, plain, t, BETAS, 1e-8)
        v = rows.transposed().execute(g.T, stored, t, BETAS, 1e-8)
    torch.testing.assert_close(v.T, u)


def test_capture_is_certified_only_where_the_row_space_is_kept():
    """Muon's capture certificates need the executed rows in the Newton-Schulz output's row space: a rows post-moment
    (NorMuon, D Q) keeps them; per entry, per column (Q D) or Newton-Schulz of Sign(M) (AdaMuon) the parameter states
    the uncertified capture, which does not entail attainment, and gets no certificate."""
    graph = mlp()
    matrices = {name for name, p in graph.params.items() if p.is_matrix}
    for optimizer, certified in ((NORMUON, True), (ADAMUON, False),
                                 (Chain(PostSecondMoment(Orthogonal(), "rows"), "rows"), True),
                                 (Chain(PostSecondMoment(Orthogonal(), "entry"), "entry"), False),
                                 (Chain(PostSecondMoment(Orthogonal(), "columns"), "columns"), False)):
        d = derive_for(graph, optimizer)
        assert set(d.capture) == (matrices if certified else set()), optimizer.name
        for name in matrices:
            assert (ORTHOGONAL_INPUT_CAPTURE in d.param_stated[name]) == certified, (optimizer.name, name)
            assert (UNCERTIFIED_INPUT_CAPTURE in d.param_stated[name]) != certified, (optimizer.name, name)
    assert not UNCERTIFIED_INPUT_CAPTURE.entails and SignOrthogonal().needs_attained_step
    assert {t.name for t in VARIANTS if t.keeps_row_space} == {"muon", "muon_rms", "muon_rows_moment_rms", "mars_muon"}


def test_a_graft_states_one_capture_its_directions():
    """The graft's executed shape is its direction's, so a certified direction's capture supersedes a norm part's
    uncertified one (the lr read off the norm rests on the executed step's capture), and a direction leaving the row
    space makes the norm's capture uncertified. Attainment still follows each part's own damping."""
    sign_norm = Grafted(SignOrthogonal(), Orthogonal())
    assert ORTHOGONAL_INPUT_CAPTURE in sign_norm.assumes and UNCERTIFIED_INPUT_CAPTURE not in sign_norm.assumes
    assert sign_norm.needs_attained_step
    sign_direction = Grafted(Orthogonal(), SignOrthogonal())
    assert UNCERTIFIED_INPUT_CAPTURE in sign_direction.assumes and ORTHOGONAL_INPUT_CAPTURE not in sign_direction.assumes


# the manifolds a matrix can be kept on, each with the side its per-row unit vectors run along (data)
MANIFOLDS = [(None, "in"), *((Manifold(per, step), side) for per in ManifoldPer for step in ManifoldStep
                             for side in (("in", "out") if per is ManifoldPer.ROW else ("in",))),
             *((Stiefel(step=step), "in") for step in ManifoldStep), (SpectralBall(), "in")]


def _executed_change_outside_input_span(manifold, side) -> float:
    """Muon on a manifold through `EngineOptimizer` (the group `update_config` gives), on gradients delta x^T with
    inputs in a 3-dimensional subspace of fan-in 12: the last executed change's share outside it."""
    graph = mlp()
    name = next(name for name, p in graph.params.items() if p.is_matrix)
    config = update_config(Assignment([(lambda *_: True, MUON, manifold)], "on"), graph.params[name],
                           param_geometry(graph)[name], side)
    gen = torch.Generator().manual_seed(3)
    basis = torch.linalg.qr(torch.randn(12, 3, generator=gen, dtype=torch.float64))[0]
    p = torch.nn.Parameter(0.1 * torch.randn(8, 12, generator=gen, dtype=torch.float64))
    optimizer = EngineOptimizer([{"params": [p], "lr": 0.3, **config}])
    for _ in range(4):
        before = p.detach().clone()
        p.grad = torch.randn(8, 1, generator=gen, dtype=torch.float64) @ (basis @ torch.randn(3, 1, generator=gen,
                                                                                             dtype=torch.float64)).T
        optimizer.step()
    change = p.detach() - before
    return float((change - change @ basis @ basis.T).norm() / change.norm())


@pytest.mark.parametrize("manifold, side", MANIFOLDS, ids=lambda m: getattr(m, "description", str(m)))
def test_a_manifold_keeps_the_row_space_iff_it_declares_it(manifold, side):
    """The executed change of Muon kept on a manifold stays in the input span iff the manifold declares it (no manifold:
    Muon's own step)."""
    outside = _executed_change_outside_input_span(manifold, side)
    kept = manifold is None or manifold.keeps_row_space
    assert (outside < 1e-10) if kept else (outside > 1e-2), outside


def test_capture_is_certified_only_where_transform_and_manifold_keep_the_row_space():
    """A parameter's capture follows its complete update: Muon off the sphere is certified; on it (HyperP's Muon
    matrices, `Sphere(MUON)`) the retraction leaves the row space, so it states the uncertified capture and the
    attainment that capture no longer entails, and gets no certificate."""
    graph = mlp()
    geometry = param_geometry(graph)
    for optimizer in (MUON, HYPERP, Sphere(MUON), Sphere(MUON, step="raw"), Sphere(MUON, per="row")):
        d = derive_for(graph, optimizer)
        muon = {name for name, p in graph.params.items()
                if p.is_matrix and isinstance(optimizer.transform_for(p, geometry[name]), Orthogonal)}
        on = {name for name in muon if optimizer.manifold_for(graph.params[name], geometry[name]) is not None}
        assert muon, optimizer.name
        assert set(d.capture) == muon - on, optimizer.name
        for name in muon:
            assert (ORTHOGONAL_INPUT_CAPTURE in d.param_stated[name]) == (name not in on), (optimizer.name, name)
            assert (UNCERTIFIED_INPUT_CAPTURE in d.param_stated[name]) == (name in on), (optimizer.name, name)
            assert (ATTAINED_STEP_MAGNITUDE in d.param_stated[name]) == (name in on), (optimizer.name, name)
