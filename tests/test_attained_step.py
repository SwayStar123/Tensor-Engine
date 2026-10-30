"""`attained step magnitude` follows each executed step's damping (`calculus.Transform.needs_attained_step`): stated
for a damped step unless an assumption of its own entails it, for every transform and composition the calculus
executes, and "damped" checked against the executed step."""
import pytest
import torch

import tensor_engine
from tensor_engine import ADAMUON, DUAL, LION, MUON, NORMUON, SGD, SHAMPOO, SOAP, Sphere, derive_for
from tensor_engine.assumptions import ATTAINED_STEP_MAGNITUDE
from tensor_engine.calculus import (ADAM, ORTHOGONAL_INPUT_CAPTURE, Chain, Elementwise, Grafted, Identity, Optimizer,
                                    Orthogonal, Rotated, executed_transforms)
from tensor_engine.dual import Dual
from tensor_engine.model_zoo.models import deep_transformer, mlp
from tensor_engine.param_geometry import param_geometry
from tensor_engine.update_norms import ADAFACTOR, SIGN_INPUT_CAPTURE, UnitRMS

SHIPPED = tuple(v for v in (getattr(tensor_engine, name) for name in tensor_engine.__all__) if isinstance(v, Optimizer))
VARIANTS = executed_transforms()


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
                     "adam_factored_clipped", "ademamix", "mars_adam"}
    assert not needs & undamped


def _walk():
    """(graph, optimizer) for every shipped optimizer and every executed variant on a small MLP, and DUAL on a
    transformer (whose norms give it its sign, spectral and columns kinds)."""
    small = mlp()
    yield from ((small, optimizer) for optimizer in SHIPPED + tuple(Chain(t) for t in VARIANTS))
    yield deep_transformer(biases=True), DUAL


def test_every_executed_step_states_attainment_exactly_when_its_rule_says():
    """Each parameter states `attained step magnitude` iff its selected transform needs it; a damped step that does not
    states an assumption entailing it."""
    seen = set()
    for graph, optimizer in _walk():
        geometry = param_geometry(graph)
        stated = derive_for(graph, optimizer).param_stated
        assert stated, optimizer.name
        for name, assumptions in stated.items():
            transform = optimizer.transform_for(graph.params[name], geometry[name])
            needs = transform.needs_attained_step
            assert (ATTAINED_STEP_MAGNITUDE in assumptions) == needs, (optimizer.name, name)
            if transform.damping_homogeneity is not None and not needs:
                assert any(ATTAINED_STEP_MAGNITUDE in s.entails for s in assumptions), (optimizer.name, name)
            seen.add(needs)
    assert seen == {True, False}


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
    gen = torch.Generator().manual_seed(0)
    gradients = [torch.randn(8, 6, generator=gen, dtype=torch.float64) for _ in range(2)]
    weight = torch.randn(8, 6, generator=gen, dtype=torch.float64)

    def step(scale, eps):
        state = {}
        for t, g in enumerate(gradients, 1):
            u = transform.execute(scale * g, state, t, (0.9, 0.99), eps, weight=weight)
        return u

    degree = float(sum(transform.output_homogeneity))
    reference = step(1.0, 1e-8)
    if transform.damping_homogeneity is None:
        assert torch.equal(step(1.0, 1e3), reference)
        for scale in (2.0 ** -40, 2.0 ** 40):
            assert torch.equal(step(scale, 1e-8), scale ** degree * reference)
        return
    assert (step(1.0, 1e3) - reference).norm() > 1e-2 * reference.norm()
    if sum(transform.damping_homogeneity) > 0:
        scale = 2.0 ** -40
        expected = scale ** degree * reference
        assert (step(scale, 1e-8) - expected).norm() > 1e-2 * expected.norm()


def test_attainment_follows_the_damping_through_wrappers_and_grafts():
    """A wrapper needs it if its inner or its own damping does, and only its own assumptions discharge it; a graft if
    either part does (the norm sizes the step, the direction shapes it). Normalising afterwards (sphere, update RMS)
    does not discharge it. Defined for every composition: a graft the rules reject (mixed damping scales) and a graft
    part's entailing assumption, which covers that part only, do not leak through a wrapper."""
    small = mlp()
    every = set(small.params)
    vectors = {name for name, p in small.params.items() if not p.is_matrix}
    for optimizer in (ADAM, ADAFACTOR, SHAMPOO, SOAP, NORMUON, ADAMUON, Sphere(ADAM)):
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
                            (Grafted(Orthogonal(), Identity()), vectors),
                            (Grafted(Identity(), Orthogonal()), set())):
        for optimizer in (Chain(graft), Chain(UnitRMS(graft, by="actual"), "rms")):
            assert _attained(small, optimizer) == attained, optimizer.name
    columns = Grafted(Orthogonal(), Dual(kind="columns"))
    assert ORTHOGONAL_INPUT_CAPTURE in UnitRMS(columns).assumes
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


def test_sign_muon_states_its_own_capture():
    """Newton-Schulz of Sign(M) is not certified by the capture rules (Sign's rows leave the input span): AdaMuon's
    matrices state `SIGN_INPUT_CAPTURE` (which entails attainment of its own Newton-Schulz damping), not Muon's capture,
    and get no capture certificate; NorMuon's row rescaling keeps Muon's."""
    graph = mlp()
    adamuon, normuon = derive_for(graph, ADAMUON), derive_for(graph, NORMUON)
    matrices = {name for name, p in graph.params.items() if p.is_matrix}
    for name in matrices:
        assert SIGN_INPUT_CAPTURE in adamuon.param_stated[name]
        assert ORTHOGONAL_INPUT_CAPTURE not in adamuon.param_stated[name]
        assert ORTHOGONAL_INPUT_CAPTURE in normuon.param_stated[name]
    assert ATTAINED_STEP_MAGNITUDE in SIGN_INPUT_CAPTURE.entails
    assert adamuon.capture == {} and set(normuon.capture) == matrices
