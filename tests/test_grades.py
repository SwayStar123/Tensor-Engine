"""Each transform's grade records (`calculus.Transform.output`, ``damping``) against its executed step, and what
`sde.schedule` derives from them."""
import numpy as np
import pytest
import torch

from tensor_engine.calculus import (MOMENTUM, Elementwise, Grafted, Identity, Kronecker, Orthogonal, Rotated,
                                    Transform, executed_transforms, newton_schulz)
from tensor_engine.dual import Dual
from tensor_engine.exponents import ONE, Mono
from tensor_engine.grades import Grade
from tensor_engine.newton_schulz import newton_schulz_polynomial
from tensor_engine.sde import TrainingScale, Undetermined, schedule

TRANSFORMS = executed_transforms() + (Dual(kind="spectral"), Dual(kind="rows"), Dual(kind="sign"),
                                      Grafted(Identity(), Elementwise()))
BETAS = (0.8, 0.95)
C, C_WEIGHT = 4.0, 2.0      # the gradient's and the weight's rescaling


def _run(transform: Transform, c: float, c_weight: float, eps: float, shape=(5, 5)) -> torch.Tensor:
    """The third step on a stream of gradients scaled by c, the weight by c_weight, from a zero state. Square: the
    first gradient's Gram matrices have distinct eigenvalues (`test_a_degenerate_soap_basis_is_not_equivariant`)."""
    torch.manual_seed(5)
    gradients = [torch.randn(*shape, dtype=torch.double) for _ in range(3)]
    weight = c_weight * torch.randn(*shape, dtype=torch.double)
    state = {}
    for t, g in enumerate(gradients, 1):
        out = transform.execute(c * g, state, t, BETAS, eps, weight=weight)
    return out


def _deviation(transform, damping_grade, eps=0.3, shape=(5, 5)) -> float:
    """Relative deviation of the scaled run from c^(output grade) c_weight^(weight grade) times the base run, eps scaled
    by c^``damping_grade``."""
    grade = transform.output.grade
    base = _run(transform, 1.0, 1.0, eps, shape)
    scaled = _run(transform, C, C_WEIGHT, eps * C ** damping_grade, shape)
    expected = C ** float(grade.gradient) * C_WEIGHT ** float(grade.weight) * base
    return float((scaled - expected).abs().max() / expected.abs().max())


@pytest.mark.parametrize("transform", TRANSFORMS, ids=str)
def test_the_executed_step_scales_with_its_derived_grade(transform):
    """Gradient stream x c, weight x c_weight, eps x c^(damping's gradient grade): the step scales by c^(its output's
    gradient grade) c_weight^(weight grade) to float64 roundoff. Where its one eps is added to quantities of different
    grades (`POST_MOMENT_SHARED_DAMPING`), no single scaling of eps keeps it exact, and the output grade holds
    undamped."""
    assert transform.output.homogeneous
    if transform.damping is None:
        assert _deviation(transform, 0) < 1e-10
        return
    grades = {grade.gradient for grade in transform.damping.grades}
    if len(grades) == 1:
        assert _deviation(transform, grades.pop()) < 1e-10
        return
    assert all(_deviation(transform, grade) > 1e-4 for grade in grades)
    assert _deviation(transform, 0, eps=0.0) < 1e-10


def test_a_degenerate_soap_basis_is_not_equivariant():
    """SOAP's basis is grade 0 as the eigenvectors of L + eps I, which are L's, only where eigh's choice is: at a
    refresh on a 4 x 6 gradient R has a 2-dimensional null space whose basis eigh picks by roundoff, so the later
    steps' rotated second moments, and the step, move with eps (exact at eps = 0, where the scaled R is the same
    matrix x c^2)."""
    assert _deviation(Rotated(), 1, shape=(4, 6)) > 1e-3
    assert _deviation(Rotated(), 1, eps=0.0, shape=(4, 6)) < 1e-10


def test_newton_schulz_is_recorded_literally():
    """The raw quintic on a grade-1 seed has terms of grades 1, 3, 5 (and their products over the steps), so the shipped
    polynomial on raw singular values scales by no one power; the shipped iteration normalises its seed: grade 0."""
    raw = newton_schulz(MOMENTUM)
    assert not raw.homogeneous and {1, 3, 5} <= {grade.first for grade in raw.grades}
    assert Orthogonal().output.grade == Grade()
    s = np.linspace(0.02, 0.3, 8)
    powers = np.log(np.abs(newton_schulz_polynomial(C * s) / newton_schulz_polynomial(s))) / np.log(C)
    assert powers.max() - powers.min() > 0.1


@pytest.mark.parametrize("transform", TRANSFORMS, ids=str)
def test_the_claims_exponents_agree_with_the_grades(transform):
    """The entry rule's and the eps rule's gradient exponents (`Chain.noise_powers`) are the output's and the damping's
    gradient grades; a damping shared by quantities of different grades tracks the smallest
    (`POST_MOMENT_SHARED_DAMPING`)."""
    probe = Mono.of(gradient=1)
    assert transform.entry(probe, ONE, ONE).get("gradient") == transform.output.grade.gradient
    eps = transform.eps(probe, ONE, ONE)
    if transform.damping is None:
        assert eps is None
        return
    assert eps.get("gradient") == min(grade.gradient for grade in transform.damping.grades)


SLOW_SCALE = TrainingScale(Mono.of(tokens="-1/2"), axis_ranges=(("batch", 16, 64), ("tokens", 4096, 16384)),
                           mean_noise_ratio=1, epsilon_response="fixed_dominant")


def test_a_dominant_eps_replaces_the_quantities_it_is_added_to():
    """Where eps dominates, the step is its numerator over constants: m for Adam (eps on sqrt(v)), Adafactor's power 2
    (eps on g^2) and Shampoo (eps on L and R) alike, so their schedules agree. Newton-Schulz of m / eps is the raw
    quintic: no one grade, so no rule."""
    transforms = (Elementwise(), Elementwise(power=2), Kronecker())
    assert all(t.output.without(t.damping.states).grade == Grade(first=1) for t in transforms)
    readings = {(r.lr, r.update, r.eps, r.weight_decay) for r in (schedule(t, SLOW_SCALE) for t in transforms)}
    assert len(readings) == 1 and not any(isinstance(x, Undetermined) for x in readings.pop())
    muon = schedule(Orthogonal(memory_class="slow", momentum=0.95), SLOW_SCALE)
    assert isinstance(muon.lr, Undetermined) and "not homogeneous" in muon.lr.reason
