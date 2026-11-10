"""Each transform's grade records (`calculus.Transform.output`, ``damping``) against its executed step, and what
`sde.schedule` derives from them.

The executed checks scale the whole gradient stream, so they check each record's gradient grade (first + second) and
its weight grade, not the first / second split `sde` reads: the moments of one stream move together. The split is
checked where a dominant eps reads it (`test_a_dominant_eps_reads_the_numerator`)."""
import numpy as np
import pytest
import torch

from tensor_engine.calculus import (MOMENTUM, SHARED_DAMPING, Chain, Elementwise, Grafted, Identity, Kronecker,
                                    Manifold, Orthogonal, Rotated, Transform, executed_transforms)
from tensor_engine.model_zoo.models import mlp
from tensor_engine.solve import derive_for
from tensor_engine.dual import Dual
from tensor_engine.exponents import ONE, Mono
from tensor_engine.grades import Grade
from tensor_engine.newton_schulz import Orthogonaliser, newton_schulz_polynomial
from tensor_engine.sde import TrainingScale, Undetermined, parameter_schedules, schedule
from tensor_engine.torch_optim import EngineOptimizer
from tensor_engine.update_norms import NORMUON_STEP, Clipped, UnitRMS

TRANSFORMS = executed_transforms() + (
    Dual(kind="spectral"), Dual(kind="rows"), Dual(kind="sign"), Grafted(Identity(), Elementwise()),
    Grafted(Elementwise(), Identity()), UnitRMS(Identity(memory_class="fixed"), by="actual"),
    Orthogonal(orthogonaliser="exact_polar"))
BETAS = (0.8, 0.95)
C, C_WEIGHT = 4.0, 2.0      # the gradient's and the weight's rescaling


def _square() -> list[torch.Tensor]:
    """Gram matrices of distinct eigenvalues."""
    generator = torch.Generator().manual_seed(5)
    return [torch.randn(5, 5, generator=generator, dtype=torch.double) for _ in range(3)]


def _row_space() -> list[torch.Tensor]:
    """Non-square, in one row space: degenerate null spaces no gradient reaches (`DEGENERATE_EIGENBASIS`)."""
    generator = torch.Generator().manual_seed(5)
    rows = torch.randn(4, 6, generator=generator, dtype=torch.double)
    return [torch.randn(4, 4, generator=generator, dtype=torch.double) @ rows for _ in range(3)]


def _independent() -> list[torch.Tensor]:
    """Non-square and independent: later gradients reach the first one's null space."""
    generator = torch.Generator().manual_seed(8)
    return [torch.randn(4, 6, generator=generator, dtype=torch.double) for _ in range(3)]


STREAMS = {"square": _square, "row_space": _row_space}


def _run(transform: Transform, gradients, c: float, c_weight: float, eps: float) -> torch.Tensor:
    """The last step on ``gradients`` scaled by c, the weight by c_weight, from a zero state."""
    weight = c_weight * torch.randn(*gradients[0].shape, generator=torch.Generator().manual_seed(6),
                                    dtype=torch.double)
    state = {}
    for t, g in enumerate(gradients, 1):
        out = transform.execute(c * g, state, t, BETAS, eps, weight=weight)
    return out


def _deviation(transform, damping_grade, gradients, eps=0.3) -> float:
    """Relative deviation of the scaled run from c^(output grade) c_weight^(weight grade) times the base run, eps scaled
    by c^``damping_grade``."""
    grade = transform.output.grade
    base = _run(transform, gradients, 1.0, 1.0, eps)
    scaled = _run(transform, gradients, C, C_WEIGHT, eps * C ** damping_grade)
    expected = C ** float(grade.gradient) * C_WEIGHT ** float(grade.weight) * base
    return float((scaled - expected).abs().max() / expected.abs().max())


def _damping_grades(damping) -> set:
    return {grade.gradient for quantity in damping for grade in quantity.grades}


@pytest.mark.parametrize("stream", STREAMS)
@pytest.mark.parametrize("transform", TRANSFORMS, ids=str)
def test_the_executed_step_scales_with_its_derived_grade(transform, stream):
    """Gradient stream x c, weight x c_weight, eps x c^(damping's gradient grade): the step scales by c^(its output's
    gradient grade) c_weight^(weight grade) to float64 roundoff. Where its one eps is added to quantities of different
    grades (`SHARED_DAMPING`), no single scaling of eps keeps it exact, and the output grade holds
    undamped."""
    gradients = STREAMS[stream]()
    assert transform.output.homogeneous
    if transform.damping is None:
        assert _deviation(transform, 0, gradients) < 1e-10
        return
    grades = _damping_grades(transform.damping)
    if len(grades) == 1:
        assert _deviation(transform, grades.pop(), gradients) < 1e-10
        return
    assert all(_deviation(transform, grade, gradients) > 1e-4 for grade in grades)
    assert _deviation(transform, 0, gradients, eps=0.0) < 1e-10


def test_a_clip_keeps_its_inner_grade_where_it_does_not_bind():
    """`UPDATE_CLIPPING`: the clipped step is recorded as its inner's; exact while the clip binds in neither run (RMS(U)
    below d), and not where it binds (SGD's step of RMS ~1 at d = 1)."""
    clipped = Clipped(Identity())
    assert clipped.output.grade == Grade(first=1)
    assert _deviation(clipped, 0, [1e-3 * g for g in _square()]) < 1e-10
    assert _deviation(clipped, 0, _square()) > 1e-2


def _rotated_null_space(gradients) -> float:
    """SOAP's step with its first refresh's right basis as eigh returns it, against the same basis with the pair of
    null-space eigenvectors rotated by 45 degrees (another eigenbasis of the same R + eps I): relative difference."""
    transform = Rotated()
    outputs = []
    for rotate in (False, True):
        state = {}
        for t, g in enumerate(gradients, 1):
            if t == 2 and rotate:
                basis = state["QR"].clone()
                first, second = basis[:, 0].clone(), basis[:, 1].clone()      # eigh's ascending order: the null space
                basis[:, 0], basis[:, 1] = (first + second) / 2 ** 0.5, (first - second) / 2 ** 0.5
                state["QR"] = basis
            out = transform.execute(g, state, t, BETAS, 0.3)
        outputs.append(out)
    return float((outputs[0] - outputs[1]).abs().max() / outputs[0].abs().max())


def test_a_degenerate_soap_basis_moves_the_step_only_where_a_gradient_reaches_it():
    """`DEGENERATE_EIGENBASIS`'s mechanism, without LAPACK's roundoff: at the first refresh on a 4 x 6 gradient R has a
    2-dimensional null space; another basis of it changes the later steps when their gradients reach it, and nothing
    when they stay in the first one's row space."""
    assert _rotated_null_space(_row_space()) < 1e-10
    assert _rotated_null_space(_independent()) > 1e-3


MANIFOLD_CASES = [(Elementwise(), "normalized"), (Orthogonal(), "normalized"), (Identity(), "normalized"),
                  (Orthogonal(), "tangent"), (Elementwise(damped=False), "tangent")]


@pytest.mark.parametrize("transform, step", MANIFOLD_CASES, ids=str)
def test_a_manifold_step_scales_with_its_derived_grade(transform, step):
    """`Manifold.output` through `EngineOptimizer`: the weight's change over three steps on its init sphere scales by
    c^(gradient grade) c_weight^(weight grade) (normalized: lr ||W|| u / ||u||, weight grade 1). A tangent step is
    rescaled by the gradient only: its retraction to the radius is no multiple of its unit step."""
    manifold = Manifold(step=step)
    grade = manifold.output(transform.output).grade
    damping = manifold.damping(transform.damping)
    c_weight = C_WEIGHT if step == "normalized" else 1.0

    def change(c, w):
        weight = torch.nn.Parameter(w * torch.randn(5, 5, generator=torch.Generator().manual_seed(6),
                                                    dtype=torch.double))
        start = weight.detach().clone()
        group = {"name": "probe", "params": [weight], "lr": 0.05, "betas": BETAS, "transform": transform,
                 "sphere": True, "step": step}
        if damping is not None:
            (exponent,) = _damping_grades(damping)
            group["eps"] = 0.3 * c ** exponent
        optimizer = EngineOptimizer([group])
        for g in _square():
            weight.grad = c * g
            optimizer.step()
        return weight.detach() - start

    base, scaled = change(1.0, 1.0), change(C, c_weight)
    expected = C ** float(grade.gradient) * c_weight ** float(grade.weight) * base
    assert float((scaled - expected).abs().max() / expected.abs().max()) < 1e-9


def test_newton_schulz_is_recorded_literally():
    """The raw quintic on a grade-1 seed has terms of grades 1, 3, 5 (and their products over the steps), so the shipped
    polynomial on raw singular values scales by no one power; the shipped iteration normalises its seed: grade 0."""
    raw = Orthogonaliser.NEWTON_SCHULZ.rules.record(MOMENTUM)
    assert not raw.homogeneous and {1, 3, 5} <= {grade.first for grade in raw.grades}
    assert Orthogonal().output.grade == Grade()
    exact = Orthogonal(orthogonaliser="exact_polar")
    assert exact.output.grade == Grade() and exact.damping is None      # P(c M) = P(M): grade 0, eps inert
    s = np.linspace(0.02, 0.3, 8)
    powers = np.log(np.abs(newton_schulz_polynomial(C * s) / newton_schulz_polynomial(s))) / np.log(C)
    assert powers.max() - powers.min() > 0.1


@pytest.mark.parametrize("transform", TRANSFORMS, ids=str)
def test_the_claims_exponents_agree_with_the_grades(transform):
    """The entry rule's and the eps rule's gradient exponents (`Chain.noise_powers`) are the output's and the damping's
    gradient grades; a damping shared by quantities of different grades tracks the smallest
    (`SHARED_DAMPING`)."""
    probe = Mono.of(gradient=1)
    assert transform.entry(probe, ONE, ONE).get("gradient") == transform.output.grade.gradient
    eps = transform.eps(probe, ONE, ONE)
    if transform.damping is None:
        assert eps is None
        return
    assert eps.get("gradient") == min(_damping_grades(transform.damping))


RANGES = (("batch", 16, 64), ("tokens", 4096, 16384))
DOMINANT = TrainingScale(Mono.of(tokens="-1/2"), axis_ranges=RANGES, mean_noise_ratio=1,
                         epsilon_response="fixed_dominant")


DOMINATED = [Elementwise(), Elementwise(power=2), Kronecker(), Rotated(), Orthogonal(memory_class="slow"),
             Grafted(Identity(), Elementwise()), Grafted(Elementwise(), Identity()),
             Grafted(Orthogonal(memory_class="slow"), Elementwise())]


@pytest.mark.parametrize("transform", DOMINATED, ids=str)
def test_a_dominant_eps_reads_the_numerator(transform):
    """Where eps dominates the quantities it is added to, the step is its numerator over constants: m (first-moment
    grade 1) for Adam (eps on sqrt(v)), eps on g^2, Shampoo's L + eps I, a graft's either part, and Newton-Schulz,
    whose seed m / (||M|| + eps) is then small, so its linear term a^K m / eps leads. Their lr and step RMS are those
    of the undamped step of grade 1 on the same first-moment filter: Adam's numerator m (bias-corrected), SGD's
    heavy ball otherwise (an uncorrected filter's gain, `sde._filter_gain`)."""
    assert transform.output.without(transform.damping).grade == Grade(first=1)
    reference = schedule(Elementwise() if transform.bias_corrected else Identity(), DOMINANT)
    reading = schedule(transform, DOMINANT)
    assert not isinstance(reading.lr, Undetermined) and reading.eps == Mono()
    assert (reading.lr, reading.update) == (reference.lr, reference.update)


@pytest.mark.parametrize("transform", DOMINATED, ids=str)
def test_a_derived_parameter_reads_its_resolved_transforms_records(transform):
    """Through `parameter_schedules` the matrix's transform is resolved per parameter (a new object), and its step and
    damped quantities are read off that one object (`Optimizer.records_for`): the dominant-eps reading is the
    transform's own."""
    chain = Chain(transform)
    reading = parameter_schedules(derive_for(mlp(), chain), chain, DOMINANT)["W_h1"]
    direct = schedule(transform, DOMINANT)
    assert not isinstance(reading.lr, Undetermined)
    assert (reading.lr, reading.update, reading.eps) == (direct.lr, direct.update, direct.eps)


def test_a_shared_eps_tracks_the_smallest_quantity():
    """NorMuon's one eps is added to ||M||_F (grade 1) and sqrt(V) (grade 0); on fixed memory the first moment's
    filtered scale is b, below 1 on every ray here, so eps takes it, under `SHARED_DAMPING`."""
    scale = TrainingScale(Mono.of(tokens="-1/2"), axis_ranges=RANGES, mean_noise_ratio=1, stationary_response="centred")
    reading = schedule(NORMUON_STEP, scale)
    _, b, _, error = scale.moments()
    assert error is None and Mono().le(b) is False and b.le(Mono())
    assert SHARED_DAMPING in reading.assumes and reading.eps == b


SINGLY_DAMPED = [t for t in TRANSFORMS if t.executable and t.damping is not None and len(t.damping) == 1
                 and len(t.output.powers_of(t.damping[0])) == 1]


@pytest.mark.parametrize("transform", SINGLY_DAMPED, ids=str)
def test_a_step_reads_its_damped_quantity_at_its_power(transform):
    """`Expression.powers_of`: where eps dominates the one quantity it is added to, the step scales as eps to the
    step's power of that quantity (0: a renormalised step does not read it)."""
    (power,) = transform.output.powers_of(transform.damping[0])
    steps = [_run(transform, _square(), 1.0, 1.0, eps).square().mean().sqrt().item() for eps in (1e6, 1e8)]
    assert abs(np.log(steps[1] / steps[0]) / np.log(100) - float(power)) < 0.02
