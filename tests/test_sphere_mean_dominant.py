"""HyperP's normalised sphere step at a dominant mean (`experiments.sphere_mean_dominant`).

The engine derives Muon's B/D rule on the sphere and leaves the run-long condition unchecked: any retracting
constraint needs a surrogate on its set (the sphere's: P125 Q3), which the flat recursion is not. The sphere
quadratic, that surrogate's validation target, starts on the target's sphere at the declared angle and tangent force."""
import math

import pytest
import torch

from experiments.fuzz.quadratic import GRAPH
from experiments.muon_mean_dominant import BASE, BETAS, CHAINS, PATHS
from experiments.sphere_mean_dominant import SETUPS, SMALL_LR, move_per_lr
from tensor_engine import Mono, derive_for, parameterize
from tensor_engine.calculus import Assignment, Manifold, SpectralBall, Stiefel
from tensor_engine.newton_schulz import Orthogonaliser
from tensor_engine.run_dominance import RUN_LONG_DOMINANCE, rule_condition
from tensor_engine.sde import CertificateStatus, Exposure, TrainingScale

SETUP = SETUPS["newton_schulz flat 32x32 ratio 4"]
TRAINING = TrainingScale(Mono.of(tokens="-1/2"), axis_ranges=(("batch", 16, 64), ("tokens", 4096, 16384)),
                         mean_noise_ratio=100, start_angle=SETUP.quad.angle)


def test_the_sphere_derives_the_rule_and_leaves_the_run_long_condition_unchecked():
    """At a dominant mean (the golden's box) `sde.schedule` derives lr ~ B/D on the sphere, its run-long condition
    unchecked for want of a surrogate on the constraint set."""
    rule = parameterize(derive_for(GRAPH, SETUP.optimizer), SETUP.optimizer, training=TRAINING,
                        base_betas=BETAS)["W_out"]
    assert (rule.lr.get("batch"), rule.lr.get("tokens")) == (1, -1)
    status = {s.name: s for s in rule.response_status}[RUN_LONG_DOMINANCE.name]
    assert status.status is CertificateStatus.UNCHECKED and "surrogate on that constraint set" in status.reading


@pytest.mark.parametrize("constraint", [Manifold(), Manifold(per="row"), Manifold(step="raw"),
                                        Manifold(step="tangent"), Stiefel(), SpectralBall()], ids=str)
def test_every_constraint_leaves_the_run_long_condition_unread(constraint):
    """Whatever retracts the step, renormalising its readout or not (a raw sphere step, a spectral-norm clip), the
    engine's own rule data refuses the flat recursion, naming the constraint."""
    optimizer = Assignment([(lambda *_: True, CHAINS[Orthogonaliser.NEWTON_SCHULZ], constraint)], "constrained")
    r = derive_for(GRAPH, optimizer).params["W_out"]
    refused = rule_condition(optimizer.rule_data_for(r.param, r.geometry), TRAINING, BETAS, Exposure())
    assert refused.holds is None and constraint.description in refused.reading


def test_the_sphere_step_moves_lr_per_entry_along_the_tangent():
    """At a small lr the normalised sphere step moves lr R / sqrt(nm) = lr per entry, of which the retraction keeps the
    tangent share cos(theta_0 / 2) (the force's angle to the tangent plane), times 1 + lr sin(theta_0 / 2) from the
    rescale to R, to O(lr^2): the scale the sphere setup's optimum search is centred on (`move_per_lr`)."""
    lr, angle = SETUP.rendered.group["lr"], SETUP.quad.angle
    expected = lr * math.cos(angle / 2) * (1 + lr * SMALL_LR * math.sin(angle / 2))
    assert move_per_lr(SETUP) == pytest.approx(expected, rel=SMALL_LR ** 2)


@pytest.mark.parametrize("name", sorted(SETUPS))
def test_the_sphere_quadratic_starts_at_the_declared_angle_and_force(name):
    """W0 lies on W*'s sphere at the declared angle, the force's tangent part at W0 has RMS the declared ratio, and
    the force stays flat (equal singular values) at W0."""
    quad = SETUPS[name].quad
    star, start = quad.target(), quad.target() + quad.offset(1.0)
    assert float(start.norm()) == pytest.approx(float(star.norm()), rel=1e-12)
    assert math.acos(float((start * star).sum() / star.square().sum())) == pytest.approx(quad.angle, rel=1e-9)
    assert quad.training((BASE, *PATHS["fixed_batch"]), BASE).start_angle == quad.angle
    force = quad.curvature(1.0) * (start - star)
    tangent = force - (force * start).sum() / start.square().sum() * start
    assert float(tangent.square().mean().sqrt()) == pytest.approx(quad.ratio, rel=1e-12)
    singular = torch.linalg.svdvals(force)
    assert float(singular.max() / singular.min()) == pytest.approx(1.0, abs=1e-9)

