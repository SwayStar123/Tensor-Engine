"""HyperP's normalised sphere step at a dominant mean (`experiments.sphere_mean_dominant`).

The engine derives Muon's B/D rule on the sphere and leaves the run-long condition unchecked: a retracting manifold
needs a surrogate on that manifold (P125 Q3), which the flat recursion is not. The sphere quadratic, the validation
target for that surrogate, starts on the target's sphere at the declared angle with the declared tangent force."""
import dataclasses
import math

import pytest
import torch

from experiments.fuzz.quadratic import GRAPH
from experiments.muon_mean_dominant import BASE, BETAS, PATHS
from experiments.sphere_mean_dominant import SETUPS
from tensor_engine import Mono, derive_for, parameterize
from tensor_engine.calculus import Manifold, Stiefel
from tensor_engine.run_dominance import RUN_LONG_DOMINANCE, rule_condition
from tensor_engine.sde import CertificateStatus, Exposure, TrainingScale

SETUP = SETUPS["newton_schulz flat 32x32 ratio 4"]


def test_the_sphere_derives_the_rule_and_leaves_the_run_long_condition_unchecked():
    """At a dominant mean (the golden's box) `sde.schedule` derives lr ~ B/D on the sphere, its run-long condition
    unchecked for want of a surrogate on the manifold though the angle is declared; every renormalising manifold is
    refused, naming it."""
    training = TrainingScale(Mono.of(tokens="-1/2"), axis_ranges=(("batch", 16, 64), ("tokens", 4096, 16384)),
                             mean_noise_ratio=100, start_angle=SETUP.quad.angle)
    rule = parameterize(derive_for(GRAPH, SETUP.optimizer), SETUP.optimizer, training=training,
                        base_betas=BETAS)["W_out"]
    assert (rule.lr.get("batch"), rule.lr.get("tokens")) == (1, -1)
    status = {s.name: s for s in rule.response_status}[RUN_LONG_DOMINANCE.name]
    assert status.status is CertificateStatus.UNCHECKED and "surrogate on that manifold" in status.reading
    for manifold in (Manifold(), Manifold(per="row"), Manifold(step="raw"), Manifold(step="tangent"), Stiefel()):
        refused = rule_condition(dataclasses.replace(SETUP.data, manifold=manifold), training, BETAS, Exposure())
        assert refused.holds is None and manifold.description in refused.reading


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

