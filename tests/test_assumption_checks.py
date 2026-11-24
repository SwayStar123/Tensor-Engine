"""Every `validate` check fires on a planted violation of what it checks, through the shipped path: the registry
covers `assumptions.CHECKS` exactly, and each entry's planted model must be refuted (or, for a check that can only
show its premise, left unconfirmed) at exactly the planted sites."""
import numpy as np
import pytest
import torch

from tensor_engine import ADAM, derive_for
from tensor_engine.assumptions import CHECKS, DataLaw
from tensor_engine.model_zoo import models as M
from tensor_engine.primitives import of
from tensor_engine.formats import E4M3
from tensor_engine.validate import (ShippedModel, bounded_radial_share, damping_above_roundoff, dense_gradient_support,
                                    gradient_free_slice, norm_eps_dominance, normal_range, spread_attention, uniform_ids,
                                    use_sum_noncancellation)
from tests import test_first_step_check as first_step
from tests import test_gradient_checks as grad
from tests import test_norm_eps_dominance as eps
from tests import test_use_sum_noncancellation as use_sum
from tests.derivation_grid import BASE
from tests.test_liveness import fused_attention_graph


def _eps_above_the_moment(monkeypatch):
    return norm_eps_dominance(eps._shipped(eps._norm_mlp("rms", 1e3), eps.NORM_MLP, batch=4, seq=4)), {"norm"}


def _structural_zero(monkeypatch):
    return dense_gradient_support(grad._shipped(fused_attention_graph(), grad.FUSED_SIZES)), {"b_qkv"}


def _magnitude_only_consumer(monkeypatch):
    planted = grad._shipped(grad._dense_mlp(radial=True), grad.MLP, edit=grad._columns_equal)
    return bounded_radial_share(planted), {"norm"}


def _zipf_tokens(monkeypatch):
    law = np.arange(1, BASE["vocab"] + 1) ** -1.2
    data = DataLaw(tokens=tuple(map(float, law / law.sum())))
    return uniform_ids(ShippedModel(derive_for(M.transformer(), ADAM), ADAM, BASE, {}, data=data,
                                    inputs_are_data=True)), {"embed"}


def _query_init_scaled_up(monkeypatch):
    model = ShippedModel(derive_for(M.transformer(), ADAM), ADAM, BASE, {}, inputs_are_data=True)
    linear = type(of(next(op for op in model.derivation.graph.ops if op.output.name == "W_q0")))
    init = linear.init
    monkeypatch.setattr(linear, "init", lambda self, op, shape, scale, ctx:
                        init(self, op, shape, scale, ctx) * (4.0 if op.param.name == "W_q0" else 1.0))
    return spread_attention(model), {"probs0", "attn0"}


def _odd_activation_cancels(monkeypatch):
    return use_sum_noncancellation(use_sum._shipped("tanh")), {"W_in", "W_out"}


def _float32_eigenbasis(monkeypatch):
    return damping_above_roundoff(first_step.soap_mlp(), dtype=torch.float32), first_step.MATRICES


def _e4m3_overflow(monkeypatch):
    model, noise = first_step.adam_mlp(E4M3, base_lr=1e3)
    return normal_range(model, noise), set(noise)


def _decayed_detached_slice(monkeypatch):
    return gradient_free_slice(first_step.detached(ADAM, module=False, base_weight_decay=0.1)), {"qkv.weight"}


# check -> (monkeypatch -> (its reading of the planted model, the planted sites)), and whether it can refute
PLANTED = {"norm_eps_dominance": (_eps_above_the_moment, True), "dense_gradient_support": (_structural_zero, True),
           "bounded_radial_share": (_magnitude_only_consumer, True), "uniform_ids": (_zipf_tokens, True),
           "spread_attention": (_query_init_scaled_up, True),
           "use_sum_noncancellation": (_odd_activation_cancels, False),     # shows alignment; cancelling is partial
           "damping_above_roundoff": (_float32_eigenbasis, True), "normal_range": (_e4m3_overflow, True),
           "gradient_free_slice": (_decayed_detached_slice, True)}


def test_every_check_has_a_planted_violation():
    assert set(PLANTED) == set(CHECKS)


@pytest.mark.parametrize("check", sorted(PLANTED))
def test_each_check_fires_on_its_planted_violation(check, monkeypatch):
    planted, refutes = PLANTED[check]
    reading, sites = planted(monkeypatch)
    assert not reading.confirmed
    assert set(reading.refuted if refutes else reading.partial) == sites
