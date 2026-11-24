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
from tensor_engine.torch_model import GraphModel
from tensor_engine.validate import (ShippedModel, bounded_radial_share, buffers_coincide, dense_gradient_support,
                                    fixed_norm_group_entries, norm_eps_dominance, regular_parameter_map,
                                    spread_attention, uniform_ids, unreached_parameter, use_sum_noncancellation)
from tests import test_exact_base_build_check as exact
from tests import test_gradient_checks as grad
from tests import test_init_uncorrelated_check as uncorrelated
from tests import test_input_maps_check as maps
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


def _copied_coordinates(monkeypatch):
    return uncorrelated.copied_coordinates()


def _one_entry_group(monkeypatch):
    model = ShippedModel(derive_for(exact.undeclared_group_graph("rms"), ADAM), ADAM, {"d": 1}, {})
    return fixed_norm_group_entries(model), {"norm"}


def _layer_dependent_buffers(monkeypatch):
    executed = GraphModel.fixed_buffer
    monkeypatch.setattr(GraphModel, "fixed_buffer", lambda self, name, layer: executed(self, name, layer) + layer)
    return buffers_coincide(exact._shipped_buffers(exact.ONES)), {"res_c"}


def _parameter_the_output_reads(monkeypatch):
    return unreached_parameter(exact.side_module(reads=True)), {"side.weight"}


def _map_flat_at_the_held_constant(monkeypatch):
    return regular_parameter_map(maps.mapped(lambda g: torch.cos(g - 1), 0.0)[1]), {"mul"}


# check -> (monkeypatch -> (its reading of the planted model, the planted sites)), and whether it can refute
PLANTED = {"norm_eps_dominance": (_eps_above_the_moment, True), "dense_gradient_support": (_structural_zero, True),
           "bounded_radial_share": (_magnitude_only_consumer, True), "uniform_ids": (_zipf_tokens, True),
           "spread_attention": (_query_init_scaled_up, True),
           "use_sum_noncancellation": (_odd_activation_cancels, False),     # shows alignment; cancelling is partial
           "uncorrelated_coordinates": (_copied_coordinates, True),
           "uncorrelated_writes": (uncorrelated.aligned_writes, True),
           "uncorrelated_copy_gradients": (uncorrelated.tied_copies, True),
           "fixed_norm_group_entries": (_one_entry_group, True), "buffers_coincide": (_layer_dependent_buffers, True),
           "unreached_parameter": (_parameter_the_output_reads, True),
           "regular_parameter_map": (_map_flat_at_the_held_constant, True)}


def test_every_check_has_a_planted_violation():
    assert set(PLANTED) == set(CHECKS)


@pytest.mark.parametrize("check", sorted(PLANTED))
def test_each_check_fires_on_its_planted_violation(check, monkeypatch):
    planted, refutes = PLANTED[check]
    reading, sites = planted(monkeypatch)
    assert not reading.confirmed
    assert set(reading.refuted if refutes else reading.partial) == sites
