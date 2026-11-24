"""Every `validate` check fires on a planted violation of what it checks, through the shipped path: the registry
covers `assumptions.CHECKS` exactly, and each entry's planted model must be refuted (or, for a check that can only
show its premise, left unconfirmed) at exactly the planted sites."""
import numpy as np
import pytest
import torch

from tensor_engine import ADAM, SHAMPOO, derive_for
from tensor_engine.assumptions import CHECKS, DataLaw
from tensor_engine.model_zoo import models as M
from tensor_engine.primitives import of
from tensor_engine.formats import E4M3
from tensor_engine.torch_model import GraphModel
from tensor_engine.validate import (ShippedModel, block_second_moment, bounded_radial_share, buffers_coincide,
                                    capped_rank_gradient, damping_above_roundoff, dense_gradient_support,
                                    dense_rank_one_factor, fixed_norm_group_entries, full_rank_gradient,
                                    gradient_free_slice, loss_reads_all, norm_eps_dominance, normal_range,
                                    orthogonal_linear_branch, rank_one_gradient, regular_parameter_map,
                                    row_block_saturation, spread_attention, uniform_ids, unreached_parameter,
                                    use_sum_noncancellation)
from tests import test_dense_gradient_support_check as support
from tests import test_exact_base_build_check as exact
from tests import test_first_step_check as first_step
from tests import test_gradient_checks as grad
from tests import test_gradient_spectrum_check as spectrum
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


def _dead_block_slice(monkeypatch):
    return block_second_moment(support._shipped(fused_attention_graph(), base=grad.FUSED_SIZES)), {"b_qkv"}


def _loss_at_the_last_position(monkeypatch):
    support.last_position_only(monkeypatch)
    return loss_reads_all(support._shipped(grad._dense_mlp(), ADAM)), {"W_out"}


def _confined_input(monkeypatch):
    planted = spectrum._shipped(grad._dense_mlp(), SHAMPOO, spectrum.NARROW, edit=spectrum._confined_hidden)
    return full_rank_gradient(planted), {"W_out"}


def _input_frame(monkeypatch):
    framed = {**spectrum.BRANCH, "in": 8}
    return capped_rank_gradient(spectrum._shipped(spectrum._branch(), spectrum.CAP, framed, {"stream": 1})), {"W_a"}


def _two_terms(monkeypatch):
    planted = spectrum._shipped(grad._dense_mlp(), spectrum.RANK_ONE, spectrum.NARROW, batch=2, seq=1)
    return rank_one_gradient(planted), {"W_in", "W_out"}


def _relu_zeros(monkeypatch):
    planted = spectrum._shipped(grad._dense_mlp("relu"), spectrum.BALANCED_ONE, spectrum.WIDE, batch=1, seq=1)
    return dense_rank_one_factor(planted), {"W_in", "W_out"}


def _rank_below_the_branch(monkeypatch):
    planted = spectrum._shipped(fused_attention_graph(), spectrum.LINEAR, grad.FUSED_SIZES)
    return orthogonal_linear_branch(planted), {"W_qkv"}


def _slice_scaled(monkeypatch):
    return row_block_saturation(spectrum.banded(1e-4)), {"W_f"}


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
           "uncorrelated_coordinates": (_copied_coordinates, True),
           "uncorrelated_writes": (uncorrelated.aligned_writes, True),
           "uncorrelated_copy_gradients": (uncorrelated.tied_copies, True),
           "fixed_norm_group_entries": (_one_entry_group, True), "buffers_coincide": (_layer_dependent_buffers, True),
           "unreached_parameter": (_parameter_the_output_reads, True),
           "regular_parameter_map": (_map_flat_at_the_held_constant, True),
           "block_second_moment": (_dead_block_slice, True), "loss_reads_all": (_loss_at_the_last_position, True),
           "full_rank_gradient": (_confined_input, True), "capped_rank_gradient": (_input_frame, True),
           "rank_one_gradient": (_two_terms, True), "dense_rank_one_factor": (_relu_zeros, True),
           # any base build below a^(2K) ~ 2.4e5 refutes it by arithmetic (s_1 / ||G||_F >= r^-1/2)
           "orthogonal_linear_branch": (_rank_below_the_branch, True), "row_block_saturation": (_slice_scaled, True),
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
