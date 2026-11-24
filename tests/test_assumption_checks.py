"""Every `validate` check fires on a planted violation of what it checks, through the shipped path, and passes a clean
control: the registry covers `assumptions.CHECKS` exactly; each entry's planted model must be refuted (or, for a check
that can only show its premise, left unconfirmed) at exactly the planted sites, and its clean model confirmed with
every clean site read, so a check that always refutes (or never confirms) fails here."""
from fractions import Fraction

import numpy as np
import pytest
import torch

from tensor_engine import ADAM, SHAMPOO, Sphere, derive_for, validate
from tensor_engine.assumptions import CHECKS, DataLaw
from tensor_engine.formats import BF16, E4M3
from tensor_engine.model_zoo import models as M
from tensor_engine.primitives import of
from tensor_engine.torch_model import GraphModel
from tensor_engine.validate import (ShippedModel, block_second_moment, bounded_radial_share, buffers_coincide,
                                    capped_rank_gradient, damping_above_roundoff, dense_gradient_support,
                                    dense_rank_one_factor, fixed_norm_group_entries, full_rank_gradient,
                                    gradient_free_slice, loss_invariant_slice, loss_reads_all, norm_eps_dominance,
                                    normal_range, orthogonal_linear_branch, rank_one_gradient, regular_parameter_map,
                                    row_block_saturation, spread_attention, uncorrelated_coordinates,
                                    uncorrelated_copy_gradients, uncorrelated_writes, uniform_ids, unreached_parameter,
                                    use_sum_noncancellation)
from tests import test_dense_gradient_support_check as support
from tests import test_exact_base_build_check as exact
from tests import test_first_step_check as first_step
from tests import test_gradient_checks as grad
from tests import test_gradient_spectrum_check as spectrum
from tests import test_init_uncorrelated_check as uncorrelated
from tests import test_input_maps_check as maps
from tests import test_norm_eps_dominance as eps
from tests import test_structural_premise_checks as premises
from tests import test_uncorrelated_terms_check as terms
from tests import test_use_sum_noncancellation as use_sum
from tests.derivation_grid import BASE
from tests.test_liveness import fused_attention_graph


def _norm_eps(value):
    return lambda monkeypatch: (norm_eps_dominance(eps._shipped(eps._norm_mlp("rms", value), eps.NORM_MLP, batch=4,
                                                                seq=4)), {"norm"})


def _structural_zero(monkeypatch):
    """A fused map's unread fourth part: dead in both W_qkv and b_qkv, rows no slice reads, so none derived dead."""
    graph = fused_attention_graph(parts=4)
    return dense_gradient_support(grad._shipped(graph, {**grad.FUSED_SIZES, "fused": 16})), {"W_qkv", "b_qkv"}


def _invariant_slice(rows):
    """The fused qkv bias's derived dead rows (its key third), or ``rows`` planted in their place."""
    def reading(monkeypatch):
        model = grad._shipped(fused_attention_graph(), grad.FUSED_SIZES)
        if rows is not None:
            model.derivation.dead_rows = {"b_qkv": rows}
        return loss_invariant_slice(model), {"b_qkv"}
    return reading


def _dense_support(monkeypatch):
    return dense_gradient_support(grad._shipped(grad._dense_mlp(), grad.MLP)), {"W_in", "W_out"}


def _radial(edit):
    return lambda monkeypatch: (bounded_radial_share(grad._shipped(grad._dense_mlp(radial=True), grad.MLP,
                                                                   edit=edit)), {"norm"})


def _ids(data):
    return lambda monkeypatch: (uniform_ids(ShippedModel(derive_for(M.transformer(), ADAM), ADAM, BASE, {},
                                                         data=data, inputs_are_data=True)), {"embed"})


def _zipf() -> DataLaw:
    law = np.arange(1, BASE["vocab"] + 1) ** -1.2
    return DataLaw(tokens=tuple(map(float, law / law.sum())))


def _query_init(factor: float):
    def read(monkeypatch):
        model = ShippedModel(derive_for(M.transformer(), ADAM), ADAM, BASE, {}, inputs_are_data=True)
        linear = type(of(next(op for op in model.derivation.graph.ops if op.output.name == "W_q0")))
        init = linear.init
        monkeypatch.setattr(linear, "init", lambda self, op, shape, scale, ctx:
                            init(self, op, shape, scale, ctx) * (factor if op.param.name == "W_q0" else 1.0))
        return spread_attention(model), {"probs0", "attn0"}
    return read


def _activation(act):
    return lambda monkeypatch: (use_sum_noncancellation(use_sum._shipped(act)), {"W_in", "W_out"})


def _rotated_coordinates(monkeypatch):
    model = uncorrelated._shipped(M.deep_transformer(modern=True))
    return uncorrelated_coordinates(model), uncorrelated._sites(model.derivation, uncorrelated_coordinates)


def _random_writes(monkeypatch):
    model = uncorrelated._shipped(M.prenorm_mlp_stack(stream="normalized"), uncorrelated.STACK_BASE)
    return uncorrelated_writes(model), {"res"}


def _separated_copies(monkeypatch):
    model = ShippedModel(derive_for(uncorrelated._differing_copies(), ADAM), ADAM, inputs_are_data=True)
    return uncorrelated_copy_gradients(model), {"w"}


def _group(size):
    return lambda monkeypatch: (fixed_norm_group_entries(ShippedModel(derive_for(exact.undeclared_group_graph("rms"),
                                                                                 ADAM), ADAM, {"d": size}, {})),
                                {"norm"})


def _buffers(layer_dependent):
    def read(monkeypatch):
        if layer_dependent:
            executed = GraphModel.fixed_buffer
            monkeypatch.setattr(GraphModel, "fixed_buffer",
                                lambda self, name, layer: executed(self, name, layer) + layer)
        return buffers_coincide(exact._shipped_buffers(exact.ONES)), {"res_c"}
    return read


def _side(reads):
    return lambda monkeypatch: (unreached_parameter(exact.side_module(reads=reads)), {"side.weight"})


def _map(f):
    return lambda monkeypatch: (regular_parameter_map(maps.mapped(f, 0.0)[1]), {"mul"})


def _dead_block_slice(monkeypatch):
    return block_second_moment(support._shipped(fused_attention_graph(), base=grad.FUSED_SIZES)), {"b_qkv"}


def _dense_blocks(monkeypatch):
    return block_second_moment(support._shipped(grad._dense_mlp(), base=grad.MLP)), {"W_in", "W_out"}


def _loss_positions(last_only):
    def read(monkeypatch):
        if last_only:
            support.last_position_only(monkeypatch)
        return loss_reads_all(support._shipped(grad._dense_mlp(), ADAM)), {"W_out"}
    return read


def _full_rank(edit):
    return lambda monkeypatch: (full_rank_gradient(spectrum._shipped(grad._dense_mlp(), SHAMPOO, spectrum.NARROW,
                                                                     edit=edit)), {"W_out"})


def _capped(base, **sizes):
    return lambda monkeypatch: (capped_rank_gradient(spectrum._shipped(spectrum._branch(), spectrum.CAP, base,
                                                                       {"stream": 1}, **sizes)), {"W_a"})


def _rank_one(batch):
    return lambda monkeypatch: (rank_one_gradient(spectrum._shipped(grad._dense_mlp(), spectrum.RANK_ONE,
                                                                    spectrum.NARROW, batch=batch, seq=1)),
                                {"W_in", "W_out"})


def _rank_one_factor(act, base):
    return lambda monkeypatch: (dense_rank_one_factor(spectrum._shipped(grad._dense_mlp(act), spectrum.BALANCED_ONE,
                                                                        base, batch=1, seq=1)), {"W_in", "W_out"})


def _linear_branch(gain):
    def read(monkeypatch):
        if gain is not None:
            monkeypatch.setattr(validate, "NEWTON_SCHULZ_LINEAR_GAIN", gain)
        return orthogonal_linear_branch(spectrum._shipped(fused_attention_graph(), spectrum.LINEAR,
                                                          grad.FUSED_SIZES)), {"W_qkv"}
    return read


def _slice(scale, seeds):
    return lambda monkeypatch: (row_block_saturation(spectrum.banded(scale), seeds=seeds), {"W_f"})


def _eigenbasis(dtype):
    return lambda monkeypatch: (damping_above_roundoff(first_step.soap_mlp(), dtype=dtype), first_step.MATRICES)


def _stored_range(fmt, **stepping):
    def read(monkeypatch):
        model, noise = first_step.adam_mlp(fmt, **stepping)
        return normal_range(model), set(noise)
    return read


def _detached_slice(optimizer, **stepping):
    return lambda monkeypatch: (gradient_free_slice(first_step.detached(optimizer, module=False, **stepping)),
                                {"qkv.weight"})


def _routed(monkeypatch):
    return validate.uncorrelated_terms(terms._shipped("route")), {"routed"}


def _zero_products(dtype):
    return lambda monkeypatch: premises.zero_product_step(dtype)


# check -> (its planted violation, its clean control: monkeypatch -> (its reading, the sites)), whether it can refute
PLANTED = {
    "norm_eps_dominance": (_norm_eps(1e3), _norm_eps(1e-6), True),
    "dense_gradient_support": (_structural_zero, _dense_support, True),
    "bounded_radial_share": (_radial(grad._columns_equal), _radial(lambda model: None), True),
    "uniform_ids": (_ids(_zipf()), _ids(None), True),
    "spread_attention": (_query_init(4.0), _query_init(1.0), True),
    "use_sum_noncancellation": (_activation("tanh"), _activation("relu"), False),   # cancelling is partial
    "uncorrelated_coordinates": (lambda monkeypatch: uncorrelated.copied_coordinates(), _rotated_coordinates, True),
    "uncorrelated_writes": (uncorrelated.aligned_writes, _random_writes, True),
    "uncorrelated_copy_gradients": (uncorrelated.tied_copies, _separated_copies, True),
    "uncorrelated_terms": (terms.tied_members, _routed, True),
    "fixed_norm_group_entries": (_group(1), _group(2), True),
    "buffers_coincide": (_buffers(True), _buffers(False), True),
    "unreached_parameter": (_side(True), _side(False), True),
    "loss_invariant_parameter": (lambda monkeypatch: premises.gain_before_norm(100.0, monkeypatch),
                                 lambda monkeypatch: premises.gain_before_norm(None, monkeypatch), True),
    "regular_parameter_map": (_map(lambda g: torch.cos(g - 1)), _map(lambda g: 1 + g), True),
    "use_positions": (lambda monkeypatch: premises.pairwise_use(4), lambda monkeypatch: premises.pairwise_use(1),
                      True),
    "block_second_moment": (_dead_block_slice, _dense_blocks, True),
    "loss_reads_all": (_loss_positions(True), _loss_positions(False), True),
    "full_rank_gradient": (_full_rank(spectrum._confined_hidden), _full_rank(lambda model: None), True),
    "capped_rank_gradient": (_capped({**spectrum.BRANCH, "in": 8}), _capped(spectrum.BRANCH, batch=1, seq=4), True),
    "rank_one_gradient": (_rank_one(2), _rank_one(1), True),
    "dense_rank_one_factor": (_rank_one_factor("relu", spectrum.WIDE), _rank_one_factor("tanh", spectrum.NARROW),
                              True),
    # any base build below a^(2K) ~ 2.4e5 refutes it by arithmetic (s_1 / ||G||_F >= r^-1/2): the clean control
    # lowers a^K to 1, which every matrix meets (s_1 <= ||G||_F)
    "orthogonal_linear_branch": (_linear_branch(None), _linear_branch(1.0), True),
    "row_block_saturation": (_slice(1e-4, 3), _slice(1.0, 10), True),
    "damping_above_roundoff": (_eigenbasis(torch.float32), _eigenbasis(None), True),
    "normal_range": (_stored_range(E4M3, base_lr=1e3), _stored_range(BF16), True),
    # a sphere of one radius per matrix rescales the free rows; decoupled decay is set aside (its own rule's)
    "gradient_free_slice": (_detached_slice(Sphere(ADAM)), _detached_slice(ADAM, base_weight_decay=0.1), True),
    # the query third planted as dead: its gradient is witnessed nonzero
    "loss_invariant_slice": (_invariant_slice(((Fraction(0), Fraction(1, 3)),)), _invariant_slice(None), True),
    "exact_zero_products": (_zero_products(torch.float16), _zero_products(None), True),
}


def test_every_check_has_a_planted_violation_and_a_clean_control():
    assert set(PLANTED) == set(CHECKS)


@pytest.mark.parametrize("check", sorted(PLANTED))
def test_each_check_fires_on_its_planted_violation(check, monkeypatch):
    planted, _, refutes = PLANTED[check]
    reading, sites = planted(monkeypatch)
    assert not reading.confirmed
    assert set(reading.refuted if refutes else reading.partial) == sites


@pytest.mark.parametrize("check", sorted(PLANTED))
def test_each_check_confirms_its_clean_control(check, monkeypatch):
    _, clean, _ = PLANTED[check]
    reading, sites = clean(monkeypatch)
    assert sites and sites <= set(reading.margins) and not set(reading.refuted) & sites
    assert reading.confirmed
