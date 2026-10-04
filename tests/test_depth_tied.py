"""Depth-tied blocks (engine finding 8): the layers' propagated changes add coherently when every weight of the block is
shared across depth, and independently otherwise; derived from the graph (`roles.depth_tied_streams`,
`Assumptions.prop_depth_alignment`), not chosen.

Measured at init on the executor in `experiments/tied_blocks.py` (response of the final stream to an upstream change, slope
along depth 2 .. 32): at branch L^-1 both stacks are O(1) (-0.21 untied, 0.00 tied); at L^-1/2 the untied stack stays O(1)
(-0.01) and the tied one grows like L^+0.46, where the derived (aligned) reading finds no stable parameterization.
"""
import pytest

from tensor_engine import ADAM, SGD, Assumptions, Mono, derive_for, roles
from tensor_engine.solve import DerivationError
from tests import models as M

HALF = Mono.of(depth="-1/2")


def test_a_tied_block_is_one_whose_every_weight_is_shared_across_depth():
    assert roles.depth_tied_streams(M.deep_transformer()) == []
    assert roles.depth_tied_streams(M.deep_transformer(tied_depth=True)) == ["stream"]
    g = M.deep_transformer()
    g.tie_depth("W_o")                  # one shared weight among independent ones: the Jacobians still differ per layer
    assert roles.depth_tied_streams(g) == []
    with pytest.raises(ValueError, match="unknown parameters"):
        g.tie_depth("nope")


@pytest.mark.parametrize("opt", [ADAM, SGD])
def test_prop_depth_alignment_is_derived_from_the_tie(opt):
    for tied, expected in ((False, "independent"), (True, "aligned")):
        d = derive_for(M.deep_transformer(tied_depth=tied), opt, init_independent_of=("depth",))
        assert d.assumptions.prop_depth_alignment == expected
    d = derive_for(M.deep_transformer(tied_depth=True), opt, Assumptions(prop_depth_alignment="independent"),
                   init_independent_of=("depth",))
    assert d.assumptions.prop_depth_alignment == "independent"            # given: not derived


def test_a_tied_graph_derives_what_the_hand_set_worst_case_gave():
    """The pre-registered `transformer_tied_blocks` case set `prop_depth_alignment='aligned'` by hand on an untied graph;
    the tie derives the same reading, so the same parameterization."""
    by_hand = derive_for(M.deep_transformer(), ADAM, Assumptions(prop_depth_alignment="aligned"),
                         init_independent_of=("depth",))
    derived = derive_for(M.deep_transformer(tied_depth=True), ADAM, init_independent_of=("depth",))
    assert {n: (r.sigma, r.mu) for n, r in derived.params.items()} == {n: (r.sigma, r.mu) for n, r in by_hand.params.items()}
    assert derived.delta == by_hand.delta and derived.factors == by_hand.factors


def test_at_branch_multiplier_one_over_L_tied_and_untied_agree_and_at_one_over_sqrt_L_the_tied_stack_has_no_parameterization():
    """alpha = 1: the two readings give the same exponents. alpha = 1/2: independent blocks are stable; tied blocks are
    not (the coherent sum L * L^-1/2 grows): `derive` reports that no stable parameterization exists."""
    tied1 = derive_for(M.deep_transformer(branch_scale=Mono.of(depth=-1), tied_depth=True), ADAM, init_independent_of=("depth",))
    untied1 = derive_for(M.deep_transformer(branch_scale=Mono.of(depth=-1)), ADAM, init_independent_of=("depth",))
    assert {n: (r.sigma, r.mu) for n, r in tied1.params.items()} == {n: (r.sigma, r.mu) for n, r in untied1.params.items()}
    assert derive_for(M.deep_transformer(branch_scale=HALF), ADAM, init_independent_of=("depth",)).issues == []
    with pytest.raises(DerivationError, match="no stable parameterization"):
        derive_for(M.deep_transformer(branch_scale=HALF, tied_depth=True), ADAM, init_independent_of=("depth",))


def test_the_executor_shares_a_tied_weight_across_layers():
    import torch

    from tensor_engine import parameterize
    from tensor_engine.torch_model import GraphModel, Shape
    from tensor_engine.validate import _inputs, _ratios
    base = {"vocab": 16, "d_model": 16, "heads": 2, "head_dim": 8, "d_ff": 32}
    for tied in (False, True):
        g = M.deep_transformer(tied_depth=tied)
        d = derive_for(g, ADAM, init_independent_of=("depth",))
        shape = Shape(base, _ratios("depth", 1), {"stream": 3})
        model = GraphModel(g, d, parameterize(d, ADAM), shape)
        layers = {k for k in model.params if k.startswith("W_q__")}
        assert layers == ({"W_q__0"} if tied else {"W_q__0", "W_q__1", "W_q__2"})
        logits, _ = model(None, inputs=_inputs(g, shape, 2, 4))
        assert torch.isfinite(logits[0]).all()
