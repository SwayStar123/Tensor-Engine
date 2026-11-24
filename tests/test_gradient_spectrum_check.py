"""The checks reading the init gradient's spectrum: `full_rank_gradient`, `capped_rank_gradient`, `rank_one_gradient`,
`dense_rank_one_factor`, `orthogonal_linear_branch` and `row_block_saturation`. A singular value (an entry) is
witnessed nonzero when it exceeds an absolute rounding floor read off the float32-vs-float64 pass discrepancy (Weyl),
so the null is rounding: an exact rank sits orders of magnitude on its side of it. Each confirms where the premise
holds, fires on a planted violation at exactly the planted sites, and leaves unmeasured what its base build cannot
read (a counted rank out of reach, a surrogate loss, a gradient that is not rank one)."""
import math
from dataclasses import replace
from fractions import Fraction

import pytest
import torch
from torch import nn

from tensor_engine import MUON, SHAMPOO, derive_for, parameterize
from tensor_engine.assumptions import Rung
from tensor_engine.calculus import (CAPPED_RANK_GRADIENT, FULL_RANK_GRADIENT, RANK_ONE_GRADIENT, Chain, Kronecker,
                                    Orthogonal)
from tensor_engine.exponents import Mono
from tensor_engine.frontend import trace
from tensor_engine.graph import Graph
from tensor_engine.model_zoo.models import transformer
from tensor_engine.newton_schulz import NEWTON_SCHULZ_LINEAR_GAIN, ORTHOGONAL_LINEAR_BRANCH, ROW_BLOCK_SATURATION
from tensor_engine.update_norms import DENSE_RANK_ONE_FACTOR, Balanced
from tensor_engine.premise_checks import (CHECKS, _rounding_ratios, _second_at_floor, capped_rank_gradient,
                                          dense_rank_one_factor, full_rank_gradient, orthogonal_linear_branch,
                                          rank_one_gradient, row_block_saturation)
from tensor_engine.validate import NO_COPY, ShippedModel, UserModule
from tests.derivation_grid import BASE
from tests.premise_fixtures import Edited, dense_mlp, shipped
from tests.test_grown_map import _branch
from tests.test_liveness import FUSED, fused_attention_graph

NARROW = {"in": 16, "hidden": 8, "out": 16}         # the hidden width is each matrix's smaller fan
WIDE = {"in": 16, "hidden": 32, "out": 8}           # the readout's classes are its smaller fan
BRANCH = {"in": 16, "d": 16, "f": 16, "out": 32}
FUSED_READOUTS = {"in": 16, "d": 32, "fused": 12, "part": 4, "out": 16}
CAP = Chain(Kronecker(rank=Mono.of(width="1/2")))
RANK_ONE = Chain(Kronecker(rank="one"))
BALANCED_ONE = Chain(Balanced(rank="one"))
LINEAR = Chain(Orthogonal(branch="linear"))
CHECKED = (FULL_RANK_GRADIENT, CAPPED_RANK_GRADIENT, RANK_ONE_GRADIENT, DENSE_RANK_ONE_FACTOR, ROW_BLOCK_SATURATION,
           ORTHOGONAL_LINEAR_BRANCH)


def _confined_hidden(model):
    """W_in's rows past the fourth hidden unit zeroed: W_out's inputs span four of the hidden width's dims."""
    model.params["W_in__0"][4:].zero_()


def test_the_rounding_floor_is_absolute_so_a_small_well_conditioned_tail_is_witnessed():
    """A rotated diag(1, 1e-9): its tail singular value sits below float32's absolute error u32 s_1 (~6e-8), which a
    per-value comparison with the float32 pass reads as rounding; the floor (Weyl) witnesses it. An exact rank one
    (an outer product) keeps its second singular value far below the floor."""
    q = torch.linalg.qr(torch.randn(2, 2, generator=torch.Generator().manual_seed(0), dtype=torch.float64))[0]
    tail = q @ torch.diag(torch.tensor([1.0, 1e-9], dtype=torch.float64)) @ q.T
    assert (torch.linalg.svdvals(tail.float()).double()[1] - 1e-9).abs() > 1e-9      # float32 loses it
    assert (_rounding_ratios(tail, tail.float())[1] < 1).all()
    u = torch.randn(8, 1, generator=torch.Generator().manual_seed(1), dtype=torch.float64)
    one = u @ torch.randn(1, 6, generator=torch.Generator().manual_seed(2), dtype=torch.float64)
    ratios = _rounding_ratios(one, one.float())[1]
    assert ratios[0] < 1e-3 and (ratios[1:] > 1e3).all()


def test_each_base_build_part_is_checked_and_its_remainder_stated_beside_it():
    functions = (full_rank_gradient, capped_rank_gradient, rank_one_gradient, dense_rank_one_factor,
                 row_block_saturation, orthogonal_linear_branch)
    for checked, function in zip(CHECKED, functions, strict=True):
        assert checked.rung is Rung.CHECKABLE and checked.remainder.rung is Rung.STATED
        assert CHECKS[checked.check] is function
    d = derive_for(dense_mlp(), SHAMPOO)
    assert all(FULL_RANK_GRADIENT.remainder in d.param_stated[name] for name in ("W_in", "W_out"))


def test_full_rank_confirms_where_the_fans_are_in_reach_and_a_confined_input_refutes_its_reader():
    assert full_rank_gradient(shipped(transformer(), BASE, optimizer=SHAMPOO)).confirmed
    assert full_rank_gradient(shipped(dense_mlp(), NARROW, optimizer=SHAMPOO)).confirmed
    planted = full_rank_gradient(shipped(dense_mlp(), NARROW, optimizer=SHAMPOO, edit=_confined_hidden))
    assert planted.refuted == ("W_out",) and planted.margins["W_out"] == (0.5,) * 3
    assert planted.failures["W_out"] == "W_out__0: 4 of its counted rank 8 singular values above their rounding"


def test_a_cross_entropy_readout_whose_classes_are_its_smaller_fan_reaches_classes_minus_one():
    """The loss gradient at the logits sums to zero over the classes (softmax minus a one-hot), so the readout's
    gradient has rank at most classes - 1 at every size: the derivation reads that cap (`ParamGeometry.centred`) and
    the check counts it, so the premise confirms at C - 1 = 7."""
    model = shipped(dense_mlp(), WIDE, optimizer=SHAMPOO)
    assert model.derivation.params["W_out"].geometry.centred[0] == "out"
    found = full_rank_gradient(model)
    assert "W_out" not in found.refuted and found.margins["W_out"] == (1.0,) * 3


def test_a_fixed_input_frame_caps_the_rank_of_the_matrix_reading_it():
    """A finding: _branch's dense input of fixed size 8 embedded into the growing stream confines W_a's inputs (an RMS
    norm rescales each token only) to 8 dims at every width, the frame `FULL_RANK_GRADIENT` warns of."""
    framed = {**BRANCH, "in": 8}
    for check, optimizer in ((full_rank_gradient, SHAMPOO), (capped_rank_gradient, CAP)):
        assert check(shipped(_branch(), BRANCH, {"stream": 1}, optimizer=optimizer)).confirmed
        found = check(shipped(_branch(), framed, {"stream": 1}, optimizer=optimizer))
        assert set(found.refuted) == {"W_a"} and found.margins["W_a"] == (0.5,) * 3


def test_a_rank_out_of_reach_of_the_base_counts_is_unmeasured_for_full_and_read_at_the_counts_for_capped():
    """Four distinct inputs per step: the full rank is not instantiated (unmeasured); the capped reading asks only
    for the four the counts allow."""
    full = full_rank_gradient(shipped(dense_mlp(), NARROW, optimizer=SHAMPOO, batch=1, seq=4))
    assert not full.margins and set(full.unmeasured) == {"W_in", "W_out"}
    assert all("4 distinct input rows per step at the base build, below its fans' 8" in why
               for why in full.unmeasured.values())
    assert capped_rank_gradient(shipped(_branch(), BRANCH, {"stream": 1}, optimizer=CAP, batch=1, seq=4)).confirmed


def test_rank_one_sits_orders_of_magnitude_on_either_side_of_its_rounding():
    one = rank_one_gradient(shipped(dense_mlp(), NARROW, optimizer=RANK_ONE, batch=1, seq=1))
    assert one.confirmed and min(m for found in one.margins.values() for m in found) > 1e3
    two = rank_one_gradient(shipped(dense_mlp(), NARROW, optimizer=RANK_ONE, batch=2, seq=1))
    assert set(two.refuted) == {"W_in", "W_out"} and max(m for found in two.margins.values() for m in found) < 1e-3


def test_dense_factors_confirm_and_a_relu_zero_refutes_both_matrices():
    """ReLU zeroes W_out's input entries (its last-normalised factor b) and W_in's backward ones (its other factor a,
    the dead units' rows): both refute; a gradient that is not rank one has no factors (unmeasured)."""
    assert dense_rank_one_factor(shipped(dense_mlp(), NARROW, optimizer=BALANCED_ONE, batch=1, seq=1)).confirmed
    relu = dense_rank_one_factor(shipped(dense_mlp("relu"), WIDE, optimizer=BALANCED_ONE, batch=1, seq=1))
    assert set(relu.refuted) == {"W_in", "W_out"}
    assert "its other factor's smallest entry is 0 x tau" in relu.failures["W_in"]
    assert "entries of its last-normalised factor at their rounding" in relu.failures["W_out"]
    many = dense_rank_one_factor(shipped(dense_mlp(), NARROW, optimizer=BALANCED_ONE))
    assert not many.margins and all("not rank one at the base build" in why for why in many.unmeasured.values())


def test_the_linear_branch_refutes_by_arithmetic_below_its_rank():
    """A finding: s_1 / ||G||_F >= r^-1/2, so the base part holds only at a counted rank above a^(2K) ~ 2.4e5; every
    margin is at most sqrt(min fans) / a^K."""
    found = orthogonal_linear_branch(shipped(fused_attention_graph(), {"in": 8, "d": 4, "out": 4, **FUSED},
                                             optimizer=LINEAR))
    assert found.refuted == ("W_qkv",)
    assert all(m <= math.sqrt(4) / NEWTON_SCHULZ_LINEAR_GAIN for m in found.margins["W_qkv"])


def fused_readouts() -> Graph:
    """x -> W_in -> W_f, whose fixed rows split into three slices each read out on its own (R0, R1, R2)."""
    g = Graph()
    h = g.linear(g.input("x", g.dim("in"), encoding="dense"), g.dim("d", width=1), "W_in")
    fused, part, out = g.linear(h, g.dim("fused"), "W_f"), g.dim("part"), g.dim("out")
    reads = [g.linear(g.act(g.slice(fused, (part,), f"s{i}", select={0: (Fraction(i, 3), Fraction(i + 1, 3))}),
                            "tanh", name=f"a{i}"), out, f"R{i}") for i in range(3)]
    g.loss(g.add(g.add(reads[0], reads[1], "y01"), reads[2], "y"))
    return g


def banded(scale: float = 1.0) -> Edited:
    """`fused_readouts` under Muon, its equal slices' premise ("row-block spectra comparable") read as
    `ROW_BLOCK_SATURATION` to read the band (no shipped model states it in band at init: mHC's below), R2 scaled."""
    d = derive_for(fused_readouts(), MUON)
    d.param_stated["W_f"] += (ROW_BLOCK_SATURATION,)

    def edit(model):
        model.params["R2__0"].mul_(scale)
    return Edited(d, MUON, FUSED_READOUTS, None, edit=edit)


def test_wide_slices_sit_in_the_band_and_a_slice_scaled_down_leaves_it():
    """Slices of 4 rows over 32 columns sit some 40 x delta into the band at every seed; R2 scaled by 1e-4 scales s2's
    gradient with it, out of the band."""
    assert row_block_saturation(banded(), seeds=10).confirmed
    planted = row_block_saturation(banded(1e-4))
    assert planted.refuted == ("W_f",) and planted.failures["W_f"].startswith("W_f__0: slice s2's 4-th singular value")


def test_mhcs_residual_slice_is_out_of_the_band_at_init():
    """A finding: at init mHC's streams coincide, so its residual mixing logits' slice carries a gradient at its
    rounding (s / ||G||_F ~ 1e-16 and below): the polar branch moves it less than the rule at step one."""
    from tests.test_streammix import mhc_derivation
    found = row_block_saturation(ShippedModel(mhc_derivation(MUON), MUON))
    assert set(found.refuted) == {"h.0.hc_attn.fn.weight", "h.0.hc_mlp.fn.weight"}
    assert all(m < 1e-10 for margins in found.margins.values() for m in margins)
    assert "slice getitem_4's 16-th singular value" in found.failures["h.0.hc_attn.fn.weight"]


def test_a_surrogate_loss_leaves_every_spectrum_unmeasured():
    """A module returning features backpropagates their mean, not its loss: its gradient's spectrum is not read."""
    class MLP(nn.Module):
        def __init__(self, width):
            super().__init__()
            self.up, self.down = nn.Linear(16, width, bias=False), nn.Linear(width, 8, bias=False)

        def forward(self, x):
            return self.down(torch.tanh(self.up(x)))

    def example(_model):
        return (torch.randn(64, 16),)
    traced = trace(MLP, example, (16, 32), {"x": "BF"})
    d = derive_for(traced.graph, SHAMPOO)
    found = full_rank_gradient(UserModule(MLP, example, traced, d, parameterize(d, SHAMPOO)))
    assert not found.margins and found.unmeasured and all("surrogate" in why for why in found.unmeasured.values())


@pytest.mark.parametrize("check", [full_rank_gradient, capped_rank_gradient, rank_one_gradient,
                                   dense_rank_one_factor, orthogonal_linear_branch, row_block_saturation])
def test_a_model_stating_none_reads_nothing(check):
    found = check(shipped(dense_mlp(), NARROW))
    assert not found.margins and not found.unmeasured and not found.confirmed


LINEAR_SIZES = {"in": 8, "d": 4, "out": 4, **FUSED}
STATING = [(full_rank_gradient, dense_mlp, SHAMPOO, NARROW, {"W_in", "W_out"}),
           (rank_one_gradient, dense_mlp, RANK_ONE, NARROW, {"W_in", "W_out"}),
           (dense_rank_one_factor, dense_mlp, BALANCED_ONE, NARROW, {"W_in", "W_out"}),
           (orthogonal_linear_branch, fused_attention_graph, LINEAR, LINEAR_SIZES, {"W_qkv"})]


def _zeroed(model):
    """Every parameter zero: every gradient is exactly zero."""
    for p in model.params.values():
        p.zero_()


@pytest.mark.parametrize("check, graph, optimizer, base, sites", STATING, ids=lambda c: getattr(c, "__name__", ""))
def test_no_stored_copy_is_unmeasured_not_confirmed(check, graph, optimizer, base, sites, monkeypatch):
    monkeypatch.setattr(ShippedModel, "_stored", staticmethod(lambda model, params: dict.fromkeys(params, [])))
    found = check(shipped(graph(), base, optimizer=optimizer, batch=1, seq=1))
    assert not found.margins and set(found.unmeasured) == sites and set(found.unmeasured.values()) == {NO_COPY}


@pytest.mark.parametrize("check, graph, optimizer, base, sites", STATING, ids=lambda c: getattr(c, "__name__", ""))
def test_a_zero_gradient_is_unmeasured_not_read(check, graph, optimizer, base, sites):
    found = check(shipped(graph(), base, optimizer=optimizer, batch=1, seq=1, edit=_zeroed))
    assert not found.margins and set(found.unmeasured) == sites
    assert all("its gradient is zero" in why for why in found.unmeasured.values())


def test_a_zero_fused_gradient_has_no_slice_share():
    found = row_block_saturation(replace(banded(), edit=lambda model: model.params["W_in__0"].zero_()))
    assert not found.margins and "its gradient is zero" in found.unmeasured["W_f"]


def test_the_second_singular_value_above_a_zero_floor_refutes_and_one_row_has_none():
    """Equal float64 and float32 passes give a zero rounding floor: any nonzero s2 is above it. A single row has no
    second singular value to read."""
    eye = torch.eye(2, dtype=torch.float64)
    margin, why = _second_at_floor("W", [("W__0", eye, eye.float())], None)
    assert margin == 0 and why == "W__0: its second singular value 1 is above its rounding floor 0"
    row = torch.ones(1, 4, dtype=torch.float64)
    assert _second_at_floor("W", [("W__0", row, row.float())], None) == \
        "W__0: a (1, 4) matrix has no second singular value"
