"""`RANK_STABLE_LIMIT` and `KINKED_NORM_STEP` (`kernel_regularity`, P450 round 2): stated exactly where the trained
program reads a non-PL kernel (on its two-sided hidden matrices) and where a sign-type step updates a parameter feeding
a norm and then a kink with dead entries."""
import pytest

from tensor_engine import ADAM, LION, MUON, SGD, derive_for
from tensor_engine.assumptions import INIT_KINK_DENSITY, KINKED_NORM_STEP, RANK_STABLE_LIMIT
from tensor_engine.calculus import (_TRANSFORMS, Elementwise, Grafted, Identity, Kronecker, Orthogonal, Rotated,
                                    Transform)
from tensor_engine.dual import Dual
from tensor_engine.exponents import ONE, Mono
from tensor_engine.kernel_regularity import eps_vanishes
from tensor_engine.primitives import of
from tensor_engine.update_norms import Balanced, PostSecondMoment, SignOrthogonal, UnitRMS
from tests.models_coverage import self_masked_attention
from tests.plants.kernel_regularity import mlp
from tests.rulecheck_differential_shared import route_graph
from tests.tp_models import attention_graph


def where(d, stated) -> set[str]:
    return {name for name, items in d.param_stated.items() if stated in items}


@pytest.mark.parametrize("fn, optimizer, expected", [
    ("relu", LION, {"W_h"}),      # relu' and a sign step
    ("relu", SGD, {"W_h"}),       # relu' under any optimizer
    ("gelu", LION, {"W_h"}),      # a sign step alone
    ("gelu", SGD, set()),         # all-PL
    ("gelu", ADAM, set()),        # Adam at a fixed relative eps
    ("gelu", MUON, set()),
])
def test_rank_stability_is_stated_on_the_two_sided_hidden_matrix_of_a_non_pl_program(fn, optimizer, expected):
    """W_in (fixed fan_in) and W_out (fixed fan_out) are not hidden; W_h is, and its transpose carries the backward."""
    assert where(derive_for(mlp(fn), optimizer), RANK_STABLE_LIMIT) == expected


def test_a_one_orientation_hidden_matrix_needs_no_rank_stability():
    """With W_in frozen nothing trained sits below W_h: its transpose is never read (P450 R2-A Cor M.1)."""
    assert where(derive_for(mlp("relu", frozen_input=True), LION), RANK_STABLE_LIMIT) == set()


def test_adam_at_a_vanishing_relative_eps_is_a_non_pl_kernel():
    """Adam's eps sized below the trained gradient at W_q, W_k (`EPS_BELOW_TRAINED_GRADIENT`) makes the all-gelu
    transformer non-PL: every two-sided hidden matrix states rank stability."""
    d = derive_for(attention_graph(scale_heads=False), ADAM)
    assert {name for name, r in d.params.items() if eps_vanishes(r)} == {"W_q", "W_k"}
    assert where(d, RANK_STABLE_LIMIT) == {"W_q", "W_k", "W_v", "W_o", "W_up", "W_down"}


@pytest.mark.parametrize("transform, fixed_eps, vanishing_eps", [
    (Identity(), False, False),
    (Orthogonal(), False, False),
    (Kronecker(), False, False),
    (Kronecker(block=(ONE, ONE)), False, True),             # a one-entry block: g / (|g| + eps)
    (Kronecker(block=(Mono.of(hidden=1), ONE)), False, True),       # a growing block: its own norm + eps
    (UnitRMS(Orthogonal(), 0.2), False, False),             # a wrapper reads its inner's
    (Elementwise(), False, True),
    (Rotated(), False, True),                               # Adam in a rotated basis
    (PostSecondMoment(Orthogonal()), False, True),
    (Grafted(Elementwise(), Kronecker()), False, False),    # Kronecker's direction
    (Elementwise(damped=False), True, True),
    (SignOrthogonal(), True, True),
    (Balanced(), True, True),
    (Dual(), True, True),
])
def test_each_transform_declares_whether_its_step_is_sign_type(transform, fixed_eps, vanishing_eps):
    assert (transform.sign_type(False), transform.sign_type(True)) == (fixed_eps, vanishing_eps)


def test_no_transform_takes_an_undeclared_sign_type():
    assert [cls.__name__ for cls in _TRANSFORMS if cls.sign_type is Transform.sign_type] == []


@pytest.mark.parametrize("fn, optimizer, expected", [
    ("relu", LION, {"W_h"}),      # Example K: sign-type step, norm, then a dead piece
    ("relu", ADAM, set()),        # a fixed relative eps damps the dead rows' CLT-scale gradient
    ("relu", SGD, set()),
    ("gelu", LION, set()),        # no dead entries
])
def test_a_sign_type_step_through_a_norm_and_a_kink_is_stated_in_law(fn, optimizer, expected):
    assert where(derive_for(mlp(fn, norm=True), optimizer), KINKED_NORM_STEP) == expected


@pytest.mark.parametrize("optimizer, norm", [(SGD, False), (LION, True)])
def test_relu_spelled_with_a_step_leaf_states_relus_assumptions(optimizer, norm):
    """h 1[h > 0] (a traced (h > 0) * h lowers to it) is relu: its kink and dead half-line state the same
    non-PL, kinked-norm and init-kink premises."""
    relu, gate = (derive_for(mlp("gelu", norm, gate=gate), optimizer) for gate in ("relu", "indicator"))
    hazards = {RANK_STABLE_LIMIT, KINKED_NORM_STEP, INIT_KINK_DENSITY}
    stated = [{name: hazards & set(items) for name, items in d.param_stated.items()} for d in (relu, gate)]
    assert stated[0] == stated[1] and any(stated[0].values())


def test_a_capped_gate_declares_its_flat_piece():
    """bounded_decay is held at its executed cap below `DECAY_CAP_INPUT`: phi' = 0 on a half-line, kinked at its end."""
    op = mlp("gelu", gate="bounded_decay").tensors["h1"].producer
    assert of(op).kinked(op) and of(op).dead_entries(op)


def test_a_kink_without_a_norm_states_no_in_law_step():
    assert where(derive_for(mlp("relu"), LION), KINKED_NORM_STEP) == set()


@pytest.mark.parametrize("build, kind, kinked", [
    (lambda: self_masked_attention("topk"), "keymask", True),
    (lambda: self_masked_attention("window"), "keymask", False),
    (lambda: route_graph(), "route", True),             # k = N / 2
    (lambda: route_graph(every=True), "route", False),  # k = N: no selection boundary
])
def test_hard_selections_declare_their_kink(build, kind, kinked):
    op = next(op for op in build().ops if op.kind == kind)
    assert of(op).kinked(op) is kinked
