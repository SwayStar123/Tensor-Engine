"""`premise_checks.use_positions`, `exact_zero_products` and `loss_invariant_parameter` read their premises exactly on
the base build (one executed step for the zero products): each confirms where it holds, refutes exactly a planted
violation, and leaves unmeasured what it cannot read."""
import torch

from tensor_engine import ADAM, Graph, derive_for, premise_checks
from tensor_engine.assumptions import LOSS_INVARIANT_PARAMETER, USE_POSITIONS, ZERO_PRODUCTS, Rung
from tensor_engine.model_zoo.models import mlp
from tensor_engine.premise_checks import exact_zero_products, loss_invariant_parameter, use_positions
from tensor_engine.validate import NO_COPY, ShippedModel, Stepping
from tests.test_exact_arithmetic import _coupled_readout
from tests.test_nondegeneracy import GAIN_PLACEMENTS, _gain_before_norm

ATTENTION = {"vocab": 8, "d": 16, "heads": 2, "head_dim": 8}
READOUT = {"in": 16, "hidden": 32, "out": 8}


def test_each_premise_is_checked_and_its_remainder_stated_beside_it():
    for stated in (USE_POSITIONS, ZERO_PRODUCTS, LOSS_INVARIANT_PARAMETER):
        assert stated.rung is Rung.CHECKABLE and stated.remainder.rung is Rung.STATED
    d = derive_for(_pairwise_gain(), ADAM)
    names = [s.name for s in d.param_stated["s_gain"]]
    assert names.index(USE_POSITIONS.remainder.name) == names.index(USE_POSITIONS.name) + 1
    gain = derive_for(_gain_before_norm(GAIN_PLACEMENTS["direct"])(lambda dim: ()), ADAM)
    assert gain.unstepped["s"] == (LOSS_INVARIANT_PARAMETER, LOSS_INVARIANT_PARAMETER.remainder)


def _pairwise_gain() -> Graph:
    """Attention whose scores a per-head gain multiplies: the gain's use sits at queries x keys positions, the loss's
    at the queries."""
    g = Graph()
    vocab, d = g.dim("vocab"), g.dim("d", width=1)
    heads, head_dim = g.dim("heads", width=1), g.dim("head_dim")
    h = g.linear(g.input("tokens", vocab), d, "embed")
    q, k, v = (g.linear(h, (heads, head_dim), f"W_{n}") for n in "qkv")
    s = g.gain(g.contract(q, k, over=head_dim, name="scores"), "s_gain", (heads,))
    o = g.reshape(g.attend(g.softmax(s, "probs"), v, "attn"), (d,), "merge")
    g.loss(g.linear(g.add(h, g.linear(o, d, "W_o"), "res"), vocab, "head"))
    return g


def pairwise_use(seq: int) -> tuple:
    """(the check's reading of `_pairwise_gain` over ``seq`` positions, its site): seq^2 use positions per example
    against the loss's seq, equal only at one position."""
    return use_positions(ShippedModel(derive_for(_pairwise_gain(), ADAM), ADAM, ATTENTION, {}, seq=seq)), {"s_gain"}


def test_a_pairwise_use_refutes_beyond_one_position():
    found, sites = pairwise_use(4)
    assert set(found.refuted) == sites and "16 positions per example" in found.failures["s_gain"]
    one, _ = pairwise_use(1)
    assert one.confirmed and set(one.margins) == sites


def test_an_exact_zero_product_with_no_stored_copy_is_unmeasured_not_confirmed(monkeypatch):
    monkeypatch.setattr(ShippedModel, "step", lambda self, params, seed, dtype=None: dict.fromkeys(params, []))
    found, sites = zero_product_step(torch.float32)
    assert not found.margins and set(found.unmeasured) == sites and set(found.unmeasured.values()) == {NO_COPY}


def zero_product_step(dtype) -> tuple:
    """(the check's reading of the zero-init readout's ``first`` (its gradient an exact zero product) over one
    decoupled-decay Adam step in ``dtype``, its site): eps vanishes in float16, so 0 / (0 + eps) is NaN there."""
    _, optimizer, d, _ = _coupled_readout(False)
    model = ShippedModel(d, optimizer, READOUT, {}, stepping=Stepping(base_weight_decay=0.1))
    return exact_zero_products(model, dtype=dtype), {"first"}


def test_an_exact_zero_product_holds_in_float64_and_float32_and_not_where_eps_vanishes():
    for dtype in (None, torch.float32):
        found, sites = zero_product_step(dtype)
        assert found.confirmed and set(found.margins) == sites
    half, sites = zero_product_step(torch.float16)
    assert set(half.refuted) == sites


def gain_before_norm(executed_eps: float | None, monkeypatch) -> tuple:
    """(the check's reading of a one-entry gain before an eps-free RMSNorm, executed with ``executed_eps`` in the
    norm's place (None: its own), its site): the derivation reads the gain invariant; a planted eps breaks it."""
    d = derive_for(_gain_before_norm(GAIN_PLACEMENTS["direct"])(lambda dim: ()), ADAM)
    if executed_eps is not None:
        monkeypatch.setitem(next(op for op in d.graph.ops if op.output.name == "ln").attrs, "eps", executed_eps)
    return loss_invariant_parameter(ShippedModel(d, ADAM, {"vocab": 8, "d": 16}, {})), {"s"}


def test_an_invariant_gain_confirms_and_an_executed_eps_refutes_it(monkeypatch):
    clean, sites = gain_before_norm(None, monkeypatch)
    assert clean.confirmed and set(clean.margins) == sites
    planted, _ = gain_before_norm(100.0, monkeypatch)
    assert set(planted.refuted) == sites and "witnessed nonzero" in planted.failures["s"]


def test_an_invariance_resting_on_eps_dominance_or_dropped_at_zero_is_unmeasured():
    with_eps = derive_for(_gain_before_norm(GAIN_PLACEMENTS["direct"], 1e-6)(lambda dim: ()), ADAM)
    found = loss_invariant_parameter(ShippedModel(with_eps, ADAM, {"vocab": 8, "d": 16}, {}))
    assert not found.margins and "rests on norm eps dominance" in found.unmeasured["s"]
    from tests.test_tp_compare_conventions import key_bias
    dropped = loss_invariant_parameter(ShippedModel(derive_for(key_bias(), ADAM), ADAM, ATTENTION, {}))
    assert not dropped.margins and "holds no copy" in dropped.unmeasured["b_k"]


def test_a_model_stating_no_use_positions_reads_nothing():
    found = use_positions(ShippedModel(derive_for(mlp(), ADAM), ADAM, READOUT, {}))
    assert not found.margins and not found.unmeasured and not found.confirmed


def test_a_copy_no_gradient_reaches_is_not_read_as_a_zero_product(monkeypatch):
    stepped = ShippedModel.step
    monkeypatch.setattr(ShippedModel, "step", lambda self, params, seed, dtype=None: {
        name: [c._replace(grad=None) for c in copies] for name, copies in stepped(self, params, seed, dtype).items()})
    found, sites = zero_product_step(None)
    assert not found.margins and set(found.unmeasured) == sites
    assert found.unmeasured["first"].endswith("no loss gradient reaches it")


def test_an_invariant_parameter_with_no_executed_use_is_unmeasured(monkeypatch):
    monkeypatch.setattr(premise_checks, "param_uses", lambda graph, name: [])
    found, sites = gain_before_norm(None, monkeypatch)
    assert not found.margins and found.unmeasured["s"] == "no executed use carries a loss gradient to it"
