"""LoRA in the Tensor Programs limit: a fixed-dimension CLT output (A x, rank fixed) is a random variable of the limit.

A's init makes A x an O(1) Gaussian fluctuation whose LLN limit is 0. Dropping it (the LLN-only limit, `fluctuations=False`)
freezes every adapter: B's first gradient and A's vanish. Keeping it (the default) makes the adapters train in the limit;
the sampled fluctuation is checked against explicit finite-width computations, and the engine's rules against the limit."""
from dataclasses import replace
from fractions import Fraction
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from tensor_engine import ADAM, SGD, Graph, derive_for, parameterize
from tensor_engine.linear_filter import Filter
from tensor_engine.newton_schulz import Orthogonaliser
from tensor_engine.onset import orders
from tensor_engine.solve import _at_other_scale
from tensor_engine.tp.compare import STEP_QUANTITIES, _tested, compare, width_exp
from tensor_engine.tp.finite import finite_trace, rms
from tensor_engine.tp.limits import ADAM_ENTRYWISE, LINEAR, ORTHOGONAL
from tensor_engine.tp.nulltest import Resolution
from tensor_engine.tp.program import LimitModel
from tensor_engine.errors import LimitRefusal
from tensor_engine.tp.subleading import SubleadingUndefined, rms_truncation
from tensor_engine.tp.series import Origin, Series, bilinear, smooth
from tensor_engine.tp.tape import Layout, Node, Tape

from . import bands
from .tp_models import lora_block, lora_stack

BASE = {"in": 8, "hidden": 16, "rank": 8, "out": 8}
TOKENS = torch.arange(8)[:, None]
TARGETS = torch.tensor([[1], [2], [4], [7], [0], [3], [5], [6]])


def _block():
    g = lora_block()
    d = derive_for(g, ADAM)
    return g, d, parameterize(d, ADAM)


def test_the_lln_only_limit_never_moves_the_adapters():
    g, d, rules = _block()
    trace = LimitModel(g, d, rules, ADAM, BASE, base_lr=0.02, base_eps=None, virtual=64, fluctuations=False) \
        .train(TOKENS, TARGETS, 3)
    assert all(v is None for step in trace.updates for v in step.values())
    assert trace.values[3][("B", 0)].is_zero


def test_the_adapters_move_in_the_limit():
    """A's CLT init n^-1/2 times the n-term sum is O(1); B's first step is Theta(1) (sign-like), A's first step is
    exactly zero (B = 0) and from the second step A moves by the engine's n^-1."""
    g, d, rules = _block()
    trace = LimitModel(g, d, rules, ADAM, BASE, base_lr=0.02, base_eps=None, virtual=64, sample=256) \
        .train(TOKENS, TARGETS, 3)
    assert trace.values[0][("A", 0)].lead == 0 and trace.values[1][("B", 0)].lead == 0
    assert trace.updates[0]["A__0"] is None and trace.updates[0]["B__0"][0] == 0
    assert trace.updates[1]["A__0"][0] == Fraction(-1) and trace.updates[1]["B__0"][0] == 0
    records = [record for records in trace.zdot_raw_moment_standard_errors.values() for record in records]
    assert records and all(torch.isfinite(record.estimates).all() for record in records)
    assert all(record.standard_errors is None for record in records)


def test_subleading_truncation_requires_clt_provenance():
    with pytest.raises(LimitRefusal, match=r"no n\^-1/2 correction") as refused:      # the limit's typed refusal
        rms_truncation(Series.of(torch.ones(3), 0), (4, 16))
    assert refused.type is SubleadingUndefined
    algebraic = Series.of(torch.ones(3), 0)
    algebraic.add_term(Fraction(-1, 2), torch.ones(3), {})
    with pytest.raises(SubleadingUndefined, match="algebraic origin"):
        rms_truncation(algebraic, (4, 16))
    clt = Series.of(torch.ones(3), 0)
    clt.add_term(Fraction(-1, 2), torch.ones(3), {}, Origin.CLT)
    mixed = clt + algebraic.scale(1)
    assert mixed.terms[Fraction(-1, 2)].origin is Origin.MIXED
    with pytest.raises(SubleadingUndefined, match="mixed algebraic and CLT"):
        rms_truncation(mixed, (4, 16))


@pytest.mark.parametrize("ratio", [0, -1, float("nan"), float("inf"), -float("inf")])
def test_subleading_truncation_requires_positive_finite_width_ratios(ratio):
    with pytest.raises(ValueError, match="finite and positive"):
        rms_truncation(Series.of(torch.ones(3), 0), (ratio,), include_clt=False)


def test_taylor_half_order_is_not_a_clt_correction():
    x = Series.of(torch.ones(3), 0)
    x.add_term(Fraction(-1, 2), torch.full((3,), 2.0), {})
    expanded = smooth(lambda value: value.square(), [x], [None])
    assert expanded.terms[Fraction(-1, 2)].origin is Origin.ALGEBRAIC
    with pytest.raises(SubleadingUndefined, match="algebraic origin"):
        rms_truncation(expanded, (4,))


@pytest.mark.parametrize("operation", ["smooth", "bilinear", "two_input_taylor"])
def test_algebraic_correction_below_clt_leading_value_is_not_a_clt_shift(operation):
    x = Series.of(torch.ones(3), 0)
    x.terms[x.lead].origin = Origin.CLT
    x.add_term(Fraction(-1, 2), torch.full((3,), 2.0), {})
    one = Series.of(torch.ones(3), 0)
    if operation == "smooth":
        expanded = smooth(lambda value: value.square(), [x], [None])
    elif operation == "bilinear":
        expanded = bilinear(lambda left, right: left * right, x, one)
    else:
        y = Series.of(torch.ones(3), 0)
        y.add_term(Fraction(-1, 2), torch.full((3,), 3.0), {})
        expanded = smooth(lambda left, right: left * right, [x, y], [1, 1])
    assert expanded.terms[Fraction(-1, 2)].origin is Origin.ALGEBRAIC
    with pytest.raises(SubleadingUndefined, match="algebraic origin"):
        rms_truncation(expanded, (4,))


def test_a_forward_reduction_is_tested_apart_from_gradient_sums():
    """A forward reduction's null tests are kind "forward", not the "tensor" key of the gradient sums into a tape node
    of the same name; `compare._tested` reads gradient sums only, not those nor an update applied to an input."""
    graph = Graph()
    width = graph.dim("width", width=1)
    resolution = Resolution()
    tape = Tape(Layout(graph, {"width": 1}, 8), resolution=resolution)
    node = Node(Series.of(torch.linspace(1, 2, 8, dtype=torch.float64)), (width,), (8,), "x")
    tape.reduce(node, (0,), (), name="x")
    assert resolution.floors and {key[0] for key in resolution.floors} == {"forward"}
    assert _tested(resolution.floors, resolution.step, tensors=("x",)) == {}
    floors = {("param", "W__0", 0): 1.0, ("tensor", "W__0", 0): 2.0}
    assert _tested(floors, 0, params=("W",)) == {("tensor", "W__0", 0): 2.0}


def test_clt_derivation_survives_reverse_and_sum_paths():
    graph = Graph()
    width = graph.dim("width", width=1)
    layout = Layout(graph, {"width": 1}, 8)
    coefficient = torch.arange(1, 9, dtype=torch.float64)
    incoming = Series.of(coefficient, Fraction(-1, 2))
    incoming.terms[incoming.lead].origin = Origin.CLT
    node = Node(Series.of(torch.ones(8, dtype=torch.float64)), (width,), (8,), "x")

    tape = Tape(layout)
    square = tape.smooth(lambda value: value.square(), [node], [None], (width,), name="square")
    tape.backward([(square, incoming)])
    assert node.grad.terms[node.grad.lead].origin is Origin.CLT

    node.clear()
    tape = Tape(layout)
    other = Node(Series.of(torch.full((8,), 2.0, dtype=torch.float64)), (width,), (8,), "other")
    product = tape.bilinear(lambda left, right: left * right, node, other, (width,), name="product")
    tape.backward([(product, incoming)])
    assert node.grad.terms[node.grad.lead].origin is Origin.CLT
    assert other.grad.terms[other.grad.lead].origin is Origin.CLT

    class Resolved:
        @staticmethod
        def resolved(kind, name, total, second, terms, order):
            return torch.ones_like(total, dtype=torch.bool)

    scalar = Node(Series.of(torch.tensor(1.0, dtype=torch.float64)), (), (), "scalar")
    tape = Tape(layout, resolution=Resolved())
    added = tape.add(node, scalar, "broadcast")
    tape.backward([(added, incoming)])
    assert scalar.grad.terms[scalar.grad.lead].origin is Origin.CLT

    class Unresolved:
        @staticmethod
        def resolved(kind, name, total, second, terms, order):
            return torch.zeros_like(total, dtype=torch.bool)

        @staticmethod
        def nonzero(name, total, second, terms):        # no roundoff zero: the CLT part is kept
            return torch.ones_like(total, dtype=torch.bool)

    tape = Tape(layout, resolution=Unresolved())
    split = Series()
    tape._split_null(split, 0, coefficient.sum(), coefficient.square().sum(), 1.0, 1, {},
                     Origin.ALGEBRAIC, "split", 8)
    assert split.terms[Fraction(1, 2)].origin is Origin.CLT

    node.clear()
    tape = Tape(layout)
    normalised = tape.smooth(lambda value: value / (value.square().mean().add(1).sqrt()), [node], [0],
                             (width,), radial=(lambda value: 1 / (value.square().mean().add(1)), (0,)))
    tape.backward([(normalised, incoming)])
    assert node.cov.terms[node.cov.lead].origin is Origin.CLT


def test_subleading_rms_uses_signed_coefficients_at_each_width():
    series = Series.of(torch.tensor([3.0, 4.0]), 0)
    series.add_term(Fraction(-1, 2), torch.tensor([-1.0, 2.0]), {}, Origin.CLT)
    result = rms_truncation(series, (4, 16))
    assert result.values == pytest.approx((((2.5 ** 2 + 5.0 ** 2) / 2) ** 0.5,
                                           ((2.75 ** 2 + 4.5 ** 2) / 2) ** 0.5))


def test_subleading_truncation_retains_the_whole_represented_prefix():
    series = Series.of(torch.tensor([1.0]), 0)
    series.add_term(Fraction(-1, 4), torch.tensor([8.0]), {}, Origin.ALGEBRAIC)
    series.add_term(Fraction(-1, 2), torch.tensor([4.0]), {}, Origin.CLT)
    series.add_term(Fraction(-3, 4), torch.tensor([16.0]), {}, Origin.ALGEBRAIC)

    result = rms_truncation(series, (16,))

    assert result.values == pytest.approx((6.0,))
    assert result.retained_orders == (Fraction(0), Fraction(-1, 4), Fraction(-1, 2))
    assert result.next_represented_omitted_order == Fraction(-3, 4)
    assert result.next_represented_omitted_order < min(result.retained_orders)


def test_clt_provenance_crosses_explicit_optimizer_transforms():
    gradient = Series.of(torch.tensor([[2.0]]), Fraction(-1, 2), origin=Origin.CLT)
    transform = SimpleNamespace(momentum_filter=lambda betas: Filter((1.0,)),
                                orthogonaliser=Orthogonaliser.NEWTON_SCHULZ)
    hyper = SimpleNamespace(transform=transform, betas=(0.0, 0.0), eps=None,
                            lr=SimpleNamespace(coef=1.0, exp=Fraction(0)),
                            mult=SimpleNamespace(coef=1.0, exp=Fraction(0)))
    parameter = SimpleNamespace(out_dims=(), in_dims=(), group_dims=())
    model = SimpleNamespace(graph=SimpleNamespace(params={"weight": parameter}),
                            layout=SimpleNamespace(vsize=lambda dim: 1, grows=lambda dim: False),
                            stored_order=lambda p: (0, 1))

    adam = ADAM_ENTRYWISE.explicit_step(model, "weight", None, gradient, 1, hyper,
                                        ADAM_ENTRYWISE.new_state())
    linear = LINEAR.explicit_step(model, "weight", None, gradient, 1, hyper, LINEAR.new_state())
    muon = ORTHOGONAL.explicit_step(model, "weight", None, gradient, 1, hyper,
                                    ORTHOGONAL.new_state())

    assert adam.terms[adam.lead].origin is Origin.CLT
    assert linear.terms[linear.lead].origin is Origin.CLT
    assert muon.terms[muon.lead].origin is Origin.CLT

    adam_state = ADAM_ENTRYWISE.new_state()
    ADAM_ENTRYWISE.explicit_step(model, "weight", None, Series.of(torch.tensor([[1.0]])), 1, hyper, adam_state)
    same_order_clt = Series.of(torch.tensor([[2.0]]), origin=Origin.CLT)
    mixed = ADAM_ENTRYWISE.explicit_step(model, "weight", None, same_order_clt, 2, hyper, adam_state)
    assert mixed.terms[mixed.lead].origin is Origin.MIXED


def test_clt_provenance_survives_the_lora_program():
    g, d, rules = _block()
    trace = LimitModel(g, d, rules, ADAM, BASE, base_lr=0.02, base_eps=None, virtual=32, sample=64) \
        .train(TOKENS[:4], TARGETS[:4], 1)
    fluctuation = trace.values[0][("A", 0)]
    assert fluctuation.terms[fluctuation.lead].origin is Origin.CLT
    propagated = fluctuation.map(lambda value: 2 * value).scale(0.5, Fraction(-1, 2))
    assert propagated.terms[propagated.lead].origin is Origin.CLT

    series = Series.of(torch.ones_like(propagated.terms[propagated.lead].coef), 0) + propagated
    result = rms_truncation(series, (4, 16))
    assert result.retained_orders == (series.lead, propagated.lead)

    stack = lora_stack()
    stack_derivation = derive_for(stack, ADAM)
    stack_trace = LimitModel(stack, stack_derivation, parameterize(stack_derivation, ADAM), ADAM,
                             {"vocab": 8, "d_model": 16, "rank": 2}, {"stream": 2}, base_lr=0.02,
                             base_eps=None, virtual=16, sample=32).train(TOKENS[:4], TARGETS[:4], 3)
    delta = stack_trace.values[3][("W_up_B", 1)] - stack_trace.values[2][("W_up_B", 1)]
    assert delta.terms[delta.lead - Fraction(1, 2)].origin is Origin.CLT
    assert rms_truncation(delta, (4,)).retained_orders == (delta.lead, delta.lead - Fraction(1, 2))


def test_zero_init_adapter_steps_are_eps_damped_only_with_eps_at_the_trained_gradient():
    """The engine's eps (the run's smallest gradient, `solve.size_eps`) damps no adapter step: each first update is at
    its lr order. eps at the trained gradient damps B's first step by B's smallest over trained gradient, and A's next
    step reads it."""
    g = lora_stack()
    d = derive_for(g, ADAM)
    rules = parameterize(d, ADAM)
    trained = {n: replace(r, eps=ADAM.eps(replace(d.params[n], eps_gradient=None), r.multiplier))
               for n, r in rules.items() if r.eps is not None}
    first = _at_other_scale(d)      # the init gradient: B's first
    for run, damped in ((rules, False), (rules | trained, True)):
        trace = LimitModel(g, d, run, ADAM, {"vocab": 8, "d_model": 16, "rank": 2}, {"stream": 2},
                           base_lr=0.02, base_eps=1.0, virtual=64, sample=64).train(TOKENS[:4], TARGETS[:4], 2)
        for name in ("W_up", "W_down"):
            gap = width_exp(first.params[f"{name}_B"].grad) - width_exp(d.params[f"{name}_B"].grad) if damped else 0
            if damped:
                assert gap < 0
            assert trace.updates[0][f"{name}_A__0"] is None
            assert trace.updates[0][f"{name}_B__0"][0] == width_exp(rules[f"{name}_B"].lr) + gap
            assert trace.updates[1][f"{name}_A__0"][0] == width_exp(rules[f"{name}_A"].lr) + gap


@pytest.fixture(scope="module")
def second_moments():
    """{(tensor, step): (limit's squares over seeds, finite width's)} of RMS^2: the limit with its sampled fixed-dimension
    Gaussian against explicit width-512 training."""
    g, d, rules = _block()
    steps, out = 3, {}
    for seed in range(20):
        trace = LimitModel(g, d, rules, ADAM, BASE, base_lr=0.02, base_eps=None, virtual=64, sample=256, seed=seed) \
            .train(TOKENS, TARGETS, steps)
        finite = finite_trace(g, d, rules, ADAM, BASE, {"width": 32.0}, TOKENS, TARGETS, steps, base_lr=0.02,
                              base_eps=None, seed=seed)
        for name in ("A", "B", "y"):
            for t in range(1, steps + 1):
                lim, fin = out.setdefault((name, t), ([], []))
                lim.append(trace.values[t][(name, 0)].value_rms(32) ** 2)
                fin.append(rms(finite["values"][t][(name, 0)]) ** 2)
    return {k: (np.array(a), np.array(b)) for k, (a, b) in out.items()}


@pytest.mark.parametrize("name", ["A", "B", "y"])
def test_the_sampled_fluctuation_matches_finite_width(second_moments, name):
    """Second moments of A's output, the adapter's output B(A x) and the block's output, averaged over seeds (a rank-8 x
    8-example Gaussian is shared by every coordinate, so the seeds are what average): within their `bands.log_ratio`,
    which a width-32 mean square off by an exponent 1/2 (32 times) leaves."""
    assert (len(second_moments[(name, 1)][0]), 3, 0.35) in bands.OPERATING     # its seeds, bands and pilot log-sd
    for t in (1, 2, 3):
        a, b = second_moments[(name, t)]
        assert bands.within(bands.log_ratio(b, a, tests=3)), (name, t, bands.log_ratio(b, a, tests=3))
        assert not any(bands.within(bands.log_ratio(f * b, a, tests=3)) for f in (32, 1 / 32)), (name, t)


def _stack_rows(opt, steps, lr):
    """Limit rows paired with their step-specific engine predictions."""
    g = lora_stack()
    d = derive_for(g, opt)
    assert d.unresolved == [] and d.params["W_up_A"].sigma.get("width") == -1
    ahead = orders(d, opt, damping=False)
    rows = compare(g, d, parameterize(d, opt), opt, {"vocab": 8, "d_model": 16, "rank": 2}, TOKENS[:4], TARGETS[:4],
                   steps, base_depth={"stream": 2}, base_lr=lr, base_eps=None, virtual=64, sample=256)
    checked, excluded = [], []
    for r in rows:
        if r.quantity in STEP_QUANTITIES:
            quantity, shift = STEP_QUANTITIES[r.quantity]
            pair = (r, width_exp(ahead.at(quantity, r.name, r.step - shift)))
            (excluded if r.name in ("tokens", "stream") else checked).append(pair)
    return ahead, checked, excluded


def _assert_representative_stream_exclusions(excluded):
    """Pin the rows omitted because ``stream`` records the frozen layer-0 embedding, not a typical stack layer; the
    tokens / stream gradients after step 0 are decided."""
    assert all(r.name in ("tokens", "stream") for r, _ in excluded)
    assert [r for r, _ in excluded if r.quantity == "grad" and r.step > 0]
    assert all(r.kind != "refused" for r, _ in excluded)
    assert all(r.kind == "convention" for r, _ in excluded if r.name == "tokens")
    assert all(r.verdict == "agree" for r, _ in excluded if r.quantity != "delta" and r.kind != "convention")
    stream_delta = [(r, predicted) for r, predicted in excluded if r.name == "stream" and r.quantity == "delta"]
    assert stream_delta
    assert all(r.tp is None and r.coef == 0 and "exactly zero" in r.verdict for r, _ in stream_delta)
    assert all(predicted is not None for _, predicted in stream_delta)


def test_engine_agrees_with_the_limit_on_a_lora_stack():
    """Adam limit rows match step-specific onset orders."""
    ahead, rows, excluded = _stack_rows(ADAM, 4, 0.02)
    _assert_representative_stream_exclusions(excluded)
    assert [str(r) for r, predicted in rows if r.tp != predicted] == []
    assert {(r.quantity, r.name, r.step) for r, _ in rows if r.verdict != "agree" and r.kind != "convention"} == {
        *(("delta", name, 1) for name in ("W_down", "W_down_A", "W_down_B", "W_down_sum", "W_up", "W_up_A", "W_up_B",
                                          "W_up_sum", "ln", "ln_f", "res", "u", "unembed")),
        ("grad", "W_down_A", 0), ("grad", "W_up_A", 0), ("update", "W_down_A", 1), ("update", "W_up_A", 1),
    }
    assert {ahead.first("delta", t) for t in ("W_up_B", "W_down_B", "W_up_A", "W_down_A", "unembed")} == {2}
    assert width_exp(ahead.at("delta", "unembed", 1)) == Fraction(-1, 2)
    assert width_exp(ahead.at("delta", "W_up_A", 1)) == -1


def test_sgd_stack_stays_at_its_saddle_deficit():
    """SGD LoRA orders retain their fixed-step saddle deficit."""
    ahead, rows, excluded = _stack_rows(SGD, 6, 0.5)
    # their cotangent keeps a coordinate first appearing at r^-3/2 above W_up_A's unrepresented r^-2 CLT, its floor
    # there: that order is decided, only the ones at or below r^-2 are incomplete
    _assert_representative_stream_exclusions(excluded)
    assert [str(r) for r, predicted in rows if r.tp != predicted] == []
    assert all(ahead.first("update", p) is None for p in ("W_up_A", "W_up_B", "W_down_A", "W_down_B"))
    updates = sorted((r.step, r.tp, r.coef) for r, _ in rows if r.quantity == "update" and r.name == "W_up_B")
    assert {tp for _, tp, _ in updates} == {Fraction(-1, 2)}
    coefs = [c for _, _, c in updates]
    assert all(b > a for a, b in zip(coefs, coefs[1:])), coefs
