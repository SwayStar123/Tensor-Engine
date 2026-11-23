"""Selection must retain uncertainty when product moments, coordinate covariance, or error laws are unproved."""
from fractions import Fraction

import pytest
import torch

from tensor_engine import SGD, Graph, Mono, derive_for, parameterize
from tensor_engine.tp.program import LimitModel
from tensor_engine.tp.select import refuse_untracked, topk_mask
from tensor_engine.tp.series import Series
from tensor_engine.tp.tape import Exact, Layout, Node, Tape, Unknown, exact


def _model(graph, base):
    derivation = derive_for(graph, SGD)
    return LimitModel(graph, derivation, parameterize(derivation, SGD), SGD, base, virtual=64)


def _reported_unknown(node, reason):
    error = node.noise()
    assert isinstance(error, Unknown)
    assert reason in error.where
    issues = []
    refuse_untracked(node, issues.append, "scores")
    assert len(issues) == 1 and reason in issues[0]


def test_a_zero_sampled_product_cannot_erase_its_inputs_uncertainty():
    tape = Tape(Layout(Graph(), {}, 1))
    q = Node(Series(), (), (), "q")
    q.set_noise(lambda: Unknown("sampled_contraction_covariance"))
    square = tape.bilinear(torch.mul, q, q, (), name="square")
    assert square.value.is_zero
    _reported_unknown(square, "sampled_contraction_covariance")
    two = Node.leaf(Series.of(torch.tensor(2.0, dtype=torch.float64)), (), ())
    linear = tape.bilinear(torch.mul, q, two, ())
    _reported_unknown(linear, "sampled_contraction_covariance")


def test_dropout_cancellation_and_squaring_report_unproved_selection_noise(monkeypatch):
    """Exactly 31 kept particles give q=0 while the limiting q=1/32 beats the constant after squaring."""
    graph = Graph()
    scalar, d = graph.dim("scalar", base_size=1), graph.dim("d", width=1)
    x = graph.input("x", scalar, encoding="dense")
    ones = graph.expand(x, (d,), "ones", new=())
    dropped = graph.dropout(ones, 0.5, "dropped")
    mean = graph.contract(dropped, ones, over=d, name="mean", scale=Mono.of(width=-1))
    q = graph.offset(mean, "q", value=-31 / 32)
    square = graph.mul(q, q, "square")
    graph.loss(square)
    model = _model(graph, {"scalar": 1, "d": 1})

    def uniforms(shape, **kwargs):
        assert shape == (1, 1, 64)
        return torch.cat([torch.full((31,), 0.25), torch.full((33,), 0.75)]).to(kwargs["dtype"]).reshape(shape)

    monkeypatch.setattr(torch, "rand", uniforms)
    values = model.forward(torch.zeros(1, 1, dtype=torch.long),
                           inputs={"x": torch.ones(1, 1, 1, dtype=torch.float64)})
    assert values[("q", 0)].value.is_zero
    sampled = values[("square", 0)]
    assert sampled.value.is_zero
    _reported_unknown(sampled, "sampled_contraction_covariance")
    constant = Node.leaf(Series.of(torch.full(sampled.shape, 1 / 2048, dtype=torch.float64)),
                         sampled.axes, sampled.shape)
    scores = model.tape.concat([sampled, constant], -1, sampled.axes)
    _reported_unknown(scores, "sampled_contraction_covariance")
    assert topk_mask(scores.value, 1, -1, scores.shape)[0].flatten().tolist() == [False, True]
    truth = Series.of(torch.tensor([[(1 / 32) ** 2, 1 / 2048]], dtype=torch.float64))
    assert topk_mask(truth, 1, -1, (1, 2))[0].tolist() == [[True, False]]


def test_repetitions_within_one_growing_axis_require_a_covariance_certificate():
    """The shipped expand repeats u_d 16 times into e: mean_e copies^2 remains mean_d u^2."""
    graph = Graph()
    scalar, d, e = graph.dim("scalar"), graph.dim("d", width=1), graph.dim("e", width=1)
    graph.require_dim_multiple(e, d)
    u = graph.linear(graph.input("x", scalar, encoding="dense"), d, "W")
    copies = graph.expand(u, (e,), "copies", new=())
    total = graph.contract(copies, copies, over=e, name="total", scale=Mono.of(width=-1))
    q = graph.scale(total, Mono(), "Q", base_factor=1 / 16)
    graph.loss(q)
    model = _model(graph, {"scalar": 1, "d": 1, "e": 16})
    values = model.forward(torch.zeros(1, 1, dtype=torch.long),
                           inputs={"x": torch.ones(1, 1, 1, dtype=torch.float64)})
    original, repeated, result = (values[(name, 0)] for name in ("W", "copies", "Q"))
    assert isinstance(original.noise(), Exact) and isinstance(repeated.noise(), Exact)
    # a repeat is no drop: W's source now varies along e (a view), not read as summed out
    keys = {k for t in repeated.value.terms.values() for _, p, _ in t.parts() for k in p}
    assert keys and {model.layout.dims(k) for k in keys} == {frozenset({"e"})}
    lead = original.value.lead
    torch.testing.assert_close(repeated.value.coef(lead), original.value.coef(lead).repeat_interleave(16, -1))
    torch.testing.assert_close(result.value.coef(2 * lead), original.value.coef(lead).square().mean(-1, keepdim=True))
    _reported_unknown(result, "sampled_contraction_covariance")


@pytest.mark.parametrize("offset", [-0.9, 0.0])
def test_asymmetric_dropout_means_have_no_certified_selector_error(monkeypatch, offset):
    """With p=.999, the all-dropped event has probability .999^64: sampled mean=-.9, true mean=.1."""
    graph = Graph()
    scalar, d = graph.dim("scalar", base_size=1), graph.dim("d", width=1)
    ones = graph.expand(graph.input("x", scalar, encoding="dense"), (d,), "ones", new=())
    dropped = graph.dropout(ones, 0.999, "drop")
    h = graph.offset(dropped, "h", value=offset) if offset else dropped
    mean = graph.contract(h, ones, over=d, name="mean", scale=Mono.of(width=-1))
    graph.loss(mean)
    model = _model(graph, {"scalar": 1, "d": 1})

    def uniforms(shape, **kwargs):
        assert shape == (1, 1, 64)
        return torch.full(shape, 0.5, dtype=kwargs["dtype"])

    monkeypatch.setattr(torch, "rand", uniforms)
    values = model.forward(torch.zeros(1, 1, dtype=torch.long),
                           inputs={"x": torch.ones(1, 1, 1, dtype=torch.float64)})
    sampled = values[("mean", 0)]
    if offset:
        torch.testing.assert_close(sampled.value.coef(0), torch.full(sampled.shape, offset, dtype=torch.float64))
    else:
        assert sampled.value.is_zero
    _reported_unknown(sampled, "sampled_contraction_covariance")


@pytest.mark.parametrize("gap", [0.9, 100.0])
def test_a_selector_with_untracked_noise_is_refused_whatever_the_gap(gap):
    node = Node(Series.of(torch.tensor([[-gap, 0.0]], dtype=torch.float64)), ("B", "F"), (1, 2), "s")
    node.set_noise(lambda: Unknown("error_law_unproved"))
    refused, quiet = [], []
    refuse_untracked(node, refused.append, "scores")
    assert len(refused) == 1 and "error_law_unproved" in refused[0]
    node.set_noise(exact)
    refuse_untracked(node, quiet.append, "scores")
    assert quiet == []


def test_numeric_noise_states_are_refused_without_a_certified_producer():
    node = Node(Series(), (), ())
    node.set_noise(lambda: Series.of(torch.tensor(0.125)))
    with pytest.raises(TypeError, match="noise_state_unsupported"):
        node.noise()


def test_a_parity_proved_zero_mean_contract_needs_no_sampled_lln_error():
    graph = Graph()
    d = graph.dim("d", width=1)
    tape = Tape(Layout(graph, {"d": 1}, 64))
    tape.layout.add_source("U", (d,))
    u = Node.leaf(Series.of(torch.arange(64, dtype=torch.float64), parity={"U": -1}), (d,), (64,))
    ones = Node.leaf(Series.of(torch.ones(64, dtype=torch.float64)), (d,), (64,))
    total = tape.bilinear(lambda a, b: (a * b).sum(), u, ones, (), moment=(d,))
    assert total.value.lead == Fraction(1, 2)
    assert isinstance(total.noise(), Exact)
