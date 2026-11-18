"""Premises the engine reads beyond its claims' statements, each executed where it fails and stated where it is read:
a broadcast gradient read with no mean over its copies (`BROADCAST_COPIES_UNCORRELATED`), and a gradient read attained
as a sum over several attained paths (`path_sum_noncancellation`)."""
import pytest
import torch

from tensor_engine import SGD, Assumptions, Graph, Mono, derive, derive_for, parameterize, torch_ops
from tensor_engine.assumptions import BROADCAST_COPIES_UNCORRELATED, BroadcastMean
from tensor_engine.torch_model import GraphModel, Shape


def _rms(t: torch.Tensor) -> float:
    return float(t.pow(2).mean().sqrt())


# ----- broadcast copies uncorrelated ---------------------------------------------------------------------------------

def _gain_gradient(x: torch.Tensor, dy: torch.Tensor) -> torch.Tensor:
    """The shipped gain's parameter gradient, a scalar broadcast over x's K x n copies."""
    w = torch.ones((), dtype=x.dtype, requires_grad=True)
    (torch_ops.gain(x, w) * dy).sum().backward()
    return w.grad


def test_a_common_part_over_the_copies_breaks_the_independent_reading():
    """dw = sum_c x_c xi_c over K copies: uncorrelated xi_c give the read sqrt(K) x s; a xi common to the copies on an x
    that does not cancel (|x|, a ReLU's sign) gives K x s, sqrt(K) above the reading: its upper side fails."""
    torch.manual_seed(0)
    k, trials = 4096, 256
    x = torch.randn(trials, k, dtype=torch.float64).abs()
    reading = k ** 0.5 * _rms(x)
    uncorrelated = torch.stack([_gain_gradient(x[i], torch.randn(k, dtype=torch.float64)) for i in range(trials)])
    common = torch.stack([_gain_gradient(x[i], torch.randn((), dtype=torch.float64).expand(k)) for i in range(trials)])
    assert 0.8 < _rms(uncorrelated) / reading < 1.25
    assert _rms(common) / reading > k ** 0.5 / 2      # K E|x| s against sqrt(K) rms(x) s: sqrt(2 K / pi) times it


def _broadcast(kind: str = "gain", copies: bool = True) -> Graph:
    """x -> W_in -> relu -> ``kind`` -> W_out over (heads, hidden), both growing; its parameter g per hidden feature,
    broadcast over the heads, or per entry (no copies)."""
    g = Graph()
    d_in, heads, n, d_out = g.dim("in"), g.dim("heads", width=1), g.dim("hidden", width=1), g.dim("out")
    h = g.act(g.linear(g.input("x", d_in), (heads, n), "W_in"), "relu", name="h")
    g.loss(g.linear(getattr(g, kind)(h, "g", (n,) if copies else (heads, n)), d_out, "W_out"))
    return g


def _carriers(d, stated) -> set[str]:
    return {name for name, found in d.param_stated.items() if stated in found}


@pytest.mark.parametrize("kind", ["gain", "bias"])
def test_the_init_reading_of_a_broadcast_gradient_states_its_copies_uncorrelated(kind):
    d = derive(_broadcast(kind), Assumptions(gradient_scale="init"))
    assert BROADCAST_COPIES_UNCORRELATED in d.stated
    assert _carriers(d, BROADCAST_COPIES_UNCORRELATED) == {"g"}


def test_an_sgd_step_sized_at_the_init_gradient_states_it_in_training():
    """SGD's step is sized by the larger of its two gradients (`SGD_PEAK`): the init-scale reading is used."""
    assert _carriers(derive_for(_broadcast(), SGD), BROADCAST_COPIES_UNCORRELATED) == {"g"}


@pytest.mark.parametrize("case", ["training mean", "supplied mean", "no copies"])
def test_a_decided_mean_or_no_copies_states_nothing(case):
    """The training scale reads the coherent term under its stated mean; a supplied mean holds at init too; a gain per
    entry sums no broadcast copies."""
    a = {"training mean": Assumptions(),
         "supplied mean": Assumptions(gradient_scale="init", broadcast_means=(("g", BroadcastMean(Mono())),)),
         "no copies": Assumptions(gradient_scale="init")}[case]
    d = derive(_broadcast(copies=case != "no copies"), a)
    assert BROADCAST_COPIES_UNCORRELATED not in d.stated
    assert _carriers(d, BROADCAST_COPIES_UNCORRELATED) == set()


def test_the_claims_read_under_it_are_demoted_to_conditional():
    from tensor_engine.claims import CLAIMS
    from tools import formalization_map as fm
    for name in BROADCAST_COPIES_UNCORRELATED.consequence:
        assert BROADCAST_COPIES_UNCORRELATED.name in fm.conditions(CLAIMS[name]), name


# ----- path-sum noncancellation --------------------------------------------------------------------------------------

def _paths(factor: float | None) -> Graph:
    """x -> W_in -> tanh -> W_h, then y = W_h + factor * W_h (None: y = W_h, one path) -> W_out."""
    g = Graph()
    d_in, n, d_out = g.dim("in"), g.dim("hidden", width=1), g.dim("out")
    h1 = g.linear(g.act(g.linear(g.input("x", d_in), n, "W_in"), "tanh", name="h0"), n, "W_h")
    y = h1 if factor is None else g.add(h1, g.scale(h1, Mono(), name="other", base_factor=factor), "y")
    g.loss(g.linear(y, d_out, "W_out"))
    return g


def _executed_gradient(factor: float) -> dict[str, float]:
    """RMS of each parameter's gradient of the summed logits, through the shipped `GraphModel`."""
    graph = _paths(factor)
    d = derive_for(graph, SGD)
    torch.manual_seed(0)
    model = GraphModel(graph, d, parameterize(d, SGD), Shape({"in": 8, "hidden": 64, "out": 4}, {"width": 1.0}, {}))
    model = model.double()
    sum(logits.sum() for logits in model(torch.tensor([[1, 3, 5]]))[0]).backward()
    return {name: _rms(model.params[model.key(name, 0)].grad) for name in graph.params}


def test_paths_meeting_with_opposite_signs_cancel_the_summed_gradient():
    """h1's two paths each carry a nonzero gradient (factor +1), but with factor -1 they cancel: W_h's gradient is
    exactly zero."""
    same, opposite = _executed_gradient(1.0), _executed_gradient(-1.0)
    assert same["W_h"] > 1e-3
    assert opposite["W_h"] == 0.0


def test_a_gradient_summed_over_attained_paths_states_their_noncancellation():
    d = derive(_paths(-1.0))
    stated = next(s for s in d.stated if s.name == "path-sum noncancellation")
    assert stated.statement.startswith("tensor W_h: 2 paths: ")      # (the linear's output is named W_h)
    assert _carriers(d, stated) == {"W_h"}
    assert d.grad["W_h"] is not None        # read attained, resting on it


def test_a_single_path_states_no_path_sum():
    d = derive(_paths(None))
    assert not any(s.name == "path-sum noncancellation" for s in d.stated)
