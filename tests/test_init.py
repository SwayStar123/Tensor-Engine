"""Init choices: every weight is a random init part (scale sigma) plus a grown part (its updates).

Maximal sigma is the default; ``derive(init=...)`` pins a chosen init scale or zero."""
import pytest

from tensor_engine import ADAM, DerivationError, Envelope, Graph, Mono, derive, parameterize

from tensor_engine.model_zoo.models import mlp

n = lambda p: Mono.of(width=p)  # noqa: E731


def test_zero_init_keeps_learning_rates_and_reports_zero():
    """A zero-initialised weight is built from aligned updates; for readouts and hidden layers the
    aligned action lands on the same exponents as the random init would, so lrs are unchanged.
    (Random biases: with zero biases, two consecutive zero matrices are an exact saddle, which derive rejects.)"""
    base = parameterize(derive(mlp(zero_bias=False)), ADAM)
    zero = parameterize(derive(mlp(zero_bias=False), init={"W_out": "zero", "W_h1": "zero"}), ADAM)
    for name in ("W_out", "W_h1"):
        assert zero[name].init_std is None
        assert zero[name].lr == base[name].lr
    assert zero["W_in"].init_std == base["W_in"].init_std


def test_zero_init_declared_in_the_graph():
    g = Graph()
    d_in, width, d_out = g.dim("in"), g.dim("hidden", width=1), g.dim("out")
    h = g.act(g.linear(g.input("x", d_in), width, "W_in"), "relu")
    g.loss(g.linear(h, d_out, "W_out", zero_init=True))
    d = derive(g)
    assert d.issues == [] and parameterize(d, ADAM)["W_out"].init_std is None


def test_a_smaller_chosen_init_is_respected():
    """Pin a hidden layer's init below maximal: the engine keeps it, flags the vanishing features
    and still gives that layer its lr."""
    d = derive(mlp(), init={"W_h1": n(-1)})
    rules = parameterize(d, ADAM)
    assert rules["W_h1"].init_std == n(-1)
    assert d.vanishing()["W_h1"] == n("-1/2")          # the layer's output (before its O(1) bias)
    assert rules["W_h1"].lr == n(-1)


def test_pinning_one_bad_init_makes_the_engine_adapt_the_rest():
    """Unit-std hidden weights (no 1/sqrt(fan_in)): the engine keeps things stable by shrinking the
    previous layer, so the unit-std layer sees smaller inputs."""
    d = derive(mlp(), init={"W_h1": Mono()})
    rules = parameterize(d, ADAM)
    assert d.issues == [] and rules["W_in"].init_std == n("-1/2")


def test_an_unstable_set_of_inits_is_reported():
    """Pin both layers at unit std: activations must blow up, no stable parameterisation exists."""
    with pytest.raises(DerivationError):
        derive(mlp(), init={"W_in": Mono(), "W_h1": Mono()})


@pytest.mark.parametrize("given", [-1, "zeros", "Zero", Envelope(((n(-1), n(-2)),)), Mono.of(width=-1, foo=-1)],
                         ids=["number", "zeros", "Zero", "envelope", "foreign_axis"])
def test_an_init_neither_a_mono_on_the_graphs_axes_nor_zero_is_refused(given):
    """A given init the solver could not pin exactly (not a `Mono`, not "zero", or along an axis the graph does not
    scale along) is refused by name, never dropped for the default."""
    with pytest.raises(DerivationError, match="W_h1"):
        derive(mlp(), init={"W_h1": given})
