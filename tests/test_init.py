"""Init choices: every weight is a random init part (scale sigma) plus a grown part (its updates).

Maximal sigma is the default; ``derive(init=...)`` pins a chosen init scale or zero."""
import pytest

from tensor_engine import ADAM, DerivationError, Graph, Mono, derive, derive_for, parameterize

from tensor_engine.model_zoo.models import mlp

n = lambda p: Mono.of(width=p)  # noqa: E731


def test_zero_init_keeps_learning_rates_and_reports_zero():
    """A zero-initialised weight is built from aligned updates; for readouts and hidden layers the
    aligned action lands on the same exponents as the random init would, so lrs are unchanged.
    (Random biases: with zero biases, two consecutive zero matrices are an exact saddle, which derive rejects.)"""
    base = parameterize(derive_for(mlp(zero_bias=False), ADAM), ADAM)
    zero = parameterize(derive_for(mlp(zero_bias=False), ADAM, init={"W_out": "zero", "W_h1": "zero"}), ADAM)
    for name in ("W_out", "W_h1"):
        assert zero[name].init_std is None
        assert zero[name].lr == base[name].lr
    assert zero["W_in"].init_std == base["W_in"].init_std


def test_zero_init_declared_in_the_graph():
    g = Graph()
    d_in, width, d_out = g.dim("in"), g.dim("hidden", width=1), g.dim("out")
    h = g.act(g.linear(g.input("x", d_in), width, "W_in"), "relu")
    g.loss(g.linear(h, d_out, "W_out", zero_init=True))
    d = derive_for(g, ADAM)
    assert d.issues == [] and parameterize(d, ADAM)["W_out"].init_std is None


def test_a_smaller_chosen_init_is_respected():
    """Pin a hidden layer's init below maximal: the engine keeps it, flags the vanishing features
    and still gives that layer its lr."""
    d = derive_for(mlp(), ADAM, init={"W_h1": n(-1)})
    rules = parameterize(d, ADAM)
    assert rules["W_h1"].init_std == n(-1)
    assert d.vanishing()["W_h1"] == n("-1/2")          # the layer's output (before its O(1) bias)
    assert rules["W_h1"].lr == n(-1)


def test_pinning_one_bad_init_makes_the_engine_adapt_the_rest():
    """Unit-std hidden weights (no 1/sqrt(fan_in)): the engine keeps things stable by shrinking the
    previous layer, so the unit-std layer sees smaller inputs."""
    d = derive_for(mlp(), ADAM, init={"W_h1": Mono()})
    rules = parameterize(d, ADAM)
    assert d.issues == [] and rules["W_in"].init_std == n("-1/2")


def test_an_unstable_set_of_inits_is_reported():
    """Pin both layers at unit std: activations must blow up, no stable parameterisation exists."""
    with pytest.raises(DerivationError):
        derive(mlp(), init={"W_in": Mono(), "W_h1": Mono()})


@pytest.mark.parametrize("request_", [
    {"init": {"W_h1": "Zero"}}, {"init": {"W_h1": 0.5}}, {"init": {"W_h1": Mono.of(widht=-1)}},
    {"init": {"b_h1": n(-1)}}, {"init_independent_of": ("widht",)}, {"init_independent_of": "depth"}],
    ids=["misspelt_zero", "float", "axis_absent", "zero_init_param", "axis_typo", "bare_string"])
@pytest.mark.parametrize("entry", [derive, lambda g, **kw: derive_for(g, ADAM, **kw)], ids=["derive", "derive_for"])
def test_a_request_the_solve_would_misread_is_refused(entry, request_):
    """Each was dropped or held at 1 (fleet S03): the baseline rules came back as if honouring it."""
    with pytest.raises(DerivationError):
        entry(mlp(), **request_)
