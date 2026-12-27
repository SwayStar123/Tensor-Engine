"""Width rules for transformers: attention scaling, QK-norm, GLU, and Complete(d)P."""
import pytest

from tensor_engine import ADAM, Assumptions, Mono, derive, parameterize

from . import references as ref
from .cached import cache
from tensor_engine.model_zoo.models import transformer

n = lambda p: Mono.of(width=p)  # noqa: E731


@cache
def _derived(scale_heads=False, qk_norm=False, glu=False):
    return derive(transformer(scale_heads=scale_heads, qk_norm=qk_norm, glu=glu))


@pytest.mark.parametrize("kw", [{}, {"scale_heads": True}, {"qk_norm": True, "glu": True},
                                {"scale_heads": True, "qk_norm": True, "glu": True}])
def test_derivation_is_clean(kw):
    d = _derived(**kw)
    assert d.issues == []
    assert d.lazy() == {}
    # Only the attention logits and output logits may vanish at init.
    assert all(t.startswith(("scores", "unembed")) for t in d.vanishing())


def test_attention_scale_is_derived_as_1_over_d():
    """Growing head_dim: logits need 1/d (not 1/sqrt d) because q and k become aligned in training."""
    d = _derived()
    assert d.factors == {"scores0": n(-1), "scores1": n(-1)}
    assert d.forward["scores0"] == n("-1/2")   # near-uniform attention at init, as muP predicts


def test_attention_scale_when_heads_grow_is_constant():
    assert set(_derived(scale_heads=True).factors.values()) == {Mono()}


def test_attention_scale_against_papers():
    """The logit multiplier when head_dim grows (`transformer()`) and when heads grow, against each paper's claim."""
    got = {"": _derived().factors["scores0"], "_HEADS": _derived(scale_heads=True).factors["scores0"]}
    for suffix, table in (("", ref.ATTENTION_LOGIT_SCALE), ("_HEADS", ref.ATTENTION_LOGIT_SCALE_HEADS)):
        for paper, claimed in table.items():
            assert got[suffix] == claimed, f"{paper}: engine {got[suffix]}, paper {claimed}"


def test_attention_scale_without_alignment_is_1_over_sqrt_d():
    """Assume q, k stay independent and standard 1/sqrt(d) attention comes out instead."""
    d = derive(transformer(), Assumptions(activation_alignment="independent"))
    assert set(d.factors.values()) == {n("-1/2")}


def test_complete_d_p_transformer():
    d = _derived(scale_heads=True, qk_norm=True, glu=True)
    rules = parameterize(d, ADAM)
    for (param, quantity), claimed in ref.COMPLETE_D_P_TRANSFORMER.items():
        r = rules[param]
        got = {"adam_lr": r.lr, "adam_eps": r.eps, "init_std": r.init_std, "weight_decay": r.weight_decay}[quantity]
        if ("COMPLETE_D_P_TRANSFORMER", param, quantity) in ref.KNOWN_DISAGREEMENTS:
            assert got != claimed, f"{param} {quantity} now agrees; remove from KNOWN_DISAGREEMENTS"
            continue
        assert got == claimed, f"{param} {quantity}: engine {got}, paper {claimed}"


def test_shared_qk_norm_epsilon_sits_at_its_init_gradient():
    """Heads-shared gains: the gradient sums over heads coherently in training (Theta(1)), CLT at init (n^-1/2); eps
    sits at the run's smaller reading under either gradient assumption (`solve.size_eps`)."""
    grads, eps = {}, {}
    for scale in ("training", "init"):
        d = derive(transformer(scale_heads=True, qk_norm=True), Assumptions(gradient_scale=scale))
        grads[scale], eps[scale] = d.params["q_norm0"].grad, parameterize(d, ADAM)["q_norm0"].eps
    assert grads == {"training": Mono(), "init": n("-1/2")} and eps["training"] == eps["init"] == grads["init"]
