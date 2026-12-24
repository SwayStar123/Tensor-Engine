"""Width rules for transformers: attention scaling, QK-norm, GLU, and Complete(d)P."""
import pytest

from tensor_engine import ADAM, Assumptions, Mono, derive, derive_for, parameterize, trace

from . import references as ref
from tensor_engine.model_zoo.models import transformer
from tests.cached import cache
from tests.frontend_cases_undet import Attention, attention_example

n = lambda p: Mono.of(width=p)  # noqa: E731


@pytest.mark.parametrize("kw", [{}, {"scale_heads": True}, {"qk_norm": True, "glu": True},
                                {"scale_heads": True, "qk_norm": True, "glu": True}])
def test_derivation_is_clean(kw):
    d = derive(transformer(**kw))
    assert d.issues == []
    assert d.lazy() == {}
    # Only the attention logits and output logits may vanish at init.
    assert all(t.startswith(("scores", "unembed")) for t in d.vanishing())


def test_attention_scale_is_derived_as_1_over_d():
    """Growing head_dim: logits need 1/d (not 1/sqrt d) because q and k become aligned in training."""
    d = derive(transformer())
    assert d.factors == {"scores0": n(-1), "scores1": n(-1)}
    assert d.forward["scores0"] == n("-1/2")   # near-uniform attention at init, as muP predicts


def test_attention_scale_when_heads_grow_is_constant():
    assert set(derive(transformer(scale_heads=True)).factors.values()) == {Mono()}


def test_attention_scale_against_papers():
    """The logit multiplier when head_dim grows (`transformer()`) and when heads grow, against each paper's claim."""
    got = {"": derive(transformer()).factors["scores0"], "_HEADS": derive(transformer(scale_heads=True)).factors["scores0"]}
    for suffix, table in (("", ref.ATTENTION_LOGIT_SCALE), ("_HEADS", ref.ATTENTION_LOGIT_SCALE_HEADS)):
        for paper, claimed in table.items():
            assert got[suffix] == claimed, f"{paper}: engine {got[suffix]}, paper {claimed}"


def test_attention_scale_without_alignment_is_1_over_sqrt_d():
    """Assume q, k stay independent and standard 1/sqrt(d) attention comes out instead."""
    d = derive(transformer(), Assumptions(activation_alignment="independent"))
    assert set(d.factors.values()) == {n("-1/2")}


def test_complete_d_p_transformer():
    d = derive(transformer(scale_heads=True, qk_norm=True, glu=True))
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


def test_attention_scale_when_heads_grow_against_autop():
    """Heads at a fixed head dimension: the logits' factor stays the base size's."""
    (factor,) = set(derive(transformer(scale_heads=True)).factors.values())
    assert {"logit_factor": "same" if factor == Mono() else factor} == ref.AUTOP_HEADS


@cache
def _traced_attention(fused, unscaled=False, proj=False):
    """Adam's rules for `Attention` (two heads, head_dim growing with the width) traced from torch."""
    d = derive_for(trace(lambda width: Attention(width, fused, unscaled, proj), attention_example, None, {"x": "BTF"},
                         axes={"width": (32, 64)}).graph, ADAM)
    assert d.issues == []
    return parameterize(d, ADAM)


def test_code_fixed_attention_logits_against_autop():
    """Logits the code divides by sqrt(head_dim) (separate or fused Q, K, V) or leaves unscaled: the engine's q / k
    split moved into AutoP's gauge (the query at muP: its offset from muP onto the key), the fused projection as derived,
    and the output projection's offset from muP (init and lr alike). muP is the engine's own rule for a projection
    outside the logits."""
    quantities = ("init_std", "lr")
    engine = {}
    for logits, unscaled in (("sqrt", False), ("unscaled", True)):
        rules = _traced_attention(False, unscaled)
        mup = rules["v.weight"]
        offsets = {(name, quantity): getattr(rules[name], quantity) - getattr(mup, quantity)
                   for name in ("q.weight", "k.weight") for quantity in quantities}
        assert len(set(offsets.values())) == 1   # one offset for init and lr: q -> c q, k -> k / c is a symmetry
        for quantity in quantities:
            engine[(logits, "W_k", quantity)] = getattr(rules["k.weight"], quantity) + offsets["q.weight", quantity]
    fused, control = _traced_attention(True, proj=True), _traced_attention(False, proj=True)["proj.weight"]
    over = {getattr(fused["proj.weight"], quantity) - getattr(control, quantity) for quantity in quantities}
    assert len(over) == 1
    engine.update({("fused", "W_qkv", quantity): getattr(fused["qkv.weight"], quantity) for quantity in quantities})
    engine[("fused", "W_o", "over_mup")] = over.pop()
    assert not [key for key in ref.KNOWN_DISAGREEMENTS if key[0] == "AUTOP_ATTENTION"]
    assert engine == ref.AUTOP_ATTENTION
