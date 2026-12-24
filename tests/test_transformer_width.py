"""Width rules for transformers: attention scaling, QK-norm, GLU, and Complete(d)P."""
import math
from fractions import Fraction

import pytest
import torch
import torch.nn.functional as F
from torch import nn

from tensor_engine import ADAM, CROSS_ENTROPY, Assumptions, Mono, derive, derive_for, parameterize, rescaling, trace
from tensor_engine.frontend import multiplier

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


class _QKNormBlock(nn.Module):
    """Pre-norm block over width (2 heads), QK-norm and a literal 1/sqrt(d_head); a unit gain marker on q or the
    logits."""

    def __init__(self, d, mark):
        super().__init__()
        self.mark, self.heads, dh = mark, 2, d // 2
        self.emb = nn.Embedding(16, d)
        self.norm1, self.norm2, self.norm3 = (nn.RMSNorm(d, eps=1e-6, elementwise_affine=False) for _ in range(3))
        self.q, self.k, self.v, self.o = (nn.Linear(d, d, bias=False) for _ in range(4))
        self.up, self.down = nn.Linear(d, 4 * d, bias=False), nn.Linear(4 * d, d, bias=False)
        self.out = nn.Linear(d, 16, bias=False)
        self.q_norm, self.k_norm = (nn.RMSNorm(dh, eps=1e-6, elementwise_affine=False) for _ in range(2))
        self.scale = 1 / math.sqrt(dh)
        self.register_buffer("blind", ~torch.ones(4, 4, dtype=torch.bool).tril())

    def forward(self, tok):
        x = self.emb(tok)
        z = self.norm1(x)
        b, s, d = z.shape
        q, k, v = (p.reshape(b, s, self.heads, d // self.heads) for p in (self.q(z), self.k(z), self.v(z)))
        q, k = self.q_norm(q), self.k_norm(k)
        if self.mark == "q":
            q = multiplier(q, "gain")
        q, k, v = (p.transpose(1, 2) for p in (q, k, v))
        scores = torch.matmul(q, k.transpose(-1, -2)) * self.scale
        if self.mark == "logit":
            scores = multiplier(scores, "gain")
        a = torch.matmul(F.softmax(scores.masked_fill(self.blind, float("-inf")), dim=-1), v)
        x = x + self.o(a.transpose(1, 2).reshape(b, s, d))
        x = x + self.down(F.gelu(self.up(self.norm2(x))))
        return self.out(self.norm3(x))


def test_free_multiplier_coefficients_do_not_depend_on_where_it_is_written():
    """A free multiplier's derived coefficients do not depend on where a mathematically identical one is written."""
    tok = torch.randint(0, 16, (4, 4), generator=torch.Generator().manual_seed(0))
    got = {}
    for mark in ("logit", "q"):
        traced = trace(lambda **at: _QKNormBlock(at["width"], mark), lambda m: (tok,), widths=None,
                       layouts={"tok": "BT"}, axes={"width": (16, 32)}, objective=CROSS_ENTROPY)
        d = derive_for(traced.graph, ADAM)
        rules = parameterize(d, ADAM)
        got[mark] = (d.factors["gain"],
                     {p: (rules[p].lr, rules[p].eps) for p in ("q.weight", "k.weight", "emb.weight")})
    assert got["logit"] == got["q"] and got["q"][0] == n("-1/2")


def test_attention_scale_when_heads_grow_against_autop():
    """Heads at a fixed head dimension: the logits' factor stays the base size's."""
    (factor,) = set(derive(transformer(scale_heads=True)).factors.values())
    assert {"logit_factor": ref.AUTOP_UNCHANGED if factor == Mono() else factor} == ref.AUTOP_HEADS


@cache
def _traced_attention(fused, unscaled=False, proj=False):
    """Adam's derivation of `Attention` (two heads, head_dim growing with the width) traced from torch, and its rules."""
    d = derive_for(trace(lambda width: Attention(width, fused, unscaled, proj), attention_example, None, {"x": "BTF"},
                         axes={"width": (32, 64)}).graph, ADAM)
    assert d.issues == []
    return d, parameterize(d, ADAM)


def test_code_fixed_attention_logits_against_autop():
    """Logits the code divides by sqrt(head_dim) (separate or fused Q, K, V) or leaves unscaled. Separate: the engine's
    rules moved along its own exact q / k gauge (`rescaling.gauges`, `rescaling.moved_rule`) to AutoP's point, the
    query at muP (the engine's rule for v, a projection outside the logits). Fused: the projection as derived, and the
    output projection's offset from a separate-projection control (init and lr alike)."""
    quantities = ("init_std", "lr")
    engine = {}
    for logits, unscaled in (("sqrt", False), ("unscaled", True)):
        d, rules = _traced_attention(False, unscaled)
        (direction,) = [v for g in rescaling.gauges(d.graph, ADAM) if not g.stated for v in g.basis
                        if {"q.weight", "k.weight"} <= set(v) <= {"q.weight", "q.bias", "k.weight", "k.bias"}]
        unit = (rules["v.weight"].init_std - rules["q.weight"].init_std) * Fraction(1, direction["q.weight"])
        moved = {name: rescaling.moved_rule(rules[name], unit * k, ADAM, d.params[name])
                 for name, k in direction.items()}
        assert {q: moved["q.weight"][q] for q in quantities} == {q: getattr(rules["v.weight"], q) for q in quantities}
        engine.update({(logits, "W_k", q): moved["k.weight"][q] for q in quantities})
    fused, control = _traced_attention(True, proj=True)[1], _traced_attention(False, proj=True)[1]
    over = {getattr(fused["proj.weight"], q) - getattr(control["proj.weight"], q) for q in quantities}
    assert len(over) == 1
    engine.update({("fused", "W_qkv", q): getattr(fused["qkv.weight"], q) for q in quantities})
    engine[("fused", "W_o", "over_mup")] = over.pop()
    assert not [key for key in ref.KNOWN_DISAGREEMENTS if key[0] == "AUTOP_ATTENTION"]
    assert engine == ref.AUTOP_ATTENTION
