"""attend's softmax weights gate the next norm's statistic (`Stat.gated`) exactly where the output's per-head factor
p^T G p keeps a Theta(1) spread over inits: order-1 weight fluctuations shared along a growing value axis (read from
the logits' init scale under the model's rules, `GraphModel.forward_scale`), or a values' Gram G that is a fixed-size
random draw (`Stat.random_gram`: an ALBERT-style fixed-size embedding, even with mu-P's vanishing logits). Checked
against the executed attention output's row mean square over inits: under mu-P it concentrates with heads growing (an
independent factor per head), with head_dim growing (1/d scores vanish) and after a soft MoE whose fixed-size router
draw reaches the stream only as vanishing-logit weights; 1/sqrt(head_dim) scores at standard q / k init with head_dim
growing (the negative control) and the fixed-size bottleneck keep a Theta(1) relative spread."""
from dataclasses import replace
from fractions import Fraction
from functools import lru_cache

import numpy as np
import pytest
import torch

from tensor_engine import ADAM, Graph, Mono, derive_for, parameterize
from tensor_engine.primitives.base import UnsupportedFirstStepError
from tensor_engine.errors import FirstStepRefused
from tensor_engine.step_constants import step_constants
from tensor_engine.torch_model import GraphModel, Shape
from tensor_engine.torch_optim import DEFAULT_BETAS
from tensor_engine.validate import _ratios_of
from tests.step_constants_cases import hashed_seeds

SEED_BLOCK = 17                     # `hashed_seeds` block of this file
HALF = Mono.of(width=Fraction(-1, 2))
BASE = {"vocab": 512, "d_model": 8, "heads": 2, "head_dim": 4, "kv": 1, "m": 4, "experts": 4, "ff": 8}
SEQ, SEEDS, WIDTHS = 8, 200, (8.0, 64.0)
# regime -> (the dim growing with width, a fixed score scale (None: derived), standard q / k init, keys grow with width,
# a fixed-size embedding of m entries normalised and mapped up to d_model, a soft MoE over fixed experts before attention)
REGIMES = {"heads": ("heads", None, False, False, False, False),
           "head_dim": ("head_dim", None, False, False, False, False),
           "control": ("head_dim", HALF, True, False, False, False),
           "bottleneck_heads": ("heads", None, False, False, True, False),
           "bottleneck_head_dim": ("head_dim", None, False, False, True, False),
           "moe": ("head_dim", None, False, False, False, True)}
# whether the executed statistic concentrates (pinned from `test_the_executed_statistic_concentrates_as_pinned`)
CONCENTRATES = {"heads": True, "head_dim": True, "control": False, "bottleneck_heads": False,
                "bottleneck_head_dim": False, "moe": True}
KEYS = ("head_dim", HALF, True, True, False, False)  # keys growing with head_dim at order-1 scores: refused before the gate


def block(grow: str, scale: Mono | None, final_norm: bool, keys_grow: bool, bottleneck: bool, moe: bool,
          copied_qk: bool = False) -> Graph:
    g = Graph(seq=Mono.of(width=1) if keys_grow else Mono())
    vocab, d = g.dim("vocab"), g.dim("d_model", width=1)
    heads, head_dim = ((g.dim("heads", width=1), g.dim("head_dim")) if grow == "heads"
                       else (g.dim("heads"), g.dim("head_dim", width=1)))
    tokens = g.input("tokens", vocab)
    h = (g.linear(g.norm(g.linear(tokens, g.dim("m"), "embed"), "ln_e", gain=False), d, "up") if bottleneck
         else g.linear(tokens, d, "embed"))
    if moe:             # a fixed-size router's softmax weighing fixed experts: its draw reaches the stream as weights only
        experts, x = g.dim("experts"), g.norm(h, "ln_m")
        weights = g.feature_softmax(g.linear(x, experts, "router"), experts, "gates")
        values = g.linear(g.act(g.linear(x, g.dim("ff", width=1), "up"), "relu", "hidden"), (experts, d), "experts")
        h = g.add(h, g.mix(weights, values, experts, "moe"), "res_m")
    a = g.norm(h, "ln")
    v = g.linear(a, (heads, head_dim), "W_v")
    if copied_qk:       # one shared q / k head copied onto every head: the weights are shared, not independent per head
        kv = g.dim("kv")
        q, k = (g.expand(g.linear(a, (kv, head_dim), f"W_{c}"), (heads, head_dim), f"{c}_rep", new=()) for c in "qk")
    else:
        q, k = (g.linear(a, (heads, head_dim), f"W_{c}") for c in "qk")
    fixed = {"scale": scale} if scale is not None else {"scale": None, "free_axes": ("width",)}
    scores = g.contract(q, k, over=head_dim, name="scores", **fixed)
    o = g.reshape(g.attend(g.softmax(scores, "probs"), v, "attn"), (d,), "merge")
    h = g.add(h, g.linear(o, d, "W_o"), "res")
    g.loss(g.linear(g.norm(h, "ln_f") if final_norm else h, vocab, "unembed"))
    return g


@lru_cache(maxsize=None)
def derived(regime: str, final_norm: bool):
    grow, scale, standard, keys_grow, bottleneck, moe = (REGIMES | {"keys": KEYS})[regime]
    graph = block(grow, scale, final_norm, keys_grow, bottleneck, moe)
    d = derive_for(graph, ADAM)
    rules = parameterize(d, ADAM)
    if standard:        # q, k at 1/sqrt(fan_in): the derivation's smaller init would make the scores vanish
        rules = {n: replace(r, init_std=HALF) if n in ("W_q", "W_k") else r for n, r in rules.items()}
    return graph, d, rules


def model(regime: str, width: float, final_norm: bool = False) -> GraphModel:
    graph, d, rules = derived(regime, final_norm)
    return GraphModel(graph, d, rules, Shape(BASE, _ratios_of({"width": width}), {})).double()


def verdict(regime: str) -> bool:
    found = step_constants(model(regime, 1.0), ADAM, betas=DEFAULT_BETAS, seq_len=SEQ)
    return found.forward["attn"][0].gated


def sequence(regime: str, width: float) -> int:
    return round(SEQ * width) if (REGIMES | {"keys": KEYS})[regime][3] else SEQ


def executed_cv(regime: str, width: float) -> np.ndarray:
    """Per query position, the coefficient of variation over inits of the attention output's row mean square."""
    tokens = torch.arange(sequence(regime, width)).reshape(1, -1)
    ms = []
    for seed in hashed_seeds(SEEDS, SEED_BLOCK):
        torch.manual_seed(seed)
        with torch.no_grad():
            _, recorded = model(regime, width)(tokens, record=True)
        ms.append(recorded["merge"][0][0].pow(2).mean(-1).numpy())
    ms = np.array(ms)
    return ms.std(0) / ms.mean(0)


@pytest.mark.parametrize("regime", REGIMES)
def test_the_weights_gate_exactly_where_the_executed_statistic_does_not_concentrate(regime):
    assert verdict(regime) is not CONCENTRATES[regime]


@pytest.mark.parametrize("regime", REGIMES)
def test_a_norm_after_gated_weights_refuses_and_after_ungated_ones_does_not(regime):
    run = lambda: step_constants(model(regime, 1.0, final_norm=True), ADAM, betas=DEFAULT_BETAS, seq_len=SEQ)
    if verdict(regime):
        with pytest.raises(UnsupportedFirstStepError, match="Stat.gated"):
            run()
    else:
        run()


def test_a_growing_key_count_at_order_one_scores_is_refused_before_the_gate():
    with pytest.raises(FirstStepRefused, match="growing along width"):
        step_constants(model("keys", 1.0), ADAM, betas=DEFAULT_BETAS, seq_len=SEQ)


def test_heads_sharing_one_copied_query_and_key_gate_though_heads_grow():
    graph = block("heads", None, True, False, False, False, copied_qk=True)
    d = derive_for(graph, ADAM)
    m = GraphModel(graph, d, parameterize(d, ADAM), Shape(BASE, _ratios_of({"width": 1.0}), {})).double()
    with pytest.raises(UnsupportedFirstStepError, match="Stat.gated"):
        step_constants(m, ADAM, betas=DEFAULT_BETAS, seq_len=SEQ)


def test_a_fixed_size_draw_reaches_the_values_gram_only_where_it_survives():
    """Weights (the MoE router's softmax) and a summand whose init share vanishes (mu-P's d -> m -> d branch) carry no
    random Gram on; a bottleneck mapped up does."""
    found = {regime: step_constants(model(regime, 1.0), ADAM, betas=DEFAULT_BETAS, seq_len=SEQ).forward
             for regime in ("moe", "bottleneck_head_dim")}
    assert found["moe"]["router"][0].random_gram and not found["moe"]["res_m"][0].random_gram
    assert found["bottleneck_head_dim"]["W_v"][0].random_gram
    g = Graph()
    vocab, d, m = g.dim("vocab"), g.dim("d_model", width=1), g.dim("m")
    h = g.linear(g.input("tokens", vocab), d, "embed")
    h = g.add(h, g.linear(g.linear(g.norm(h, "ln_b"), m, "down"), d, "up"), "res_b")
    g.loss(g.linear(h, vocab, "unembed"))
    derivation = derive_for(g, ADAM)
    m = GraphModel(g, derivation, parameterize(derivation, ADAM), Shape(BASE, _ratios_of({"width": 1.0}), {})).double()
    assert m.forward_scale("up").get("width") < 0
    stats = step_constants(m, ADAM, betas=DEFAULT_BETAS, seq_len=SEQ).forward
    assert stats["up"][0].random_gram and not stats["res_b"][0].random_gram


@pytest.mark.slow
@pytest.mark.parametrize("regime", REGIMES)
def test_the_executed_statistic_concentrates_as_pinned(regime):
    # positions >= 1 (the first query sees one key: its weight is 1). Concentration shrinks the CV like 1/sqrt(8) = 0.35
    # from width 8 to 64; a CV over 200 seeds has a relative standard error of about 1/20 (measured: `findings_log.md`)
    small, large = (executed_cv(regime, w)[1:].mean() for w in WIDTHS)
    assert large / small < 0.45 if CONCENTRATES[regime] else large / small > 0.6, (small, large)
