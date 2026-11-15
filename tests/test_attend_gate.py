"""attend's softmax weights gate the next norm's statistic (`Stat.gated`) exactly where order-1 weight fluctuations are
shared along a growing value axis (`attend._shared_weight_noise`): read from the logits' init scale under the model's
rules (`GraphModel.forward_scale`) and the value dims past the weights'. Checked against the executed attention
output's row mean square over inits at a fixed sequence: under muP it concentrates with heads growing (an independent
factor per head) and with head_dim growing (1/d scores vanish); 1/sqrt(head_dim) scores at standard q / k init with
head_dim growing (the negative control) keep a Theta(1) relative spread."""
from dataclasses import replace
from fractions import Fraction
from functools import lru_cache

import numpy as np
import pytest
import torch

from tensor_engine import ADAM, Graph, Mono, derive_for, parameterize
from tensor_engine.primitives.base import UnsupportedFirstStepError
from tensor_engine.step_constants import step_constants
from tensor_engine.torch_model import GraphModel, Shape
from tensor_engine.torch_optim import DEFAULT_BETAS
from tensor_engine.validate import _ratios_of
from tests.step_constants_cases import hashed_seeds

SEED_BLOCK = 17                     # `hashed_seeds` block of this file
HALF = Mono.of(width=Fraction(-1, 2))
BASE = {"vocab": 16, "d_model": 8, "heads": 2, "head_dim": 4}
SEQ, SEEDS, WIDTHS = 8, 200, (8.0, 64.0)
# regime -> (the dim growing with width, a fixed score scale (None: derived), standard q / k init)
REGIMES = {"heads": ("heads", None, False), "head_dim": ("head_dim", None, False), "control": ("head_dim", HALF, True)}
GATED = {"heads": False, "head_dim": False, "control": True}
# the scores' init scale: order 1 on fixed value dims (heads growing), vanishing (muP's 1/d), order 1 on growing ones
SCORES = {"heads": Mono(), "head_dim": HALF, "control": Mono()}


def block(grow: str, scale: Mono | None, final_norm: bool) -> Graph:
    g = Graph(seq=Mono())
    vocab, d = g.dim("vocab"), g.dim("d_model", width=1)
    heads, head_dim = ((g.dim("heads", width=1), g.dim("head_dim")) if grow == "heads"
                       else (g.dim("heads"), g.dim("head_dim", width=1)))
    h = g.linear(g.input("tokens", vocab), d, "embed")
    a = g.norm(h, "ln")
    q, k, v = (g.linear(a, (heads, head_dim), f"W_{c}") for c in "qkv")
    fixed = {"scale": scale} if scale is not None else {"scale": None, "free_axes": ("width",)}
    scores = g.contract(q, k, over=head_dim, name="scores", **fixed)
    o = g.reshape(g.attend(g.softmax(scores, "probs"), v, "attn"), (d,), "merge")
    h = g.add(h, g.linear(o, d, "W_o"), "res")
    g.loss(g.linear(g.norm(h, "ln_f") if final_norm else h, vocab, "unembed"))
    return g


@lru_cache(maxsize=None)
def derived(regime: str, final_norm: bool):
    grow, scale, standard = REGIMES[regime]
    graph = block(grow, scale, final_norm)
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


def executed_cv(regime: str, width: float) -> np.ndarray:
    """Per query position, the coefficient of variation over inits of the attention output's row mean square."""
    tokens = torch.arange(SEQ).reshape(1, SEQ)
    ms = []
    for seed in hashed_seeds(SEEDS, SEED_BLOCK):
        torch.manual_seed(seed)
        with torch.no_grad():
            _, recorded = model(regime, width)(tokens, record=True)
        ms.append(recorded["merge"][0][0].pow(2).mean(-1).numpy())
    ms = np.array(ms)
    return ms.std(0) / ms.mean(0)


@pytest.mark.parametrize("regime", REGIMES)
def test_the_gate_verdict_reads_the_logits_scale_under_the_rules(regime):
    assert model(regime, 1.0).forward_scale("scores") == SCORES[regime]
    assert verdict(regime) is GATED[regime]


@pytest.mark.parametrize("regime", REGIMES)
def test_a_norm_after_gated_weights_refuses_and_after_ungated_ones_does_not(regime):
    run = lambda: step_constants(model(regime, 1.0, final_norm=True), ADAM, betas=DEFAULT_BETAS, seq_len=SEQ)
    if GATED[regime]:
        with pytest.raises(UnsupportedFirstStepError, match="Stat.gated"):
            run()
    else:
        run()


@pytest.mark.slow
@pytest.mark.parametrize("regime", REGIMES)
def test_the_verdict_matches_whether_the_executed_statistic_concentrates(regime):
    # positions >= 1 (the first query sees one key: its weight is 1). Concentration shrinks the CV like 1/sqrt(8) = 0.35
    # from width 8 to 64; a CV over 200 seeds has a relative standard error of about 1/20. Measured: heads 0.233 ->
    # 0.080, head_dim 0.242 -> 0.084, control 0.330 -> 0.268 (0.598 at width 1: the values' own chi^2 part concentrates)
    small, large = (executed_cv(regime, w)[1:].mean() for w in WIDTHS)
    assert large / small > 0.6 if verdict(regime) else large / small < 0.45, (small, large)
