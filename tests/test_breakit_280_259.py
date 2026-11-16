"""Break-it counterexamples for #280 (mHC latent) and #259 (attend gate); each fails on the PR heads it was found on.

#280: a one-iteration Sinkhorn's last (column) normalisation annihilates a cotangent constant along its rows only up to
its eps, a real O(eps) gradient that `along.cancelled` tests against the rounding bound gamma_n. At eps 1e-6 the residue
straddles that bound (refused); at eps 1e-3 it is kept at every draw and the stack derives, W_res0 / S_res0 2.4x / 2.6x
of the executed step.

#259: a drawn bias over head_dim shared by growing heads is a fixed-size random draw in the values' Gram (|b|^2 on every
pair of positions); `Stat.random_gram` is set by `linear` only, so the attention output is read ungated while its row
mean square keeps CV ~0.5 at width ratios 1 / 8 / 64 (the unbiased graph: 0.61 / 0.22 / 0.077)."""
import numpy as np
import pytest
import torch

from tensor_engine import ADAM, Graph, derive_for, parameterize
from tensor_engine.errors import FirstStepRefused
from tensor_engine.model_zoo.models import multi_stream
from tensor_engine.step_constants import step_constants
from tensor_engine.torch_model import GraphModel, Shape
from tensor_engine.torch_optim import DEFAULT_BETAS
from tensor_engine.validate import _ratios_of
from tests import test_first_step_mhc as mhc
from tests.step_constants_cases import hashed_seeds

ATTEND_BASE = {"vocab": 512, "d_model": 8, "heads": 2, "head_dim": 4}
SEQ, SEEDS, SEED_BLOCK = 8, 200, 91


@pytest.mark.slow
def test_a_one_iteration_sinkhorn_stack_at_a_larger_eps_refuses_or_matches_execution():
    mhc.CASES["multi_stream_iters1_eps1e-3"] = (lambda: multi_stream(blocks=2, iters=1, eps=1e-3), mhc.BASE, {})
    try:
        predicted = mhc._predict("multi_stream_iters1_eps1e-3", "adam")
    except FirstStepRefused:
        return
    assert mhc._misses("multi_stream_iters1_eps1e-3", "adam", predicted) == []


def _biased_values(bias: bool) -> Graph:
    g = Graph()
    vocab, d = g.dim("vocab"), g.dim("d_model", width=1)
    heads, head_dim = g.dim("heads", width=1), g.dim("head_dim")
    h = g.linear(g.input("tokens", vocab), d, "embed")
    a = g.norm(h, "ln")
    q, k, v = (g.linear(a, (heads, head_dim), f"W_{c}") for c in "qkv")
    if bias:            # one drawn bias over head_dim, shared by every head and position
        v = g.bias(v, "b_v", dims=(head_dim,), zero_init=False)
    scores = g.contract(q, k, over=head_dim, name="scores", scale=None, free_axes=("width",))
    o = g.reshape(g.attend(g.softmax(scores, "probs"), v, "attn"), (d,), "merge")
    g.loss(g.linear(g.add(h, g.linear(o, d, "W_o"), "res"), vocab, "unembed"))
    return g


def _model(bias: bool, width: float) -> GraphModel:
    graph = _biased_values(bias)
    derivation = derive_for(graph, ADAM)
    return GraphModel(graph, derivation, parameterize(derivation, ADAM),
                      Shape(ATTEND_BASE, _ratios_of({"width": width}), {})).double()


def _cv(bias: bool, width: float) -> float:
    tokens = torch.arange(SEQ).reshape(1, -1)
    ms = []
    for seed in hashed_seeds(SEEDS, SEED_BLOCK):
        torch.manual_seed(seed)
        with torch.no_grad():
            _, recorded = _model(bias, width)(tokens, record=True)
        ms.append(recorded["merge"][0][0].pow(2).mean(-1).numpy()[1:])
    ms = np.array(ms)
    return float((ms.std(0) / ms.mean(0)).mean())


def test_values_carrying_a_drawn_bias_shared_by_growing_heads_gate():
    found = step_constants(_model(True, 1.0), ADAM, betas=DEFAULT_BETAS, seq_len=SEQ).forward
    assert found["attn"][0].gated


@pytest.mark.slow
@pytest.mark.parametrize("bias", [False, True])
def test_the_executed_statistic_of_biased_values_does_not_concentrate(bias):
    # the unbiased graph is the concentrating null (1 / sqrt(8) = 0.35 per factor 8 of width)
    small, large = _cv(bias, 8.0), _cv(bias, 64.0)
    assert large / small > 0.6 if bias else large / small < 0.45, (small, large)
