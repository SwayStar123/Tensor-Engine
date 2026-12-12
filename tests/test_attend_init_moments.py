"""Attention's init moments (`GraphModel.predicted_rms`) against execution: the position correlation rho rope and
contract carry from ids' collisions. Bands: `bands.mean`."""
import math

import torch

from tensor_engine import ADAM, Graph, Mono, derive_for, parameterize
from tensor_engine.objectives import CROSS_ENTROPY
from tensor_engine.torch_model import GraphModel, Shape
from tests import bands


def _model(graph, base, seed):
    d = derive_for(graph, ADAM)
    torch.manual_seed(seed)
    return GraphModel(graph, d, parameterize(d, ADAM), Shape(base, {"width": 1.0}, {})).double()


def _rho(t, T):
    """The mean cosine of two positions' features over the Gram of a batch, (batch, T, ...)."""
    f = t.double().reshape(t.shape[0], T, -1)
    gram = torch.einsum("bsf,buf->bsu", f, f)
    diagonal = gram.diagonal(dim1=1, dim2=2).sum()
    return float((gram.sum() - diagonal) / ((T - 1) * diagonal))


def _attention():
    """One attention block of ids at a fixed sequence (K3's), rope on queries, keys and values."""
    g = Graph(seq=Mono())
    vocab, d = g.dim("vocab"), g.dim("d_model", width=1)
    heads, head_dim = g.dim("heads", width=1), g.dim("head_dim")
    a = g.norm(g.linear(g.input("tokens", vocab), d, "embed"), "ln")
    q, k, v = (g.linear(a, (heads, head_dim), f"W_{c}") for c in "qkv")
    q, k, v = (g.rope(x, f"{c}_rope", over=head_dim) for x, c in ((q, "q"), (k, "k"), (v, "v")))
    scores = g.contract(q, k, over=head_dim, name="scores")
    o = g.reshape(g.attend(g.softmax(scores, "probs"), v, "attn"), (d,), "merge")
    g.loss(g.linear(o, vocab, "unembed"), CROSS_ENTROPY)
    return g


def _measure(graph, base, T, batch, names, statistic, seeds):
    """``statistic`` of each named tensor per seed, and the model's (rms, rho) predictions."""
    draws = {name: [] for name in names}
    for seed in range(seeds):
        model = _model(graph, base, seed)
        gen = torch.Generator().manual_seed(100 + seed)
        ids = torch.randint(0, base["vocab"], (batch, T), generator=gen)
        with torch.no_grad():
            _, record = model(ids, record=True)
        for name in names:
            draws[name].append(statistic(record[name][0], T))
    return draws, model.predicted_rms(T, with_rho=True)


def test_rope_and_contract_carry_the_ids_position_correlation():
    """Ids collide at 1 / vocab, so two positions' queries, keys and values share a copy: rope turns it by the planes'
    angle difference (rho times the mean cosine) and the scores of two query rows read one key (rho of the queries).
    Before, both predicted rho 0, which every band excludes."""
    base, T = {"vocab": 4, "d_model": 256, "heads": 16, "head_dim": 16}, 32
    names = ("q_rope", "v_rope", "scores")
    draws, predicted = _measure(_attention(), base, T, 256, ("W_q",) + names, _rho, seeds=10)
    assert math.isclose(predicted["W_q"][0][1], 1 / 4)
    for name in names:
        rho = predicted[name][0][1]
        half = bands.mean(draws[name], tests=len(names))
        mean = sum(draws[name]) / len(draws[name])
        assert abs(mean - rho) <= half < abs(mean), (name, draws[name], rho, half)

