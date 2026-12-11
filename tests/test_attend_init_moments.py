"""Attention's init moments (`GraphModel.predicted_rms`) against execution: the position correlation rho rope and
contract carry from ids' collisions, and the two dependences attend's rule does not yet read (open: findings
2026-12-11 'Unit scaling divided the delta rule's gates off their facts; ...'). Bands: `bands.mean`."""
import math

import torch
import torch.nn.functional as F

from tensor_engine import ADAM, Graph, Mono, derive_for, parameterize
from tensor_engine.model_zoo import models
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


def _attention(kv_rank=False, rope=False):
    """One attention block of ids at a fixed sequence (K3's): rope on queries, keys and values, or keys and values
    read a normed fixed-rank latent (MLA's KV latent)."""
    g = Graph(seq=Mono())
    vocab, d = g.dim("vocab"), g.dim("d_model", width=1)
    heads, head_dim = g.dim("heads", width=1), g.dim("head_dim")
    a = g.norm(g.linear(g.input("tokens", vocab), d, "embed"), "ln")
    source = g.norm(g.linear(a, g.dim("rank"), "W_c"), "c") if kv_rank else a
    q = g.linear(a, (heads, head_dim), "W_q")
    k, v = (g.linear(source, (heads, head_dim), f"W_{c}") for c in "kv")
    if rope:
        q, k, v = (g.rope(x, f"{c}_rope", over=head_dim) for x, c in ((q, "q"), (k, "k"), (v, "v")))
    scores = g.contract(q, k, over=head_dim, name="scores")
    o = g.reshape(g.attend(g.softmax(scores, "probs"), v, "attn"), (d,), "merge")
    g.loss(g.linear(o, vocab, "unembed"), CROSS_ENTROPY)
    return g


def _measure(graph, base, T, batch, names, statistic, seeds, value_ids=False):
    """``statistic`` of each named tensor per seed, and the model's (rms, rho) predictions."""
    draws = {name: [] for name in names}
    for seed in range(seeds):
        model = _model(graph, base, seed)
        gen = torch.Generator().manual_seed(100 + seed)
        ids = torch.randint(0, base["vocab"], (batch, T), generator=gen)
        inputs = None
        if value_ids:
            inputs = {"value_tokens": F.one_hot(torch.randint(0, base["vocab"], (batch, T), generator=gen),
                                                base["vocab"]).double()}
        with torch.no_grad():
            _, record = model(ids, record=True, inputs=inputs)
        for name in names:
            draws[name].append(statistic(record[name][0], T))
    return draws, model.predicted_rms(T, with_rho=True)


def test_rope_and_contract_carry_the_ids_position_correlation():
    """Ids collide at 1 / vocab, so two positions' queries, keys and values share a copy: rope turns it by the planes'
    angle difference (rho times the mean cosine) and the scores of two query rows read one key (rho of the queries).
    Before, both predicted rho 0, which every band excludes."""
    base, T = {"vocab": 4, "d_model": 256, "heads": 16, "head_dim": 16}, 32
    names = ("q_rope", "v_rope", "scores")
    draws, predicted = _measure(_attention(rope=True), base, T, 256, ("W_q",) + names, _rho, seeds=10)
    assert math.isclose(predicted["W_q"][0][1], 1 / 4)
    for name in names:
        rho = predicted[name][0][1]
        half = bands.mean(draws[name], tests=len(names))
        mean = sum(draws[name]) / len(draws[name])
        assert abs(mean - rho) <= half < abs(mean), (name, draws[name], rho, half)


def _mean_square(t, T):
    return float(t.double().pow(2).mean())


def test_attend_reads_scores_and_values_of_one_latent_as_independent():
    """Keys and values read one normed rank-16 latent at a fixed sequence (K3's MLA), so a value's direction tilts its
    own score: ms(attn) / ms(v) gains sigma^2 (1 - S2 - 6 S3 + 6 Q) / rank over the row law's S2 (Stein, Gaussian
    latent). Provenance records shared operands only over a growing count (a growing sequence refuses the moment), so
    at a fixed one attend predicts as if independent: K3's attend pre-scale runs ~20% above. Fails until attend
    reads it."""
    base = {"vocab": 256, "d_model": 512, "heads": 32, "head_dim": 16, "rank": 16}
    draws, predicted = _measure(_attention(kv_rank=True), base, 64, 64, ("attn",), _mean_square, seeds=6)
    ms = predicted["attn"][0][0] ** 2
    assert abs(sum(draws["attn"]) / 6 - ms) <= bands.mean(draws["attn"]), (draws["attn"], ms)


def test_attend_reads_the_tied_keys_of_repeated_ids():
    """Repeated ids give equal keys, so a row's scores tie at 1 / vocab of its pairs and its weights spread less than
    the row law's i.i.d. scores: the predicted RMS of attending ids' own values runs 5% above at vocab 4, T = 32 (0.7%
    at vocab 256). Fails until the row law reads the scores' rho."""
    base = {"vocab": 4, "d_model": 2048, "heads": 64, "head_dim": 32}
    graph = models.attention_block("plain", own_values=True)
    draws, predicted = _measure(graph, base, 32, 256, ("attn",), _mean_square, seeds=6, value_ids=True)
    ms = predicted["attn"][0][0] ** 2
    assert abs(sum(draws["attn"]) / 6 - ms) <= bands.mean(draws["attn"]), (draws["attn"], ms, math.sqrt(ms))
