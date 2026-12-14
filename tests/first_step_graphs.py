"""Graphs the refusal plants read: a pool, a sink attention, and a tanh-norm-readout model for `tp.kappa`."""
from tensor_engine import ADAM, Graph, Mono, derive_for, parameterize
from tensor_engine.graph import DENSE
from tensor_engine.objectives import CROSS_ENTROPY
from tensor_engine.torch_model import GraphModel, Shape
from tensor_engine.validate import _ratios_of

BASE = {"feats": 16, "d": 32, "d2": 64, "block": 4, "classes": 8}
BATCH, SEQ = 4, 16                  # four blocks of four positions
SINK_BASE = {"feats": 16, "vocab": 16, "d": 32, "heads": 8, "head_dim": 2, "classes": 8}
RADIAL_WIDTH = 32


def pool_graph(overlap=False, bias=False, zero_logits=False, shared=False, random_bias=False, chain=False):
    """x -> W_in -> W_v (values) and x_z -> W_z (logits) pooled over blocks of r, read out by W_out at the pooled
    positions; ``shared``: both maps read W_in's output h ("norm": both read its RMS norm); ``chain``: x -> W_a (d1)
    -> W_in."""
    g = Graph()
    d = g.dim("d", width=1)
    x = g.input("x", g.dim("feats"), encoding=DENSE)
    h = g.linear(g.linear(x, g.dim("d1", width=1), "W_a") if chain else x, d, "W_in")
    if shared == "norm":
        h = g.norm(h, "t", gain=False)
    source = h if shared else g.input("x_z", d, encoding=DENSE)
    wide = g.dim("d2", width=1) if overlap else d
    values, logits = g.linear(h, wide, "W_v"), g.linear(source, wide, "W_z", zero_init=zero_logits)
    pooled = g.pool(values, logits, g.dim("block"), "pooled", overlap=overlap, out=(d,), bias=bias,
                    zero_init=not random_bias)
    g.loss(g.linear(pooled, g.dim("classes"), "W_out"), CROSS_ENTROPY)
    return g


def sink_attention(keys: str = "dense", values: str = "dense", zero_init: bool = True, sink: bool = True,
                   key_bias: bool = False) -> Graph:
    """Causal attention with a learned sink per head (``sink``; else a plain softmax, the control); queries from dense
    inputs, keys and values from dense inputs (uncorrelated across positions) or a token lookup (``"tokens"``: two
    positions share a token, so correlated); ``key_bias``: a randomly initialised bias shared by the keys."""
    g = Graph()
    feats, vocab, d = g.dim("feats"), g.dim("vocab"), g.dim("d", width=1)
    heads, hd = g.dim("heads"), g.dim("head_dim", width=1)
    dense = g.linear(g.input("x", feats, encoding=DENSE), d, "W_in")
    embed = g.linear(g.input("tokens", vocab), d, "embed") if "tokens" in (keys, values) else None
    source = {"dense": dense, "tokens": embed}
    q, k, v = (g.linear(x, (heads, hd), name) for x, name in ((dense, "W_q"), (source[keys], "W_k"),
                                                              (source[values], "W_v")))
    k = g.bias(k, "b_k", zero_init=False) if key_bias else k
    scores = g.contract(q, k, over=hd, name="scores", scale=Mono.of(width=-1))
    probs = (g.sink_softmax(scores, "probs", sink="sink", mask="causal", zero_init=zero_init) if sink
             else g.softmax(scores, "probs"))
    g.loss(g.linear(g.attend(probs, v, "attended"), g.dim("classes"), "W_out"), CROSS_ENTROPY)
    return g


def radial_model(k: int) -> GraphModel:
    """x -> W_in -> tanh -> W -> eps-free RMSNorm (gain) -> out with ``k`` output classes."""
    g = Graph()
    n = g.dim("hidden", width=1)
    h = g.act(g.linear(g.input("x", g.dim("in")), n, "W_in"), "tanh")
    z = g.norm(g.linear(h, n, "W"), "norm", eps=0.0)
    g.loss(g.linear(z, g.dim("out"), "out"), CROSS_ENTROPY)
    derivation = derive_for(g, ADAM)
    return GraphModel(g, derivation, parameterize(derivation, ADAM),
                      Shape({"in": 8, "hidden": 1, "out": k}, _ratios_of({"width": float(RADIAL_WIDTH)}), {}))
