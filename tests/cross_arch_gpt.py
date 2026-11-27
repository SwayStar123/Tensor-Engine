"""The plain and factorised query graphs shared by the architecture matching tests."""
from tensor_engine.objectives import CROSS_ENTROPY
import pickle
from dataclasses import replace

from tensor_engine import ADAM, Graph, derive_for, parameterize
from tensor_engine.graph import POSITION_INDEX
from tests.disk_cache import payload


GPT_BASE = {"vocab": 64, "ctx": 16, "d_model": 32, "heads": 2, "head_dim": 16, "d_ff": 64, "rank": 16}


def _gpt(n_layers: int = 2, latent: bool = False) -> Graph:
    """`model_zoo.models.gpt` without biases; ``latent``: each query projection factorised through a fixed rank and a
    norm (W_qb(norm(W_qa a)), MLA's query path)."""
    g = Graph()
    vocab, ctx, rank = g.dim("vocab"), g.dim("ctx"), g.dim("rank")
    d, heads, head_dim = g.dim("d_model", width=1), g.dim("heads", width=1), g.dim("head_dim")
    d_ff = g.dim("d_ff", width=1)
    x = g.add(g.linear(g.input("tokens", vocab), d, "wte"),
              g.linear(g.input("positions", ctx, encoding=POSITION_INDEX), d, "wpe"), "embed")
    for i in range(n_layers):
        a = g.norm(x, f"ln1_{i}")
        q = (g.linear(g.norm(g.linear(a, rank, f"W_qa{i}"), f"q_norm{i}"), (heads, head_dim), f"W_qb{i}") if latent
             else g.linear(a, (heads, head_dim), f"W_q{i}"))
        k, v = (g.linear(a, (heads, head_dim), f"W_{c}{i}") for c in "kv")
        scores = g.contract(q, k, over=head_dim, name=f"scores{i}", scale=None, free_axes=("width",))
        o = g.attend(g.softmax(scores, f"probs{i}"), v, f"attn{i}")
        x = g.add(x, g.linear(g.reshape(o, (d,), f"merge{i}"), d, f"W_o{i}"), f"res_attn{i}")
        u = g.act(g.linear(g.norm(x, f"ln2_{i}"), d_ff, f"W_up{i}"), "gelu", name=f"act{i}")
        x = g.add(x, g.linear(u, d, f"W_down{i}"), f"res_mlp{i}")
    g.loss(g.linear(g.norm(x, "ln_f"), vocab, "head"), CROSS_ENTROPY)
    return g


def build_gpt_setup(latent: bool) -> bytes:
    graph = _gpt(1, latent=latent)
    derivation = derive_for(graph, ADAM)
    rules = parameterize(derivation, ADAM)
    # Materialize the local builder's result and discard the process-local identity cache and row memo.
    derivation = replace(derivation, desiderata_built=derivation.desiderata, desiderata_builder=None, orders_memo={},
                         row_floors=None)
    return pickle.dumps((graph, derivation, rules))


def gpt_setup(latent: bool):
    return pickle.loads(payload("cross-arch-gpt", "tests.cross_arch_gpt:build_gpt_setup", (latent,)))
