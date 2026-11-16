"""Break-it #259: heads growing (head_dim fixed, mu-P), the scores take a drawn (nonzero-init) bias over the keys
shared by every head and query. The heads' weights then share a fixed-size draw: is the merged output's row mean square
gated, and does it concentrate over inits?"""
import sys
import numpy as np
import torch
from tensor_engine import ADAM, Graph, Mono, derive_for, parameterize
from tensor_engine.step_constants import step_constants
from tensor_engine.torch_model import GraphModel, Shape
from tensor_engine.torch_optim import DEFAULT_BETAS
from tensor_engine.validate import _ratios_of

BASE = {"vocab": 512, "d_model": 8, "heads": 2, "head_dim": 4}
SEQ = 8
FINAL = False
NORM_O = False


def graph(kind):
    g = Graph()
    vocab, d = g.dim("vocab"), g.dim("d_model", width=1)
    heads, head_dim = g.dim("heads", width=1), g.dim("head_dim")
    h = g.linear(g.input("tokens", vocab), d, "embed")
    a = g.norm(h, "ln")
    q, k, v = (g.linear(a, (heads, head_dim), f"W_{c}") for c in "qkv")
    if kind in ("qbias", "qkbias"):     # a drawn bias over head_dim, shared by every head and position
        q = g.bias(q, "b_q", dims=(head_dim,), zero_init=False)
    if kind == "qkbias":
        k = g.bias(k, "b_k", dims=(head_dim,), zero_init=False)
    if kind == "vbias":
        v = g.bias(v, "b_v", dims=(head_dim,), zero_init=False)
    scores = g.contract(q, k, over=head_dim, name="scores", scale=None, free_axes=("width",))
    if kind == "keys":
        dims = scores.dims[-1:] if kind == "keys" else scores.dims[-2:]
        scores = g.bias(scores, "sbias", dims=dims, zero_init=False)
    o = g.reshape(g.attend(g.softmax(scores, "probs"), v, "attn"), (d,), "merge")
    if NORM_O:      # a norm reading the attention output directly (NormFormer's post-attention norm)
        o = g.norm(o, "ln_o", gain=False)
    h = g.add(h, g.linear(o, d, "W_o"), "res")
    g.loss(g.linear(g.norm(h, "ln_f") if FINAL else h, vocab, "unembed"))
    return g


def run(kind, widths, seeds):
    gr = graph(kind)
    d = derive_for(gr, ADAM)
    rules = parameterize(d, ADAM)
    m1 = GraphModel(gr, d, rules, Shape(BASE, _ratios_of({"width": 1.0}), {})).double()
    st = step_constants(m1, ADAM, betas=DEFAULT_BETAS, seq_len=SEQ).forward
    print(kind, "verdict gated:", st["attn"][0].gated, "probs random_gram:", st["probs"][0].random_gram)
    tokens = torch.arange(SEQ).reshape(1, -1)
    for w in widths:
        ms = []
        for seed in range(seeds):
            torch.manual_seed(10_000 + seed)
            m = GraphModel(gr, d, rules, Shape(BASE, _ratios_of({"width": w}), {})).double()
            with torch.no_grad():
                _, rec = m(tokens, record=True)
            ms.append(rec["merge"][0][0].pow(2).mean(-1).numpy())
        ms = np.array(ms)[:, 1:]
        cv = ms.std(0) / ms.mean(0)
        # null: CV standard error by bootstrap over seeds
        boot = []
        rng = np.random.default_rng(0)
        for _ in range(200):
            s = ms[rng.integers(0, len(ms), len(ms))]
            boot.append((s.std(0) / s.mean(0)).mean())
        print(f"{kind} width {w:>6}: mean CV {cv.mean():.4f} (bootstrap SE {np.std(boot):.4f})", flush=True)


if __name__ == "__main__":
    kind = sys.argv[1]
    FINAL = len(sys.argv) > 4
    if FINAL:
        gr = graph(kind)
        d = derive_for(gr, ADAM)
        m1 = GraphModel(gr, d, parameterize(d, ADAM), Shape(BASE, _ratios_of({"width": 1.0}), {})).double()
        try:
            step_constants(m1, ADAM, betas=DEFAULT_BETAS, seq_len=SEQ)
            print(kind, "final norm: DERIVES")
        except Exception as e:
            print(kind, "final norm: REFUSED", type(e).__name__, str(e)[:300])
        sys.exit()
    run(kind, [float(x) for x in sys.argv[2].split(",")], int(sys.argv[3]))
