"""F200-S09 finding 1: a key mask whose rows are structurally empty derives with no refusal, issue or statement.
Run from the repo root with the verified core built."""
import warnings

import torch

warnings.simplefilter("ignore")
from tensor_engine import ADAM, Graph, Mono, derive_for, parameterize
from tensor_engine.graph import DENSE
from tensor_engine.objectives import CROSS_ENTROPY
from tensor_engine.primitives.base import visible_keys
from tensor_engine.torch_model import GraphModel, Shape


def blocks_only():
    """Self-attention whose only mask is block causality: queries 0..r-1 see no key."""
    g = Graph()
    d, heads, hd = g.dim("d", width=1), g.dim("heads"), g.dim("head_dim", width=1)
    h = g.linear(g.input("x", g.dim("feats"), encoding=DENSE), d, "W_in")
    q, k, v = (g.linear(h, (heads, hd), n) for n in ("W_q", "W_k", "W_v"))
    s = g.contract(q, k, over=hd, name="scores", scale=Mono.of(width=-1))
    s = g.keymask(s, "m", "blocks", block=g.dim("block", base_size=2))
    g.loss(g.linear(g.attend(g.softmax(s, "probs", mask="none"), v, "att"), g.dim("classes"), "W_out"), CROSS_ENTROPY)
    return g, {"feats": 8, "d": 16, "heads": 2, "head_dim": 8, "classes": 4, "block": 2}


def short_window():
    """A window of 1 over 2 key positions read by seq > 2 queries: queries 2.. see no key."""
    g = Graph()
    d, hd = g.dim("d", width=1), g.dim("head_dim", width=1)
    h = g.linear(g.input("x", g.dim("feats"), encoding=DENSE), d, "W_in")
    q, k, v = (g.linear(h, (hd,), n) for n in ("W_q", "W_k", "W_v"))
    s = g.contract(q, k, over=hd, name="scores", scale=Mono.of(width=-1), key_count=2)
    s = g.keymask(s, "m", "window", count=1)
    g.loss(g.linear(g.attend(g.softmax(s, "probs", mask="none", key_count=2), v, "att", key_count=2),
                    g.dim("classes"), "W_out"), CROSS_ENTROPY)
    return g, None


for build in (blocks_only, short_window):
    g, base = build()
    print(f"{build.__name__}: restriction.empty = {visible_keys(g.tensors['m']).empty}")
    try:
        d = derive_for(g, ADAM)
        print(f"  got:      derived, issues={len(d.issues)}, unsound={d.unsound}, "
              f"W_q (sigma, mu) = ({d.params['W_q'].sigma}, {d.params['W_q'].mu})")
    except Exception as exc:
        print(f"  got:      refused: {type(exc).__name__}: {exc}")
        continue
    print("  expected: a refusal (a fully masked softmax row is undefined; `Softmax.limit` and the frontend refuse it)")
    if base is not None:
        model = GraphModel(g, d, parameterize(d, ADAM), Shape(base, {"width": 1.0}, {}), seq_len=8)
        out = model(None, inputs={"x": torch.randn(3, 8, 8)})
        while not torch.is_tensor(out):
            out = list(out.values())[0] if isinstance(out, dict) else out[0]
        print(f"  executed: NaN per query row = {torch.isnan(out).flatten(2).any(-1)[0].tolist()}")
