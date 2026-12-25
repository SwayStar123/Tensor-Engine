"""F200-S10 clean probe: a contraction of two post-relu operands of independent weights (terms of mean (E phi)^2 > 0)
must be read as a coherent sum over the contracted width, not a CLT sum."""
import torch

from tensor_engine import ADAM, CROSS_ENTROPY, Graph, derive_for

g = Graph()
vocab, d, out = g.dim("vocab", base_size=16), g.dim("d", width=1), g.dim("out", base_size=4)
e = g.linear(g.input("tokens", vocab), d, "embed")
a, b = g.act(g.linear(e, d, "Wa"), "relu", name="a"), g.act(g.linear(e, d, "Wb"), "relu", name="b")
s = g.contract(a, b, over=d, name="scores")
g.loss(g.linear(g.attend(g.softmax(s, "probs"), e, "attn"), out, "head"), CROSS_ENTROPY)
derivation = derive_for(g, ADAM)
print("forward exponents:", {k: str(derivation.forward[k]) for k in ("a", "b", "scores")})
print("expected: scores = a * b * n (coherent), i.e. the engine must not report a * b * n^(1/2)")
