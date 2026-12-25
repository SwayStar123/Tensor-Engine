"""The engine's Adam rules along seq for one pre-norm attention block (the zoo's `prenorm_attention_block`), under
three declarations of P_eff (`positions`) and the hard use count (`uses`)."""
from tensor_engine import ADAM, CROSS_ENTROPY, Graph, derive_for, format_table, parameterize
from tensor_engine.exponents import Mono
from tensor_engine.graph import DENSE

SEQ, FIXED = Mono.of(seq=1), Mono()


def block(positions, uses):
    g = Graph(seq=SEQ, positions=positions, uses=uses)
    vocab, d = g.dim("vocab"), g.dim("d_model", width=1)
    heads, head_dim = g.dim("heads"), g.dim("head_dim", width=1)
    h = g.input("x", d, encoding=DENSE)
    a = g.norm(h, "ln")
    q, k, v = (g.linear(a, (heads, head_dim), f"W_{c}") for c in "qkv")
    scores = g.contract(q, k, over=head_dim, name="scores", scale=None, free_axes=("width",))
    o = g.linear(g.reshape(g.attend(g.softmax(scores, "probs"), v, "attn"), (d,), "merge"), d, "W_o")
    g.loss(g.linear(g.norm(g.add(h, o, "res"), "ln_f", kind="layer"), vocab, "unembed"), CROSS_ENTROPY)
    return g


for label, positions, uses in (("P_eff = uses = seq (every position independent)", SEQ, SEQ),
                               ("P_eff fixed, uses = seq (saturated: T >> 1/pi)", FIXED, SEQ),
                               ("nothing declared (the default)", FIXED, FIXED)):
    print(f"== {label}")
    try:
        print(format_table(parameterize(derive_for(block(positions, uses), ADAM), ADAM)))
    except Exception as error:
        print(f"refused: {type(error).__name__}: {str(error)[:800]}")
