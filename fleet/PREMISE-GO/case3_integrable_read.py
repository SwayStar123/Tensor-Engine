"""Case 3 (Graph API): 'integrable normalised read' is stated for every delta rule and never decided. With an eps-free
head-wise RMS norm after the read, E[1 / |o|^2] is infinite at the first position (o_0 = beta (k_0 . q_0) v_0), so the
gradient's mean square over heads is carried by the smallest |o| and grows with the head count; the SGD rule (linear in
the gradient) is emitted from the bulk exponent all the same."""
import torch

from tensor_engine import ADAM, CROSS_ENTROPY, SGD, Graph, derive_for, format_table, parameterize
from tensor_engine.primitives.delta_rule import INTEGRABLE_READ
from tensor_engine.torch_ops import delta_rule


def model(eps, heads_grow=True, normed=True):
    g = Graph()
    d, dk, dv, out = g.dim("d", width=1), g.dim("dk", width=1), g.dim("dv", width=1), g.dim("out")
    heads = g.dim("heads", width=1) if heads_grow else g.dim("heads")
    h = g.norm(g.linear(g.input("x", g.dim("in"), encoding="dense"), d, "W_in"), "h")
    q = g.norm(g.linear(h, (heads, dk), "W_q"), "q", gain=False, over=(dk,), kind="l2")
    k = g.norm(g.linear(h, (heads, dk), "W_k"), "k", gain=False, over=(dk,), kind="l2")
    v = g.linear(h, (heads, dv), "W_v")
    o = g.delta_rule(q, k, v, None, None, "o", erase=False)
    if normed:
        o = g.norm(o, "head_norm", gain=False, over=(dv,), kind="rms", eps=eps)
    g.loss(g.linear(g.reshape(o, (g.dim("hv", width=2 if heads_grow else 1),), "merge"), out, "W_out"), CROSS_ENTROPY)
    return g


for label, kwargs in (("eps-free head-wise RMS norm after the read", dict(eps=0.0)),
                      ("no norm after the read (the premise is vacuous)", dict(eps=0.0, normed=False))):
    for optimizer in (SGD, ADAM):
        print(f"== {label}, {'SGD' if optimizer is SGD else 'ADAM'}")
        try:
            d = derive_for(model(**kwargs), optimizer)
            rules = parameterize(d, optimizer)
        except Exception as error:
            print("refused:", type(error).__name__, str(error)[:400])
            continue
        print("stated:", INTEGRABLE_READ in d.stated, "| decided:",
              [(p.name, p.outcome.name) for p in d.decided if p.name == INTEGRABLE_READ.name],
              "| refused rules:", sorted(n for n, r in rules.items() if r.refused))
        print(format_table(rules).split("\n+")[0])

# the shipped op over T positions: mean square over heads of the gradient of sum(c * rmsnorm(o)), per position
torch.manual_seed(0)
dk = dv = 16
T = 4
print("mean over heads of the squared gradient through an eps-free RMS norm after `torch_ops.delta_rule`, per position:")
for heads in (256, 4096, 65536):
    q, k = (torch.nn.functional.normalize(torch.randn(1, T, heads, dk, dtype=torch.float64), dim=-1).requires_grad_()
            for _ in "qk")
    v = torch.randn(1, T, heads, dv, dtype=torch.float64, requires_grad=True)
    o = delta_rule(q, k, v, None, None, erase=False)
    o.retain_grad()
    normed = o / o.square().mean(-1, keepdim=True).sqrt()
    (normed * torch.randn_like(normed)).sum().backward()
    row = lambda t: " ".join(f"{float(x):.2e}" for x in t.grad.square().sum(-1).mean(-1).flatten())
    print(f"  heads={heads}: d/do [{row(o)}] | d/dq [{row(q)}] | d/dk [{row(k)}] | d/dv [{row(v)}]")
