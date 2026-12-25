"""Case 2 (Graph API): an nGPT branch norm(tanh(h) + mlp(h)) correlates Theta(1) with the stream h, yet
'normalised-stream writes uncorrelated' is stated and the rules are emitted: `write_correlation_failure` sees only
affine copies of the stream."""
import torch

from tensor_engine import (ADAM, CROSS_ENTROPY, Assumptions, Coherence, Graph, derive_for, format_table,
                           parameterize)
from tensor_engine.assumptions import UNCORRELATED_WRITES
from tensor_engine.exponents import ONE, Mono
from tensor_engine.primitives import of


VARIANTS = ("tanh(h) + mlp(h), normed", "tanh(h), normed", "tanh(h)", "h + mlp(h), normed", "-h  [affine copy: the control]")


def model(variant):
    g = Graph()
    d_in, d, d_out = g.dim("in", base_size=8), g.dim("hidden", width=1, base_size=64), g.dim("classes", base_size=8)
    x = g.linear(g.input("data", d_in, encoding="dense"), d, "W_in")
    x = g.stream(g.norm(x, "start", gain=False), "stream", depth=Mono.of(depth=1))
    if variant.startswith("-h"):
        branch = g.scale(x, ONE, "echo", base_factor=-1.0)
    else:
        branch = g.act(x, "tanh", name="echo") if variant.startswith("tanh") else x
        if "mlp" in variant:
            mlp = g.linear(g.act(g.linear(x, d, "W_up"), "relu", name="hidden_act"), d, "W_down")
            branch = g.add(branch, mlp, "write")
        if "normed" in variant:
            branch = g.norm(branch, "branch", gain=False)
    y = g.residual(x, branch, "y", normalized="step")
    g.loss(g.linear(g.norm(y, "final", gain=False), d_out, "W_out"), CROSS_ENTROPY)
    return g


def report(variant, assumptions):
    try:
        d = derive_for(model(variant), ADAM, assumptions=assumptions)
        rules = parameterize(d, ADAM)
    except Exception as error:
        print("refused:", type(error).__name__, str(error)[:300])
        return
    print("stated:", UNCORRELATED_WRITES in d.stated, "| refuted premises:", sorted(d.refuted_premises))
    print("refused rules:", sorted(name for name, rule in rules.items() if rule.refused))
    print(format_table(rules))
    op = d.graph.tensors["y"].producer
    try:
        for s in of(op).accumulations(op, d):
            if s.what.startswith("depth"):
                print(f"  accumulation {s.what!r}: length {s.length}, gain {s.gain}, "
                      f"assumes {[a.name for a in s.assumes]}")
    except Exception as error:
        print("  accumulations refused:", type(error).__name__, str(error)[:200])


for variant in VARIANTS:
    print(f"== branch = {variant}")
    report(variant, Assumptions())
print(f"== branch = {VARIANTS[0]}, depth_coherence=INDEPENDENT (step c = L^-1/2: 1/c^2 = L, 1/c = L^1/2)")
report(VARIANTS[0], Assumptions(depth_coherence=Coherence.INDEPENDENT))

# the correlation the premise denies, at the engine's own init scales (unit-RMS stream, Theta(1) pre-activations)
torch.manual_seed(0)
for n in (256, 1024, 4096):
    h = torch.randn(2048, n)
    h = h / h.square().mean(-1, keepdim=True).sqrt()
    up, down = torch.randn(n, n) / n ** 0.5, torch.randn(n, n) / n ** 0.5
    mlp = torch.relu(h @ up.T) @ down.T
    mlp = mlp / mlp.square().mean().sqrt() * torch.tanh(h).square().mean().sqrt()      # equal-RMS summands
    b = torch.tanh(h) + mlp
    b = b / b.square().mean(-1, keepdim=True).sqrt()
    print(f"n={n}: cos(stream, branch) = {float((h * b).mean(-1).mean()):.4f}")


def retention(depth, correlated, n=512, c=None):
    """|tangent after `depth` blocks| / |tangent at the start| of x <- norm((1 - c) x + c b(x)), c = depth^-1/2."""
    c = depth ** -0.5 if c is None else c
    unit = lambda v: v / v.square().mean(-1, keepdim=True).sqrt()
    x = unit(torch.randn(8, n, dtype=torch.float64))
    tangent = torch.randn_like(x)
    tangent = 1e-6 * unit(tangent - (tangent * x).mean(-1, keepdim=True) * x)
    y = unit(x + tangent)
    for _ in range(depth):
        up, down = torch.randn(n, n, dtype=torch.float64) / n ** 0.5, torch.randn(n, n, dtype=torch.float64) * (2 / n) ** 0.5
        write = lambda h: unit((torch.tanh(h) if correlated else 0) + torch.relu(h @ up.T) @ down.T * 0.63)
        x, y = unit((1 - c) * x + c * write(x)), unit((1 - c) * y + c * write(y))
    return float((y - x).square().mean().sqrt() / 1e-6)


print("tangent retained over the L blocks at c = L^-1/2 (the premise: memory L = 1/c^2, so Theta(1) retained):")
for depth in (16, 64, 256, 1024):
    print(f"  L={depth}: norm(tanh(h) + mlp_l(h)) {retention(depth, True):.3e} | norm(mlp_l(h)) {retention(depth, False):.3e}")
