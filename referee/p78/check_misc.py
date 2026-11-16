"""(1) the derivative bounds; (66)/(70) the normalised stream's update signs are radius-free and A(r) = A0 + A1/r + A2/r^2
exactly (P = 1, one token, scaling that token's raw embedding column)."""
import torch
from torch.func import jvp
from sim import b1_cfg, init, loss, members, stream

torch.set_default_dtype(torch.float64)
z = torch.linspace(-40, 40, 2_000_001, requires_grad=True)
for name, f, bounds in (("phi", lambda t: torch.sqrt(torch.nn.functional.softplus(t)), (0.5, 0.75, 13 / 8, 87 / 16)),
                        ("silu", torch.nn.functional.silu, (1 + torch.e ** -1, 1, 2, 39))):
    y, out = f(z), []
    for order, bound in enumerate(bounds, 1):
        y = torch.autograd.grad(y.sum(), z, create_graph=True)[0]
        out.append(f"|{name}^({order})| max {y.abs().max().item():.4f} <= {bound:.4f}")
    print("; ".join(out))
    if name == "phi":
        print("phi' > 0 min on grid", y.new_tensor(0).item() if False else torch.autograd.grad(f(z).sum(), z)[0].min().item())

cfg = b1_cfg(3, 4, 1, 2, 0.5, 3, stream="norm")
gen = torch.Generator().manual_seed(3)
th = init(cfg, gen)
toks, labels = torch.tensor([1]), torch.tensor([2])
sel = torch.einsum("nd,pd->pn", th["R"], stream(th, toks, cfg)).topk(2, dim=1).indices
As, Hs = [], []
lams = (1.0, 0.5, 0.25, 0.125, 0.0625)
for lam in lams:
    t = {**th, "E": th["E"].clone()}
    t["E"][:, 1] *= lam
    leaves = {n: t[n].clone().requires_grad_(True) for n in t}
    g = torch.autograd.grad(loss(leaves, toks, labels, sel, cfg), list(leaves.values()))
    H = {n: -torch.sign(gi) for n, gi in zip(t, g)}
    Hs.append(H)
    (s, a, v), (sd, ad, vd) = jvp(lambda q: members(q, toks, sel, cfg), (t,), (H,))
    As.append((sd[..., None] * vd).flatten())
print("signs radius-free:", all(torch.equal(H[n], Hs[0][n]) for H in Hs for n in H if n != "W"))
u = torch.tensor([1 / l for l in lams])
Vm = torch.stack([u ** 0, u, u ** 2], 1)
A = torch.stack(As)
coef = torch.linalg.lstsq(Vm, A).solution
print("max residual of A(r) = A0 + A1/r + A2/r^2 fit:", (Vm @ coef - A).abs().max().item(), "scale", A.abs().max().item())
