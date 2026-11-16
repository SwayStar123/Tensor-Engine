"""P114 §3.1, §3.3: the answer's jet and reverse rules against autograd / finite differences, and net.py's exact jets
against finite differences (so later sweeps rest on checked code)."""
import torch
from torch.func import jvp
from net import Net, rms

torch.set_default_dtype(torch.float64)
g = torch.Generator().manual_seed(3)
rn = lambda *s: torch.randn(*s, generator=g)
NF = 0


def check(name, err, tol):
    global NF
    NF += not err < tol
    print(f"{'PASS' if err < tol else 'FAIL'}  {name}  err {err:.2e}")


# (3.4) RMSNorm second jet
d, eps = 7, 0.3
x, xd, xdd = rn(d), rn(d), rn(d)
c = torch.zeros(())
curve = lambda c: x + c * xd + c * c / 2 * xdd
N = lambda v: v / torch.sqrt(v @ v / d + eps)
Nd = jvp(lambda c: N(curve(c)), (c,), (torch.ones(()),))[1]
Ndd = jvp(lambda c: jvp(lambda c2: N(curve(c2)), (c,), (torch.ones(()),))[1], (c,), (torch.ones(()),))[1]
s = torch.sqrt(x @ x / d + eps)
a = x @ xd / d
check("(3.3) RMSNorm first jet", (Nd - (xd / s - x * a / s ** 3)).abs().max().item(), 1e-13)
pred = xdd / s - 2 * xd * a / s ** 3 - x * (xd @ xd / d + x @ xdd / d) / s ** 3 + 3 * x * a ** 2 / s ** 5
check("(3.4) RMSNorm second jet", (Ndd - pred).abs().max().item(), 1e-13)

# §3.3 softmax row jets
S0, Sd, Sdd = rn(5), rn(5), rn(5)
sm = lambda c: torch.softmax(S0 + c * Sd + c * c / 2 * Sdd, -1)
P = sm(c)
Pd = jvp(sm, (c,), (torch.ones(()),))[1]
Pdd = jvp(lambda c: jvp(sm, (c,), (torch.ones(()),))[1], (c,), (torch.ones(()),))[1]
mu = (P * Sd).sum()
check("§3.3 softmax first jet", (Pd - P * (Sd - mu)).abs().max().item(), 1e-13)
pred = P * (Sdd - (P * Sdd).sum() + (Sd - mu) ** 2 - (P * (Sd - mu) ** 2).sum())
check("§3.3 softmax second jet", (Pdd - pred).abs().max().item(), 1e-13)
# softmax / attention reverse rules
Q, Kk, V, Yb = rn(4, 3), rn(4, 3), rn(4, 2), rn(4, 2)
Q.requires_grad_(), Kk.requires_grad_(), V.requires_grad_()
mask = torch.ones(4, 4, dtype=torch.bool).tril()
Sc = (Q @ Kk.T / 3).masked_fill(~mask, float("-inf"))
Pm = torch.softmax(Sc, -1)
(Pm @ V * Yb).sum().backward()
Pb = Yb @ V.detach().T
Sb = Pm.detach() * (Pb - (Pm.detach() * Pb).sum(-1, keepdim=True))
err = max((V.grad - Pm.detach().T @ Yb).abs().max(), (Q.grad - Sb @ Kk.detach() / 3).abs().max(),
          (Kk.grad - Sb.T @ Q.detach() / 3).abs().max()).item()
check("§3.3 attention reverse rules", err, 1e-13)

# (3.12) delta-rule reverse rules (one head, unit k, q)
T, dk, dv = 5, 4, 3
k = rn(T, dk)
k = (k / k.norm(dim=-1, keepdim=True)).requires_grad_()
q = rn(T, dk)
q = q / q.norm(dim=-1, keepdim=True)
v, al, be = rn(T, dv).requires_grad_(), torch.rand(T, generator=g).requires_grad_(), torch.rand(T, generator=g).requires_grad_()
ob = rn(T, dv)
St, Ss = torch.zeros(dv, dk), []
for t in range(T):
    St = al[t] * St @ (torch.eye(dk) - be[t] * torch.outer(k[t], k[t])) + be[t] * torch.outer(v[t], k[t])
    Ss.append(St)
loss = sum(ob[t] @ Ss[t] @ q[t] for t in range(T))
gk, gv, ga, gb = torch.autograd.grad(loss, (k, v, al, be))
with torch.no_grad():
    Sv = [torch.zeros(dv, dk)] + Ss
    Sb = torch.zeros(dv, dk)
    mk, mv, ma, mb = torch.zeros(T, dk), torch.zeros(T, dv), torch.zeros(T), torch.zeros(T)
    for t in reversed(range(T)):
        Sb = Sb + torch.outer(ob[t], q[t])
        A = torch.eye(dk) - be[t] * torch.outer(k[t], k[t])
        Sp = Sv[t]
        ma[t] = (Sb * (Sp @ A)).sum()
        mb[t] = (Sb @ k[t]) @ (v[t] - al[t] * Sp @ k[t])
        mv[t] = be[t] * Sb @ k[t]
        mk[t] = be[t] * Sb.T @ v[t] - al[t] * be[t] * (Sp.T @ Sb + Sb.T @ Sp) @ k[t]
        Sb = al[t] * Sb @ A.T
err = max((gk - mk).abs().max(), (gv - mv).abs().max(), (ga - ma).abs().max(), (gb - mb).abs().max()).item()
check("(3.12) delta-rule reverse rules (k, v, alpha, beta)", err, 1e-12)
# (3.14) contraction bound, random beta in [0,1], unit k, q
worst = 0
for _ in range(2000):
    k = rn(T, dk)
    k = k / k.norm(dim=-1, keepdim=True)
    q = rn(T, dk)
    q = q / q.norm(dim=-1, keepdim=True)
    v, al, be = rn(T, dv) * 3, torch.rand(T, generator=g), torch.rand(T, generator=g)
    St = torch.zeros(dv, dk)
    for t in range(T):
        St = al[t] * St @ (torch.eye(dk) - be[t] * torch.outer(k[t], k[t])) + be[t] * torch.outer(v[t], k[t])
        worst = max(worst, (St @ q[t]).norm() / v[:t + 1].norm(dim=-1).sum(), St.norm() / v[:t + 1].norm(dim=-1).sum())
check("(3.14) |S_t|_F, |o_t| <= sum |v_u| (max ratio - 1, must be <= 0)", max(worst.item() - 1, 0.0), 1e-12)

# net.py jets against central finite differences
for blocks in (["mlp", "mlp"], ["swiglu"], ["attn"], ["gdn"]):
    net = Net(blocks, 32, 2, seed=1)
    for group in [k for k in net.P if k != "W0"]:
        _, _, r = net.residual()
        delta = net.step(net.grads(group, r[:, :net.B]), "sgd", group, 1.0)
        T, W = net.jets(group, delta)
        h = 1e-4
        fp = net.logits({**net.P, group: net.P[group] + h * delta}, net.X[net.B:])[:, 0]
        fm = net.logits({**net.P, group: net.P[group] - h * delta}, net.X[net.B:])[:, 0]
        eT = ((fp - fm) / (2 * h) - T).abs().max() / T.abs().max()
        hw = 1e-3                                                     # W against differences of the exact first jet
        Tp = net.jets(group, delta, shift=hw)[0]
        Tm = net.jets(group, delta, shift=-hw)[0]
        eW = ((Tp - Tm) / (2 * hw) - W).abs().max() / W.abs().max()
        check(f"net.py jets vs finite differences, {blocks} {group}", max(eT, eW).item(), 1e-5)
print(f"jetcheck.py: {NF} FAIL")
