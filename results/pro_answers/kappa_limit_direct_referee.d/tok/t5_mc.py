# T5: E[fdot pairing | trunk] = -sqrt(2/pi) sum_i C_i / sqrt(V_i) on a materialised dense module, readout Gaussian,
# seeds fixed at the limit residual r0 = 1/K - e_y (KAPPA_LIMIT_READOUT). Monte Carlo over the readout only.
import sys, math, torch
sys.path.insert(0, "/home/user/Tensor-Engine")
torch.set_num_threads(1)
torch.set_default_dtype(torch.float64)
from torch.func import jvp
from experiments.models.llama import Llama
mixer = sys.argv[1] if len(sys.argv) > 1 else "attention"
K, P, WID, HD, M = 256, 32, 64, 16, 8           # M reduced readout rows
torch.manual_seed(3)
net = Llama(WID, 2, K, P, head_dim=HD, mixers=(mixer,)).double()
g = torch.Generator().manual_seed(7)
step = torch.randint(0, K, (P,), generator=g)
held = torch.randint(0, K, (P,), generator=g)
held[[5, 20]] = step[2]; step[9] = step[2]       # shared id v at 2 step and 2 held positions
v = int(step[2])
for t in range(P):                                # no other coincidences
    if t not in (5, 20) and int(held[t]) in set(step.tolist()):
        held[t] = (int(held[t]) + 1) % K
assert set(held.tolist()) & set(step.tolist()) == {v}
idx = torch.stack((step, held))
y = torch.randint(0, M, (P,), generator=g)
seeds = (1 / K - torch.nn.functional.one_hot(y, M).double()) / P     # (P, M): r0 on reduced classes
r = torch.randn(M, generator=g)                                        # held pairing vector (pi - 1/K stand-in)
E0 = net.tok.weight.detach().clone()

def trunk(E):
    x = torch.nn.functional.embedding(idx, E)
    for b in net.blocks:
        x = b(x)
    return net.norm(x)                            # (2, P, n)

z0 = trunk(E0).detach()
# Jacobians of z wrt tok row v: (2, P, n, n)
def zrow(e):
    E = E0.clone(); E[v] = e
    return trunk(E)
J = torch.autograd.functional.jacobian(zrow, E0[v].clone())          # (2, P, n, n)
Q = torch.einsum("tc,tij->cij", seeds, J[0])                         # G_v[j] = sum_c W_c . Q_c[:, j]
Pm = J[1].sum(0)                                                      # held: d[j] = sum_c r_c W_c . Pm[:, j]
sigma = 1.0
V = sigma**2 * (Q**2).sum((0, 1))
C = sigma**2 * torch.einsum("c,cij,ij->j", r, Q, Pm)
pred = math.sqrt(2 / math.pi) * (C / V.sqrt()).sum()
print("min V", V.min().item(), "pred E[sum d sign G]", pred.item())

# check the linear form of G against autograd on the real module, and the JVP pairing
W = torch.randn(M, WID, generator=g)
E = E0.clone().requires_grad_(True)
loss = (seeds * (trunk(E)[0] @ W.T)).sum()
Gfull, = torch.autograd.grad(loss, E)
Glin = torch.einsum("cn,cnj->j", W, Q)
print("G autograd vs linear", (Gfull[v] - Glin).abs().max().item(), "other rows nonzero:",
      int((Gfull.abs().sum(1) > 0).sum()), "distinct step ids", len(set(step.tolist())))
u = -torch.sign(Gfull)
from torch.nn.attention import sdpa_kernel, SDPBackend
with sdpa_kernel(SDPBackend.MATH):
    _, zdot = jvp(trunk, (E0,), (u,))
fdot = zdot[1] @ W.T                                                   # (P, M) held logits' tangent
a_jvp = (fdot @ r).sum()
d = torch.einsum("c,cn,nj->j", r, W, Pm)
print("JVP pairing vs -sum d sign G:", a_jvp.item(), (-(d * torch.sign(Glin)).sum()).item())

N = int(sys.argv[2]) if len(sys.argv) > 2 else 200000
xs = []
for _ in range(N // 10000):
    Ws = torch.randn(10000, M, WID, generator=g)
    G = torch.einsum("bcn,cnj->bj", Ws, Q)
    D = torch.einsum("c,bcn,nj->bj", r, Ws, Pm)
    xs.append((D * torch.sign(G)).sum(1))
x = torch.cat(xs)
print(f"MC mean {x.mean().item():.6g} +- {x.std().item() / math.sqrt(len(x)):.3g}  pred {pred.item():.6g}  "
      f"ratio {x.mean().item() / pred.item():.5f}")
