"""Part C check on the shipped model: `experiments.models.llama.Llama(256, 4, 50304, 1024)` as constructed (torch-default
init; the Engine arm's rendered init has the same stds at the proxy width, engine_init.out), real windows, true next
token. For every 2-D weight of every block and the head: the DIRECT in-batch action of the sign step,
A^2 = ||sign(G) x||^2 / (m P), backed out to P_eff = (2/pi)(n-1) / (A^2/(n <s>) - 1). No estimator, no law.
usage: python c_torch.py B model_seed data_seed [gauss]   (gauss: redraw every matrix N(0, 1/(3 fan_in)))"""
import sys, math, resource
resource.setrlimit(resource.RLIMIT_AS, (int(3.0 * 2**30), int(3.0 * 2**30)))
sys.path.insert(0, "/home/user/Tensor-Engine")
import numpy as np, torch
torch.set_num_threads(1)
from experiments.models.llama import Llama
DD = '<scratch>/work/DATA/'
Wd, S, V = 256, 1024, 50304
B, ms, ds = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3])
torch.manual_seed(ms)
model = Llama(Wd, 4, V, S)
if len(sys.argv) > 4:
    with torch.no_grad():
        for n_, p_ in model.named_parameters():
            if p_.dim() == 2 and not n_.startswith("tok"):
                p_.normal_(0, 1 / math.sqrt(3 * p_.shape[1]))
T = np.load(DD + 'tokens.npy', mmap_mode='r')
rng = np.random.default_rng(ds)
idx = rng.choice((len(T) - 1) // S, B, replace=False)
w = torch.from_numpy(np.stack([np.asarray(T[j * S:j * S + S + 1], dtype=np.int64) for j in idx]))
x, y = w[:, :-1], w[:, 1:].reshape(-1)
P = B * S
inputs = {}
def hook(name):
    def f(mod, inp, out):
        inputs[name] = inp[0].detach().reshape(P, -1)
    return f
for n_, m_ in model.named_modules():
    if isinstance(m_, torch.nn.Linear) and n_ != "out":
        m_.register_forward_hook(hook(n_))
z = model.tok(x)
for blk in model.blocks:
    z = blk(z)
hN = model.norm(z).reshape(P, Wd)
hd = hN.detach()
Wout = model.out.weight.detach()
gh = torch.zeros_like(hd); Gout = torch.zeros_like(Wout)
with torch.no_grad():
    for i in range(0, P, 512):
        pr = torch.softmax(hd[i:i + 512] @ Wout.T, 1)
        pr[torch.arange(pr.shape[0]), y[i:i + 512]] -= 1
        pr /= P
        gh[i:i + 512] = pr @ Wout
        Gout += pr.T @ hd[i:i + 512]
hN.backward(gh)

def direct(G, X):
    m, n = G.shape
    U = torch.sign(G)
    a2 = sum(float(((X[i:i + 512] @ U.T) ** 2).sum()) for i in range(0, P, 512)) / (m * P)
    s = float((X * X).sum()) / (P * n)
    return (a2 / (n * s) - 1) / ((2 / math.pi) * (n - 1)), float((G == 0).float().mean())

print(f"B={B} model seed {ms} data seed {ds} {'gauss' if len(sys.argv) > 4 else 'torch-default'}")
rows = {}
for n_, m_ in model.named_modules():
    if isinstance(m_, torch.nn.Linear) and n_ != "out":
        inv, zero = direct(m_.weight.grad, inputs[n_])
        rows[n_] = inv
        print(f"  {n_:22s} direct 1/P_eff {inv:.6f}  P_eff {1/inv:8.2f}  zeros {zero:.3f}")
inv, zero = direct(Gout, hd)
rows["out"] = inv
print(f"  {'out (uniform rows)':22s} direct 1/P_eff {inv:.6f}  P_eff {1/inv:8.2f}  zeros {zero:.3f}")
import json
json.dump(rows, open(f"c_torch_B{B}_m{ms}_d{ds}{'_g' if len(sys.argv) > 4 else ''}.json", "w"))
