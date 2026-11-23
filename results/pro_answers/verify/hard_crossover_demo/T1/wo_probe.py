"""Why the model's wo reads P_eff 11-14 at one sequence against 18-20 for the declared law: the kernel or the cotangent?"""
import sys, math
import numpy as np, torch
import torch.nn.functional as F
sys.path.insert(0, "/home/user/Tensor-Engine")
from experiments.models.llama import Llama
from tensor_engine.primitives.rope import rotary
import peff
torch.set_num_threads(1)
S, n, V = 1024, 256, 50304
def direct(Y, D):
    U = np.sign(D.T @ Y); a2 = ((U @ Y.T) ** 2).mean(); s = (Y ** 2).mean()
    return (2 / math.pi) * (Y.shape[1] - 1) / (a2 / (Y.shape[1] * s) - 1)
for seed in range(4):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = Llama(width=n, depth=4, vocab=V, seq=S)
    ids = torch.randint(0, V, (1, S))
    seen = {}
    def rec(m, i, o):
        o.retain_grad()
        seen.update(x=i[0], y=o)
    hook = model.blocks[0].mixer.wo.register_forward_hook(rec)
    logits = model(ids)
    F.cross_entropy(logits.flatten(0, -2), torch.randint(0, V, (S,))).backward()
    Y = seen["x"].detach()[0].double().numpy()
    Dm = seen["y"].grad[0].double().numpy()
    with torch.no_grad():
        z = model.blocks[0].attn_norm(model.tok(ids)); mx = model.blocks[0].mixer
        q = rotary(F.rms_norm(mx.wq(z).view(1, S, 4, 64), (64,))); k = rotary(F.rms_norm(mx.wk(z).view(1, S, 1, 64), (64,)))
        lg = torch.einsum("bphd,bsd->hps", q, k[:, :, 0]) / 8
        a = torch.softmax(lg.masked_fill(~torch.ones(S, S).tril().bool(), -1e9), -1).double().numpy()
        v = mx.wv(z)[0].double().numpy()
    Ka = np.einsum("hps,hqs->pq", a, a) / 4
    lap = np.trace(Ka) / peff.expected_ratio_spectrum(np.linalg.eigvalsh(Ka))
    Sy = Y @ Y.T / n
    lam = np.linalg.eigvalsh(Sy)
    Dw = rng.standard_normal((S, 256))
    Yf = np.concatenate([a[h] @ rng.standard_normal((S, 64)) for h in range(4)], 1)
    row_var = (Dm ** 2).mean(1)
    print(f"seed {seed}: Laplace on realised attention kernel {lap:.1f} | model Y, white cotangent: direct {direct(Y, Dw):.1f} | "
          f"model attention, fresh values, white cotangent: direct {direct(Yf, Dw):.1f} | model Y, model cotangent: direct {direct(Y, Dm):.1f} | "
          f"cotangent variance by position, relative: p=1 {row_var[0]/row_var[200:].mean():.2f}, p=2..4 {row_var[1:4].mean()/row_var[200:].mean():.2f}, "
          f"p=5..16 {row_var[4:16].mean()/row_var[200:].mean():.2f}, p=17..64 {row_var[16:64].mean()/row_var[200:].mean():.2f}")
    hook.remove()
