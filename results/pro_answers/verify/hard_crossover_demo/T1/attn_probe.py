"""Block 0's attention weights at init (as constructed): participation, key popularity, the output Gram's parts."""
import sys, math
import numpy as np, torch
import torch.nn.functional as F
sys.path.insert(0, "/home/user/Tensor-Engine")
from experiments.models.llama import Llama
from tensor_engine.primitives.rope import rotary
torch.set_num_threads(1)
torch.manual_seed(0)
S, n, V = 1024, 256, 50304
model = Llama(width=n, depth=4, vocab=V, seq=S)
ids = torch.randint(0, V, (1, S))
with torch.no_grad():
    z = model.blocks[0].attn_norm(model.tok(ids))
    mx = model.blocks[0].mixer
    q = mx.wq(z).view(1, S, mx.heads, 64)
    k = mx.wk(z).view(1, S, mx.kv_heads, 64)
    v = mx.wv(z).view(1, S, mx.kv_heads, 64)
    q, k = F.rms_norm(q, (64,)), F.rms_norm(k, (64,))
    for rope in (True, False):
        qq, kk = (rotary(q), rotary(k)) if rope else (q, k)
        logits = torch.einsum("bphd,bsd->hps", qq, kk[:, :, 0]) / 8
        mask = torch.ones(S, S).tril().bool()
        print("rope", rope, "logit std (causal)", float(logits[:, mask].std()), "mean", float(logits[:, mask].mean()),
              "near-diagonal mean logit (lags 0..3):", [round(float(torch.diagonal(logits, -l, 1, 2).mean()), 3) for l in range(4)])
        a = torch.softmax(logits.masked_fill(~mask, -1e9), -1).double()      # (h, p, s)
        part = (a ** 2).sum(-1)                                              # sum_s a^2 per (h, p)
        pos = torch.arange(1, S + 1).double()
        print("  mean_p p*sum a^2 (p>100):", float((part * pos)[:, 100:].mean()), " sum_p sum_s a^2 / S:", float(part.sum(1).mean() / S),
              " uniform H/S:", float((1 / pos).sum() / S))
        K = torch.einsum("hps,hqs->pq", a, a) / mx.heads                    # kernel of y / sigma_v^2 (same head)
        Kx = torch.einsum("hps,gqs->pq", a, a) / mx.heads ** 2              # all head pairs
        off = (K.sum() - K.diagonal().sum()) / (S * (S - 1))
        ideal = (1 / torch.maximum(pos[:, None], pos[None, :]))
        ioff = (ideal.sum() - ideal.diagonal().sum()) / (S * (S - 1))
        print("  mean offdiag K:", float(off), " uniform 1/max:", float(ioff), " ratio", float(off / ioff))
        A = a.sum(1)                                                         # key popularity A_s = sum_p a_ps, (h, s)
        print("  sum_s A_s^2 /S per head:", [round(float(x), 3) for x in (A ** 2).sum(1) / S], " uniform:", float(((1 / pos).flip(0).cumsum(0).flip(0) ** 2).sum() / S))
        if rope:
            for seed in range(6):
                torch.manual_seed(100 + seed)
                vv = torch.randn(S, 64, dtype=torch.double) / math.sqrt(3)
                y = torch.einsum("hps,sd->phd", a, vv).reshape(S, -1)
                tot = y.sum(0)
                sy = float(y.pow(2).mean())
                print("   fresh values seed", seed, "s_y", round(sy, 5), "within", float((tot.pow(2).sum() / 256 - S * sy) / (S * (S - 1))),
                      "expected", float(ioff / 3))
            vr = v[0, :, 0].double()
            print("   actual v: mean |v|^2/d", float(vr.pow(2).mean()), "mean offdiag v.v'/d", float((vr.sum(0).pow(2).sum() / 64 - vr.pow(2).sum() / 64) / (S * (S - 1))),
                  "mean_v norm^2/d", float(vr.mean(0).pow(2).mean()), "expected 1/(3S)", 1 / (3 * S))
