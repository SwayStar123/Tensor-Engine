"""Check: peff.py's chunked head (manual softmax cotangent) gives the same cotangents as autograd's full cross entropy."""
import numpy as np, torch
from experiments.demos.predictions import proxy_config
from experiments.release import arms
torch.set_num_threads(2)
key = list(arms._engine_key(proxy_config("dense"))); key[2], key[3] = 50304, 1024
build, _ = arms._builders(tuple(key))
torch.manual_seed(1); model = build(width=256)
ids = torch.randint(0, 50304, (1, 1024)); tgt = torch.randint(0, 50304, (1024,))
seen = {}
def rec(name):
    def hook(m, i, o): o.retain_grad(); seen[name] = o
    return hook
for n, m in model.named_modules():
    if isinstance(m, torch.nn.Linear): m.register_forward_hook(rec(n))
logits = model(ids)
torch.nn.functional.cross_entropy(logits.flatten(0, -2), tgt).backward()
ref = {n: o.grad.clone() for n, o in seen.items()}
model.zero_grad(); seen.clear()
x = model.tok(ids)
for b in model.blocks: x = b(x)
h = model.norm(x); W = model.out.weight.detach(); H = h.detach().reshape(-1, 256)
lp = torch.log_softmax(H @ W.T, -1); g = lp.exp(); g[torch.arange(1024), tgt] -= 1; g /= 1024
h.backward((g @ W).reshape(h.shape))
for n in ref:
    if n == "out":
        print(n, float((ref[n].reshape(-1, 50304) - g).abs().max() / ref[n].abs().max())); continue
    print(n, float((ref[n] - seen[n].grad).abs().max() / ref[n].abs().max()))
