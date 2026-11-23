import sys, time, torch
sys.path.insert(0, "/home/user/Tensor-Engine")
from experiments.models.llama import Llama
torch.set_num_threads(int(sys.argv[2]))
w = int(sys.argv[1])
m = Llama(w, 4, 50304, 128, head_dim=16).double()
x = torch.randint(0, 50304, (4, 128))
def stream():
    h = m.tok(x)
    for b in m.blocks:
        z = b.attn_norm(h); h = h + b.mixer(z); h = h + b.mlp(b.mlp_norm(h))
    return m.norm(h)
with torch.no_grad():
    for _ in range(3): stream()
    t = time.time()
    for _ in range(20): stream()
    print("forward", (time.time() - t) / 20)
    p = m.tok.weight; d = torch.randn_like(p)
    t = time.time()
    for _ in range(20): p.add_(1e-9 * d)
    print("emb add", (time.time() - t) / 20)
    p = m.blocks[0].mlp.w1.weight; d = torch.randn_like(p)
    t = time.time()
    for _ in range(20): p.add_(1e-9 * d)
    print("w1 add", (time.time() - t) / 20)
