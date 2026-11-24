# T1 executed check on materialised finite-width torch modules (experiments/models/llama.py), float64.
import sys, torch
sys.path.insert(0, "/home/user/Tensor-Engine")
torch.set_num_threads(1)
torch.set_default_dtype(torch.float64)
from experiments.models.llama import Llama
K, P, EPS = 512, 32, 1e-12

def run(mixers, width, head_dim, depth, seed, shared):
    torch.manual_seed(seed)
    m = Llama(width, depth, K, P, head_dim=head_dim, mixers=mixers).double()
    g = torch.Generator().manual_seed(seed + 1000)
    step = torch.randint(0, K, (P,), generator=g)
    pool = torch.tensor([v for v in range(K) if v not in set(step.tolist())])
    held = pool[torch.randint(0, len(pool), (P,), generator=g)]
    if shared:
        held[7] = step[3]
    tgt = torch.randint(0, K, (P,), generator=g)
    idx = torch.stack((step, held))
    # step loss on the step row only (held rows seeded 0, as the engine's joint batch)
    logits = m(idx)
    loss = torch.nn.functional.cross_entropy(logits[0], tgt)
    G, = torch.autograd.grad(loss, m.tok.weight)
    unseen = torch.ones(K, dtype=torch.bool); unseen[step] = False
    assert torch.count_nonzero(G[unseen]) == 0, "gradient on unseen rows"
    psi = G / (G.abs() + EPS)          # Adam's first step (m_hat = G, v_hat = G^2)
    assert torch.count_nonzero(psi[unseen]) == 0
    w0 = m.tok.weight.detach().clone()
    out = {}
    with torch.no_grad():
        base = m(idx)[1].clone()
        alone = m(held[None])[0]
        mix = (base - alone).abs().max().item()
        for c in (1e-3, 1.0, 10.0):
            m.tok.weight.copy_(w0 - c * psi)
            out[c] = ((m(idx)[1] - base).abs().max().item(), (m(idx)[0] - m(idx)[0]).abs().max().item())
            m.tok.weight.copy_(w0)
    return mix, {c: v[0] for c, v in out.items()}

for mixers in (("attention",), ("gdn",), ("kda",), ("gdn", "attention"), ("kda", "attention")):
    for shared in (False, True):
        for seed in (0, 1):
            mix, d = run(mixers, 64, 16, len(mixers) * 2, seed, shared)
            print(f"{'+'.join(mixers):16s} shared={shared!s:5s} seed={seed} batch-vs-alone={mix:.2e} "
                  + " ".join(f"|dheld|(c={c:g})={v:.2e}" for c, v in d.items()), flush=True)
