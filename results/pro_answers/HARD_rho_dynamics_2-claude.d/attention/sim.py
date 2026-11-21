"""Independent finite-n simulation by torch autograd (no hand-written backward): pre-norm residual stack, units made
of sub-blocks 'a' (single-head attention, d_head = n, logits q.k/n) and/or 'm' (ReLU MLP); writes summed per unit.
One step of u = g/(|g|+eps) (eps=0: sign) with per-entry lr eta/n; Gram of unit writes at time 1, pooled over positions."""
import torch, math
torch.set_num_threads(2)

def rms(x): return x.pow(2).mean(-1, keepdim=True).sqrt()

def run(n, kinds, c, h1, chi, par, seed, qk=None, causal=False, dtype=torch.float32):
    """kinds: list of strings over {'a','m'}, one per unit. par: dict sV,sO,etaV,etaO,s1,s2,eta1,eta2 (absolute lr).
    qk=None: exactly uniform attention at both times (Q/K absent). qk=dict(sQ,sK,etaQ,etaK,eps): real Q/K, step
    -eta/n * g/(|g|+eps) with eps an absolute per-entry number. h1: (S,n) embedding (frozen). chi: (S,)."""
    g = torch.Generator().manual_seed(seed)
    S = h1.shape[0]
    W = lambda s: (s / math.sqrt(n) * torch.randn(n, n, generator=g, dtype=dtype)).requires_grad_()
    r = torch.randn(n, generator=g, dtype=dtype)
    mask = torch.tril(torch.ones(S, S, dtype=torch.bool)) if causal else None
    subs = []
    for l, kind in enumerate(kinds):
        for k in kind:
            if k == 'a':
                p = dict(V=W(par['sV']), O=W(par['sO']))
                if qk: p.update(Q=W(qk['sQ']), K=W(qk['sK']))
            else:
                p = dict(A=W(par['s1']), B=W(par['s2']))
            subs.append((l, k, p))
    def forward(collect=False):
        h = h1.clone(); U = [0.0] * len(kinds); logits = []
        for l, k, p in subs:
            v = h / rms(h)
            if k == 'a':
                if qk:
                    A = (v @ p['Q'].T) @ (v @ p['K'].T).T / n
                    if causal: A = A.masked_fill(~mask, float('-inf'))
                    P = torch.softmax(A, -1); logits.append(A.detach())
                else:
                    P = torch.tril(torch.ones(S, S, dtype=dtype)) / torch.arange(1, S + 1, dtype=dtype)[:, None] if causal \
                        else torch.full((S, S), 1.0 / S, dtype=dtype)
                w = (P @ (v @ p['V'].T)) @ p['O'].T
            else:
                w = torch.relu(v @ p['A'].T) @ p['B'].T
            h = h + c * w
            if collect: U[l] = U[l] + w.detach().double()
        return h, U, logits
    h, _, logits0 = forward()
    f = (h / rms(h)) @ r / n
    loss = (torch.as_tensor(chi, dtype=dtype) * f).sum()
    loss.backward()
    info = {}
    with torch.no_grad():
        for l, k, p in subs:
            for name, w in p.items():
                gr = w.grad
                if name in 'QK':
                    info.setdefault('gqk', []).append(gr.pow(2).mean().sqrt().item())
                    w -= (qk['eta' + name] / n) * gr / (gr.abs() + qk['eps'])
                else:
                    if name in 'VO': info.setdefault('gvo', []).append(gr.pow(2).mean().sqrt().item())
                    eta = par[{'V': 'etaV', 'O': 'etaO', 'A': 'eta1', 'B': 'eta2'}[name]]
                    w -= (eta / n) * (torch.sign(gr) if not par.get('eps_h') else gr / (gr.abs() + par['eps_h']))
                w.grad = None
        _, U, logits1 = forward(collect=True)
    U = torch.stack(U)                                     # (L,S,n)
    G = torch.einsum('lsn,msn->lm', U, U) / (n * S)
    L = len(kinds)
    rho = ((G.sum() - G.trace()) / ((L - 1) * G.trace())).item()
    Gn = G / torch.sqrt(torch.outer(G.diag(), G.diag()))
    info.update(rho=rho, G=G, minoff=(Gn + 2 * torch.eye(L, dtype=G.dtype)).min().item(), logits0=logits0, logits1=logits1,
                makeup2=(c * U.sum(0)).pow(2).mean().item() / h1.double().pow(2).mean().item())
    return info

def embed(n, S, rho_c, q0, seed, dtype=torch.float32):
    """Tokens with exchangeable kernel rho_c + (1-rho_c) delta, norm^2 q0."""
    g = torch.Generator().manual_seed(10_000 + seed)
    com = torch.randn(n, generator=g, dtype=dtype)
    return math.sqrt(q0) * (math.sqrt(rho_c) * com + math.sqrt(1 - rho_c) * torch.randn(S, n, generator=g, dtype=dtype))
