"""Finite-n simulation, round 3. Same network and random-number order as round 2's sim.py (checked identical in
t0.py), but weight gradients are formed one matrix at a time from autograd's activation gradients (memory: weights
only), and several Q/K step modes are run on the SAME weights, embedding and time-0 backward pass (paired design).
Pre-norm residual stack; unit = string over {'a','m'}; 'a' = one-head attention (d_head = n, logits q.k/n), 'm' = ReLU
MLP. One step u = g/(|g|+eps) (eps = 0: exact sign), per-entry lr eta/n. Gram of unit writes pooled over positions."""
import torch, math
torch.set_num_threads(2)

def rms(x): return x.pow(2).mean(-1, keepdim=True).sqrt()

def embed(n, S, w, q0, seed, dtype=torch.float32):
    """Token i = sqrt(q0) (sqrt(w_i) common + sqrt(1-w_i) own): kernel sqrt(w_i w_j) off the diagonal (>= 0).
    Scalar w: exchangeable kernel (round 2's embed, same random numbers)."""
    g = torch.Generator().manual_seed(10_000 + seed)
    w = torch.full((S,), float(w)) if not torch.is_tensor(w) else w.to(dtype)
    com = torch.randn(n, generator=g, dtype=dtype)
    own = torch.randn(S, n, generator=g, dtype=dtype)
    return math.sqrt(q0) * (w.sqrt()[:, None] * com + (1 - w).sqrt()[:, None] * own)

def run(n, kinds, c, h1, chi, par, seed, qk=None, modes=(None,), dtype=torch.float32, keep=False):
    """qk=None: no Q/K at all (exactly uniform mixing at both times); modes ignored.
    qk=dict(sQ,sK): real Q/K. modes: list of None (Q/K not stepped) or dict(etaQ, etaK, eps) with eps the absolute
    per-entry Adam eps of the Q/K step. par: sV,sO,etaV,etaO,s1,s2,eta1,eta2 (+ eps_h: absolute eps of all other
    steps; absent or 0: exact sign). Returns one info dict per mode."""
    g = torch.Generator().manual_seed(seed)
    S = h1.shape[0]
    W = lambda s: s / math.sqrt(n) * torch.randn(n, n, generator=g, dtype=dtype)
    r = torch.randn(n, generator=g, dtype=dtype)
    subs = []
    for l, kind in enumerate(kinds):
        for k in kind:
            if k == 'a':
                p = dict(V=W(par['sV']), O=W(par['sO']))
                if qk: p.update(Q=W(qk['sQ']), K=W(qk['sK']))
            else:
                p = dict(A=W(par['s1']), B=W(par['s2']))
            subs.append((l, k, p))
    Puni = torch.full((S, S), 1.0 / S, dtype=dtype)

    def forward(track=False, collect=False):
        h = h1.clone().requires_grad_(track)
        recs, U, logits, vs = [], [0.0] * len(kinds), [], []
        def lin(p, name, X):
            Y = X @ p[name].T
            if track:
                Y.retain_grad()
                recs.append((p, name, X, Y))
            return Y
        for l, k, p in subs:
            v = h / rms(h)
            if k == 'a':
                if qk:
                    A = lin(p, 'Q', v) @ lin(p, 'K', v).T / n
                    if track: A.retain_grad()
                    logits.append(A)
                    P = torch.softmax(A, -1)
                else:
                    P = Puni
                if keep: vs.append(v.detach())
                w = lin(p, 'O', P @ lin(p, 'V', v))
            else:
                w = lin(p, 'B', torch.relu(lin(p, 'A', v)))
            h = h + c * w
            if collect: U[l] = U[l] + w.detach().double()
        return h, U, logits, recs, vs

    h, _, logits0, recs, vs0 = forward(track=True)
    f = (h / rms(h)) @ r / n
    (torch.as_tensor(chi, dtype=dtype) * f).sum().backward()
    qkrec, gqk, gvo = [], [], []
    eh = par.get('eps_h', 0.0)
    with torch.no_grad():
        for p, name, X, Y in recs:
            if name in 'QK':
                qkrec.append((p, name, Y.grad.T.contiguous(), X.detach(), p[name].clone()))
                gqk.append((Y.grad.T @ X.detach()).pow(2).mean().sqrt().item())
            else:
                G = Y.grad.T @ X.detach()
                if name in 'VO': gvo.append(G.pow(2).mean().sqrt().item())
                eta = par[{'V': 'etaV', 'O': 'etaO', 'A': 'eta1', 'B': 'eta2'}[name]]
                p[name] -= (eta / n) * (torch.sign(G) if not eh else G / (G.abs() + eh))
        e0 = [A.grad.clone() for A in logits0]            # dLoss/dA per attention block
        L0 = [A.detach().clone() for A in logits0]
        del recs
        out = []
        L = len(kinds)
        for mode in (modes if qk else (None,)):
            if mode is not None:
                for p, name, Yg, X, W0 in qkrec:
                    G = Yg @ X
                    p[name].copy_(W0 - (mode['eta' + name] / n) * G / (G.abs() + mode['eps']))
            _, U, logits1, _, vs1 = forward(collect=True)
            U = torch.stack(U)
            G = torch.einsum('lsn,msn->lm', U, U) / (n * S)
            rho = ((G.sum() - G.trace()) / ((L - 1) * G.trace())).item()
            info = dict(rho=rho, logits0=L0, logits1=[a.clone() for a in logits1], e0=e0,
                        gqk=gqk, gvo=gvo, makeup2=(c * U.sum(0)).pow(2).mean().item() / h1.double().pow(2).mean().item())
            if keep: info.update(vs0=vs0, vs1=vs1)
            out.append(info)
            for p, name, Yg, X, W0 in qkrec:
                p[name].copy_(W0)
    return out
