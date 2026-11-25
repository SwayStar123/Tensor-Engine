# Item 2: the exact formulas of qcalc.md against an independent oracle (nested automatic differentiation of
# F^h(X; M) = A M A^T through QK-norm, RoPE and the causal softmax; no formula of qcalc.py is used by the oracle
# except the forward map `attention`).  L^q, L^k are evaluated as traces of torch.func Hessians against delta (x) I.
import os, sys, time, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import qcalc
from torch.func import hessian, jvp, vmap
torch.set_num_threads(1)
DT = torch.float64


def rand_problem(r, D, H, seed):
    gen = torch.Generator().manual_seed(seed)
    T = 2 * r
    Y = torch.randn(T, T + 3, generator=gen, dtype=DT)
    C = Y @ Y.T
    s = C.diagonal().sqrt()
    C = 0.7 * C / s[:, None] / s[None, :] + 0.3 * torch.eye(T, dtype=DT)      # PD correlation matrix
    delta = torch.randn(T, T, generator=gen, dtype=DT)
    delta = (delta + delta.T) / 2
    delta.fill_diagonal_(0)
    L = torch.linalg.cholesky(C)
    q = L @ torch.randn(H, T, D, generator=gen, dtype=DT)
    k = L @ torch.randn(T, D, generator=gen, dtype=DT)
    return q, k, C, delta


def price_op(f, argnum, delta, D):
    """L_delta f for f(q, k) -> (T, T), in role `argnum` (0: this head's queries, 1: keys):
    (1/2) sum_{a != b} delta_ab sum_i d^2 f / dx_{a,i} dx_{b,i} = (1/2) sum_m lam_m sum_i D^2_{w_m (x) e_i} f
    with delta = sum_m lam_m w_m w_m^T; each second directional derivative by forward-over-forward mode."""
    lam, W = torch.linalg.eigh(delta)
    dirs = torch.einsum('am,ij->miaj', W, torch.eye(D, dtype=DT)).reshape(-1, W.shape[0], D)   # w_m (x) e_i
    coef = lam.repeat_interleave(D)

    def Lf(q, k):
        def second(v):
            g = (lambda x: f(x, k)) if argnum == 0 else (lambda x: f(q, x))
            first = lambda x: jvp(g, (x,), (v,))[1]
            return jvp(first, ((q, k)[argnum],), (v,))[1]
        return 0.5 * torch.einsum('n,nxy->xy', coef, vmap(second, chunk_size=64)(dirs))
    return Lf


def hess_op(f, argnum, delta):
    """The same operator as the trace of the full Hessian (reverse-then-forward mode) against delta (x) I."""
    return lambda q, k: 0.5 * torch.einsum('xyaibi,ab->xy', hessian(f, argnums=argnum)(q, k), delta)


def oracle(qh, k, C, delta, r):
    """One head (qh (T, D)).  Returns L^q F(C), L^k F(C), (L^q)^2 F(C), 2 L^q L^k F(C), 2 L^q F(delta),
    2 L^k L^q F(C), and the Hessian-trace versions of L^q F(C), L^k F(C), all (T, T)."""
    T, D = qh.shape
    R, mask = qcalc.rot_mats(r, D), qcalc.causal_mask(r)

    def F(q, kk, M):
        A = qcalc.attention(q, kk, R, mask)
        return A @ M @ A.T

    Lq = lambda f: price_op(f, 0, delta, D)
    Lk = lambda f: price_op(f, 1, delta, D)
    FC = lambda q, kk: F(q, kk, C)
    Fd = lambda q, kk: F(q, kk, delta)
    return (Lq(FC)(qh, k), Lk(FC)(qh, k), Lq(Lq(FC))(qh, k), 2 * Lq(Lk(FC))(qh, k), 2 * Lq(Fd)(qh, k),
            2 * Lk(Lq(FC))(qh, k), hess_op(FC, 0, delta)(qh, k), hess_op(FC, 1, delta)(qh, k))


def first_order(q, k, C, delta, r):
    """The known first-order terms per head (problem statement): query term and key terms."""
    geo = qcalc.geometry(q, k, r, second=False)
    H, T = geo['H'], geo['T']
    off = 1 - torch.eye(T, dtype=DT)
    qterm = torch.zeros(H, T, T, dtype=DT)
    kterm = torch.zeros(H, T, T, dtype=DT)
    for h in range(H):
        A, Dv, g = geo['A'][h], geo['Dv'][h], geo['g'][h]
        qterm[h] = delta * off * torch.einsum('usd,vtd,st->uv', Dv, Dv, C)
        F, CAt, AC = A @ C @ A.T, C @ A.T, A @ C
        m = C[None, :, None, :] - CAt[None, :, :, None] - AC[:, None, None, :] + F[:, None, :, None]   # m[u,a,v,b]
        GG = torch.einsum('uad,vbd->uavb', g, g)
        cross = torch.einsum('ab,ua,vb,uavb->uv', delta, A, A, m * GG)
        W = delta[None] * A[:, :, None] * A[:, None, :] * torch.einsum('uad,ubd->uab', g, g)
        same = 0.5 * (2 * F * W.sum((-1, -2))[:, None] - W.sum(-1) @ CAt - W.sum(-2) @ CAt)
        kterm[h] = cross + same + same.T
    return qterm, kterm


def rel(a, b):
    return ((a - b).abs().max() / b.abs().max()).item()


def rel_entry(a, b):
    """Largest entrywise relative error over the entries with |oracle| >= 1e-6 max|oracle|."""
    big = b.abs() >= 1e-6 * b.abs().max()
    return ((a - b).abs()[big] / b.abs()[big]).max().item()


def check_score_derivatives(q, k, r):
    """Closed forms of d, g, grad^2_q s and the mixed derivative B against autograd of the score, all (h, u, a)."""
    geo = qcalc.geometry(q, k, r)
    H, T, D = q.shape
    R = geo['R']
    err = torch.zeros(4)
    for h in range(H):
        B = qcalc.mixed(geo, h)
        P = torch.eye(D, dtype=DT)[None] - geo['qh'][h][:, :, None] * geo['qh'][h][:, None, :]
        for u in range(T):
            for a in range(T):
                def s_fn(qu, ka):
                    qq = torch.zeros(T, D, dtype=DT).index_put((torch.tensor(u),), qu)
                    kk = torch.zeros(T, D, dtype=DT).index_put((torch.tensor(a),), ka)
                    qt = D**0.5 * R[u] @ (qu / (qu * qu).sum().sqrt())
                    kt = D**0.5 * R[a] @ (ka / (ka * ka).sum().sqrt())
                    return (qt * kt).sum() / D**0.5
                qu, ka = q[h, u], k[a]
                dq, dk = torch.func.grad(s_fn, argnums=(0, 1))(qu, ka)
                (Hqq, Hqk), _ = hessian(s_fn, argnums=(0, 1))(qu, ka)
                d, s_ = geo['d'][h, u, a], geo['s'][h, u, a]
                Hcl = -(d[:, None] * geo['qh'][h, u][None, :] + geo['qh'][h, u][:, None] * d[None, :]) / geo['qn'][h, u] \
                    - s_ * P[u] / geo['qn'][h, u]**2
                err = torch.maximum(err, torch.stack([(dq - d).abs().max(), (dk - geo['g'][h, u, a]).abs().max(),
                                                      (Hqq - Hcl).abs().max(), (Hqk - B[u, a]).abs().max()]))
    return err


if __name__ == "__main__":
    worst = {}
    # conventions: the softmax weights are those of the refereed check_price.py (r = 8, D = 64, 4 heads)
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..",
                                    "kappa_limit_direct_referee.d", "limit_direct"))
    import check_price
    gen = torch.Generator().manual_seed(7)
    q8 = torch.randn(4, 16, 64, generator=gen, dtype=DT)
    k8 = torch.randn(16, 64, generator=gen, dtype=DT)
    A_ref = check_price.weights(q8[None], k8[None])[0][0]
    print("max |A(qcalc.geometry) - A(check_price.weights)| at r=8, D=64, H=4:",
          (qcalc.geometry(q8, k8, 8, second=False)['A'] - A_ref).abs().max().item())
    q, k, C, delta = rand_problem(3, 6, 2, 99)
    e4 = check_score_derivatives(q, k, 3)
    print("closed forms vs autograd of the score (r=3, D=6), max abs err: d %.1e  g %.1e  grad^2_q s %.1e  mixed B %.1e"
          % tuple(e4.tolist()))
    worst["score derivatives (abs)"] = e4.max().item()
    geo = qcalc.geometry(q, k, 3)
    eta_err = max((qcalc.frob_hess_A_sums(geo, h) - qcalc.hess_A(geo, h).flatten(-2).norm(dim=-1).sum(-1)).abs().max().item()
                  for h in range(2))
    print("eta_u closed form (frob_hess_A_sums) vs sum_c ||grad^2 A_uc||_F from the matrices: max abs err %.1e" % eta_err)
    worst["eta closed form (abs)"] = eta_err
    for (r, D, H) in [(3, 4, 2), (3, 6, 2), (4, 4, 2), (4, 6, 2), (3, 8, 2), (5, 4, 1)]:
        for seed in range(3):
            t0 = time.time()
            q, k, C, delta = rand_problem(r, D, H, 1000 * r + 10 * D + seed)
            terms = qcalc.h_Q_terms(q, k, C, delta, r)
            blocks = qcalc.h_Q_blocks(q, k, C, delta, r)
            qt, ktm = first_order(q, k, C, delta, r)
            res = {}
            orc = [oracle(q[h], k, C, delta, r) for h in range(H)]
            O = [torch.stack([o[i] for o in orc]) for i in range(8)]
            res['L^q F = delta_uv sum C<D,D>'] = rel(qt, O[0])
            res['L^k F = first-order key terms'] = rel(ktm, O[1])
            res['(L^q)^2 F(C)   formula(C)'] = rel(terms[0], O[2])
            res['2 L^q L^k F(C) formula(C)'] = rel(terms[1], O[3])
            res['2 L^q F(delta) formula(C)'] = rel(terms[2], O[4])
            res['(L^q)^2 F(C)   blocks(B)'] = rel(blocks[0], O[2])
            res['2 L^q L^k F(C) blocks(B)'] = rel(blocks[1], O[3])
            res['2 L^q F(delta) blocks(B)'] = rel(blocks[2], O[4])
            res['(L^q)^2 F(C)   entrywise rel'] = rel_entry(terms[0], O[2])
            res['2 L^q L^k F(C) entrywise rel'] = rel_entry(terms[1], O[3])
            res['2 L^q F(delta) entrywise rel'] = rel_entry(terms[2], O[4])
            res['oracle: L^q L^k = L^k L^q'] = rel(O[5], O[3])
            res['oracle: L^q fwd-fwd = Hessian trace'] = rel(O[0], O[6])
            res['oracle: L^k fwd-fwd = Hessian trace'] = rel(O[1], O[7])
            res['h_Q() = head mean of the sum'] = rel(qcalc.h_Q(q, k, C, delta, r), (O[2] + O[3] + O[4]).mean(0))
            diag = max(O[i].diagonal(dim1=-2, dim2=-1).abs().max().item() for i in (0, 2, 3, 4))
            print(f"r={r} D={D} H={H} seed={seed}  ({time.time() - t0:.1f}s)  max|oracle| QQ {O[2].abs().max():.3e} "
                  f"QK {O[3].abs().max():.3e} Qd {O[4].abs().max():.3e}  oracle diagonal (u=v) max {diag:.1e}", flush=True)
            for name, v in res.items():
                print(f"    {name:36s} max abs err / max |oracle| = {v:.2e}")
                worst[name] = max(worst.get(name, 0.0), v)
    print("WORST over all cases:")
    for name, v in worst.items():
        print(f"    {name:36s} {v:.2e}")
    print("ALL BELOW 1e-8:", all(v < 1e-8 for v in worst.values()))
