"""Key-role part of the second-order Price integrand of softmax attention with normalised queries and keys.

    h^K(X; C, delta) = (L^k_delta)^2 F(X; C) + 2 L^k_delta F(X; delta),   F(X; M) = (1/H) sum_h A_h M A_h^T,
    L^k_delta = (1/2) sum_{a != b} delta_ab <grad_{k_a}, grad_{k_b}>.

Conventions of `check_price.py`: T = rows * r positions, D channels, q~_u = sqrt(D) R_u q_u / |q_u|, scores
s_ua = <R_a^T q~_u, k_a / |k_a|>, causal softmax inside each row. Formulas and proofs: `kcalc.md`.

Public: `h_K` (exact), `Z2_K` (majorant), `LkF` (first order), `pathwise_bound`, `path_consts`, `rot_mats`,
`causal_mask`. C, delta and e must be symmetric (delta, e with zero diagonal); float64 throughout.
"""
import math
import pathlib
import sys

import torch

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[4]))
from tensor_engine.primitives.rope import rotary  # noqa: E402


def rot_mats(r, D, rows=2):
    """(rows * r, D, D): R[t] is the engine RoPE rotation of in-row position t % r."""
    basis = torch.eye(D, dtype=torch.float64)[:, None, None, :].expand(D, r, 1, D).contiguous()
    R = rotary(basis)[:, :, 0, :].permute(1, 2, 0).contiguous()
    return R.repeat(rows, 1, 1)


def causal_mask(r, rows=2):
    t = torch.arange(rows * r)
    return (t[:, None] // r == t[None, :] // r) & (t[None, :] <= t[:, None])


def row_blocks(r, rows=2):
    return [torch.arange(i * r, (i + 1) * r) for i in range(rows)]


def geometry(qh, k, R, mask):
    """One head. A[u,a]; s[u,a]; g[u,a] = grad_{k_a} s_ua; n[a] = k_a/|k_a|;
    Hess_ua = -alpha[u,a] P_a - beta[a] (g_ua n_a^T + n_a g_ua^T)."""
    D = k.shape[-1]
    qt = math.sqrt(D) * torch.einsum('uij,uj->ui', R, qh / qh.norm(dim=-1, keepdim=True))
    kn = k.norm(dim=-1)
    n = k / kn[:, None]
    w = torch.einsum('aji,uj->uai', R, qt)
    s = torch.einsum('uai,ai->ua', w, n)
    g = (w - s[..., None] * n[None]) / kn[None, :, None]
    A = torch.softmax(s.masked_fill(~mask, -math.inf), -1)
    return dict(A=A, s=s, g=g, n=n, alpha=s / kn**2, beta=1 / kn, kn=kn, D=D)


def _forms(P, Q, M):
    """m[u,v,a,b] = x_a^T M y_b and n[u,v,a] = x_a^T M Q[v], with x_a = e_a - P[u], y_b = e_b - Q[v]."""
    MQ, PM = M @ Q.T, P @ M
    PMQ = PM @ Q.T
    m = M[None, None] - MQ.T[None, :, :, None] - PM[:, None, None, :] + PMQ[:, :, None, None]
    return m, MQ.T[None] - PMQ[:, :, None]


def _widths(P, Q, e, rho, widen):
    """Bounds of |x_a^T E y_b| and |x_a^T E Q[v]| over symmetric |E| <= e: 4 rho and 2 rho ('rho', as Lemma A3),
    or the entrywise forms |x_a|^T e |y_b| and |x_a|^T e Q[v] ('entry'), |x_a| = P[u] + (1 - 2 P[u,a]) e_a."""
    shape = (P.shape[0], Q.shape[0], P.shape[1], Q.shape[1])
    if widen == 'rho':
        return torch.full(shape, 4 * rho, dtype=P.dtype), torch.full(shape[:3], 2 * rho, dtype=P.dtype)
    eQ, Pe = e @ Q.T, P @ e
    PeQ = Pe @ Q.T
    fa, fb = (1 - 2 * P)[:, None, :, None], (1 - 2 * Q)[None, :, None, :]
    wn = PeQ[:, :, None] + fa[..., 0] * eQ.T[None]
    wm = wn[..., None] + fb * Pe[:, None, None, :] + fa * fb * e[None, None]
    return wm, wn


def _row(geo, I, dl, absolute):
    """Single-row quantities of the rows u in I: L p = -sum_a om_a x_a and L^2 p = sum_a c_a x_a (p = A_u)."""
    sg = 1.0 if absolute else -1.0
    ab = torch.abs if absolute else (lambda x: x)
    D = geo['D']
    P, g, n = geo['A'][I][:, I], geo['g'][I][:, I], geo['n'][I]
    al, be, d = geo['alpha'][I][:, I], geo['beta'][I], ab(dl[I][:, I])
    G = torch.einsum('uai,uci->uac', g, g)
    N = torch.einsum('ai,uci->uac', n, g)                    # <n_a, g_uc>
    nu = n @ n.T
    Gd = d[None] * ab(G)
    V = Gd * P[:, None, :]
    th = V.sum(-1)
    om = P * th
    Om = om.sum(-1)
    kap = torch.einsum('uac,uac,uc->ua', Gd, Gd, P)
    c1 = 6 * sg * Om[:, None] * om + 2 * P * th**2 + 4 * P * torch.einsum('uac,uc->ua', Gd, om) + sg * P * kap
    # K[u,a,c,e] = g_uc^T Hess_ua g_ue = -alpha_ua (G_ce - N_ac N_ae) - beta_a (G_ca N_ae + N_ac G_ae)
    aG, aN = ab(G), ab(N)
    K = sg * ab(al)[:, :, None, None] * (aG[:, None, :, :] + sg * aN[:, :, :, None] * aN[:, :, None, :]) \
        + sg * be[None, :, None, None] * (aG[:, :, :, None] * aN[:, :, None, :] + aN[:, :, :, None] * aG[:, :, None, :])
    Phi = torch.einsum('ac,uc,ae,ue,uace->uac', d, P, d, P, K)
    chi = d[None]**2 * P[:, None, :] * torch.diagonal(K, dim1=2, dim2=3)
    c2 = (2 * P * Phi.sum(-1) + 4 * torch.einsum('uc,uca->ua', P, Phi)
          + sg * P * chi.sum(-1) + sg * torch.einsum('uc,uca->ua', P, chi))
    tr = (al[:, :, None] * al[:, None, :] * (D - 2 + nu**2)[None]
          - 2 * al[:, :, None] * be[None, None, :] * N * nu[None]
          - 2 * be[None, :, None] * al[:, None, :] * N.transpose(1, 2) * nu[None]
          + 2 * be[None, :, None] * be[None, None, :] * (nu[None] * G + N * N.transpose(1, 2)))
    tau = torch.einsum('ac,ac,uc,uac->ua', d, d, P, ab(tr))
    return dict(P=P, g=g, n=n, G=G, N=N, V=V, th=th, om=om, Om=Om, c=c1 + c2 + sg * P * tau)


def _dir(geo, rI, rJ, I, J, dl, m2, n2, n1, absolute):
    """Terms in which the Hessian or the second L sits in row u: returns (second order, first order), shape (I, J)."""
    sg = 1.0 if absolute else -1.0
    ab = torch.abs if absolute else (lambda x: x)
    P, Q, gI, gJ, nI = rI['P'], rJ['P'], rI['g'], rJ['g'], rI['n']
    al, be = ab(geo['alpha'][I][:, I])[:, None, :, None], geo['beta'][I][None, None, :, None]
    dII, dIJ = ab(dl[I][:, I]), ab(dl[I][:, J])
    aN, aGJJ, V, th = ab(rI['N']), ab(rJ['G']), rI['V'], rI['th'][:, None, :, None]
    aGIJ = ab(torch.einsum('uai,vbi->uvab', gI, gJ))
    aNv = ab(torch.einsum('ai,vbi->vab', nI, gJ))[None]           # |<n_a, g_vb>| as [1,v,a,b]
    A_ = torch.einsum('ua,uva->uv', rI['c'], n2)
    X0 = dIJ[None, None] * P[:, None, :, None] * Q[None, :, None, :]
    Vm = torch.einsum('uac,uvcb->uvab', V, m2)
    inner = (2 * torch.einsum('uc,uvcb->uvb', rI['om'], m2)[:, :, None, :]
             + (rI['Om'][:, None, None, None] + sg * th) * m2 + sg * Vm)
    C1 = (X0 * aGIJ * inner).sum((-1, -2))
    # C2 = -sum_{a,b,c} delta_ab delta_ac p_a p_c p'_b (m_ab + m_cb) g_uc^T Hess_ua g_vb
    Y1 = dII[None] * P[:, None, :]
    YN = Y1 * aN
    sYN, YNm = YN.sum(-1)[:, None, :, None], torch.einsum('uac,uvcb->uvab', YN, m2)
    E1, E2 = torch.einsum('uac,uvcb->uvab', Y1, aGIJ), torch.einsum('uac,uvcb->uvab', Y1, aGIJ * m2)
    S = (sg * al * (m2 * E1 + E2) + al * aNv * (m2 * sYN + YNm)
         + sg * be * aNv * (m2 * th + Vm) + sg * be * aGIJ * (m2 * sYN + YNm))
    C2 = sg * (X0 * S).sum((-1, -2))
    # D3: sum_{a,b} delta_ab^2 p_a p'_b m_ab g_vb^T Hess_ua g_vb
    #     - sum_{a,b,d} delta_ab delta_ad p_a p'_b p'_d (m_ab + m_ad) g_vb^T Hess_ua g_vd
    Kd = sg * al * (torch.diagonal(aGJJ, dim1=1, dim2=2)[None, :, None, :] + sg * aNv**2) + 2 * sg * be * aGIJ * aNv
    Z1 = dIJ[None] * Q[:, None, :]                                # [v,a,d]
    F1 = torch.einsum('vad,vdb->vab', Z1, aGJJ)[None]
    F2 = torch.einsum('vad,uvad,vdb->uvab', Z1, m2, aGJJ)
    zN, zNm = (Z1[None] * aNv).sum(-1, keepdim=True), (Z1[None] * aNv * m2).sum(-1, keepdim=True)
    zG, zGm = (Z1[None] * aGIJ).sum(-1, keepdim=True), (Z1[None] * aGIJ * m2).sum(-1, keepdim=True)
    Sv = (sg * al * (m2 * F1 + F2) + al * aNv * (m2 * zN + zNm)
          + sg * be * aGIJ * (m2 * zN + zNm) + sg * be * aNv * (m2 * zG + zGm))
    D3 = (X0 * (dIJ[None, None] * m2 * Kd + sg * Sv)).sum((-1, -2))
    return A_ + 2 * (C1 + C2) + D3, sg * torch.einsum('ua,uva->uv', rI['om'], n1)


def _sym(geo, rI, rJ, I, J, dl, m2, m1, absolute):
    """Terms symmetric under the exchange of the two rows: (second order, first order), shape (I, J)."""
    sg = 1.0 if absolute else -1.0
    ab = torch.abs if absolute else (lambda x: x)
    D = geo['D']
    P, Q, gI, gJ, nI, nJ = rI['P'], rJ['P'], rI['g'], rJ['g'], rI['n'], rJ['n']
    alI, alJ, beI, beJ = geo['alpha'][I][:, I], geo['alpha'][J][:, J], geo['beta'][I], geo['beta'][J]
    dIJ = ab(dl[I][:, J])
    GIJ = torch.einsum('uai,vbi->uvab', gI, gJ)
    NvIJ = torch.einsum('ai,vbi->vab', nI, gJ)[None]                     # <n_a, g_vb> as [1,v,a,b]
    NuJI = torch.einsum('bi,uai->uab', nJ, gI)[:, None]                  # <n_b, g_ua> as [u,1,a,b]
    nu = (nI @ nJ.T)[None, None]
    B = 2 * torch.einsum('ua,vb,uvab->uv', rI['om'], rJ['om'], m2)
    U = dIJ[None, None] * ab(GIJ)
    Uq, Up = U * Q[None, :, None, :], U * P[:, None, :, None]
    W = Up * Q[None, :, None, :]
    D1 = (torch.einsum('uvab,uvab,ua,vb,uvab->uv', U, U, P, Q, m2)
          + 2 * sg * torch.einsum('ua,uva,uva->uv', P, (Uq * m2).sum(-1), Uq.sum(-1))
          + 2 * sg * torch.einsum('vb,uvb,uvb->uv', Q, (Up * m2).sum(-2), Up.sum(-2))
          + 2 * W.sum((-1, -2)) * (W * m2).sum((-1, -2))
          + 2 * torch.einsum('uva,uvb,uvab->uv', W.sum(-1), W.sum(-2), m2))
    a_, b_ = alI[:, None, :, None], alJ[None, :, None, :]
    ba, bb = beI[None, None, :, None], beJ[None, None, None, :]
    tr = (a_ * b_ * (D - 2 + nu**2) - 2 * a_ * bb * NvIJ * nu - 2 * ba * b_ * NuJI * nu
          + 2 * ba * bb * (nu * GIJ + NvIJ * NuJI))
    D4 = torch.einsum('ab,ab,ua,vb,uvab,uvab->uv', dIJ, dIJ, P, Q, m2, ab(tr))
    return B + D1 + D4, torch.einsum('ab,ua,vb,uvab,uvab->uv', dIJ, P, Q, ab(GIJ), m1)


def _head(geo, dl, blocks, forms, absolute):
    """Per head: (second-order part, first-order part); `forms(P, Q, I, J)` gives (m2, n2, m1, n1) of block (I, J)."""
    T = geo['A'].shape[0]
    out2, out1 = (torch.zeros(T, T, dtype=geo['A'].dtype) for _ in range(2))
    rows = [_row(geo, I, dl, absolute) for I in blocks]
    for i, I in enumerate(blocks):
        for j, J in enumerate(blocks):
            m2, n2, m1, n1 = forms(rows[i]['P'], rows[j]['P'], I, J)
            s2, s1 = _sym(geo, rows[i], rows[j], I, J, dl, m2, m1, absolute)
            d2, d1 = _dir(geo, rows[i], rows[j], I, J, dl, m2, n2, n1, absolute)
            out2[I[:, None], J[None, :]] += s2 + d2
            out1[I[:, None], J[None, :]] += s1 + d1
            out2[J[:, None], I[None, :]] += d2.T        # the same with the two rows exchanged
            out1[J[:, None], I[None, :]] += d1.T
    return out2, out1


def _exact_forms(M2, M1):
    def forms(P, Q, I, J):
        return (*_forms(P, Q, M2[I][:, J]), *_forms(P, Q, M1[I][:, J]))
    return forms


def _setup(q, k, r, blocks):
    T, D = k.shape
    R, mask = rot_mats(r, D, T // r), causal_mask(r, T // r)
    blocks = row_blocks(r, T // r) if blocks is None else blocks
    return [geometry(qh, k, R, mask) for qh in q], blocks


def LkF(q, k, M, delta, r, blocks=None):
    """Exact L^k_delta F(X; M), head average, (T, T). M and delta symmetric, delta with zero diagonal."""
    geos, blocks = _setup(q, k, r, blocks)
    return sum(_head(geo, delta, blocks, _exact_forms(M, M), False)[1] for geo in geos) / len(geos)


def h_K(q, k, C, delta, r, blocks=None, parts=False):
    """Exact h^K = (L^k_delta)^2 F(X; C) + 2 L^k_delta F(X; delta), head average, (T, T).

    q (H, T, D), k (T, D) float64; C, delta symmetric (T, T), delta with zero diagonal; rows of r positions.
    `parts=True` returns ((L^k)^2 F(C), L^k F(delta)) separately."""
    geos, blocks = _setup(q, k, r, blocks)
    res = [_head(geo, delta, blocks, _exact_forms(C, delta), False) for geo in geos]
    second, first = (sum(x[i] for x in res) / len(geos) for i in range(2))
    return (second, first) if parts else second + 2 * first


def Z2_K(q, k, C, e, r, widen='rho', blocks=None, parts=False):
    """Majorant: Z2_K >= |h_K(q, k, C', Delta)| entrywise for all symmetric zero-diagonal |Delta| <= e and all
    symmetric C' with |C' - C| <= e entrywise (C = C^ the box centre). Head average of the per-head majorants.

    widen='rho' adds 4 rho / 2 rho to the C-dependent brackets (as Lemma A3); 'entry' uses |x|^T e |y|.
    `parts=True` returns (degree-2 part, degree-3 widening part); their sum is the majorant."""
    geos, blocks = _setup(q, k, r, blocks)
    rho = e.max().item()

    def forms(part):
        def f(P, Q, I, J):
            m, n = _forms(P, Q, C[I][:, J])
            wm, wn = _widths(P, Q, e[I][:, J], rho, widen)
            if part == 'all':
                return m.abs() + wm, n.abs() + wn, wm, wn
            return (m.abs(), n.abs(), wm, wn) if part == 'centre' else (wm, wn, torch.zeros_like(wm), torch.zeros_like(wn))
        return f

    def total(part):
        res = [_head(geo, e, blocks, forms(part), True) for geo in geos]
        return sum(x[0] + 2 * x[1] for x in res) / len(geos)
    return (total('centre'), total('widening')) if parts else total('all')


def path_consts(D=64):
    """(a0, a1) of the norm-only bound Z2_K <= rho^2 R^4 (a0 + a1 rho) + 16 rho^2 R^2 (kcalc.md, Theorem 3)."""
    k3, t4 = 2 / math.sqrt(D), (D - 1) / D                # |g^T Hess g| <= k3 r^2 r r, |tr Hess Hess| <= t4 r^2 r^2
    c4 = 13 + 8 * k3 + t4                                 # |c_a| <= c4 rho^2 R^4 p_a
    box = 31 + 14 * k3 + t4                               # T_B, T_C, T_D: factor (1 + 4 rho)
    return 2 * c4 + box, 4 * c4 + 4 * box                 # T_A: factor (1 + 2 rho), by the PSD lemma


def pathwise_bound(rho, R, D=64):
    """Norm-only bound (*K) of Z2_K (either widening, C^ a correlation matrix); R = R2 or R* (float or tensor),
    R*^2 = max r_a^2, R2^2 = max_{a != b} r_a r_b over the positions of row(u) + row(v), r_a = sqrt(D)/|k_a|."""
    a0, a1 = path_consts(D)
    return rho**2 * R**4 * (a0 + a1 * rho) + 16 * rho**2 * R**2
