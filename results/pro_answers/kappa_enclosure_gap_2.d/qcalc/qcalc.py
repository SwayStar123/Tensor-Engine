"""Query-role and mixed parts of the second-order Price integrand of softmax attention with normalised q/k.

Conventions (as `kappa_limit_direct_referee.d/limit_direct/check_price.py`): T = 2r positions in two rows of r,
D channels (even), q~_u = sqrt(D) R_u q_u/|q_u|, k~_a = sqrt(D) R_a k_a/|k_a|, s_ua = <q~_u, k~_a>/sqrt(D),
A_ua = softmax over the causal positions a <= u of u's row.  q has shape (H, T, D) (one set of queries per head),
k has shape (T, D) (shared keys).  All tensors float64.

    h^Q = (L^q)^2 F(X; C) + 2 L^q L^k F(X; C) + 2 L^q F(X; delta)        per head, F = A M A^T,

`h_Q` returns the head average; `h_Q_terms` the three terms per head; `h_Q_blocks` evaluates the same thing from
the derivative blocks (tiny sizes only); `Z2_Q` is the majorant of qcalc.md, `norm_bound_terms` and `c2Q` its
norm-only bounds.
"""
import math
import os
import sys

import torch

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..", "..")))
from tensor_engine.primitives.rope import rotary  # noqa: E402

DT = torch.float64


def rot_mats(r, D):
    """R (2r, D, D): R[t] @ x is the engine RoPE rotation of a channel vector at in-row position t % r."""
    basis = torch.eye(D, dtype=DT)[:, None, None, :].expand(D, r, 1, D)
    y = rotary(basis.contiguous())                      # y[j, t, 0, :] = R_t e_j
    return y[:, :, 0, :].permute(1, 2, 0).repeat(2, 1, 1).contiguous()


def causal_mask(r):
    T = 2 * r
    idx = torch.arange(T)
    return (idx[:, None] // r == idx[None, :] // r) & (idx[None, :] <= idx[:, None])


def scores(q, k, R):
    """Unmasked scores s (.., T, T) for q (.., T, D), k (T, D): the forward map of the autograd oracle (differentiable;
    the formulas use `geometry`, a separate code path)."""
    D = q.shape[-1]
    qt = math.sqrt(D) * torch.einsum('uij,...uj->...ui', R, q / (q * q).sum(-1, keepdim=True).sqrt())
    kt = math.sqrt(D) * torch.einsum('aij,aj->ai', R, k / (k * k).sum(-1, keepdim=True).sqrt())
    return torch.einsum('...ui,ai->...ua', qt, kt) / math.sqrt(D)


def attention(q, k, R, mask):
    s = scores(q, k, R)
    w = torch.exp(s) * mask                                          # |s| <= sqrt(D): no overflow
    return w / w.sum(-1, keepdim=True)


def geometry(q, k, r, second=True):
    """Everything the formulas use, for q (H, T, D), k (T, D).

    A[h,u,a]; s; qn[h,u] = |q_u|; kn[a] = |k_a|;
    d[h,u,a,:]  = grad_{q_u} s_ua = P_{q_u} R_u^T k~_a / |q_u|;   dc = d - sum_j A_uj d_uj;   Dv = A dc (= D_ua);
    g[h,u,a,:]  = grad_{k_a} s_ua = P_{k_a} R_a^T q~_u / |k_a|;
    (the mixed derivative B_ua = d^2 s_ua / dq_u dk_a is built per head by `mixed`);
    sc = s - sum_j A_uj s_uj;  V[h,u] = sum_c A_uc dc dc^T (softmax covariance of the d-vectors).
    """
    H, T, D = q.shape
    R, mask = rot_mats(r, D), causal_mask(r)
    qn, kn = q.norm(dim=-1), k.norm(dim=-1)
    qh, kh = q / qn[..., None], k / kn[..., None]
    rD = math.sqrt(D)
    kt = rD * torch.einsum('aij,aj->ai', R, kh)                      # k~_a
    qt = rD * torch.einsum('uij,huj->hui', R, qh)                    # q~_u
    kap = torch.einsum('uji,aj->uai', R, kt)                         # R_u^T k~_a
    lam = torch.einsum('aji,huj->huai', R, qt)                       # R_a^T q~_u
    s = torch.einsum('hui,uai->hua', qh, kap)
    A = torch.softmax(s.masked_fill(~mask, -math.inf), -1)
    d = (kap[None] - s[..., None] * qh[:, :, None, :]) / qn[:, :, None, None]
    dc = d - torch.einsum('hua,huai->hui', A, d)[:, :, None, :]
    g = (lam - s[..., None] * kh[None, None]) / kn[None, None, :, None]
    geo = dict(H=H, T=T, D=D, R=R, mask=mask, A=A, s=s, qn=qn, kn=kn, qh=qh, kh=kh, d=d, dc=dc,
               Dv=A[..., None] * dc, g=g, kap=kap, lam=lam, sc=s - (A * s).sum(-1, keepdim=True))
    if second:
        geo['V'] = torch.einsum('hua,huai,huaj->huij', A, dc, dc)
    return geo


def mixed(geo, h):
    """B[u,a,i,j] = d^2 s_ua / dq_{u,i} dk_{a,j} = sqrt(D) (P_{q_u} R_u^T R_a P_{k_a})_ij / (|q_u| |k_a|) for head h."""
    R, qh, kh, s = geo['R'], geo['qh'][h], geo['kh'], geo['s'][h]
    B = math.sqrt(geo['D']) * torch.einsum('uki,akj->uaij', R, R)
    B -= qh[:, None, :, None] * geo['lam'][h][:, :, None, :]
    B -= geo['kap'][:, :, :, None] * kh[None, :, None, :]
    B += (s[..., None, None] * qh[:, None, :, None]) * kh[None, :, None, :]
    return B / (geo['qn'][h][:, None, None, None] * geo['kn'][None, :, None, None])


def hess_s_centred(geo, h):
    """Hc[u,c] = grad^2_{q_u} s_uc - sum_j A_uj grad^2_{q_u} s_uj, where
    grad^2_{q_u} s_uc = -(d_uc qh_u^T + qh_u d_uc^T)/|q_u| - s_uc P_{q_u}/|q_u|^2."""
    D = geo['D']
    qh, qn, dc, sc = geo['qh'][h], geo['qn'][h], geo['dc'][h], geo['sc'][h]
    P = torch.eye(D, dtype=DT)[None] - qh[:, :, None] * qh[:, None, :]
    sym = dc[..., :, None] * qh[:, None, None, :] + qh[:, None, :, None] * dc[..., None, :]
    return -sym / qn[:, None, None, None] - sc[..., None, None] * P[:, None] / (qn**2)[:, None, None, None]


def hess_A(geo, h):
    """grad^2_{q_u} A_uc = A_uc (dc dc^T - V_u + Hc_uc), shape (T, T, D, D)."""
    dc = geo['dc'][h]
    Gam = dc[..., :, None] * dc[..., None, :] - geo['V'][h][:, None] + hess_s_centred(geo, h)
    return geo['A'][h][..., None, None] * Gam


def bil(X, Y, M):
    """sum_{a,b} M_ab <X_ua, Y_vb> for all (u, v); X, Y of shape (T, T, ...)."""
    T = X.shape[0]
    return torch.einsum('uaf,vaf->uv', X.reshape(T, T, -1), torch.einsum('ab,vbf->vaf', M, Y.reshape(T, T, -1)))


def qk_row_vectors(geo, h, delta, B):
    """Per row u: theta0[u] = sum_{a != b} delta_ab A_ua A_ub <g_ua, g_ub> and the vectors vth[u,c,:] with
    S^u_uv = 2 Q_uv theta0[u] - 2 sum_{c,e} C_ce <vth[u,c], D_ve>   (same-row key pairs)."""
    A, dc, g = geo['A'][h], geo['dc'][h], geo['g'][h]
    gp = A[..., None] * g
    Th = delta[None] * torch.einsum('uai,ubi->uab', gp, gp)
    th1 = Th.sum(-1)[..., None] * dc + torch.einsum('uab,ubi->uai', Th, dc)
    dg = torch.einsum('ab,ubj->uaj', delta, gp)                      # sum_b delta_ab A_ub g_ub
    th2 = A[..., None] * (torch.einsum('uaij,uaj->uai', B, dg)
                          + torch.einsum('ab,ub,ubij,uaj->uai', delta, A, B, g))
    th = th1 + th2
    return Th.sum((-1, -2)), th - A[..., None] * th.sum(1, keepdim=True)


def h_Q_terms(q, k, C, delta, r):
    """The three terms of h^Q per head, each (H, T, T):
    QQ = (L^q)^2 F(X; C),  QK = 2 L^q L^k F(X; C),  Qd = 2 L^q F(X; delta).   Cost O(H T^3 D^2)."""
    geo = geometry(q, k, r)
    H, T = geo['H'], geo['T']
    off = 1 - torch.eye(T, dtype=DT)
    dz = delta * off
    out = torch.zeros(3, H, T, T, dtype=DT)
    for h in range(H):
        A, dc, Dv, g, B = geo['A'][h], geo['dc'][h], geo['Dv'][h], geo['g'][h], mixed(geo, h)
        HA = hess_A(geo, h)
        Q = bil(Dv, Dv, C)
        out[0, h] = dz**2 * bil(HA, HA, C)
        out[2, h] = 2 * dz * bil(Dv, Dv, dz)
        # same-row key pairs
        th0, vth = qk_row_vectors(geo, h, dz, B)
        cross = bil(vth, Dv, C)
        S = 2 * Q * (th0[:, None] + th0[None, :]) - 2 * (cross + cross.T)
        # cross key pairs: sum_{a != b} delta_ab A_ua A_vb ( m <W_ua, W_vb> - nu^v_ua.W_ua g_vb - nu^u_vb.W_vb g_ua
        #                                                    + Q_uv <g_ua, g_vb> ),   W = dc g^T + B
        gp = A[..., None] * g
        Wp = A[..., None, None] * (dc[..., :, None] * g[..., None, :] + B)
        F = A @ C @ A.T
        CAt, AC = C @ A.T, A @ C
        dW = torch.einsum('ab,vbf->vaf', dz, Wp.reshape(T, T, -1))
        Wf = Wp.reshape(T, T, -1)
        X1 = (bil(Wp, Wp, dz * C)
              - torch.einsum('uaf,vaf,av->uv', Wf, dW, CAt)
              - torch.einsum('ubf,vbf,ub->uv', dW, Wf, AC)
              + F * torch.einsum('uaf,vaf->uv', Wf, dW))
        dgp = torch.einsum('ab,vbj->vaj', dz, gp)
        om = torch.einsum('uaij,vaj->uvai', Wp, dgp)                 # A_ua W_ua sum_b delta_ab A_vb g_vb
        nu0 = torch.einsum('ae,ved->vad', C, Dv)                     # sum_e C_ae D_ve
        nub = torch.einsum('ua,vad->vud', A, nu0)
        X2 = -torch.einsum('vad,uvad->uv', nu0, om) + torch.einsum('vud,uvd->uv', nub, om.sum(2))
        X = X1 + X2 + X2.T + Q * bil(gp, gp, dz)
        out[1, h] = dz * (S + 2 * X)
    return out


def h_Q(q, k, C, delta, r):
    """h^Q averaged over heads, (T, T): (1/H) sum_h [ (L^q)^2 F^h(C) + 2 L^q L^k F^h(C) + 2 L^q F^h(delta) ]."""
    return h_Q_terms(q, k, C, delta, r).sum(0).mean(0)


def h_Q_blocks(q, k, C, delta, r):
    """Same three terms from the derivative blocks (formula (B) of qcalc.md), brute force; tiny sizes only.

    hessA[u,c,i,j]  = grad^2_{q_u} A_uc
    E[u,c,a,i,j]    = d^2 A_uc / dq_{u,i} dk_{a,j}
    G[u,c,a,b,i]    = d/dq_{u,i} sum_j d^2 A_uc / dk_{a,j} dk_{b,j}      (a != b)
    """
    geo = geometry(q, k, r)
    H, T = geo['H'], geo['T']
    eye = torch.eye(T, dtype=DT)
    dz = delta * (1 - eye)
    out = torch.zeros(3, H, T, T, dtype=DT)
    for h in range(H):
        A, dc, Dv, g, B = geo['A'][h], geo['dc'][h], geo['Dv'][h], geo['g'][h], mixed(geo, h)
        HA = hess_A(geo, h)
        xi = eye[None] - A[:, None, :]                                # xi[u,c,a] = delta_ca - A_ua
        E = A[:, :, None, None, None] * (
            (xi[..., None] * dc[:, :, None, :] - (A[..., None] * dc)[:, None, :, :])[..., :, None] * g[:, None, :, None, :]
            + xi[..., None, None] * B[:, None])
        gg = torch.einsum('uai,ubi->uab', g, g)
        om = (2 * A[:, None, :, None] * A[:, None, None, :]
              - eye[None, :, :, None] * A[:, None, None, :] - eye[None, :, None, :] * A[:, None, :, None])  # [u,c,a,b]
        Bg = torch.einsum('uaij,ubj->uabi', B, g)
        Bg = Bg + Bg.transpose(1, 2)                                  # B_a g_b + B_b g_a
        vec = (om[..., None] * dc[:, :, None, None, :]
               + 2 * (A[:, :, None] * A[:, None, :])[:, None, :, :, None] * (dc[:, :, None, :] + dc[:, None, :, :])[:, None]
               - eye[None, :, :, None, None] * (A[..., None] * dc)[:, None, None, :, :]
               - eye[None, :, None, :, None] * (A[..., None] * dc)[:, None, :, None, :])
        G = A[:, :, None, None, None] * (vec * gg[:, None, :, :, None] + om[..., None] * Bg[:, None])
        out[0, h] = dz**2 * torch.einsum('ce,ucij,veij->uv', C, HA, HA)
        out[2, h] = 2 * dz * torch.einsum('ce,uci,vei->uv', dz, Dv, Dv)
        GD = torch.einsum('ab,ce,ucabi,vei->uv', dz, C, G, Dv)
        CE = torch.einsum('ce,veaij->vcaij', C, E)
        EE = torch.einsum('ab,ucaij,vcbij->uv', dz, E, CE)
        out[1, h] = dz * (GD + GD.T + 2 * EE)
    return out


# ---------------------------------------------------------------------------------------------------------------
# Majorant (qcalc.md, section 3)

def frob_hess_A_sums(geo, h):
    """eta[u] = sum_c ||grad^2_{q_u} A_uc||_F, exactly, in O(T^3 D):
    ||Gamma_uc||_F^2 = |dc|^4 + ||V||_F^2 + (D-1) sc^2/|q|^4 - 2 dc^T V dc - 2 sc (|dc|^2 - tr V)/|q|^2 + 2 |dc|^2/|q|^2."""
    D, A, dc, sc, qn = geo['D'], geo['A'][h], geo['dc'][h], geo['sc'][h], geo['qn'][h]
    gram2 = torch.einsum('uai,ubi->uab', dc, dc)**2
    n2 = (dc * dc).sum(-1)
    dVd = torch.einsum('uab,ub->ua', gram2, A)
    VF2 = (A * dVd).sum(-1, keepdim=True)
    trV = (A * n2).sum(-1, keepdim=True)
    q2 = (qn**2)[:, None]
    sq = n2**2 + VF2 + (D - 1) * sc**2 / q2**2 - 2 * dVd - 2 * sc * (n2 - trV) / q2 + 2 * n2 / q2
    return (A * sq.clamp_min(0).sqrt()).sum(-1)


def Z2_Q_terms(q, k, C, e, r, tight=False, widen=(1.0, 1.0, 1.0, 1.0)):
    """Per-head majorants (3, H, T, T) of |QQ|, |QK|, |Qd| over all symmetric zero-diagonal Delta, E with
    |Delta| <= e, |E| <= e entrywise and the matrix C + E in place of C (C is the box centre C^).
    rho = max e.  tight=True evaluates the (L^q)^2 term at C exactly (O(T^3 D^2)) and the delta-term by its Gram
    (O(T^4 D)); otherwise everything is O(T^4 + T^3 D) per head."""
    geo = geometry(q, k, r, second=tight)
    H, T, D = geo['H'], geo['T'], geo['D']
    e = e * (1 - torch.eye(T, dtype=DT))
    rho = e.max()
    rQQ, rQ, rn, rm = (w * rho for w in widen)
    out = torch.zeros(3, H, T, T, dtype=DT)
    for h in range(H):
        A, dc, Dv, g, s = geo['A'][h], geo['dc'][h], geo['Dv'][h], geo['g'][h], geo['s'][h]
        qn, kn = geo['qn'][h], geo['kn']
        adc = dc.norm(dim=-1)                                         # |dc_ua|
        N = A * adc                                                   # |D_ua|
        alpha = N.sum(-1)
        gam = g.norm(dim=-1)                                          # |g_ua|
        beta = math.sqrt(D) / (qn[:, None] * kn[None, :])             # >= ||B_ua||_op
        phi = math.sqrt(D) * (D - 2 + s**2 / D).sqrt() / (qn[:, None] * kn[None, :])    # = ||B_ua||_F
        eta = frob_hess_A_sums(geo, h)
        Qp = bil(Dv, Dv, C).abs() + rQ * alpha[:, None] * alpha[None, :]
        # QQ
        if tight:
            HA = hess_A(geo, h)
            QQb = bil(HA, HA, C).abs() + rQQ * eta[:, None] * eta[None, :]
        else:
            QQb = (1 + rQQ) * eta[:, None] * eta[None, :]
        out[0, h] = e**2 * QQb
        # Qd
        if tight:                                                     # sup over the Delta-box of the family, O(T^4 D)
            Gm = torch.einsum('uci,vei->ucve', Dv, Dv)
            out[2, h] = e * torch.einsum('ce,ucve->uv', e, (Gm + Gm.transpose(1, 3)).abs())
        else:
            out[2, h] = 2 * e * (N @ e @ N.T)
        # n+[v,u,a] >= |nu^v_ua|
        nu0 = torch.einsum('ae,ved->vad', C, Dv)
        nub = torch.einsum('ua,vad->vud', A, nu0)
        npl = torch.stack([(nu0[v][None, :, :] - nub[v][:, None, :]).norm(dim=-1) for v in range(T)])
        npl = npl + 2 * rn * (1 - A)[None] * alpha[:, None, None]
        # same-row key pairs
        Thp = e[None] * A[:, :, None] * A[:, None, :] * torch.einsum('uai,ubi->uab', g, g).abs()
        t1 = Thp.sum(-1) * adc + torch.einsum('uab,ub->ua', Thp, adc)
        Ag, Ab = A * gam, A * beta
        t2 = A * (beta * (Ag @ e) + gam * (Ab @ e))
        Sb = 2 * Qp * Thp.sum((-1, -2))[:, None] + 2 * torch.einsum('ua,vua->uv', t1 + t2, npl)
        # cross key pairs
        Adg, Aph = A * adc * gam, A * phi
        F, CAt, AC = A @ C @ A.T, C @ A.T, A @ C
        X1 = torch.zeros(T, T, dtype=DT)
        for u in range(T):
            m = C[:, None, :] - CAt[:, :, None] - AC[u][None, None, :] + F[u][None, :, None]      # m[a,v,b]
            mp = (m.abs() + 4 * rm * (1 - A[u])[:, None, None] * (1 - A)[None]) * e[:, None, :]
            X1[u] = (torch.einsum('avb,a,vb->v', mp, Adg[u], Adg + Ab) + torch.einsum('avb,a,vb->v', mp, Ab[u], Adg)
                     + torch.einsum('avb,a,vb->v', mp, Aph[u], Aph))
        X2 = torch.einsum('vua,ua,va->uv', npl, Adg + Ab, Ag @ e)
        Xb = X1 + X2 + X2.T + Qp * (Ag @ e @ Ag.T)
        out[1, h] = e * (Sb + Sb.T + 2 * Xb)
    return out


def Z2_Q(q, k, C, e, r, tight=False, widen=(1.0, 1.0, 1.0, 1.0)):
    """Z2^Q (T, T): head average of the majorant; >= |h_Q(q, k, C', Delta, r)| entrywise for all symmetric
    zero-diagonal Delta with |Delta| <= e and all symmetric C' with |C' - C| <= e (zero-diagonal difference)."""
    return Z2_Q_terms(q, k, C, e, r, tight, widen).sum(0).mean(0)


def norm_bound_terms(q, k, e, r):
    """The norm-only majorant of Z2^Q per head (3, H, T, T): with p_u = sqrt(D)/|q_u|, r_a = sqrt(D)/|k_a|,
    R*^2 = max r_a^2 over the rows of u and v, rho = max e, c_b = 1/sqrt(D), c_f^2 = (D-1)/D:
      QQ <= rho^2 (1+rho) (2+c_f)^2 p_u^2 p_v^2
      QK <= rho^2 [ (20 + 16 c_b + 2 c_f^2) + (38 + 40 c_b + 8 c_f^2) rho ] R*^2 p_u p_v
      Qd <= 2 rho^2 p_u p_v."""
    H, T, D = q.shape
    rho = e.max()
    p = math.sqrt(D) / q.norm(dim=-1)
    r2 = D / (k * k).sum(-1)
    rowmax = torch.stack([r2[:r].max(), r2[r:].max()])[torch.arange(T) // r]
    R2 = torch.maximum(rowmax[:, None], rowmax[None, :])
    pp = p[:, :, None] * p[:, None, :]
    cb, cf2 = 1 / math.sqrt(D), (D - 1) / D
    off = 1 - torch.eye(T, dtype=DT)
    QQ = rho**2 * (1 + rho) * (2 + math.sqrt(cf2))**2 * pp**2
    QK = rho**2 * ((20 + 16 * cb + 2 * cf2) + (38 + 40 * cb + 8 * cf2) * rho) * R2[None] * pp
    Qd = 2 * rho**2 * pp
    return torch.stack([QQ, QK, Qd]) * off


def c2Q(D=64):
    """(c2, c3) with Z2^Q <= rho^2 (c2 + c3 rho) on G = {all |q|^2, |k|^2 >= D/4} (p, R* <= 2)."""
    cb, cf2 = 1 / math.sqrt(D), (D - 1) / D
    qq = 16 * (2 + math.sqrt(cf2))**2
    return (qq + 16 * (20 + 16 * cb + 2 * cf2) + 8, qq + 16 * (38 + 40 * cb + 8 * cf2))
