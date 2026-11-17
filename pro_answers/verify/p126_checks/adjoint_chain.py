"""Referee check of P126 section 3 (joint forward/adjoint chain, (25)-(41)).
Toy: 2x2 covariance, J = 3 blocks, forward C_{j+1} = C_j + a2 mean_i psi psi^T (psi = q / max(|q|, c) or the smooth
q / sqrt(|q|^2 + c^2), q = A(C) Z), terminal P_L = g(C_L) = DN(C_L)^*[Q] (answer (40)), backward
P_j = P_{j+1} + a2 mean_i J(q_i)^T P_{j+1} J(q_i) with fresh backward samples q_i = A(C_j) Z'_i, J the (rough / smooth) Jacobian.
Population quantities come from polar quadrature with the clamp circle as a breakpoint (accurate to ~1e-13).
Every 'sup' below is a numerical sup over a finite domain (points visited by n = 4 forward tapes), labelled as such."""
import math
import time
import zlib
import multiprocessing as mp
import numpy as np
from scipy import stats
from common import check, summary, A_of

T0 = time.time()
EPS, AL2, CC, J = 0.1, 0.5, 1.0, 3
C0 = np.array([[1.0, 0.4], [0.4, 0.8]])
C0P = np.array([[0.7, 0.3], [0.3, 0.4]])
Q0 = np.array([[0.6, 0.4], [0.4, -0.5]])
EB = np.array([[[1, 0], [0, 0]], [[0, 0], [0, 1]], [[0, 1], [1, 0]]], float)
EB[2] /= math.sqrt(2)                                   # orthonormal basis of Sym(2) in the Frobenius inner product
I2 = np.eye(2)


# ------------------------------------------------------------------ maps
def jac(q, kind):
    n2 = np.maximum((q ** 2).sum(-1), 1e-300)[..., None, None]
    outer = q[..., :, None] * q[..., None, :]
    if kind == "rough":
        nq = np.sqrt(n2)
        return (I2 - (nq > CC) * outer / n2) / np.maximum(nq, CC)
    s2 = n2 + CC ** 2
    return (I2 - outer / s2) / np.sqrt(s2)


def hmap(q, kind):
    n2 = (q ** 2).sum(-1, keepdims=True)
    y = q / (np.maximum(np.sqrt(n2), CC) if kind == "rough" else np.sqrt(n2 + CC ** 2))
    return y[..., :, None] * y[..., None, :]


def DN_adj(C, Q, eps=EPS, diag_term=True):
    """(40): D_s Q D_s - diag((Q N)_ii / q_i)."""
    q = np.diagonal(C, axis1=-2, axis2=-1) + eps
    s = q ** -0.5
    N = C * s[..., :, None] * s[..., None, :]
    out = s[..., :, None] * Q * s[..., None, :]
    if diag_term:
        d = np.einsum("...ij,...ji->...i", Q, N) / q
        out = out - d[..., :, None] * np.eye(C.shape[-1])
    return out


def g_term(C):
    return DN_adj(C, Q0)


def fwd_step(C, Z, kind):
    A = A_of(C, EPS)
    q = np.einsum("rab,rnb->rna", A, Z)
    return C + AL2 * hmap(q, kind).mean(1)


def bwd_step(C, P, Zb, kind):
    A = A_of(C, EPS)
    q = np.einsum("rab,rnb->rna", A, Zb)
    Jm = jac(q, kind)
    return P + AL2 * (Jm.swapaxes(-1, -2) @ P[:, None] @ Jm).mean(1)


def Ffun(CL, P0):
    return np.einsum("rab,ba->r", P0, C0P) + CL[:, 0, 1]


def Fnl(CL, P0):
    """Nonlinear joint functional used for the unbiasedness test (large plug-in bias, so the test has power)."""
    return np.einsum("rab,rba->r", P0, CL) + 4 * CL[:, 0, 1] ** 2


def sim(n, R, mode, kind, seed, keep_all=False, fun=Ffun):
    """Fine (2n), coarse a, b (n each). mode: split | indep | fwd_only | reuse. Returns Delta^2 data per replica."""
    rng = np.random.default_rng(seed)
    out = {"dC": [], "dP": [], "dF": [], "FF": []}
    if keep_all:
        for j in range(J + 1):
            out[f"dP{j}"] = []
    chunk = max(1, int(1.5e6 // (2 * n)))
    for st in range(0, R, chunk):
        r = min(chunk, R - st)
        C = {p: np.broadcast_to(C0, (r, 2, 2)).copy() for p in "FAB"}
        tape = {p: [C[p]] for p in "FAB"}
        ZS = []
        for j in range(J):
            Z = rng.standard_normal((r, 2 * n, 2))
            if mode == "indep":
                ZA, ZB = rng.standard_normal((r, n, 2)), rng.standard_normal((r, n, 2))
            else:
                ZA, ZB = Z[:, :n], Z[:, n:]
            ZS.append((Z, ZA, ZB))
            for p, Zp in (("F", Z), ("A", ZA), ("B", ZB)):
                C[p] = fwd_step(C[p], Zp, kind)
                tape[p].append(C[p])
        P = {p: g_term(C[p]) for p in "FAB"}
        Ps = {p: [P[p]] for p in "FAB"}
        for j in range(J - 1, -1, -1):
            if mode == "reuse":
                Z, ZA, ZB = ZS[j]
            else:
                Z = rng.standard_normal((r, 2 * n, 2))
                if mode in ("indep", "fwd_only"):
                    ZA, ZB = rng.standard_normal((r, n, 2)), rng.standard_normal((r, n, 2))
                else:
                    ZA, ZB = Z[:, :n], Z[:, n:]
            for p, Zp in (("F", Z), ("A", ZA), ("B", ZB)):
                P[p] = bwd_step(tape[p][j], P[p], Zp, kind)
                Ps[p].insert(0, P[p])
        nrm = lambda X: (X ** 2).sum((-1, -2))
        out["dC"].append(nrm(C["F"] - (C["A"] + C["B"]) / 2))
        out["dP"].append(nrm(P["F"] - (P["A"] + P["B"]) / 2))
        Ff = fun(C["F"], P["F"])
        out["dF"].append((Ff - (fun(C["A"], P["A"]) + fun(C["B"], P["B"])) / 2) ** 2)
        out["FF"].append(Ff)
        if keep_all:
            for j in range(J + 1):
                out[f"dP{j}"].append(nrm(Ps["F"][j] - (Ps["A"][j] + Ps["B"][j]) / 2))
    return {k: np.concatenate(v) for k, v in out.items()}


def single_path(n, R, kind, seed, nb=None):
    """Plug-in forward tapes and adjoints with n samples per stage (backward fresh, nb samples)."""
    rng = np.random.default_rng(seed)
    nb = n if nb is None else nb
    C = np.broadcast_to(C0, (R, 2, 2)).copy()
    Cs = [C]
    for _ in range(J):
        C = fwd_step(C, rng.standard_normal((R, n, 2)), kind)
        Cs.append(C)
    P = g_term(C)
    Ps = [P]
    for j in range(J - 1, -1, -1):
        P = bwd_step(Cs[j], P, rng.standard_normal((R, nb, 2)), kind)
        Ps.insert(0, P)
    return Cs, Ps


# ------------------------------------------------------------------ population by polar quadrature
GLX, GLW = np.polynomial.legendre.leggauss(40)


def quad_Z(f, As, nphi=96, rmax=11.0):
    """E_Z f(Z), Z ~ N(0, I_2), breakpoints at |A_i Z| = CC (the clamp circles)."""
    phi = 2 * np.pi * np.arange(nphi) / nphi
    u = np.stack([np.cos(phi), np.sin(phi)], 1)
    rs = [CC / np.linalg.norm(u @ A.T, axis=1) for A in As]
    bp = np.minimum(np.sort(np.stack([np.zeros(nphi)] + rs + [np.full(nphi, rmax)], 1), 1), rmax)
    a, b = bp[:, :-1, None], bp[:, 1:, None]
    r = 0.5 * (b - a) * GLX + 0.5 * (a + b)
    w = 0.5 * (b - a) * GLW * r * np.exp(-r ** 2 / 2) / nphi
    Z = r[..., None] * u[:, None, None, :]
    val = f(Z)
    return np.tensordot(w, val, axes=([0, 1, 2], [0, 1, 2]))


def T_of(q, kind):
    """T_k = J^T E_k J, shape (..., 3, 2, 2)."""
    Jm = jac(q, kind)
    return np.einsum("...ba,kbc,...cd->...kad", Jm, EB, Jm)


def adj_op(C, kind):
    A = A_of(C, EPS)
    M = quad_Z(lambda Z: np.einsum("kad,...lad->...kl", EB, T_of(Z @ A.T, kind)), [A])
    return np.eye(3) + AL2 * M


def mu_pop(C, kind):
    A = A_of(C, EPS)
    return C + AL2 * quad_Z(lambda Z: hmap(Z @ A.T, kind), [A])


def coords(M):
    return np.einsum("kab,...ab->...k", EB, M)


def uncoords(v):
    return np.einsum("k,kab->ab", v, EB)


def pop_F(kind, fun):
    Cs, Ps, _ = pop_chain(kind)
    return float(fun(Cs[-1][None], Ps[0][None])[0])


def pop_chain(kind):
    Cs = [C0]
    for _ in range(J):
        Cs.append(mu_pop(Cs[-1], kind))
    P = [coords(g_term(Cs[-1]))]
    for j in range(J - 1, -1, -1):
        P.insert(0, adj_op(Cs[j], kind) @ P[0])
    Ps = [uncoords(v) for v in P]
    return Cs, Ps, float(np.trace(Ps[0] @ C0P) + Cs[-1][0, 1])


def quad_selftest():
    rng = np.random.default_rng(0)
    C = np.array([[1.3, 0.5], [0.5, 0.7]])
    A = A_of(C, EPS)
    Z = rng.standard_normal((4_000_000, 2))
    q = Z @ A.T
    for kind in ("rough", "smooth"):
        mc = hmap(q, kind).mean(0)
        qd = quad_Z(lambda Zz: hmap(Zz @ A.T, kind), [A])
        mcT = np.einsum("kad,nlad->kl", EB, T_of(q[:500_000], kind)) / 500_000
        qT = quad_Z(lambda Zz: np.einsum("kad,...lad->...kl", EB, T_of(Zz @ A.T, kind)), [A])
        check(f"quadrature vs MC ({kind}): E h and E[J^T E J]", np.abs(mc - qd).max() < 2e-3 and np.abs(mcT - qT).max() < 3e-3,
              f"max diff E h {np.abs(mc - qd).max():.1e} (MC se ~ 5e-4), E T {np.abs(mcT - qT).max():.1e}")
    for kind in ("rough", "smooth"):
        f = lambda nphi: quad_Z(lambda Zz: hmap(Zz @ A.T, kind), [A], nphi=nphi)
        e1 = np.abs(f(96) - f(192)).max()
        check(f"quadrature converged ({kind}): nphi 96 vs 192", e1 < 1e-12, f"{e1:.1e}")


# ------------------------------------------------------------------ slope driver
def slope_job(args):
    n, R, mode, kind, seed = args
    d = sim(n, R, mode, kind, seed)
    return {k: (v.mean(), v.std() / math.sqrt(len(v))) for k, v in d.items()}


def fit(ns, vals, lo=64):
    ns, vals = np.array(ns, float), np.array(vals)
    m = ns >= lo
    return np.polyfit(np.log(ns[m]), np.log(vals[m]), 1)[0]


# ------------------------------------------------------------------ constants (numerical sups over a finite domain)
def sym_sphere(m, rng):
    v = rng.standard_normal((m, 3))
    return v / np.linalg.norm(v, axis=1, keepdims=True)


def op_norm(M):
    return np.linalg.svd(M, compute_uv=False)[0]


def adj_constants(Cs_dom, kind, rng):
    A0 = A1 = A2 = 0.0
    dirs = sym_sphere(400, rng)
    hh = 1e-3
    for C in Cs_dom:
        a0 = adj_op(C, kind)
        A0 = max(A0, op_norm(a0))
        dm = []
        d2 = []
        for k in range(3):
            Ap, Am = adj_op(C + hh * EB[k], kind), adj_op(C - hh * EB[k], kind)
            dm.append((Ap - Am) / (2 * hh))
            d2.append((Ap - 2 * a0 + Am) / hh ** 2)
        dm, d2 = np.array(dm), np.array(d2)
        A1 = max(A1, max(op_norm(np.einsum("k,kab->ab", e, dm)) for e in dirs))
        A2 = max(A2, max(op_norm(np.einsum("k,kab->ab", e, d2)) for e in dirs[:120]))
    return A0, A1, A2


def noise_constants(C, kind, p_dirs):
    """s^2 = lambda_max(W), Q4 = sup_p E|Xi p|^4 (Xi p = a2 (J^T p J - E J^T p J))."""
    A = A_of(C, EPS)
    mean = quad_Z(lambda Z: T_of(Z @ A.T, kind), [A])                 # (3,2,2)
    W = quad_Z(lambda Z: np.einsum("...kad,...lad->...kl", T_of(Z @ A.T, kind), T_of(Z @ A.T, kind)), [A]) - np.einsum("kad,lad->kl", mean, mean)
    s2 = AL2 ** 2 * np.linalg.eigvalsh(W)[-1]

    def f4(Z):
        T = T_of(Z @ A.T, kind)
        U = np.einsum("gk,...kad->...gad", p_dirs, T - mean)
        return ((U ** 2).sum((-1, -2))) ** 2

    q4 = AL2 ** 4 * quad_Z(f4, [A], nphi=64).max()
    return s2, q4


def B_r(C, kind, p_dirs, r):
    """sup_p (E|B(C,Z)p|_F^r)^(1/r), B p = p + a2 J^T p J (exact quadrature, sup over a sphere grid in Sym(2))."""
    A = A_of(C, EPS)

    def f(Z):
        T = T_of(Z @ A.T, kind)
        U = np.einsum("gk,kad->gad", p_dirs, EB)[None, None, None] + AL2 * np.einsum("gk,...kad->...gad", p_dirs, T)
        return ((U ** 2).sum((-1, -2))) ** (r / 2)

    return quad_Z(f, [A], nphi=64).max() ** (1 / r)


def pair_consts(C, D, kind):
    """E|[Xi(C)-Xi(D)] E_k|^2 Gram matrix (3x3) times a2^2, and the forward counterpart E|xi(C)-xi(D)|^2."""
    AC, AD = A_of(C, EPS), A_of(D, EPS)

    def f(Z):
        T1, T2 = T_of(Z @ AC.T, kind), T_of(Z @ AD.T, kind)
        dT = T1 - T2
        return dT

    mdT = quad_Z(f, [AC, AD])
    W = quad_Z(lambda Z: np.einsum("...kad,...lad->...kl", f(Z), f(Z)), [AC, AD]) - np.einsum("kad,lad->kl", mdT, mdT)
    gf = lambda Z: coords(hmap(Z @ AC.T, kind) - hmap(Z @ AD.T, kind))
    mg = quad_Z(gf, [AC, AD])
    wf = quad_Z(lambda Z: (gf(Z) ** 2).sum(-1), [AC, AD]) - (mg ** 2).sum()
    return AL2 ** 2 * np.linalg.eigvalsh(W)[-1], AL2 ** 2 * wf


def fwd_constants(C, kind, rng):
    a0 = mu_pop(C, kind)
    hh = 1e-3
    Jm = np.array([(coords(mu_pop(C + hh * EB[k], kind)) - coords(mu_pop(C - hh * EB[k], kind))) / (2 * hh) for k in range(3)]).T
    L = op_norm(Jm)
    dirs = sym_sphere(80, rng)
    H = max(np.linalg.norm(coords(mu_pop(C + hh * uncoords(e), kind) - 2 * a0 + mu_pop(C - hh * uncoords(e), kind))) / hh ** 2 for e in dirs)
    A = A_of(C, EPS)
    m = quad_Z(lambda Z: coords(hmap(Z @ A.T, kind)), [A])
    s2 = AL2 ** 2 * (quad_Z(lambda Z: (coords(hmap(Z @ A.T, kind)) ** 2).sum(-1), [A]) - (m ** 2).sum())
    m4 = AL2 ** 4 * quad_Z(lambda Z: ((coords(hmap(Z @ A.T, kind)) - m) ** 2).sum(-1) ** 2, [A])
    return L, H, s2, m4


def Dfun_g(C, rng, hh=1e-4):
    """||g||, ||Dg||, ||D^2 g|| (Frobenius, symmetric directions) by FD at C."""
    g0 = np.linalg.norm(g_term(C))
    G1 = np.array([(coords(g_term(C + hh * EB[k])) - coords(g_term(C - hh * EB[k]))) / (2 * hh) for k in range(3)]).T
    dirs = sym_sphere(60, rng)
    H = max(np.linalg.norm(coords(g_term(C + hh * uncoords(e)) - 2 * g_term(C) + g_term(C - hh * uncoords(e)))) / hh ** 2 for e in dirs)
    return g0, op_norm(G1), H


def main_slopes():
    print("=== Part 1: level moments vs n; forward/adjoint split coupling and controls ===", flush=True)
    ns = [4, 16, 64, 256, 1024]
    BUD = 5e6
    res = {}
    jobs = []
    combos = [("split", "rough"), ("split", "smooth"), ("indep", "rough"), ("reuse", "rough"), ("fwd_only", "rough")]
    for mode, kind in combos:
        for n in ns:
            jobs.append((n, int(min(300_000, BUD / n)), mode, kind, zlib.crc32(f'{mode}{kind}{n}'.encode())))
    with mp.Pool(3) as pool:
        outs = pool.map(slope_job, jobs, chunksize=1)
    for (n, R, mode, kind, _), o in zip(jobs, outs):
        res[(mode, kind, n)] = o
    sl = {}
    for mode, kind in combos:
        row = {}
        for key, nm in (("dC", "C_L"), ("dP", "P_0"), ("dF", "F")):
            v = [res[(mode, kind, n)][key][0] for n in ns]
            se = [res[(mode, kind, n)][key][1] for n in ns]
            s = fit(ns, v)
            row[key] = s
            print(f"   {mode:9s} {kind:6s} {nm:3s}: n^1.5 E Delta^2 = {[f'{n ** 1.5 * x:.3e}' for n, x in zip(ns, v)]} (rel se {[f'{e / x:.2f}' for e, x in zip(se, v)]}), slope(n>=64) {s:.3f}", flush=True)
        sl[(mode, kind)] = row
    tol = 0.15
    check("split/rough: forward C_L slope -2 (Lipschitz clamp)", abs(sl[("split", "rough")]["dC"] + 2) < tol, f"{sl[('split', 'rough')]['dC']:.3f}")
    check("split/rough: adjoint P_0 slope -1.5", abs(sl[("split", "rough")]["dP"] + 1.5) < tol, f"{sl[('split', 'rough')]['dP']:.3f}")
    check("split/rough: functional F slope -1.5", abs(sl[("split", "rough")]["dF"] + 1.5) < tol, f"{sl[('split', 'rough')]['dF']:.3f}")
    check("split/smooth: C_L, P_0, F slopes -2", all(abs(sl[("split", "smooth")][k] + 2) < tol for k in ("dC", "dP", "dF")),
          f"{[round(sl[('split', 'smooth')][k], 3) for k in ('dC', 'dP', 'dF')]}")
    check("control: independent coarse paths -> slope -1 (all of C_L, P_0, F)", all(abs(sl[("indep", "rough")][k] + 1) < tol for k in ("dC", "dP", "dF")),
          f"{[round(sl[('indep', 'rough')][k], 3) for k in ('dC', 'dP', 'dF')]}")
    check("control: forward split but backward coarse independent -> P_0, F slope -1 (backward coupling is needed)",
          abs(sl[("fwd_only", "rough")]["dP"] + 1) < tol and abs(sl[("fwd_only", "rough")]["dF"] + 1) < tol, f"P {sl[('fwd_only', 'rough')]['dP']:.3f}, F {sl[('fwd_only', 'rough')]['dF']:.3f}, C {sl[('fwd_only', 'rough')]['dC']:.3f}")
    r = sl[("reuse", "rough")]
    print(f"   REPORT reuse of forward samples in backward pass (rough): slopes C {r['dC']:.3f}, P {r['dP']:.3f}, F {r['dF']:.3f}")
    return res


def unbiased(kind="rough", n0=4, NR=1_200_000):
    print("--- unbiasedness of Y = Y0 + Delta_K / p_K, q = 2^(-5/4), split coupling, rough clamp ---", flush=True)
    Cs, Ps, _ = pop_chain(kind)
    REF = pop_F(kind, Fnl)
    print(f"   population reference F* = tr(P_0* C_L*) + 4 (C_L*_01)^2 = {REF:.12f} (C_L* = {np.round(Cs[-1], 6).tolist()})")
    rng = np.random.default_rng(2605)
    qq = 2 ** -1.25
    K = rng.geometric(1 - qq, NR)                       # support 1, 2, ...: p_k = (1-q) q^(k-1)
    Y = np.empty(NR)
    cost = 0
    # base
    Cb, Pb = [], []
    for st in range(0, NR, 200_000):
        r = min(200_000, NR - st)
        CsB, PsB = single_path(n0, r, kind, 11 + st)
        Y[st:st + r] = Fnl(CsB[-1], PsB[0])
    cost += NR * n0
    for k in np.unique(K):
        idx = np.where(K == k)[0]
        pk = (1 - qq) * qq ** (k - 1)
        nk = n0 * 2 ** (k - 1)
        step = max(1, int(1.5e6 // (2 * nk)))
        vals = []
        for st in range(0, len(idx), step):
            r = min(step, len(idx) - st)
            d = signed_delta(nk, r, kind, 1000 * k + st)
            vals.append(d)
        Y[idx] += np.concatenate(vals) / pk
        cost += 4 * nk * len(idx)
    zz = (Y.mean() - REF) / (Y.std() / math.sqrt(NR))
    # plug-in control: Q_{n0}
    CsB, PsB = single_path(n0, 600_000, kind, 77)
    pl = Fnl(CsB[-1], PsB[0])
    zp = (pl.mean() - REF) / (pl.std() / math.sqrt(len(pl)))
    check("randomised estimator Y unbiased for F(C_L*, P_0*) (population quadrature reference)", abs(zz) < 4,
          f"E Y {Y.mean():.6f} +- {Y.std() / math.sqrt(NR):.6f} vs {REF:.6f}, z {zz:.2f}; Var Y {Y.var():.4f}; work/n0 {cost / NR / n0:.1f}")
    check("control: plug-in at n0 = 4 is biased", abs(zp) > 10, f"E {pl.mean():.6f} vs {REF:.6f}, z {zp:.1f}, bias {pl.mean() - REF:+.2e}")


def signed_delta(n, R, kind, seed):
    rng = np.random.default_rng(seed)
    C = {p: np.broadcast_to(C0, (R, 2, 2)).copy() for p in "FAB"}
    tape = {p: [C[p]] for p in "FAB"}
    for j in range(J):
        Z = rng.standard_normal((R, 2 * n, 2))
        for p, Zp in (("F", Z), ("A", Z[:, :n]), ("B", Z[:, n:])):
            C[p] = fwd_step(C[p], Zp, kind)
            tape[p].append(C[p])
    P = {p: g_term(C[p]) for p in "FAB"}
    for j in range(J - 1, -1, -1):
        Z = rng.standard_normal((R, 2 * n, 2))
        for p, Zp in (("F", Z), ("A", Z[:, :n]), ("B", Z[:, n:])):
            P[p] = bwd_step(tape[p][j], P[p], Zp, kind)
    return Fnl(C["F"], P["F"]) - (Fnl(C["A"], P["A"]) + Fnl(C["B"], P["B"])) / 2


def bias_by_mode(kind="rough"):
    print("--- plug-in bias of the fine estimator, F^(2n) - F*, by mode, Fnl (n=4,16,64) ---", flush=True)
    REF = pop_F(kind, Fnl)
    for mode in ("split", "reuse"):
        for n in (4, 16, 64):
            d = sim(n, 400_000 // (n // 4), mode, kind, 5, fun=Fnl)
            m, se = d["FF"].mean(), d["FF"].std() / math.sqrt(len(d["FF"]))
            print(f"   {mode:6s} n={n}: E F^(2n) - F* = {m - REF:+.3e} +- {se:.1e}; times 2n: {(m - REF) * 2 * n:+.3f}")


# ------------------------------------------------------------------ Part 2
def part2(res):
    print("\n=== Part 2: (34)-(39) ===", flush=True)
    kind = "rough"
    rng = np.random.default_rng(34)
    Cs_pop, Ps_pop, REF = pop_chain(kind)
    # domain: points visited by n = 4 forward tapes (numerical sup domain)
    Cs4, Ps4 = single_path(4, 3000, kind, 1)
    dom = np.concatenate([c for c in Cs4[1:]], 0)
    pick = dom[rng.choice(len(dom), 120, replace=False)]
    pick = np.concatenate([pick, np.array(Cs_pop[1:])], 0)
    print(f"   domain: {len(dom)} points visited by n=4 tapes (120 sampled) + population path; "
          f"C entries range: C00 [{dom[:, 0, 0].min():.2f},{dom[:, 0, 0].max():.2f}], C11 [{dom[:, 1, 1].min():.2f},{dom[:, 1, 1].max():.2f}], C01 [{dom[:, 0, 1].min():.2f},{dom[:, 0, 1].max():.2f}]")
    pdirs = sym_sphere(300, rng)
    # (34)/(35)
    B2 = max(B_r(C, kind, pdirs, 2) for C in pick)
    B4 = max(B_r(C, kind, pdirs, 4) for C in pick)
    A0, A1, A2 = adj_constants(pick[:60], kind, rng)
    print(f"   adjoint constants (sup over domain): A0 {A0:.4f}, A1 {A1:.4f}, A2 {A2:.4f}; action moments B_2 {B2:.4f}, B_4 {B4:.4f} (trivial analytic bound 1+a2 = {1 + AL2:.2f})")
    check("A0 <= B_2 <= B_4 (Jensen ordering of the sups)", A0 <= B2 + 1e-9 and B2 <= B4 + 1e-9, f"{A0:.4f} <= {B2:.4f} <= {B4:.4f}")
    gs = [Dfun_g(C, rng) for C in pick[:60]]
    g0, Lg, Hg = max(x[0] for x in gs), max(x[1] for x in gs), max(x[2] for x in gs)
    print(f"   terminal g = DN^*[Q0]: g0 {g0:.4f}, L_g {Lg:.4f}, H_g {Hg:.4f} (sup over 60 domain points)")
    s2 = q4 = 0.0
    for C in pick[:40]:
        a, b = noise_constants(C, kind, pdirs[:80])
        s2, q4 = max(s2, a), max(q4, b)
    s = math.sqrt(s2)
    # u: pairs
    u2 = 0.0
    w2f = 0.0
    u_by_delta = {}
    for dl in (1e-3, 1e-2, 0.05, 0.2, 0.5):
        best = bestf = 0.0
        for C in pick[:40]:
            e = uncoords(sym_sphere(1, rng)[0])
            Dm = C + dl * e
            a, bf = pair_consts(C, Dm, kind)
            best, bestf = max(best, a / dl), max(bestf, bf / dl)
        u_by_delta[dl] = (best, bestf)
        u2, w2f = max(u2, best), max(w2f, bestf)
    print(f"   noise constants: s {s:.4f}, Q4 {q4:.4f} (Q4/s^4 {q4 / s ** 4:.2f}); u^2 by delta (sup E|dXi p|^2/delta): "
          + ", ".join(f"{k}: {v[0]:.3f}" for k, v in u_by_delta.items()) + f" -> u^2 {u2:.3f}")
    print(f"   forward w^2 by delta (sup E|dxi|^2/delta): " + ", ".join(f"{k}: {v[1]:.4f}" for k, v in u_by_delta.items()) + f" -> w^2 {w2f:.4f}")
    u = math.sqrt(u2)
    fc = [fwd_constants(C, kind, rng) for C in pick[:30]]
    Lf, Hf = max(x[0] for x in fc), max(x[1] for x in fc)
    sg2, M4 = max(x[2] for x in fc), max(x[3] for x in fc)
    print(f"   forward constants: L {Lf:.4f}, H {Hf:.4f}, sigma^2 {sg2:.4f}, M4 {M4:.4f}, w^2 {w2f:.4f}")
    n0 = 4
    K4 = (3 * sg2 ** 2 + max(M4 - 3 * sg2 ** 2, 0) / n0) ** 0.25
    # (4): d_{j+1}^2 = (L d_j + H/2 a_j^2 n0^-1/4)^2 + w^2/2 sqrt(d_j^2 n0^-1/2 + b_j^2/2)
    a_, b_, d_ = [0.0], [0.0], [0.0]
    for j in range(J):
        d_.append(math.sqrt((Lf * d_[j] + Hf / 2 * a_[j] ** 2 * n0 ** -0.25) ** 2 + w2f / 2 * math.sqrt(d_[j] ** 2 * n0 ** -0.5 + b_[j] ** 2 / 2)))
        b_.append(math.sqrt(Lf ** 2 * b_[j] ** 2 + sg2))
        a_.append(Lf * a_[j] + K4)
    print(f"   forward recursions: a {np.round(a_, 4).tolist()}, b {np.round(b_, 4).tolist()}, d {np.round(d_, 4).tolist()}")
    # measured forward moments
    ns = [4, 16, 64, 256]
    errC = {}
    for n in ns:
        Cn, Pn = single_path(n, 20000, kind, 100 + n)
        errC[n] = [(((Cn[j] - Cs_pop[j]) ** 2).sum((-1, -2)) ** 2).mean() ** 0.25 for j in range(J + 1)]
    for j in range(1, J + 1):
        check(f"(3) forward L^4 error stage {j}: sqrt(n) ||C_j^n - C_j*||_L4 <= a_j", all(errC[n][j] * math.sqrt(n) <= a_[j] for n in ns),
              f"measured {[round(errC[n][j] * math.sqrt(n), 3) for n in ns]} vs a_j {a_[j]:.3f}")
    # adjoint recursions (35)-(39)
    Pn_star = [np.linalg.norm(P) for P in Ps_pop]
    rho = lambda j, B: g0 * B ** (J - j)
    p_star_bound = [g0 * A0 ** (J - j) for j in range(J + 1)]
    for j in range(J + 1):
        check(f"(35) population adjoint norm stage {j}: ||P_j*|| <= g0 A0^(L-j)", Pn_star[j] <= p_star_bound[j] + 1e-12, f"{Pn_star[j]:.4f} <= {p_star_bound[j]:.4f} ({p_star_bound[j] / Pn_star[j]:.2f}x)")
    K4h = (3 * s ** 4 + max(q4 - 3 * s ** 4, 0) / n0) ** 0.25
    t_ = [0.0] * (J + 1)
    t_[J] = Lg * a_[J]
    for j in range(J - 1, -1, -1):
        t_[j] = A0 * t_[j + 1] + A1 * p_star_bound[j + 1] * a_[j] + K4h * rho(j + 1, B4)
    # measured adjoint L4 errors vs population
    meas37 = {}
    for n in (4, 16, 64):
        Cn, Pn = single_path(n, 20000, kind, 300 + n)
        meas37[n] = [(((Pn[j] - Ps_pop[j]) ** 2).sum((-1, -2)) ** 2).mean() ** 0.25 * math.sqrt(n) for j in range(J + 1)]
    for j in range(J + 1):
        check(f"(37) stage {j}: sqrt(n)||P_j^n - P_j*||_L4 <= t_j", all(meas37[n][j] <= t_[j] for n in meas37),
              f"measured {[round(meas37[n][j], 4) for n in meas37]} vs t_j {t_[j]:.4f} ({t_[j] / max(meas37[4][j], 1e-300):.1f}x at n=4)")
    kstar = 1 + 1 / math.sqrt(2)
    e_ = [0.0] * (J + 1)
    eL = Lg * d_[J] + Hg / 2 * a_[J] ** 2 * n0 ** -0.25
    e_[J] = eL
    for j in range(J - 1, -1, -1):
        Ej = A0 * e_[j + 1] + A1 * rho(j + 1, B2) * d_[j] + n0 ** -0.25 * (A2 / 2 * rho(j + 1, B2) * a_[j] ** 2 + A1 * a_[j] * t_[j + 1])
        e_[j] = math.sqrt(Ej ** 2 + n0 ** -0.5 * s2 * kstar ** 2 * t_[j + 1] ** 2 + u2 * rho(j + 1, B2) ** 2 * kstar * b_[j])
    # measured level moments from split sim with keep_all
    print("   measured level second moments n^1.5 E||P_j^2n - avg||^2 (split coupling, rough) vs e_j^2 from (38):")
    for n in (4, 16, 64, 256):
        d = sim(n, int(min(100_000, 1.5e6 / n)), "split", kind, 400 + n, keep_all=True)
        ms = [d[f"dP{j}"].mean() * n ** 1.5 for j in range(J + 1)]
        print(f"      n={n}: measured {[f'{m:.3e}' for m in ms]}; (38) e_j^2 {[f'{x ** 2:.3e}' for x in e_]}; looseness {[f'{x ** 2 / max(m, 1e-300):.0f}x' for x, m in zip(e_, ms)]}")
        check(f"(39) n={n}: n^1.5 E||P_j^2n - avg||^2 <= e_j^2 at all stages j = 0..{J}", all(ms[j] <= e_[j] ** 2 for j in range(J + 1)), "see row above")
    # drift decomposition identity
    A_ = lambda Cm: np.array([[np.cos(Cm[0, 0]) + 2, Cm[0, 1]], [Cm[1, 0] ** 2, np.tanh(Cm[1, 1])]])
    rngd = np.random.default_rng(3)
    mx = 0
    for _ in range(100):
        Cf, Ca, Cb = rngd.standard_normal((3, 2, 2))
        Pa, Pb, Pf = rngd.standard_normal((3, 2))
        Cbar, Pbar, DP = (Ca + Cb) / 2, (Pa + Pb) / 2, (Pa - Pb) / 2
        lhs = A_(Cf) @ Pf - 0.5 * (A_(Ca) @ Pa + A_(Cb) @ Pb)
        rhs = A_(Cf) @ (Pf - Pbar) + (A_(Cf) - A_(Cbar)) @ Pbar + (A_(Cbar) - 0.5 * (A_(Ca) + A_(Cb))) @ Pbar - 0.5 * (A_(Ca) - A_(Cb)) @ DP
        mx = max(mx, np.abs(lhs - rhs).max())
    check("(38) four-term drift decomposition is an identity", mx < 1e-14, f"max |lhs - rhs| over 100 random draws {mx:.2e}")
    return dict(A0=A0, B2=B2, B4=B4, g0=g0, A1=A1, A2=A2, t=t_, e=e_, a=a_, b=b_, d=d_)


def part2_cond():
    print("--- (34) conditional L^r bound given the forward tape: measured vs g0 prod B_{r,t} ---", flush=True)
    kind = "rough"
    rng = np.random.default_rng(341)
    pdirs = sym_sphere(400, rng)
    Cs, Ps = single_path(4, 6, kind, 9)
    for tp in range(6):
        Ct = [c[tp:tp + 1] for c in Cs]
        gC = g_term(Ct[-1])
        g0 = np.linalg.norm(gC)
        for nb in (1, 4):
            M = 40000
            P = np.broadcast_to(gC, (M, 2, 2)).copy()
            row = {}
            Pj = [P]
            for j in range(J - 1, -1, -1):
                Cj = np.broadcast_to(Ct[j], (M, 2, 2))
                P = bwd_step(Cj, P, rng.standard_normal((M, nb, 2)), kind)
                Pj.insert(0, P)
            for r in (2, 4):
                meas = [((np.linalg.norm(Pj[j], axis=(1, 2)) ** r).mean()) ** (1 / r) for j in range(J + 1)]
                Br = [B_r(Ct[j][0], kind, pdirs, r) for j in range(J)]
                bound = [g0 * np.prod(Br[j:]) for j in range(J + 1)]
                ok = all(m <= b * (1 + 1e-9) + 3e-3 * b for m, b in zip(meas, bound))
                row[r] = (ok, [b / m for m, b in zip(meas, bound)])
            if nb == 1 and tp < 3 or nb == 4 and tp == 0:
                print(f"   tape {tp}, backward n={nb}: bound/measured L2 {np.round(row[2][1], 2).tolist()}, L4 {np.round(row[4][1], 2).tolist()}")
            check(f"(34) tape {tp} backward n={nb}: measured L^r norms <= g0 prod B_r,t (r = 2, 4)", row[2][0] and row[4][0], f"min ratio bound/measured {min(min(row[2][1]), min(row[4][1])):.3f}")


# ------------------------------------------------------------------ Part 3: (40), (41)
def part3():
    print("\n=== Part 3: (40), (41) RMSNorm adjoint ===", flush=True)
    rng = np.random.default_rng(40)
    M, eps = 6, 1e-2

    def Nmap(C):
        q = np.diag(C) + eps
        return C / np.sqrt(q[:, None] * q[None, :])

    mx = mxc = 0
    for _ in range(50):
        X = rng.standard_normal((M, M + 2))
        C = X @ X.T / (M + 2)
        E = rng.standard_normal((M, M))
        E = E + E.T
        Q = rng.standard_normal((M, M))
        Q = Q + Q.T
        h = 1e-6
        DN = (Nmap(C + h * E) - Nmap(C - h * E)) / (2 * h)
        lhs = (DN * Q).sum()
        rhs = (E * DN_adj(C, Q, eps)).sum()
        rhs_c = (E * DN_adj(C, Q, eps, diag_term=False)).sum()
        mx = max(mx, abs(lhs - rhs) / abs(lhs))
        mxc = max(mxc, abs(lhs - rhs_c) / abs(lhs))
    check("(40) <DN[E], Q> = <E, DN^*[Q]> (FD, 50 random SPD C, M=6, eps=1e-2)", mx < 1e-6, f"max rel err {mx:.2e}")
    check("control: dropping the diag term fails", mxc > 1e-2, f"max rel err {mxc:.2e}")
    # bound
    worst = 0
    for trial in range(4000):
        k = rng.integers(1, M + 3)
        X = rng.standard_normal((M, k)) * rng.choice([0.01, 0.1, 1, 10], M)[:, None]
        C = X @ X.T
        Q = rng.standard_normal((M, M))
        Q = Q + Q.T
        Q /= np.linalg.norm(Q)
        worst = max(worst, np.linalg.norm(DN_adj(C, Q, eps)) * eps / (1 + math.sqrt(M)))
    check("(40) ||P_L||_F <= (1+sqrt M) q0/eps on 4000 random C, Q", worst <= 1, f"max ratio {worst:.4f}")
    # adversarial: hill-climb over (C, Q)
    from scipy import optimize

    def neg(z):
        X = z[: M * M].reshape(M, M)
        C = X @ X.T
        Q = z[M * M:].reshape(M, M)
        Q = Q + Q.T
        Q /= np.linalg.norm(Q) + 1e-300
        return -np.linalg.norm(DN_adj(C, Q, eps)) * eps / (1 + math.sqrt(M))

    adv = 0
    for s in range(6):
        z0 = rng.standard_normal(2 * M * M) * rng.choice([0.01, 0.3, 1])
        res = optimize.minimize(neg, z0, method="L-BFGS-B", options=dict(maxiter=300))
        adv = max(adv, -res.fun)
    check("(40) adversarial L-BFGS over (C,Q): ratio <= 1", adv <= 1, f"sup ratio found {adv:.4f} (bound is loose by {1 / adv:.1f}x)")
    # (41): exact operator norm of DN^* (Frobenius, all matrices Q, symmetric subspace) vs bound
    def opnorm_DNadj(C):
        idx = [(i, j) for i in range(M) for j in range(i, M)]
        cols = []
        for (i, j) in idx:
            Q = np.zeros((M, M))
            Q[i, j] = Q[j, i] = 1.0 if i == j else 1 / math.sqrt(2)
            cols.append(DN_adj(C, Q, eps).ravel())
        return np.linalg.svd(np.array(cols).T, compute_uv=False)[0]

    def bound41(C):
        q = np.diag(C) + eps
        N = C / np.sqrt(q[:, None] * q[None, :])
        return 1 / q.min() + (np.linalg.norm(N, axis=1) / q).max()

    w41 = 0
    for trial in range(300):
        k = rng.integers(1, M + 3)
        X = rng.standard_normal((M, k)) * rng.choice([0.01, 0.1, 1, 10], M)[:, None]
        C = X @ X.T
        w41 = max(w41, opnorm_DNadj(C) / bound41(C))
    check("(41) ||DN(C)||_op <= 1/min q_i + max_i ||N_i,:||/q_i on 300 random C", w41 <= 1, f"max ratio {w41:.4f}")
    # adversarial search on C (adaptive)
    def neg41(z):
        X = z.reshape(M, M)
        C = X @ X.T
        return -opnorm_DNadj(C) / bound41(C)

    adv41 = 0
    for s in range(5):
        res = optimize.minimize(neg41, rng.standard_normal(M * M) * rng.choice([0.01, 0.3, 1]), method="Nelder-Mead", options=dict(maxiter=600))
        adv41 = max(adv41, -res.fun)
    check("(41) adversarial search: ratio <= 1", adv41 <= 1, f"sup ratio found {adv41:.4f}")
    # M=6, C = 0 (q_i = eps): exact
    C = np.zeros((M, M))
    print(f"   C = 0: op norm of DN^* {opnorm_DNadj(C):.3f}, (41) bound {bound41(C):.3f}, (40)-based (1+sqrt M)/eps {(1 + math.sqrt(M)) / eps:.1f}, 1/eps {1 / eps:.1f}")


# ------------------------------------------------------------------ Part 4: (32), (33)
def gdn_L(alpha, beta, k, qv):
    """L_ts = beta_s k_s^T D_{s+1} ... D_t q_t, D_s = alpha_s (I - beta_s k_s k_s^T)."""
    Tn, dk = k.shape
    L = np.zeros((Tn, Tn))
    for t in range(Tn):
        y = qv[t].copy()
        for s in range(t, -1, -1):
            L[t, s] = beta[s] * k[s] @ y
            y = alpha[s] * (y - beta[s] * k[s] * (k[s] @ y))
    return L


def part4():
    print("\n=== Part 4: (32) energy bound and (33) fourth moment ===", flush=True)
    rng = np.random.default_rng(32)
    worst = 0
    for trial in range(3000):
        Tn, dk = rng.integers(2, 20), rng.integers(1, 6)
        k = rng.standard_normal((Tn, dk))
        k *= (rng.uniform(0, 1, (Tn, 1)) ** rng.choice([0.2, 1, 3])) / np.linalg.norm(k, axis=1, keepdims=True)
        qv = rng.standard_normal((Tn, dk))
        qv *= (rng.uniform(0, 1, (Tn, 1)) ** rng.choice([0.2, 1, 3])) / np.linalg.norm(qv, axis=1, keepdims=True)
        alpha = rng.uniform(0, 1, Tn) ** rng.choice([0.1, 1, 3])
        beta = rng.uniform(0, 1, Tn) ** rng.choice([0.1, 1, 3])
        L = gdn_L(alpha, beta, k, qv)
        worst = max(worst, ((L ** 2).sum(1) / (qv ** 2).sum(1)).max())
    check("(32) sum_s L_ts^2 <= ||q_t||^2 on 3000 random scans", worst <= 1 + 1e-12, f"max ratio {worst:.6f}")
    # adversarial: optimise over parameters
    from scipy import optimize
    Tn, dk = 8, 3

    def neg(z):
        k = z[: Tn * dk].reshape(Tn, dk)
        k = k / np.maximum(1, np.linalg.norm(k, axis=1, keepdims=True))
        qv = z[Tn * dk: 2 * Tn * dk].reshape(Tn, dk)
        qv = qv / np.maximum(1, np.linalg.norm(qv, axis=1, keepdims=True))
        al = 1 / (1 + np.exp(-z[2 * Tn * dk: 2 * Tn * dk + Tn]))
        be = 1 / (1 + np.exp(-z[2 * Tn * dk + Tn:]))
        L = gdn_L(al, be, k, qv)
        return -((L ** 2).sum(1) / (qv ** 2).sum(1)).max()

    adv = 0
    for s in range(8):
        res = optimize.minimize(neg, rng.standard_normal(2 * Tn * dk + 2 * Tn) * 2, method="Nelder-Mead", options=dict(maxiter=6000, xatol=1e-9, fatol=1e-12))
        adv = max(adv, -res.fun)
    check("(32) adversarial search (Nelder-Mead, T=8, dk=3): ratio <= 1", adv <= 1 + 1e-12, f"sup ratio found {adv:.6f} (bound attained near 1 only at alpha = beta = 1, |k| = 1)")
    # exact equality case
    k = np.eye(3)
    L = gdn_L(np.ones(3), np.ones(3), k, k[[0, 1, 2]])
    print(f"   equality case (orthonormal k, alpha = beta = 1): sum_s L_ts^2 = {(L ** 2).sum(1).tolist()} vs |q_t|^2 = 1")

    # (33)
    print("--- (33): E_v ||h||_F^4 <= formula; formula == E (tr h)^4 ? ---")
    dv = 8
    from common import R_of
    for T_, label in ((6, "T=6"), (12, "T=12")):
        i = np.arange(T_)
        Cc = 0.5 * np.eye(T_) + 0.5 * np.exp(-np.abs(i[:, None] - i[None, :]) / 3)
        Rv = R_of(Cc, 1e-6)
        k = rng.standard_normal((T_, 3))
        k /= np.maximum(1, np.linalg.norm(k, axis=1, keepdims=True)) * 1.0
        qv = rng.standard_normal((T_, 3))
        qv /= np.maximum(1, np.linalg.norm(qv, axis=1, keepdims=True))
        alpha = rng.uniform(0.6, 1, T_)
        beta = rng.uniform(0.3, 1, T_)
        L = gdn_L(alpha, beta, k, qv)
        KO = L @ Rv @ L.T
        ev = np.linalg.eigvalsh(KO)
        t1, t2, t3, t4 = [(ev ** m).sum() for m in (1, 2, 3, 4)]
        form = t1 ** 4 + 12 / dv * t1 ** 2 * t2 + 12 / dv ** 2 * t2 ** 2 + 32 / dv ** 2 * t1 * t3 + 48 / dv ** 3 * t4
        Lc = np.linalg.cholesky(Rv)
        Nn = 3_000_000
        acc = np.zeros(3)
        done = 0
        f4, tr4, fro_tr = [], [], []
        while done < Nn:
            B = 200_000
            V = Lc @ rng.standard_normal((B, T_, dv))
            O = L @ V
            h = O @ O.swapaxes(-1, -2) / dv
            fr = np.linalg.norm(h, axis=(-2, -1))
            tr = np.trace(h, axis1=-2, axis2=-1)
            f4.append(fr ** 4)
            tr4.append(tr ** 4)
            done += B
        f4, tr4 = np.concatenate(f4), np.concatenate(tr4)
        se = tr4.std() / math.sqrt(len(tr4))
        print(f"   {label}: E||h||_F^4 = {f4.mean():.5f} +- {f4.std() / math.sqrt(len(f4)):.1e}; E (tr h)^4 = {tr4.mean():.5f} +- {se:.1e}; formula (33) = {form:.5f}; (K_O)_tt <= ||R||_op: {np.diag(KO).max():.4f} <= {np.linalg.eigvalsh(Rv)[-1]:.4f}")
        check(f"(33) {label}: E||h||_F^4 <= formula", f4.mean() <= form, f"{f4.mean():.5f} <= {form:.5f} (ratio formula/E||h||_F^4 = {form / f4.mean():.3f})")
        check(f"(33) {label}: formula equals E (tr h)^4 (z-score)", abs(tr4.mean() - form) < 4 * se, f"MC {tr4.mean():.5f} +- {se:.1e} vs {form:.5f}, z {(tr4.mean() - form) / se:.2f}")
        check(f"(33) {label}: (K_O)_tt <= ||R||_op", np.diag(KO).max() <= np.linalg.eigvalsh(Rv)[-1] + 1e-12, "")


if __name__ == "__main__":
    quad_selftest()
    res = main_slopes()
    unbiased()
    bias_by_mode()
    part2_cond()
    cons = part2(res)
    part3()
    part4()
    print("\n=== counts ===")
    summary()
    print(f"[total {time.time() - T0:.0f}s]")
