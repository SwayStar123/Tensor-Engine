# Item 2: the exact formula of h^K (kcalc.h_K) against two independent oracles at small generic sizes.
#  (O) nested automatic differentiation: L^k_delta as the delta-weighted channel trace of torch.func.hessian in the
#      key vectors, applied twice (no formula of kcalc.md is used: scores are computed from q, k and the rotations);
#  (R) the three-family formula (kcalc.md, section 2) evaluated by brute force, with explicit Hessian matrices and
#      the softmax derivative tensors D_1..D_4 of the partition formula (themselves checked against autograd).
# Also: closed-form g and Hess against autograd, and L^k_delta F(X; C) against the first-order key terms of the
# problem statement (kcross + ksame), re-implemented here literally, and against check_price.py at r = 8, D = 64.
import itertools
import math
import pathlib
import sys

import torch
from torch.func import hessian, jacfwd, jacrev

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import kcalc  # noqa: E402

torch.set_num_threads(1)
dd = torch.float64


def rel(a, b):
    return ((a - b).abs().max() / b.abs().max()).item()


def instance(r, D, H, seed, qscale=1.0):
    g = torch.Generator().manual_seed(seed)
    T = 2 * r
    B = torch.randn(T, T + 2, generator=g, dtype=dd)
    C = B @ B.T
    d = C.diagonal().sqrt()
    C = C / d[:, None] / d[None, :]
    delta = torch.randn(T, T, generator=g, dtype=dd)
    delta = (delta + delta.T) / 2
    delta.fill_diagonal_(0)
    Lc = torch.linalg.cholesky(C)
    k = Lc @ torch.randn(T, D, generator=g, dtype=dd)
    q = Lc @ torch.randn(H, T, D, generator=g, dtype=dd) * qscale
    return q, k, C, delta


def F_of_k(q, R, mask, M):
    """k -> F(X; M) (T, T), written directly from the definition."""
    D = q.shape[-1]
    qt = math.sqrt(D) * torch.einsum('uij,huj->hui', R, q / q.norm(dim=-1, keepdim=True))

    def f(k):
        kt = math.sqrt(D) * torch.einsum('aij,aj->ai', R, k / torch.sqrt((k * k).sum(-1, keepdim=True)))
        w = torch.exp(torch.einsum('hui,ai->hua', qt, kt) / math.sqrt(D)) * mask
        A = w / w.sum(-1, keepdim=True)
        return (A @ M @ A.transpose(-1, -2)).mean(0)
    return f


def L_op(f, delta):
    """f: k (T, D) -> scalar. Returns k -> L^k_delta f = (1/2) sum_{a,b} delta_ab sum_i d^2 f / dk_ai dk_bi."""
    def Lf(k):
        return 0.5 * torch.einsum('aibi,ab->', hessian(f)(k), delta)       # hessian: (T, D, T, D)
    return Lf


def oracle(q, k, C, delta, r):
    """((L^k)^2 F(C), L^k F(delta), L^k F(C)) entry by entry, by nested autograd Hessians."""
    T, D = k.shape
    R, mask = kcalc.rot_mats(r, D), kcalc.causal_mask(r)
    fC, fd = F_of_k(q, R, mask, C), F_of_k(q, R, mask, delta)
    out = torch.zeros(3, T, T, dtype=dd)
    for u in range(T):
        for v in range(T):
            L1C = L_op(lambda x: fC(x)[u, v], delta)
            out[0, u, v] = L_op(L1C, delta)(k)
            out[1, u, v] = L_op(lambda x: fd(x)[u, v], delta)(k)
            out[2, u, v] = L1C(k)
    return out[0], out[1], out[2]


# ---------------------------------------------------------------- brute-force family formula (R)
def set_partitions(items):
    if not items:
        yield []
        return
    first, rest = items[0], items[1:]
    for part in set_partitions(rest):
        yield [[first]] + part
        for i in range(len(part)):
            yield part[:i] + [[first] + part[i]] + part[i + 1:]


def D_tensor(p, n):
    """d^n p / ds_{a_1} .. ds_{a_n}, shape (T,)*n + (T,), from the partition formula (kcalc.md, Lemma 1)."""
    T = p.numel()
    if n == 0:
        return p.clone()
    out = torch.zeros((T,) * n + (T,), dtype=dd)
    x = torch.eye(T, dtype=dd) - p[None, :]                 # x[a] = e_a - p
    for part in set_partitions(list(range(n))):
        m = len(part)
        coef = (-1) ** (m - 1) * math.factorial(m - 1)
        for reps in itertools.product(range(T), repeat=m):
            idx = [0] * n
            for blk, a in zip(part, reps):
                for i in blk:
                    idx[i] = a
            w = coef * math.prod(p[a].item() for a in reps)
            out[tuple(idx)] += w * sum(x[a] for a in reps)
    return out


def check_D_tensors(seed, T=5):
    g = torch.Generator().manual_seed(seed)
    s = torch.randn(T, generator=g, dtype=dd)
    sm = lambda z: torch.softmax(z, -1)
    p = sm(s)
    errs = []
    f = sm
    for n in range(1, 5):
        f = jacfwd(f)
        auto = f(s)                                          # (T, a_1.., a_n) with the output index first
        auto = auto.permute(*range(1, n + 1), 0)
        errs.append(rel(D_tensor(p, n), auto))
    return errs


def family_formula(q, k, M, delta, r, order):
    """(L^k_delta)^order F(X; M) by the family formula, per (u, v), all 2^n copy assignments (copy 1 = row u)."""
    T, D = k.shape
    R, mask = kcalc.rot_mats(r, D), kcalc.causal_mask(r)
    out = torch.zeros(T, T, dtype=dd)
    eyeD = torch.eye(D, dtype=dd)
    off = 1 - torch.eye(T, dtype=dd)
    letters = 'abcd'
    for qh in q:
        geo = kcalc.geometry(qh, k, R, mask)
        A, g, n = geo['A'], geo['g'], geo['n']
        Pn = eyeD[None] - n[:, :, None] * n[:, None, :]
        Hs = (-geo['alpha'][:, :, None, None] * Pn[None]
              - geo['beta'][None, :, None, None] * (g[:, :, :, None] * n[None, :, None, :] + n[None, :, :, None] * g[:, :, None, :]))
        Dall = [[D_tensor(A[w], j) for j in range(5 if order == 2 else 3)] for w in range(T)]
        for u in range(T):
            for v in range(T):
                gs, Hc, Dt = (g[u], g[v]), (Hs[u], Hs[v]), (Dall[u], Dall[v])

                def psi(copies):
                    """Psi_{(i1 a1)..}: tensor over the positions, in the order of `copies`."""
                    i1 = [letters[j] for j, c in enumerate(copies) if c == 0]
                    i2 = [letters[j] for j, c in enumerate(copies) if c == 1]
                    expr = f"{''.join(i1)}s,st,{''.join(i2)}t->{letters[:len(copies)]}"
                    return torch.einsum(expr, Dt[0][len(i1)], M, Dt[1][len(i2)])
                tot = 0.0
                if order == 1:
                    for c in itertools.product((0, 1), repeat=2):
                        Gab = gs[c[0]] @ gs[c[1]].T
                        tot = tot + 0.5 * (delta * psi(c) * Gab).sum()
                else:
                    for c in itertools.product((0, 1), repeat=4):       # family (i)
                        Gab, Gcd = gs[c[0]] @ gs[c[1]].T, gs[c[2]] @ gs[c[3]].T
                        tot = tot + 0.25 * torch.einsum('ab,cd,abcd,ab,cd->', delta, delta, psi(c), Gab, Gcd)
                    for c in itertools.product((0, 1), repeat=3):       # family (ii): sum_a sum_{b,c != a}
                        Kbac = torch.einsum('bi,aij,cj->abc', gs[c[1]], Hc[c[0]], gs[c[2]])
                        tot = tot + torch.einsum('ab,ac,abc,abc->', delta, delta, psi(c), Kbac)
                    for c in itertools.product((0, 1), repeat=2):       # family (iii)
                        tr = torch.einsum('aij,bij->ab', Hc[c[0]], Hc[c[1]])
                        tot = tot + 0.5 * (delta**2 * psi(c) * tr * off).sum()
                out[u, v] += tot
    return out / len(q)


# ---------------------------------------------------------------- first-order key terms of the problem statement
def first_order_statement(q, k, C, delta, r):
    """kcross + ksame of the Price form J (problem statement), by explicit loops over a != b."""
    T, D = k.shape
    R, mask = kcalc.rot_mats(r, D), kcalc.causal_mask(r)
    out = torch.zeros(T, T, dtype=dd)
    for qh in q:
        geo = kcalc.geometry(qh, k, R, mask)
        A, g = geo['A'], geo['g']
        ACA, CA, AC = A @ C @ A.T, C @ A.T, A @ C
        for u in range(T):
            for v in range(T):
                tot = 0.0
                for a in range(T):
                    for b in range(T):
                        if a == b:
                            continue
                        m = C[a, b] - CA[a, v] - AC[u, b] + ACA[u, v]
                        tot += delta[a, b] * A[u, a] * A[v, b] * m * (g[u, a] @ g[v, b])
                        tot += 0.5 * delta[a, b] * A[u, a] * A[u, b] * (2 * ACA[u, v] - CA[a, v] - CA[b, v]) * (g[u, a] @ g[u, b])
                        tot += 0.5 * delta[a, b] * A[v, a] * A[v, b] * (2 * ACA[v, u] - CA[a, u] - CA[b, u]) * (g[v, a] @ g[v, b])
                out[u, v] += tot
    return out / len(q)


def check_closed_forms(seed, r=3, D=6):
    """g_ua and Hess_ua of kcalc.geometry against autograd of the score."""
    q, k, _, _ = instance(r, D, 1, seed)
    R, mask = kcalc.rot_mats(r, D), kcalc.causal_mask(r)
    geo = kcalc.geometry(q[0], k, R, mask)
    qt = math.sqrt(D) * torch.einsum('uij,uj->ui', R, q[0] / q[0].norm(dim=-1, keepdim=True))
    eg = eh = 0.0
    n, eye = geo['n'], torch.eye(D, dtype=dd)
    for u in range(2 * r):
        for a in range(2 * r):
            s = lambda x: (qt[u] @ (R[a] @ (x / x.norm()))) * math.sqrt(D) / math.sqrt(D)
            Hf = -geo['alpha'][u, a] * (eye - torch.outer(n[a], n[a])) - geo['beta'][a] * (
                torch.outer(geo['g'][u, a], n[a]) + torch.outer(n[a], geo['g'][u, a]))
            eg = max(eg, (jacrev(s)(k[a]) - geo['g'][u, a]).abs().max().item())
            eh = max(eh, (hessian(s)(k[a]) - Hf).abs().max().item())
    return eg, eh


def check_price_crosscheck(nsamp=3):
    """kcalc.LkF at r = 8, D = 64, 4 heads against kcross + ksame of the verified check_price.price."""
    sys.argv = sys.argv[:1]
    sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2] / 'kappa_limit_direct_referee.d' / 'limit_direct'))
    import check_price as cp
    Q = cp.price(nsamp, torch.Generator().manual_seed(77), batch=nsamp)
    gen = torch.Generator().manual_seed(77)
    Lc = torch.linalg.cholesky(cp.C)
    zk = torch.randn(nsamp, cp.T, cp.D, generator=gen, dtype=dd)
    zq = torch.randn(nsamp, cp.H, cp.T, cp.D, generator=gen, dtype=dd)
    q, k = Lc @ zq, Lc @ zk
    return max(rel(kcalc.LkF(q[i], k[i], cp.C, cp.delta, cp.r), Q[i, 3] + Q[i, 4]) for i in range(nsamp))


if __name__ == "__main__":
    print("partition formula D_1..D_4 vs nested jacfwd of softmax (rel err):", check_D_tensors(1), check_D_tensors(2))
    print("closed-form g, Hess vs autograd (abs err):", check_closed_forms(3), check_closed_forms(4, r=2, D=4))
    worst = dict(h_O=0.0, h_R=0.0, L2=0.0, L1d=0.0, L1C=0.0, stmt=0.0, blk=0.0, R_O=0.0, ent=0.0)
    for (r, D, H, seed, qs) in [(3, 4, 2, 11, 1.0), (3, 4, 2, 12, 1.0), (3, 6, 2, 13, 1.0), (3, 6, 2, 14, 3.0),
                                (4, 4, 2, 15, 1.0), (4, 4, 2, 16, 1.0), (2, 6, 3, 17, 1.0), (3, 6, 1, 18, 0.2)]:
        q, k, C, delta = instance(r, D, H, seed, qs)
        o2, o1d, o1C = oracle(q, k, C, delta, r)
        f2, f1d = kcalc.h_K(q, k, C, delta, r, parts=True)
        f1C = kcalc.LkF(q, k, C, delta, r)
        hO, hF = o2 + 2 * o1d, f2 + 2 * f1d
        full = kcalc.h_K(q, k, C, delta, r, blocks=[torch.arange(2 * r)])
        big = hO.abs() > 1e-6 * hO.abs().max()
        errs = dict(h_O=rel(hF, hO), L2=rel(f2, o2), L1d=rel(f1d, o1d), L1C=rel(f1C, o1C),
                    stmt=rel(first_order_statement(q, k, C, delta, r), o1C), blk=rel(full, hF),
                    ent=((hF - hO).abs()[big] / hO.abs()[big]).max().item())
        if r <= 3:
            R2 = family_formula(q, k, C, delta, r, 2) + 2 * family_formula(q, k, delta, delta, r, 1)
            errs.update(h_R=rel(hF, R2), R_O=rel(R2, hO))
        for key, val in errs.items():
            worst[key] = max(worst[key], val)
        print(f"r={r} D={D} H={H} seed={seed} qscale={qs}: max|h^K|={hO.abs().max().item():.4e} "
              f"entrywise max abs diff formula-oracle={(hF - hO).abs().max().item():.3e}  "
              + "  ".join(f"{a}={b:.2e}" for a, b in errs.items()))
    q, k, C, delta = instance(3, 64, 4, 19)
    R2 = family_formula(q, k, C, delta, 3, 2) + 2 * family_formula(q, k, delta, delta, 3, 1)
    print(f"r=3 D=64 H=4 seed=19: h_K vs brute-force family formula (explicit 64x64 Hessians): rel err {rel(kcalc.h_K(q, k, C, delta, 3), R2):.2e}; "
          f"closed-form g, Hess vs autograd at D=64 (abs err): {check_closed_forms(20, r=2, D=64)}")
    print("worst relative errors:", {a: f"{b:.2e}" for a, b in worst.items()})
    print("  h_O: h_K formula vs nested-autograd oracle; h_R: h_K vs brute-force family formula; R_O: family formula vs oracle")
    print("  L2: (L^k)^2 F(C); L1d: L^k F(delta); L1C: L^k F(C) (kcalc.LkF) vs oracle;")
    print("  ent: largest per-entry relative error of h_K vs the oracle over the entries with |h^K_uv| > 1e-6 max |h^K|")
    print("  stmt: first-order key terms of the problem statement vs oracle L^k F(C); blk: one block of all positions vs row blocks")
    print("check_price.py kcross + ksame vs kcalc.LkF at r=8, D=64, H=4 (rel err):", f"{check_price_crosscheck():.2e}")
