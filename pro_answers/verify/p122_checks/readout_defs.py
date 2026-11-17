"""P122 claim (6): which curvature the +9.82 belongs to. This is p119_checks/readout.py, rerun with both definitions:
b_loss = E[fdot' H fdot] + E[r' fddot] (what Net.measure returns as b, and what p114 measured: 110 ± 13) and
b_GGN = E[fdot' H fdot] (the prompt's displayed b_h). Added: the GGN-only coefficient extrapolated from exact
simulation in (b), and the network-curvature term at frozen residuals (zero mean: the width limit is the same under
both definitions). Original docstring follows.
P119 §8: the readout-side 1/n coefficient c_ro = lim n (E_R b_exec - b(k)) / b(k) of the p114 attention W_o SGD
measurement (referee/p114/net.py), derived in closed form at the population hidden tape and checked against
(a) the shipped Net.measure (exact reduction), (b) exact finite-n simulation of E_R through the Gaussian readout,
(c) a variance-reduced rerun of p118 emp.py's paired readout residual; plus §8.1 expansions and the §8.2 example.
Usage: python readout.py [P114_WORKTREE]   (default /home/user/wt-p114ref)."""
import math
import sys
import time
import numpy as np
import torch

WT = sys.argv[1] if len(sys.argv) > 1 else "/home/user/wt-p114ref"
sys.path.insert(0, f"{WT}/referee/p114")
from net import Net  # noqa: E402
from xarch import wo_input  # noqa: E402

torch.set_default_dtype(torch.float64)
torch.set_num_threads(4)
rng = np.random.default_rng(1191)
FAILS = []
T0 = time.time()


def check(name, ok, detail):
    print(("PASS " if ok else "FAIL ") + name + ": " + detail, flush=True)
    if not ok:
        FAILS.append(name)


def zscore(x, se, ref):
    return (x - ref) / se


# ============ the reduction: given the hidden tape, b_exec is a function of z = sqrt(n) R phi and A = n R R^T only ====
# Tape: Gp = phi.phi/n (M, M), k = (o_t.o_s/n)/(s_t s_s) (held x train), r0, w = 1/(BT). Positions: train first, held last.
# T_t = V_t - f_t al_t, W_t = -2 V_t al_t + f_t (3 al_t^2 - de_t) with
#   V_t  = -w sum_s k_ts (A r_s - z_s (z_s.r_s)/n)                       (R Delta x_t / s_t; second term: grad-side norm)
#   al_t = -w/sqrt(n) sum_s k_ts (z_t - Gp_ts z_s).r_s                   (x_t.Delta x_t / (n s_t^2); jet-side norm)
#   de_t = w^2 sum_ss' k_ts k_ts' [r_s A r_s' - ((z_s'.r_s')(z_s'.r_s) + (z_s.r_s)(z_s.r_s') - (z_s.r_s)(z_s'.r_s') Gp_ss')/n]
def softmax(f):
    e = np.exp(f - f.max(-1, keepdims=True))
    return e / e.sum(-1, keepdims=True)


def b_reduced(z, A, n, tape, realized=True, proj=True, nc=True):
    """b = mean_t T_t H(f_t) T_t + r_t.W_t for samples z (N, M, K), A (N, K, K). Returns (b, ggn, nc)."""
    Gp, k, r0, w, ntr = tape["Gp"], tape["k"], tape["r0"], tape["w"], tape["ntr"]
    K = r0.shape[-1]
    f = z / math.sqrt(n)
    p = softmax(f) if realized else np.broadcast_to(1 / K, f.shape)
    r = p - (r0 < 0) if realized else np.broadcast_to(r0, f.shape)
    rs, zs, zh, rh, ph = r[:, :ntr], z[:, :ntr], z[:, ntr:], r[:, ntr:], p[:, ntr:]
    Ar = np.einsum("nkl,nsl->nsk", A, rs)
    c = np.einsum("nsk,nsk->ns", zs, rs)
    V = -w * np.einsum("ts,nsk->ntk", k, Ar - (zs * c[..., None] / n if proj else 0))
    Gth = Gp[ntr:, :ntr]
    zr_t = np.einsum("ntk,nsk->nts", zh, rs)                          # z_t . r_s
    al = -w / math.sqrt(n) * np.einsum("ts,nts->nt", k, zr_t - Gth[None] * c[:, None, :]) if proj else 0 * c[:, :len(k)]
    fh = zh / math.sqrt(n)
    Tj = V - (fh * al[..., None] if proj else 0)
    H = np.einsum("ntk,kl->ntkl", ph, np.eye(K)) - ph[..., :, None] * ph[..., None, :]
    ggn = np.einsum("ntk,ntkl,ntl->nt", Tj, H, Tj).mean(-1)
    if not nc:
        return ggn, ggn, 0 * ggn
    rAr = np.einsum("nsk,nuk->nsu", rs, Ar)
    zr = np.einsum("nsk,nuk->nsu", zs, rs)                            # zr[s, u] = z_s . r_u
    Q = rAr - (zr.transpose(0, 2, 1) * c[:, None, :] + c[:, :, None] * zr - c[:, :, None] * c[:, None, :] * Gp[None, :ntr, :ntr]) / n
    de = w ** 2 * np.einsum("ts,tu,nsu->nt", k, k, Q)
    W = -2 * V * al[..., None] + fh * (3 * al ** 2 - de)[..., None]
    ncv = np.einsum("ntk,ntk->nt", rh, W).mean(-1)
    return ggn + ncv, ggn, ncv


# ============ closed forms of the 1/n coefficients (Wick, z rows iid N(0, Gp), A = I + O(n^-1/2)) =====================
def closed_forms(tape, drop=()):
    """drop: wrong-variant controls ('H2', 'Y1')."""
    Gp, k, r0, w, ntr = tape["Gp"], tape["k"], tape["r0"], tape["w"], tape["ntr"]
    K = r0.shape[-1]
    rho = np.diag(Gp)
    Gth, Gtt = Gp[ntr:, :ntr], Gp[:ntr, :ntr]
    rh0, rt0 = r0[ntr:], r0[:ntr]
    v0 = -w * k @ rt0                                                  # T_inf (held t, K)
    nv = (v0 ** 2).sum(-1)
    b0 = (nv / K).mean()
    rho_h = rho[ntr:]
    # (iii) realised r and H, (8.2) with N = k I: v1'H0v1 + v0'H2 v0 (2 v0'H0 v2 and 2 v0'H1 v1 vanish)
    t1 = w ** 2 * (K - 1) / K ** 3 * np.einsum("ti,tj,ij->t", k, k, Gtt)
    t4 = 0 if "H2" in drop else -rho_h * nv / K ** 2
    iii = (t1 + t4).mean()
    # (iv) network curvature r.W at order 1/n
    Ea1 = -w * (K - 1) / K * np.einsum("ts,ts,s->t", k, Gth, 1 - rho[:ntr])
    X1 = Ea1 * (rh0 * v0).sum(-1)
    X2 = -w / K * np.einsum("ts,ts,st->t", k, rho_h[:, None] - Gth ** 2, rt0 @ v0.T)
    cov = Gth[:, None, :] - Gth[:, :, None] * Gtt[None]                 # [t, s, u] = Gp_tu - Gp_ts Gp_su
    X3 = w ** 2 / K * np.einsum("ts,tu,tsu,st->t", k, k, cov, rt0 @ rh0.T)
    Y1 = 0 if "Y1" in drop else -2 * w / K * np.einsum("tu,tu->t", k, Gth) * (v0 * rh0).sum(-1)
    Y2 = nv * rho_h * (K - 1) / K
    ncc = (-2 * (X1 + X2 + X3) - (Y1 + Y2)).mean()
    # (i) R Wishart: E[A H0 A] = (1 + 1/n) H0 + tr(H0) I / n, v0 perp 1  ->  K b0
    wis = K * b0
    # (ii) final-norm projection (grad side + jet side): E T_t = v0 - w sum_s k_ts pi_ts r0_s / n
    pi = rho_h[:, None] + rho[None, :ntr] - Gth ** 2
    prj = 2 / K * np.einsum("tk,ts,sk->t", v0, k * pi, w * rt0).mean()
    return dict(b0=b0, iii=iii / b0, nc=ncc / b0, wishart=wis / b0, proj=prj / b0)


# ============ (a) the reduction reproduces the shipped Net.measure exactly =============================================
def hidden(net):
    with torch.no_grad():
        return wo_input(net, "attn", net.P, net.X)


def tape_of(net, s, hid):
    B, T, n = net.B, net.T, net.n
    phi, o, sL = hid
    M = (B + 1) * T
    ph, oo, ss = phi[s].reshape(M, n).numpy(), o[s].reshape(M, n).numpy(), sL[s].reshape(M).numpy()
    Go = oo @ oo.T / n
    kfull = Go / np.outer(ss, ss)
    return dict(Gp=ph @ ph.T / n, k=kfull[B * T:, :B * T], r0=net.r0.reshape(M, net.K).numpy(), w=1 / (B * T),
                ntr=B * T), ph


net = Net(["attn"], 64, 3, seed=5)
m = net.measure("0.o", "sgd")
err = 0.0
hid = hidden(net)
for s in range(3):
    tp, ph = tape_of(net, s, hid)
    R = net.R[s].numpy()
    z = (math.sqrt(64) * ph @ R.T)[None]
    A = (64 * R @ R.T)[None]
    b, g, c = b_reduced(z, A, 64, tp)
    err = max(err, abs(b[0] - m["b"][s].item()) / abs(m["b"][s].item()), abs(c[0] - m["nc"][s].item()) / abs(m["nc"][s].item()))
check("(a) reduction to (z, A) = Net.measure b and nc at n = 64, 3 seeds", err < 1e-9, f"max rel err {err:.1e}")
tp, ph = tape_of(net, 0, hid)
R = net.R[0].numpy()
b_np, _, _ = b_reduced((8 * ph @ R.T)[None], (64 * R @ R.T)[None], 64, tp, proj=False)
b_full = m["b"][0].item()
check("(a) control: dropping the final-norm projection breaks the identity", abs(b_np[0] / b_full - 1) > 1e-4,
      f"rel err {abs(b_np[0] / b_full - 1):.1e}")

# cross-Gram: Cov(z_i,k, J_a,(al,be),k) = n^-3/2 ((phi_i - Gp_ai phi_a)/s_a)_al o_a,be  (J = df_a,k/dW_o[al, be])
n, M = 64, 15
with torch.no_grad():
    phi, o, sL = wo_input(net, "attn", net.P, net.X)
P0, O0, S0 = phi[0].reshape(M, n).numpy(), o[0].reshape(M, n).numpy(), sL[0].reshape(M).numpy()
i, a, al, be, ND = 2, 13, 5, 7, 400_000
Rs = rng.standard_normal((ND, n)) / n                                 # one readout row; components are iid over k
Jphi_a = (np.eye(n) - np.outer(P0[a], P0[a]) / n) / S0[a]
zi = math.sqrt(n) * Rs @ P0[i]
Ja = (Rs @ Jphi_a)[:, al] * O0[a, be]
Gpa = P0 @ P0.T / n
pred = n ** -1.5 * ((P0[i] - Gpa[a, i] * P0[a]) / S0[a])[al] * O0[a, be]
emp, se = (zi * Ja).mean(), (zi * Ja).std() / math.sqrt(ND)
check("(a) cross-Gram <z_i, J_a> = n^-3/2 (J_phi_a phi_i)_al o_a,be (MC over R)", abs(emp - pred) < 4 * se,
      f"emp {emp:.4e} ± {se:.1e}, formula {pred:.4e}")
predw = n ** -1.5 * (P0[i] / S0[a])[al] * O0[a, be]
check("(a) control: cross-Gram without the norm Jacobian's projection", abs(emp - predw) > 4 * se or abs(predw - pred) < 4 * se,
      f"no-projection {predw:.4e}, |diff|/se {abs(emp - predw) / se:.1f}")

# ============ population hidden tape (exact head law, as p118 th16.py) ================================================
proto = Net(["attn"], 8, 1, seed=0)
Bq, T, K, DH, EPS, B = proto.B + 1, proto.T, proto.K, proto.dh, proto.eps, proto.B
M = Bq * T
X = proto.X.reshape(M, 6)
Q0 = X @ X.T / 6
gen = torch.Generator().manual_seed(2026)


def Z_heads(H):
    s0 = torch.sqrt(Q0.diag() + EPS)
    L = torch.linalg.cholesky(Q0 / torch.outer(s0, s0) + 1e-12 * torch.eye(M))
    xi = torch.randn(H, 3, DH, M, generator=gen)
    q, k_, v = ((xi[:, j] @ L.T).transpose(1, 2).reshape(H, Bq, T, DH) for j in range(3))
    sc = torch.einsum("hbtd,hbud->hbtu", q, k_) / DH
    sc = sc.masked_fill(~torch.ones(T, T, dtype=torch.bool).tril(), float("-inf"))
    oh = torch.einsum("hbtu,hbud->hbtd", torch.softmax(sc, -1), v).reshape(H, M, DH)
    return torch.einsum("hmc,hpc->mp", oh, oh) / DH / H


NB = 20
mus = [Z_heads(50_000).numpy() for _ in range(NB)]


def pop_tape(mu):
    G = Q0.numpy() + mu
    s = np.sqrt(np.diag(G) + EPS)
    return dict(Gp=G / np.outer(s, s), k=(mu / np.outer(s, s))[B * T:, :B * T], r0=proto.r0.reshape(M, K).numpy(),
                w=1 / (B * T), ntr=B * T)


tape = pop_tape(np.mean(mus, 0))
cf = closed_forms(tape)
jk = [closed_forms(pop_tape((np.sum(mus, 0) - mus[j]) / (NB - 1))) for j in range(NB)]
cse = {key: math.sqrt((NB - 1) * np.var([d[key] for d in jk])) for key in cf}
cf["total"] = cf["iii"] + cf["nc"] + cf["wishart"] + cf["proj"]
cse["total"] = math.sqrt((NB - 1) * np.var([d["iii"] + d["nc"] + d["wishart"] + d["proj"] for d in jk]))
print(f"population tape (1e6 heads): b(k) = {cf['b0']:.5g}  [p118 th16: 1.4161e-05]")
print("closed-form 1/n coefficients c = n (E_R b - b(k)) / b(k)  (± from head-law MC, jackknife):")
for key, lab in (("wishart", "(i)  R Wishart, frozen r0/H0"), ("proj", "(ii) final-norm projection"),
                 ("iii", "(iii) realised r(f), H(f)  [= answer's (8.2)]"), ("nc", "(iv) network curvature r.W"),
                 ("total", "c_ro total")):
    print(f"   {lab:46s} {cf[key]:8.3f} ± {cse[key]:.3f}")


def literal_82(tape, N=400_000):
    """(8.2) term by term as written: v_j = -w k (r0, H0 z, p2(z)), H1, H2 at the held z_t; MC over z ~ N(0, Gp)."""
    k, r0, w, ntr = tape["k"], tape["r0"], tape["w"], tape["ntr"]
    K = r0.shape[-1]
    z = np.einsum("ij,njk->nik", np.linalg.cholesky(tape["Gp"]), rng.standard_normal((N, len(r0), K)))
    zc = z - z.mean(-1, keepdims=True)
    p1 = zc / K
    p2 = (zc * zc - (zc * zc).mean(-1, keepdims=True)) / (2 * K)
    v0 = -w * k @ r0[:ntr]
    v1 = -w * np.einsum("ts,nsk->ntk", k, p1[:, :ntr])
    v2 = -w * np.einsum("ts,nsk->ntk", k, p2[:, :ntr])
    p0 = np.full(K, 1 / K)
    H0 = np.eye(K) / K - 1 / K ** 2
    q1, q2 = p1[:, ntr:], p2[:, ntr:]
    dg = lambda p: np.einsum("ntk,kl->ntkl", p, np.eye(K))
    o = lambda a, b: a[..., :, None] * b[..., None, :]
    H1 = dg(q1) - o(p0, q1) - o(q1, p0)
    H2 = dg(q2) - o(p0, q2) - o(q2, p0) - o(q1, q1)
    terms = np.stack([np.einsum("ntk,kl,ntl->nt", v1, H0, v1), 2 * np.einsum("tk,kl,ntl->nt", v0, H0, v2),
                      2 * np.einsum("tk,ntkl,ntl->nt", v0, H1, v1), np.einsum("tk,ntkl,tl->nt", v0, H2, v0)], 1).mean(-1)
    return terms.mean(0), terms.std(0) / math.sqrt(N)


lt, ls = literal_82(tape)
print(f"answer's (8.2) evaluated literally (MC): terms v1H0v1, 2v0H0v2, 2v0H1v1, v0H2v0 = {np.round(lt / cf['b0'], 3).tolist()}"
      f" ± {np.round(ls / cf['b0'], 3).tolist()}  -> b_ro/b0 = {lt.sum() / cf['b0']:.3f}")
zz = (lt.sum() / cf["b0"] - cf["iii"]) / (math.sqrt((ls ** 2).sum()) / cf["b0"])
check("(8.2) literal MC = closed form (iii)", abs(zz) < 4, f"z {zz:.1f}")
check("(8.2) 2 v0'H0 v2 and 2 v0'H1 v1 vanish (MC, |z| < 4)", all(abs(lt[j] / ls[j]) < 4 for j in (1, 2)),
      f"z {lt[1] / ls[1]:.1f}, {lt[2] / ls[2]:.1f}")

# ============ (b) exact finite-n E_R by simulation: z rows ~ N(0, Gp), n A = xi'xi + Wishart_K(n - M) ================
Lc = np.linalg.cholesky(tape["Gp"])
v0 = -tape["w"] * tape["k"] @ tape["r0"][:B * T]
H0 = np.eye(K) / K - 1 / K ** 2


def wishart(df, N):
    Lb = np.zeros((N, K, K))
    for j in range(K):
        Lb[:, j, j] = np.sqrt(rng.chisquare(df - j, N))
        Lb[:, j, :j] = rng.standard_normal((N, j))
    return Lb @ Lb.transpose(0, 2, 1)


def sim(n, N, chunk=50_000, **kw):
    """n (E b - b0)/b0 for each output (b, nc), antithetic z -> -z, control variate cv = mean_t v0 A H0 A v0."""
    outs = []
    for _ in range(N // chunk):
        xi = rng.standard_normal((chunk, M, K))
        z = np.einsum("ij,njk->nik", Lc, xi)
        A = (np.einsum("nik,nil->nkl", xi, xi) + wishart(n - M, chunk)) / n
        if kw.get("wish", True) is False:
            A = np.broadcast_to(np.eye(K), A.shape)
        bp, _, ncp = b_reduced(z, A, n, tape, **{q: v for q, v in kw.items() if q != "wish"})
        bm, _, ncm = b_reduced(-z, A, n, tape, **{q: v for q, v in kw.items() if q != "wish"})
        cv = np.einsum("tk,nkl,lm,nmj,tj->n", v0, A, H0, A, v0) / len(v0)
        ecv = cf["b0"] * (1 + K / n) if kw.get("wish", True) else cf["b0"]
        outs.append(np.stack([n * ((bp + bm) / 2 - cv + ecv - cf["b0"]) / cf["b0"], n * (ncp + ncm) / 2 / cf["b0"],
                              n * ((bp - ncp + bm - ncm) / 2 - cv + ecv - cf["b0"]) / cf["b0"]], 1))
    o = np.concatenate(outs)
    return o.mean(0), o.std(0) / math.sqrt(len(o))


def extrap(ns, N, idx=0, vals=None, **kw):
    """Fit c(n) = c + d/n (odd orders cancel exactly under z -> -z) by weighted least squares."""
    vals = vals or [sim(n, N, **kw) for n in ns]
    y, se = np.array([v[0][idx] for v in vals]), np.array([v[1][idx] for v in vals])
    Xd = np.stack([np.ones(len(ns)), 1 / np.array(ns, float)], 1) / se[:, None]
    cov = np.linalg.inv(Xd.T @ Xd)
    beta = cov @ Xd.T @ (y / se)
    chi2 = (((Xd @ beta) - y / se) ** 2).sum()
    return beta[0], math.sqrt(cov[0, 0]), y, se, chi2


NS = [256, 1024, 4096, 16384]
print("\n(b) exact finite-n simulation at the population tape, n (E_R b - b(k))/b(k):")
res = {}
full = [sim(n, 400_000) for n in NS]
for lab, idx, kw in (("total", 0, {}), ("nc", 1, {}), ("ggn", 2, {}), ("iii", 0, dict(wish=False, proj=False, nc=False)),
                     ("frozen", 0, dict(realized=False, nc=False))):
    c, se, y, ys, chi2 = extrap(NS, 400_000, idx, full if lab in ("total", "nc", "ggn") else None, **kw)
    res[lab] = (c, se)
    print(f"   {lab:7s} n={NS}: {np.round(y, 2).tolist()} ± {np.round(ys, 2).tolist()}  -> n=inf {c:.3f} ± {se:.3f}"
          f"  (chi2 {chi2:.1f}, 2 dof)", flush=True)
GGN_CF = cf["wishart"] + cf["proj"] + cf["iii"]
print(f"   P122 (6): c_ro under b_loss = {cf['total']:.3f} (= 3.00 - 3.14 + 23.77 - 13.81); under b_GGN = {GGN_CF:.3f} (= 3.00 - 3.14 + 23.77)")
for lab, ref in (("total", cf["total"]), ("nc", cf["nc"]), ("ggn", GGN_CF), ("iii", cf["iii"]), ("frozen", cf["wishart"] + cf["proj"])):
    c, se = res[lab]
    zz = zscore(c, se, ref)
    check(f"(b) {lab}: closed form = exact simulation extrapolated", abs(zz) < 4, f"sim {c:.3f} ± {se:.3f}, formula {ref:.3f}, z {zz:.1f}")
bad = closed_forms(tape, drop=("H2",))["iii"]
check("(b) control: (iii) without H2's -p1 p1^T term", abs(res["iii"][0] - bad) > 4 * res["iii"][1], f"wrong {bad:.3f} vs sim {res['iii'][0]:.3f}")
bad = closed_forms(tape, drop=("Y1",))["nc"]
check("(b) control: (iv) without the delta_1 (r0.z_t) pairing", abs(res["nc"][0] - bad) > 4 * res["nc"][1], f"wrong {bad:.3f} vs sim {res['nc'][0]:.3f}")
bad = cf["wishart"] - cf["proj"]                                       # projection sign flipped
check("(b) control: projection with the wrong sign", abs(res["frozen"][0] - bad) > 4 * res["frozen"][1], f"wrong {bad:.3f} vs sim {res['frozen'][0]:.3f}")
add = res["iii"][0] + res["nc"][0] + res["frozen"][0]
check("(b) components add up to the total at order 1/n (sim)", abs(add - res["total"][0]) < 4 * math.sqrt(sum(v[1] ** 2 for v in res.values())),
      f"sum {add:.3f} vs total {res['total'][0]:.3f}")
for nf in (256, 4096):
    xi = rng.standard_normal((400_000, M, K))
    zf = np.einsum("ij,njk->nik", Lc, xi)
    Af = (np.einsum("nik,nil->nkl", xi, xi) + wishart(nf - M, 400_000)) / nf
    ncf = b_reduced(zf, Af, nf, tape, realized=False)[2] * nf / cf["b0"]
    zz = ncf.mean() / (ncf.std() / math.sqrt(len(ncf)))
    check(f"P122 (6): network curvature at frozen residuals r0 has zero mean (n = {nf}): the limit b is the same under both",
          abs(zz) < 4 and abs(ncf.mean()) < 0.1 * abs(cf["nc"]), f"n E[r0' fddot]/b0 = {ncf.mean():.3f} ± {ncf.std() / math.sqrt(len(ncf)):.3f} vs realised {cf['nc']:.2f}")
P114 = (110.0, 12.6)
for lab, c_ in (("b_loss", cf["total"]), ("b_GGN", GGN_CF)):
    print(f"   p114 measured n(b_exec/b_lim - 1) = {P114[0]} ± {P114[1]} (Net.measure b = GGN + NC); kernel 102.85 + c_ro({lab}) = {102.85 + c_:.2f}")
cro_n = {n: sim(n, 400_000)[0] for n in (128, 256)}
print(f"   exact E_R at the population tape, finite n: c(128) = {cro_n[128][0]:.2f}, c(256) = {cro_n[256][0]:.2f}")
print(f"   [{time.time() - T0:.0f}s]", flush=True)

# ============ (c) variance-reduced rerun of emp.py's paired readout residual, on the shipped Net.measure ==============
print("\n(c) executed nets: readout residual n (E_R b_exec - b(k_s)) / b(mean k); R -> -R pairs + Wishart control variate")
for n, batches in ((128, 128), (256, 64), (512, 32)):
    S = 16
    raw, vr, th, vg, tg, kk = [], [], [], [], [], []
    for bi in range(batches):
        net = Net(["attn"], n, S, seed=81000 + 97 * n + bi)
        hid = hidden(net)
        mp = net.measure("0.o", "sgd")
        net.R = -net.R
        mm = net.measure("0.o", "sgd")
        bp, bm, gp, gm = (d[q].detach().numpy() for q in ("b", "ggn") for d in (mp, mm))
        Rn = net.R.numpy()
        A = n * np.einsum("skn,sln->skl", Rn, Rn)
        for s in range(S):
            tp, _ = tape_of(net, s, hid)
            vs = -tp["w"] * tp["k"] @ tp["r0"][:B * T]
            bk = (vs ** 2).sum() / K / T
            cv = np.einsum("tk,kl,lm,mj,tj->", vs, A[s], H0, A[s], vs) / T
            raw.append(bp[s] - bk)
            vr.append((bp[s] + bm[s]) / 2 - cv + bk * (1 + K / n) - bk)
            c_ = closed_forms(tp)
            th.append(bk * (c_["iii"] + c_["nc"] + c_["wishart"] + c_["proj"]) / n)
            vg.append((gp[s] + gm[s]) / 2 - cv + bk * (1 + K / n) - bk)
            tg.append(bk * (c_["iii"] + c_["wishart"] + c_["proj"]) / n)
            kk.append(tp["k"])
    bl = (((-(1 / (B * T)) * np.mean(kk, 0) @ tape["r0"][:B * T]) ** 2).sum() / K / T)
    raw, vr, th, vg, tg = (np.array(v) * n / bl for v in (raw, vr, th, vg, tg))
    print(f"   n={n} tapes={len(vr)}: emp.py estimator {raw.mean():.1f} ± {raw.std() / math.sqrt(len(raw)):.1f};"
          f"  variance-reduced {vr.mean():.2f} ± {vr.std() / math.sqrt(len(vr)):.2f};  closed form at the executed tapes"
          f" {th.mean():.2f} ± {th.std() / math.sqrt(len(th)):.2f}", flush=True)
    print(f"            GGN only (no r.W): variance-reduced {vg.mean():.2f} ± {vg.std() / math.sqrt(len(vg)):.2f};"
          f"  closed form {tg.mean():.2f} ± {tg.std() / math.sqrt(len(tg)):.2f}", flush=True)
    for lab, x, y_ in (("b = GGN + r.W", vr, th), ("GGN only", vg, tg)):
        zz = (x - y_).mean() / (x - y_).std() * math.sqrt(len(x))
        check(f"(c) n={n} {lab}: measured readout residual = closed form at the same tapes (paired, |z| < 4)", abs(zz) < 4,
              f"diff {(x - y_).mean():.2f} ± {(x - y_).std() / math.sqrt(len(x)):.2f}, z {zz:.1f}")
    if n == 128:
        zz = (vr.mean() - cro_n[128][0]) / (vr.std() / math.sqrt(len(vr)))
        check("(c) n=128: measured = exact finite-n E_R at the population tape (|z| < 4)", abs(zz) < 4, f"z {zz:.1f}")
print(f"   [{time.time() - T0:.0f}s]", flush=True)


# ============ §8.1 softmax expansion, (8.2) structure, odd psi; §8.2 example ===========================================
def sm(x):
    e = np.exp(x - x.max())
    return e / e.sum()


z = rng.standard_normal(5)
Kz = 5
zc = z - z.mean()
m2 = (zc ** 2).sum() / Kz
p0, p1, p2 = np.full(Kz, 1 / Kz), zc / Kz, (zc * zc - m2) / (2 * Kz)
Hf = lambda p: np.diag(p) - np.outer(p, p)
H1 = np.diag(p1) - np.outer(p0, p1) - np.outer(p1, p0)
H2 = np.diag(p2) - np.outer(p0, p2) - np.outer(p2, p0) - np.outer(p1, p1)
h = 1e-3
fd1 = (sm(h * z) - sm(-h * z)) / (2 * h)
fd2 = (sm(h * z) + sm(-h * z) - 2 * p0) / (2 * h * h)
fH1 = (Hf(sm(h * z)) - Hf(sm(-h * z))) / (2 * h)
fH2 = (Hf(sm(h * z)) + Hf(sm(-h * z)) - 2 * Hf(p0)) / (2 * h * h)
e = max(np.abs(fd1 - p1).max(), np.abs(fd2 - p2).max(), np.abs(fH1 - H1).max(), np.abs(fH2 - H2).max())
check("§8.1 p1, p2, H1, H2 = finite differences of softmax(tz), K = 5", e < 1e-5, f"max err {e:.1e}")
e2 = np.abs(fd2 - zc * zc / (2 * Kz)).max()
check("§8.1 control: p2 without the -m2 1 term", e2 > 1e-3, f"err {e2:.2e}")
e3 = np.abs(fH2 - (H2 + np.outer(p1, p1))).max()
check("§8.1 control: H2 without -p1 p1^T", e3 > 1e-3, f"err {e3:.2e}")

# 2-D integrals over (z_T, z_H) iid N(0,1) by an offset (non-symmetric) trapezoid rule: brute force, no expansion
hg = 0.04
g1 = np.arange(-11, 11, hg) + 0.37 * hg
ZT, ZH = np.meshgrid(g1, g1, indexing="ij")
WG = np.exp(-(ZT ** 2 + ZH ** 2) / 2) / (2 * math.pi) * hg * hg
sig = lambda x: 1 / (1 + np.exp(-x))


def toy(t, J, y=0, psi=lambda g: g):
    """binary scalar logit, one parameter, J_T = J_H = J, eta = 1: (a, b) on the held point."""
    u = -psi(J * (sig(t * ZT) - y))
    fd = J * u
    return (-(sig(t * ZH) - y) * fd * WG).sum(), (fd ** 2 * sig(t * ZH) * (1 - sig(t * ZH)) * WG).sum()


def t2coef(J, y=0, ts=(0.02, 0.04)):
    """[(b(t) + b(-t))/2 - b(0)]/t^2 at two t, Richardson to t -> 0 (next order t^4)."""
    b0 = toy(0, J, y)[1]
    cs = [((toy(t, J, y)[1] + toy(-t, J, y)[1]) / 2 - b0) / t ** 2 for t in ts]
    return b0, (4 * cs[0] - cs[1]) / 3


for lab, J, ref in (("J = z_T", ZT, 12 / 64), ("J = z_H", ZH, -12 / 64)):
    for y in (0, 1):
        b0, c2 = t2coef(J, y)
        check(f"§8.2 example {lab}, y = {y}: b0 = 3/16 and b_ro = {ref * 64:+.0f}/64 (quadrature, t -> 0)",
              abs(b0 - 3 / 16) < 1e-9 and abs(c2 - ref) < 1e-5, f"b0 {b0:.10f}, b_ro {c2:.7f} (x64 = {64 * c2:.5f})")
b0, c2 = t2coef(ZT)
check("§8.2 control: dropping the sigma' expansion (+15/64 for J = z_T)", abs(c2 - 15 / 64) > 1e-3, f"b_ro {c2:.5f}")
for lab, psi, odd in (("SGD", lambda g: g, True), ("tanh", np.tanh, True), ("damped Adam e=0.3", lambda g: g / (np.abs(g) + 0.3), True),
                      ("g + g^2/2 (not odd)", lambda g: g + g * g / 2, False)):
    t = 0.02
    co = [(toy(t, ZT, 0, psi)[j] - toy(-t, ZT, 0, psi)[j]) / (2 * t) for j in (0, 1)]
    scale = max(abs(toy(0, ZT, 0, psi)[j]) for j in (0, 1))
    small = max(abs(x) for x in co) < 1e-5 * scale
    check(f"§8.1 odd psi => no t (n^-1/2) term in a, b; psi = {lab}, J = z_T", small == odd,
          f"t-coefficients a {co[0]:.2e}, b {co[1]:.2e} (scale {scale:.2e})")
print(f"[{time.time() - T0:.0f}s]")
print(f"{len(FAILS)} FAIL" + (": " + ", ".join(FAILS) if FAILS else ""))
