"""Part C: the block-0 attention reads' sign-law estimand, evaluated at the kernel level from the declared init law.

Per token u (distinct embeddings ~ orthogonal after the RMS norm): q^a_u (heads a = 1..H), k_u, v_u ~ N(0, I_64/3)
(one kv head per 4 query heads: GQA), QK-norm to unit rms, RoPE (base 10000), logits q.k/sqrt(64), causal softmax.
Stream cotangent rows: delta_p = g_{y_p} - mean g, g ~ N(0, I_V) (uniform softmax; later blocks ~ identity).
Every read's token/position sums are linear in g given the forward values, so each row is Gaussian given the batch and
the forward draw, and the row estimand is R = D'CD / D'D on the collision Gram (wq, wk, wv) or d'S^2 d / d'S d on the
attention-output Gram S^a = W^a W^a' (wo; W^a_pu = attention mass of p on token u). Reported: 1/P_eff = mean R / tr S.
usage: python c_kernel.py MODE B seed [M_wo]   MODE = win | iid (tokens iid from the unigram, targets from q(.|v))"""
import sys, math, time
import numpy as np
DD = '<scratch>/work/DATA/'
V, S, DH, H = 50304, 1024, 64, 4
mode, B, seed = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
MW = int(sys.argv[4]) if len(sys.argv) > 4 else 16
rng = np.random.default_rng(seed)
T = np.load(DD + 'tokens.npy', mmap_mode='r')
t0 = time.time()
if mode == 'win':
    idx = rng.choice((len(T) - 1) // S, B, replace=False)
    w = np.stack([np.asarray(T[j * S:j * S + S + 1], dtype=np.int64) for j in idx])
    X, Y = w[:, :-1], w[:, 1:]
else:   # declared law: a first-order Markov chain would add context; here positions are independent draws of (v, y)
    i = rng.integers(0, len(T) - 1, B * S)
    X, Y = np.asarray(T[np.sort(i)], dtype=np.int64)[rng.permutation(B * S)].reshape(B, S), None
    order = np.argsort(np.argsort(i))
    Y = np.asarray(T[np.sort(i) + 1], dtype=np.int64)
    X = np.asarray(T[np.sort(i)], dtype=np.int64)
    perm = rng.permutation(B * S)
    X, Y = X[perm].reshape(B, S), Y[perm].reshape(B, S)
P = B * S
ux, ix = np.unique(X, return_inverse=True)
ix = ix.reshape(B, S)
nu = len(ux)
c = np.bincount(ix.ravel(), minlength=nu).astype(np.float64)
f32, c64 = np.float32, np.complex64

def unit_rms(a):
    r = np.sqrt((a * a).mean(-1, keepdims=True))
    return a / r, r

def cplx(a):
    return (a[..., 0::2] + 1j * a[..., 1::2]).astype(c64)

def real(z):
    out = np.empty(z.shape[:-1] + (2 * z.shape[-1],), f32)
    out[..., 0::2], out[..., 1::2] = z.real, z.imag
    return out

sd = 1 / math.sqrt(3)
q = rng.standard_normal((H, nu, DH)).astype(f32) * sd
k = rng.standard_normal((nu, DH)).astype(f32) * sd
v = rng.standard_normal((nu, DH)).astype(f32) * sd
qh, qr = unit_rms(q)
kh, kr = unit_rms(k)
theta = 10000.0 ** (-np.arange(0, DH, 2) / DH)
phase = np.exp(1j * np.arange(S)[:, None] * theta[None, :]).astype(c64)
causal = np.tril(np.ones((S, S), bool))
G = rng.standard_normal((H, V, DH)).astype(f32)             # heads' back-projections of the stream cotangent
G -= G.mean(1, keepdims=True)
Gw = rng.standard_normal((V, MW)).astype(f32)                # wo's rows
Gw -= Gw.mean(0, keepdims=True)
Wh = rng.standard_normal((B, S, MW)).astype(f32)             # wo's rows under white cotangents (uniform targets)

def dwo(b):
    return np.concatenate([Gw[Y[b]], Wh[b]], 1)

def attention(b, a):
    kt = cplx(kh[ix[b]]) * phase
    qt = cplx(qh[a][ix[b]]) * phase
    lg = (qt.real @ kt.real.T + qt.imag @ kt.imag.T) / math.sqrt(DH)
    lg[~causal] = -np.inf
    lg -= lg.max(1, keepdims=True)
    A = np.exp(lg)
    A /= A.sum(1, keepdims=True)
    return A, qt, kt

Dq = np.zeros((H, nu, DH)); Dk = np.zeros((nu, DH)); Dv = np.zeros((nu, DH)); Eo = np.zeros((H, nu, 2 * MW))
part = np.zeros(S); logit_var = []
for b in range(B):
    gk = np.zeros((S, DH // 2), c64)
    dv = np.zeros((S, DH), f32)
    for a in range(H):
        A, qt, kt = attention(b, a)
        if b < 4:
            part += (A * A).sum(1) / (min(B, 4) * H)
        xi = G[a][Y[b]]
        dv += A.T @ xi
        cc = xi @ v[ix[b]].T
        e = A * (cc - (A * cc).sum(1, keepdims=True))
        gq = ((e @ kt.real) + 1j * (e @ kt.imag)) / math.sqrt(DH) * np.conj(phase)
        g = real(gq)
        qhat = qh[a][ix[b]]
        dq = (g - qhat * (qhat * g).sum(1, keepdims=True) / DH) / qr[a][ix[b]]
        np.add.at(Dq[a], ix[b], dq)
        gk += ((e.T @ qt.real) + 1j * (e.T @ qt.imag)) / math.sqrt(DH)
        np.add.at(Eo[a], ix[b], A.T @ dwo(b))
    g = real(gk * np.conj(phase))
    khat = kh[ix[b]]
    np.add.at(Dk, ix[b], (g - khat * (khat * g).sum(1, keepdims=True) / DH) / kr[ix[b]])
    np.add.at(Dv, ix[b], dv)
    if b % 32 == 0:
        print(f"pass 1 seq {b} [{time.time()-t0:.0f}s]", flush=True)

def coll(D):          # D: tokens x rows  ->  per-row ratio / P
    D2 = D * D
    return (c[:, None] * D2).sum(0) / D2.sum(0) / P

# Gaussian-row reference and the MLP readers on the same batch
Jr = rng.standard_normal((V, 64)); Jr -= Jr.mean(0, keepdims=True)
D0 = np.zeros((nu, 64)); np.add.at(D0, ix.ravel(), Jr[Y.ravel()])
a1 = rng.standard_normal((nu, 64)) * sd; b1 = rng.standard_normal((nu, 64)) * sd
sg = 1 / (1 + np.exp(-a1))
out = {"proj": coll(D0), "w1": coll(D0 * sg * (1 + a1 * (1 - sg)) * b1), "w3": coll(D0 * a1 * sg),
       "wq": np.concatenate([coll(Dq[a]) for a in range(H)]), "wk": coll(Dk), "wv": coll(Dv)}
wh = rng.standard_normal((P, 64)); Dw = np.zeros((nu, 64)); np.add.at(Dw, ix.ravel(), wh); out["white"] = coll(Dw)

# wo, pass 2
den = (Eo * Eo).sum(1)                       # H x MW : d'S^a d
num_joint = np.zeros(2 * MW); num_head = np.zeros((H, 2 * MW)); trS = np.zeros(H); trX = 0.0
for b in range(B):
    loc, li = np.unique(ix[b], return_inverse=True)
    oh = np.zeros((S, len(loc)), f32); oh[np.arange(S), li] = 1
    r = np.zeros((S, 2 * MW)); Ws = []
    for a in range(H):
        A, _, _ = attention(b, a)
        Wm = A @ oh
        Ws.append(Wm)
        trS[a] += float((Wm * Wm).sum())
        ra = (A @ Eo[a][ix[b]].astype(f32)) / np.sqrt(den[a])[None, :]
        num_head[a] += (ra * ra).sum(0)
        r += ra / H
    num_joint += (r * r).sum(0)
    trX += sum(float((Ws[a] * Ws[a2]).sum()) for a in range(H) for a2 in range(H) if a != a2) / (H * (H - 1))
s_mean = trS.mean() / P
res = {kk: (float(vv.mean()), float(vv.std(ddof=1) / math.sqrt(len(vv)))) for kk, vv in out.items()}
wo_head = num_head.mean(0) / (P * s_mean)                    # one head alone
wo_joint = num_joint / (P * s_mean)                          # the n(n-1) pair term over all heads
for nm, sl in (("", slice(0, MW)), (" white cot.", slice(MW, 2 * MW))):
    res["wo(one head)" + nm] = (float(wo_head[sl].mean()), float(wo_head[sl].std(ddof=1) / math.sqrt(MW)))
    res["wo(pair term)" + nm] = (float(wo_joint[sl].mean()), float(wo_joint[sl].std(ddof=1) / math.sqrt(MW)))
print(f"{mode} B={B} seed={seed} P={P} distinct={nu}  sum c^2/P^2={float((c*c).sum())/P**2:.5f}  [{time.time()-t0:.0f}s]")
print(f"   wo input: <s> = tr S/P = {s_mean:.5f}; cross-head copy covariance / <s> = {trX / P / s_mean:.4f}; "
      f"participation k_p p at p=10,100,1000: {part[9]*10:.2f} {part[99]*100:.2f} {part[999]*1000:.2f}")
for kk, (m, se) in res.items():
    print(f"   {kk:26s} 1/P_eff {m:.6f} +- {se:.6f}   P_eff {1/m:8.2f}   h {math.pi/(2*m)-1:7.1f}")
import json
json.dump(dict(mode=mode, B=B, seed=seed, res=res, s_mean=s_mean, copy=trX / P / s_mean), open(f"c_kernel_{mode}_B{B}_s{seed}.json", "w"))
