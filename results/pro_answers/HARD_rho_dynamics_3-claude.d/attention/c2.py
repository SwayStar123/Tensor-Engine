"""C(ii): the time-1 logits under the shipped Q/K step, against the heuristic limit formula
   dA_l = -etaQ R E[psi(nu^T M kappa) nu kappa^T] R^T - etaK R E[psi(theta^T M nu) theta nu^T] R^T,
   psi(x) = x/(|x| + e0),  M = sqrt(n) (dLoss/dA)/c  (S x S, random, Theta(1)),  nu ~ N(0, rho_l), kappa ~ N(0, sK^2 rho_l),
   theta ~ N(0, sQ^2 rho_l),  R = <v^1, v^0> rho_l^-1  (block 1: R = I).
(1) per seed: formula with the network's realized M, rho_l, R against the measured A^1 - A^0;
(2) law: M drawn from its predicted Gaussian law (block 1), predicted rms centred logit against the measured one."""
import sys, time, numpy as np, torch
from math import sqrt
from sim3 import run, embed
t0 = time.time()
S, rc, q0 = 4, .3, 1.0
chi = (1., -.5, 2., 1.)
par = dict(sV=1.1, sO=.9, etaV=.4, etaO=.5)
sQ = sK = 1.0; eta = .5
rng = np.random.default_rng(0)
Ns = 400_000
Z = rng.standard_normal((3, Ns // 2, S)); Z = np.concatenate([Z, -Z], 1)
def predict(M, rho, e0, R=None):
    Lc = np.linalg.cholesky(rho + 1e-12 * np.eye(S))
    nu, ka, th = Z[0] @ Lc.T, sK * Z[1] @ Lc.T, sQ * Z[2] @ Lc.T
    x = np.einsum('ni,ij,nj->n', nu, M, ka); pq = x / (np.abs(x) + e0)
    x = np.einsum('ni,ij,nj->n', th, M, nu); pk = x / (np.abs(x) + e0)
    D = -eta * (nu * pq[:, None]).T @ ka / Ns - eta * (th * pk[:, None]).T @ nu / Ns
    return D if R is None else R @ D @ R.T
cen = lambda A: A - A.mean(1, keepdims=True)
rmsc = lambda A: sqrt((cen(A) ** 2).mean())
part = sys.argv[1]
if part == '1':
    for L, n, seeds in ((2, 4096, range(1, 5)), (4, 2048, range(1, 5))):
        c = 1.5 / 4 if L == 2 else 1.5 / L
        for e0, lab in ((1.0, "shipped exponent, e0 = 1"), (0.0, "exact sign")):
            for sd in seeds:
                o = run(n, ['a'] * L, c, embed(n, S, rc, q0, sd), chi, par, sd, qk=dict(sQ=sQ, sK=sK),
                        modes=[dict(etaQ=eta, etaK=eta, eps=e0 * c * n ** -1.5)], keep=True)[0]
                msg = []
                for l in (0, L - 1):
                    v0, v1 = o['vs0'][l].double().numpy(), o['vs1'][l].double().numpy()
                    rho = v0 @ v0.T / n; R = (v1 @ v0.T / n) @ np.linalg.inv(rho)
                    M = o['e0'][l].double().numpy() * sqrt(n) / c
                    pred = predict(M, rho, e0, R); meas = (o['logits1'][l] - o['logits0'][l]).double().numpy()
                    msg.append(f"block {l+1}: rms meas {sqrt((meas**2).mean()):.4f} pred {sqrt((pred**2).mean()):.4f} corr {np.corrcoef(meas.ravel(), pred.ravel())[0,1]:.3f} "
                               f"rms err {sqrt(((meas-pred)**2).mean()):.4f} (null |A^0| {o['logits0'][l].pow(2).mean().sqrt().item():.4f})")
                print(f"L={L} n={n} {lab} seed {sd}: " + "; ".join(msg), flush=True)
if part == '2':
    L, c = 2, 1.5 / 4
    g2 = (par['sV'] * par['sO']) ** 2
    rho = rc + (1 - rc) * np.eye(S); rb = rho.mean()
    q2 = q0 + c * c * g2 * rb; T2 = q0 * rb * (1 + c * c * g2 / q0); q3 = q2 + c * c * g2 * T2 / q2
    ch = np.array(chi); pib3 = ch.mean() ** 2 / q3; pib2 = pib3 * (1 + c * c * g2 / q2)
    Pi2 = np.outer(ch, ch) / q3 + pib2 - pib3                      # Gram of Delta_{2,i} (R = 1), ATTN.md (B3)
    C = np.eye(S) - 1 / S
    covk = C @ rho @ C                                             # keys, centred over the row
    Lq, Lk = np.linalg.cholesky(g2 * Pi2 + 1e-14 * np.eye(S)), np.linalg.cholesky(covk + 1e-10 * np.eye(S))
    Ms = [Lq @ rng.standard_normal((S, S)) @ Lk.T / S for _ in range(300)]
    print(f"predicted law of M (block 1): rms entry {sqrt(np.mean([m**2 for m in Ms])):.4f}")
    for e0, lab in ((1.0, "shipped exponent, e0 = 1"), (0.0, "exact sign")):
        pr = np.array([rmsc(predict(m, rho, e0)) for m in Ms])
        print(f"{lab}: predicted centred-logit rms: mean {pr.mean():.4f}, sd over M {pr.std():.4f}, quantiles 10/50/90% {np.round(np.quantile(pr,[.1,.5,.9]),4).tolist()}")
        for n, ns in ((256, 48), (1024, 48), (4096, 16)):
            me, mm = [], []
            for sd in range(1, ns + 1):
                o = run(n, ['a'] * L, c, embed(n, S, rc, q0, sd), chi, par, sd, qk=dict(sQ=sQ, sK=sK), modes=[dict(etaQ=eta, etaK=eta, eps=e0 * c * n ** -1.5)])[0]
                me.append(rmsc(o['logits1'][0].double().numpy())); mm.append((o['e0'][0].double().numpy() * sqrt(n) / c) ** 2)
            print(f"   measured n={n}, {ns} seeds: centred-logit rms mean {np.mean(me):.4f} (se {np.std(me, ddof=1)/sqrt(ns):.4f}), sd {np.std(me, ddof=1):.4f}; rms entry of M {sqrt(np.mean(mm)):.4f}  t={time.time()-t0:.0f}s", flush=True)
