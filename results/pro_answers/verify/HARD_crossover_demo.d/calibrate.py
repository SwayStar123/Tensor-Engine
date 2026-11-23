"""Null calibration of the referee's detector, and T1.2-T1.4 on a declared token law (numpy, seeded).

Token model: ids Zipf(1) over V, embeddings Gaussian (n coordinates), targets from q(.|v) (a sparse bigram with
share theta, else the unigram), cotangent rows d_i = W_i (u - onehot(target)) for a Gaussian readout W (m rows).
Law (T1.2): 1/P_eff = mean_i sum_v c_v D_iv^2 / (P sum_v D_iv^2). Detector (fans.py / trained.py): the sign step's
in-batch action, sum_i u_i C u_i = sum_i sum_j u_ij^2 C_jj (1 + (2/pi)(n-1)/P_eff), C = X^T X of the sample.
Null: log(detector / law) over seeds. Controls that must fail: P_eff = P, the collision count 1/(1/P + pi_2)
(independent cotangents, T1.3) and the ratio of expectations with the signal (T1.4's form, pair counts).
"""
import math

import numpy as np

V, P, M = 4096, 8192, 384


def draw(seed, n, theta):
    rng = np.random.default_rng(seed)
    p = 1 / np.arange(1, V + 1)
    p /= p.sum()
    successor = rng.permutation(V)
    ids = rng.choice(V, size=P, p=p)
    targets = np.where(rng.random(P) < theta, successor[ids], rng.choice(V, size=P, p=p))
    embed = rng.standard_normal((V, n))
    readout = rng.standard_normal((M, V))
    D = readout.mean(1, keepdims=True) - readout[:, targets]          # M x P cotangents, uniform softmax
    X = embed[ids]
    counts = np.bincount(ids, minlength=V).astype(float)
    token_sum = np.zeros((M, V))
    np.add.at(token_sum.T, ids, D.T)                                   # D_iv
    energy = token_sum ** 2
    law = 1 / float((energy @ counts / energy.sum(1)).mean() / P)
    G = D @ X
    U = np.sign(G)
    C = X.T @ X
    quad = np.einsum("ij,jk,ik->", U, C, U)
    level = M * np.trace(C)
    detector = (2 / math.pi) * (n - 1) / (quad / level - 1)
    pair = np.zeros((V, V))
    np.add.at(pair, (ids, targets), 1.0)
    pair2 = (pair ** 2).sum(1)                                         # E D_iv^2 up to the centring
    roe = P * pair2.sum() / (counts @ pair2)
    collision = 1 / (1 / P + float(p @ p))
    return law, detector, roe, collision


for theta in (0.0, 0.5):
    for n in (64, 256):
        rows = np.array([draw(seed, n, theta) for seed in range(6)])
        law, detector, roe, collision = rows.T
        ratio = np.log(detector / law)
        z = ratio.mean() / (ratio.std(ddof=1) / math.sqrt(len(ratio)))
        print(f"theta {theta} n {n}: law {law.mean():.1f} detector {detector.mean():.1f} "
              f"log ratio {ratio.mean():+.3f} +- {ratio.std(ddof=1) / math.sqrt(6):.3f} (z {z:+.1f}) | controls, log(control/detector): "
              f"P {math.log(P / detector.mean()):+.2f}  collision {np.log(collision / detector).mean():+.2f}"
              f"  roe {np.log(roe / detector).mean():+.3f} +- {np.log(roe / detector).std(ddof=1) / math.sqrt(6):.3f}")
