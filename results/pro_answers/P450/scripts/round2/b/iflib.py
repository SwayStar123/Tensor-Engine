"""Sequential plug-in CLT (Lemma Z) on the iid-row representation (Lemma R).

A program is a list of moment integrands m_k(w, th) -> per-row array, using only th[:k].
Population values, Jacobian J (pathwise central differences on a common large sample)
and influence functions IF_k = m_k - th_k + sum_{l<k} J_kl IF_l.
"""
import numpy as np


def population(moments, w):
    th = np.zeros(len(moments))
    for k, m in enumerate(moments):
        th[k] = m(w, th).mean()
    return th


def influence(moments, w, th, h=1e-4, frozen=()):
    K = len(moments)
    J = np.zeros((K, K))
    for k, m in enumerate(moments):
        for l in range(k):
            tp, tm = th.copy(), th.copy()
            tp[l] += h
            tm[l] -= h
            J[k, l] = (m(w, tp).mean() - m(w, tm).mean()) / (2 * h)
    IF = np.zeros((K, w.shape[0]))
    for k, m in enumerate(moments):
        IF[k] = m(w, th) - th[k] + sum(J[k, l] * IF[l] for l in range(k) if l not in frozen)
    return J, IF
