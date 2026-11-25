"""Harness self-test only (not a bound): Z2 = 10 rho A e A^T, head-averaged."""
import zsampler as zs


def Z2(q, k, C, e, r, w=None):
    A = (w or zs.weights(q, k)).A
    return 10 * r * (A @ e @ A.transpose(-1, -2)).mean(1)
