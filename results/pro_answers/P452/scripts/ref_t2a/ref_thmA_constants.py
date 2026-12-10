"""Referee check 2 (seed 4521): Thm A's explicit constants, ODE and unit Euler, on random sum systems with random
x(0) in [a,b] n^-d and random coefficients in [c-, c+] (constant per pair for the ODE; redrawn every step for Euler).
Checks  c n^sigma* <= T  (lower; only when the n >= n0 conditions of the proof hold)  and  T <= explicit upper bound."""
import ctypes, math, os, random, subprocess, sys
from fractions import Fraction as Fr

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from reflib import sigma_exact, dual_exact, onset_times

CSRC = r"""
#include <math.h>
/* Euler x <- x + sum_p c_p(k) n^-e_p prod x^A ; c_p(k) = clo + (chi-clo)*U, U from an LCG. Returns first step with max x >= eps0. */
long long run(int N, int P, const double *A, const int *row, const double *ne, const double *x0, double eps0,
              double clo, double chi, unsigned long long seed, long long maxk, double *xmax_at_T) {
    double x[16], inc[16];
    for (int i = 0; i < N; i++) x[i] = x0[i];
    unsigned long long s = seed;
    for (long long k = 1; k <= maxk; k++) {
        for (int i = 0; i < N; i++) inc[i] = 0.0;
        for (int p = 0; p < P; p++) {
            double z = 0.0;
            for (int j = 0; j < N; j++) if (A[p*N+j] != 0.0) z += A[p*N+j] * log(x[j]);
            s = s * 6364136223846793005ULL + 1442695040888963407ULL;
            double U = (double)(s >> 11) / 9007199254740992.0;
            inc[row[p]] += (clo + (chi - clo) * U) * ne[p] * exp(z);
        }
        double mx = 0.0;
        for (int i = 0; i < N; i++) { x[i] += inc[i]; if (x[i] > mx) mx = x[i]; }
        if (mx >= eps0) { *xmax_at_T = mx; return k; }
    }
    return -1;
}
"""
so = os.path.join("/tmp", "ref_t2a_euler.so")
with open("/tmp/ref_t2a_euler.c", "w") as f:
    f.write(CSRC)
subprocess.check_call(["gcc", "-O2", "-shared", "-fPIC", "-o", so, "/tmp/ref_t2a_euler.c", "-lm"])
lib = ctypes.CDLL(so)
lib.run.restype = ctypes.c_longlong

rng = random.Random(4521)
eps0, a, b, clo, chi = 0.5, 0.25, 2.0, 0.5, 2.0
stats = dict(ode=0, ode_lo_ok=0, ode_hi_ok=0, eul=0, eul_lo_ok=0, eul_hi_ok=0, overshoot_ok=0, skipped_n0=0)
worst = dict(ode_lo=math.inf, ode_hi=0, eul_lo=math.inf, eul_hi=0)
for it in range(400):
    N = rng.choice([1, 2, 3])
    d = [rng.randint(1, 3) for _ in range(N)]
    terms = []
    for i in range(N):
        for _ in range(rng.choice([1, 2])):
            terms.append((i, [rng.choice([0, 0, 1, 2]) for _ in range(N)], rng.choice([0, 0, 1]), 1.0))
    sig, delta = sigma_exact(d, terms)
    if sig > 2:
        continue
    sd, y = dual_exact(d, terms)
    assert sd == sig
    Ms = [[Fr(A[j]) - (1 if j == i else 0) for j in range(N)] for (i, A, e, c) in terms]
    w = [sum(y[p] * Ms[p][j] for p in range(len(terms))) for j in range(N)]
    yrow = [sum(y[p] for p in range(len(terms)) if terms[p][0] == i) for i in range(N)]
    Wp = float(sum(max(wj, 0) for wj in w))
    ysd = float(sum(yrow[i] * d[i] for i in range(N)))
    Mmax = max(sum(1 for t in terms if t[0] == i) for i in range(N))
    Amax = max(sum(A) for (_, A, _, _) in terms)
    clow = min(b, eps0 / 4) / (chi * Mmax * max(2 * b, 1) ** Amax)
    for n in (1e3, 1e5):
        ok_n0 = all(b * n ** -d[i] < eps0 / 4 for i in range(N)) and all(2 * b * n ** -float(dj) < eps0 for dj in delta if dj > 0)
        if not ok_n0:
            stats["skipped_n0"] += 1
            continue
        x0s = [rng.uniform(a, b) for _ in range(N)]
        cs = [rng.uniform(clo, chi) for _ in terms]
        tt = [(i, A, e, c) for (i, A, e, _), c in zip(terms, cs)]
        T = min(onset_times(d, tt, n, eps0=eps0, x0scale=x0s))
        lo = clow * n ** float(sig)
        hi = (ysd * math.log(n) + math.log(eps0 / a)) * n ** float(sig) / (clo * a ** Wp)
        stats["ode"] += 1
        stats["ode_lo_ok"] += T >= lo
        stats["ode_hi_ok"] += T <= hi
        worst["ode_lo"] = min(worst["ode_lo"], T / lo)
        worst["ode_hi"] = max(worst["ode_hi"], T / hi)
        if n == 1e3:
            Aarr = np.array([[float(v) for v in A] for (_, A, _, _) in terms], dtype=np.float64)
            rows = np.array([t[0] for t in terms], dtype=np.int32)
            ne = np.array([n ** -float(t[2]) for t in terms])
            x0 = np.array([x0s[j] * n ** -d[j] for j in range(N)])
            xm = ctypes.c_double(0)
            P = ctypes.c_void_p
            K = lib.run(N, len(terms), Aarr.ctypes.data_as(P), rows.ctypes.data_as(P), ne.ctypes.data_as(P),
                        x0.ctypes.data_as(P), ctypes.c_double(eps0), ctypes.c_double(clo), ctypes.c_double(chi),
                        ctypes.c_ulonglong(it + 1), ctypes.c_longlong(50_000_000), ctypes.byref(xm))
            if K < 0:
                continue
            hiE = 1 + (ysd * math.log(n) + math.log(eps0 / a)) / math.log1p(clo * a ** Wp * n ** -float(sig))
            stats["eul"] += 1
            stats["eul_lo_ok"] += K >= lo
            stats["eul_hi_ok"] += K <= hiE
            stats["overshoot_ok"] += xm.value <= eps0 + Mmax * chi
            worst["eul_lo"] = min(worst["eul_lo"], K / lo)
            worst["eul_hi"] = max(worst["eul_hi"], K / hiE)
print(stats)
print({k: round(v, 4) for k, v in worst.items()}, "(lo: min T/lower >= 1 required; hi: max T/upper <= 1 required)")
