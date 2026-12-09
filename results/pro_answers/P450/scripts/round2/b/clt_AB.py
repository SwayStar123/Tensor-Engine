"""Theorem 1 check on Models A, B (tanh, one SGD step): IF-formula covariance of (sqrt(n) f0, sqrt(n)(f1 - f1lim))
versus executed networks; plus the 'naive' covariance that drops the fluctuations of the transpose / Z-dot scalars."""
import sys
import numpy as np
from iflib import population, influence
from models import moments_A, moments_B, exec_A, exec_B
from quad import limit_A, limit_B
import functools
print = functools.partial(print, flush=True)

eta, y = 0.7, 1.0
rng = np.random.default_rng(1)
w = rng.standard_normal((4_000_000, 5))
which = sys.argv[1]
ms = moments_A(eta, y) if which == 'A' else moments_B(eta, y)
ex = exec_A if which == 'A' else exec_B
names = ['q', 'f0', 'A', 'D', 'B', 'C(ua)', 'C(aa)', 'E3', 'C(uu1)', 'f1'] if which == 'A' else \
        ['q1', 'f0', 'A', 'D', 'B', 'C', 'X2', 'Dr', 'E3', 'f1']
th = population(ms, w)
fq = limit_A(eta, y) if which == 'A' else limit_B(eta, y)
print('f1 limit: sample %.5f quadrature %.6f' % (th[-1], fq))
J, IF = influence(ms, w, th)
print(which, 'limits', dict(zip(names, np.round(th, 4))))
S = np.cov(IF[[1, -1]])
print('theory Var(sqrt n f0)=%.4f Var(sqrt n (f1-f1lim))=%.4f Cov=%.4f' % (S[0, 0], S[1, 1], S[0, 1]))
# naive: drop fluctuations of the conditioning scalars (transpose / projection / Z-dot coefficients)
cond = (2, 4, 7) if which == 'A' else (2, 4, 7, 8)
_, IFn = influence(ms, w, th, frozen=cond)
print('naive (A, B, E3%s frozen) Var f1: %.4f' % ('' if which == 'A' else ', Dr', IFn[-1].var()))
for n, reps in [(250, 8000), (1000, 4000)]:
    E = np.array([ex(n, eta, y, rng) for _ in range(reps)])
    Z = np.sqrt(n) * (E - np.array([0.0, fq]))
    C = np.cov(Z.T)
    print('n=%5d reps=%d  mean sqrt n(f1-lim)=%+.4f (se %.4f)  Var f0=%.4f Var f1=%.4f Cov=%.4f' % (
        n, reps, Z[:, 1].mean(), Z[:, 1].std() / np.sqrt(reps), C[0, 0], C[1, 1], C[0, 1]))
