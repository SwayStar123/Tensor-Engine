"""Referee check of G item 1. Own integrator (arc-length reparametrisation, DOP853 in u = log x), exact closed forms
via conservation laws, exact-rational LP certificates, and quadrature for the limit constants."""
import numpy as np
from fractions import Fraction as F
from scipy.integrate import solve_ivp, quad
from scipy.optimize import linprog
from scipy.special import gamma

def onset(A, d, n, eps0=0.5):
    A = np.asarray(A, float); M = A - np.eye(len(d))
    u0 = -np.asarray(d, float) * np.log(n)
    def rhs(tau, z):  # z = (u, log t-ish not needed) ; we carry t directly
        u = z[:-1]; v = np.exp(M @ u)  # du/dt
        m = v.max()
        return np.concatenate([v / m, [1.0 / m]])
    ev = lambda tau, z: z[:-1].max() - np.log(eps0); ev.terminal = True
    sol = solve_ivp(rhs, [0, 1e4], np.concatenate([u0, [0.0]]), method='DOP853', events=ev, rtol=1e-11, atol=1e-12,
                    max_step=0.05)
    return sol.y_events[0][0][-1]

def lp(A, d):
    A = np.asarray(A, float); N = len(d)
    c = np.zeros(N + 1); c[-1] = -1
    r = linprog(c, A_ub=np.hstack([-(A - np.eye(N)), np.ones((N, 1))]), b_ub=np.zeros(N),
                bounds=[(0, x) for x in d] + [(None, None)], method='highs')
    return -r.fun, r.x[:N]

def certify(A, d, delta, y):
    """exact check: primal (A-I)delta >= sigma 1, 0<=delta<=d; dual value sum d_i [((A^T-I)y)_i]_+ == sigma."""
    N = len(d); AmI = [[F(A[i][j]) - (i == j) for j in range(N)] for i in range(N)]
    s_pr = min(sum(AmI[i][j] * delta[j] for j in range(N)) for i in range(N))
    assert all(0 <= delta[i] <= d[i] for i in range(N)) and sum(y) == 1 and min(y) >= 0
    w = [sum(AmI[i][j] * y[i] for i in range(N)) for j in range(N)]
    s_du = sum(F(d[j]) * max(w[j], 0) for j in range(N))
    return s_pr, s_du

print("exact LP certificates (primal value, dual value):")
print(" (a)", certify([[0, 3], [1, 2]], [1, 10], [F(1), F(10)], [F(0), F(1)]))
print(" (b)", certify([[0, 0, 2], [1, 0, 2], [0, 1, 0]], [1, 10, 10], [F(1), F(10), F(19, 3)], [F(0), F(1, 3), F(2, 3)]))
print(" (c)", certify([[0, 2], [1, 1]], [1, 10], [F(1), F(1)], [F(0), F(1)]))
print(" (d)", certify([[0, 3], [1, 0]], [1, 2], [F(1), F(1, 2)], [F(1, 4), F(3, 4)]))
for nm, A, d in [("a", [[0, 3], [1, 2]], [1, 10]), ("b", [[0, 0, 2], [1, 0, 2], [0, 1, 0]], [1, 10, 10]),
                 ("c", [[0, 2], [1, 1]], [1, 10]), ("d", [[0, 3], [1, 0]], [1, 2])]:
    s, dl = lp(A, d); al = np.linalg.solve(np.array(A, float) - np.eye(len(d)), np.ones(len(d)))
    print(f" LP {nm}: sigma*={s:.6f} delta={np.round(dl,4)} alpha={np.round(al,4)} min d/alpha={min(np.array(d)/al):.4f}")

# (a) closed form: x1^2 - x2^2 = c^2 conserved; T = [sqrt(x^2+c^2)/(c^2 x)]_{X}^{x0}, onset at x1 = 1/2
print("(a) exact T vs n^11:")
for n in [10, 100, 1000]:
    x10, x20 = F(1, n), F(1, n**10); c2 = x10**2 - x20**2
    X = (F(1, 4) - c2)  # X^2
    T = float(x10 / (c2 * x20)) - 0.5 / (float(c2) * np.sqrt(float(X)))
    print(f"  n={n}: T={T:.10e}, T/n^11 = {T/n**11:.12f}, own integrator T/n^11 = {onset([[0,3],[1,2]],[1,10],n)/n**11:.8f}")
# (c) closed form: x1^2 - x2^2 = c^2; T = (asinh(c/x0) - asinh(c/X))/c
print("(c) exact T/(n ln n):")
for n in [1e2, 1e3, 1e4, 1e5, 1e6]:
    c = np.sqrt(n**-2 - n**-20); X = np.sqrt(0.25 - c**2)
    T = (np.arcsinh(c / n**-10) - np.arcsinh(c / X)) / c
    print(f"  n={n:.0e}: T/(n ln n) = {T/(n*np.log(n)):.4f}, own integrator {onset([[0,2],[1,1]],[1,10],n)/(n*np.log(n)):.4f}")
# (b) limit constant U_b = int_0^inf (1 + 2/3 x^3)^{-1/2} dx ; own integrator
Ub = quad(lambda x: (1 + 2 / 3 * x**3)**-0.5, 0, np.inf, limit=200)[0]
print(f"(b) limit constant U_b = {Ub:.6f} (closed form {(1.5)**(1/3)*gamma(1/3)*gamma(1/6)/gamma(0.5)/3:.6f})")
Ts = {}
for n in [1e1, 1e2, 1e3, 1e4]:
    Ts[n] = onset([[0, 0, 2], [1, 0, 2], [0, 1, 0]], [1, 10, 10], n)
    print(f"  n={n:.0e}: T/n^(11/3) = {Ts[n]/n**(11/3):.5f}")
ns = sorted(Ts); print("  slopes", [round(np.log(Ts[ns[i+1]]/Ts[ns[i]])/np.log(10), 4) for i in range(len(ns)-1)])
# (d) U* = int_0^inf (1 + y^4/2)^{-1/2} dy
Ud = quad(lambda y: (1 + y**4 / 2)**-0.5, 0, np.inf, limit=200)[0]
print(f"(d) U* = {Ud:.6f} (closed form 2^(1/4) Gamma(1/4)^2/(4 sqrt(pi)) = {2**0.25*gamma(0.25)**2/(4*np.sqrt(np.pi)):.6f})")
Td = {}
for n in [1e2, 1e3, 1e4, 1e5, 1e6]:
    Td[n] = onset([[0, 3], [1, 0]], [1, 2], n)
    print(f"  n={n:.0e}: T/n^0.5 = {Td[n]/n**0.5:.5f}, T - U* n^0.5 = {Td[n]-Ud*n**0.5:.4f}")
ns = sorted(Td); print("  slopes", [round(np.log(Td[ns[i+1]]/Td[ns[i]])/np.log(10), 4) for i in range(len(ns)-1)])
T22 = onset([[0, 3], [1, 0]], [2, 2], 1e4); print(f"  d=(2,2), n=1e4: T/n = {T22/1e4:.5f}")
