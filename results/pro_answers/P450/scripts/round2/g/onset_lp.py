"""Item 1: onset exponent sigma*(A,d) by LP (primal and dual) and ODE onset times.
ODE x_i' = prod_j x_j^{A_ij} (c_i = 1), x_i(0) = n^{-d_i}, onset T = first time max x_i >= eps0 = 0.5.
Integrated in u = log x and s = log t (stiff, LSODA)."""
import numpy as np
from scipy.optimize import linprog
from scipy.integrate import solve_ivp

def sigma_primal(A, d):
    A = np.asarray(A, float); N = len(d)
    # variables (delta_1..N, sigma); maximise sigma: sigma*1 - (A-I) delta <= 0, 0 <= delta <= d
    c = np.zeros(N + 1); c[-1] = -1
    Aub = np.hstack([-(A - np.eye(N)), np.ones((N, 1))])
    res = linprog(c, A_ub=Aub, b_ub=np.zeros(N), bounds=[(0, di) for di in d] + [(None, None)], method='highs')
    return -res.fun, res.x[:N]

def sigma_dual(A, d):
    A = np.asarray(A, float); N = len(d)
    # min sum d_i mu_i : mu >= (A^T - I) y, mu >= 0, y >= 0, sum y = 1
    c = np.concatenate([np.zeros(N), d])
    Aub = np.hstack([A.T - np.eye(N), -np.eye(N)])
    res = linprog(c, A_ub=Aub, b_ub=np.zeros(N), A_eq=np.concatenate([np.ones(N), np.zeros(N)])[None],
                  b_eq=[1], bounds=[(0, None)] * (2 * N), method='highs')
    return res.fun, res.x[:N]

def onset(A, d, n, eps0=0.5, du=0.004):
    """Explicit RK4 in (s = log t, u = log x), step chosen so that no log-coordinate moves more than ~du."""
    A = np.asarray(A, float); N = len(d); M = A - np.eye(N)
    u = -np.asarray(d, float) * np.log(n)
    s = np.log(1e-12)
    f = lambda s, u: np.exp(s + M @ u)
    while True:
        k1 = f(s, u)
        h = min(du / np.max(k1), 0.02)
        k2 = f(s + h / 2, u + h / 2 * k1); k3 = f(s + h / 2, u + h / 2 * k2); k4 = f(s + h, u + h * k3)
        un = u + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
        if np.max(un) >= np.log(eps0):
            # linear interpolation of the crossing in s
            a, b = np.max(u) - np.log(eps0), np.max(un) - np.log(eps0)
            return np.exp(s + h * (-a) / (b - a))
        s, u = s + h, un

def alpha(A):
    A = np.asarray(A, float); return np.linalg.solve(A - np.eye(len(A)), np.ones(len(A)))

cases = [
    ("[[0,3],[1,0]] d=(1,2)", [[0, 3], [1, 0]], (1, 2), [1e2, 1e3, 1e4, 1e5, 1e6]),
    ("[[0,3],[1,0]] d=(2,2)", [[0, 3], [1, 0]], (2, 2), [1e2, 1e3, 1e4]),
    ("[[0,3],[1,2]] d=(1,10)", [[0, 3], [1, 2]], (1, 10), [1e1, 1e2, 1e3]),
    ("[[0,0,2],[1,0,2],[0,1,0]] d=(1,10,10)", [[0, 0, 2], [1, 0, 2], [0, 1, 0]], (1, 10, 10), [1e1, 1e2, 1e3, 1e4]),
    ("[[0,2],[1,1]] d=(1,10)", [[0, 2], [1, 1]], (1, 10), [1e2, 1e3, 1e4, 1e5, 1e6]),
]
for name, A, d, ns in cases:
    al = alpha(A); s = min(np.array(d) / al)
    sp, dp = sigma_primal(A, d); sd, y = sigma_dual(A, d)
    print(f"{name}: alpha={np.round(al,4)}, min d/alpha={s:.4f}, max d/alpha={max(np.array(d)/al):.4f}, "
          f"kappa1={min((np.array(A)-np.eye(len(d)))@np.array(d)):.4f}, sigma*(primal)={sp:.4f} delta*={np.round(dp,4)}, "
          f"sigma*(dual)={sd:.4f} y={np.round(y,4)}")
    print("   (A-I)^-1 =", np.round(np.linalg.inv(np.array(A, float) - np.eye(len(d))), 4).tolist())
    Ts = [onset(A, d, n) for n in ns]
    for n, T in zip(ns, Ts):
        print(f"   n={n:.0e}  T={T:.6g}  T/n^sigma*={T/n**sp:.5g}  T/(n^sigma* ln n)={T/(n**sp*np.log(n)):.5g}")
    print("   log-log slopes:", [round(np.log(Ts[i+1]/Ts[i])/np.log(ns[i+1]/ns[i]), 4) for i in range(len(ns)-1)])

# limit (rescaled) system for [[0,3],[1,0]], d=(1,2): y1(0)=1, y2(0)=0, blow-up time U*; T ~ n^{1/2} U*
def blowup_limit():
    f = lambda t, y: [y[1]**3, y[0]]
    ev = lambda t, y: y[0] - 1e8; ev.terminal = True
    sol = solve_ivp(f, [0, 100], [1.0, 0.0], events=ev, rtol=1e-12, atol=1e-14)
    return sol.t_events[0][0]
print("limit system [[0,3],[1,0]] from (1,0): U* =", round(blowup_limit(), 5))
