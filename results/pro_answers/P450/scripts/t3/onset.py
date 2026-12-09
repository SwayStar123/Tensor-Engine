import numpy as np
from scipy.integrate import solve_ivp
def onset(x0, A, lvl=0.5):
    A = np.array(A, float)
    f = lambda t, x: np.prod(np.maximum(x,0)[None,:]**A, axis=1)
    ev = lambda t, x: np.max(x) - lvl
    ev.terminal = True
    # integrate in log-time chunks
    sol = solve_ivp(f, [0, 1e12], x0, events=ev, rtol=1e-9, atol=1e-30, method='LSODA')
    return sol.t_events[0][0]
A = [[0,2],[2,0]]
for n in [1e2, 1e3, 1e4]:
    T1 = onset([1/n, 1/n**2], A); T2 = onset([1/n**2, 1/n**2], A); T3 = onset([1/n, 1/n], A)
    print(f'n={n:.0e}: d=(1,2): T={T1:.3e} T/n={T1/n:.3f} | d=(2,2): T/n^2={T2/n**2:.3f} | d=(1,1): T/n={T3/n:.3f}')
