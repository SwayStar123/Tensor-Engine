# Check of Thm D2's identity S(tau) = E_T B(T), T ~ Exp(mean tau), for F(a) = a S(a^2) of T3 Prop 1.3:
# S(tau) = E[phi'(U) phi'(U + sqrt(tau) phi'(U) W)],  B(t) = E[phi'(U) phi'(U + sqrt(2t) phi'(U) C)], C = cos(Theta).
# Also checks B's Taylor coefficients b_j = c_j / j! against T3's c_0, c_1, c_2 (tanh: 0.4644, -0.2402, 0.3197).
import numpy as np
from math import factorial
from scipy.special import erf

xh, wh = np.polynomial.hermite_e.hermegauss(120); wh = wh/np.sqrt(2*np.pi)
th = (np.arange(400) + 0.5)*np.pi/400            # midpoint rule in Theta: E f(cos Theta)
lg, wl = np.polynomial.laguerre.laggauss(80)      # E_T g(T) = sum wl g(tau lg)

phis = {"tanh": lambda x: 1/np.cosh(x)**2,
        "silu": lambda x: 1/(1+np.exp(-x)) + x*np.exp(-x)/(1+np.exp(-x))**2,
        "gelu": lambda x: 0.5*(1+erf(x/np.sqrt(2))) + x*np.exp(-x*x/2)/np.sqrt(2*np.pi)}

for name, d in phis.items():
    U = xh[:, None]
    S = lambda tau: np.sum(wh[:, None]*wh[None, :]*d(U)*d(U + np.sqrt(tau)*d(U)*xh[None, :]))
    B = lambda t: np.sum(wh[:, None]*d(U)*d(U + np.sqrt(2*t)*d(U)*np.cos(th)[None, :]))/len(th)
    for tau in [0.3, 1.0, 2.5]:
        lap = sum(w*B(tau*x) for x, w in zip(lg, wl))
        print(f"{name} tau={tau}: S direct={S(tau):.10f}  E_T B(T)={lap:.10f}")
    h = 1e-2   # finite-difference Taylor coefficients of B at 0 (polynomial fit), times j! = c_j
    ts = np.linspace(0, 0.08, 9); co = np.polyfit(ts, [B(t) for t in ts], 6)[::-1]
    print(f"{name} c_0..c_2 from B: " + ", ".join(f"{co[j]*factorial(j):.4f}" for j in range(3)))
