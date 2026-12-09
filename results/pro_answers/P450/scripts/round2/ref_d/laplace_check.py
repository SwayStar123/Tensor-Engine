# Referee check of Lemma D2.1 / Thm D2 (Borel-Laplace form), independent quadrature.
# (1) K=1, Prop 1.3 scalar: S(tau)=E[phi'(U)phi'(U+sqrt(tau)phi'(U)W)] vs tau^-1 int_0^inf e^{-u/tau} B(u) du,
#     B(u)=E[phi'(U)phi'(U+sqrt(2u)phi'(U)C)], C arcsine (Gauss-Chebyshev), u-integral by scipy quad.
# (2) K=2 (tests the K-1 integrations by parts): s(t)=E[H(Y,t(A1 V1+A2 V2))], H(y,z)=sech^2(y) tanh(0.4+y+z),
#     A=(sech^2 y, 0.5 cos y). Projection of uniform S^3 onto 2 coords is uniform on the disc, so
#     b(u)=E_Y int H(Y, sqrt(2u)|A| x) (2/pi) sqrt(1-x^2) dx ; G=(u b)'=b+u b'; S(tau)=tau^-1 int e^{-u/tau} G.
#     Also checks S(tau)=E_T b(tau T), T~Gamma(2,1).
import numpy as np
from scipy.integrate import quad
from scipy.special import erf
xh, wh = np.polynomial.hermite_e.hermegauss(160); wh = wh/np.sqrt(2*np.pi)
nC = 600
thC = (np.arange(nC)+0.5)*np.pi/nC; C = np.cos(thC)                 # arcsine nodes, equal weights
# semicircle nodes on [-1,1]: Gauss-Chebyshev 2nd kind
nS = 400; k = np.arange(1, nS+1); xs = np.cos(k*np.pi/(nS+1)); ws = (np.pi/(nS+1))*np.sin(k*np.pi/(nS+1))**2*(2/np.pi)
d = {"tanh": lambda x: 1/np.cosh(x)**2,
     "silu": lambda x: 1/(1+np.exp(-x)) + x*np.exp(-x)/(1+np.exp(-x))**2,
     "gelu": lambda x: 0.5*(1+erf(x/np.sqrt(2))) + x*np.exp(-x*x/2)/np.sqrt(2*np.pi)}
U = xh[:, None]
for name, f in d.items():
    Sd = lambda tau: np.sum(wh[:, None]*wh[None, :]*f(U)*f(U+np.sqrt(tau)*f(U)*xh[None, :]))
    B = lambda u: np.sum(wh[:, None]*f(U)*f(U+np.sqrt(2*u)*f(U)*C[None, :]))/nC
    for tau in [0.2, 0.7, 1.5, 3.0]:
        lap = quad(lambda u: np.exp(-u/tau)*B(u), 0, np.inf, limit=400, epsabs=1e-13, epsrel=1e-12)[0]/tau
        print(f"K=1 {name} tau={tau}: direct={Sd(tau):.11f} laplace={lap:.11f} diff={Sd(tau)-lap:.1e}")
# K = 2
sech2 = lambda y: 1/np.cosh(y)**2
Y = xh[:, None]
A = np.sqrt(sech2(Y)**2 + (0.5*np.cos(Y))**2)
def s_direct(t):  # t(A1V1+A2V2) =d t|A|W
    return np.sum(wh[:, None]*wh[None, :]*sech2(Y)*np.tanh(0.4 + Y + t*A*xh[None, :]))
def b(u):
    return np.sum(wh[:, None]*ws[None, :]*sech2(Y)*np.tanh(0.4 + Y + np.sqrt(2*u)*A*xs[None, :]))
def G(u):
    if u == 0: return b(0.0)
    z = 0.4 + Y + np.sqrt(2*u)*A*xs[None, :]
    bp = np.sum(wh[:, None]*ws[None, :]*sech2(Y)*sech2(z)*A*xs[None, :])/np.sqrt(2*u)   # b'(u)
    return b(u) + u*bp
lg, wl = np.polynomial.laguerre.laggauss(80)
for t in [0.3, 0.8, 1.5]:
    tau = t*t
    lap = quad(lambda u: np.exp(-u/tau)*G(u), 0, np.inf, limit=400, epsabs=1e-13, epsrel=1e-12)[0]/tau
    ET = np.sum(wl*lg*np.array([b(tau*x) for x in lg]))       # Gamma(2,1) density x e^-x
    print(f"K=2 t={t}: direct={s_direct(t):.11f} E_T b={ET:.11f} laplace(G)={lap:.11f}")
