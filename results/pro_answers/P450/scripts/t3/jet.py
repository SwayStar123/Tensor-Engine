# c_j = E[phi'(U)^{2j+1} phi^{(2j+1)}(U)] / (2^j j!),  U ~ N(0,1): Taylor coeffs of a^{2j+1} in f(a)=E[V phi(U + a V phi'(U))]
import sympy as sp, mpmath as mp
mp.mp.dps = 80
x, s = sp.symbols('x s')
def derivs_poly(base, dbase, phi_of_s, M):
    # base function s(x) with s' = dbase(s); phi = phi_of_s(x, s); return list of sympy exprs in (x,s) for phi^{(m)}
    out = [phi_of_s]
    e = phi_of_s
    for m in range(M):
        e = sp.expand(sp.diff(e, x) + sp.diff(e, s) * dbase)
        out.append(e)
    return out
M = 2*16+2
acts = {
  'tanh': (sp.Integer(1) - s**2, s, lambda X: mp.tanh(X)),
  'silu': (s*(1-s), x*s, lambda X: 1/(1+mp.exp(-X))),
}
gauss = lambda X: mp.exp(-X**2/2)/mp.sqrt(2*mp.pi)
for name,(ds, phi, sfun) in acts.items():
    D = derivs_poly(s, ds, phi, M)
    fs = [sp.lambdify((x, s), d, 'mpmath') for d in D]
    print(name)
    prev=None
    for j in range(0, 16):
        m = 2*j+1
        f = lambda X: fs[1](X, sfun(X))**m * fs[m](X, sfun(X)) * gauss(X)
        I = mp.quad(f, mp.linspace(-30, 30, 121))
        c = I / (2**j * mp.factorial(j))
        r = '' if prev is None else mp.nstr(c/prev, 6)
        print(j, mp.nstr(c, 10), ' ratio', r, ' |c|^(1/j)', mp.nstr(abs(c)**(mp.mpf(1)/max(j,1)),5))
        prev = c
# GELU: phi = x Phi(x); phi^{(k)} = x Phi^{(k)} + k Phi^{(k-1)}, Phi^{(k)} = (-1)^{k-1} He_{k-1}(x) pdf(x)
def He(k, X):
    return mp.hermite(k, X/mp.sqrt(2)) / mp.mpf(2)**(mp.mpf(k)/2)
def Phik(k, X):
    if k == 0: return mp.ncdf(X)
    return (-1)**(k-1) * He(k-1, X) * gauss(X)
def gelu_d(k, X):
    return X*Phik(k, X) + k*Phik(k-1, X)
print('gelu')
prev=None
for j in range(0, 16):
    m = 2*j+1
    f = lambda X: gelu_d(1, X)**m * gelu_d(m, X) * gauss(X)
    I = mp.quad(f, mp.linspace(-30, 30, 121))
    c = I/(2**j*mp.factorial(j))
    r = '' if prev is None else mp.nstr(c/prev, 6)
    print(j, mp.nstr(c, 10), ' ratio', r)
    prev=c
