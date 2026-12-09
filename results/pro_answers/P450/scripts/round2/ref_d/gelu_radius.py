# Referee: Prop D3' check for GELU. GELU^(m) = (-1)^m (He_{m-2} - He_m) gamma, m >= 2 (verified by sympy below).
# c_j = E[GELU'(U)^{2j+1} GELU^{(2j+1)}(U)]/(2^j j!) are the Taylor coefficients of S(tau); D3' predicts
# radius in tau >= 1/Gamma^2, Gamma = sup GELU' = 1.1289, i.e. limsup |c_j|^{1/j} <= Gamma^2 = 1.2744.
import sympy as sp, mpmath as mp
x = sp.symbols('x')
g = sp.exp(-x**2/2)/sp.sqrt(2*sp.pi)
gelu = x*(1+sp.erf(x/sp.sqrt(2)))/2
He = lambda n: sp.hermite_prob(n, x)
for m in [2, 3, 6]:
    assert sp.simplify(sp.diff(gelu, x, m) - (-1)**m*(He(m-2)-He(m))*g) == 0
print("formula ok")
mp.mp.dps = 30
Phi = lambda t: (1+mp.erf(t/mp.sqrt(2)))/2
d1 = lambda t: Phi(t) + t*mp.npdf(t)
Gam = mp.findroot(lambda t: mp.diff(d1, t), 1.7); Gm = d1(Gam)
print("sup GELU' =", mp.nstr(Gm, 8), " Gamma^2 =", mp.nstr(Gm**2, 8))
def c(j):
    m = 2*j+1
    f = lambda t: d1(t)**m*(-1)**m*(mp.hermite(m-2, t/mp.sqrt(2))*2**(-(m-2)/mp.mpf(2)) - mp.hermite(m, t/mp.sqrt(2))*2**(-m/mp.mpf(2)))*mp.npdf(t)**2
    return mp.quad(f, mp.linspace(-12, 12, 25))/(2**j*mp.factorial(j))
for j in [0, 1, 2, 4, 8, 12, 16, 20, 25, 30]:
    cj = c(j)
    print(j, mp.nstr(cj, 10), " |c_j|^(1/j) =", mp.nstr(abs(cj)**(mp.mpf(1)/j), 6) if j else "-")
