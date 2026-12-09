# Referee: SiLU c_j for all j (odd included) to resolve the phase ambiguity of the author's even-j fit
# (even j cannot distinguish arg u* = 0.708pi from pi-0.708pi = 0.292pi). Same formula as T3 Prop 1.3(i).
import mpmath as mp, sys
mp.mp.dps = 30
sig = lambda z: 1/(1+mp.e**(-z))
d1 = lambda x: sig(x) + x*sig(x)*(1-sig(x))
def dm(x, m):
    if m < 5:
        return mp.diff(lambda y: y*sig(y), x, m)
    s = sum(mp.mpc(0, mp.pi*(2*k+1))*(x - mp.mpc(0, mp.pi*(2*k+1)))**(-(m+1)) for k in range(-30, 30))
    return (-mp.factorial(m)*s).real
def c(j):
    m = 2*j+1
    f = lambda x: d1(x)**m*dm(x, m)*mp.npdf(x)
    return mp.quad(f, [-mp.inf, -4, -2, -1, 0, 1, 2, 4, mp.inf])/(2**j*mp.factorial(j))
us = abs(mp.mpc(-4.205958, -5.483146))
for j in range(int(sys.argv[1]), int(sys.argv[2])):
    cj = c(j)
    print(j, mp.nstr(cj, 12), "r_j=", mp.nstr(cj/mp.factorial(j)*us**j, 8), flush=True)
