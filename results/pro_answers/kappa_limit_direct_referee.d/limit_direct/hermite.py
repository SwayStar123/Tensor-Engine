# Hermite coefficients of silu under N(0,1), by mpmath quadrature (independent of any series code)
import mpmath as mp
mp.mp.dps = 30
phi = lambda z: mp.exp(-z*z/2)/mp.sqrt(2*mp.pi)
silu = lambda z: z/(1+mp.exp(-z))
dsilu = lambda z: (1/(1+mp.exp(-z))) * (1 + z*(1-1/(1+mp.exp(-z))))
E = lambda f: mp.quad(lambda z: f(z)*phi(z), [-mp.inf, -10, 0, 10, mp.inf])
def He(k, z):
    return mp.hermite(k, z/mp.sqrt(2)) * 2**(-mp.mpf(k)/2)   # probabilists'
a2 = [E(lambda z: silu(z)*He(k, z))**2/mp.factorial(k) for k in range(40)]
Es2 = E(lambda z: silu(z)**2)
Ed2 = E(lambda z: dsilu(z)**2)
print("a0^2", mp.nstr(a2[0], 15)); print("a1^2", mp.nstr(a2[1], 15)); print("a2^2", mp.nstr(a2[2], 15))
print("E silu^2", mp.nstr(Es2, 15), " sum_{k<40} a_k^2", mp.nstr(mp.fsum(a2), 15), " tail", mp.nstr(Es2-mp.fsum(a2), 5))
print("odd a_k^2 k>=3:", [mp.nstr(a2[k], 3) for k in range(3, 12)])
print("gamma(1)=g'(1)=E silu^2+E silu'^2 =", mp.nstr(Es2+Ed2, 12), "; series 40 terms", mp.nstr(mp.fsum((k+1)*a2[k] for k in range(40)), 12))
# g(c) = c E[silu(X)silu(Y)], corr c, by 2D quadrature (independent of series)
def kap(c):
    s = mp.sqrt(1-c*c)
    return mp.quad(lambda x, y: silu(x)*silu(c*x+s*y)*phi(x)*phi(y), [-12, 0, 12], [-12, 0, 12])
for c in (0.3, -0.5, 0.9):
    ser = mp.fsum(a2[k]*c**k for k in range(40))
    print("kappa(%g) 2D quad %s series %s" % (c, mp.nstr(kap(c), 12), mp.nstr(ser, 12)))
gp = lambda c: mp.fsum((k+1)*a2[k]*c**k for k in range(40))
print("g' root:", mp.nstr(mp.findroot(gp, -0.09), 10))
