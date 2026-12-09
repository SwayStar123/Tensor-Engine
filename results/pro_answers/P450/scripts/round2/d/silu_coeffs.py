# SiLU jet of F(a) = E[V phi(U + a V phi'(U))]: c_j = E[phi'(U)^(2j+1) phi^(2j+1)(U)] / (2^j j!).
# phi^(m)(x) = -m! sum_k z_k (x - z_k)^-(m+1), z_k = i pi (2k+1) (Mittag-Leffler of sigma, m >= 2 odd here).
# Compares b_j = c_j / j! with the endpoint-pinch prediction |t*|^-j (pinch.py): prints b_j |t*|^j and cos-phase fit.
import mpmath as mp
mp.mp.dps = 50
sig = lambda z: 1/(1+mp.e**(-z))
d1 = lambda x: sig(x) + x*sig(x)*(1-sig(x))
K = 40

def dm(x, m):  # phi^(m)(x), m >= 2
    if m < 5:
        return mp.diff(lambda y: y*sig(y), x, m)
    s = sum(mp.mpc(0, mp.pi*(2*k+1))*(x - mp.mpc(0, mp.pi*(2*k+1)))**(-(m+1)) for k in range(-40, 40))
    return (-mp.factorial(m)*s).real

def c(j):
    m = 2*j + 1
    f = lambda x: d1(x)**m*dm(x, m)*mp.npdf(x)
    return mp.quad(f, [-mp.inf, -4, -2, -1, 0, 1, 2, 4, mp.inf])/(2**j*mp.factorial(j))

tstar = mp.mpc(-4.205958, -5.483146)
for j in [0, 1, 2, 4] + list(range(8, K + 1, 2)):
    cj = c(j)
    b = cj/mp.factorial(j)
    print(j, mp.nstr(cj, 10), " b_j|t*|^j =", mp.nstr(b*abs(tstar)**j, 6), flush=True)
