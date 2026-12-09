# Referee: tanh jet c_j = E[sech^{4j+2}(U) tanh^{(2j+1)}(U)]/(2^j j!) to j = 40 (Mittag-Leffler pole sum,
# tanh^{(m)}(x) = (-1)^m m! sum_{k>=0} 2 Re (x - i pi (k+1/2))^{-(m+1)}), then r_j = (-1)^j c_j/j! |u*|^j with
# u* = -1.461825 (author's pinch) and the effective rate from consecutive ratios.
import mpmath as mp
mp.mp.dps = 30
def dtanh(x, m):
    s = mp.mpf(0)
    for k in range(0, 60):
        s += 2*mp.re((x - mp.mpc(0, mp.pi*(k+0.5)))**(-(m+1)))
    return (-1)**m*mp.factorial(m)*s
def c(j):
    m = 2*j+1
    f = lambda x: mp.sech(x)**(4*j+2)*dtanh(x, m)*mp.npdf(x)
    return mp.quad(f, [-mp.inf, -3, -1.5, -0.5, 0, 0.5, 1.5, 3, mp.inf])/(2**j*mp.factorial(j))
us = mp.mpf('1.461825')
prev = None
for j in list(range(0, 41)):
    cj = c(j)
    b = cj/mp.factorial(j)
    r = (-1)**j*b*us**j
    rate = (abs(b/prev)) if prev is not None else None
    print(j, mp.nstr(cj, 12), " r_j=", mp.nstr(r, 8), " |b_j/b_{j-1}|=", mp.nstr(rate, 8) if rate else "-", flush=True)
    prev = b
