import sympy as sp, mpmath as mp
# Taylor coefficients of I(c) = P(g1 > c g2^2) = E[Phibar(c g2^2)] at c = 0: a_{2k+1} = -(-1)^k (4k+1)!! / (sqrt(2pi) k! (2k+1) 2^k)
def a(k): return -(-1)**k*sp.factorial2(4*k+1)/(sp.sqrt(2*sp.pi)*sp.factorial(k)*(2*k+1)*2**k)
for k in range(0, 8): print(k, sp.N(a(k)), sp.N(abs(a(k+1)/a(k))))
# compare with numeric derivative-free check at small c: I(c) vs partial sums
I = lambda c: mp.quad(lambda g: mp.npdf(g)*0.5*mp.erfc(c*g*g/mp.sqrt(2)), [-mp.inf, mp.inf])
for c in (0.05, 0.1):
    s = 0.5; out = []
    for k in range(0, 6):
        s += float(a(k))*c**(2*k+1); out.append(s)
    print(c, float(I(c)), out)
# bump: E[relu(Z+b) relu(b-Z)] for b>0 equals int_{-b}^{b} (z+b)(b-z) phi(z) dz ~ (4/3) b^3 phi(0) as b->0
z, b = sp.symbols('z b', real=True)
expr = sp.integrate((z+b)*(b-z)*sp.exp(-z**2/2)/sp.sqrt(2*sp.pi), (z, -b, b))
print(sp.series(sp.simplify(expr), b, 0, 6))
