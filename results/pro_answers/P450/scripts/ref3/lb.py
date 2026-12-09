import mpmath as mp
mp.mp.dps = 30
c = {0: mp.mpf('0.464402902448'), 4: mp.mpf('1.78147013608'), 8: mp.mpf('653.307418046'), 14: mp.mpf('144542188.608')}
mu = mp.findroot(lambda m: 2/m - 2*mp.pi - 4*m, 0.27)
Sp = lambda p, w: 2**(p-1)*abs(mp.gamma((p+1j*w)/2))**2/mp.gamma(p)
Splow = lambda p, u: 2*mp.exp(-0.5)/mp.sqrt(p)*mp.exp(-u**2*(1/mp.mpf(p)**2 + 1/(2*mp.mpf(p))))
# FT of sech^p check (direct quadrature) and lower bound
for p,w in [(6,1.7),(18,5.0),(58,20.0)]:
    d = mp.quad(lambda x: mp.sech(x)**p*mp.cos(w*x), [-mp.inf,0,mp.inf])
    print('p',p,'w',w,'quad',mp.nstr(d,15),'formula',mp.nstr(Sp(p,w),15),'lower',mp.nstr(Splow(p,w),6))
for j,cj in c.items():
    p = 4*j+2
    Wlow = lambda w: mp.quad(lambda t: Splow(p, w-t)*mp.exp(-t**2/2), [-1,1])/(2*mp.pi)
    LB = mp.quad(lambda w: Wlow(w)*w**(2*j+1)*2*mp.exp(-mp.pi*w/2), [mu*p, mu*p+1])/2
    A = abs(cj)*2**j*mp.factorial(j)
    # exact A via Fourier: (1/2) int What w^{2j+1}/sinh
    print('j',j,'A_j',mp.nstr(A,10),'window LB',mp.nstr(LB,6),'LB<=A',LB<=A, 'A/LB', mp.nstr(A/LB,5))
