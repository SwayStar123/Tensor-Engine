import mpmath as mp
mp.mp.dps = 30
g = lambda x: mp.exp(-x**2/2)/mp.sqrt(2*mp.pi)
def Sp(p, w):  # FT of sech^p
    return 2**(p-1)*abs(mp.gamma((p+1j*w)/2))**2/mp.gamma(p)
# check FT of sech^p at a point
p=6; w=mp.mpf('1.7')
print('FT check', mp.quad(lambda x: mp.sech(x)**p*mp.cos(w*x), [-mp.inf,0,mp.inf]), Sp(p,w))
def What(j, w):
    p = 4*j+2
    return mp.quad(lambda t: Sp(p, w-t)*mp.exp(-t**2/2), [-mp.inf, w, mp.inf])/(2*mp.pi)
for j in range(4):
    p=4*j+2
    A = mp.quad(lambda w: What(j,w)*w**(2*j+1)/mp.sinh(mp.pi*w/2), [0, 2, 10, 40, 120])  # = (1/2) * integral over R
    c_fourier = (-1)**j*A/(2**j*mp.factorial(j))
    print(j, mp.nstr(c_fourier,10))
mu = mp.findroot(lambda m: 2/m - 2*mp.pi - 4*m, 0.27)
print('mu*', mu, 'kappa(mu*)', 8*mp.e**2*mu**2*mp.exp(-2*mp.pi*mu-2*mu**2))
