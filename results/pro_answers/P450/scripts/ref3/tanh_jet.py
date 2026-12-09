# Independent: tanh^{(m)} via Mittag-Leffler pole sum; c_j = E[sech^{4j+2}(U) tanh^{(2j+1)}(U)]/(2^j j!)
import mpmath as mp
mp.mp.dps = 40
def tanh_d(m, x, K=400):
    if m == 1: return mp.sech(x)**2
    s = mp.mpf(0)
    for k in range(K):
        s += 2*mp.re((x - 1j*mp.pi*(k+mp.mpf(1)/2))**(-(m+1)))
    return (-1)**m*mp.factorial(m)*s
g = lambda x: mp.exp(-x**2/2)/mp.sqrt(2*mp.pi)
# sanity: pole-sum derivative vs mpmath.diff at a point
for m in (3,5,7):
    print('deriv check m=%d'%m, mp.nstr(tanh_d(m, mp.mpf('0.3'), 4000),15), mp.nstr(mp.diff(mp.tanh, mp.mpf('0.3'), m),15))
prev=None
cs=[]
for j in range(0, 19):
    m = 2*j+1
    K = 4000 if m==3 else 300
    I = mp.quad(lambda x: mp.sech(x)**(2*m)*tanh_d(m,x,K)*g(x), [-12,-3,-1,0,1,3,12])
    c = I/(2**j*mp.factorial(j))
    cs.append(c)
    r = '' if prev is None else mp.nstr(c/prev,6)
    k = '' if prev is None else mp.nstr(c/prev/(j),5)
    print(j, mp.nstr(c,12), 'ratio', r, 'ratio/j', k, '|c|/(j! .6829^j)', mp.nstr(abs(c)/(mp.factorial(j)*mp.mpf('0.6829')**j),5), flush=True)
