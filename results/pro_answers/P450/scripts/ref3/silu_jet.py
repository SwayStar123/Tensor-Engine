import mpmath as mp, sys
mp.mp.dps = 60
def tanh_d(m, x, K=300):
    if m == 0: return mp.tanh(x)
    if m == 1: return mp.sech(x)**2
    s = mp.mpf(0)
    for k in range(K):
        s += 2*mp.re((x - 1j*mp.pi*(k+mp.mpf(1)/2))**(-(m+1)))
    return (-1)**m*mp.factorial(m)*s
def sig_d(m, x):
    if m == 0: return (1+mp.tanh(x/2))/2
    return tanh_d(m, x/2, 3000 if m<4 else 300)/2**(m+1)
silu_d = lambda m, x: x*sig_d(m,x) + m*sig_d(m-1,x)
g = lambda x: mp.exp(-x**2/2)/mp.sqrt(2*mp.pi)
for j in map(int, sys.argv[1:]):
    m = 2*j+1
    I = mp.quad(lambda x: silu_d(1,x)**m*silu_d(m,x)*g(x), mp.linspace(-14,14,57))
    c = I/(2**j*mp.factorial(j))
    print(j, mp.nstr(c,10), '|c|/(j! .155^j)=', mp.nstr(abs(c)/(mp.factorial(j)*mp.mpf('0.155')**j),4), flush=True)
