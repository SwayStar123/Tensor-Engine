# SiLU: c_j = E[phi'(U)^{2j+1} phi^{(2j+1)}(U)]/(2^j j!) to large j; tanh check of Fourier identity
import mpmath as mp, sys
mp.mp.dps = 50
M = 2*int(sys.argv[1])+2
P = [[0,1]]  # tanh^{(0)} = T
for m in range(M):
    p = P[-1]; dp = [k*p[k] for k in range(1,len(p))]  # P'
    # times (1 - T^2)
    q = [0]*(len(dp)+2)
    for k,c in enumerate(dp): q[k]+=c; q[k+2]-=c
    P.append(q)
def ev(p, T):
    r = mp.mpf(0)
    for c in reversed(p): r = r*T + c
    return r
def sig_d(m, X):
    t = mp.tanh(X/2)
    if m == 0: return (1+t)/2
    return ev(P[m], t)/mp.mpf(2)**(m+1)
def silu_d(m, X):
    return X*sig_d(m, X) + (m*sig_d(m-1, X) if m>0 else 0)
g = lambda X: mp.exp(-X**2/2)/mp.sqrt(2*mp.pi)
prev=None
for j in range(0, int(sys.argv[1])+1, int(sys.argv[2])):
    m = 2*j+1
    I = mp.quad(lambda X: silu_d(1,X)**m*silu_d(m,X)*g(X), mp.linspace(-40,40,321))
    c = I/(2**j*mp.factorial(j))
    print(j, mp.nstr(c,8), ' |c|/(j! 0.155^j)=', mp.nstr(abs(c)/(mp.factorial(j)*mp.mpf('0.155')**j),4), flush=True)
