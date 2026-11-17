from ada_common import *
from scipy import integrate
rng = np.random.default_rng(5)
def kappa(K):
    if K == 1:
        return 1.0
    # rho=cos(phi), density prop sin^(K-2) phi
    f = lambda ph: (np.arcsin(np.cos(ph)))**2*np.sin(ph)**(K-2)
    num = integrate.quad(f, 0, np.pi, epsabs=1e-13, epsrel=1e-13)[0]
    den = integrate.quad(lambda ph: np.sin(ph)**(K-2), 0, np.pi)[0]
    return 4/np.pi**2*num/den
def eta_formula(m, n, K, kap):
    return 1/m+1/n-1/(m*n)+(1-1/m)*(1-1/n)*kap
for K in (1,2,3,4,8,16,64):
    k = kappa(K)
    check("kappa_K <= 1/K, K=%d" % K, k <= 1/K+1e-12, "kappa=%.8f 1/K=%.8f" % (k, 1/K))
def eta_mc(m, n, K, N):
    v = []
    for _ in range(N):
        S = np.sign(rng.standard_normal((m, K))@rng.standard_normal((K, n)))/np.sqrt(m*n)
        B = S@S.T; v.append((B*B).sum())
    return np.mean(v), np.std(v)/np.sqrt(N)
for (m,n,K) in [(8,6,3),(16,16,4),(5,9,1),(12,7,2),(32,32,8)]:
    k = kappa(K); f = eta_formula(m,n,K,k)
    mu, se = eta_mc(m,n,K,200000 if m<20 else 60000)
    z = (mu-f)/se if se > 0 else (0.0 if abs(mu-f) < 1e-12 else np.inf)
    # wrong control: drop the (1-1/m)(1-1/n) factor
    fw = 1/m+1/n-1/(m*n)+k
    check("(52) eta_S (m,n,K)=(%d,%d,%d)" % (m,n,K), abs(z) < 3.5, "formula=%.6f MC=%.6f+-%.1e z=%.2f | wrong control (no (1-1/m)(1-1/n)) %.6f z=%.1f" % (f, mu, se, z, fw, (mu-fw)/max(se,1e-300)))
# (53)
def surr_stats(m,n,K,N):
    nf=[];eta=[];tr2=[]
    for _ in range(N):
        U = rng.standard_normal((m,K)); V = rng.standard_normal((n,K))
        W = (ALPHA*U@V.T/np.sqrt(K)+BETA*rng.standard_normal((m,n)))/np.sqrt(n)
        B = W@W.T; nf.append(np.trace(B)); tr2.append((B*B).sum()); eta.append((B*B).sum()/np.trace(B)**2)
    nf=np.array(nf); tr2=np.array(tr2)
    return nf.var()/m**2, tr2.mean()/m**2, np.mean(eta), nf.var()/m**2, np.std(nf**2)/np.sqrt(N), np.std(tr2)/np.sqrt(N)/m**2
for (m,n,K) in [(8,6,3),(16,16,4),(10,20,2),(24,12,24)]:
    a4 = ALPHA**4
    v = 2/(m*n)+2*a4*(m+1)/(m*n*K)+2*a4/(m*K)
    b2 = (1/m)*(1+(m+1)/n+a4*((m+1)/K+(m+3)/(n*K)))
    N = 300000
    vm, b2m, etam, _, _, b2se = surr_stats(m,n,K,N)
    check("(53) b2 formula (m,n,K)=(%d,%d,%d)" % (m,n,K), abs(b2m-b2) < 4*b2se, "formula=%.6f MC=%.6f+-%.1e" % (b2, b2m, b2se))
    check("(53) v formula (m,n,K)=(%d,%d,%d)" % (m,n,K), abs(vm/v-1) < 0.03, "formula=%.6f MC=%.6f (rel %+.4f, MC var noise ~%.3f)" % (v, vm, vm/v-1, np.sqrt(2/N)*1.5))
    bound = min(1, 4*b2+4*v)
    check("(53) eta_W <= min(1,4b2+4v)", etam <= bound, "eta_W MC=%.5f bound=%.5f" % (etam, bound))
for (m,n,K) in [(256,256,64),(1024,1024,256)]:
    a4=ALPHA**4
    v = 2/(m*n)+2*a4*(m+1)/(m*n*K)+2*a4/(m*K); b2=(1/m)*(1+(m+1)/n+a4*((m+1)/K+(m+3)/(n*K)))
    print("   practical shape (%d,%d,%d): v=%.4g b2=%.4g  4b2+4v=%.4g -> bound is %s" % (m,n,K,v,b2,4*b2+4*v,"vacuous (>=1)" if 4*b2+4*v>=1 else "<1"))
finish()
