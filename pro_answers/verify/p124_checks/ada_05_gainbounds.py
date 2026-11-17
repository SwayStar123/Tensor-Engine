from ada_common import *
from scipy import integrate, special
rng = np.random.default_rng(9)
a, b = 3.4445, 4.775
Bs = b/a*sum(a**(2*j) for j in range(5))
def kappa(K):
    f = lambda ph: (np.arcsin(np.cos(ph)))**2*np.sin(ph)**(K-2)
    return 4/np.pi**2*integrate.quad(f, 0, np.pi, epsabs=1e-13)[0]/integrate.quad(lambda ph: np.sin(ph)**(K-2), 0, np.pi)[0]
for K in (256, 1024):
    m = n = 1024
    k = kappa(K); etaS = 1/m+1/n-1/(m*n)+(1-1/m)*(1-1/n)*k
    muK = np.sqrt(2/K)*np.exp(special.gammaln((K+1)/2)-special.gammaln(K/2))
    a4 = ALPHA**4
    v = 2/(m*n)+2*a4*(m+1)/(m*n*K)+2*a4/(m*K)
    b2 = (1/m)*(1+(m+1)/n+a4*((m+1)/K+(m+3)/(n*K)))
    etaW = min(1, 4*b2+4*v)
    U = rng.standard_normal((m, K)); V = rng.standard_normal((n, K)); G = U@V.T
    Fs = ns_matrix(np.sign(G)); gS = (G*Fs).sum()/np.sqrt(m*n*K)
    W = (ALPHA*G/np.sqrt(K)+BETA*rng.standard_normal((m, n)))/np.sqrt(n)
    gW = (G*ns_matrix(W)).sum()/np.sqrt(m*n*K)
    b54 = L*np.sqrt(Bs*etaS); b55 = L*(np.sqrt(v)+np.sqrt(Bs*etaW))
    dev54 = abs(gS-L*ALPHA*muK); dev55 = abs(gW-L*ALPHA)
    print("m=n=%d K=%d: kappa=%.5f eta_S=%.5f mu_K=%.5f  L*alpha*mu_K=%.3f" % (m, K, k, etaS, muK, L*ALPHA*muK))
    print("   (54): actual real-Sign normalised gain=%.3f, |gain-L a mu_K|=%.3f, RHS bound=%.1f  (bound/(L alpha)=%.1f)" % (gS, dev54, b54, b54/(L*ALPHA)))
    print("   (55): surrogate normalised gain=%.3f, |gain-L alpha|=%.3f, RHS bound=%.1f (bound/(L alpha)=%.1f)" % (gW, dev55, b55, b55/(L*ALPHA)))
    check("(54) holds (true but vacuous: bound > L*alpha*mu_K)", dev54 <= b54 and b54 > L*ALPHA*muK, "dev %.2f <= bound %.1f ; gain/Lalpha=%.4f" % (dev54, b54, gS/(L*ALPHA)))
    check("(55) holds (true but vacuous: bound > L*alpha)", dev55 <= b55 and b55 > L*ALPHA, "dev %.2f <= bound %.1f ; gain/Lalpha=%.4f" % (dev55, b55, gW/(L*ALPHA)))
finish()
