import numpy as np
from scipy import stats
rng = np.random.default_rng(0)
# (0) Muon quintic discriminant and p_K sign
a,b,c = 3.4445,-4.7750,2.0315
print("disc b^2-4ac =", b*b-4*a*c)
xs = np.linspace(-3,3,200001); print("min p(x)/x on [-3,3] =", (a+b*xs**2+c*xs**4).min())
# (1) Adam step-2 coefficient a1/sqrt(b1)
for b1,b2 in [(0.9,0.999),(0.5,0.5)]:
    a1=(1-b1)/(1-b1**2); bb1=(1-b2)/(1-b2**2); print("a1/sqrt(b1)", a1/np.sqrt(bb1), np.sqrt(1+b2)/(1+b1))
# (2) Theorem S toy (B=2 correlated): T_n = (1/n) sum_i dw_i x_{1i}, dw_i = -sign(z1 x1i + z2 x2i), z_u = n^{-1/2}<R,x_u>
def toy(n, rho, reps):
    C = np.array([[1,rho],[rho,1.]]); L = np.linalg.cholesky(C)
    T=[]; Pred=[]
    for _ in range(reps):
        X = rng.standard_normal((n,2))@L.T; R = rng.standard_normal(n)
        z = X.T@R/np.sqrt(n)
        dw = -np.sign(X@z)
        T.append(dw@X[:,0]/n)
        Pred.append(-np.sqrt(2/np.pi)*(C@z)[0]/np.sqrt(z@C@z))
    return np.array(T), np.array(Pred)
for rho in [0.0, 0.9]:
    T,P = toy(4000, rho, 2000)
    # limit law: F(zeta), zeta~N(0,C) independent sample
    C = np.array([[1,rho],[rho,1.]]); Z = rng.multivariate_normal([0,0],C,200000)
    F = -np.sqrt(2/np.pi)*(Z@C)[:,0]/np.sqrt(np.einsum('ij,jk,ik->i',Z,C,Z))
    print(f"rho={rho}: max|T-F(z_n)|={np.abs(T-P).max():.4f}  KS(T vs F(zeta)) p={stats.ks_2samp(T,F).pvalue:.3f}  quantiles T {np.quantile(T,[.1,.5,.9]).round(3)} F {np.quantile(F,[.1,.5,.9]).round(3)}")
