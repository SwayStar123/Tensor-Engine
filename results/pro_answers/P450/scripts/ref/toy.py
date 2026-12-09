import numpy as np
from scipy import stats
rng=np.random.default_rng(1)
def toy(n,rho,reps):
    C=np.array([[1,rho],[rho,1.]]);L=np.linalg.cholesky(C);T=[];P=[]
    for _ in range(reps):
        X=rng.standard_normal((n,2))@L.T;R=rng.standard_normal(n)
        z=X.T@R/np.sqrt(n);dw=-np.sign(X@z);T.append(dw@X[:,0]/n)
        P.append(-np.sqrt(2/np.pi)*(C@z)[0]/np.sqrt(z@C@z))
    return np.array(T),np.array(P)
rho=0.9;C=np.array([[1,rho],[rho,1.]])
Z=rng.multivariate_normal([0,0],C,200000)
F=-np.sqrt(2/np.pi)*(Z@C)[:,0]/np.sqrt(np.einsum('ij,jk,ik->i',Z,C,Z))
for n in [1000,4000,16000]:
    T,P=toy(n,rho,1500)
    print(n,"mean|T-P|=%.4f KS(P,F)=%.3f KS(T,F)=%.3f"%(np.abs(T-P).mean(),stats.ks_2samp(P,F).pvalue,stats.ks_2samp(T,F).pvalue))
