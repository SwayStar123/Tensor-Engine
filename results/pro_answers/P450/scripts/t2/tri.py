import numpy as np
rng=np.random.default_rng(1)
He4=lambda x:x**4-6*x**2+3
for trial in range(3):
    A=rng.normal(size=(3,3)); S=A@A.T; d=np.sqrt(np.diag(S)); C=S/np.outer(d,d)   # random correlation matrix
    L=np.linalg.cholesky(C); N=4_000_000
    Z=rng.normal(size=(N,3))@L.T; X,Y,W=Z.T
    F=He4(X)*Y*W; G=He4(X)*X*W   # G: control (4,0,... ) -> X^5 W has diagram (5? ) uses He4*X
    print(f"corr offdiag {C[0,1]:+.2f},{C[0,2]:+.2f},{C[1,2]:+.2f}: E[He4(X)YW]={F.mean():+.4f} ± {F.std()/np.sqrt(N):.4f};  E[He4(X)XW]={G.mean():+.4f} (pred 4*C_xw={4*C[0,2]:+.4f})  E[F^3]={np.mean(F**3):.1f}")
