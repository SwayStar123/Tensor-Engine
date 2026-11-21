import numpy as np
rng=np.random.default_rng(0)
def root(L,u,k):
    A=u*(L-1); B=L+u-k*u*(L-1); C=k*u
    if C==0: return 0.0
    return 2*C/(B+np.sqrt(B*B+4*A*C))
# 1. Gram model: random orthonormal construction, rho = kappa f
def gram_rho(V):
    D=(V**2).sum(); Q=(V.sum(0)**2).sum(); L=len(V); return (Q/D-1)/(L-1)
L=7; n=60
Qm,_=np.linalg.qr(rng.normal(size=(n,n))); xi=Qm[:L]            # orthonormal init parts
a=rng.normal(size=(L,n-L))@Qm[L:]                                # trained parts, orthogonal to all xi
th=0.8; a=th*a/np.sqrt((a**2).sum()/L)
U=xi+a; f=(a**2).sum()/(U**2).sum()
print("rho, kappa*f:",gram_rho(U),gram_rho(a)*f)
# 2. quadratic root is fixed point, in (0,kappa), iteration converges
for (L,u,k) in [(8,0.5,0.6),(64,4.,0.7),(1000,2.,0.5),(1,3.,0.9),(50,0.,0.3),(50,2.,0.)]:
    x=root(L,u,k); S=1+(L-1)*x; phi=k*u*S/(L+u*S)
    y=0.
    for _ in range(4000): y=k*u*(1+(L-1)*y)/(L+u*(1+(L-1)*y))
    print(L,u,k,"root",x,"fp err",abs(phi-x),"iter",y, 0<=x<=k)
# 3. limits
for u,k in [(4.,0.7),(1.,0.5),(2.,0.5)]:
    for L in [1e3,1e5,1e7]:
        x=root(L,u,k); print(u,k,L,"rho",x,"L*rho",L*x,"sqrtL*rho",np.sqrt(L)*x,"lim",max(0,k-1/u), "r",k*u/(1-k*u) if k*u<1 else None, "crit",1/np.sqrt(u))
# 4. exact-makeup CdP loop: f=phi0 J/L, J=L/(L-k phi0 (L-1))
k,phi0=0.6,0.9
for L in [4,40,400]:
    J=L/(L-k*phi0*(L-1)); f=phi0*J/L; print("C5'",L,J,f,(J-1)/(L-1),k*f, "L*rho",L*(J-1)/(L-1), k*phi0/(1-k*phi0))
# 5. (s,m) law
k,X=0.4,3.
for L in [2,10,100]:
    K=1+(L-1)*k; t2=X/K; rho=k*t2/(1+t2); print("C6",L,rho,k*X/(K+X), "kappa=1 formula",X/(L+X))
# 6. AR(1)
t=0.6
for L in [2,3,10,100,1000]:
    i=np.arange(L); G=t**np.abs(i[:,None]-i[None]); kap=(G.sum()-L)/(L*(L-1)); print("AR1",L,kap,L*kap,2*t/(1-t))
# depth-scale kernel exp(-|x|/xi), same Gram at L0=10 as t
L0=10; xi=-1/(L0*np.log(t))
for L in [10,20,100,1000]:
    i=np.arange(L); G=np.exp(-np.abs(i[:,None]-i[None])/(L*xi)); print("depthscale",L,(G.sum()-L)/(L*(L-1)))
# 7. same-marginal pair transfers
for rho in (1,0.5):
    J=lambda L:1+(L-1)*rho; print("pair",rho,np.sqrt(4*J(4)/(16*J(16))), 0.25, np.sqrt(5/68))
# 8. C3 counterexample: one block, sign descent, T=2
for c in (0.5,2.0):
    a=0.
    for _ in range(2):
        g=c*(1-c*a)   # d/da of alignment numerator sign
        a+=np.sign(g)
    print("C3 c",c,"a_T",a)
