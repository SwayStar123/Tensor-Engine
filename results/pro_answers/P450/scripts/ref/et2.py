import numpy as np
rng=np.random.default_rng(5)
for rho in [0,0.5,0.9,1.0]:
    C=np.array([[1,rho],[rho,1.]])
    L=np.linalg.cholesky(C+1e-15*np.eye(2)) if rho<1 else np.array([[1,0],[1,0.]])
    Z=rng.standard_normal((400000,2))@L.T
    num=(Z@C)[:,0]; den=np.sqrt(np.einsum('ij,jk,ik->i',Z,C,Z))
    T=-np.sqrt(2/np.pi)*num/den
    print(rho, "ET2=%.4f P(|T|<.5)=%.3f"%((T**2).mean(), (np.abs(T)<0.5).mean()))
a,b,c=3.4445,-4.7750,2.0315
print("disc",b*b-4*a*c,"min",a-b*b/(4*c))
# p_K sign: iterate p on (0,1]
p=lambda x:a*x+b*x**3+c*x**5
xs=np.linspace(1e-6,1,100001); y=xs.copy()
for K in range(1,11):
    y=p(y); print(K, y.min(), y.max())
