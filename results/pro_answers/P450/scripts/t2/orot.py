import numpy as np
q=lambda x: np.sign(x-1.0); He3=lambda y:y**3-3*y
r=np.random.default_rng(7); d=4; n=20000
xu=np.array([1.,0,0,0]); xi=np.array([.5,np.sqrt(.75),0,0])
b=(xu-xi)/np.linalg.norm(xu-xi); Oswap=np.eye(d)-2*np.outer(b,b)          # swaps xu and xi
Q,_=np.linalg.qr(r.normal(size=(d,d))); Orand=Q@np.diag([1,1,-1,-1])@Q.T  # random orthogonal involution
rms=lambda h:h/np.sqrt(np.mean(h*h))
T=lambda U: np.mean(q(rms(U@xu))*He3(rms(U@xi)))
for name,O in (("swap",Oswap),("random",Orand)):
    A=[];B=[]
    for _ in range(600):
        U=r.normal(size=(n,d)); t=T(U); A.append(t); B.append(t+T(U@O))
    print(f"{name}: n Var T={n*np.var(A):.2f}  n Var(T+T∘O)={n*np.var(B):.2f}")
