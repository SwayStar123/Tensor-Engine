import numpy as np
He2=lambda y:y*y-1; He3=lambda y:y**3-3*y
rng=np.random.default_rng(0)
def stats(n,c,reps):
    T=[];Tf=[]
    for _ in range(reps):
        X=rng.normal(size=n); Y=c*X+np.sqrt(1-c*c)*rng.normal(size=n)
        x=X/np.sqrt(np.mean(X*X)); y=Y/np.sqrt(np.mean(Y*Y))
        T.append(np.mean((1+x)*(He2(y)+He3(y))))
        Tf.append(np.mean((1-x)*(He2(y)-He3(y))))   # U -> -U
    T=np.array(T);Tf=np.array(Tf)
    return T.mean(), n*np.var(T), n*np.var(T+Tf)
for c in (0.3,0.7):
    for n in (1000,10000):
        m,v,vf=stats(n,c,2000)
        print(f"c={c} n={n:6d}  mean T_n={m:+.5f}  n*Var(T_n)={v:.2f}  n*Var(T_n+T_n∘flip)={vf:.2f}  predicted 4(6+18c^2)={4*(6+18*c*c):.2f}")
# CX0: mean of h+h'+hh' with independent h,h' (variances sx^2, sy^2)
for sx,sy in ((0.7,1.3),(1.5,0.8)):
    for n in (1000,100000):
        S=[np.mean((lambda h,hp: h+hp+h*hp)(sx*rng.normal(size=n),sy*rng.normal(size=n))) for _ in range(300)]
        print(f"CX0 sx={sx} sy={sy} n={n}: mean S={np.mean(S):+.5f} sqrt(n)*sd={np.sqrt(n)*np.std(S):.3f}")
