# Prop 3.1(iii) program G, exact-in-law sampling of u = relu(W x) (W frozen, used once => rows iid N(0,|x|^2/n) given x)
# extra: optional trained bias c (y = x + a*u + c) to make a genuine rho failure; S = <Delta y, u>
import numpy as np, sys
def run(n,opt,t,seed,betas,eps=1e-30,bias=False):
    rng=np.random.default_rng(seed)
    x=np.maximum(rng.standard_normal(n),0)
    u=np.maximum(rng.standard_normal(n)*np.sqrt(x@x/n),0)
    R=rng.standard_normal(n); a=0.0; cb=np.zeros(n); st={}; b1,b2=betas; outa=[]; rhos=[]
    y0=x.copy()
    for step in (1,2,3):
        y=x+a*u+cb; f=R@y/n; chi=f-1.0
        if step>=2:
            dy=y-y0; S=dy@u; den=n*np.sqrt(np.mean(dy*dy))*np.sqrt(np.mean(u*u))
            rhos.append(S/den if den>0 else np.nan)
        g={"a":chi*(R@u)/n,"R":chi*y/n}
        if bias: g["c"]=chi*R/n
        for nm in list(g):
            gg=g[nm]
            if opt=="sign": up=gg/(np.abs(gg)+eps)
            elif opt=="lion":
                m=st.get(nm,0*gg); up=np.sign(b1*m+(1-b1)*gg); st[nm]=b2*m+(1-b2)*gg
            else:
                m,v=st.get(nm,(0*gg,0*gg)); m=b1*m+(1-b1)*gg; v=b2*v+(1-b2)*gg*gg; st[nm]=(m,v)
                up=(m/(1-b1**step))/(np.sqrt(v/(1-b2**step))+eps)
            if nm=="a": a=a-t*up
            elif nm=="R": R=R-t*up
            else: cb=cb-t*up
        outa.append(a/t)
    return outa,rhos
t=0.4
for opt,betas in (("sign",(0,0)),("lion",(0.9,0.99)),("adam",(0.9,0.999)),("adam",(0.1,0.21))):
    for n in (3000,100000,1000000):
        res=[run(n,opt,t,s,betas) for s in range(12)]
        a2=np.array([r[0][1] for r in res])
        print(opt,betas,n,"Delta a2/t:",np.round(np.sort(a2),3))
print("--- executed eps>0 (sign descent with eps_n = 1e-3/n): Delta a2/t")
for n in (3000,100000):
    res=[run(n,"sign",t,s,(0,0),eps=1e-3/n) for s in range(8)]
    print(n,np.array([r[0][1] for r in res]))
print("--- rho_3 of S=<Delta y,u> without bias (y = x + a u) vs with trained bias c, Lion and Adam(0.1,0.21)")
for opt,betas in (("lion",(0.9,0.99)),("adam",(0.1,0.21)),("adam",(0.9,0.999))):
    for bias in (False,True):
        res=[run(200000,opt,t,s,betas,bias=bias) for s in range(10)]
        print(opt,betas,"bias" if bias else "nobias","a2/t",np.round([r[0][1] for r in res],3),"rho3",np.round([r[1][1] for r in res],3))
