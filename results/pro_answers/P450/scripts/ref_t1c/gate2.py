# Repair: y = x + a*u + c (c in R^n trained, zero init), S = <Delta y, u - mean(u)> at theta_2 (k = 3)
import numpy as np
def run(n,opt,t,seed,betas,eps=1e-30):
    rng=np.random.default_rng(seed)
    x=np.maximum(rng.standard_normal(n),0); u=np.maximum(rng.standard_normal(n)*np.sqrt(x@x/n),0)
    R=rng.standard_normal(n); a=0.0; cb=np.zeros(n); st={}; b1,b2=betas
    for step in (1,2):
        y=x+a*u+cb; chi=R@y/n-1.0
        g={"a":chi*(R@u)/n,"R":chi*y/n,"c":chi*R/n}
        for nm,gg in g.items():
            if opt=="lion":
                m=st.get(nm,0*gg); up=np.sign(b1*m+(1-b1)*gg); st[nm]=b2*m+(1-b2)*gg
            else:
                m,v=st.get(nm,(0*gg,0*gg)); m=b1*m+(1-b1)*gg; v=b2*v+(1-b2)*gg*gg; st[nm]=(m,v)
                up=(m/(1-b1**step))/(np.sqrt(v/(1-b2**step))+eps)
            if nm=="a": a=a-t*up
            elif nm=="R": R=R-t*up
            else: cb=cb-t*up
    dy=a*u+cb; b=u-u.mean()
    return a/t, (dy@b)/(n*np.sqrt(np.mean(dy**2))*np.sqrt(np.mean(b**2)))
for opt,betas in (("lion",(0.9,0.99)),("adam",(0.1,0.21)),("adam",(0.9,0.999))):
    for n in (20000,500000):
        r=np.array([run(n,opt,0.4,s,betas) for s in range(10)])
        print(opt,betas,n,"a2/t",np.round(r[:,0],3),"rho3",np.round(r[:,1],4))
