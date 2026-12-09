# Repaired gate program: y = x + a*u + c (c zero-init, trained), S = <Delta y, u - mean u> at theta_2 (k = 3).
# Reports chi_1, Delta a_2/t, rho_3 per seed. Args: opt b1 b2 t n seeds
import sys, numpy as np
def run(n,opt,t,seed,b1,b2,eps=0.0):
    rng=np.random.default_rng(seed)
    x=np.maximum(rng.standard_normal(n),0); u=np.maximum(rng.standard_normal(n)*np.sqrt(x@x/n),0)
    R=rng.standard_normal(n); a=0.0; cb=np.zeros(n); st={}; chis=[]
    for step in (1,2):
        y=x+a*u+cb; chi=R@y/n-1.0; chis.append(chi)
        g={"a":chi*(R@u)/n,"R":chi*y/n,"c":chi*R/n}
        new={}
        for nm,gg in g.items():
            if opt=="sign": up=np.sign(gg)
            elif opt=="lion":
                m=st.get(nm,0*gg); up=np.sign(b1*m+(1-b1)*gg); st[nm]=b2*m+(1-b2)*gg
            else:
                m,v=st.get(nm,(0*gg,0*gg)); m=b1*m+(1-b1)*gg; v=b2*v+(1-b2)*gg*gg; st[nm]=(m,v)
                den=np.sqrt(v/(1-b2**step))+eps
                up=np.where(den>0,(m/(1-b1**step))/np.where(den>0,den,1),0.0)
            new[nm]=up
        a-=t*new["a"]; R=R-t*new["R"]; cb=cb-t*new["c"]
    dy=a*u+cb; b=u-u.mean()
    return chis[1], a/t, (dy@b)/(n*np.sqrt(np.mean(dy**2))*np.sqrt(np.mean(b**2)))
opt=sys.argv[1]; b1=float(sys.argv[2]); b2=float(sys.argv[3]); t=float(sys.argv[4]); n=int(sys.argv[5]); S=int(sys.argv[6])
r=np.array([run(n,opt,t,s,b1,b2) for s in range(S)])
print(opt,b1,b2,"t",t,"n",n,"chi1",np.round(r[:,0],3).tolist())
print("  da2/t",np.round(r[:,1],4).tolist())
print("  rho3 ",np.round(r[:,2],4).tolist())
