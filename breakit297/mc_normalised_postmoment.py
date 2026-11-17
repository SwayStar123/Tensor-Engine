import mc_normalised_lib as L
from mc_normalised_lib import *
from mc_normalised_lib import _law, _lookup, _sample, _monte_carlo, _executed, _action

from tensor_engine.step_constants import ns_iterate
sr = lambda law: 1.0/min(law.rows, law.cols, law.uses)
def go(m,n,K,struct="flat iid",reps=60,**kw):
    law=_law(m,n,K,**kw); rate=sr(law); sh=f"({m},{n},K{K})"
    for block in ("rows","columns"):
        tr=PostSecondMoment(Orthogonal(), block, beta=0.95)
        run_steps(sh, struct, law, [("normuon-"+block, tr)], reps, lambda nm: rate, lambda nm:"1/min(m,n,K)")
    # sign agreement
    try:
        entry = PostSecondMoment(Orthogonal(), "entry", beta=0.95).first_step(law, BETAS)
        pred = entry.gain*math.sqrt(0.05)/law.grad_l1()
        def agreement(g,x):
            q=Orthogonal().execute(torch.from_numpy(g),{},1,BETAS,0.0).numpy()
            return [float(np.sum(g*np.sign(q))/np.abs(g).sum())]
        mean,se=_monte_carlo(law,agreement,reps)
        check("sign agreement",sh,struct,rate,"1/min(m,n,K)",pred,mean[0],se[0])
    except DerivationError as e: print(f"REFUSED | sign | {sh} | {struct} | {str(e)[:300]}",flush=True)
    except Exception as e: print(f"ERROR | sign | {sh} | {struct} | {type(e).__name__}: {str(e)[:200]}",flush=True)
    run_action(sh, struct, law, [("normuon-rows act", PostSecondMoment(Orthogonal(),"rows",beta=0.95))], reps, rate, "1/min(m,n,K)")
for (m,n) in [(512,8),(8,512),(1024,16),(4,300),(8,64),(64,8),(16,16),(4,4),(3,40),(40,3),(2,40)]:
    M=max(m,n)
    for K in sorted(set([1,2,3,min(m,n),M,4*M,20*M])):
        if m*K>1_000_000: continue
        go(m,n,K,reps=60 if m*K*n<200000 else 20)
for (m,n,K,b,rho,ac,sg) in [(64,48,16,4,0.9,0.9,0.9),(64,48,16,4,0.99,0.99,0.99),(48,64,32,2,0.95,0.5,0.95),(8,64,32,4,0.9,0.9,0.9),(64,8,32,4,0.9,0.9,0.9),(32,32,64,64,0.99,0,0.99)]:
    go(m,n,K,f"corr b{b} rho{rho} ac{ac} sg{sg}",60,batch=b,rho=rho,across=ac,signals=sg)
for (m,n,K) in [(48,64,32),(48,64,4),(512,8,16),(8,512,16),(16,16,8),(32,48,64),(64,64,256),(16,64,16)]:
    for pname,(rp,cp) in {"powerlaw":(np.arange(1,m+1.)**-1.0, np.arange(1,n+1.)**-1.0),
        "spike":(np.r_[100.0,np.ones(m-1)], np.r_[np.ones(n-1),100.0]),
        "zeros":(np.r_[np.ones(m//2),np.zeros(m-m//2)], np.r_[np.ones(n//2),np.zeros(n-n//2)]),
        "rowonly":(np.linspace(0.1,5,m),None),"colonly":(None,np.geomspace(0.05,5,n)),
        "linear+geom":(np.linspace(0.2,3.0,m),np.geomspace(0.1,4.0,n))}.items():
        try: go(m,n,K,f"probe {pname}",60,row_profile=rp,col_profile=cp)
        except Exception as e: print("ERROR",m,n,K,pname,type(e).__name__,str(e)[:200],flush=True)
for m,en in [(24,(1.0,)*32+(0.0,)*8),(24,(4.,3.,2.,1.,1.,1.,.5,0.)),(8,(3.,1.,0.,0.,0.,0.,0.,0.)),(16,(5.,)+(0.1,)*30)]:
    law=_lookup(m,en); act=sum(e>0 for e in en); rate=1.0/min(m,act); sh=f"({m},{len(en)})"
    for block in ("rows","columns"):
        run_steps(sh, f"lookup active={act}", law, [("normuon-"+block, PostSecondMoment(Orthogonal(),block,beta=0.95))], 60, lambda nm: rate, lambda nm:"1/min")
