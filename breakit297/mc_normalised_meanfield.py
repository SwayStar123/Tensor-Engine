import mc_normalised_lib as L
from mc_normalised_lib import *
from mc_normalised_lib import _law, _lookup, _sample, _monte_carlo, _executed, _action

fr = lambda m,n: 1.0/m+1.0/n
fac = ("factored", Elementwise(power=2, moment="factored"))
bal = [("sink3in", Balanced(iterations=3, side="in")), ("sink3out", Balanced(iterations=3, side="out")),
       ("sink5in", Balanced(iterations=5, side="in")), ("sink5out", Balanced(iterations=5, side="out"))]
acts = [("rows", Elementwise(moment="rows")), ("columns", Elementwise(moment="columns")), ("factored", Elementwise(power=2, moment="factored"))]
def go(m,n,K,struct="flat iid",reps=100, **kw):
    law=_law(m,n,K,**kw); rate=fr(m,n); sh=f"({m},{n},K{K})"
    run_steps(sh, struct, law, [fac]+bal, reps, lambda nm: rate, lambda nm: "1/m+1/n")
    run_action(sh, struct, law, acts, reps, rate, "1/m+1/n")
shapes=[(512,8),(8,512),(1024,16),(4,300),(2,40),(40,2),(3,40),(8,64),(64,8),(16,16),(4,4)]
for (m,n) in shapes:
    M=max(m,n)
    for K in sorted(set([1,2,3,M,4*M,20*M])):
        if m*K>1_500_000: continue
        go(m,n,K,reps=100 if m*K*n<200000 else 30)
for (m,n,K,b,rho,ac,sg) in [(64,48,16,4,0.9,0.9,0.9),(64,48,16,4,0.99,0.99,0.99),(48,64,32,2,0.95,0.5,0.95),(8,64,32,4,0.9,0.9,0.9),(64,8,32,4,0.9,0.9,0.9),(32,32,64,64,0.99,0,0.99)]:
    go(m,n,K,f"corr b{b} rho{rho} ac{ac} sg{sg}",100,batch=b,rho=rho,across=ac,signals=sg)
for m,en in [(24,(1.0,)*4+(0.0,)*60),(24,(1.0,)*2+(0.0,)*30),(8,(3.,1.,0.,0.,0.,0.,0.,0.)),(512,(1.0,)+(0.0,)*20),(16,(5.,)+(0.1,)*30),(24,(4.,3.,2.,1.,1.,1.,.5,0.)),(4,(1.0,)*3),(100,(1.0,)*200+(0.0,)*100),(8,(1.0,)*6+(0.0,)*100)]:
    law=_lookup(m,en); act=sum(e>0 for e in en); rate=1.0/m+1.0/act
    run_steps(f"({m},{len(en)})", f"lookup active={act}", law, [fac]+bal[:2]+bal[2:], 100, lambda nm: rate, lambda nm:"1/m+1/active")
for (m,n,K) in [(48,64,32),(512,8,16),(8,512,16),(16,16,1),(16,16,8),(32,48,4),(64,64,256)]:
    for pname,(rp,cp) in {"powerlaw":(np.arange(1,m+1.)**-1.0, np.arange(1,n+1.)**-1.0),
        "spike":(np.r_[100.0,np.ones(m-1)], np.r_[np.ones(n-1),100.0]),
        "zeros":(np.r_[np.ones(m//2),np.zeros(m-m//2)], np.r_[np.ones(n//2),np.zeros(n-n//2)]),
        "rowonly":(np.linspace(0.1,5,m),None),"colonly":(None,np.geomspace(0.05,5,n))}.items():
        try: go(m,n,K,f"probe {pname}",60,row_profile=rp,col_profile=cp)
        except Exception as e: print("ERROR",m,n,K,pname,type(e).__name__,str(e)[:200],flush=True)
