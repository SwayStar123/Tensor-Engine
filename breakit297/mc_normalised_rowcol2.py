import mc_normalised_lib as L
from mc_normalised_lib import *
from mc_normalised_lib import _law, _lookup, _sample, _monte_carlo, _executed, _action
import sys
t = [('rows', Elementwise(moment='rows')), ('columns', Elementwise(moment='columns'))]

for (m,n,K,b,rho,ac,sg) in [(64,48,16,4,0.99,0.9,0.99),(48,64,32,2,0.95,0.5,0.95),(8,512,64,4,0.9,0.5,0.9),(512,8,64,4,0.9,0.5,0.9),(64,64,8,2,0.5,0.9,0.5),(32,32,64,64,0.9,0,0.9),(32,32,64,1,0.9,0,0.9),(16,16,4,4,0.8,0.5,0.8),(64,48,3,1,0.9,0,0.9)]:
    try:
        law=_law(m,n,K,batch=b,rho=rho,across=ac,signals=sg)
        run_steps(f"({m},{n},K{K})", f"corr b{b} rho{rho} ac{ac} sg{sg}", law, t, 200, lambda nm:0.0, lambda nm:"exact")
    except Exception as e: print("ERROR corr",m,n,K,b,rho,ac,sg,type(e).__name__,str(e)[:100],flush=True)
# probe spectra
for (m,n,K) in [(48,64,32),(512,8,16),(8,512,16),(16,16,1),(16,16,2),(32,48,4),(64,64,256),(4,300,300)]:
    for pname,(rp,cp) in {"powerlaw":(np.arange(1,m+1.)**-1.0, np.arange(1,n+1.)**-1.0),
        "spike":(np.r_[100.0,np.ones(m-1)], np.r_[np.ones(n-1),100.0]),
        "zeros":(np.r_[np.ones(m//2),np.zeros(m-m//2)], np.r_[np.ones(n//2),np.zeros(n-n//2)]),
        "rowonly":(np.linspace(0.1,5,m),None),"colonly":(None,np.geomspace(0.05,5,n))}.items():
        try:
            law=_law(m,n,K,row_profile=rp,col_profile=cp)
        except Exception as e:
            print("ERROR build",m,n,K,pname,e); continue
        run_steps(f"({m},{n},K{K})", f"probe {pname}", law, t, 200, lambda nm:0.0, lambda nm:"exact")
# lookups
for m,en in [(24,(1.0,)*4+(0.0,)*60),(24,(1.0,)*2+(0.0,)*30),(8,(3.,1.,0.,0.,0.,0.,0.,0.)),(512,(1.0,)+(0.0,)*20),(16,(5.,)+(0.1,)*30),(24,(4.,3.,2.,1.,1.,1.,.5,0.)),(4,(1.0,)*3),(100,(1.0,)*200+(0.0,)*100)]:
    law=_lookup(m,en)
    run_steps(f"({m},{len(en)})", f"lookup active={sum(e>0 for e in en)}", law, t, 200, lambda nm:0.0, lambda nm:"exact")
