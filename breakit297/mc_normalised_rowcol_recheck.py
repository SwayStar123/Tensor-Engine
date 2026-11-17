import mc_normalised_lib as L
from mc_normalised_lib import *
from mc_normalised_lib import _law, _monte_carlo, _executed
t=[("rows",Elementwise(moment="rows")),("columns",Elementwise(moment="columns"))]
for (m,n,K) in [(64,4,64),(16,32,640)]:
    law=_law(m,n,K)
    for name,tr in t:
        st=tr.first_step(law,BETAS)
        for seed in (1,2):
            mean,se=_monte_carlo(law,_executed(tr),400,seed=seed)
            check(f"{name} gain seed{seed}",f"({m},{n},K{K})","flat iid",0.0,"exact",st.gain,mean[0],se[0])
