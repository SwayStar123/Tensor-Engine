import mc_normalised_lib as L
from mc_normalised_lib import *
from mc_normalised_lib import _law, _monte_carlo, _executed
import numpy as np
for (m,n) in [(16,16),(64,48),(512,8)]:
    rp=np.r_[100.0,np.ones(m-1)]; cp=np.r_[np.ones(n-1),100.0]
    for K in (1,):
        law=_law(m,n,K,row_profile=rp,col_profile=cp)
        for mom in ("rows","columns"):
            tr=Elementwise(moment=mom); st=tr.first_step(law,BETAS)
            mean,se=_monte_carlo(law,_executed(tr),300,seed=3)
            check(f"{mom} gain",f"({m},{n},K{K})","probe spike",0.0,"exact",st.gain,mean[0],se[0])
law=_law(16,16,1,row_profile=np.r_[100.0,np.ones(15)]); 
print("gain with spike profile vs flat:",Elementwise(moment="rows").first_step(law,BETAS).gain, Elementwise(moment="rows").first_step(_law(16,16,1),BETAS).gain)
