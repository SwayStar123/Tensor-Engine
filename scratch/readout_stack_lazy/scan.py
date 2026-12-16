import sys, time, pickle; sys.path.insert(0,'/home/user/Tensor-Engine')
import torch; torch.set_num_threads(3)
from dataclasses import replace
from fractions import Fraction
import numpy as np
from tensor_engine import SGD, derive_for, parameterize, validate
from tensor_engine.model_zoo.models import readout_into_stack
RATES = {"depth": Fraction(1), "outer": Fraction(1)}
BASE = {"a": 32, "b": 32, "f": 32, "in": 32, "out": 32}; DEPTH = {"mid": 2}
ray = readout_into_stack().along(RATES, axis="t")
A = derive_for(ray, SGD, init_independent_of=("depth",))
B = derive_for(ray, SGD, replace(A.assumptions, desiderata=("nondegenerate",)))
STEPS=(1,2,4,8,16,32,64,128,256,512)
if __name__=="__main__":
    arms={"A":A,"B":B}
    for lr in (0.01,0.03,0.1,0.3,1.0,3.0):
        for n,d in arms.items():
            t=time.time()
            try:
                r=validate.measure(ray,SGD,"t",(1,),BASE,DEPTH,batch=8,seq=1,seeds=2,base_lr=lr,derivation=d,step=STEPS)
            except Exception as e:
                print(n,lr,"ERR",repr(e)[:200],flush=True); continue
            if lr==0.01 and n=="A": print(sorted(r[1][3][1].keys()) if False else sorted(r[1][2][1].keys()),flush=True)
            for s in (1,16,128,512):
                if s not in r: print(n,lr,s,"missing"); continue
                dt=r[s][2][1]
                f=lambda k: float(np.mean(dt[k]))
                print(n,lr,s,"logits fwd",f(("forward","logits")) if ("forward","logits") in dt else None,"stream",f(("forward","mid")),"dmid.down",f(("delta","mid.down")),"dW_out",f(("delta","W_out")) if ("delta","W_out") in dt else None,flush=True)
            print(n,lr,"time",time.time()-t,flush=True)
