import sys,time,pickle; sys.path.insert(0,'/tmp/claude-0/s/754469149382/scratchpad/lazy')
from scan import *
import torch
_cache={}
_orig_inputs=validate._inputs
def fixed_inputs(graph, shape, batch, T):
    k=("in",torch.initial_seed(),repr(shape.ratios),batch,T)
    if k not in _cache: _cache[k]=_orig_inputs(graph,shape,batch,T)
    return {n:x.clone() for n,x in _cache[k].items()}
class P:
    def __getattr__(s,n): return getattr(torch,n)
    def randint(s,low,high,size,*a,**kw):
        k=("cl",torch.initial_seed(),low,high,tuple(size))
        if k not in _cache: _cache[k]=torch.randint(low,high,size,*a,**kw)
        return _cache[k].clone()
validate._inputs=fixed_inputs; validate.torch=P()
lr=float(sys.argv[1]); ratios=tuple(int(x) for x in sys.argv[2].split(",")); S=int(sys.argv[3])
for n,d in (("A",A),("B",B)):
    t=time.time(); _cache.clear()
    r=validate.measure(ray,SGD,"t",ratios,BASE,DEPTH,batch=8,seq=1,seeds=S,base_lr=lr,derivation=d,step=STEPS)
    pickle.dump({s:r[s][2] for s in r},open(f"{sys.argv[4]}_{n}_{lr}.pkl","wb"))
    print(n,lr,"done",time.time()-t,flush=True)
