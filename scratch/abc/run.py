from common import *
import torch.nn.functional as Fn
regime=sys.argv[1]; lr=float(sys.argv[2]); arms=sys.argv[3].split(","); S=int(sys.argv[4]) if len(sys.argv)>4 else 6
RATIOS=tuple(int(x) for x in (sys.argv[5] if len(sys.argv)>5 else "1,2,4,8,16,32").split(","))
STEPS=(1,2,4,8,16,32,64,128,256,512)
validate.first_step_rows=lambda step,positions,axis: positions.get(axis)==0   # own/update rows at every measured step
RUNS=[]
_GM=validate.GraphModel
class GM(_GM):
    def __init__(s,*a,**k): RUNS.append([]); super().__init__(*a,**k)
validate.GraphModel=GM
_ml=validate.mean_loss
def ml(graph,logits,targets,batch,ratios=None):
    out=_ml(graph,logits,targets,batch,ratios)
    if out.dtype==torch.float32:
        y=logits[0]; C=y.shape[-1]
        RUNS[-1].append((float(Fn.cross_entropy(y.detach().reshape(-1,C).double(),targets.reshape(-1))),float(out)))
    return out
validate.mean_loss=ml
if regime=="fixed":
    _cache={}
    _oi=validate._inputs
    def fixed_inputs(graph, shape, batch, T):
        k=("in",torch.initial_seed(),repr(shape.ratios),batch,T)
        if k not in _cache: _cache[k]=_oi(graph,shape,batch,T)
        return {n:x.clone() for n,x in _cache[k].items()}
    class P:
        def __getattr__(s,n): return getattr(torch,n)
        def randint(s,low,high,size,*a,**kw):
            k=("cl",torch.initial_seed(),low,high,tuple(size))
            if k not in _cache: _cache[k]=torch.randint(low,high,size,*a,**kw)
            return _cache[k].clone()
    validate._inputs=fixed_inputs; validate.torch=P()
import os
for arm in arms:
    if os.path.exists(f"{regime}_{arm}_{lr}.pkl"): continue
    t=time.time(); RUNS.clear()
    if regime=="fixed": _cache.clear()
    r=validate.measure(ray,SGD,"t",RATIOS,BASE,DEPTH,batch=8,seq=1,seeds=S,base_lr=lr,derivation=deriv(),edit_rules=mk_edit(arm),step=STEPS)
    runs=[x for x in RUNS if x]
    assert len(runs)==len(RATIOS)*S,(len(runs),len(RATIOS)*S)
    loss={ra:np.array(runs[i*S:(i+1)*S]) for i,ra in enumerate(RATIOS)}   # (seed, step, [CE, seeded])
    pickle.dump(dict(data={s:r[s][2] for s in r},loss=loss),open(f"{regime}_{arm}_{lr}.pkl","wb"))
    print(regime,arm,lr,"done",time.time()-t,flush=True)
