import json,os,re,subprocess,sys
sys.path.insert(0,'/home/user/Tensor-Engine')
from tensor_engine import claims as C
S='/tmp/claude-0/s/880879163064/scratchpad/'
idx=json.load(open(S+'idx.json'))
d=json.load(open('/home/user/Tensor-Engine/results/research/moment_calculus/slice1.json'))
R='/home/user/Tensor-Engine/'
out={}
areas={}
for c in d:
    a=c['area']
    if a not in areas:
        m=C.AREAS[a]
        pm=C.proof_module(a)
        areas[a]=dict(mod=m.__name__.rsplit('.',1)[-1],proof=pm)
    nm=c['name']+'_identity_holds'
    loc=idx.get(nm)
    gen=open(R+'formal/TensorEngine/Generated/'+a+'.lean',encoding='utf8').read().split('\n')
    gl=next((i+1 for i,l in enumerate(gen) if re.match(r'^def '+re.escape(c['name'])+r'_identity\b',l)),None)
    out[c['name']]=dict(loc=[(f.replace(R+'formal/TensorEngine/',''),s,e) for f,s,e in loc] if loc else None,gen=gl)
    # identity-sibling theorems total (all _holds for this claim)
    tot=0;n=0
    for k,v in idx.items():
        if k.startswith(c['name']+'_') and k.endswith('_holds'):
            rest=k[len(c['name'])+1:-6]
            for f,s,e in v:
                pass
json.dump(dict(claims=out,areas=areas),open(S+'meta.json','w'))
print(sum(1 for v in out.values() if v['loc'] is None),'unlocated')
print([k for k,v in out.items() if v['loc'] is None][:20])
print(sum(1 for v in out.values() if v['loc'] and len(v['loc'])>1),'multi')
