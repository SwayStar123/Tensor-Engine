import json,re,glob,os,subprocess,sys
sys.path.insert(0,'.')
import tensor_engine.claims as C
R='results/research/moment_calculus/'
cl=json.load(open(R+'slice4.json'))
files=glob.glob('formal/TensorEngine/**/*.lean',recursive=True)
files=[f for f in files if '/Generated/' not in f and '/Axioms/' not in f]
cache={f:open(f).read().split('\n') for f in files}
top=re.compile(r'^(theorem|lemma|def|private|protected|noncomputable|namespace|end |end$|section|open|/--|/-!|@\[|instance|abbrev|example|set_option|variable|axiom|structure|inductive|class|import|attribute|macro|syntax|local |scoped|universe|mutual|omit|include|unsafe|partial|opaque|deriving|termination)')
def span(name):
    pat=re.compile(r'^(?:private\s+)?(?:theorem|lemma)\s+(?:TensorEngine\.)?'+re.escape(name)+r'(?:\s|$|:)')
    out=[]
    for f,ls in cache.items():
        for i,l in enumerate(ls):
            if pat.match(l):
                j=i+1
                while j<len(ls) and not top.match(ls[j]): j+=1
                while ls[j-1].strip()=='' : j-=1
                out.append((f,i+1,j))
    return out
res={}
for c in cl:
    nm=c['name']; a=c['area']
    d={}
    for part in ['identity','scaling']:
        s=span(f'{nm}_{part}_holds'); d[part]=s
    res[nm]=d
json.dump(res,open(R+'scratch/spans4.json','w'))
miss=[n for n,d in res.items() if not d['identity']]
multi=[n for n,d in res.items() if len(d['identity'])>1]
print('missing identity',len(miss),miss[:20]); print('multi',multi)
# area stats
ar={}
for a in sorted({c['area'] for c in cl}):
    pm=C.proof_module(a).replace('.','/')
    base='formal/TensorEngine/Proofs/'+pm
    fs=[base+'.lean']+sorted(glob.glob(base+'/**/*.lean',recursive=True))
    fs=[f for f in fs if os.path.exists(f)]
    n=sum(len(open(f).read().split('\n'))-1 for f in fs)
    mod=C.AREAS[a].__name__.rsplit('.',1)[-1]
    py=len(open(f'tensor_engine/claims/{mod}.py').read().split('\n'))-1
    ar[a]=dict(proof_module=pm,files=len(fs),proof_lines=n,py=mod+'.py',py_lines=py,nclaims_total=len(C.AREAS[a].CLAIMS))
json.dump(ar,open(R+'scratch/area4.json','w'),indent=1)
for a,v in ar.items(): print(a,v)
