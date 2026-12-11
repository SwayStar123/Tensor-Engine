import json,re,glob,os,sys
sys.path.insert(0,'.')
import tensor_engine.claims as C
R='results/research/moment_calculus/'
d=json.load(open(R+'slice3.json'))
declre=re.compile(r'^ ?(?:@\[[^\]]*\]\s*)?(?:private |protected |noncomputable |unsafe |partial )*(theorem|lemma|def|abbrev|instance|structure|inductive|class|axiom|opaque|example|namespace|end|section|open|variable|set_option|macro|syntax|notation|local|attribute|universe|#)\b|^/--|^/-!|^@\[|^--')
files=glob.glob('formal/TensorEngine/**/*.lean',recursive=True)
idx={}  # name -> (file,start,end)
for f in files:
    if '/Generated/' in f: continue
    L=open(f,encoding='utf8').read().split('\n')
    starts=[i for i,l in enumerate(L) if declre.match(l)]
    for k,i in enumerate(starts):
        m=re.match(r'^ ?(?:@\[[^\]]*\]\s*)?(?:private |protected |noncomputable )*(?:theorem|lemma)\s+([\w.\'!?]+)',L[i])
        if not m: continue
        # end: next start whose line is a decl, skipping the attribute line merges
        e=len(L)
        for j in range(i+1,len(L)):
            if declre.match(L[j]): e=j;break
        # trim trailing blank
        while e>i+1 and L[e-1].strip()=='' : e-=1
        idx.setdefault(m.group(1),[]).append((f,i+1,e))
def loc(n):
    for cand in (n,'TensorEngine.'+n):
        if cand in idx: return idx[cand]
    # namespaced
    r=[v for k,v in idx.items() if k.endswith('.'+n)]
    return r[0] if r else None
out={}
for x in d:
    a=C.AREAS[x['area']]
    cl=[c for c in a.CLAIMS if c.name==x['name']][0]
    th=cl.theorems()
    parts=[]
    for t in th:
        l=loc(t)
        parts.append((t,l[0] if l else None))
    out[x['name']]=parts
json.dump(out,open(R+'scratch/proofs3.json','w'))
miss=[(n,t) for n,p in out.items() for t,l in p if l is None]
print(len(miss),miss[:20])
