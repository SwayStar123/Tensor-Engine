import json, re, sys, os, glob, collections, subprocess
sys.path.insert(0,'.')
exec(open('results/research/moment_calculus/scratch/cls2.py').read())
from tensor_engine import claims
exec(open('results/research/moment_calculus/scratch/spans2.py').read().split("gen = {}")[0])  # reuse idx/span/lines
data = json.load(open('results/research/moment_calculus/slice2.json'))
spans = json.load(open('results/research/moment_calculus/scratch/spans2.json'))
TOK = re.compile(r"[A-Za-z_][A-Za-z0-9_.']*")
def callee_lines(f, a, b, selfname):
    body = '\n'.join(lines('formal/TensorEngine/'+f)[a-1:b]) if not f.startswith('formal') else ''
    seen=set(); tot=0
    for t in set(TOK.findall(body)):
        short=t.split('.')[-1]
        if short==selfname or short in seen: continue
        locs=idx.get(short,[])
        if len(locs)==1:
            seen.add(short); ff,n=locs[0]; x,y=span(ff,n); tot+=y-x+1
    return tot, len(seen)
rows=[]
for (i,name,area,main,other) in spans:
    kind,sec,md,proc,why=C[i]
    f,a,b=main
    cl,ncal=callee_lines('formal/TensorEngine/'+f if False else f,a,b,name+'_identity_holds') if False else (0,0)
    rows.append((i,name,area,main,other))
# callee lines need correct path root
def body_of(f,a,b): return '\n'.join(lines('formal/TensorEngine/'+f)[a-1:b])
out=[]
for (i,name,area,main,other) in spans:
    kind,sec,md,proc,why=C[i]
    f,a,b=main
    body=body_of(f,a,b); seen=set(); tot=0
    for t in set(TOK.findall(body)):
        short=t.split('.')[-1]
        if short==name+'_identity_holds' or short in seen: continue
        locs=idx.get(short,[])
        if len(locs)==1:
            seen.add(short); ff,n=locs[0]; x,y=span(ff,n); tot+=y-x+1
    extra=';'.join(f"{t.replace(name+'_','')}@{v[0]}:{v[1]}-{v[2]}" for t,v in other if v)
    out.append(dict(i=i,name=name,area=area,kind=kind,sec=sec,md=md,proc=proc,why=why,file=f,a=a,b=b,n=b-a+1,callee=tot,ncallee=len(seen),extra=extra))
json.dump(out,open('results/research/moment_calculus/scratch/census2_rows.json','w'))
with open('results/research/moment_calculus/census2.tsv','w') as fo:
    fo.write('\t'.join(['name','area','KIND','secondary_kinds','MOMENT_DECIDABLE','PROCEDURE','proof_file:line_span','one_line_reason','identity_thm_lines','direct_callee_lines_est','other_proof_theorems'])+'\n')
    for r in out:
        assert len(r['why'].split())<=15,(r['name'],len(r['why'].split()))
        fo.write('\t'.join([r['name'],r['area'],r['kind'],r['sec'],r['md'],r['proc'],f"{r['file']}:{r['a']}-{r['b']}",r['why'],str(r['n']),str(r['callee']),r['extra']])+'\n')
print(len(out))
