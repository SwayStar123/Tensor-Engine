import json,sys,collections,statistics,re,os
sys.path.insert(0,'results/research/moment_calculus/scratch')
from load4 import load
R='results/research/moment_calculus/'
cl=json.load(open(R+'slice4.json')); sp=json.load(open(R+'scratch/spans4.json'))
ar=json.load(open(R+'scratch/area4.json')); gen=json.load(open(R+'scratch/gen4.json'))
cls=load()
rows=[]
for c in cl:
    n=c['name']; _,k,s,md,proc,why=cls[n]
    ids=sp[n]['identity']; scs=sp[n]['scaling']
    f,a,b=ids[0]; f=f.replace('formal/TensorEngine/','')
    span=f"{f}:{a}-{b}"; il=b-a+1
    sl=0; ss=''
    if scs:
        f2,a2,b2=scs[0]; sl=b2-a2+1; ss=f"{f2.replace('formal/TensorEngine/','')}:{a2}-{b2}"
    rows.append(dict(name=n,area=c['area'],kind=k,sec=s,md=md,proc=proc,why=why,span=span,il=il,sl=sl,ss=ss,lean=c['lean']))
with open(R+'census4.tsv','w') as f:
    f.write('name\tarea\tKIND\tsecondary\tMOMENT_DECIDABLE\tPROCEDURE\tproof_file:line_span(identity)\treason\tidentity_proof_lines\tscaling_proof_span\tscaling_proof_lines\n')
    for r in rows:
        f.write('\t'.join([r['name'],r['area'],r['kind'],r['sec'],r['md'],r['proc'],r['span'],r['why'],str(r['il']),r['ss'],str(r['sl'])])+'\n')
json.dump(rows,open(R+'scratch/rows4.json','w'))
print(len(rows))
