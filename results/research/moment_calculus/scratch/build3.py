import json,re,collections,glob,os
R='results/research/moment_calculus/'
d=json.load(open(R+'slice3.json'))
pf=json.load(open(R+'scratch/proofs3.json'))
ar=json.load(open(R+'scratch/areas3.json'))
cls={}
for l in open(R+'scratch/census3_labels.txt'):
    p=l.rstrip('\n').split('|'); cls[p[0]]=p
rows=[]
for x in d:
    n=x['name']; _,kind,sec,md,proc,why=cls[n]
    spans=[];tot=0;ident=None
    for t,l in pf[n]:
        f,a,b=l; f=f.replace('formal/TensorEngine/','')
        spans.append(f"{f}:{a}-{b}"); tot+=b-a+1
        if ident is None: ident=b-a+1
    rows.append(dict(name=n,area=x['area'],kind=kind,sec=sec,md=md,proc=proc,why=why,spans=';'.join(spans),tot=tot,ident=ident,nthm=len(spans)))
with open(R+'census3.tsv','w') as f:
    f.write('name\tarea\tKIND\tsecondary\tMOMENT_DECIDABLE\tPROCEDURE\tproof_file:line_span(identity;other parts)\tproof_lines_all_parts\treason\n')
    for r in rows:
        f.write('\t'.join([r['name'],r['area'],r['kind'],r['sec'],r['md'],r['proc'],r['spans'],str(r['tot']),r['why']])+'\n')
json.dump(rows,open(R+'scratch/rows3.json','w'))
