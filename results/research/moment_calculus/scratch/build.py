import json,re,collections
S='/tmp/claude-0/s/880879163064/scratchpad/'
OUT='/home/user/Tensor-Engine/results/research/moment_calculus/'
d=json.load(open(OUT+'slice1.json'))
meta=json.load(open(S+'meta.json'))['claims']
ast=json.load(open(S+'areastats.json'))
cls={}
for l in open(S+'cls_a.txt'):
    p=l.rstrip('\n').split('|',5)
    assert len(p)==6,l
    cls[int(p[0])]=p[1:]
assert sorted(cls)==list(range(356))
rows=[]
for i,c in enumerate(d):
    k,sec,md,pr,why=cls[i]
    loc=meta[c['name']]['loc'][0]
    span=f"{loc[0]}:{loc[1]}-{loc[2]}"
    n=loc[2]-loc[1]+1
    words=why.split()
    assert len(words)<=15,(i,why)
    rows.append(dict(i=i,name=c['name'],area=c['area'],kind=k,sec=sec,md=md,proc=pr,span=span,n=n,why=why,gen=meta[c['name']]['gen']))
with open(OUT+'census1.tsv','w') as f:
    f.write('name\tarea\tKIND\tsecondary\tMOMENT_DECIDABLE\tPROCEDURE\tproof_file:line_span\tproof_lines\treason\n')
    for r in rows:
        f.write('\t'.join([r['name'],r['area'],r['kind'],r['sec'] or '-',r['md'],r['proc'],r['span'],str(r['n']),r['why']])+'\n')
json.dump(rows,open(S+'rows.json','w'))
print(len(rows))
