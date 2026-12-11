import json,re,sys
cl=json.load(open('slice4.json')); sp=json.load(open('scratch/spans4.json'))
areas=sys.argv[1:]
for c in cl:
    if c['area'] not in areas: continue
    s=sp[c['name']]['identity'][0]
    lean=re.sub(r'\s+',' ',c['lean']).strip()
    st=re.sub(r'\s+',' ',c['statement'])
    print(f"## {c['name']} [{c['area']}] span={s[2]-s[1]+1} act={c['activation']} ev={c['evaluator']} b={c['bounds'][7:]}\nL: {lean[:int(450)]}\nS: {st[:200]}\n")
