import json,sys,re
d=json.load(open('slice3.json'))
areas=sys.argv[1].split(','); L=int(sys.argv[2]); S=int(sys.argv[3])
for x in d:
    if x['area'] in areas:
        l=re.sub(r'\s+',' ',x['lean']); s=re.sub(r'\s+',' ',x['statement'])
        print(f"## {x['area']}/{x['name']} act={x['activation']} ev={x['evaluator']}\nS: {s[:S]}\nL: {l[:L]}\n")
