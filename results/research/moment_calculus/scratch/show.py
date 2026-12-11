import json,re,sys
d=json.load(open('/home/user/Tensor-Engine/results/research/moment_calculus/slice1.json'))
for a in sys.argv[1:]:
    c=d[int(a)]
    print('#',a,c['name']);print(re.sub(r'\s+',' ',c['lean']).strip()[:int(1200)]);print()
