import sys,time,pickle; sys.path.insert(0,'/tmp/claude-0/s/754469149382/scratchpad/lazy')
from scan import *
lr=float(sys.argv[1]); ratios=tuple(int(x) for x in sys.argv[2].split(",")); S=int(sys.argv[3])
for n,d in (("A",A),("B",B)):
    t=time.time()
    r=validate.measure(ray,SGD,"t",ratios,BASE,DEPTH,batch=8,seq=1,seeds=S,base_lr=lr,derivation=d,step=STEPS)
    out={s:r[s][2] for s in r}
    pickle.dump(out,open(f"{sys.argv[4]}_{n}_{lr}.pkl","wb"))
    print(n,lr,"done",time.time()-t,flush=True)
    if n=="A":
        print(sorted(out[1][1].keys()),flush=True)
