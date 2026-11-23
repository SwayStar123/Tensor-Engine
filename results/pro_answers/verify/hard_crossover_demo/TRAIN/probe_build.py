import time, sys
from common import *
w=int(sys.argv[1]); hd=int(sys.argv[2])
t=time.time()
cfg = cfg_for(w, -8, 1, 16, 256, hd)
model, groups, info = build(cfg)
print("build", w, time.time()-t, flush=True)
for g in groups:
    p=g['params'][0]
    print(g['name'], tuple(p.shape), f"lr={g['lr']:.4e} eps={g['eps']:.3e} wd={g['weight_decay']:.4g} betas={g['betas']} std={p.float().std():.4g}")
import torch.nn.functional as F
for B in (8,16,32):
    x=torch.randint(0,50304,(B,SEQ))
    opt=torch.optim.AdamW(groups)
    ts=[]
    for i in range(3):
        t=time.time(); opt.zero_grad(); F.cross_entropy(model(x).flatten(0,1),x.flatten()).backward(); opt.step(); ts.append(time.time()-t)
    print("B",B,"step s",ts, flush=True)
