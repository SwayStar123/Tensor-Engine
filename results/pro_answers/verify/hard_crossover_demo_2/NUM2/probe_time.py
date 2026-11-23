import sys, time
sys.path.insert(0, "<scratch>/work/TRAIN")
from common import *
for w, hd in [(64,16),(256,16),(256,64)]:
    t=time.time(); cfg=cfg_for(w,-8.0,1,8,128,hd); m,g,i=build(cfg); tb=time.time()-t
    t=time.time(); cfg2=cfg_for(w,-7.0,1,8,128,hd); m2,g2,_=build(cfg2)
    same=all(torch.equal(a,b) for a,b in zip(m.state_dict().values(), m2.state_dict().values()))
    ratio=set(round(a["lr"]/b["lr"],9) for a,b in zip(g,g2))
    opt=torch.optim.AdamW(g); x,y=windows(np.random.default_rng(0),8)
    t=time.time()
    for _ in range(3):
        opt.zero_grad(); F.cross_entropy(m(x).flatten(0,1),y.flatten()).backward(); opt.step()
    print(w,hd,"build",round(tb,1),"same init",same,"lr ratios",ratio,"step",round((time.time()-t)/3,2), cfg.warmup_frac, cfg.final_lr_frac, cfg.ema_halflife, len(g), flush=True)
