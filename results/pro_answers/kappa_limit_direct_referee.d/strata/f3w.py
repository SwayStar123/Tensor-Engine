import sys, torch, math
sys.path.insert(0,'results/pro_answers/kappa_limit_direct_referee.d/strata'); torch.set_num_threads(1)
import f3
from f3 import feats, K, P
def run(w,seed,shared,draws):
    xs,xh,y=feats(w,seed,shared)
    D=len(torch.unique(y)); out=[]
    for d in range(draws):
        torch.manual_seed(7*10**6+d)
        W=torch.randn(K,w,dtype=torch.float64)/math.sqrt(w)
        G=((W.mean(0)[None]-W[y])*xs).sum(0)/P
        dg=-torch.sign(G); F=(xh*dg)@W.T
        b=(F.pow(2).sum(1)/K-F.sum(1).pow(2)/K**2).mean().item()
        main=(K-1-D)/K*((dg**2*xh**2).sum(1)/w).mean().item()
        out.append(b-main); del W,F
    m=sum(out)/draws; se=(sum((o-m)**2 for o in out)/(draws-1)/draws)**.5
    return m,se
for w in map(int,sys.argv[1].split(',')):
    for shared in (False,True):
        for seed in range(2):
            m,se=run(w,seed,shared,int(sys.argv[2]))
            print('w',w,'shared',shared,'trunk',seed,'E_W[b]-main = %+.2e +- %.1e'%(m,se),flush=True)
