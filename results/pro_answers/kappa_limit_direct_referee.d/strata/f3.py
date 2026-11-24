import sys, torch, math
sys.path.insert(0,'/home/user/Tensor-Engine'); torch.set_num_threads(1)
from experiments.models.llama import Llama
K=50304; P=32
H=sum(1/i for i in range(1,K+1)); zipf=torch.tensor([1/(i*H) for i in range(1,K+1)],dtype=torch.float64)
def feats(w,seed,shared):
    torch.manual_seed(seed)
    m=Llama(w,2,64,P,head_dim=8).double()
    g=torch.Generator().manual_seed(500+seed)
    while True:
        s=torch.randint(0,K,(P,),generator=g); h=torch.randint(0,K,(P,),generator=g)
        if not set(s.tolist())&set(h.tolist()): break
    if shared: h[20]=s[10]
    u,inv=torch.unique(torch.stack((s,h)),return_inverse=True)
    m.tok=torch.nn.Embedding(len(u),w).double()
    cap={}
    m.norm.register_forward_hook(lambda mod,i,o: cap.__setitem__('z',o.detach()))
    with torch.no_grad(): m(inv)
    y=torch.multinomial(zipf,P,True,generator=g)
    return cap['z'][0],cap['z'][1],y
def b_of(w,seed,shared):
    xs,xh,y=feats(w,seed,shared)
    torch.manual_seed(10**6+seed)
    W=torch.randn(K,w,dtype=torch.float64)/math.sqrt(w)
    G=((W.mean(0)[None]-W[y])*xs).sum(0)/P
    dg=-torch.sign(G)
    F=(xh*dg)@W.T          # held x K: fdot
    b=(F.pow(2).sum(1)/K-F.sum(1).pow(2)/K**2).mean().item()
    D=len(torch.unique(y))
    main=(K-1-D)/K*((dg**2*xh**2).sum(1)/w).mean().item()
    Kaa=(xh**2).mean(1).mean().item()
    return b,main,D,Kaa
bound=lambda D:(512/math.pi)*(1+D/K)/((1-D/K)*K)
if __name__=="__main__":
  for w in map(int,sys.argv[1].split(',')):
    for shared in (False,True):
        rs=[b_of(w,s,shared) for s in range(int(sys.argv[2]))]
        rel=[(b-m) for b,m,D,_ in rs]
        print('w',w,'shared',shared,'b-main per seed:',' '.join('%+.2e'%r for r in rel),'| max bound %.2e'%max(bound(D) for *_,D,_ in rs),'| Kaa %.6f'%rs[0][3],'| centre (K-1-D)/K example %.6f b %.6f'%((K-1-rs[0][2])/K,rs[0][0]),flush=True)
