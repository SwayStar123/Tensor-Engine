import sys, torch, math
sys.path.insert(0,'/home/user/Tensor-Engine')
torch.set_num_threads(1)
from experiments.models.llama import Llama
K=50304; P=32
EMB=float(__import__('os').environ.get('EMB','1'))
def ids(gen, shared):
    while True:
        s=torch.randint(0,K,(P,),generator=gen); h=torch.randint(0,K,(P,),generator=gen)
        if len(set(s.tolist()))==P and len(set(h.tolist()))==P and not set(s.tolist())&set(h.tolist()): break
    if shared: h[20]=s[10]
    return torch.stack((s,h))
def run(mixers, width, depth, seed, shared):
    torch.manual_seed(seed)
    # small vocab table: only ids used matter; remap to local ids to save memory
    m=Llama(width, depth, 64, P, head_dim=8, mixers=mixers)
    m.tok=torch.nn.Embedding(K, width) if False else m.tok
    gen=torch.Generator().manual_seed(1000+seed)
    x=ids(gen,shared)
    uniq,inv=torch.unique(x,return_inverse=True)
    m.tok=torch.nn.Embedding(len(uniq),width)  # iid N(0,1) rows: same law as rows of a K-row table
    with torch.no_grad(): m.tok.weight.mul_(EMB)
    cap={}
    m.norm.register_forward_hook(lambda mod,i,o: cap.__setitem__('z',o.detach()))
    for b,blk in enumerate(m.blocks):
        blk.mixer.register_forward_hook(lambda mod,i,o,b=b: cap.__setitem__(f'mix{b}',o.detach()))
        if mixers[b%len(mixers)]!='attention':
            blk.mixer.wo.register_forward_hook(lambda mod,i,o,b=b: cap.__setitem__(f'pre{b}',i[0].detach()))
    with torch.no_grad(): m(inv)
    z=cap['z']; n=z.shape[-1]
    G=z[0]@z[1].T/n
    mask=torch.zeros(P,P,dtype=torch.bool); mask[10:,20:]=True; mask[10,20]=False
    out={'entry':G[10,20].item(),'down_mean':G[mask].mean().item(),'down_rms':G[mask].pow(2).mean().sqrt().item(),'zcross_rms':G.pow(2).mean().sqrt().item(),'zcross_mean':G.mean().item(),'diag':(z[1]*z[1]).sum(-1).div(n).mean().item()}
    for k,v in cap.items():
        if k.startswith('mix') or k.startswith('pre'):
            out[k+'_crossmean']=(v[0]@v[1].T/v.shape[-1]).mean().item()
            out[k+'_diag']=(v[1]*v[1]).sum(-1).div(v.shape[-1]).mean().item()
    return out
if __name__=='__main__':
    mixers=tuple(sys.argv[1].split(',')); depth=int(sys.argv[2])
    for width in map(int,sys.argv[3].split(',')):
        for shared in (False,True):
            rs=[run(mixers,width,depth,s,shared) for s in range(int(sys.argv[4]))]
            keys=rs[0].keys()
            print(mixers,'w',width,'shared',shared,' '.join(f"{k}={sum(r[k] for r in rs)/len(rs):+.4g}" for k in keys),flush=True)
