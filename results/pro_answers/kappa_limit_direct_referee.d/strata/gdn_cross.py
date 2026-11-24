import sys, torch, math
sys.path.insert(0,'/home/user/Tensor-Engine'); torch.set_num_threads(1)
import torch.nn.functional as F
from experiments.models.llama import LlamaBlock
def run(mixer,w,seed,std_init):
    torch.manual_seed(seed)
    b=LlamaBlock(w,8,True,mixer).double()
    if std_init:
        for mod in b.modules():
            if isinstance(mod,torch.nn.Linear):
                torch.nn.init.normal_(mod.weight,0,1/math.sqrt(mod.in_features))
    x=torch.randn(2,32,w,dtype=torch.float64)   # Sigma=I within row, rows independent (id-disjoint)
    with torch.no_grad():
        y=b.mixer(F.rms_norm(x,(w,)))
    C=y[0]@y[1].T/w; D=(y[0]*y[0]).sum(-1)/w
    return C.mean().item(), D.mean().item()
for mixer in sys.argv[1].split(','):
  for std_init in (False,True):
    for w in (128,512,2048):
        S=int(sys.argv[2]); r=[run(mixer,w,s,std_init) for s in range(S)]
        cm=sum(a for a,_ in r)/S; se=(sum((a-cm)**2 for a,_ in r)/(S-1)/S)**.5
        print(mixer,'stdinit' if std_init else 'torchinit','w',w,'cross-row mean %.5f +- %.5f'%(cm,se),'diag %.4f'%(sum(d for _,d in r)/S),flush=True)
