import sys, torch
sys.path.insert(0,'/home/user/Tensor-Engine'); torch.set_num_threads(1)
import torch.nn.functional as F
from experiments.models.llama import Llama, DeltaMixer
import experiments.models.llama as L
cap={}
orig=L.delta_rule
def spy(q,k,v,decay,beta):
    cap['q'],cap['k'],cap['v']=q,k,v; o=orig(q,k,v,decay,beta); cap['o']=o; return o
L.delta_rule=spy
torch.manual_seed(0)
m=Llama(1024,1,64,32,head_dim=8,mixers=("gdn",))
x=torch.randn(2,32,1024)
mix=m.blocks[0].mixer
with torch.no_grad():
    y=mix(F.rms_norm(x,(1024,)))
for k in 'qkvo':
    t=cap[k]; print(k,'mean',t.mean().item(),'rms',t.pow(2).mean().sqrt().item(), 'cross', (t[0].reshape(32,-1)@t[1].reshape(32,-1).T/t[0].reshape(32,-1).shape[1]).mean().item())
o=F.rms_norm(cap['o'],(8,),eps=1e-6); print('onorm mean',o.mean().item())
