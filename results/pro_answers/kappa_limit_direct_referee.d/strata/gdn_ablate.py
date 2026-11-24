import sys, torch, math
sys.path.insert(0,'/home/user/Tensor-Engine'); torch.set_num_threads(1)
import torch.nn.functional as F
import experiments.models.llama as L
from tensor_engine.primitives.shortconv import short_conv
from tensor_engine.activations import bounded_decay
from tensor_engine.torch_ops import delta_rule
def fwd(self,z,vact,gact):
    batch, seq, _ = z.shape; shape=(batch,seq,self.heads,self.head_dim)
    q = F.normalize(F.silu(short_conv(self.wq(z).view(shape), self.q_conv)), dim=-1)
    k = F.normalize(F.silu(short_conv(self.wk(z).view(shape), self.k_conv)), dim=-1)
    v = vact(short_conv(self.wv(z).view(shape), self.v_conv))
    beta = torch.sigmoid(self.b_proj(z)); decay = bounded_decay(self.a_proj(z) + self.decay_bias)
    o = F.rms_norm(delta_rule(q, k, v, decay, beta), (self.head_dim,), eps=L.OUTPUT_NORM_EPS)
    gate = gact(self.g_proj(z)).view(shape)
    return self.wo((gate * o).reshape(batch, seq, -1))
for name,vact,gact in [('base',F.silu,torch.sigmoid),('v centred (no silu)',lambda x:x,torch.sigmoid),('gate centred (sigmoid-1/2)',F.silu,lambda x:torch.sigmoid(x)-.5)]:
    r=[]
    for s in range(8):
        torch.manual_seed(s); b=L.DeltaMixer(1024,8,'gdn',False).double()
        for mod in b.modules():
            if isinstance(mod,torch.nn.Linear): torch.nn.init.normal_(mod.weight,0,1/math.sqrt(mod.in_features))
        x=F.rms_norm(torch.randn(2,32,1024,dtype=torch.float64),(1024,))
        with torch.no_grad(): y=fwd(b,x,vact,gact)
        r.append(((y[0]@y[1].T/1024).mean().item(),((y[0]*y[0]).sum(-1)/1024).mean().item()))
    m=sum(a for a,_ in r)/8; se=(sum((a-m)**2 for a,_ in r)/56)**.5
    print(name,'cross %.5f +- %.5f diag %.4f'%(m,se,sum(d for _,d in r)/8),flush=True)
