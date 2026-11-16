import sys; sys.path.insert(0, 'breakit')
from common import *
check("x - x.data", lambda xs,w: xs[0] - xs[0].data, [((4,),None)], ones(4))
check("x - x.detach().clone()", lambda xs,w: xs[0] - xs[0].detach().clone(), [((4,),None)], ones(4))
def nograd(xs,w):
    with torch.no_grad():
        y = xs[0].view(4)
    return xs[0] - y
check("x - no_grad view", nograd, [((4,),None)], ones(4))
check("STE scale x*(x.detach()/x.detach())", lambda xs,w: xs[0]*xs[1] / (xs[1].detach()), [((4,),None),((4,),None)], ones(4))
# grad-reversal style: custom autograd Function
class Rev(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x): return x.view_as(x)
    @staticmethod
    def backward(ctx, g): return -g
check("x + Rev(x) (value 2x, grad 0)", lambda xs,w: xs[0] + Rev.apply(xs[0]), [((4,),None)], ones(4))
class Ident(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x): return x.clone()
    @staticmethod
    def backward(ctx, g): return 2*g
check("x - Ident(x) (value 0, grad -1)", lambda xs,w: xs[0] - Ident.apply(xs[0]), [((4,),None)], ones(4))
# checkpointing recomputation
import torch.utils.checkpoint as cp
check("checkpoint", lambda xs,w: cp.checkpoint(lambda a: a.relu()*2, xs[0], use_reentrant=False), [((4,),None)], ones(4))
