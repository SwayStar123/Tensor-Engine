import torch, traceback
from tensor_engine import structural as S
ones = lambda *s: torch.ones(*s, dtype=torch.bool)

def check(name, fn, specs, demanded, points=20):
    try:
        ins, _ = S.gradients(fn, specs, None, demanded)
    except Exception as e:
        print(f"{name}: raised {type(e).__name__}: {str(e)[:120]}"); return
    bad = 0
    for seed in range(points):
        xs = [S.generic(s, f, 7919*(seed+1)+k)[0].requires_grad_() for k,(s,f) in enumerate(specs)]
        out = fn(xs, None)
        g = torch.randn(out.shape, dtype=torch.float64) * demanded
        gr = torch.autograd.grad(out, xs, g, allow_unused=True)
        for grad, v in zip(gr, ins):
            if grad is not None:
                bad += int((grad[v.zero] != 0).sum())
    print(f"{name}: zero={[int(v.zero.sum()) for v in ins]} nonzero={[int(v.nonzero.sum()) for v in ins]} UNSOUND entries={bad}")

# 1. scatter with reduce='multiply' at a fixed index
idx = torch.tensor([0,1,2,3])
check("scatter reduce=multiply", lambda xs,w: torch.ones(4,dtype=torch.float64).scatter(0, idx, xs[0], reduce="multiply") * 1, [((4,),None)], ones(4))
check("scatter_reduce prod", lambda xs,w: torch.ones(4,dtype=torch.float64).scatter_reduce(0, idx, xs[0], "prod"), [((4,),None)], ones(4))
check("index_put accumulate", lambda xs,w: torch.zeros(4,dtype=torch.float64).index_put((idx,), xs[0], accumulate=True), [((4,),None)], ones(4))
# 2. out= write leaves stale value numbers
def outwrite(xs,w):
    x = xs[0]*1
    a = x.clone()
    torch.mul(xs[1].detach().view(2,2), 1, out=a.view(2,2))
    return (a - x) * xs[1]
check("out= stale number", outwrite, [((4,),None),((4,),None)], ones(4))
def outwrite2(xs,w):
    x = xs[0]*1
    a = x.detach().clone()
    b = x.detach().clone()
    torch.add(b.view(2,2), 1.0, out=b.view(2,2))
    return x * (a - b)
check("out= stale number 2", outwrite2, [((4,),None)], ones(4))
# 3. numpy read of a fixed-mask storage written later
# 4. masked_fill / where with varying cond
check("where varying cond", lambda xs,w: torch.where(xs[0]>0, xs[1], 0.0), [((4,),None),((4,),None)], ones(4))
# 5. padding_idx embedding with varying ids? ids are ints; embedding forward with fixed ids
ids = torch.tensor([0,1,1,3])
check("embedding padding_idx", lambda xs,w: torch.nn.functional.embedding(ids, xs[0], padding_idx=1), [((5,3),None)], ones(4,3))
# 6. sum then divide by itself (algebraic) 
check("x/x.sum over one", lambda xs,w: xs[0]/xs[0].sum(0,keepdim=True), [((1,3),None)], ones(1,3))
# 7. in-place relu on view
def ip(xs,w):
    a = xs[0]*1
    a[:2].relu_()
    return a
check("inplace relu view", ip, [((4,),None)], ones(4))
# 8. dropout
check("dropout", lambda xs,w: torch.nn.functional.dropout(xs[0], 0.5, True), [((8,),None)], ones(8))
# 9. a fixed zero buffer multiplied, then nan_to_num
check("0*inf->nan_to_num", lambda xs,w: torch.nan_to_num(torch.zeros(4,dtype=torch.float64) * (xs[0]*1e308*1e308)), [((4,),None)], ones(4))
# 10. clamp with a fixed min==max
check("clamp(min=max)", lambda xs,w: xs[0].clamp(0.5,0.5)*xs[0], [((4,),None)], ones(4))
# 11. copysign / sign
check("sign", lambda xs,w: torch.sign(xs[0]) * xs[0], [((4,),None)], ones(4))
# 12. x - x.detach() (STE)
check("x - x.detach()", lambda xs,w: xs[0] - xs[0].detach(), [((4,),None)], ones(4))
check("x.detach() - x", lambda xs,w: (xs[0].detach() - xs[0]) , [((4,),None)], ones(4))
check("ste round", lambda xs,w: xs[0] + (xs[0].round() - xs[0]).detach() , [((4,),None)], ones(4))
check("x/x.detach()", lambda xs,w: xs[0] / xs[0].detach(), [((4,),None)], ones(4))
