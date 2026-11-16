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
