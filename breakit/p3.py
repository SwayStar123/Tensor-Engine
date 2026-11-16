import sys; sys.path.insert(0, 'breakit')
from common import *
import torch
def fz(shape, idx):
    f = torch.full(shape, float('nan'), dtype=torch.float64); f[idx] = 0; return f
for d in [ones(6), torch.tensor([False]*5+[True])]:
    try:
        ins,_ = S.gradients(lambda xs,w: xs[0].cumprod(0), [((6,), fz((6,), 2))], None, d)
        print("cumprod demand", d.int().tolist(), "zero", ins[0].zero.int().tolist(), "nonzero", ins[0].nonzero.int().tolist())
    except Exception as e: print(type(e).__name__, e)
ins,_ = S.gradients(lambda xs,w: xs[0].cumprod(0), [((6,), None)], None, ones(6))
print("cumprod varying", ins[0].zero.int().tolist(), ins[0].nonzero.int().tolist())
