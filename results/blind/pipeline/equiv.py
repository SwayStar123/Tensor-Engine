"""The standalone model equals the repo's original: same named_parameters and shapes, same buffers, identical init under
one seed, identical outputs and gradients (atol 1e-6) at tiny sizes.  python equiv.py CASE [CASE ...]"""
import sys

import torch

from cases import CASES, standalone

torch.set_num_threads(4)
for name in sys.argv[1:]:
    case = CASES[name]
    module = standalone(case.file)
    for sizes in case.equiv_sizes:
        torch.manual_seed(0)
        a = case.original(**dict(sizes))
        torch.manual_seed(0)
        b = case.copy(module, **dict(sizes))
        na = [(n, tuple(p.shape)) for n, p in a.named_parameters()]
        nb = [(n, tuple(p.shape)) for n, p in b.named_parameters()]
        assert na == nb, set(na) ^ set(nb)
        assert [n for n, _ in a.named_buffers()] == [n for n, _ in b.named_buffers()]
        same_init = all(torch.equal(pa, pb) for pa, pb in zip(a.parameters(), b.parameters()))
        assert same_init, "inits differ under one seed"
        torch.manual_seed(1)
        inputs = case.example(a) if "vocab" not in sizes else (torch.randint(0, sizes["vocab"], (2, 16)),)
        ys = []
        for m in (a, b):
            m.zero_grad()
            y = m(*inputs)
            y.square().mean().backward()
            ys.append(y)
        assert torch.allclose(ys[0], ys[1], atol=1e-6, rtol=0), (ys[0] - ys[1]).abs().max()
        worst = 0.0
        for (n, pa), (_, pb) in zip(a.named_parameters(), b.named_parameters()):
            assert (pa.grad is None) == (pb.grad is None), n
            if pa.grad is not None:
                worst = max(worst, (pa.grad - pb.grad).abs().max().item())
                assert torch.allclose(pa.grad, pb.grad, atol=1e-6, rtol=0), (n, (pa.grad - pb.grad).abs().max())
        print(f"OK {name} {sizes}: {len(na)} params, same init, max |dy|={(ys[0] - ys[1]).abs().max().item():.2e}, "
              f"max |dgrad|={worst:.2e}, exact outputs={torch.equal(ys[0], ys[1])}")
