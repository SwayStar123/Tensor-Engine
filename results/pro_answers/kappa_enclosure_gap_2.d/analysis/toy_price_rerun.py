"""Independent rerun (seed 1) of toy_price.py's case c0 = -0.5, d = 0.3, s = 0.5, whose (0,0) entry gave |z| = 2.8."""
import sys
import torch
sys.path.insert(0, __file__.rsplit('/', 1)[0])
import toy_price as t

torch.manual_seed(1)
print('\n'.join(t.run(-0.5, 0.3, 0.5, n_fd=1000000, n_ad=1000000)))
