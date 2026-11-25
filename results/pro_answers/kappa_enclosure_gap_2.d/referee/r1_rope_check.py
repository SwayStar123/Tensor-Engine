"""Re-review: does the reference `ld.heads` rotate by row index (so that RoPE cancels)?  Independent of refnum's scripts:
A from ld.heads against the referee's own weights with (i) no RoPE, (ii) RoPE by in-row position."""
import importlib.util
import math
import pathlib
import sys

import torch

torch.set_num_threads(1)
HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import ref_common as rc  # noqa: E402

spec = importlib.util.spec_from_file_location("ld", HERE.parent / "refnum" / "ld.py")
ld = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ld)
P, T, D = ld.P, ld.T, ld.HEAD
c = rc.rand_corr(T, torch.Generator().manual_seed(1), mix=0.5)
a, q, k, qn, kn = ld.heads(c, 3, torch.Generator().manual_seed(2), torch.float64)   # a [g, h, row, t, s]; q [g, row, pos, h, c]
print("shape passed to rotary:", tuple(q.shape), "-> torch_ops.rope uses x.shape[1] =", q.shape[1], "as the sequence length")
R = rc.rope_mats(P, D)[:P]
mask = torch.ones(P, P, dtype=torch.bool).tril()


def weights(rot):
    out = torch.zeros_like(a)
    for g in range(a.shape[0]):
        for row in range(2):
            kk = k[g, row, :, 0]
            kh = math.sqrt(D) * kk / kk.norm(dim=-1, keepdim=True)
            if rot:
                kh = torch.einsum('tij,tj->ti', R, kh)
            for h in range(4):
                qq = q[g, row, :, h]
                qh = math.sqrt(D) * qq / qq.norm(dim=-1, keepdim=True)
                if rot:
                    qh = torch.einsum('tij,tj->ti', R, qh)
                s = (qh @ kh.T) / math.sqrt(D)
                out[g, h, row] = s.masked_fill(~mask, -math.inf).softmax(-1)
    return out


print(f"max |A_ld - A(no RoPE)|          = {(a - weights(False)).abs().max().item():.2e}")
print(f"max |A_ld - A(RoPE by position)| = {(a - weights(True)).abs().max().item():.2e}")
# what rotation did ld apply?  qn against the normalised q, per row
qh = q * (D ** 0.5 / q.norm(dim=-1, keepdim=True))
for row in range(2):
    ang = None
    x, y = qh[0, row, :, 0], qn[0, row, :, 0]
    cosang = (x[:, 0] * y[:, 0] + x[:, D // 2] * y[:, D // 2]) / (x[:, 0]**2 + x[:, D // 2]**2)
    print(f"row {row}: cos of the rotation angle of feature pair 0 at positions 0, 1, 5, 31: "
          f"{[round(cosang[t].item(), 6) for t in (0, 1, 5, 31)]}   (cos 1 = {math.cos(1.0):.6f})")
