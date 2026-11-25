"""Pass 3 with several held rows jointly against one held row at a time (check_small's batch plus a second held row
sharing two of its ids and one step id). Usage: check_multi.py S1 S2 S3"""
import sys, torch
sys.path.insert(0, "/home/user/wt-tok/results/pro_answers/kappa_tok_real.d")
import joint as J
import limit_tok as L
torch.set_num_threads(1)
P, K = 32, 50304
w = 1 / torch.arange(1, K + 1, dtype=torch.float64)
law = w / w.sum()
step = torch.arange(3 * P).view(3, P)
held = 1000 + torch.arange(P)
step[2, 20] = step[0, 3]; held[5] = step[0, 3]
held[20] = step[1, 10]
step[0, 12] = step[0, 30]; held[8] = step[0, 30]
held2 = 2000 + torch.arange(P)
held2[2] = step[0, 3]; held2[17] = held[0]; held2[25] = step[2, 7]
y = torch.multinomial(law, 3 * P, True, generator=torch.Generator().manual_seed(5)).view(3, P)
s = tuple(map(int, sys.argv[1:4]))
both = J.ab(step, y, torch.stack((held, held2)), law, L.Arch(), s, 11, log=lambda *_: None)
for i, h in enumerate((held, held2)):
    one = J.ab(step, y, h[None], law, L.Arch(), s, 12 + i, log=lambda *_: None)
    print(f"held row {i}: jointly a {both['per_row'][i][0]:.6g} b {both['per_row'][i][1]:.6g}   alone a {one['a']:.6g} "
          f"b {one['b']:.6g}")
