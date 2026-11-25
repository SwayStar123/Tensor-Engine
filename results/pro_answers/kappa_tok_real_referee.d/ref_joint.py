"""joint.ab on the referee replica (common.py). Usage: ref_joint.py S1 S2 S3 seed"""
import sys, time, torch
sys.path.insert(0, "/home/user/wt-tok/results/pro_answers/kappa_tok_real_referee.d")
from common import *
import joint as J
torch.set_num_threads(1)
s1, s2, s3, seed = map(int, sys.argv[1:5])
t0 = time.time()
r = J.ab(step, Y, held[None], LAW, L.Arch(), (s1, s2, s3), seed, log=lambda *_: None)
print(f"joint {s1},{s2},{s3} seed {seed}: a {r['a']:.6g} b {r['b']:.6g} "
      + " ".join(f"V'[{v}] {d['Vp']:.5g}" for v, d in r["detail"].items()) + f" ({time.time() - t0:.0f} s)", flush=True)
torch.save(r, f"/home/user/wt-tok/results/pro_answers/kappa_tok_real_referee.d/joint_{seed}.pt")
