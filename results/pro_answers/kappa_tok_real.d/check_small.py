"""joint.ab against limit_tok.ab (one recursion per coincident id over every row holding it) on a small batch with a
cross-row id, a within-row repeat and a single coincidence. Usage: check_small.py S1 S2 S3 seed [limit_samples]"""
import math, sys, time, torch
sys.path.insert(0, "/home/user/wt-tok/results/pro_answers/kappa_tok_real.d")
import joint as J
import limit_tok as L
torch.set_num_threads(1)
P, K = 32, 50304
w = 1 / torch.arange(1, K + 1, dtype=torch.float64)
law = w / w.sum()
step = torch.arange(3 * P).view(3, P)
held = 1000 + torch.arange(P)
step[2, 20] = step[0, 3]; held[5] = step[0, 3]          # one id in rows 0 and 2 (cross-row SS block)
held[20] = step[1, 10]                                  # a single coincidence
step[0, 12] = step[0, 30]; held[8] = step[0, 30]        # a within-row repeat
y = torch.multinomial(law, 3 * P, True, generator=torch.Generator().manual_seed(5)).view(3, P)
s1, s2, s3, seed = map(int, sys.argv[1:5])
t0 = time.time()
r = J.ab(step, y, held[None], law, L.Arch(), (s1, s2, s3), seed, log=lambda *_: None)
print(f"joint S {s1},{s2},{s3} seed {seed}: a {r['a']:.6g} b {r['b']:.6g} kappa {r['b'] / r['a']:.6g}  "
      + "  ".join(f"V'[{v}] {d['Vp']:.5g}" for v, d in r["detail"].items()) + f"  ({time.time() - t0:.0f} s)", flush=True)
torch.save(r, f"/home/user/wt-tok/results/pro_answers/kappa_tok_real.d/small_joint_{s1}_{s2}_{s3}_{seed}.pt")
if len(sys.argv) > 5:
    S = int(sys.argv[5])
    t0 = time.time()
    rep = L.Replica(step, y, held)
    ref = L.ab(rep, law, L.Arch(), math.sqrt(256 / 3), 1.0, 1e-8, math.sqrt(256 / 3) / 256, S,
               torch.Generator().manual_seed(100 + seed))
    print(f"limit_tok S {S}: a {ref['a']:.6g} b {ref['b']:.6g} kappa {ref['b'] / ref['a']:.6g}  "
          + "  ".join(f"V'[{d['v']}] {d['Vp']:.5g}" for d in ref["detail"]) + f"  ({time.time() - t0:.0f} s)")
    x, xr = r["x"], ref["x"]
    print(f"x: |joint - limit_tok| / |limit_tok| = {float((x - xr).norm() / xr.norm()):.3e}")
    torch.save(ref, f"/home/user/wt-tok/results/pro_answers/kappa_tok_real.d/small_limit_{S}_{seed}.pt")
