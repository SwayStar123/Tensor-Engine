"""joint.ab against the B = 1 single-coincidence pattern library (kappa_tok_jvp.d/patterns, limit_tok at S = 2048):
per pattern (held a' = step t) one Zipf target draw, a and b by joint.ab and by the library's kernels (paired).
Usage: check_b1.py S1 S2 S3"""
import glob, math, sys, time, torch
sys.path.insert(0, "/home/user/wt-tok/results/pro_answers/kappa_tok_real.d")
import joint as J
import limit_tok as L
torch.set_num_threads(1)
P, K = 32, 50304
OMEGA, EPS, N_BASE = math.sqrt(256 / 3), 1e-8, 256
w = 1 / torch.arange(1, K + 1, dtype=torch.float64)
law = w / w.sum()
s = tuple(map(int, sys.argv[1:4]))
rows = []
t0 = time.time()
for i, f in enumerate(sorted(glob.glob("/home/user/wt-tok/results/pro_answers/kappa_tok_jvp.d/patterns/p_*_2048_0.pt"))):
    d = torch.load(f)
    y = torch.multinomial(law, P, True, generator=torch.Generator().manual_seed(900 + i))
    labels = torch.unique(y)
    x, *_ = L.contribution(d["hs"], d["ss"], y, labels, K, 1.0, OMEGA, EPS, OMEGA / N_BASE, P)
    lib = L.gain_curvature(x, law, labels)
    step = torch.arange(P)[None]
    held = 1000 + torch.arange(P)
    held[d["a"]] = d["t"]
    r = J.ab(step, y[None], held[None], law, L.Arch(), s, 7000 + i, log=lambda *_: None)
    rows.append((lib[0], lib[1], r["a"], r["b"]))
    print(f"a'={d['a']:2d} t={d['t']:2d}  library a {lib[0]:.5g} b {lib[1]:.5g}  joint a {r['a']:.5g} b {r['b']:.5g}",
          flush=True)
t = torch.tensor(rows, dtype=torch.float64)
n = len(t)
for j, name in ((0, "a"), (1, "b")):
    diff = t[:, 2 + j] - t[:, j]
    print(f"{name}: library mean {t[:, j].mean():.6g}  joint mean {t[:, 2 + j].mean():.6g}  paired diff "
          f"{diff.mean() / t[:, j].mean():+.3%} +- {diff.std() / n ** .5 / t[:, j].mean():.3%}  per-pattern rel rms "
          f"{float(((diff / t[:, j]) ** 2).mean().sqrt()):.3%}")
print(f"kappa: library {t[:, 1].mean() / t[:, 0].mean():.6g}  joint {t[:, 3].mean() / t[:, 2].mean():.6g}  "
      f"({time.time() - t0:.0f} s)")
