import sys, math, torch
sys.path.insert(0, "results/pro_answers/kappa_limit_direct_referee.d/limit_direct")
from common import *
L = torch.load("results/pro_answers/kappa_limit_direct_referee.d/limit_direct/limit_8x10000.pt")
Lm, Ls = L.mean(0), L.std(0) / math.sqrt(len(L))
print("A0(c): max |K~_HS[u,v]| over u<15 (held) :", Lm[R:R+15, :R].abs().max().item())
print("A0(b): max |K~_SS - K~_HH| =", (Lm[:R, :R] - Lm[R:, R:]).abs().max().item(), " typical se", Ls[:R, :R].max().item())
print("1_S^T K~_SS 1_S =", Lm[:R, :R].sum().item(), "(claim 208);  lambda_min(K~_SS) =", torch.linalg.eigvalsh(Lm[:R, :R]).min().item(), "(claim 0.513)")
print("lambda_min K~ (64x64) =", torch.linalg.eigvalsh(Lm).min().item())
for n in (1024, 4096):
    try:
        F = torch.load(f"results/pro_answers/kappa_limit_direct_referee.d/limit_direct/finite_{n}.pt")
    except FileNotFoundError:
        continue
    Fm, Fs = F.mean(0), F.std(0) / math.sqrt(len(F))
    print(f"--- finite n={n}, {len(F)} seeds")
    for (u, v) in [(15, 0), (15, 5), (20, 0), (31, 31), (31, 0), (25, 10)]:
        print("  K~[H%d,S%d] limit %.5f+-%.5f  finite %.5f+-%.5f" % (u, v, Lm[R+u, v], Ls[R+u, v], Fm[R+u, v], Fs[R+u, v]))
    for (u, v) in [(5, 3), (31, 0), (20, 19)]:
        print("  K~[S%d,S%d] limit %.5f+-%.5f  finite %.5f+-%.5f" % (u, v, Lm[u, v], Ls[u, v], Fm[u, v], Fs[u, v]))
    blk = (slice(R + 15, T), slice(0, R))
    d = (Fm - Lm)[blk]; s = (Fs**2 + Ls**2).sqrt()[blk]
    print("  HS block (u>=15): mean(finite-limit) %.5f, rms z %.2f, sum K~_HS limit %.4f finite %.4f" % (
        d.mean(), (d / s).pow(2).mean().sqrt(), Lm[blk].sum(), Fm[blk].sum()))
    d = (Fm - Lm)[:R, :R]; s = (Fs**2 + Ls**2).sqrt()[:R, :R]
    off = ~torch.eye(R, dtype=torch.bool)
    print("  SS block: mean(finite-limit) %.5f, rms z %.2f" % (d[off].mean(), (d / s)[off].pow(2).mean().sqrt()))
gen = torch.Generator().manual_seed(4)
per = []
for Kcls in (64, 50304):
    for sign, nm in ((+1, "engine reading l_c=1_S/K-s_c"), (-1, "claims' Prop F l_c=s_c")):
        m, se = a_out(Lm, Kcls, gen, draws=3000, sign=sign)
        print(f"a_out K={Kcls} {nm}: {m:.4e} +- {se:.1e} (target MC)")
# replicate spread of a_out over the 8 independent recursions (engine reading, K=50304)
vals = [a_out(L[i], 50304, torch.Generator().manual_seed(5), draws=800, sign=+1)[0] for i in range(len(L))]
v = torch.tensor(vals)
print("a_out per recursion (K=50304, same target draws):", ["%.4e" % x for x in vals], " mean %.4e se %.1e" % (v.mean(), v.std() / math.sqrt(len(v))))
