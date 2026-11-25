"""The limit recursion's final Grams against the materialised network's (finite_tok.grams), one B = 1 pattern:
held position 15 carries step position 3's id (all other ids distinct). Usage: check_grams.py limit S | finite n seeds"""
import sys, time, torch
sys.path.insert(0, "/home/user/wt-tok/results/pro_answers/kappa_tok_jvp.d")
import limit_tok as L
P = 32
ids = torch.cat([torch.arange(P), 100 + torch.arange(P)])
ids[P + 15] = 3
out = f"/home/user/wt-tok/results/pro_answers/kappa_tok_jvp.d/grams_{'_'.join(sys.argv[1:])}.pt"
t = time.time()
if sys.argv[1] == "limit":
    g = torch.Generator().manual_seed(int(sys.argv[3]) if len(sys.argv) > 3 else 0)
    F = L.recursion(ids, ids == 3, [slice(0, P), slice(P, 2 * P)], L.Arch(), int(sys.argv[2]), g)
    torch.save(F, out)
else:
    import finite_tok as FT
    n, seeds = int(sys.argv[2]), int(sys.argv[3])
    res = [FT.grams(ids.reshape(2, P), 3, n, L.Arch(), 1000 + s) for s in range(seeds)]
    torch.save(torch.stack([torch.stack(r) for r in res]), out)
print("done", sys.argv[1:], round(time.time() - t, 1))
