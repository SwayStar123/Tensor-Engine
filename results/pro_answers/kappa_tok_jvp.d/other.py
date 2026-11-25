"""B = 1's event replicas outside the clean single coincidence (a second coincident pair or a repeated id), sampled
from the probe law conditioned on that stratum (rejection), each run by the general recursion (limit_tok.ab).
Also the superposition check: a two-coincidence replica's exact a, b against the sum of its two single patterns'.

    other.py R S seed   -> other_<seed>.pt
    other.py double S   -> double.pt
"""
import sys
import time

import torch

sys.path.insert(0, "/home/user/wt-tok/results/pro_answers/kappa_tok_jvp.d")
import limit_tok as L  # noqa: E402
from strata import ETA, EPS, HERE, K, LAW, OMEGA, P, SIGMA_O  # noqa: E402


def clean(step, held) -> bool:
    ids = torch.cat((step, held))
    return len(set(step.tolist())) == P and len(set(held.tolist())) == P and len(set(ids.tolist())) == 2 * P - 1


def sample_other(gen):
    while True:
        step = torch.randint(0, K, (P,), generator=gen)
        held = torch.randint(0, K, (P,), generator=gen)
        if set(step.tolist()) & set(held.tolist()) and not clean(step, held):
            return step, held


if __name__ == "__main__":
    if sys.argv[1] == "double":
        S = int(sys.argv[2])
        step = torch.arange(P)
        held = 1000 + torch.arange(P)
        held[9], held[22] = 4, 17            # two coincident pairs: (9, 4) and (22, 17)
        y = torch.multinomial(LAW, P, True, generator=torch.Generator().manual_seed(3))
        rep = L.Replica(step[None], y[None], held)
        exact = L.ab(rep, LAW, L.Arch(), OMEGA, ETA, EPS, SIGMA_O, S, torch.Generator().manual_seed(1))
        labels = torch.unique(y)
        x = torch.zeros(P, len(labels), dtype=L.DT)
        for a, t in ((9, 4), (22, 17)):
            ids = torch.cat([torch.arange(P), 1000 + torch.arange(P)])
            ids[P + a] = t
            F = L.recursion(ids, ids == t, [slice(0, P), slice(P, 2 * P)], L.Arch(), S, torch.Generator().manual_seed(2))
            tg = F[2 * P:, 2 * P:]
            x += L.contribution(tg[P:, :P], tg[:P, :P], y, labels, K, ETA, OMEGA, EPS, SIGMA_O, P)[0]
        sup = L.gain_curvature(x, LAW, labels)
        print("double exact a %.6g b %.6g | superposed singles a %.6g b %.6g | rel diff a %.2e b %.2e"
              % (exact["a"], exact["b"], *sup, sup[0] / exact["a"] - 1, sup[1] / exact["b"] - 1))
        torch.save({"exact": (exact["a"], exact["b"]), "superposed": sup}, f"{HERE}/double.pt")
    else:
        R, S, seed = map(int, sys.argv[1:4])
        gen = torch.Generator().manual_seed(seed)
        rows = []
        for r in range(R):
            step, held = sample_other(gen)
            y = torch.multinomial(LAW, P, True, generator=gen)
            t0 = time.time()
            out = L.ab(L.Replica(step[None], y[None], held), LAW, L.Arch(), OMEGA, ETA, EPS, SIGMA_O, S,
                       torch.Generator().manual_seed(100 * seed + r))
            rows.append((out["a"], out["b"], len(out["detail"])))
            print(r, rows[-1], round(time.time() - t0), flush=True)
        torch.save(rows, f"{HERE}/other_{seed}.pt")
