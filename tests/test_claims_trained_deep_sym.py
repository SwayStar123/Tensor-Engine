"""Area TrainedDeep, round 6 (tensor_engine/claims/trained_deep.py): HDEPTH and HORTH derived from the sign symmetry of the
blocks' second init matrices (`prenorm_hdepth_from_symmetry`, `prenorm_adam_trained_alpha_half_sym`).

The theorems are Lean-proved (Proofs/TrainedDeep.lean); what stays here is the measurement the claim's statement
cites, on the Lean model's channel decomposition of the pre-norm stack (float64, CPU):
  * ADAPTIVE history (grown parts chosen as sign patterns aligned with the init matrices: Adam-form entries, any gradient
    sequence; the first matrix's grown part Ga drives db[2] through the relu's grown-map change): the ratio is 1.11-1.23
    (L = 4 to 32, 4 seeds) against 1.05-1.14 for an OBLIVIOUS one (steps and grown parts independent of the init draw):
    higher by 0.01-0.14 at every L, within one per-seed standard deviation (0.11-0.33), and no growth with L: a weak
    adversary; the symmetry is sufficient, not shown necessary.
"""
from __future__ import annotations

import numpy as np
import torch

from .prenorm_scaffolding import D, PrenormStack, lin_chg, mean_square


def _model(n, L, alpha, seed, mode, t=3, d0=4):
    """The Lean model's stream at the init base point with a history of mode 'oblivious' (all-ones steps and grown parts,
    Adam's learning rates, t steps) or 'aligned' (adaptive grown parts). Returns the prop changes per block."""
    net = PrenormStack(n, L, alpha, seed)
    W0 = net.W0
    lr = {k: v[1] for k, v in net.hp.items()}
    ones = lambda a, b: torch.ones(a, b, dtype=D)                                      # noqa: E731
    zero = torch.zeros(n, dtype=D)
    de = lin_chg(W0["W_e"], -lr["W_e"] * ones(n, d0), -(t - 1) * lr["W_e"] * ones(n, d0), net.x,
              [torch.zeros(d0, dtype=D)] * 4)
    x, s = W0["W_e"] @ net.x, sum(de)
    y = torch.sign(torch.randn(n, dtype=D, generator=torch.Generator().manual_seed(seed + 99)))
    changes = []
    for l in range(L):
        Wa, Wb = W0[f"W_a{net.blk(l)}"], W0[f"W_b{net.blk(l)}"]
        u = net.norm(x)
        du = [zero, zero, zero, net.norm(x + s) - u]
        la, lb = lr["W_a"], lr["W_b"]
        Sa, Sb = -la * ones(n, n), -lb * ones(n, n)
        if mode == "oblivious":
            Ga, Gb = -(t - 1) * la * ones(n, n), -(t - 1) * lb * ones(n, n)
        else:
            nu = torch.sign(du[3])
            nu[nu == 0] = 1
            sig = torch.sign(Wb.T @ y)
            sig[sig == 0] = 1
            Ga = (t - 1) * la * torch.outer(sig, nu)
        a = Wa @ u
        h = torch.relu(a)
        da = lin_chg(Wa, Sa, Ga, u, du)
        dh = [torch.relu(a + d) - h for d in da]
        if mode != "oblivious":
            g2 = torch.sign(dh[2] + dh[3])
            g2[g2 == 0] = 1
            Gb = (t - 1) * lb * torch.outer(torch.sign(y), g2)
        b = Wb @ h
        db = lin_chg(Wb, Sb, Gb, h, dh)
        changes.append(db[2])
        x, s = x + net.k * b, s + net.k * sum(db)
    return changes


def test_adaptive_history_kappa_does_not_grow_with_depth():
    """An ADAPTIVE (draw-dependent) Adam-form history with grown parts aligned to the init matrices: the ratio stays order
    one as L grows. It does not measurably exceed the oblivious one (this adversary is weak evidence: no counterexample
    to HDEPTH found; the symmetry is sufficient only)."""
    kap = {}
    for mode in ("oblivious", "aligned"):
        for L in (4, 8, 16, 32):
            kap[mode, L] = np.mean([mean_square(sum(o)) / sum(mean_square(p) for p in o)
                                    for o in (_model(48, L, "1/2", seed, mode) for seed in range(4))])
    for L in (4, 8, 16, 32):
        assert kap["oblivious", L] < 1.7
        assert kap["aligned", L] < 2.6, kap
        assert kap["aligned", L] < 2.5 * kap["oblivious", L] + 0.5
    assert kap["aligned", 32] < 1.8 * kap["aligned", 4], kap                    # no growth with the depth
