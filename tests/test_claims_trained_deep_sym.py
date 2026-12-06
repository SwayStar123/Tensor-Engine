"""Area TrainedDeep, round 6 (tensor_engine/claims/trained_deep.py): HDEPTH and HORTH derived from the sign symmetry of the
blocks' second init matrices (`prenorm_hdepth_from_symmetry`, `prenorm_adam_trained_alpha_half_sym`).

Numerical validation (float64, CPU) on the Lean model's channel decomposition of the pre-norm stack (`PNNet.state`, `db`, ...:
base point = init, every block with a step dW and a grown part G; the layers' scales are the engine's, alpha = 1/2):
  * OBLIVIOUS history (steps and grown parts independent of the init draw: Adam on a frozen gradient, all-ones matrices):
    the blocks' prop changes (through their init matrices, dbW_l = db_l,P) are orthogonal in expectation,
    E ms(Sum_l dbW_l) = Sum_l E ms(dbW_l) (`E_ms_Sw`), up to Monte-Carlo error, so HDEPTH's kappa is ~ 1;
  * HORTH: E <x_l, b_l> = 0 (the branch is orthogonal to the stream it is added to);
  * `prenorm_stream_init_part_one` (alpha = 1): L E ms s^P_L stays O(1) as L grows, and grows like L for tied blocks;
  * ADAPTIVE history (grown parts chosen as sign patterns aligned with the init matrices: Adam-form entries, any gradient
    sequence; the first matrix's grown part Ga drives db[2] through the relu's grown-map change): the ratio is 1.11-1.23
    (L = 4 to 32, 4 seeds) against 1.05-1.14 oblivious: higher by 0.01-0.14 at every L, within one per-seed standard
    deviation (0.11-0.33), and no growth with L: a weak adversary; the symmetry is sufficient, not shown necessary.
"""
from __future__ import annotations

import numpy as np
import pytest
import torch

from . import bands
from .prenorm_scaffolding import D, PrenormStack, lin_chg, loglog_slope, mean_square

pytestmark = pytest.mark.on_change("tensor_engine/claims/trained_deep.py", "tensor_engine/torch_ops.py",
                                   "tensor_engine/torch_optim.py", "tensor_engine/calculus.py", "tensor_engine/tp/")


def _model(n, L, alpha, seed, mode, t=3, d0=4, tied=False):
    """The Lean model's stream at the init base point with a history of mode 'oblivious' (all-ones steps and grown parts,
    Adam's learning rates, t steps) or 'aligned' (adaptive grown parts). Returns the per-block pieces. ``tied``: the
    blocks share their init matrices."""
    net = PrenormStack(n, L, alpha, seed, tied=tied)
    W0 = net.W0
    lr = {k: v[1] for k, v in net.hp.items()}
    ones = lambda a, b: torch.ones(a, b, dtype=D)                                      # noqa: E731
    zero = torch.zeros(n, dtype=D)
    de = lin_chg(W0["W_e"], -lr["W_e"] * ones(n, d0), -(t - 1) * lr["W_e"] * ones(n, d0), net.x,
              [torch.zeros(d0, dtype=D)] * 4)
    x, s = W0["W_e"] @ net.x, sum(de)
    y = torch.sign(torch.randn(n, dtype=D, generator=torch.Generator().manual_seed(seed + 99)))
    out = {"W": [], "s": [], "x": [], "b": []}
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
        out["W"].append(db[2])
        out["s"].append(s)
        out["x"].append(x)
        out["b"].append(b)
        x, s = x + net.k * b, s + net.k * sum(db)
    out["sL"] = s
    out["sP"] = net.k * sum(out["W"])           # `PNNet.ssP` at j = L: the stream's change through the init maps
    return out


def test_claims_registered():
    from tensor_engine.claims import trained_deep
    names = {c.name for c in trained_deep.CLAIMS}
    assert {"prenorm_hdepth_from_symmetry", "prenorm_adam_trained_alpha_half_sym",
            "prenorm_trained_nonvacuous_history_half"} <= names
    for c in trained_deep.CLAIMS:
        assert c.lean_identity.strip() and len(c.statement) > 200, c.name


def test_sign_symmetry_gives_orthogonality():
    """Oblivious history: E ms(Sum_l dbW_l) = Sum_l E ms(dbW_l) (`E_ms_Sw`) and E <x_l, b_l> = 0 (`horth_of_sym`), checked by
    Monte Carlo over the init draw (the history is the same all-ones matrices for every draw)."""
    n, L, draws = 40, 8, 240
    agg, diag, cross = [], [], []
    for seed in range(draws):
        o = _model(n, L, "1/2", seed, "oblivious")
        agg.append(mean_square(sum(o["W"])))
        diag.append(sum(mean_square(w) for w in o["W"]))
        cross.append([float((o["x"][l] * o["b"][l]).mean()) for l in range(L)])
    agg, diag, cross = np.array(agg), np.array(diag), np.array(cross)
    # kappa_W = 1 in expectation: the ratio of means over the independent init draws
    assert abs(agg.mean() / diag.mean() - 1) < bands.ratio_rel(agg, diag, 1.0), (agg.mean(), diag.mean())
    # HORTH: every block's mean cross term is within sampling error of 0 (relative to its spread)
    z = cross.mean(0) / (cross.std(0) / np.sqrt(draws) + 1e-30)
    assert np.all(np.abs(z) < 4.5), z


@pytest.mark.parametrize("L", [4, 8, 16])
def test_oblivious_history_has_kappa_one(L):
    """The aggregate / diagonal ratio of the blocks' prop changes (HDEPTH's kappa) is ~ 1 for an oblivious history."""
    ratios = []
    for seed in range(6):
        o = _model(48, L, "1/2", seed, "oblivious")
        ratios.append(mean_square(sum(o["W"])) / sum(mean_square(p) for p in o["W"]))
    assert 0.5 < np.mean(ratios) < 1.7, ratios


def test_adaptive_history_kappa_does_not_grow_with_depth():
    """An ADAPTIVE (draw-dependent) Adam-form history with grown parts aligned to the init matrices: the ratio stays order
    one as L grows. It does not measurably exceed the oblivious one (this adversary is weak evidence: no counterexample
    to HDEPTH found; the symmetry is sufficient only)."""
    kap = {}
    for mode in ("oblivious", "aligned"):
        for L in (4, 8, 16, 32):
            kap[mode, L] = np.mean([mean_square(sum(o["W"])) / sum(mean_square(p) for p in o["W"])
                                    for o in (_model(48, L, "1/2", seed, mode) for seed in range(4))])
    for L in (4, 8, 16, 32):
        assert kap["oblivious", L] < 1.7
        assert kap["aligned", L] < 2.6, kap
        assert kap["aligned", L] < 2.5 * kap["oblivious", L] + 0.5
    assert kap["aligned", 32] < 1.8 * kap["aligned", 4], kap                    # no growth with the depth


def test_stream_change_bounded_in_depth_with_oblivious_history():
    """The conclusion of `prenorm_adam_trained_alpha_half_sym`: the stream's change stays O(1) as L grows at alpha = 1/2."""
    vals = []
    for L in (4, 8, 16, 32):
        vals.append(np.mean([mean_square(_model(48, L, "1/2", seed, "oblivious")["sL"]) for seed in range(5)]))
    assert max(vals) < 4 * max(min(vals), 0.05), vals


def test_stream_init_part_bounded_in_depth_at_alpha_one():
    """`prenorm_stream_init_part_one`: L E ms s^P_L = O(1) at alpha = 1 under an oblivious history (the blocks' init-map
    parts orthogonal), while with tied blocks (one shared init matrix: no sign symmetry per block) it grows like L, the
    coherent sum the theorem excludes."""
    depths = (4, 8, 16, 32)

    def scaled(tied):
        return [np.mean([L * mean_square(_model(48, L, "1", seed, "oblivious", tied=tied)["sP"]) for seed in range(8)])
                for L in depths]

    untied, tied = scaled(False), scaled(True)
    assert loglog_slope(depths, untied) < 0.4, untied
    assert loglog_slope(depths, tied) > 0.7, tied
