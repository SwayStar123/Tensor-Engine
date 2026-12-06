"""Area AdamRelu (tensor_engine/claims/adam_relu.py): T executed muP Adam steps of the relu MLP with an n x n hidden
matrix (act = relu, act' = 1[x > 0], torch's backward).

Network x -> <v, relu(W relu(U x)/sqrt(n))>_n (readout multiplier 1/n), logistic loss, trained on x0 = (1, 0) by the
shipped `EngineOptimizer` Adam (lr eta, eps eps0/n on U and v; lr eta/sqrt(n), eps eps0/(n sqrt(n)) on W), float64.
  * the executed program (`Programs.AdamMlp.Xexec` with `AdamRelu.rcfg`, transcribed: G-vars by the executed op,
    events = exact outer averages over the n rows) equals the shipped optimizer's run at finite width;
  * the engine's muP Adam rules for mlp(depth=2, relu) are this network in another gauge;
  * `relu_adam_t_steps_limit` (and the beta1 = 0 version): the executed outputs f_1, f_2 approach the limit of the
    IDEAL program (outer averages replaced by their expectations over the limit rows, relu' a step), by Monte Carlo
    over the limit row map, the error shrinking with the width; the no-atom hypothesis (h1*, h2* have no atom at
    0) is checked numerically on the limit sample (the fraction of limit rows with |h| < delta is O(delta)).
  * round 5, momentum (`adam_relu_null_h1`, `adam_relu_t_steps_limit_momentum`; BETAS has beta1 = 0.9): the
    ingredients of the proof are checked as stated: the closed form of Adam's update of a frozen history
    (`AdamRelu.adS_frz`), the difference of the frozen-history level function at a = 1 and a = -1 (`frz_null`),
    the trajectory identity h1_(s+1) = h1_r - eta frzSum(g_<r; d1_r) for rows last active at r (`AdamRelu.traj`)
    on the limit sample, and that with momentum inactive rows do move (the regime the beta1 = 0 proof misses).
"""
from __future__ import annotations

import math

import numpy as np
import torch

from tensor_engine.claims import (ADAM_RELU_NULL_H2, ADAM_RELU_OUTER_PAIR, ADAM_RELU_T_STEPS_LIMIT,
                                  ADAM_RELU_T_STEPS_LIMIT_BETA0, ADAM_RELU_LOGISTIC_BETA0, ADAM_RELU_NULL_H1,
                                  ADAM_RELU_T_STEPS_LIMIT_MOMENTUM, ADAM_RELU_LOGISTIC, ADAM_RELU_SQUARED)

from .adam_programs import BETAS, D, EPS0, ETA, T, SingleInputMlp, adam_hist, o_instr
from .tp_helpers import _limit_m
import pytest

pytestmark = pytest.mark.on_change("tensor_engine/claims/adam_relu.py", "tensor_engine/torch_ops.py",
                                   "tensor_engine/torch_optim.py", "tensor_engine/calculus.py", "tensor_engine/tp/")

PROGRAM = SingleInputMlp("relu")
_prog, _run_exec, _steps = PROGRAM.prog, PROGRAM.run_exec, PROGRAM.steps


def test_claims_have_no_exponent_reading():
    for claim in (ADAM_RELU_OUTER_PAIR, ADAM_RELU_NULL_H2, ADAM_RELU_T_STEPS_LIMIT,
                  ADAM_RELU_T_STEPS_LIMIT_BETA0, ADAM_RELU_LOGISTIC_BETA0, ADAM_RELU_NULL_H1,
                  ADAM_RELU_T_STEPS_LIMIT_MOMENTUM, ADAM_RELU_LOGISTIC, ADAM_RELU_SQUARED):
        assert claim.terms == () and claim.lean_scaling is None


def test_squared_claim_is_the_one_step_nonzero_target_case():
    """`adam_relu_squared` is stated at T = 1 with the squared loss ℓ' = f − y and the hypothesis y ≠ 0 (its identity
    binds T, the loss and y; the T ≥ 2 case is not claimed)."""
    identity = " ".join(ADAM_RELU_SQUARED.lean_identity.split())
    assert identity.startswith("∀ (y η β₁ β₂ ε : ℝ), y ≠ 0 → ")
    assert "let T := 1 " in identity and "(fun f => f - y)" in identity


def test_executed_program_is_the_shipped_adam_run():
    """the executed program: the program's moments f_t, rows h1_t and v_t are the shipped optimizer's run."""
    PROGRAM.check_executed_program_is_the_shipped_run()


def test_engine_adam_rules_are_this_network():
    """The engine's μP Adam rules for mlp(depth=2) (W_in: lr Θ(1), eps ∝ 1/n; W_h1: init n^-1/2, lr ∝ 1/n,
    eps ∝ 1/n; W_out: init 1/n, lr ∝ 1/n, eps Θ(1)) rendered in their gauge run the same steps."""
    PROGRAM.check_engine_rules_are_this_network()


def test_relu_adam_t_steps_limit():
    """`relu_adam_t_steps_limit`: f_1, f_2 at widths 256..2048 approach the ideal program's Monte Carlo limit."""
    lim = _limit_m(_prog(), samples=6000, seed=0)[3]
    f_lim = [lim[o_instr(t)] for t in (1, 2)]
    assert abs(f_lim[1] - lim[o_instr(0)]) > 0.05          # Θ(1) change of the output along training
    widths, errs = (256, 512, 1024, 2048), []
    for n in widths:
        sq = []
        for seed in range(4):
            _, m, _ = _run_exec(n, torch.Generator().manual_seed(1000 * n + seed))
            sq.append([(m[o_instr(t)] - f_lim[i]) ** 2 for i, t in enumerate((1, 2))])
        errs.append(np.sqrt(np.mean(sq, axis=0)))
    errs = np.array(errs)
    slopes = [np.polyfit(np.log(widths), np.log(errs[:, i]), 1)[0] for i in range(2)]
    assert np.all(errs[-1] < errs[0]), errs
    assert all(-1.3 < sl < -0.2 for sl in slopes), (errs, slopes)  # ~ n^(-1/2), plus the limit's Monte Carlo error
    assert np.all(errs[-1] < 0.04), (errs, f_lim)


def _frz(g, r, a, k):
    """`AdamRelu.frz g r a k`: g_0..g_(r-1), then a at step r, then zeros up to step k (length k + 1)."""
    return list(g[:r]) + [a] + [0.0 * a] * (k - r)


def _frz_sum(g, r, s, a, lib=np):
    """`AdamRelu.frzSum`: Σ_(k ∈ [r, s]) adS(frz g r a k)."""
    return sum(adam_hist(_frz(g, r, a, k), lib) for k in range(r, s + 1))


def test_frozen_history_closed_form():
    """`AdamRelu.adS_frz`: Adam's update of a frozen history is adamUpd(k + 1; β₁^(k−r)(M + (1 − β₁)a),
    β₂^(k−r)(V + (1 − β₂)a²)), M, V the EMA weight sums of the earlier entries (`mB`); and the frozen-history level
    function differs at a = −1 and a = 1 by 2η Σ_k β₁^(k−r)(1 − β₁)/((1 − β₁^(k+1))(√(β₂^(k−r)(V + 1 − β₂)/(1 −
    β₂^(k+1))) + ε)) > 0 (`frz_null`: not identically zero)."""
    b1, b2 = BETAS
    rng = np.random.default_rng(0)
    for _ in range(20):
        r = int(rng.integers(0, 4))
        s = r + int(rng.integers(0, 4))
        g = list(rng.standard_normal(r))
        a = float(rng.standard_normal())
        M = sum((1 - b1) * b1 ** (r - i) * g[i] for i in range(r))
        V = sum((1 - b2) * b2 ** (r - i) * g[i] ** 2 for i in range(r))
        for k in range(r, s + 1):
            m = b1 ** (k - r) * (M + (1 - b1) * a)
            w = b2 ** (k - r) * (V + (1 - b2) * a * a)
            closed = (m / (1 - b1 ** (k + 1))) / (math.sqrt(w / (1 - b2 ** (k + 1))) + EPS0)
            assert abs(adam_hist(_frz(g, r, a, k), np) - closed) < 1e-12
        C = float(rng.standard_normal())
        psi = lambda x: C - ETA * _frz_sum(g, r, s, x)
        diff = ETA * sum(2 * b1 ** (k - r) * (1 - b1) / (1 - b1 ** (k + 1))
                         / (math.sqrt(b2 ** (k - r) * (V + (1 - b2)) / (1 - b2 ** (k + 1))) + EPS0)
                         for k in range(r, s + 1))
        assert abs((psi(-1.0) - psi(1.0)) - diff) < 1e-12 and diff > 0


def test_limit_has_no_atom_at_the_kinks():
    """The no-atom condition (h1*_r, h2*_r have no atom at 0; for h1* with momentum `adam_relu_null_h1`),
    numerically on the limit sample (β₁ = 0.9): the fraction of limit rows with |h| < δ is small and scales like δ
    (a density, not an atom: an atom of mass p would give a fraction ≥ p at every δ); with momentum some inactive
    rows move (h1_(t+1) ≠ h1_t on {h1_t ≤ 0}, which β₁ = 0 forbids); and the trajectory identity of the proof
    (`AdamRelu.traj`): a row last active at step r ≤ s has h1_(s+1) = h1_r − η frzSum(g_<r; d1_r), a row never
    active has h1_(s+1) = h1_0."""
    z, m = _limit_m(_prog(), samples=8000, seed=1)[2:4]
    st = _steps(z, m, np)
    seen = 0
    for t in range(T + 1):
        for key in ("h1", "h2"):
            if key in st[t]:
                seen += 1
                frac = float(np.mean(np.abs(st[t][key]) < 0.02))
                assert frac < 0.05, (t, key, frac)
                f_big, f_small = (float(np.mean(np.abs(st[t][key]) < d)) for d in (0.04, 0.01))
                assert f_big > 2.5 * f_small, (t, key, f_big, f_small)   # ~4x for a density
    assert seen >= 4
    assert BETAS[0] > 0
    moved = [(st[t]["h1"] <= 0) & (np.abs(st[t + 1]["h1"] - st[t]["h1"]) > 1e-9) for t in range(1, T)]
    assert all(float(np.mean(mv)) > 0.01 for mv in moved), [float(np.mean(mv)) for mv in moved]
    g = [st[t]["d1"] * (st[t]["h1"] > 0) for t in range(T)]
    for s in range(T):
        h_next = st[s + 1]["h1"]
        covered = np.zeros_like(h_next, dtype=bool)
        for r in range(s, -1, -1):
            last = (st[r]["h1"] > 0) & ~covered
            pred = st[r]["h1"] - ETA * _frz_sum(g, r, s, st[r]["d1"])
            assert np.allclose(h_next[last], pred[last], rtol=1e-10, atol=1e-12), (s, r)
            covered |= last
        assert np.allclose(h_next[~covered], st[0]["h1"][~covered], rtol=0, atol=0)


def test_torch_relu_autograd_is_zero_at_zero():
    """relu'(0) = 0 (`NonSmooth.heav`) is a definition matching torch's convention: autograd of relu at 0 gives 0."""
    x = torch.tensor([0.0, 1.0, -1.0], dtype=D, requires_grad=True)
    torch.relu(x).sum().backward()
    assert x.grad.tolist() == [0.0, 1.0, 0.0]
