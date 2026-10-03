"""Area AdamLimit (tensor_engine/claims/adam_limit.py): T executed muP Adam steps of an MLP with an n x n hidden matrix.

Network x -> <v, tanh(W tanh(U x)/sqrt(n))>_n (readout multiplier 1/n), logistic loss, trained on x0 = (1, 0) by the
shipped `EngineOptimizer` Adam (lr eta, eps eps0/n on U and v; lr eta/sqrt(n), eps eps0/(n sqrt(n)) on W), float64.
  * `adam_mlp_t_steps_executed`: the executed program (`Programs.AdamMlp.Xexec`, transcribed: G-vars by the executed
    op, events = exact outer averages over the n rows) equals the shipped optimizer's run at finite width (outputs,
    first layer, readout weights after each step);
  * the engine's muP Adam rules for mlp(depth=2) are this network in another gauge (same run);
  * `adam_map_bounded_lipschitz`: the Adam update of a history is bounded and Lipschitz (sampled);
  * `adam_mlp_t_steps_limit` / `adam_mlp_tanh_logistic` (tanh, logistic loss: no remaining hypothesis): the
    executed outputs f_1, f_2 approach the limit of the IDEAL program (outer averages
    replaced by their expectations over the limit rows), computed by Monte Carlo over the limit row map
    (`_limit_m`, the NETSOR⊤+ limit with Gram-Schmidt / Ż coefficients; outer expectations by sample averages over
    the same limit rows, i.e. the consistent pair), the error shrinking with the width.
"""
from __future__ import annotations

import numpy as np
import torch

from tensor_engine.claims import (ADAM_MAP_BOUNDED_LIPSCHITZ, ADAM_MLP_T_STEPS_EXECUTED, ADAM_MLP_T_STEPS_LIMIT,
                                  ADAM_MLP_TANH_LOGISTIC, ADAM_OUTER_CONSISTENT, ADAM_TRANSPOSED_PIVOTS)

from .adam_programs import EPS0, SingleInputMlp, adam_hist, o_instr
from .adam_programs import T  # noqa: F401  (tests/test_claims_stable_degree.py imports it from here)
from .tp_helpers import _limit_m

PROGRAM = SingleInputMlp("tanh")
_prog, _run_exec, _steps = PROGRAM.prog, PROGRAM.run_exec, PROGRAM.steps   # (tests/test_claims_stable_degree.py)


def test_claims_have_no_exponent_reading():
    for claim in (ADAM_MAP_BOUNDED_LIPSCHITZ, ADAM_MLP_T_STEPS_EXECUTED, ADAM_OUTER_CONSISTENT, ADAM_MLP_T_STEPS_LIMIT,
                  ADAM_TRANSPOSED_PIVOTS, ADAM_MLP_TANH_LOGISTIC):
        assert claim.terms == () and claim.lean_scaling is None


def test_executed_program_is_the_shipped_adam_run():
    """`adam_mlp_t_steps_executed`: the program's moments f_t, rows h1_t and v_t are the shipped optimizer's run."""
    PROGRAM.check_executed_program_is_the_shipped_run()


def test_engine_adam_rules_are_this_network():
    """The engine's μP Adam rules for mlp(depth=2) (W_in: lr Θ(1), eps ∝ 1/n; W_h1: init n^-1/2, lr ∝ 1/n,
    eps ∝ 1/n; W_out: init 1/n, lr ∝ 1/n, eps Θ(1)) rendered in their gauge run the same steps."""
    PROGRAM.check_engine_rules_are_this_network()


def test_adam_map_bounded_lipschitz():
    """|adS| ≤ B and |adS(g) − adS(g')| ≤ L ‖g − g'‖_∞ on random histories (t = 3), L of order 1/ε."""
    rng = np.random.default_rng(0)
    t = 3
    gs = rng.standard_normal((200_000, t)) * np.exp(rng.uniform(-6, 6, (200_000, 1)))
    vals = adam_hist(list(gs.T), np)
    assert np.all(np.abs(vals) < 10.0)
    dg = rng.standard_normal((200_000, t)) * 1e-4
    ratio = np.abs(adam_hist(list((gs + dg).T), np) - vals) / np.abs(dg).max(axis=1)
    assert ratio.max() < 30.0 / EPS0


def test_adam_t_steps_limit():
    """`adam_mlp_t_steps_limit`: f_1, f_2 at widths 256..2048 approach the ideal program's Monte Carlo limit."""
    lim = _limit_m(_prog(), samples=8000, seed=0)[3]
    f_lim = [lim[o_instr(t)] for t in (1, 2)]
    assert abs(f_lim[1] - lim[o_instr(0)]) > 0.05          # Θ(1) change of the output along training
    widths, errs = (256, 512, 1024, 2048), []
    for n in widths:
        sq = []
        for seed in range(6):
            _, m, _ = _run_exec(n, torch.Generator().manual_seed(1000 * n + seed))
            sq.append([(m[o_instr(t)] - f_lim[i]) ** 2 for i, t in enumerate((1, 2))])
        errs.append(np.sqrt(np.mean(sq, axis=0)))
    errs = np.array(errs)
    slopes = [np.polyfit(np.log(widths), np.log(errs[:, i]), 1)[0] for i in range(2)]
    assert np.all(errs[-1] < errs[0]), errs
    assert all(-0.9 < sl < -0.2 for sl in slopes), (errs, slopes)  # ~ n^(-1/2), plus the limit's Monte Carlo error
    assert np.all(errs[-1] < 0.04), (errs, f_lim)
