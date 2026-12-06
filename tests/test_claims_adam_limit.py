"""Area AdamLimit (tensor_engine/claims/adam_limit.py): T executed muP Adam steps of an MLP with an n x n hidden matrix.

Network x -> <v, tanh(W tanh(U x)/sqrt(n))>_n (readout multiplier 1/n), logistic loss, trained on x0 = (1, 0) by the
shipped `EngineOptimizer` Adam (lr eta, eps eps0/n on U and v; lr eta/sqrt(n), eps eps0/(n sqrt(n)) on W), float64.
  * `adam_mlp_t_steps_executed`: the executed program (`Programs.AdamMlp.Xexec`, transcribed: G-vars by the executed
    op, events = exact outer averages over the n rows) equals the shipped optimizer's run at finite width (outputs,
    first layer, readout weights after each step);
  * the engine's muP Adam rules for mlp(depth=2) are this network in another gauge (same run);
  * `adam_eps0_sign_step`: at eps = 0 one step of the shipped optimizer moves the readout by eta sign(f_0 tanh h2_0)
    (squared loss), with the sign of f_0 varying across seeds;
  * `adam_eps0_one_step_limit`: at eps = 0 and the logistic loss (l'(0) != 0) the shipped optimizer's first step is
    the sign program (`AdamMlp.sgPhi` / `sgPsi`) exactly, and its output f_1 approaches that program's Monte Carlo
    limit (f*_0 = 0), which a program without the W term misses;
  * `adam_map_bounded_lipschitz`: the Adam update of a history is bounded and Lipschitz (sampled);
  * `adam_mlp_t_steps_limit` / `adam_mlp_tanh_logistic` (tanh, logistic loss: no remaining hypothesis): the
    executed outputs f_1, f_2 approach the limit of the IDEAL program (outer averages
    replaced by their expectations over the limit rows), computed by Monte Carlo over the limit row map
    (`_limit_m`, the NETSOR⊤+ limit with Gram-Schmidt / Ż coefficients; outer expectations by sample averages over
    the same limit rows, i.e. the consistent pair), the error shrinking with the width.
"""
from __future__ import annotations

import math

import numpy as np
import torch

from tensor_engine.claims import (ADAM_EPS0_DEGENERATE_NO_LIMIT, ADAM_EPS0_NETWORK_LAW, ADAM_EPS0_ONE_STEP_LIMIT,
                                  ADAM_EPS0_SIGN_STEP, ADAM_MAP_BOUNDED_LIPSCHITZ, ADAM_MLP_PW_LIMIT, ADAM_MLP_T_STEPS_EXECUTED,
                                  ADAM_MLP_T_STEPS_LIMIT, ADAM_MLP_TANH_LOGISTIC, ADAM_OUTER_CONSISTENT, ADAM_TRANSPOSED_PIVOTS)
from tensor_engine.torch_optim import EngineOptimizer

from .adam_programs import BETAS, D, ETA, EPS0, SingleInputMlp, adam_hist, check_limit, o_instr, run_program
from .adam_programs import T  # noqa: F401  (tests/test_claims_stable_degree.py imports it from here)
from .tp_helpers import _limit_m
from tensor_engine import ADAM
import pytest

pytestmark = pytest.mark.on_change("tensor_engine/claims/adam_limit.py", "tensor_engine/torch_ops.py",
                                   "tensor_engine/torch_optim.py", "tensor_engine/calculus.py", "tensor_engine/tp/")

PROGRAM = SingleInputMlp("tanh")
_prog, _run_exec, _steps = PROGRAM.prog, PROGRAM.run_exec, PROGRAM.steps   # (tests/test_claims_stable_degree.py)


def test_claims_have_no_exponent_reading():
    for claim in (ADAM_MAP_BOUNDED_LIPSCHITZ, ADAM_MLP_T_STEPS_EXECUTED, ADAM_OUTER_CONSISTENT, ADAM_MLP_PW_LIMIT,
                  ADAM_MLP_T_STEPS_LIMIT, ADAM_TRANSPOSED_PIVOTS, ADAM_MLP_TANH_LOGISTIC, ADAM_EPS0_SIGN_STEP, ADAM_EPS0_DEGENERATE_NO_LIMIT,
                  ADAM_EPS0_NETWORK_LAW, ADAM_EPS0_ONE_STEP_LIMIT):
        assert claim.terms == () and claim.lean_scaling is None
    # the ε = 0 claims: the sign update, no limit at ε = 0, the same test under the iid network law
    assert "Real.sign" in ADAM_EPS0_SIGN_STEP.lean_identity and "(ε = 0 →" in ADAM_EPS0_SIGN_STEP.lean_identity
    assert "¬ ∀ ε" in ADAM_EPS0_DEGENERATE_NO_LIMIT.lean_identity and "nhdsWithin 0" in ADAM_EPS0_DEGENERATE_NO_LIMIT.lean_identity
    assert "netLawD 2" in ADAM_EPS0_NETWORK_LAW.lean_identity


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


def test_eps0_first_step_is_sign_update_shipped():
    """`adam_eps0_sign_step`: with the squared loss (target 0), tanh and ε = 0 one step of the shipped optimizer moves
    the readout weights by exactly η sign(f_0 tanh(h2_0,i)) coordinatewise (bias correction removes the moments'
    scale), and the sign of the output at init f_0 varies across seeds, so the update's direction is random."""
    n, signs = 64, set()
    for seed in range(12):
        gen = torch.Generator().manual_seed(seed)
        U, W, v = (torch.randn(n, 2, generator=gen, dtype=D), torch.randn(n, n, generator=gen, dtype=D),
                   torch.randn(n, generator=gen, dtype=D))
        params = [p.clone().requires_grad_(True) for p in (U, W, v)]
        groups = [{"lr": ETA, "eps": 0.0}, {"lr": ETA / math.sqrt(n), "eps": 0.0}, {"lr": ETA, "eps": 0.0}]
        opt = EngineOptimizer([dict(g, optimizer=ADAM, params=[p], direction="adam", betas=BETAS) for g, p in zip(groups, params)])
        h1, f0 = PROGRAM.net(*params)
        h2 = torch.tanh(W @ torch.tanh(h1) / math.sqrt(n))
        opt.zero_grad()
        (0.5 * f0 ** 2).backward()
        opt.step()
        expected = v - ETA * torch.sign(f0.detach() * h2)
        assert torch.allclose(params[2].detach(), expected, rtol=1e-12, atol=1e-12), seed
        signs.add(float(torch.sign(f0.detach())))
    assert signs == {-1.0, 1.0}, signs


def _sign_prog(w_term=True):
    """`Programs.AdamMlp.sgPhi` / `sgPsi`: one ε = 0 Adam step (tanh, logistic loss) as a program with sign
    nonlinearities, layout `aMat 1` / `aTr`: inputs x1_0 (2), δh2_0 (4, transposed), x1_1 (5); moments f_0 (3),
    M = ⟨sign x1_0, x1_1⟩ (5), f_1 (6). ``w_term=False`` drops the W update −η sign(δh2_0) M from h2_1 (a wrong
    program the check must reject)."""
    mat = tuple(0 if (k >= 2 and (k - 2) % 3 != 1) else k + 1 for k in range(7))
    tr = tuple(k == 4 for k in range(7))

    def rows(g, lib):
        act, dact, dl = PROGRAM.fns(lib)
        sign = torch.sign if lib is torch else np.sign
        h1 = g[0] - ETA * sign(g[4] * dact(g[0])) if len(g) > 4 else None
        return act, dact, dl, sign, h1

    def inputs(g, m, k, n, lib):
        act, dact, dl, _, h1 = rows(g, lib)
        if k == 2:
            return act(g[0])
        if k == 4:
            return dl(m[3]) * g[1] * dact(g[2])
        if k == 5:
            return act(h1)
        return torch.ones(n, dtype=D) if lib is torch else np.ones(n)

    def moments(g, m, b, lib):
        act, dact, dl, sign, h1 = rows(g, lib)
        if b == 3:
            return g[1] * act(g[2])
        if b == 5:
            return sign(act(g[0])) * act(h1)
        if b == 6:
            v1 = g[1] - ETA * sign(dl(m[3]) * act(g[2]))
            h2 = g[5] - (ETA * sign(dl(m[3]) * g[1] * dact(g[2])) * m[5] if w_term else 0.0)
            return v1 * act(h2)
        return None
    return mat, tr, (1.0,) * 7, inputs, moments


def test_eps0_one_step_limit_shipped():
    """`adam_eps0_one_step_limit`: (1) the shipped optimizer's first ε = 0 step (logistic loss, tanh, weights read from
    the program's arrays) has the output moments f_0, f_1 of the sign program exactly; (2) the program's f_1 at
    n = 2048 lies within 4 standard errors of its Monte Carlo limit, the gap shrinking from n = 128, f_0 → f*_0 = 0;
    (3) the program runs reject the no-W-term program (its limit f_1 is more than 4 standard errors from them). Only
    part (1), at n = 64, drives the shipped optimizer; (2) and (3) run the program itself at n = 128 and 2048. U's
    second column is not an optimised parameter: its gradient is exactly 0 and torch's ε = 0 update gives 0/0 = nan
    there, which makes the output NaN (NaN·0) after the step, so the claim matches the shipped optimizer only without
    that column (Lean's update reads 0/0 as 0)."""
    n = 64
    g, m, (W0,) = run_program(_sign_prog(), n, torch.Generator().manual_seed(7))
    params = [p.clone().requires_grad_(True) for p in (g[0], W0, g[1])]
    groups = [{"lr": ETA, "eps": 0.0}, {"lr": ETA / math.sqrt(n), "eps": 0.0}, {"lr": ETA, "eps": 0.0}]
    opt = EngineOptimizer([dict(gr, optimizer=ADAM, params=[p], direction="adam", betas=BETAS) for gr, p in zip(groups, params)])
    fs = []
    for t in range(2):
        _, f = PROGRAM.net(torch.stack([params[0], torch.zeros(n, dtype=D)], dim=1), params[1], params[2])
        fs.append(float(f.detach()))
        if t == 1:
            break
        opt.zero_grad()
        torch.log1p(torch.exp(-f)).backward()
        opt.step()
    assert abs(fs[0] - m[3]) < 1e-12 and abs(fs[1] - m[6]) < 1e-10, (fs, m[3], m[6])
    mean, lim, mut, bound = check_limit(_sign_prog, lambda: _sign_prog(w_term=False), lambda k: k, [6], [3],
                                        samples=200_000, seeds_lim=4, seeds_exec=16)
    assert abs(lim[0]) > 0.1, lim                                   # the step moves the output by Θ(1)
    assert np.all(np.abs(mut - mean) > 4 * bound), (mut, mean, bound)
