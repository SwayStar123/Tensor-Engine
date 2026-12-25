# F200-V23e: QK-norm + mHC transformer, width exponents, blind vs engine

Setup: master bbf02df, verified core built (GMP 6.3.0), `derive.py` traces `model.py` (widths 16/32, depth 1/2,
cross-entropy). Engine output: `derive_out.txt`. Blind table: `BLIND.md` (committed first, 3a-commit before the engine).
n = width. Muon lr is raw (engine's Muon is the bare polar factor, no sqrt(out/in) factor).

Model note: the mHC ops had to be the engine's `torch_ops.sinkhorn`, `hyper_residual` and `primitives.mix.mix`
(same maths): a hand-written Sinkhorn (`exp` loop) is refused (exp of an unbounded input), the softmax-first form is
refused (softmax plus a fixed-table bias undeclared), and `res @ X` / `einsum` mixes are refused (matmul pattern).
The QK-norm is plain `nn.RMSNorm(head_dim)` (learned gain).

| parameter | blind init / AdamW lr / Muon lr | engine init / Adam lr / Muon lr | verdict |
|---|---|---|---|
| embedding | 1 / 1 / (Adam) | 1 / 1 / n^1/2 | agree (Muon on embedding: blind assumed Adam; n^1/2 is the same shape-factor logic) |
| W_q, W_k, W_v, W_up | n^-1/2 / n^-1 / 1 | n^-1/2 / n^-1 / 1 | agree |
| W_o, W_down | n^-1/2 / n^-1 / 1 | (L^-1) n^-1/2 / n^-1 / 1 | agree in width |
| QK-norm gains (d_h) | 1 / 1 / 1 | 1 / 1 / 1 | agree |
| pre-norm / final gains | 1 / 1 / 1 | 1 / 1 / 1 | agree |
| mHC alpha gates, static biases | 1 / 1 / 1 | 1 / 1 / 1 | agree |
| **mHC projection hc.fn (n·d → (2+n)n)** | **n^-1/2** / n^-1 / n^-1/2 | **n^-1** / n^-1 / n^-1/2 | **disagree on init: coordinate check** |
| head | n^-1 (mult 1) / n^-1 / n^-1/2 | n^-1 / n^-1 / n^-1/2 | agree |
| AdamW wd (torch-coupled lr·wd) | n on matrices with lr n^-1, else 1 | n on those, else 1 | agree |
| multipliers | all 1 | all 1 | agree |

## Coordinate check (hc.fn init), `coord_check.py`
Both arms: the engine's full setup (`apply_multipliers`, `init_`, `param_groups`, `EngineOptimizer`), base lr 1e-2 at
width 16, wd 0, float64, widths 32-512, seeds 0,1,2; the blind arm only rescales hc.fn by sqrt(w/16) (equal at 16).
Reads RMS of each hc.fn output (the mHC logits) at init, after T steps, and of its change. Slopes are log-log in width.

Adam, 30 steps (`coord_adam.txt`), mean over seeds, slope:
- engine (n^-1): init slope -0.51 (logits vanish as n^-1/2), change slope +0.05 / -0.06, final ~1.0.
- blind (n^-1/2): init slope -0.01 (Θ(1) at init), change slope +0.05 / -0.02 (per seed +0.01..+0.10), final ~1.1-1.2.
- loss identical in both arms (0.439 → 0.135 over widths).
The engine's predicted failure of the larger init, the coherent W0·Δx term growing like n^1/2 (stated assumption
"readout coherence, generic constants" on hc.fn), is not seen: the change in the logits has the same slope in both arms.

Verdict (Adam): **blind wins** on hc.fn init: n^-1/2 is stable and Θ(1) at init; the engine's n^-1 is stable but
sub-maximal at init (logits → 0, so the Sinkhorn/gate mixes start width-dependent: uniform mixing in the limit). This
is the case the engine itself flags ("where it vanishes a larger init of W is stable"): the coherence coefficient for
hc.fn appears to vanish (the stream's update is not aligned with hc.fn's rows, the gradient through alpha·fn being
a small share of the stream's gradient). Caveat: 30 steps, depth 1, widths ≤ 512.

Not completed (stopped at the 75-min wall; python buffers the whole table to the end): Muon 30 steps
(`python fleet/V23e/coord_check.py muon 30`) and Adam 100 steps (`... adam 100`). The hc.fn init disagreement under
Muon (the engine gives n^-1 there too) and the longer horizon are open; rerun those two commands.
