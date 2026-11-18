# Absolute base lr under Adam: bounded response, logit-space cost, and a ratio test that separates theories

This is a validation-only experiment. Sweeps measure. Nothing fitted enters engine code.

**Setup.** It follows the P131 referee's demo skeleton (`pro_answers/verify/p131_checks/`, branch `cl-verify-p131`):
- Llama width 128, depth 4, head dim 32, T = 32, char-level TinyShakespeare (V = 65).
- AdamW (0.9, 0.95), ε 1e−8, wd 0.1, batch 16, 400 steps, 2% warmup then cosine to 10%.
- Validation CE on 256 fixed windows. CPU, single-threaded runs.

**Reading the numbers.**
- *Optimum*: the parabola vertex through the best seed-mean half-octave point (log₂ lr).
- *±*: the standard error of the per-seed vertices. Seed counts are given in parentheses.
- *Pass*: within ½ octave.
- The referee's `true`, F1 and F2 rows (seeds 1–2) were reused verbatim; my runner reproduces them bit for bit (`F1 dense 2⁻⁷·⁵ s1`: 2.3671589 in both).

## Answers

1. **Bounded, state-carrying response (R) u = m̂/√(m̂² + s₀²)** (derivation: `derivation.md`).
   - **It removes F2's stiffness:**
     - With true CE, F2's dense shift relative to F1 goes from +0.53 to +0.11 octave (F2B −7.43 ± 0.02 vs F1 −7.54 ± 0.04, 3 seeds).
     - With the GGN-quadratic CE, the hybrids' stiffness-pinned optima move back by 2.2–2.5 octaves (F3B vs F3).
   - **Within ½ octave of the true optimum:**
     - Yes on gdn (0.20) and kda (0.29).
     - No on dense (0.92). That gap is F1's, i.e. feature learning, not the optimizer surrogate.
2. **Logit space is not cheaper.**
   - The logit-space construction is exact: it reproduces its parameter-space twin to 5 digits.
   - At a 1-sequence pilot it already costs 13× a parameter-space run per lr (372 s kernel + 46 s per lr, vs 28 s).
   - Kernel cost grows as (m·T·V)² in memory and m·T·V·(1+2G) in Jacobian passes.
   - Any pilot it can afford memorises. The deterministic pilot dynamics put the optimum at 2⁻¹² to 2⁻¹⁵ with val CE 3.3–3.6.
   - **No theory-side computation tested here is cheaper than the sweep.** The cheapest one that works is F2B: one linearised run per lr at ≈2× a real run.
3. **Ratio test** on 9 variants, 5 of which shift the true optimum by about 1 octave or more:
   - **(a) F2B:** passes 3/5 of those. It fails out8, gdn_res4, gdn_bias2, and the dense→hybrid ratio.
   - **(b) κ per group, c_g = D/κ_g:** fails 3/4 it could compute, overcorrecting with the opposite sign of the true shift.
   - **(b) κ as one whole-model number:** passes the fixed-width structural shifts res4 / ffn4 / noqk and fails out8.
   - **(b) the engine's per-group rules:** absorb the width shifts (w32 on both families) but predict 0 for every fixed-width change.
   - **(c) one global lr:** fails all 5 large shifts by construction.

## 1. The bounded response (task 1)

**Ladder** (log₂ optimum; `logs/tables.txt`, raw curves `logs/analyze.txt`):

| kind | dense | gdn | kda |
|---|---|---|---|
| true | −8.35 ± 0.05 (3) | −8.44 ± 0.09 (3) | −8.11 ± 0.14 (3) |
| F1 frozen features, true CE, real AdamW | −7.54 ± 0.04 (3) | −8.19 ± 0.06 (3) | −8.29 ± 0.06 (3) |
| F2 + P₀ = 1/√v₀ (the referee's) | −7.01 ± 0.02 (3) | −8.38 ± 0.07 (3) | −8.34 ± 0.08 (3) |
| **F2B + response (R), s₀ frozen at init** | **−7.43 ± 0.02 (3)** | **−8.24 ± 0.04 (3)** | **−8.40 ± 0.08 (3)** |
| \|F2B − true\| | 0.92 ✗ | 0.20 ✓ | 0.29 ✓ |
| F3 (referee) quadratic CE + P₀ | −5.24 (1) | −10.75 (1) | −11.20 (1) |
| **F3B quadratic CE + (R)** | −5.16 (1) | **−8.30** (1) | **−8.95** (1) |

**What changes and what does not.**
- **F2B ≈ F1** within 0.11 octave on all three architectures. The response law, not real Adam's noisy v, is enough to
  reproduce the frozen-feature optimum.
- **Stiffness, quadratic loss.** The bounded response removes the stiff q/k-projection edge that pinned F3 on the hybrids:
  - F3B moves gdn from −10.75 to −8.30 and kda from −11.20 to −8.95, i.e. +2.45 and +2.25 octaves, landing within 0.14 and 0.84 of the true optima.
  - F3B dense no longer diverges at 2⁻⁴: val_quad is −2.52 there, where F3 gave 2.7e20.
  - Its optimum stays at −5.16, so the quadratic CE surrogate is still wrong by +3.2 octaves on dense.
  - The quadratic "loss" is still negative, i.e. unphysical (−2.65 at the dense optimum).
- **Stiffness, true CE.**
  - Above the optimum, F2B's curve sits between F2 and F1 (seed 1, val at 2⁻⁵ / 2⁻⁴):

    | | gdn | kda | dense |
    |---|---|---|---|
    | F1 | 2.88 / 3.78 | 2.92 / 3.92 | 2.49 / 2.64 |
    | F2B | 3.24 / 4.52 | 3.71 / 5.26 | 2.53 / 2.89 |
    | F2 | 3.34 / 4.83 | 4.07 / 6.30 | 2.47 / 2.69 |

  - The remaining excess over F1 is plausibly the frozen noise level s₀² (state-dependent noise, issue 2), not tested
    separately.
  - Only 1–6% of coordinates saturate (|u| > 0.5) at the end of any run (`saturated` in `results/F2B.jsonl`). Most of the
    network stays in the linear, noise-dominated regime.
- **Why the dense miss remains:** it is F1's (0.81 octave), so frozen features, not the optimizer. Removing the
  optimizer surrogate cannot fix it.

**Init SNR** (measured, seed 1, `results/snr.jsonl`):
- r₀ = |E g| / sd(g) at batch 16, from 128 batches. The estimator's floor is ≈ 0.09.
- Share of coordinates with r₀ ≥ 1: dense 45%, gdn 28%, kda 27%.
- Share with r₀ ≥ 10: at most 6e−5 in every model. Only out.weight has a tail (0.1–0.5% of its coordinates ≥ 10).
- The delta mixers' q/k/a/b projections, convolutions and decay bias have median r₀ ≈ 0.2 and almost nothing ≥ 1.
- So the high-SNR regime the codex62 referee flags (SNR ≥ 10, S ≥ 100: frozen P overestimates η* by 0.7–2.6
  octaves) is essentially absent here.
- The frozen-P miss measured here (F2 vs F1) is +0.53 on dense, the most-SNR-≥-1 model, and −0.05 to +0.19 on the
  hybrids. This is consistent in direction with that finding, not in magnitude.
- **Formula (6)** (the moving-history response, `results/codex62/adam/gpt-6.2-sol.md`) is **not tested**:
  - Evaluating it per coordinate needs each coordinate's mean-gradient history, which a minibatch run does not observe.
  - Its kernels a_k/(1+2tb_k) have no geometric recursion, so it needs about 100 lags × 20 quadrature nodes × 8·10⁵
    coordinates per step.
  - With the residual F2B − F1 already ≤ 0.11 octave, I expect little room for (6) on these optima. That is extrapolated, not measured.

## 2. Cheapness (task 2)

| construction | what it computes | cost (dense, single thread) | predicted optimum | status |
|---|---|---|---|---|
| true sweep | the real network | 28 s/run; 3-seed adaptive sweep ≈ 21 runs ≈ 600 s | −8.35 | ground truth |
| F1 / F2B | frozen features, minibatch, true CE | 56 / 60 s per lr (2.0–2.1× true); hybrids 1.9× | −7.54 / −7.43 | works (hybrids), 2× the sweep |
| PD4 / PD16 | (R)'s mean-field dynamics, noise-free, fixed pilot of 4 / 16 sequences | 32 / 54 s per lr | −14.8 / −12.0 (val 3.56 / 3.35) | fails: pilot memorisation |
| LK1 (`logit_ode.py`) | the same, in logit space, per-tensor saturation, pilot of 1 sequence (O = 2080 logits) | kernels 372 s + 46 s per lr | 1 lr only: val 24.6 (memorised) | exact vs PG1; never cheaper |

**Measured.**
- LK1 reproduces its parameter-space twin PG1 (24.64832 vs 24.64835 at 2⁻⁸; `logs/lk1_check.txt`, `logs/pg1_check.txt`).
  This validates the closure in `derivation.md`:
  - momentum is exact in logit space;
  - per-tensor saturation needs ρ·K̃_g·ρ;
  - weight decay is exact;
  - d is rebuilt once at the end for the read-out.
- PD4 and PD16 rows are in `results/PD*.jsonl`. PD16 was stopped after dense plus one gdn point, once memorisation was plain.

**Extrapolated from the measured constants (cost scaling).**
- The kernel needs m·T·V VJP rows and 2G batched JVP columns per row chunk, and stores 2G kernels of (m·T·V)².
- m = 16 sequences (one batch) would need 33k² × 78 kernels ≈ 340 GB.
- The coordinatewise (R) does not close in logit space at all; only its per-tensor coarsening does.
- Through the final hidden, the class contraction (J = W_out ∂h) replaces V by d. That helps only when V ≫ d (the
  demo scale), not here (d = 128 > V = 65).

**Answer.** The non-quadratic frozen-feature model is cheap to *state* in logit space but not to *compute*:
- A pilot small enough for the kernel memorises.
- A pilot large enough not to memorise costs more than the minibatch run it replaces.
- The cheapest construction that tracks the true optimum within ½ octave on the hybrids is F2B, at ≈2× the sweep.

## 3. Ratio test (task 3)

**Variants** (`common.VARIANTS`):
- w32: width 32.
- res4: every block's mixer and FFN output ×¼.
- out8: logits ×⅛.
- ffn4: FFN hidden ×4.
- noqk: attention QK-norm off.
- bias2 / bias8: decay-bias init +2 / −8, against −4.

**Shift = variant optimum − reference optimum,** each in its own parameterization (octaves):

| variant | true (global lr) | (a) F2B | (b) EK: c_g = D/κ_g | (b) global κ (theory) | (b) ER: engine rules | (c) |
|---|---|---|---|---|---|---|
| dense_w32 | **+1.96 ± 0.12** (3) | +2.12 ± 0.06 ✓ | refused | — | −0.14 ± 0.10 (pred. 0) ✓ | 0 ✗ |
| dense_out8 | **+1.79 ± 0.08** (3) | +2.79 ± 0.04 ✗ | −2.83 ± 0.30 (pred. 0) ✗ | +3.00 ✗ | +1.79 ± 0.18 (pred. 0) ✗ | 0 ✗ |
| dense_res4 | **+1.01 ± 0.16** (3) | +1.31 ± 0.10 ✓ | −1.32 ± 0.29 (pred. 0) ✗ | +1.45 ✓ | +0.99 ± 0.07 (pred. 0) ✗ | 0 ✗ |
| dense_ffn4 | −0.58 ± 0.06 (3) | −0.87 ± 0.02 ✓ | +0.23 ± 0.25 (pred. 0) ✓ | −0.99 ✓ | −0.88 ± 0.04 (pred. 0) ✗ | 0 ✗ |
| dense_noqk | +0.02 ± 0.07 (3) | not run | −1.10 ± 0.27 (pred. 0) ✗ | +0.19 ✓ | −0.15 ± 0.28 (pred. 0) ✓ | 0 ✓ |
| gdn_w32 | **+2.57 ± 0.11** (3) | +2.18 ± 0.07 ✓ | refused | — | +0.42 ± 0.04 (pred. 0) ✓ | 0 ✗ |
| gdn_res4 | **+0.97 ± 0.34** (3) | +2.18 ± 0.10 ✗ | refused | — | +0.35 ± 0.27 (pred. 0) ✓ | 0 ✗ |
| gdn_bias2 | +0.58 ± 0.25 (3) | −2.60 ± 0.12 ✗ | refused | — | +0.46 ± 0.17 (pred. 0) ✓ | 0 ✗ (0.58) |
| gdn_bias8 | +0.29 ± 0.11 (3) | not run | refused | — | −0.21 ± 0.10 (pred. 0) ✓ | 0 ✓ |
| gdn vs dense | −0.09 ± 0.11 (3) | −0.81 ± 0.05 ✗ | refused | — | +0.28 ± 0.06 (pred. 0) ✓ | 0 ✓ |
| kda vs dense | +0.24 ± 0.14 (3) | −0.97 ± 0.08 ✗ | refused | — | not run | 0 ✓ |

### How each predictor is defined

- **(a)** F2B's own shift, used as the prediction of the true global-lr shift (2 seeds per variant).
- **(b) EK, the c_g = D/κ_g arm.**
  - It trains in the engine arm: engine init, per-group lr rules, lr_g = (D/κ_g)·rule_g.
  - κ_g is the engine's first-step `KAPPA_AT_INIT` (`engine_arm.py`), computed on the engine-init graph.
  - D is tuned on dense: −6.64 ± 0.24 (3 seeds, in units of the dense tok lr).
  - It predicts no shift of D*. The table entries are the *measured* D* shifts.
  - κ is refused at the delta mixers' L2 normalise and at width 32. At width 32 the kv-head count (max(1, h/4))
    leaves the width-128 family and rope cannot trace.
- **(b) global κ.** The engine's whole-model first-step reading −log₂(aligned_V / aligned_dense) (`results/engine_table.json`),
  used as a prediction of the global-lr shift.
- **(b) ER.**
  - Engine arm with every c_g = D: the engine's per-group rules at one shared base.
  - At width 128 every lr factor is 1, so its prediction is 0 shift. Width variants get μP-type ×4 hidden / out factors.
- **(c)** One global lr: shift 0.

### Findings

- **The variants do separate theories.** Five of them shift the true global-lr optimum by about 1 octave or more.
  Predictor (c) fails all five, unlike on the referee's dense/hybrid pair.
- **Width is the engine's business, and its rules handle it.**
  - In the engine parameterization the width-32 optimum moves by only −0.14 (dense) and +0.42 (gdn).
  - In the global-lr parameterization it moves by +1.96 and +2.57.
- **Fixed-width structure the engine's exponents do not see.** Its rules predict nothing for these, and ER measures
  them as unabsorbed: out8 +1.79, res4 +0.99, ffn4 −0.88.
- **κ per group is the wrong use of κ here.**
  - It is exact for out8 (every κ scales by ⅛), yet the optimal D moves −2.83: the true optimum moves only +1.8, not +3.
  - For res4 it moves −1.32, and it also misfires on noqk (−1.10).
  - Its per-group lr spread spans about 3 decades (norm gains 35–480× the embedding's lr). The 3-seed reference's per-seed
    vertices spread over 0.8 octave, i.e. a very flat optimum.
- **Global κ does better on structure.**
  - It is right within ½ on res4 (+1.45 vs +1.01), ffn4 (−0.99 vs −0.58) and noqk (+0.19 vs +0.02).
  - It overshoots out8 (+3.0 vs +1.79): a pure first-step reading that ignores the CE nonlinearity at the output.
- **(a) F2B** gets the sign and size of most single-change shifts: w32, res4, ffn4, gdn_w32. It misses where the
  frozen-feature model itself breaks:
  - **out8 (+1.0 too high)** and **gdn_res4 (+1.2):** F1 gdn_res4 is −6.40 (1 seed), a shift of +2.2 like F2B's,
    so the frozen features are at fault there, not the response.
  - **gdn_bias2:** the near-memoryless decay (retention 0.012 per position) makes the linearised net blow up with lr.
    F1 gives −10.25 vs true −7.86, so F2B's −2.60 shift is again a frozen-feature failure.
  - **Cross-architecture:** F2B's dense error (0.92) does not cancel in dense→hybrid ratios. It predicts −0.8 / −1.0
    against the true −0.1 / +0.2.

**Costs.**
- κ: 0.4–25 s per variant (theory only).
- ER / EK: the same as true runs.
- (a): ≈2× the true sweep of the same variant.

## What breaks

- **Frozen features:**
  - dense (0.8–0.9 octave);
  - near-memoryless decay (gdn_bias2: 3 octaves);
  - the scaled residual in the hybrid (gdn_res4: 1.2);
  - the output multiplier (out8: 1.0).
- **The quadratic CE surrogate on dense,** even with a bounded response (F3B +3.2).
- **κ-per-group constants** (sign-wrong on res4, noqk and out8). The engine's first-step κ is refused for every delta-mixer model and at width 32.
- **Deterministic pilot dynamics** memorise at every affordable pilot size.
- Not done: formula (6); state-dependent noise in (R); F2B on dense_noqk and gdn_bias8 (true shifts below ½ octave, so
  uninformative); more than 1 seed for F3B, PD and the F1-on-variant checks.

## Files

- **Scripts:**
  - `common.py`: variants.
  - `run.py`: one run of every kind.
  - `sweep.py`, `jobs.py`: drivers.
  - `analyze.py`, `tables.py`: summaries.
  - `logit_ode.py`: task 2.
  - `snr.py`: init SNR.
  - `engine_arm.py`: engine-arm groups and κ, written by a subagent and reviewed here.
- **Data:**
  - `results/*.jsonl`: raw, one line per run.
  - `results/engine_table.json`: κ and rules per variant.
  - `cache/`: κ readings.
  - `logs/`: sweep logs, `tables.txt`, `analyze.txt`.
- **Reproduce:** `PYTHONPATH=<cl-131-demos checkout> P131_DATA=<tinyshakespeare.txt> python sweep.py KIND NSEEDS
  WORKERS VARIANT...`, then `python tables.py`.
  - The engine arm needs `highspy==1.15.1`.
  - It temporarily restores torch's SDPA while tracing.
