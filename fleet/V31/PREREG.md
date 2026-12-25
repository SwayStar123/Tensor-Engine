# F200-V31 preregistration: the final norm gain's gradient below width 256 (todo O4)

Written before any gain gradient was executed in this task. Master bbf02df.

## Question

`docs/todo.md` O4: the transformers' `ln_f` gain gradient falls ~n^-1.5 at widths to 256 against the engine's n^-1.
Is it a finite-size term of the engine's own reading, and where does it cross over?

Prior art read first: `depth_read.FINAL_GAIN_MEAN` / `final_gain_bend` (findings_log 2026-11-05) already ship a
Stein-mean bend for a deep transformer case. O4 still lists the anomaly as unexplained; this task derives the term
independently, adds the term the shipped bend omits (off-diagonal, below), and tests both on O4's own setting.

## Derivation (init, gain γ = 1)

Positions p = (b, t), P = B T. x̂_p ∈ R^n the normalised stream (ms 1), head W ∈ R^{V×n} (entries variance σ²,
multiplier absorbed), logits z_p = W(γ ⊙ x̂_p), loss c Σ_p CE(z_p, y_p), y uniform. With π_p = softmax(z_p):

    g_j = c Σ_p x̂_pj Σ_a W_aj (π_pa − 1[y_p = a]).

The gradient is linear in the target, so it splits exactly, g = N + M:

- **Noise** N = g − E_y g. Independent over positions; exactly ms_y(N_j) = c² Σ_p x̂_pj² s_j², s_j² = Var_a(W_aj).
  ms(N) = c² P σ² (1 − 1/V): the engine's exponent (σ ~ n^-1 gives n^-1), no cancellation, no bend.
- **Coherent** M = E_y g = the gradient under uniform soft targets (computable exactly by one backward pass).
  Linearising softmax at uniform, π − u ≈ (z − z̄)/V:
  M_j ≈ (c/V) Σ_p x̂_pj (W^T C W x̂_p)_j, C the centring matrix.
  - diagonal (k = j): c Σ_p x̂_pj² s_j² ≈ c P σ² (1 − 1/V). Same sign at every position and feature (Stein: a
    smaller gain shrinks the logits and lowers the expected loss). It adds over P where N adds as √P.
  - off-diagonal (k ≠ j): zero mean over W, ms (c/V)² σ⁴ (V − 1) Σ_{k≠j} S_jk², S = Σ_p x̂_p x̂_p^T.

Ratios to the noise part, with l² = n σ² the logits' ms and r_eff = tr(S)² / ‖S‖_F² the positions' effective rank:

    R(n) = ms(diag) / ms(N) = P σ² (1 − 1/V) = P l² (1 − 1/V) / n          (∝ n^-2 at σ ~ n^-1)
    K(n) = ms(offdiag) / ms(diag) ≈ (n / r_eff − 1) / (V − 1)
    ρ(n) = ms(M) / ms(N) ≈ R (1 + K);   R K ≈ P l² / (r_eff V)               (∝ n^-1)

R is `final_gain_bend`'s ratio; R K is not in it. So

    ms(g) = ms(N) (1 + ρ),   local slope = e − ½ d ln(1 + ρ) / d ln n  (e the engine's exponent),

between e and 2e while R dominates; **crossover width n\*: ρ(n\*) = 1**. Closed form with the diagonal alone:
n\* = n0 sqrt(P l0² (1 − 1/V) / n0) for logits ms l0² at width n0. Dropped: softmax's higher orders, relative O(l²)
(l ~ 1 at the base width, so the smallest widths are approximate).

"Cancellations at small width" restated: none. The per-feature sum over positions of cotangent × normalised input has
a zero-mean part (√P) and a positive-mean part (P); the small-width slope is the mean part, n^-2, mixing with n^-1.

**Control (a gain not followed by the readout).** For a gain upstream of `ln_f`, E_y loss ≈ log V + |C z|² / 2V and
E_W |C z|² = σ² (V − 1) |x̂_f|² = σ² (V − 1) n whatever the stream: the final norm removes the dependence, so there
is **no diagonal Stein term** (no R). What is left is the W-fluctuation's bilinear form, of the off-diagonal kind:
ρ_ctrl = O(P l² / (r_eff V)) ∝ n^-1, not n^-2.

## Protocol

- Shipped path: `derive_for(at_measurement(M.transformer(), BASE))`, `parameterize`, `GraphModel`; O4's setting
  (`experiments/eps_onset_check.py`: BASE vocab 32, d_model 16, heads 2, B 8, T 16, Adam's rules, cross-entropy at
  uniform targets via `validate.mean_loss`). Step-1 gradient at init (Adam's step-1 damped quantity is |g|).
- Widths d_model 32, 64, 128, 256, 512, 1024, 2048 (ratios 2..128); seeds 0, 1, 2; B ∈ {2, 8, 32} (headline B = 8).
- Phase 1 `predict.py` (forward only, no backward): per width R, K, linearised ρ from the init draw, and the
  closed-form R from the engine's `predicted_rms`; n\*; predicted slopes. Output committed (`PREDICTIONS.md`) before
  phase 2.
- Phase 2 `measure.py`: per gain (`ln_f`; controls `ln_attn0/1`, `ln_mlp0/1`) the gradient g (hard targets), M
  (uniform soft targets), N = g − M; RMS over entries, mean over seeds of the log. Second control: `ln_f` under a
  linear loss −c Σ t·z, t ~ N(0, 1) (cotangent independent of the logits: M ≡ 0).
- Slopes: least squares of log RMS on log n, per seed, mean ± sd.

## Frozen predictions (B = 8 unless said)

- P1 noise: slope of RMS N(ln_f) = e (engine's exponent for the gain's gradient, read from the derivation) within
  ±0.10 over 32–256 and over 256–2048.
- P2 ratio: measured ρ = ms(M)/ms(N) of `ln_f` within a factor 1.5 of phase 1's linearised ρ at n ≥ 64, factor 2 at 32.
- P3 slope: total `ln_f` slope = e + phase 1's bend (½ Δ ln(1 + ρ) / Δ ln n fitted on the same widths) within ±0.10
  over 32–256 and over 256–2048; measured n\* (ρ = 1, log-interpolated) within a factor 1.3 of phase 1's.
- P4 batch: n\* ∝ √P: n\*(B=32)/n\*(B=2) = 4 within a factor 1.4 (where both lie inside or are extrapolated from the
  nearest two widths).
- P5 control gains: ρ_ctrl < 0.25 ρ_lnf at n = 32 and 64 for each of the four upstream gains, and their bend
  |slope(g) − slope(N)| < 0.10 over 32–256.
- P6 linear loss: `ln_f` slope within ±0.10 of e over 32–256.

Verdict: DONE if P1–P3 and P5 hold (O4 explained as the derived term); NEGATIVE if the noise part itself reads
~n^-1.5 (P1 fails) or ρ misses (P2/P3 fail): then the anomaly is not this term. P4, P6 are reported either way.
No threshold changes after phase 2 starts; deviations from this protocol are listed in the report.
