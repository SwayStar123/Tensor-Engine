# Blind check: first-step constants and width exponents of single attention blocks

Master bbf02df, compiled verified core, torch 2.14.1. No engine code changed. Reproduce:
`python experiments/blind_attention/run_case.py CASE sgd|adam WIDTH mc|engine`, then `report.py` (full tables below).

Block: x (dense N(0,1), d) -> q, k, v -> scores = gamma q.k -> softmax -> attend -> merge -> W_o (8 outputs), squared
error on N(0, 10^2) targets (so the cotangent is the targets': y's own part is below 1%), batch 1 (and 2), T = 4, base
width 64, widths 64 / 256 / 1024. Cases (`cases.py`): sep, fused (one W_qkv sliced), scaled (declared factor
width^-1/2) / unscaled (declared 1), qknorm (RMS-normed q, k; head_dim grows), gqa (head_dim 8, heads grow, 2 query
heads per kv head), heads (same, ungrouped), headsnorm (QK-norm at fixed head_dim), rope, causal.

## Independent derivation (`reduced.py`)

d -> infinity at fixed T, B, outputs m and unit size. (i) x_t.x_u = d[t=u]: an input-reading weight with cotangent e_t
moves its pre-activation by -lr d e_t under SGD, |G|_F^2 = d Sum|e_t|^2. (ii) Adam's first step is -lr sign(G) and
E[sign(e.xi) xi_t] = sqrt(2/pi) e_t/|e|, so the pre-activation moves by -lr d sqrt(2/pi) e_ti/|e_.i| (norm over the
B T uses) and <G, sign G> = d sqrt(2/pi) Sum_i |e_.i|. (iii) Given the loss cotangent l the block is a sum of H_u iid
units (a kv head with its query heads), so E|dy|^2 = E_l[H_u E|dy_u|^2 + H_u(H_u-1)|E dy_u|^2]: an exact expectation
over unit-sized Gaussians (`reduced`). For separate projections at large head_dim, SGD is closed form (`closed_sgd`;
softmax moments of iid N(0, sigma_s^2) score rows by Gauss-Hermite quadrature), with S = Sum_h P_h P_h^T,
r_tu = O_h(v_u - o_t), M_t = Sum_h Sum_u p_tu^2 r_tu r_tu^T, a_tu = p_tu (v_u - o_t).O_h^T l_t:

- W_o, W_v: dy_t = -(lr_o a_v^2 + lr_v d std_o^2) d_h Sum_u S_tu l_u. The two steps are the same PSD kernel on the same
  l: fully coherent, rms(O+V) = rms(O) + rms(V).
- W_q, W_k: dscores_tu = -(kq + kk) a_tu, dy_t = -(kq + kk) M_t l_t, kq = lr_q d gamma^2 d_h a_k^2 (kk with a_q):
  query and key steps are identical in law.
- gains: lr |G|_F^2; all: plus the positive cross term 2 E l_t^T M_t S_tt l_t.

The torch MC (`mc.py`, autograd + forward-mode, forward tied to the shipped executor to 1e-15) agrees with this limit
within its standard error at width 1024 in every case (e.g. sep/SGD rms dy all 41.39 +- 0.41 vs 40.97; sep/Adam 86.37
+- 0.17 vs 86.14), and three seed blocks agree on the side of every mismatch below (`blocks` column).

## Verdicts

| case | exponents (init, first-step change, eps = gradient RMS) | SGD gains, step norms | Adam gains | rms dy per group | rms dy summed groups |
|---|---|---|---|---|---|
| sep, rope, causal | agree | agree (0.98-1.00) | **+7 to +19%** | W_q, W_k low (0.68-0.93), W_v Adam +15% | **0.66-0.70 (SGD), 0.82-0.93 (Adam)** |
| scaled = unscaled (abc-equivalent: identical numbers) | agree | agree | **+5 to +36%** | W_q, W_k 0.46-0.87 | **0.53-0.68, 0.74-0.88** |
| qknorm (head_dim grows) | agree | W_q, W_k -14% at d_h 16, -4% at 64 (vanishing) | +7 to +14% | as sep | as sep |
| gqa, heads | agree | W_q +5%, W_k +3% at gqa (fixed d_h = 8) | **+8 to +20%** | Adam W_q, W_k +14 to +19% | **0.67-0.69, 0.76-0.92** |
| headsnorm | agree | refused (correctly: the fixed-size norm's Jensen gap) | refused | - | - |
| fused | rules as sep (correct); scores' init read n^0, true n^-1/2 | refused | refused | - | - |

## Root causes

1. **Cross term with the readout missing** (`step_constants.py:1992-2000`, `StepConstants.function_space`). The
   coherent double sum runs over `mixed` parameters only; a readout (identity Jacobian) enters through `own` alone, so
   rms(W_o + W_v)^2 = rms(W_o)^2 + rms(W_v)^2 exactly (sep/SGD/256: 865.9 = 443.1 + 422.8; truth 1807 +- 26).
   Same class as the MLP finding; the one-block transformer shows it for unembed + W_down (0.75). General law: every
   parameter's first-order change is -K_P l with K_P PSD on the same l, so every pair, the readout included (its
   kernel is its inputs' Gram over uses times the identity on the logits), adds 2 E l^T K_P K_Q l: in the engine's own
   terms, aligned_P aligned_Q cross_factor(P, Q) with the readout's template its input use-kernel.
2. **Adam gain reads K independent uses** (`step_constants.py:1213`, `expected_l1`: `gamma_root_var(effective_uses,
   ...)`). E|G_ij| = sqrt(2/pi) E sqrt(delta^T S delta) depends on the whole spectrum of Gamma^1/2 S Gamma^1/2 (signal
   use-kernel Gamma, input use-kernel S), and on that kernel's own randomness per row, not on its trace
   sum(Gamma o S): the engine's root/sqrt(K) is the chi mean 0.940 for every parameter here, the truth for W_o is
   0.879 / 0.848 / 0.820 at score RMS 1 / 0.5 / 0.25 and sqrt(2/pi) = 0.798 at uniform attention (all uses share one
   input), which reproduces the measured +7.3% / +11.1%; the engine's own equicorrelated S gives 0.896 through the
   spectrum. General law: root = E_kernel E_g sqrt(Sum_u mu_u g_u^2), mu the eigenvalues of Gamma^1/2 S Gamma^1/2.
   The inflated gain feeds the aligned part of every Adam rms.
3. **Query / key function-space energy** (`primitives/softmax.py:44-45`, `primitives/contract.py:277`: the stated
   "drops the shared-input Gram term"). Exact law: both sides move the scores by the same -kappa a, so their energies
   are equal, kappa^2 E l^T M_t^2 l with tr M^2, not (tr M)^2 / m: the per-use Jacobian has rank at most
   heads (T - 1). The engine's two values differ (sep/SGD/256: W_q 2.37, W_k 2.64, truth 2.62 each in the limit) and
   fall to 0.46-0.66 of the measurement at sharp scores (scaled, causal). Stated by the engine as a lower bound.
4. **Spurious refusal** (`use_kernels.py:193-198`, `_psd`): the band 16 n eps max|lambda| covers the
   eigendecomposition's rounding only, not the kernel's construction: sep/SGD refuses at width 1024 (eigenvalue
   -1.5e-11, after 822 s) and at base width 128.
5. **Fused QKV** (`provenance.py:996-1003, 1142`): disjoint slices of one matrix are read as coherent operands (the
   documented over-approximation), so the scores' init exponent reads 0 (measured -0.50 +- 0.003) and the constants are
   refused; the rules equal sep's, and the block is function-identical to sep at one lr (MC confirms).
6. Minor: QK-norm over a growing head_dim drops an O(1/d_h) inverse-chi^2 moment in the SGD gain; at fixed head_dim 8
   the per-head key Gram does not self-average (gqa SGD gain W_q +5.2 +- 1.3%); SGD rms dy W_v reads 0.83-0.95.
   `step_constants` takes ~5-15 min per shape whenever the score RMS is not a tabulated value.

One-block transformer (`small_transformer.py`, engine vs the shipped measurement, SGD, width 64, 30 seeds; no closed
form): rms all 0.70, unembed + W_down 0.75, W_q 0.47, W_k 0.45, gains 0.80-0.99.

## Full tables

limit: closed form where derived, else the reduced limit's expectation. blocks: engine below (<) or above (>) each of the three MC seed blocks.

### sep / sgd

| reading | width | limit | torch MC | engine | engine / MC | blocks |
|---|---|---|---|---|---|---|
| gain W_q | 64 | 132.5 (closed) | 134.2 +- 1.5 | 133.1 | 0.991 +- 0.011 | <<< |
| gain W_q | 256 | 36.84 (closed) | 37.34 +- 0.42 | 36.86 | 0.987 +- 0.011 | <<< |
| gain W_q | 1024 | 9.361 (closed) | 9.431 +- 0.14 | refused |  |  |
| step norm W_q | 64 | 11.51 (closed) | 11.58 +- 0.065 | 11.53 | 0.996 +- 0.006 | <<< |
| step norm W_q | 256 | 6.069 (closed) | 6.111 +- 0.035 | 6.071 | 0.994 +- 0.006 | <<< |
| step norm W_q | 1024 | 3.06 (closed) | 3.071 +- 0.023 | refused |  |  |
| gain W_k | 64 | 132.5 (closed) | 136.2 +- 1.5 | 133.1 | 0.977 +- 0.011 | <<< |
| gain W_k | 256 | 36.84 (closed) | 37.39 +- 0.43 | 36.86 | 0.986 +- 0.011 | ><< |
| gain W_k | 1024 | 9.361 (closed) | 9.446 +- 0.14 | refused |  |  |
| step norm W_k | 64 | 11.51 (closed) | 11.67 +- 0.065 | 11.53 | 0.988 +- 0.006 | <<< |
| step norm W_k | 256 | 6.069 (closed) | 6.115 +- 0.035 | 6.071 | 0.993 +- 0.006 | ><< |
| step norm W_k | 1024 | 3.06 (closed) | 3.073 +- 0.023 | refused |  |  |
| gain W_v | 64 | 313.6 (closed) | 322 +- 2.7 | 316.3 | 0.982 +- 0.008 | ><< |
| gain W_v | 256 | 235 (closed) | 237.3 +- 2.9 | 235.5 | 0.993 +- 0.012 | <<< |
| gain W_v | 1024 | 209.2 (closed) | 213.4 +- 4.1 | refused |  |  |
| step norm W_v | 64 | 17.71 (closed) | 17.94 +- 0.074 | 17.79 | 0.991 +- 0.004 | ><< |
| step norm W_v | 256 | 15.33 (closed) | 15.4 +- 0.094 | 15.35 | 0.996 +- 0.006 | <<< |
| step norm W_v | 1024 | 14.46 (closed) | 14.61 +- 0.14 | refused |  |  |
| gain W_o | 64 | 313.6 (closed) | 321.4 +- 2.7 | 316.3 | 0.984 +- 0.008 | ><< |
| gain W_o | 256 | 235 (closed) | 236.4 +- 2.9 | 235.5 | 0.996 +- 0.012 | ><> |
| gain W_o | 1024 | 209.2 (closed) | 212.4 +- 4 | refused |  |  |
| step norm W_o | 64 | 17.71 (closed) | 17.93 +- 0.074 | 17.79 | 0.992 +- 0.004 | ><< |
| step norm W_o | 256 | 7.665 (closed) | 7.687 +- 0.047 | 7.674 | 0.998 +- 0.006 | ><> |
| step norm W_o | 1024 | 3.616 (closed) | 3.643 +- 0.035 | refused |  |  |
| rms dy all | 64 | 59.04 (closed) | 64.64 +- 0.41 | 42.99 | 0.665 +- 0.004 | <<< |
| rms dy all | 256 | 44.25 (closed) | 44.94 +- 0.32 | 30.8 | 0.685 +- 0.005 | <<< |
| rms dy all | 1024 | 40.97 (closed) | 41.39 +- 0.41 | refused |  |  |
| rms dscores all | 64 | 24.19 (reduced) | 27.44 +- 0.21 | - |  |  |
| rms dscores all | 256 | 12.37 (reduced) | 12.81 +- 0.083 | - |  |  |
| rms dscores all | 1024 | 6.151 (reduced) | 6.223 +- 0.049 | refused |  |  |
| rms dy W_q | 64 | 10.39 (closed) | 12.74 +- 0.17 | 9.15 | 0.718 +- 0.010 | <<< |
| rms dy W_q | 256 | 2.62 (closed) | 2.81 +- 0.029 | 2.368 | 0.842 +- 0.009 | <<< |
| rms dy W_q | 1024 | 0.6341 (closed) | 0.6425 +- 0.0077 | refused |  |  |
| rms dscores W_q | 64 | 11.51 (closed) | 14.52 +- 0.12 | - |  |  |
| rms dscores W_q | 256 | 6.069 (closed) | 6.519 +- 0.043 | - |  |  |
| rms dscores W_q | 1024 | 3.06 (closed) | 3.123 +- 0.025 | refused |  |  |
| rms dy W_k | 64 | 10.39 (closed) | 13.4 +- 0.19 | 9.749 | 0.728 +- 0.010 | <<< |
| rms dy W_k | 256 | 2.62 (closed) | 2.84 +- 0.029 | 2.637 | 0.928 +- 0.010 | <<< |
| rms dy W_k | 1024 | 0.6341 (closed) | 0.6459 +- 0.0079 | refused |  |  |
| rms dscores W_k | 64 | 11.51 (closed) | 14.68 +- 0.12 | - |  |  |
| rms dscores W_k | 256 | 6.069 (closed) | 6.525 +- 0.044 | - |  |  |
| rms dscores W_k | 1024 | 3.06 (closed) | 3.129 +- 0.025 | refused |  |  |
| rms dy W_v | 64 | 23.64 (closed) | 26.55 +- 0.18 | 23.02 | 0.867 +- 0.006 | <<< |
| rms dy W_v | 256 | 20.96 (closed) | 21.56 +- 0.16 | 20.56 | 0.954 +- 0.007 | <<< |
| rms dy W_v | 1024 | 20.24 (closed) | 20.55 +- 0.21 | refused |  |  |
| rms dy W_o | 64 | 23.64 (closed) | 25.21 +- 0.18 | 24 | 0.952 +- 0.007 | <<< |
| rms dy W_o | 256 | 20.96 (closed) | 21.19 +- 0.16 | 21.05 | 0.993 +- 0.007 | <<< |
| rms dy W_o | 1024 | 20.24 (closed) | 20.39 +- 0.2 | refused |  |  |
| rms dy W_o+W_v | 64 | 47.28 (closed) | 50.57 +- 0.32 | 33.26 | 0.658 +- 0.004 | <<< |
| rms dy W_o+W_v | 256 | 41.92 (closed) | 42.51 +- 0.31 | 29.43 | 0.692 +- 0.005 | <<< |
| rms dy W_o+W_v | 1024 | 40.47 (closed) | 40.89 +- 0.41 | refused |  |  |
| rms dy W_q+W_k | 64 | 20.77 (closed) | 25.32 +- 0.33 | 18.52 | 0.732 +- 0.010 | <<< |
| rms dy W_q+W_k | 256 | 5.239 (closed) | 5.603 +- 0.057 | 4.865 | 0.868 +- 0.009 | <<< |
| rms dy W_q+W_k | 1024 | 1.268 (closed) | 1.286 +- 0.015 | refused |  |  |
| rms dscores W_q+W_k | 64 | 23.02 (closed) | 27.44 +- 0.21 | - |  |  |
| rms dscores W_q+W_k | 256 | 12.14 (closed) | 12.81 +- 0.083 | - |  |  |
| rms dscores W_q+W_k | 1024 | 6.119 (closed) | 6.223 +- 0.049 | refused |  |  |

engine refusal: `FirstStepRefused: a use structure with eigenvalue -1.523e-11: not a covariance`

#### exponents sep / sgd (MC slope 256 -> 1024)

rules: W_q: init -0.5, lr 0.0, eps None; W_k: init -0.5, lr 0.0, eps None; W_v: init -0.5, lr 0.0, eps None; W_o: init -1.0, lr -1.0, eps None; score factor {'scores': -1.0}

| quantity | MC slope | limit's slope, same widths | engine exponent |
|---|---|---|---|
| scores at init | -0.503 +- 0.003 | -0.501 +- 0.001 | -0.5 |
| y at init | -0.544 +- 0.008 | - | -0.5 |
| first-step dscores (all) | -0.521 +- 0.007 | -0.504 +- 0.003 | -0.5 |
| first-step dy (all) | -0.059 +- 0.009 | -0.060 +- 0.006 | 0.0 |
| gradient RMS W_q (engine: eps) | -1.496 +- 0.007 | -1.494 +- 0.003 | None |
| gradient RMS W_k (engine: eps) | -1.496 +- 0.007 | -1.494 +- 0.003 | None |
| gradient RMS W_v (engine: eps) | -1.038 +- 0.008 | -1.042 +- 0.006 | None |
| gradient RMS W_o (engine: eps) | -0.039 +- 0.008 | -0.042 +- 0.006 | None |

### sep / sgd_b2

| reading | width | limit | torch MC | engine | engine / MC | blocks |
|---|---|---|---|---|---|---|
| gain W_q | 64 | 66.27 (closed) | 67.71 +- 0.53 | 66.53 | 0.983 +- 0.008 | <<< |
| gain W_q | 256 | 18.42 (closed) | 18.53 +- 0.15 | 18.43 | 0.995 +- 0.008 | <<> |
| step norm W_q | 64 | 8.14 (closed) | 8.229 +- 0.032 | 8.156 | 0.991 +- 0.004 | <<< |
| step norm W_q | 256 | 4.292 (closed) | 4.304 +- 0.017 | 4.293 | 0.997 +- 0.004 | <<> |
| gain W_k | 64 | 66.27 (closed) | 68.63 +- 0.54 | 66.53 | 0.969 +- 0.008 | <<< |
| gain W_k | 256 | 18.42 (closed) | 18.59 +- 0.15 | 18.43 | 0.991 +- 0.008 | <<> |
| step norm W_k | 64 | 8.14 (closed) | 8.284 +- 0.033 | 8.156 | 0.985 +- 0.004 | <<< |
| step norm W_k | 256 | 4.292 (closed) | 4.312 +- 0.018 | 4.293 | 0.996 +- 0.004 | <<> |
| gain W_v | 64 | 156.8 (closed) | 158.4 +- 0.97 | 158.2 | 0.998 +- 0.006 | >>< |
| gain W_v | 256 | 117.5 (closed) | 117.4 +- 0.98 | 117.8 | 1.003 +- 0.008 | <>> |
| step norm W_v | 64 | 12.52 (closed) | 12.59 +- 0.038 | 12.58 | 0.999 +- 0.003 | >>< |
| step norm W_v | 256 | 10.84 (closed) | 10.84 +- 0.045 | 10.85 | 1.002 +- 0.004 | <>> |
| gain W_o | 64 | 156.8 (closed) | 158.7 +- 0.96 | 158.2 | 0.997 +- 0.006 | >>< |
| gain W_o | 256 | 117.5 (closed) | 117.4 +- 0.97 | 117.8 | 1.003 +- 0.008 | >>> |
| step norm W_o | 64 | 12.52 (closed) | 12.6 +- 0.038 | 12.58 | 0.998 +- 0.003 | >>< |
| step norm W_o | 256 | 5.42 (closed) | 5.418 +- 0.022 | 5.426 | 1.002 +- 0.004 | >>> |
| rms dy all | 64 | 29.52 (closed) | 32.27 +- 0.14 | 21.71 | 0.673 +- 0.003 | <<< |
| rms dy all | 256 | 22.12 (closed) | 22.39 +- 0.11 | 15.44 | 0.689 +- 0.003 | <<< |
| rms dscores all | 64 | 12.1 (reduced) | 13.79 +- 0.073 | - |  |  |
| rms dscores all | 256 | 6.205 (reduced) | 6.387 +- 0.029 | - |  |  |
| rms dy W_q | 64 | 5.194 (closed) | 6.36 +- 0.06 | 4.632 | 0.728 +- 0.007 | <<< |
| rms dy W_q | 256 | 1.31 (closed) | 1.386 +- 0.0097 | 1.19 | 0.859 +- 0.006 | <<< |
| rms dscores W_q | 64 | 5.756 (closed) | 7.302 +- 0.042 | - |  |  |
| rms dscores W_q | 256 | 3.035 (closed) | 3.246 +- 0.015 | - |  |  |
| rms dy W_k | 64 | 5.194 (closed) | 6.674 +- 0.061 | 4.928 | 0.738 +- 0.007 | <<< |
| rms dy W_k | 256 | 1.31 (closed) | 1.408 +- 0.01 | 1.324 | 0.941 +- 0.007 | <<< |
| rms dscores W_k | 64 | 5.756 (closed) | 7.396 +- 0.042 | - |  |  |
| rms dscores W_k | 256 | 3.035 (closed) | 3.259 +- 0.016 | - |  |  |
| rms dy W_v | 64 | 11.82 (closed) | 13.22 +- 0.067 | 11.7 | 0.885 +- 0.004 | <<< |
| rms dy W_v | 256 | 10.48 (closed) | 10.72 +- 0.056 | 10.31 | 0.962 +- 0.005 | <<< |
| rms dy W_o | 64 | 11.82 (closed) | 12.73 +- 0.064 | 12.16 | 0.955 +- 0.005 | <<< |
| rms dy W_o | 256 | 10.48 (closed) | 10.6 +- 0.054 | 10.55 | 0.995 +- 0.005 | <<< |
| rms dy W_o+W_v | 64 | 23.64 (closed) | 25.28 +- 0.12 | 16.88 | 0.667 +- 0.003 | <<< |
| rms dy W_o+W_v | 256 | 20.96 (closed) | 21.19 +- 0.11 | 14.75 | 0.696 +- 0.003 | <<< |
| rms dy W_q+W_k | 64 | 10.39 (closed) | 12.63 +- 0.11 | 9.317 | 0.738 +- 0.006 | <<< |
| rms dy W_q+W_k | 256 | 2.62 (closed) | 2.77 +- 0.02 | 2.439 | 0.881 +- 0.006 | <<< |
| rms dscores W_q+W_k | 64 | 11.51 (closed) | 13.79 +- 0.073 | - |  |  |
| rms dscores W_q+W_k | 256 | 6.069 (closed) | 6.387 +- 0.029 | - |  |  |

### sep / adam

| reading | width | limit | torch MC | engine | engine / MC | blocks |
|---|---|---|---|---|---|---|
| gain W_q | 64 | 470.3 (reduced) | 473.6 +- 2.3 | 553.7 | 1.169 +- 0.006 | >>> |
| gain W_q | 256 | 257.3 (reduced) | 258.1 +- 1.4 | 291.4 | 1.129 +- 0.006 | >>> |
| gain W_q | 1024 | 130.8 (reduced) | 131 +- 0.96 | refused |  |  |
| step norm W_q | 64 | 64 (reduced) | 64 +- 0 | 64 | 1.000 +- 0.000 | === |
| step norm W_q | 256 | 64 (reduced) | 64 +- 0 | 64 | 1.000 +- 0.000 | === |
| step norm W_q | 1024 | 64 (reduced) | 64 +- 0 | refused |  |  |
| gain W_k | 64 | 471.7 (reduced) | 475.1 +- 2.4 | 553.7 | 1.165 +- 0.006 | >>> |
| gain W_k | 256 | 257.4 (reduced) | 257.8 +- 1.4 | 291.4 | 1.130 +- 0.006 | >>> |
| gain W_k | 1024 | 130.9 (reduced) | 131 +- 0.97 | refused |  |  |
| step norm W_k | 64 | 64 (reduced) | 64 +- 0 | 64 | 1.000 +- 0.000 | === |
| step norm W_k | 256 | 64 (reduced) | 64 +- 0 | 64 | 1.000 +- 0.000 | === |
| step norm W_k | 1024 | 64 (reduced) | 64 +- 0 | refused |  |  |
| gain W_v | 64 | 762.8 (reduced) | 775.9 +- 3 | 853.7 | 1.100 +- 0.004 | >>> |
| gain W_v | 256 | 641.7 (reduced) | 646.6 +- 3.7 | 736.7 | 1.139 +- 0.007 | >>> |
| gain W_v | 1024 | 585.9 (reduced) | 593.8 +- 5.6 | refused |  |  |
| step norm W_v | 64 | 64 (reduced) | 64 +- 0 | 64 | 1.000 +- 0.000 | === |
| step norm W_v | 256 | 64 (reduced) | 64 +- 0 | 64 | 1.000 +- 0.000 | === |
| step norm W_v | 1024 | 64 (reduced) | 64 +- 0 | refused |  |  |
| gain W_o | 64 | 278.6 (reduced) | 281.3 +- 1.1 | 301.9 | 1.073 +- 0.004 | >>> |
| gain W_o | 256 | 234.2 (reduced) | 234.5 +- 1.4 | 260.5 | 1.111 +- 0.006 | >>> |
| gain W_o | 1024 | 213.4 (reduced) | 217.6 +- 2.2 | refused |  |  |
| step norm W_o | 64 | 22.63 (reduced) | 22.63 +- 0 | 22.63 | 1.000 +- 0.000 | === |
| step norm W_o | 256 | 11.31 (reduced) | 11.31 +- 0 | 11.31 | 1.000 +- 0.000 | === |
| step norm W_o | 1024 | 5.657 (reduced) | 5.657 +- 0 | refused |  |  |
| rms dy all | 64 | 131.9 (reduced) | 135.6 +- 0.37 | 121.5 | 0.896 +- 0.002 | <<< |
| rms dy all | 256 | 97.46 (reduced) | 97.86 +- 0.21 | 86.95 | 0.888 +- 0.002 | <<< |
| rms dy all | 1024 | 86.14 (reduced) | 86.37 +- 0.17 | refused |  |  |
| rms dscores all | 64 | 95.18 (reduced) | 100.9 +- 0.21 | - |  |  |
| rms dscores all | 256 | 91.8 (reduced) | 93.24 +- 0.14 | - |  |  |
| rms dscores all | 1024 | 90.83 (reduced) | 91.26 +- 0.11 | refused |  |  |
| rms dy W_q | 64 | 37.56 (reduced) | 39.47 +- 0.18 | 38.18 | 0.967 +- 0.004 | <<< |
| rms dy W_q | 256 | 18.14 (reduced) | 18.46 +- 0.076 | 18.72 | 1.014 +- 0.004 | >>> |
| rms dy W_q | 1024 | 8.735 (reduced) | 8.729 +- 0.042 | refused |  |  |
| rms dscores W_q | 64 | 50.29 (reduced) | 53.3 +- 0.12 | - |  |  |
| rms dscores W_q | 256 | 46.61 (reduced) | 47.41 +- 0.075 | - |  |  |
| rms dscores W_q | 1024 | 45.59 (reduced) | 45.81 +- 0.058 | refused |  |  |
| rms dy W_k | 64 | 38.98 (reduced) | 40.87 +- 0.19 | 40.57 | 0.993 +- 0.005 | <<< |
| rms dy W_k | 256 | 18.32 (reduced) | 18.59 +- 0.077 | 20.85 | 1.122 +- 0.005 | >>> |
| rms dy W_k | 1024 | 8.756 (reduced) | 8.746 +- 0.043 | refused |  |  |
| rms dscores W_k | 64 | 50.27 (reduced) | 53.33 +- 0.12 | - |  |  |
| rms dscores W_k | 256 | 46.61 (reduced) | 47.31 +- 0.075 | - |  |  |
| rms dscores W_k | 1024 | 45.6 (reduced) | 45.82 +- 0.057 | refused |  |  |
| rms dy W_v | 64 | 59.53 (reduced) | 60.58 +- 0.16 | 62.14 | 1.026 +- 0.003 | >>> |
| rms dy W_v | 256 | 55.87 (reduced) | 56.08 +- 0.11 | 64.31 | 1.147 +- 0.002 | >>> |
| rms dy W_v | 1024 | 56.45 (reduced) | 56.54 +- 0.093 | refused |  |  |
| rms dy W_o | 64 | 22.31 (reduced) | 22.56 +- 0.068 | 21.63 | 0.959 +- 0.003 | <<< |
| rms dy W_o | 256 | 22.27 (reduced) | 22.28 +- 0.059 | 21.92 | 0.984 +- 0.003 | <<< |
| rms dy W_o | 1024 | 23.42 (reduced) | 23.48 +- 0.063 | refused |  |  |
| rms dy W_o+W_v | 64 | 79.25 (reduced) | 80.44 +- 0.2 | 65.79 | 0.818 +- 0.002 | <<< |
| rms dy W_o+W_v | 256 | 76.24 (reduced) | 76.41 +- 0.15 | 67.94 | 0.889 +- 0.002 | <<< |
| rms dy W_o+W_v | 1024 | 77.66 (reduced) | 77.93 +- 0.14 | refused |  |  |
| rms dy W_q+W_k | 64 | 75 (reduced) | 78.62 +- 0.34 | 77.12 | 0.981 +- 0.004 | <<< |
| rms dy W_q+W_k | 256 | 36.24 (reduced) | 36.82 +- 0.15 | 38.47 | 1.045 +- 0.004 | >>> |
| rms dy W_q+W_k | 1024 | 17.46 (reduced) | 17.45 +- 0.084 | refused |  |  |
| rms dscores W_q+W_k | 64 | 95.18 (reduced) | 100.9 +- 0.21 | - |  |  |
| rms dscores W_q+W_k | 256 | 91.8 (reduced) | 93.24 +- 0.14 | - |  |  |
| rms dscores W_q+W_k | 1024 | 90.83 (reduced) | 91.26 +- 0.11 | refused |  |  |

engine refusal: `FirstStepRefused: a use structure with eigenvalue -1.523e-11: not a covariance`

#### exponents sep / adam (MC slope 256 -> 1024)

rules: W_q: init -0.5, lr -1.0, eps -1.5; W_k: init -0.5, lr -1.0, eps -1.5; W_v: init -0.5, lr -1.0, eps -1.0; W_o: init -1.0, lr -1.0, eps 0.0; score factor {'scores': -1.0}

| quantity | MC slope | limit's slope, same widths | engine exponent |
|---|---|---|---|
| scores at init | -0.503 +- 0.003 | -0.501 +- 0.001 | -0.5 |
| y at init | -0.544 +- 0.008 | - | -0.5 |
| first-step dscores (all) | -0.015 +- 0.001 | -0.008 +- 0.000 | 0.0 |
| first-step dy (all) | -0.090 +- 0.002 | -0.089 +- 0.001 | 0.0 |
| gradient RMS W_q (engine: eps) | -1.496 +- 0.007 | -1.494 +- 0.003 | -1.5 |
| gradient RMS W_k (engine: eps) | -1.496 +- 0.007 | -1.494 +- 0.003 | -1.5 |
| gradient RMS W_v (engine: eps) | -1.038 +- 0.008 | -1.042 +- 0.006 | -1.0 |
| gradient RMS W_o (engine: eps) | -0.039 +- 0.008 | -0.042 +- 0.006 | 0.0 |

### sep / adam_b2

| reading | width | limit | torch MC | engine | engine / MC | blocks |
|---|---|---|---|---|---|---|
| gain W_q | 64 | 361.7 (reduced) | 366.5 +- 1.3 | 403.7 | 1.102 +- 0.004 | >>> |
| gain W_q | 256 | 197.4 (reduced) | 196.6 +- 0.77 | 212.5 | 1.081 +- 0.004 | >>> |
| step norm W_q | 64 | 64 (reduced) | 64 +- 0 | 64 | 1.000 +- 0.000 | === |
| step norm W_q | 256 | 64 (reduced) | 64 +- 0 | 64 | 1.000 +- 0.000 | === |
| gain W_k | 64 | 362.5 (reduced) | 367.6 +- 1.3 | 403.7 | 1.098 +- 0.004 | >>> |
| gain W_k | 256 | 197.5 (reduced) | 196.7 +- 0.77 | 212.5 | 1.080 +- 0.004 | >>> |
| step norm W_k | 64 | 64 (reduced) | 64 +- 0 | 64 | 1.000 +- 0.000 | === |
| step norm W_k | 256 | 64 (reduced) | 64 +- 0 | 64 | 1.000 +- 0.000 | === |
| gain W_v | 64 | 570.6 (reduced) | 579 +- 1.7 | 622.5 | 1.075 +- 0.003 | >>> |
| gain W_v | 256 | 489.8 (reduced) | 490 +- 2 | 537.2 | 1.096 +- 0.004 | >>> |
| step norm W_v | 64 | 64 (reduced) | 64 +- 0 | 64 | 1.000 +- 0.000 | === |
| step norm W_v | 256 | 64 (reduced) | 64 +- 0 | 64 | 1.000 +- 0.000 | === |
| gain W_o | 64 | 208 (reduced) | 210.9 +- 0.62 | 220.1 | 1.043 +- 0.003 | >>> |
| gain W_o | 256 | 178.7 (reduced) | 178.4 +- 0.73 | 189.9 | 1.065 +- 0.004 | >>> |
| step norm W_o | 64 | 22.63 (reduced) | 22.63 +- 0 | 22.63 | 1.000 +- 0.000 | === |
| step norm W_o | 256 | 11.31 (reduced) | 11.31 +- 0 | 11.31 | 1.000 +- 0.000 | === |
| rms dy all | 64 | 100.7 (reduced) | 104.6 +- 0.22 | 89.31 | 0.854 +- 0.002 | <<< |
| rms dy all | 256 | 74.96 (reduced) | 75.36 +- 0.12 | 63.66 | 0.845 +- 0.001 | <<< |
| rms dscores all | 64 | 70.7 (reduced) | 76.05 +- 0.11 | - |  |  |
| rms dscores all | 256 | 68.19 (reduced) | 69.52 +- 0.071 | - |  |  |
| rms dy W_q | 64 | 29.21 (reduced) | 31.14 +- 0.11 | 28.18 | 0.905 +- 0.003 | <<< |
| rms dy W_q | 256 | 13.91 (reduced) | 14.14 +- 0.042 | 13.72 | 0.971 +- 0.003 | <<< |
| rms dscores W_q | 64 | 37.46 (reduced) | 40.34 +- 0.067 | - |  |  |
| rms dscores W_q | 256 | 34.65 (reduced) | 35.36 +- 0.039 | - |  |  |
| rms dy W_k | 64 | 30.32 (reduced) | 32.21 +- 0.11 | 29.9 | 0.928 +- 0.003 | <<< |
| rms dy W_k | 256 | 14.04 (reduced) | 14.27 +- 0.042 | 15.27 | 1.070 +- 0.003 | >>> |
| rms dscores W_k | 64 | 37.45 (reduced) | 40.43 +- 0.067 | - |  |  |
| rms dscores W_k | 256 | 34.65 (reduced) | 35.33 +- 0.039 | - |  |  |
| rms dy W_v | 64 | 45.21 (reduced) | 46.48 +- 0.096 | 46.06 | 0.991 +- 0.002 | <<< |
| rms dy W_v | 256 | 43.4 (reduced) | 43.58 +- 0.069 | 47.02 | 1.079 +- 0.002 | >>> |
| rms dy W_o | 64 | 16.76 (reduced) | 17.12 +- 0.038 | 16.42 | 0.959 +- 0.002 | <<< |
| rms dy W_o | 256 | 16.64 (reduced) | 16.72 +- 0.03 | 16.52 | 0.988 +- 0.002 | <<< |
| rms dy W_o+W_v | 64 | 60.25 (reduced) | 61.79 +- 0.12 | 48.9 | 0.791 +- 0.002 | <<< |
| rms dy W_o+W_v | 256 | 59.07 (reduced) | 59.3 +- 0.087 | 49.83 | 0.840 +- 0.001 | <<< |
| rms dy W_q+W_k | 64 | 58.2 (reduced) | 61.86 +- 0.21 | 56.58 | 0.915 +- 0.003 | <<< |
| rms dy W_q+W_k | 256 | 27.76 (reduced) | 28.22 +- 0.082 | 28.12 | 0.996 +- 0.003 | <<< |
| rms dscores W_q+W_k | 64 | 70.7 (reduced) | 76.05 +- 0.11 | - |  |  |
| rms dscores W_q+W_k | 256 | 68.19 (reduced) | 69.52 +- 0.071 | - |  |  |

### fused / sgd

| reading | width | limit | torch MC | engine | engine / MC | blocks |
|---|---|---|---|---|---|---|
| gain W_qkv | 64 | 568 (reduced) | 592.4 +- 4.6 | refused |  |  |
| gain W_qkv | 256 | 307.4 (reduced) | 312 +- 3.3 | refused |  |  |
| gain W_qkv | 1024 | 226.5 (reduced) | 232.3 +- 4.2 | - |  |  |
| step norm W_qkv | 64 | 23.83 (reduced) | 24.34 +- 0.095 | refused |  |  |
| step norm W_qkv | 256 | 17.53 (reduced) | 17.66 +- 0.094 | refused |  |  |
| step norm W_qkv | 1024 | 15.05 (reduced) | 15.24 +- 0.14 | - |  |  |
| gain W_o | 64 | 313.6 (closed) | 321.4 +- 2.7 | refused |  |  |
| gain W_o | 256 | 235 (closed) | 236.4 +- 2.9 | refused |  |  |
| gain W_o | 1024 | 209.2 (closed) | 212.4 +- 4 | - |  |  |
| step norm W_o | 64 | 17.71 (closed) | 17.93 +- 0.074 | refused |  |  |
| step norm W_o | 256 | 7.665 (closed) | 7.687 +- 0.047 | refused |  |  |
| step norm W_o | 1024 | 3.616 (closed) | 3.643 +- 0.035 | - |  |  |
| rms dy all | 64 | 59.04 (closed) | 64.64 +- 0.41 | refused |  |  |
| rms dy all | 256 | 44.25 (closed) | 44.94 +- 0.32 | refused |  |  |
| rms dy all | 1024 | 40.97 (closed) | 41.39 +- 0.41 | - |  |  |
| rms dscores all | 64 | 24.19 (reduced) | 27.44 +- 0.21 | refused |  |  |
| rms dscores all | 256 | 12.37 (reduced) | 12.81 +- 0.083 | refused |  |  |
| rms dscores all | 1024 | 6.151 (reduced) | 6.223 +- 0.049 | - |  |  |
| rms dy W_qkv | 64 | 39.74 (reduced) | 43.21 +- 0.34 | refused |  |  |
| rms dy W_qkv | 256 | 23.89 (reduced) | 24.26 +- 0.18 | refused |  |  |
| rms dy W_qkv | 1024 | 20.77 (reduced) | 21.07 +- 0.21 | - |  |  |
| rms dscores W_qkv | 64 | 24.19 (reduced) | 27.44 +- 0.21 | refused |  |  |
| rms dscores W_qkv | 256 | 12.37 (reduced) | 12.81 +- 0.083 | refused |  |  |
| rms dscores W_qkv | 1024 | 6.151 (reduced) | 6.223 +- 0.049 | - |  |  |
| rms dy W_o | 64 | 23.64 (closed) | 25.21 +- 0.18 | refused |  |  |
| rms dy W_o | 256 | 20.96 (closed) | 21.19 +- 0.16 | refused |  |  |
| rms dy W_o | 1024 | 20.24 (closed) | 20.39 +- 0.2 | - |  |  |

engine refusal: `FirstStepRefused: scores: contract reads its sum as a CLT sum, but it is coherent at init (operands share W_qkv): its first-step constant has no rule for correlated operands`

#### exponents fused / sgd (MC slope 256 -> 1024)

rules: W_qkv: init -0.5, lr 0.0, eps None; W_o: init -1.0, lr -1.0, eps None; score factor {'scores': -1.0}

| quantity | MC slope | limit's slope, same widths | engine exponent |
|---|---|---|---|
| scores at init | -0.503 +- 0.003 | -0.501 +- 0.001 | 0.0 |
| y at init | -0.544 +- 0.008 | - | -0.5 |
| first-step dscores (all) | -0.521 +- 0.007 | -0.504 +- 0.003 | 0.0 |
| first-step dy (all) | -0.059 +- 0.009 | -0.060 +- 0.006 | 0.0 |
| gradient RMS W_qkv (engine: eps) | -1.106 +- 0.008 | - | None |
| gradient RMS W_o (engine: eps) | -0.039 +- 0.008 | -0.042 +- 0.006 | None |

### fused / adam

| reading | width | limit | torch MC | engine | engine / MC | blocks |
|---|---|---|---|---|---|---|
| gain W_qkv | 64 | 1705 (reduced) | 1725 +- 6.5 | refused |  |  |
| gain W_qkv | 256 | 1156 (reduced) | 1162 +- 5.5 | refused |  |  |
| gain W_qkv | 1024 | 847.6 (reduced) | 855.8 +- 6.5 | - |  |  |
| step norm W_qkv | 64 | 110.9 (reduced) | 110.9 +- 0 | refused |  |  |
| step norm W_qkv | 256 | 110.9 (reduced) | 110.9 +- 0 | refused |  |  |
| step norm W_qkv | 1024 | 110.9 (reduced) | 110.9 +- 0 | - |  |  |
| gain W_o | 64 | 278.6 (reduced) | 281.3 +- 1.1 | refused |  |  |
| gain W_o | 256 | 234.2 (reduced) | 234.5 +- 1.4 | refused |  |  |
| gain W_o | 1024 | 213.4 (reduced) | 217.6 +- 2.2 | - |  |  |
| step norm W_o | 64 | 22.63 (reduced) | 22.63 +- 0 | refused |  |  |
| step norm W_o | 256 | 11.31 (reduced) | 11.31 +- 0 | refused |  |  |
| step norm W_o | 1024 | 5.657 (reduced) | 5.657 +- 0 | - |  |  |
| rms dy all | 64 | 131.9 (reduced) | 135.6 +- 0.37 | refused |  |  |
| rms dy all | 256 | 97.46 (reduced) | 97.86 +- 0.21 | refused |  |  |
| rms dy all | 1024 | 86.14 (reduced) | 86.37 +- 0.17 | - |  |  |
| rms dscores all | 64 | 95.18 (reduced) | 100.9 +- 0.21 | refused |  |  |
| rms dscores all | 256 | 91.8 (reduced) | 93.24 +- 0.14 | refused |  |  |
| rms dscores all | 1024 | 90.83 (reduced) | 91.26 +- 0.11 | - |  |  |
| rms dy W_qkv | 64 | 115.3 (reduced) | 119 +- 0.36 | refused |  |  |
| rms dy W_qkv | 256 | 78.65 (reduced) | 79.12 +- 0.19 | refused |  |  |
| rms dy W_qkv | 1024 | 65.48 (reduced) | 65.54 +- 0.13 | - |  |  |
| rms dscores W_qkv | 64 | 95.18 (reduced) | 100.9 +- 0.21 | refused |  |  |
| rms dscores W_qkv | 256 | 91.8 (reduced) | 93.24 +- 0.14 | refused |  |  |
| rms dscores W_qkv | 1024 | 90.83 (reduced) | 91.26 +- 0.11 | - |  |  |
| rms dy W_o | 64 | 22.31 (reduced) | 22.56 +- 0.068 | refused |  |  |
| rms dy W_o | 256 | 22.27 (reduced) | 22.28 +- 0.059 | refused |  |  |
| rms dy W_o | 1024 | 23.42 (reduced) | 23.48 +- 0.063 | - |  |  |

engine refusal: `FirstStepRefused: scores: contract reads its sum as a CLT sum, but it is coherent at init (operands share W_qkv): its first-step constant has no rule for correlated operands`

#### exponents fused / adam (MC slope 256 -> 1024)

rules: W_qkv: init -0.5, lr -1.0, eps -1.0; W_o: init -1.0, lr -1.0, eps 0.0; score factor {'scores': -1.0}

| quantity | MC slope | limit's slope, same widths | engine exponent |
|---|---|---|---|
| scores at init | -0.503 +- 0.003 | -0.501 +- 0.001 | 0.0 |
| y at init | -0.544 +- 0.008 | - | -0.5 |
| first-step dscores (all) | -0.015 +- 0.001 | -0.008 +- 0.000 | 0.0 |
| first-step dy (all) | -0.090 +- 0.002 | -0.089 +- 0.001 | 0.0 |
| gradient RMS W_qkv (engine: eps) | -1.106 +- 0.008 | - | -1.0 |
| gradient RMS W_o (engine: eps) | -0.039 +- 0.008 | -0.042 +- 0.006 | 0.0 |

### scaled / sgd

| reading | width | limit | torch MC | engine | engine / MC | blocks |
|---|---|---|---|---|---|---|
| gain W_q | 64 | 1003 (closed) | 919.2 +- 15 | 944.1 | 1.027 +- 0.017 | >>> |
| gain W_q | 256 | 388 (closed) | 385.5 +- 5.6 | 388.5 | 1.008 +- 0.015 | <<> |
| gain W_q | 1024 | 132.5 (closed) | 131.6 +- 2.3 | 132.6 | 1.007 +- 0.017 | ><< |
| step norm W_q | 64 | 31.67 (closed) | 30.32 +- 0.25 | 30.73 | 1.013 +- 0.008 | >>> |
| step norm W_q | 256 | 13.93 (closed) | 13.88 +- 0.1 | 13.94 | 1.004 +- 0.007 | <<> |
| step norm W_q | 1024 | 5.756 (closed) | 5.737 +- 0.05 | 5.757 | 1.004 +- 0.009 | ><< |
| gain W_k | 64 | 1003 (closed) | 933.8 +- 15 | 944.1 | 1.011 +- 0.017 | >>< |
| gain W_k | 256 | 388 (closed) | 386.2 +- 5.6 | 388.5 | 1.006 +- 0.015 | ><> |
| gain W_k | 1024 | 132.5 (closed) | 132 +- 2.3 | 132.6 | 1.004 +- 0.018 | ><< |
| step norm W_k | 64 | 31.67 (closed) | 30.56 +- 0.25 | 30.73 | 1.005 +- 0.008 | >>< |
| step norm W_k | 256 | 13.93 (closed) | 13.9 +- 0.1 | 13.94 | 1.003 +- 0.007 | ><> |
| step norm W_k | 1024 | 5.756 (closed) | 5.745 +- 0.05 | 5.757 | 1.002 +- 0.009 | ><< |
| gain W_v | 64 | 602.8 (closed) | 615.1 +- 4.2 | 610.9 | 0.993 +- 0.007 | ><< |
| gain W_v | 256 | 459.5 (closed) | 463.9 +- 4.3 | 460.6 | 0.993 +- 0.009 | ><< |
| gain W_v | 1024 | 313.6 (closed) | 319.6 +- 4.9 | 313.7 | 0.982 +- 0.015 | <>< |
| step norm W_v | 64 | 24.55 (closed) | 24.8 +- 0.084 | 24.72 | 0.997 +- 0.003 | ><< |
| step norm W_v | 256 | 21.44 (closed) | 21.54 +- 0.099 | 21.46 | 0.996 +- 0.005 | ><< |
| step norm W_v | 1024 | 17.71 (closed) | 17.88 +- 0.14 | 17.71 | 0.991 +- 0.008 | <>< |
| gain W_o | 64 | 602.8 (closed) | 614.4 +- 4.2 | 610.9 | 0.994 +- 0.007 | ><< |
| gain W_o | 256 | 459.5 (closed) | 462.6 +- 4.2 | 460.6 | 0.996 +- 0.009 | ><< |
| gain W_o | 1024 | 313.6 (closed) | 318.5 +- 4.9 | 313.7 | 0.985 +- 0.015 | <>< |
| step norm W_o | 64 | 24.55 (closed) | 24.79 +- 0.084 | 24.72 | 0.997 +- 0.003 | ><< |
| step norm W_o | 256 | 10.72 (closed) | 10.75 +- 0.049 | 10.73 | 0.998 +- 0.005 | ><< |
| step norm W_o | 1024 | 4.427 (closed) | 4.462 +- 0.034 | 4.428 | 0.992 +- 0.008 | <>< |
| rms dy all | 64 | 287.6 (closed) | 300.6 +- 8 | 159.8 | 0.532 +- 0.014 | <<< |
| rms dy all | 256 | 110.4 (closed) | 113.2 +- 0.97 | 75.88 | 0.670 +- 0.006 | <<< |
| rms dy all | 1024 | 59.04 (closed) | 59.4 +- 0.52 | 40.42 | 0.680 +- 0.006 | <<< |
| rms dscores all | 64 | 253.3 (reduced) | 281 +- 3.1 | - |  |  |
| rms dscores all | 256 | 159.5 (reduced) | 163.2 +- 1.3 | - |  |  |
| rms dscores all | 1024 | 92.5 (reduced) | 92.86 +- 0.83 | - |  |  |
| rms dy W_q | 64 | 128.8 (closed) | 135.2 +- 3.8 | 64.36 | 0.476 +- 0.013 | <<< |
| rms dy W_q | 256 | 36.28 (closed) | 37.75 +- 0.53 | 24.87 | 0.659 +- 0.009 | <<< |
| rms dy W_q | 1024 | 10.39 (closed) | 10.32 +- 0.15 | 8.339 | 0.808 +- 0.012 | <<< |
| rms dscores W_q | 64 | 126.7 (closed) | 148.3 +- 1.8 | - |  |  |
| rms dscores W_q | 256 | 78.79 (closed) | 83.05 +- 0.68 | - |  |  |
| rms dscores W_q | 1024 | 46.05 (closed) | 46.56 +- 0.42 | - |  |  |
| rms dy W_k | 64 | 128.8 (closed) | 142.5 +- 5.1 | 65.54 | 0.460 +- 0.016 | <<< |
| rms dy W_k | 256 | 36.28 (closed) | 38.15 +- 0.53 | 25.64 | 0.672 +- 0.009 | <<< |
| rms dy W_k | 1024 | 10.39 (closed) | 10.41 +- 0.16 | 8.886 | 0.854 +- 0.013 | <<< |
| rms dscores W_k | 64 | 126.7 (closed) | 150.8 +- 1.8 | - |  |  |
| rms dscores W_k | 256 | 78.79 (closed) | 83.19 +- 0.68 | - |  |  |
| rms dscores W_k | 1024 | 46.05 (closed) | 46.72 +- 0.43 | - |  |  |
| rms dy W_v | 64 | 36.47 (closed) | 41.42 +- 0.24 | 33.82 | 0.816 +- 0.005 | <<< |
| rms dy W_v | 256 | 29.75 (closed) | 30.69 +- 0.21 | 25.6 | 0.834 +- 0.006 | <<< |
| rms dy W_v | 1024 | 23.64 (closed) | 24.03 +- 0.23 | 21.17 | 0.881 +- 0.009 | <<< |
| rms dy W_o | 64 | 36.47 (closed) | 39.19 +- 0.23 | 36.15 | 0.922 +- 0.005 | <<< |
| rms dy W_o | 256 | 29.75 (closed) | 30.15 +- 0.2 | 29.01 | 0.962 +- 0.007 | <<< |
| rms dy W_o | 1024 | 23.64 (closed) | 23.85 +- 0.23 | 23.4 | 0.981 +- 0.009 | <>< |
| rms dy W_o+W_v | 64 | 72.94 (closed) | 78.38 +- 0.42 | 49.5 | 0.632 +- 0.003 | <<< |
| rms dy W_o+W_v | 256 | 59.51 (closed) | 60.42 +- 0.4 | 38.7 | 0.640 +- 0.004 | <<< |
| rms dy W_o+W_v | 1024 | 47.28 (closed) | 47.81 +- 0.46 | 31.56 | 0.660 +- 0.006 | <<< |
| rms dy W_q+W_k | 64 | 257.6 (closed) | 269.6 +- 8.6 | 129.2 | 0.479 +- 0.015 | <<< |
| rms dy W_q+W_k | 256 | 72.55 (closed) | 75.3 +- 1 | 50.1 | 0.665 +- 0.009 | <<< |
| rms dy W_q+W_k | 1024 | 20.77 (closed) | 20.69 +- 0.31 | 16.95 | 0.819 +- 0.012 | <<< |
| rms dscores W_q+W_k | 64 | 253.4 (closed) | 281 +- 3.1 | - |  |  |
| rms dscores W_q+W_k | 256 | 157.6 (closed) | 163.2 +- 1.3 | - |  |  |
| rms dscores W_q+W_k | 1024 | 92.1 (closed) | 92.86 +- 0.83 | - |  |  |

#### exponents scaled / sgd (MC slope 256 -> 1024)

rules: W_q: init -0.75, lr -0.5, eps None; W_k: init -0.75, lr -0.5, eps None; W_v: init -0.5, lr 0.0, eps None; W_o: init -1.0, lr -1.0, eps None; score factor {}

| quantity | MC slope | limit's slope, same widths | engine exponent |
|---|---|---|---|
| scores at init | -0.503 +- 0.003 | -0.501 +- 0.001 | -0.5 |
| y at init | -0.640 +- 0.007 | - | -0.5 |
| first-step dscores (all) | -0.407 +- 0.009 | -0.393 +- 0.004 | -0.5 |
| first-step dy (all) | -0.465 +- 0.009 | -0.458 +- 0.005 | 0.0 |
| gradient RMS W_q (engine: eps) | -1.138 +- 0.008 | -1.136 +- 0.004 | None |
| gradient RMS W_k (engine: eps) | -1.137 +- 0.008 | -1.136 +- 0.004 | None |
| gradient RMS W_v (engine: eps) | -1.134 +- 0.006 | -1.138 +- 0.004 | None |
| gradient RMS W_o (engine: eps) | -0.135 +- 0.006 | -0.138 +- 0.004 | None |

### scaled / adam

| reading | width | limit | torch MC | engine | engine / MC | blocks |
|---|---|---|---|---|---|---|
| gain W_q | 64 | 1088 (reduced) | 1080 +- 7.4 | 1475 | 1.365 +- 0.009 | >>> |
| gain W_q | 256 | 784.9 (reduced) | 781.8 +- 5.3 | 946.1 | 1.210 +- 0.008 | >>> |
| gain W_q | 1024 | 482.2 (reduced) | 479.8 +- 3.9 | 552.7 | 1.152 +- 0.009 | >>> |
| step norm W_q | 64 | 64 (reduced) | 64 +- 0 | 64 | 1.000 +- 0.000 | === |
| step norm W_q | 256 | 45.25 (reduced) | 45.25 +- 0 | 45.25 | 1.000 +- 0.000 | === |
| step norm W_q | 1024 | 32 (reduced) | 32 +- 0 | 32 | 1.000 +- 0.000 | === |
| gain W_k | 64 | 1088 (reduced) | 1083 +- 7.6 | 1475 | 1.361 +- 0.009 | >>> |
| gain W_k | 256 | 785.3 (reduced) | 780.5 +- 5.3 | 946.1 | 1.212 +- 0.008 | >>> |
| gain W_k | 1024 | 482.4 (reduced) | 480.1 +- 4 | 552.7 | 1.151 +- 0.009 | >>> |
| step norm W_k | 64 | 64 (reduced) | 64 +- 0 | 64 | 1.000 +- 0.000 | === |
| step norm W_k | 256 | 45.25 (reduced) | 45.25 +- 0 | 45.25 | 1.000 +- 0.000 | === |
| step norm W_k | 1024 | 32 (reduced) | 32 +- 0 | 32 | 1.000 +- 0.000 | === |
| gain W_v | 64 | 1084 (reduced) | 1100 +- 3.6 | 1186 | 1.079 +- 0.004 | >>> |
| gain W_v | 256 | 945 (reduced) | 952.5 +- 4.2 | 1030 | 1.082 +- 0.005 | >>> |
| gain W_v | 1024 | 768.6 (reduced) | 776.9 +- 5.7 | 850.2 | 1.094 +- 0.008 | >>> |
| step norm W_v | 64 | 64 (reduced) | 64 +- 0 | 64 | 1.000 +- 0.000 | === |
| step norm W_v | 256 | 64 (reduced) | 64 +- 0 | 64 | 1.000 +- 0.000 | === |
| step norm W_v | 1024 | 64 (reduced) | 64 +- 0 | 64 | 1.000 +- 0.000 | === |
| gain W_o | 64 | 395.8 (reduced) | 399.1 +- 1.3 | 419.5 | 1.051 +- 0.004 | >>> |
| gain W_o | 256 | 345 (reduced) | 346.2 +- 1.6 | 364.2 | 1.052 +- 0.005 | >>> |
| gain W_o | 1024 | 280 (reduced) | 284.4 +- 2.2 | 300.6 | 1.057 +- 0.008 | >>> |
| step norm W_o | 64 | 22.63 (reduced) | 22.63 +- 0 | 22.63 | 1.000 +- 0.000 | === |
| step norm W_o | 256 | 11.31 (reduced) | 11.31 +- 0 | 11.31 | 1.000 +- 0.000 | === |
| step norm W_o | 1024 | 5.657 (reduced) | 5.657 +- 0 | 5.657 | 1.000 +- 0.000 | === |
| rms dy all | 64 | 300.7 (reduced) | 305.6 +- 1.4 | 255.4 | 0.836 +- 0.004 | <<< |
| rms dy all | 256 | 192.6 (reduced) | 193.6 +- 0.68 | 168 | 0.867 +- 0.003 | <<< |
| rms dy all | 1024 | 127.8 (reduced) | 127.6 +- 0.43 | 112.7 | 0.883 +- 0.003 | <<< |
| rms dscores all | 64 | 368.1 (reduced) | 387.1 +- 0.8 | - |  |  |
| rms dscores all | 256 | 362.6 (reduced) | 367.7 +- 0.54 | - |  |  |
| rms dscores all | 1024 | 362.5 (reduced) | 364.1 +- 0.43 | - |  |  |
| rms dy W_q | 64 | 128.4 (reduced) | 130.6 +- 0.74 | 100.9 | 0.772 +- 0.004 | <<< |
| rms dy W_q | 256 | 70.83 (reduced) | 71.45 +- 0.35 | 60.57 | 0.848 +- 0.004 | <<< |
| rms dy W_q | 1024 | 36.77 (reduced) | 36.38 +- 0.21 | 34.76 | 0.956 +- 0.005 | <<< |
| rms dscores W_q | 64 | 195.8 (reduced) | 206 +- 0.48 | - |  |  |
| rms dscores W_q | 256 | 184.3 (reduced) | 187.2 +- 0.29 | - |  |  |
| rms dscores W_q | 1024 | 182 (reduced) | 182.8 +- 0.23 | - |  |  |
| rms dy W_k | 64 | 129.9 (reduced) | 132.8 +- 0.79 | 102.6 | 0.772 +- 0.005 | <<< |
| rms dy W_k | 256 | 71.3 (reduced) | 71.72 +- 0.36 | 62.44 | 0.871 +- 0.004 | <<< |
| rms dy W_k | 1024 | 36.86 (reduced) | 36.47 +- 0.21 | 37.04 | 1.016 +- 0.006 | >>> |
| rms dscores W_k | 64 | 195 (reduced) | 205.3 +- 0.47 | - |  |  |
| rms dscores W_k | 256 | 184.1 (reduced) | 186.6 +- 0.3 | - |  |  |
| rms dscores W_k | 1024 | 182 (reduced) | 182.8 +- 0.23 | - |  |  |
| rms dy W_v | 64 | 70.81 (reduced) | 72.24 +- 0.17 | 65.7 | 0.909 +- 0.002 | <<< |
| rms dy W_v | 256 | 60.92 (reduced) | 61.16 +- 0.14 | 57.27 | 0.936 +- 0.002 | <<< |
| rms dy W_v | 1024 | 55.46 (reduced) | 55.64 +- 0.15 | 57.37 | 1.031 +- 0.003 | >>> |
| rms dy W_o | 64 | 26.13 (reduced) | 26.49 +- 0.068 | 25.12 | 0.948 +- 0.002 | <<< |
| rms dy W_o | 256 | 23.47 (reduced) | 23.47 +- 0.064 | 22.6 | 0.963 +- 0.003 | <<< |
| rms dy W_o | 1024 | 21.85 (reduced) | 22 +- 0.081 | 21.21 | 0.964 +- 0.004 | <<< |
| rms dy W_o+W_v | 64 | 93.86 (reduced) | 95.54 +- 0.21 | 70.34 | 0.736 +- 0.002 | <<< |
| rms dy W_o+W_v | 256 | 82.85 (reduced) | 83.04 +- 0.18 | 61.56 | 0.741 +- 0.002 | <<< |
| rms dy W_o+W_v | 1024 | 75.97 (reduced) | 76.36 +- 0.21 | 61.17 | 0.801 +- 0.002 | <<< |
| rms dy W_q+W_k | 64 | 254.5 (reduced) | 259.3 +- 1.4 | 202 | 0.779 +- 0.004 | <<< |
| rms dy W_q+W_k | 256 | 141.5 (reduced) | 142.5 +- 0.7 | 122 | 0.856 +- 0.004 | <<< |
| rms dy W_q+W_k | 1024 | 73.53 (reduced) | 72.75 +- 0.42 | 70.67 | 0.971 +- 0.006 | <<< |
| rms dscores W_q+W_k | 64 | 368.1 (reduced) | 387.1 +- 0.8 | - |  |  |
| rms dscores W_q+W_k | 256 | 362.6 (reduced) | 367.7 +- 0.54 | - |  |  |
| rms dscores W_q+W_k | 1024 | 362.5 (reduced) | 364.1 +- 0.43 | - |  |  |

#### exponents scaled / adam (MC slope 256 -> 1024)

rules: W_q: init -0.75, lr -1.25, eps -1.25; W_k: init -0.75, lr -1.25, eps -1.25; W_v: init -0.5, lr -1.0, eps -1.0; W_o: init -1.0, lr -1.0, eps 0.0; score factor {}

| quantity | MC slope | limit's slope, same widths | engine exponent |
|---|---|---|---|
| scores at init | -0.503 +- 0.003 | -0.501 +- 0.001 | -0.5 |
| y at init | -0.640 +- 0.007 | - | -0.5 |
| first-step dscores (all) | -0.007 +- 0.001 | -0.000 +- 0.000 | 0.0 |
| first-step dy (all) | -0.301 +- 0.004 | -0.296 +- 0.001 | 0.0 |
| gradient RMS W_q (engine: eps) | -1.138 +- 0.008 | -1.136 +- 0.004 | -1.25 |
| gradient RMS W_k (engine: eps) | -1.137 +- 0.008 | -1.136 +- 0.004 | -1.25 |
| gradient RMS W_v (engine: eps) | -1.134 +- 0.006 | -1.138 +- 0.004 | -1.0 |
| gradient RMS W_o (engine: eps) | -0.135 +- 0.006 | -0.138 +- 0.004 | 0.0 |

### unscaled / sgd

| reading | width | limit | torch MC | engine | engine / MC | blocks |
|---|---|---|---|---|---|---|
| gain W_q | 64 | 1003 (closed) | 919.2 +- 15 | 944.1 | 1.027 +- 0.017 | >>> |
| gain W_q | 256 | 388 (closed) | 385.5 +- 5.6 | 388.5 | 1.008 +- 0.015 | <<> |
| gain W_q | 1024 | 132.5 (closed) | 131.6 +- 2.3 | - |  |  |
| step norm W_q | 64 | 31.67 (closed) | 30.32 +- 0.25 | 30.73 | 1.013 +- 0.008 | >>> |
| step norm W_q | 256 | 9.849 (closed) | 9.817 +- 0.071 | 9.856 | 1.004 +- 0.007 | <<> |
| step norm W_q | 1024 | 2.878 (closed) | 2.868 +- 0.025 | - |  |  |
| gain W_k | 64 | 1003 (closed) | 933.8 +- 15 | 944.1 | 1.011 +- 0.017 | >>< |
| gain W_k | 256 | 388 (closed) | 386.2 +- 5.6 | 388.5 | 1.006 +- 0.015 | ><> |
| gain W_k | 1024 | 132.5 (closed) | 132 +- 2.3 | - |  |  |
| step norm W_k | 64 | 31.67 (closed) | 30.56 +- 0.25 | 30.73 | 1.005 +- 0.008 | >>< |
| step norm W_k | 256 | 9.849 (closed) | 9.825 +- 0.071 | 9.856 | 1.003 +- 0.007 | ><> |
| step norm W_k | 1024 | 2.878 (closed) | 2.873 +- 0.025 | - |  |  |
| gain W_v | 64 | 602.8 (closed) | 615.1 +- 4.2 | 610.9 | 0.993 +- 0.007 | ><< |
| gain W_v | 256 | 459.5 (closed) | 463.9 +- 4.3 | 460.6 | 0.993 +- 0.009 | ><< |
| gain W_v | 1024 | 313.6 (closed) | 319.6 +- 4.9 | - |  |  |
| step norm W_v | 64 | 24.55 (closed) | 24.8 +- 0.084 | 24.72 | 0.997 +- 0.003 | ><< |
| step norm W_v | 256 | 21.44 (closed) | 21.54 +- 0.099 | 21.46 | 0.996 +- 0.005 | ><< |
| step norm W_v | 1024 | 17.71 (closed) | 17.88 +- 0.14 | - |  |  |
| gain W_o | 64 | 602.8 (closed) | 614.4 +- 4.2 | 610.9 | 0.994 +- 0.007 | ><< |
| gain W_o | 256 | 459.5 (closed) | 462.6 +- 4.2 | 460.6 | 0.996 +- 0.009 | ><< |
| gain W_o | 1024 | 313.6 (closed) | 318.5 +- 4.9 | - |  |  |
| step norm W_o | 64 | 24.55 (closed) | 24.79 +- 0.084 | 24.72 | 0.997 +- 0.003 | ><< |
| step norm W_o | 256 | 10.72 (closed) | 10.75 +- 0.049 | 10.73 | 0.998 +- 0.005 | ><< |
| step norm W_o | 1024 | 4.427 (closed) | 4.462 +- 0.034 | - |  |  |
| rms dy all | 64 | 287.6 (closed) | 300.6 +- 8 | 159.8 | 0.532 +- 0.014 | <<< |
| rms dy all | 256 | 110.4 (closed) | 113.2 +- 0.97 | 75.88 | 0.670 +- 0.006 | <<< |
| rms dy all | 1024 | 59.04 (closed) | 59.4 +- 0.52 | - |  |  |
| rms dscores all | 64 | 253.3 (reduced) | 281 +- 3.1 | - |  |  |
| rms dscores all | 256 | 159.5 (reduced) | 163.2 +- 1.3 | - |  |  |
| rms dscores all | 1024 | 92.5 (reduced) | 92.86 +- 0.83 | - |  |  |
| rms dy W_q | 64 | 128.8 (closed) | 135.2 +- 3.8 | 64.36 | 0.476 +- 0.013 | <<< |
| rms dy W_q | 256 | 36.28 (closed) | 37.75 +- 0.53 | 24.87 | 0.659 +- 0.009 | <<< |
| rms dy W_q | 1024 | 10.39 (closed) | 10.32 +- 0.15 | - |  |  |
| rms dscores W_q | 64 | 126.7 (closed) | 148.3 +- 1.8 | - |  |  |
| rms dscores W_q | 256 | 78.79 (closed) | 83.05 +- 0.68 | - |  |  |
| rms dscores W_q | 1024 | 46.05 (closed) | 46.56 +- 0.42 | - |  |  |
| rms dy W_k | 64 | 128.8 (closed) | 142.5 +- 5.1 | 65.54 | 0.460 +- 0.016 | <<< |
| rms dy W_k | 256 | 36.28 (closed) | 38.15 +- 0.53 | 25.64 | 0.672 +- 0.009 | <<< |
| rms dy W_k | 1024 | 10.39 (closed) | 10.41 +- 0.16 | - |  |  |
| rms dscores W_k | 64 | 126.7 (closed) | 150.8 +- 1.8 | - |  |  |
| rms dscores W_k | 256 | 78.79 (closed) | 83.19 +- 0.68 | - |  |  |
| rms dscores W_k | 1024 | 46.05 (closed) | 46.72 +- 0.43 | - |  |  |
| rms dy W_v | 64 | 36.47 (closed) | 41.42 +- 0.24 | 33.82 | 0.816 +- 0.005 | <<< |
| rms dy W_v | 256 | 29.75 (closed) | 30.69 +- 0.21 | 25.6 | 0.834 +- 0.006 | <<< |
| rms dy W_v | 1024 | 23.64 (closed) | 24.03 +- 0.23 | - |  |  |
| rms dy W_o | 64 | 36.47 (closed) | 39.19 +- 0.23 | 36.15 | 0.922 +- 0.005 | <<< |
| rms dy W_o | 256 | 29.75 (closed) | 30.15 +- 0.2 | 29.01 | 0.962 +- 0.007 | <<< |
| rms dy W_o | 1024 | 23.64 (closed) | 23.85 +- 0.23 | - |  |  |
| rms dy W_o+W_v | 64 | 72.94 (closed) | 78.38 +- 0.42 | 49.5 | 0.632 +- 0.003 | <<< |
| rms dy W_o+W_v | 256 | 59.51 (closed) | 60.42 +- 0.4 | 38.7 | 0.640 +- 0.004 | <<< |
| rms dy W_o+W_v | 1024 | 47.28 (closed) | 47.81 +- 0.46 | - |  |  |
| rms dy W_q+W_k | 64 | 257.6 (closed) | 269.6 +- 8.6 | 129.2 | 0.479 +- 0.015 | <<< |
| rms dy W_q+W_k | 256 | 72.55 (closed) | 75.3 +- 1 | 50.1 | 0.665 +- 0.009 | <<< |
| rms dy W_q+W_k | 1024 | 20.77 (closed) | 20.69 +- 0.31 | - |  |  |
| rms dscores W_q+W_k | 64 | 253.4 (closed) | 281 +- 3.1 | - |  |  |
| rms dscores W_q+W_k | 256 | 157.6 (closed) | 163.2 +- 1.3 | - |  |  |
| rms dscores W_q+W_k | 1024 | 92.1 (closed) | 92.86 +- 0.83 | - |  |  |

#### exponents unscaled / sgd (MC slope 256 -> 1024)

rules: W_q: init -1.0, lr -1.0, eps None; W_k: init -1.0, lr -1.0, eps None; W_v: init -0.5, lr 0.0, eps None; W_o: init -1.0, lr -1.0, eps None; score factor {}

| quantity | MC slope | limit's slope, same widths | engine exponent |
|---|---|---|---|
| scores at init | -0.503 +- 0.003 | -0.501 +- 0.001 | -0.5 |
| y at init | -0.640 +- 0.007 | - | -0.5 |
| first-step dscores (all) | -0.407 +- 0.009 | -0.393 +- 0.004 | -0.5 |
| first-step dy (all) | -0.465 +- 0.009 | -0.458 +- 0.005 | 0.0 |
| gradient RMS W_q (engine: eps) | -0.888 +- 0.008 | -0.886 +- 0.004 | None |
| gradient RMS W_k (engine: eps) | -0.887 +- 0.008 | -0.886 +- 0.004 | None |
| gradient RMS W_v (engine: eps) | -1.134 +- 0.006 | -1.138 +- 0.004 | None |
| gradient RMS W_o (engine: eps) | -0.135 +- 0.006 | -0.138 +- 0.004 | None |

### unscaled / adam

| reading | width | limit | torch MC | engine | engine / MC | blocks |
|---|---|---|---|---|---|---|
| gain W_q | 64 | 1088 (reduced) | 1080 +- 7.4 | 1475 | 1.365 +- 0.009 | >>> |
| gain W_q | 256 | 784.9 (reduced) | 781.8 +- 5.3 | 946.1 | 1.210 +- 0.008 | >>> |
| gain W_q | 1024 | 482.2 (reduced) | 479.8 +- 3.9 | - |  |  |
| step norm W_q | 64 | 64 (reduced) | 64 +- 0 | 64 | 1.000 +- 0.000 | === |
| step norm W_q | 256 | 32 (reduced) | 32 +- 0 | 32 | 1.000 +- 0.000 | === |
| step norm W_q | 1024 | 16 (reduced) | 16 +- 0 | - |  |  |
| gain W_k | 64 | 1088 (reduced) | 1083 +- 7.6 | 1475 | 1.361 +- 0.009 | >>> |
| gain W_k | 256 | 785.3 (reduced) | 780.5 +- 5.3 | 946.1 | 1.212 +- 0.008 | >>> |
| gain W_k | 1024 | 482.4 (reduced) | 480.1 +- 4 | - |  |  |
| step norm W_k | 64 | 64 (reduced) | 64 +- 0 | 64 | 1.000 +- 0.000 | === |
| step norm W_k | 256 | 32 (reduced) | 32 +- 0 | 32 | 1.000 +- 0.000 | === |
| step norm W_k | 1024 | 16 (reduced) | 16 +- 0 | - |  |  |
| gain W_v | 64 | 1084 (reduced) | 1100 +- 3.6 | 1186 | 1.079 +- 0.004 | >>> |
| gain W_v | 256 | 945 (reduced) | 952.5 +- 4.2 | 1030 | 1.082 +- 0.005 | >>> |
| gain W_v | 1024 | 768.6 (reduced) | 776.9 +- 5.7 | - |  |  |
| step norm W_v | 64 | 64 (reduced) | 64 +- 0 | 64 | 1.000 +- 0.000 | === |
| step norm W_v | 256 | 64 (reduced) | 64 +- 0 | 64 | 1.000 +- 0.000 | === |
| step norm W_v | 1024 | 64 (reduced) | 64 +- 0 | - |  |  |
| gain W_o | 64 | 395.8 (reduced) | 399.1 +- 1.3 | 419.5 | 1.051 +- 0.004 | >>> |
| gain W_o | 256 | 345 (reduced) | 346.2 +- 1.6 | 364.2 | 1.052 +- 0.005 | >>> |
| gain W_o | 1024 | 280 (reduced) | 284.4 +- 2.2 | - |  |  |
| step norm W_o | 64 | 22.63 (reduced) | 22.63 +- 0 | 22.63 | 1.000 +- 0.000 | === |
| step norm W_o | 256 | 11.31 (reduced) | 11.31 +- 0 | 11.31 | 1.000 +- 0.000 | === |
| step norm W_o | 1024 | 5.657 (reduced) | 5.657 +- 0 | - |  |  |
| rms dy all | 64 | 300.7 (reduced) | 305.6 +- 1.4 | 255.4 | 0.836 +- 0.004 | <<< |
| rms dy all | 256 | 192.6 (reduced) | 193.6 +- 0.68 | 168 | 0.867 +- 0.003 | <<< |
| rms dy all | 1024 | 127.8 (reduced) | 127.6 +- 0.43 | - |  |  |
| rms dscores all | 64 | 368.1 (reduced) | 387.1 +- 0.8 | - |  |  |
| rms dscores all | 256 | 362.6 (reduced) | 367.7 +- 0.54 | - |  |  |
| rms dscores all | 1024 | 362.5 (reduced) | 364.1 +- 0.43 | - |  |  |
| rms dy W_q | 64 | 128.4 (reduced) | 130.6 +- 0.74 | 100.9 | 0.772 +- 0.004 | <<< |
| rms dy W_q | 256 | 70.83 (reduced) | 71.45 +- 0.35 | 60.57 | 0.848 +- 0.004 | <<< |
| rms dy W_q | 1024 | 36.77 (reduced) | 36.38 +- 0.21 | - |  |  |
| rms dscores W_q | 64 | 195.8 (reduced) | 206 +- 0.48 | - |  |  |
| rms dscores W_q | 256 | 184.3 (reduced) | 187.2 +- 0.29 | - |  |  |
| rms dscores W_q | 1024 | 182 (reduced) | 182.8 +- 0.23 | - |  |  |
| rms dy W_k | 64 | 129.9 (reduced) | 132.8 +- 0.79 | 102.6 | 0.772 +- 0.005 | <<< |
| rms dy W_k | 256 | 71.3 (reduced) | 71.72 +- 0.36 | 62.44 | 0.871 +- 0.004 | <<< |
| rms dy W_k | 1024 | 36.86 (reduced) | 36.47 +- 0.21 | - |  |  |
| rms dscores W_k | 64 | 195 (reduced) | 205.3 +- 0.47 | - |  |  |
| rms dscores W_k | 256 | 184.1 (reduced) | 186.6 +- 0.3 | - |  |  |
| rms dscores W_k | 1024 | 182 (reduced) | 182.8 +- 0.23 | - |  |  |
| rms dy W_v | 64 | 70.81 (reduced) | 72.24 +- 0.17 | 65.7 | 0.909 +- 0.002 | <<< |
| rms dy W_v | 256 | 60.92 (reduced) | 61.16 +- 0.14 | 57.27 | 0.936 +- 0.002 | <<< |
| rms dy W_v | 1024 | 55.46 (reduced) | 55.64 +- 0.15 | - |  |  |
| rms dy W_o | 64 | 26.13 (reduced) | 26.49 +- 0.068 | 25.12 | 0.948 +- 0.002 | <<< |
| rms dy W_o | 256 | 23.47 (reduced) | 23.47 +- 0.064 | 22.6 | 0.963 +- 0.003 | <<< |
| rms dy W_o | 1024 | 21.85 (reduced) | 22 +- 0.081 | - |  |  |
| rms dy W_o+W_v | 64 | 93.86 (reduced) | 95.54 +- 0.21 | 70.34 | 0.736 +- 0.002 | <<< |
| rms dy W_o+W_v | 256 | 82.85 (reduced) | 83.04 +- 0.18 | 61.56 | 0.741 +- 0.002 | <<< |
| rms dy W_o+W_v | 1024 | 75.97 (reduced) | 76.36 +- 0.21 | - |  |  |
| rms dy W_q+W_k | 64 | 254.5 (reduced) | 259.3 +- 1.4 | 202 | 0.779 +- 0.004 | <<< |
| rms dy W_q+W_k | 256 | 141.5 (reduced) | 142.5 +- 0.7 | 122 | 0.856 +- 0.004 | <<< |
| rms dy W_q+W_k | 1024 | 73.53 (reduced) | 72.75 +- 0.42 | - |  |  |
| rms dscores W_q+W_k | 64 | 368.1 (reduced) | 387.1 +- 0.8 | - |  |  |
| rms dscores W_q+W_k | 256 | 362.6 (reduced) | 367.7 +- 0.54 | - |  |  |
| rms dscores W_q+W_k | 1024 | 362.5 (reduced) | 364.1 +- 0.43 | - |  |  |

#### exponents unscaled / adam (MC slope 256 -> 1024)

rules: W_q: init -1.0, lr -1.5, eps -1.0; W_k: init -1.0, lr -1.5, eps -1.0; W_v: init -0.5, lr -1.0, eps -1.0; W_o: init -1.0, lr -1.0, eps 0.0; score factor {}

| quantity | MC slope | limit's slope, same widths | engine exponent |
|---|---|---|---|
| scores at init | -0.503 +- 0.003 | -0.501 +- 0.001 | -0.5 |
| y at init | -0.640 +- 0.007 | - | -0.5 |
| first-step dscores (all) | -0.007 +- 0.001 | -0.000 +- 0.000 | 0.0 |
| first-step dy (all) | -0.301 +- 0.004 | -0.296 +- 0.001 | 0.0 |
| gradient RMS W_q (engine: eps) | -0.888 +- 0.008 | -0.886 +- 0.004 | -1.0 |
| gradient RMS W_k (engine: eps) | -0.887 +- 0.008 | -0.886 +- 0.004 | -1.0 |
| gradient RMS W_v (engine: eps) | -1.134 +- 0.006 | -1.138 +- 0.004 | -1.0 |
| gradient RMS W_o (engine: eps) | -0.135 +- 0.006 | -0.138 +- 0.004 | 0.0 |

### qknorm / sgd

| reading | width | limit | torch MC | engine | engine / MC | blocks |
|---|---|---|---|---|---|---|
| gain W_q | 64 | 142.2 (reduced) | 144.7 +- 1.5 | 124.7 | 0.862 +- 0.009 | <<< |
| gain W_q | 256 | 37.48 (reduced) | 37.81 +- 0.41 | 36.29 | 0.960 +- 0.010 | <<< |
| gain W_q | 1024 | 9.401 (reduced) | 9.435 +- 0.14 | - |  |  |
| step norm W_q | 64 | 11.92 (reduced) | 12.03 +- 0.063 | 11.17 | 0.928 +- 0.005 | <<< |
| step norm W_q | 256 | 6.122 (reduced) | 6.149 +- 0.033 | 6.024 | 0.980 +- 0.005 | <<< |
| step norm W_q | 1024 | 3.066 (reduced) | 3.072 +- 0.023 | - |  |  |
| gain W_k | 64 | 142.4 (reduced) | 145.5 +- 1.5 | 124.7 | 0.857 +- 0.009 | <<< |
| gain W_k | 256 | 37.49 (reduced) | 37.8 +- 0.41 | 36.29 | 0.960 +- 0.010 | <<< |
| gain W_k | 1024 | 9.406 (reduced) | 9.445 +- 0.14 | - |  |  |
| step norm W_k | 64 | 11.93 (reduced) | 12.06 +- 0.061 | 11.17 | 0.926 +- 0.005 | <<< |
| step norm W_k | 256 | 6.123 (reduced) | 6.148 +- 0.033 | 6.024 | 0.980 +- 0.005 | <<< |
| step norm W_k | 1024 | 3.067 (reduced) | 3.073 +- 0.023 | - |  |  |
| gain W_v | 64 | 312.7 (reduced) | 322.8 +- 2.6 | 316.3 | 0.980 +- 0.008 | <<< |
| gain W_v | 256 | 233.7 (reduced) | 237 +- 2.9 | 235.5 | 0.994 +- 0.012 | ><< |
| gain W_v | 1024 | 207.7 (reduced) | 213.4 +- 4.1 | - |  |  |
| step norm W_v | 64 | 17.68 (reduced) | 17.97 +- 0.071 | 17.79 | 0.990 +- 0.004 | <<< |
| step norm W_v | 256 | 15.29 (reduced) | 15.4 +- 0.094 | 15.35 | 0.997 +- 0.006 | ><< |
| step norm W_v | 1024 | 14.41 (reduced) | 14.61 +- 0.14 | - |  |  |
| gain W_o | 64 | 312.3 (reduced) | 322.1 +- 2.6 | 316.3 | 0.982 +- 0.008 | <<< |
| gain W_o | 256 | 233.7 (reduced) | 236.1 +- 2.9 | 235.5 | 0.998 +- 0.012 | ><> |
| gain W_o | 1024 | 207.8 (reduced) | 212.4 +- 4 | - |  |  |
| step norm W_o | 64 | 17.67 (reduced) | 17.95 +- 0.071 | 17.79 | 0.991 +- 0.004 | <<< |
| step norm W_o | 256 | 7.644 (reduced) | 7.683 +- 0.047 | 7.674 | 0.999 +- 0.006 | ><> |
| step norm W_o | 1024 | 3.604 (reduced) | 3.643 +- 0.035 | - |  |  |
| rms dy all | 64 | 62.35 (reduced) | 64.86 +- 0.36 | 42.21 | 0.651 +- 0.004 | <<< |
| rms dy all | 256 | 44.44 (reduced) | 44.91 +- 0.32 | 30.77 | 0.685 +- 0.005 | <<< |
| rms dy all | 1024 | 40.89 (reduced) | 41.38 +- 0.41 | - |  |  |
| rms dscores all | 64 | 27.17 (reduced) | 28.85 +- 0.18 | - |  |  |
| rms dscores all | 256 | 12.59 (reduced) | 12.84 +- 0.073 | - |  |  |
| rms dscores all | 1024 | 6.174 (reduced) | 6.21 +- 0.047 | - |  |  |
| rms dy W_q | 64 | 12.8 (reduced) | 13.66 +- 0.18 | 8.578 | 0.628 +- 0.008 | <<< |
| rms dy W_q | 256 | 2.748 (reduced) | 2.811 +- 0.027 | 2.331 | 0.829 +- 0.008 | <<< |
| rms dy W_q | 1024 | 0.6416 (reduced) | 0.6422 +- 0.0076 | - |  |  |
| rms dscores W_q | 64 | 14.67 (reduced) | 15.55 +- 0.13 | - |  |  |
| rms dscores W_q | 256 | 6.418 (reduced) | 6.548 +- 0.039 | - |  |  |
| rms dscores W_q | 1024 | 3.102 (reduced) | 3.118 +- 0.024 | - |  |  |
| rms dy W_k | 64 | 12.59 (reduced) | 13.41 +- 0.14 | 9.139 | 0.682 +- 0.007 | <<< |
| rms dy W_k | 256 | 2.746 (reduced) | 2.81 +- 0.027 | 2.596 | 0.924 +- 0.009 | <<< |
| rms dy W_k | 1024 | 0.642 (reduced) | 0.6436 +- 0.0077 | - |  |  |
| rms dscores W_k | 64 | 14.66 (reduced) | 15.57 +- 0.11 | - |  |  |
| rms dscores W_k | 256 | 6.42 (reduced) | 6.538 +- 0.039 | - |  |  |
| rms dscores W_k | 1024 | 3.103 (reduced) | 3.121 +- 0.024 | - |  |  |
| rms dy W_v | 64 | 25.37 (reduced) | 26.32 +- 0.17 | 23.02 | 0.875 +- 0.006 | <<< |
| rms dy W_v | 256 | 21.26 (reduced) | 21.54 +- 0.16 | 20.56 | 0.955 +- 0.007 | <<< |
| rms dy W_v | 1024 | 20.25 (reduced) | 20.55 +- 0.21 | - |  |  |
| rms dy W_o | 64 | 24.13 (reduced) | 24.99 +- 0.17 | 24 | 0.960 +- 0.006 | <<< |
| rms dy W_o | 256 | 20.99 (reduced) | 21.17 +- 0.16 | 21.05 | 0.994 +- 0.007 | <<< |
| rms dy W_o | 1024 | 20.19 (reduced) | 20.39 +- 0.2 | - |  |  |
| rms dy W_o+W_v | 64 | 48.4 (reduced) | 50.14 +- 0.31 | 33.26 | 0.663 +- 0.004 | <<< |
| rms dy W_o+W_v | 256 | 42.03 (reduced) | 42.47 +- 0.31 | 29.43 | 0.693 +- 0.005 | <<< |
| rms dy W_o+W_v | 1024 | 40.38 (reduced) | 40.89 +- 0.41 | - |  |  |
| rms dy W_q+W_k | 64 | 24.46 (reduced) | 26.02 +- 0.27 | 17.36 | 0.667 +- 0.007 | <<< |
| rms dy W_q+W_k | 256 | 5.446 (reduced) | 5.571 +- 0.052 | 4.789 | 0.860 +- 0.008 | <<< |
| rms dy W_q+W_k | 1024 | 1.281 (reduced) | 1.283 +- 0.015 | - |  |  |
| rms dscores W_q+W_k | 64 | 27.17 (reduced) | 28.85 +- 0.18 | - |  |  |
| rms dscores W_q+W_k | 256 | 12.59 (reduced) | 12.84 +- 0.073 | - |  |  |
| rms dscores W_q+W_k | 1024 | 6.174 (reduced) | 6.21 +- 0.047 | - |  |  |

#### exponents qknorm / sgd (MC slope 256 -> 1024)

rules: W_q: init -0.5, lr 0.0, eps None; W_k: init -0.5, lr 0.0, eps None; W_v: init -0.5, lr 0.0, eps None; W_o: init -1.0, lr -1.0, eps None; score factor {'scores': -1.0}

| quantity | MC slope | limit's slope, same widths | engine exponent |
|---|---|---|---|
| scores at init | -0.503 +- 0.003 | -0.501 +- 0.001 | -0.5 |
| y at init | -0.543 +- 0.008 | - | -0.5 |
| first-step dscores (all) | -0.524 +- 0.007 | -0.514 +- 0.003 | -0.5 |
| first-step dy (all) | -0.059 +- 0.009 | -0.060 +- 0.006 | 0.0 |
| gradient RMS W_q (engine: eps) | -1.501 +- 0.007 | -1.499 +- 0.003 | None |
| gradient RMS W_k (engine: eps) | -1.500 +- 0.007 | -1.499 +- 0.003 | None |
| gradient RMS W_v (engine: eps) | -1.038 +- 0.008 | -1.042 +- 0.006 | None |
| gradient RMS W_o (engine: eps) | -0.038 +- 0.008 | -0.042 +- 0.006 | None |

### qknorm / adam

| reading | width | limit | torch MC | engine | engine / MC | blocks |
|---|---|---|---|---|---|---|
| gain W_q | 64 | 493.6 (reduced) | 495.7 +- 2.3 | 536.1 | 1.081 +- 0.005 | >>> |
| gain W_q | 256 | 259.9 (reduced) | 260.7 +- 1.3 | 289.1 | 1.109 +- 0.006 | >>> |
| gain W_q | 1024 | 131.1 (reduced) | 131.1 +- 0.95 | - |  |  |
| step norm W_q | 64 | 64 (reduced) | 64 +- 0 | 64 | 1.000 +- 0.000 | === |
| step norm W_q | 256 | 64 (reduced) | 64 +- 0 | 64 | 1.000 +- 0.000 | === |
| step norm W_q | 1024 | 64 (reduced) | 64 +- 0 | - |  |  |
| gain W_k | 64 | 496.5 (reduced) | 499.1 +- 2.3 | 536.1 | 1.074 +- 0.005 | >>> |
| gain W_k | 256 | 260.3 (reduced) | 260.6 +- 1.3 | 289.1 | 1.109 +- 0.006 | >>> |
| gain W_k | 1024 | 131.2 (reduced) | 131.2 +- 0.96 | - |  |  |
| step norm W_k | 64 | 64 (reduced) | 64 +- 0 | 64 | 1.000 +- 0.000 | === |
| step norm W_k | 256 | 64 (reduced) | 64 +- 0 | 64 | 1.000 +- 0.000 | === |
| step norm W_k | 1024 | 64 (reduced) | 64 +- 0 | - |  |  |
| gain W_v | 64 | 769.1 (reduced) | 780.7 +- 2.9 | 853.7 | 1.094 +- 0.004 | >>> |
| gain W_v | 256 | 642 (reduced) | 646.6 +- 3.7 | 736.7 | 1.139 +- 0.006 | >>> |
| gain W_v | 1024 | 585.9 (reduced) | 593.8 +- 5.6 | - |  |  |
| step norm W_v | 64 | 64 (reduced) | 64 +- 0 | 64 | 1.000 +- 0.000 | === |
| step norm W_v | 256 | 64 (reduced) | 64 +- 0 | 64 | 1.000 +- 0.000 | === |
| step norm W_v | 1024 | 64 (reduced) | 64 +- 0 | - |  |  |
| gain W_o | 64 | 280.9 (reduced) | 283 +- 1.1 | 301.9 | 1.067 +- 0.004 | >>> |
| gain W_o | 256 | 234.3 (reduced) | 234.6 +- 1.4 | 260.5 | 1.111 +- 0.006 | >>> |
| gain W_o | 1024 | 213.4 (reduced) | 217.6 +- 2.2 | - |  |  |
| step norm W_o | 64 | 22.63 (reduced) | 22.63 +- 0 | 22.63 | 1.000 +- 0.000 | === |
| step norm W_o | 256 | 11.31 (reduced) | 11.31 +- 0 | 11.31 | 1.000 +- 0.000 | === |
| step norm W_o | 1024 | 5.657 (reduced) | 5.657 +- 0 | - |  |  |
| rms dy all | 64 | 135.4 (reduced) | 137.6 +- 0.31 | 119.4 | 0.867 +- 0.002 | <<< |
| rms dy all | 256 | 97.69 (reduced) | 97.94 +- 0.2 | 86.75 | 0.886 +- 0.002 | <<< |
| rms dy all | 1024 | 86.16 (reduced) | 86.37 +- 0.17 | - |  |  |
| rms dscores all | 64 | 100.7 (reduced) | 104.5 +- 0.13 | - |  |  |
| rms dscores all | 256 | 92.72 (reduced) | 93.71 +- 0.077 | - |  |  |
| rms dscores all | 1024 | 91.04 (reduced) | 91.25 +- 0.067 | - |  |  |
| rms dy W_q | 64 | 40.41 (reduced) | 41.43 +- 0.16 | 36.96 | 0.892 +- 0.003 | <<< |
| rms dy W_q | 256 | 18.38 (reduced) | 18.56 +- 0.066 | 18.57 | 1.001 +- 0.004 | >>< |
| rms dy W_q | 1024 | 8.762 (reduced) | 8.737 +- 0.041 | - |  |  |
| rms dscores W_q | 64 | 53.28 (reduced) | 55.3 +- 0.094 | - |  |  |
| rms dscores W_q | 256 | 47.05 (reduced) | 47.61 +- 0.05 | - |  |  |
| rms dscores W_q | 1024 | 45.69 (reduced) | 45.8 +- 0.04 | - |  |  |
| rms dy W_k | 64 | 40.69 (reduced) | 41.76 +- 0.15 | 39.28 | 0.941 +- 0.003 | <<< |
| rms dy W_k | 256 | 18.44 (reduced) | 18.58 +- 0.067 | 20.68 | 1.113 +- 0.004 | >>> |
| rms dy W_k | 1024 | 8.772 (reduced) | 8.743 +- 0.041 | - |  |  |
| rms dscores W_k | 64 | 53.77 (reduced) | 55.9 +- 0.09 | - |  |  |
| rms dscores W_k | 256 | 47.15 (reduced) | 47.63 +- 0.048 | - |  |  |
| rms dscores W_k | 1024 | 45.72 (reduced) | 45.83 +- 0.039 | - |  |  |
| rms dy W_v | 64 | 59.46 (reduced) | 60.24 +- 0.16 | 62.14 | 1.031 +- 0.003 | >>> |
| rms dy W_v | 256 | 55.85 (reduced) | 56.03 +- 0.11 | 64.31 | 1.148 +- 0.002 | >>> |
| rms dy W_v | 1024 | 56.45 (reduced) | 56.54 +- 0.093 | - |  |  |
| rms dy W_o | 64 | 22.27 (reduced) | 22.43 +- 0.067 | 21.63 | 0.964 +- 0.003 | <<< |
| rms dy W_o | 256 | 22.26 (reduced) | 22.26 +- 0.06 | 21.92 | 0.985 +- 0.003 | <<< |
| rms dy W_o | 1024 | 23.41 (reduced) | 23.48 +- 0.063 | - |  |  |
| rms dy W_o+W_v | 64 | 79.17 (reduced) | 80.01 +- 0.2 | 65.79 | 0.822 +- 0.002 | <<< |
| rms dy W_o+W_v | 256 | 76.21 (reduced) | 76.35 +- 0.15 | 67.94 | 0.890 +- 0.002 | <<< |
| rms dy W_o+W_v | 1024 | 77.66 (reduced) | 77.93 +- 0.14 | - |  |  |
| rms dy W_q+W_k | 64 | 79.3 (reduced) | 81.25 +- 0.28 | 74.67 | 0.919 +- 0.003 | <<< |
| rms dy W_q+W_k | 256 | 36.6 (reduced) | 36.91 +- 0.13 | 38.17 | 1.034 +- 0.004 | >>> |
| rms dy W_q+W_k | 1024 | 17.51 (reduced) | 17.45 +- 0.081 | - |  |  |
| rms dscores W_q+W_k | 64 | 100.7 (reduced) | 104.5 +- 0.13 | - |  |  |
| rms dscores W_q+W_k | 256 | 92.72 (reduced) | 93.71 +- 0.077 | - |  |  |
| rms dscores W_q+W_k | 1024 | 91.04 (reduced) | 91.25 +- 0.067 | - |  |  |

#### exponents qknorm / adam (MC slope 256 -> 1024)

rules: W_q: init -0.5, lr -1.0, eps -1.5; W_k: init -0.5, lr -1.0, eps -1.5; W_v: init -0.5, lr -1.0, eps -1.0; W_o: init -1.0, lr -1.0, eps 0.0; score factor {'scores': -1.0}

| quantity | MC slope | limit's slope, same widths | engine exponent |
|---|---|---|---|
| scores at init | -0.503 +- 0.003 | -0.501 +- 0.001 | -0.5 |
| y at init | -0.543 +- 0.008 | - | -0.5 |
| first-step dscores (all) | -0.019 +- 0.001 | -0.013 +- 0.000 | 0.0 |
| first-step dy (all) | -0.091 +- 0.002 | -0.091 +- 0.001 | 0.0 |
| gradient RMS W_q (engine: eps) | -1.501 +- 0.007 | -1.499 +- 0.003 | -1.5 |
| gradient RMS W_k (engine: eps) | -1.500 +- 0.007 | -1.499 +- 0.003 | -1.5 |
| gradient RMS W_v (engine: eps) | -1.038 +- 0.008 | -1.042 +- 0.006 | -1.0 |
| gradient RMS W_o (engine: eps) | -0.038 +- 0.008 | -0.042 +- 0.006 | 0.0 |

### gqa / sgd

| reading | width | limit | torch MC | engine | engine / MC | blocks |
|---|---|---|---|---|---|---|
| gain W_q | 64 | 125.6 (reduced) | 133.4 +- 1.4 | 133.1 | 0.998 +- 0.010 | <<> |
| gain W_q | 256 | 125.6 (reduced) | 126.9 +- 1.2 | 132.7 | 1.046 +- 0.010 | >>> |
| gain W_q | 1024 | 125.6 (reduced) | 126 +- 1.5 | 132.6 | 1.052 +- 0.013 | >>> |
| step norm W_q | 64 | 11.21 (reduced) | 11.55 +- 0.06 | 11.53 | 0.999 +- 0.005 | <<> |
| step norm W_q | 256 | 11.21 (reduced) | 11.26 +- 0.052 | 11.52 | 1.023 +- 0.005 | >>> |
| step norm W_q | 1024 | 11.21 (reduced) | 11.23 +- 0.068 | 11.51 | 1.026 +- 0.006 | >>> |
| gain W_k | 64 | 128.3 (reduced) | 136.4 +- 1.5 | 133.1 | 0.975 +- 0.010 | <<> |
| gain W_k | 256 | 128.3 (reduced) | 129.2 +- 1.2 | 132.7 | 1.027 +- 0.009 | >>> |
| gain W_k | 1024 | 128.3 (reduced) | 128.8 +- 1.6 | 132.6 | 1.029 +- 0.012 | >>> |
| step norm W_k | 64 | 11.33 (reduced) | 11.68 +- 0.062 | 11.53 | 0.988 +- 0.005 | <<> |
| step norm W_k | 256 | 11.33 (reduced) | 11.37 +- 0.052 | 11.52 | 1.013 +- 0.005 | >>> |
| step norm W_k | 1024 | 11.33 (reduced) | 11.35 +- 0.068 | 11.51 | 1.015 +- 0.006 | >>> |
| gain W_v | 64 | 306.4 (reduced) | 318 +- 2.8 | 316.3 | 0.995 +- 0.009 | <>> |
| gain W_v | 256 | 306.4 (reduced) | 311.9 +- 3.2 | 314.3 | 1.007 +- 0.010 | >>< |
| gain W_v | 1024 | 306.4 (reduced) | 311.9 +- 5.2 | 313.7 | 1.006 +- 0.017 | <<> |
| step norm W_v | 64 | 17.5 (reduced) | 17.83 +- 0.078 | 17.79 | 0.997 +- 0.004 | <>> |
| step norm W_v | 256 | 17.5 (reduced) | 17.66 +- 0.091 | 17.73 | 1.004 +- 0.005 | >>< |
| step norm W_v | 1024 | 17.5 (reduced) | 17.66 +- 0.15 | 17.71 | 1.003 +- 0.008 | <<> |
| gain W_o | 64 | 306.3 (reduced) | 318.4 +- 2.7 | 316.3 | 0.993 +- 0.009 | <<> |
| gain W_o | 256 | 306.3 (reduced) | 309.4 +- 3.2 | 314.3 | 1.016 +- 0.010 | >>> |
| gain W_o | 1024 | 306.3 (reduced) | 312.6 +- 5.3 | 313.7 | 1.004 +- 0.017 | <<> |
| step norm W_o | 64 | 17.5 (reduced) | 17.84 +- 0.077 | 17.79 | 0.997 +- 0.004 | <<> |
| step norm W_o | 256 | 8.751 (reduced) | 8.795 +- 0.045 | 8.864 | 1.008 +- 0.005 | >>> |
| step norm W_o | 1024 | 4.375 (reduced) | 4.42 +- 0.037 | 4.428 | 1.002 +- 0.008 | <<> |
| rms dy all | 64 | 59.93 (reduced) | 63.61 +- 0.42 | 42.37 | 0.666 +- 0.004 | <<< |
| rms dy all | 256 | 56.85 (reduced) | 57.67 +- 0.36 | 39.82 | 0.690 +- 0.004 | <<< |
| rms dy all | 1024 | 56.05 (reduced) | 56.82 +- 0.56 | 39.17 | 0.689 +- 0.007 | <<< |
| rms dscores all | 64 | 18.78 (reduced) | 21.23 +- 0.15 | - |  |  |
| rms dscores all | 256 | 18.78 (reduced) | 19.33 +- 0.1 | - |  |  |
| rms dscores all | 1024 | 18.78 (reduced) | 18.94 +- 0.12 | - |  |  |
| rms dy W_q | 64 | 9.479 (reduced) | 10.87 +- 0.14 | 8.408 | 0.773 +- 0.010 | <<< |
| rms dy W_q | 256 | 7.218 (reduced) | 7.417 +- 0.055 | 7.1 | 0.957 +- 0.007 | <<< |
| rms dy W_q | 1024 | 6.532 (reduced) | 6.57 +- 0.05 | 6.747 | 1.027 +- 0.008 | >>> |
| rms dscores W_q | 64 | 9.912 (reduced) | 11.14 +- 0.087 | - |  |  |
| rms dscores W_q | 256 | 9.912 (reduced) | 10.22 +- 0.059 | - |  |  |
| rms dscores W_q | 1024 | 9.912 (reduced) | 9.983 +- 0.067 | - |  |  |
| rms dy W_k | 64 | 10.7 (reduced) | 12.33 +- 0.17 | 8.958 | 0.727 +- 0.010 | <<< |
| rms dy W_k | 256 | 7.718 (reduced) | 7.899 +- 0.059 | 7.565 | 0.958 +- 0.007 | <<< |
| rms dy W_k | 1024 | 6.772 (reduced) | 6.817 +- 0.051 | 7.19 | 1.055 +- 0.008 | >>> |
| rms dscores W_k | 64 | 11.57 (reduced) | 13.02 +- 0.11 | - |  |  |
| rms dscores W_k | 256 | 11.57 (reduced) | 11.88 +- 0.066 | - |  |  |
| rms dscores W_k | 1024 | 11.57 (reduced) | 11.66 +- 0.078 | - |  |  |
| rms dy W_v | 64 | 26.31 (reduced) | 27.48 +- 0.2 | 23.02 | 0.838 +- 0.006 | <<< |
| rms dy W_v | 256 | 24 (reduced) | 24.42 +- 0.18 | 21.54 | 0.882 +- 0.006 | <<< |
| rms dy W_v | 1024 | 23.39 (reduced) | 23.72 +- 0.26 | 21.17 | 0.893 +- 0.010 | <<< |
| rms dy W_o | 64 | 24.16 (reduced) | 25.16 +- 0.19 | 24 | 0.954 +- 0.007 | <<< |
| rms dy W_o | 256 | 23.45 (reduced) | 23.61 +- 0.17 | 23.52 | 0.996 +- 0.007 | <>< |
| rms dy W_o | 1024 | 23.26 (reduced) | 23.62 +- 0.26 | 23.4 | 0.991 +- 0.011 | <<> |
| rms dy W_o+W_v | 64 | 48.65 (reduced) | 50.73 +- 0.34 | 33.26 | 0.656 +- 0.004 | <<< |
| rms dy W_o+W_v | 256 | 46.96 (reduced) | 47.54 +- 0.33 | 31.9 | 0.671 +- 0.005 | <<< |
| rms dy W_o+W_v | 1024 | 46.53 (reduced) | 47.21 +- 0.51 | 31.56 | 0.668 +- 0.007 | <<< |
| rms dy W_q+W_k | 64 | 19.07 (reduced) | 21.93 +- 0.27 | 17.02 | 0.776 +- 0.009 | <<< |
| rms dy W_q+W_k | 256 | 14.56 (reduced) | 14.92 +- 0.1 | 14.42 | 0.967 +- 0.007 | <<< |
| rms dy W_q+W_k | 1024 | 13.2 (reduced) | 13.28 +- 0.097 | 13.72 | 1.033 +- 0.008 | >>> |
| rms dscores W_q+W_k | 64 | 18.78 (reduced) | 21.23 +- 0.15 | - |  |  |
| rms dscores W_q+W_k | 256 | 18.78 (reduced) | 19.33 +- 0.1 | - |  |  |
| rms dscores W_q+W_k | 1024 | 18.78 (reduced) | 18.94 +- 0.12 | - |  |  |

#### exponents gqa / sgd (MC slope 256 -> 1024)

rules: W_q: init -0.5, lr 0.0, eps None; W_k: init -0.5, lr 0.0, eps None; W_v: init -0.5, lr 0.0, eps None; W_o: init -1.0, lr -1.0, eps None; score factor {'scores': 0.0}

| quantity | MC slope | limit's slope, same widths | engine exponent |
|---|---|---|---|
| scores at init | -0.001 +- 0.002 | +0.000 +- 0.001 | 0.0 |
| y at init | -0.504 +- 0.006 | - | -0.5 |
| first-step dscores (all) | -0.015 +- 0.006 | +0.000 +- 0.004 | 0.0 |
| first-step dy (all) | -0.011 +- 0.008 | -0.010 +- 0.006 | 0.0 |
| gradient RMS W_q (engine: eps) | -1.002 +- 0.005 | -1.000 +- 0.004 | None |
| gradient RMS W_k (engine: eps) | -1.001 +- 0.005 | -1.000 +- 0.004 | None |
| gradient RMS W_v (engine: eps) | -1.000 +- 0.007 | -1.000 +- 0.005 | None |
| gradient RMS W_o (engine: eps) | +0.004 +- 0.007 | +0.000 +- 0.005 | None |

### gqa / adam

| reading | width | limit | torch MC | engine | engine / MC | blocks |
|---|---|---|---|---|---|---|
| gain W_q | 64 | 459.4 (reduced) | 466.6 +- 2.2 | 553.7 | 1.187 +- 0.006 | >>> |
| gain W_q | 256 | 459.4 (reduced) | 460 +- 2 | 552.9 | 1.202 +- 0.005 | >>> |
| gain W_q | 1024 | 459.4 (reduced) | 459.2 +- 2.7 | 552.7 | 1.203 +- 0.007 | >>> |
| step norm W_q | 64 | 64 (reduced) | 64 +- 0 | 64 | 1.000 +- 0.000 | === |
| step norm W_q | 256 | 64 (reduced) | 64 +- 0 | 64 | 1.000 +- 0.000 | === |
| step norm W_q | 1024 | 64 (reduced) | 64 +- 0 | 64 | 1.000 +- 0.000 | === |
| gain W_k | 64 | 343.1 (reduced) | 348.6 +- 1.7 | 391.5 | 1.123 +- 0.005 | >>> |
| gain W_k | 256 | 343.1 (reduced) | 343.3 +- 1.5 | 390.9 | 1.139 +- 0.005 | >>> |
| gain W_k | 1024 | 343.1 (reduced) | 343.4 +- 2.1 | 390.8 | 1.138 +- 0.007 | >>> |
| step norm W_k | 64 | 45.25 (reduced) | 45.25 +- 0 | 45.25 | 1.000 +- 0.000 | === |
| step norm W_k | 256 | 45.25 (reduced) | 45.25 +- 0 | 45.25 | 1.000 +- 0.000 | === |
| step norm W_k | 1024 | 45.25 (reduced) | 45.25 +- 0 | 45.25 | 1.000 +- 0.000 | === |
| gain W_v | 64 | 548 (reduced) | 556.2 +- 2.3 | 603.6 | 1.085 +- 0.004 | >>> |
| gain W_v | 256 | 548 (reduced) | 552.4 +- 2.7 | 601.7 | 1.089 +- 0.005 | >>> |
| gain W_v | 1024 | 548 (reduced) | 551.6 +- 4.2 | 601.2 | 1.090 +- 0.008 | >>> |
| step norm W_v | 64 | 45.25 (reduced) | 45.25 +- 0 | 45.25 | 1.000 +- 0.000 | === |
| step norm W_v | 256 | 45.25 (reduced) | 45.25 +- 0 | 45.25 | 1.000 +- 0.000 | === |
| step norm W_v | 1024 | 45.25 (reduced) | 45.25 +- 0 | 45.25 | 1.000 +- 0.000 | === |
| gain W_o | 64 | 275.7 (reduced) | 280 +- 1.2 | 301.9 | 1.078 +- 0.004 | >>> |
| gain W_o | 256 | 275.7 (reduced) | 276.1 +- 1.4 | 300.9 | 1.090 +- 0.005 | >>> |
| gain W_o | 1024 | 275.7 (reduced) | 277.3 +- 2.2 | 300.6 | 1.084 +- 0.009 | >>> |
| step norm W_o | 64 | 22.63 (reduced) | 22.63 +- 0 | 22.63 | 1.000 +- 0.000 | === |
| step norm W_o | 256 | 11.31 (reduced) | 11.31 +- 0 | 11.31 | 1.000 +- 0.000 | === |
| step norm W_o | 1024 | 5.657 (reduced) | 5.657 +- 0 | 5.657 | 1.000 +- 0.000 | === |
| rms dy all | 64 | 104.6 (reduced) | 107.5 +- 0.29 | 93.93 | 0.873 +- 0.002 | <<< |
| rms dy all | 256 | 96.18 (reduced) | 96.68 +- 0.2 | 85.41 | 0.883 +- 0.002 | <<< |
| rms dy all | 1024 | 93.95 (reduced) | 94.14 +- 0.22 | 83.21 | 0.884 +- 0.002 | <<< |
| rms dscores all | 64 | 63.11 (reduced) | 66.81 +- 0.14 | - |  |  |
| rms dscores all | 256 | 63.11 (reduced) | 64.07 +- 0.088 | - |  |  |
| rms dscores all | 1024 | 63.11 (reduced) | 63.35 +- 0.071 | - |  |  |
| rms dy W_q | 64 | 31.79 (reduced) | 33.4 +- 0.14 | 35.09 | 1.051 +- 0.005 | >>> |
| rms dy W_q | 256 | 25.69 (reduced) | 25.89 +- 0.072 | 29.6 | 1.143 +- 0.003 | >>> |
| rms dy W_q | 1024 | 23.92 (reduced) | 23.93 +- 0.052 | 28.13 | 1.176 +- 0.003 | >>> |
| rms dscores W_q | 64 | 38.9 (reduced) | 41.07 +- 0.097 | - |  |  |
| rms dscores W_q | 256 | 38.9 (reduced) | 39.5 +- 0.063 | - |  |  |
| rms dscores W_q | 1024 | 38.9 (reduced) | 39.03 +- 0.05 | - |  |  |
| rms dy W_k | 64 | 26.5 (reduced) | 27.95 +- 0.12 | 26.36 | 0.943 +- 0.004 | <<< |
| rms dy W_k | 256 | 20.04 (reduced) | 20.18 +- 0.057 | 22.29 | 1.105 +- 0.003 | >>> |
| rms dy W_k | 1024 | 18.07 (reduced) | 18.09 +- 0.041 | 21.2 | 1.172 +- 0.003 | >>> |
| rms dscores W_k | 64 | 33.1 (reduced) | 35.04 +- 0.078 | - |  |  |
| rms dscores W_k | 256 | 33.1 (reduced) | 33.6 +- 0.051 | - |  |  |
| rms dscores W_k | 1024 | 33.1 (reduced) | 33.24 +- 0.041 | - |  |  |
| rms dy W_v | 64 | 44.82 (reduced) | 45.56 +- 0.14 | 43.94 | 0.964 +- 0.003 | <<< |
| rms dy W_v | 256 | 40.83 (reduced) | 41.08 +- 0.1 | 41.25 | 1.004 +- 0.003 | >>> |
| rms dy W_v | 1024 | 39.76 (reduced) | 39.86 +- 0.11 | 40.57 | 1.018 +- 0.003 | >>> |
| rms dy W_o | 64 | 22.27 (reduced) | 22.56 +- 0.078 | 21.63 | 0.959 +- 0.003 | <<< |
| rms dy W_o | 256 | 21.77 (reduced) | 21.76 +- 0.065 | 21.3 | 0.979 +- 0.003 | <<< |
| rms dy W_o | 1024 | 21.64 (reduced) | 21.69 +- 0.083 | 21.21 | 0.978 +- 0.004 | <<< |
| rms dy W_o+W_v | 64 | 64.01 (reduced) | 64.97 +- 0.18 | 48.97 | 0.754 +- 0.002 | <<< |
| rms dy W_o+W_v | 256 | 60.94 (reduced) | 61.17 +- 0.14 | 46.42 | 0.759 +- 0.002 | <<< |
| rms dy W_o+W_v | 1024 | 60.15 (reduced) | 60.26 +- 0.17 | 45.78 | 0.760 +- 0.002 | <<< |
| rms dy W_q+W_k | 64 | 55.82 (reduced) | 58.68 +- 0.24 | 60.2 | 1.026 +- 0.004 | >>> |
| rms dy W_q+W_k | 256 | 44.93 (reduced) | 45.24 +- 0.12 | 51.04 | 1.128 +- 0.003 | >>> |
| rms dy W_q+W_k | 1024 | 41.76 (reduced) | 41.78 +- 0.087 | 48.56 | 1.162 +- 0.002 | >>> |
| rms dscores W_q+W_k | 64 | 63.11 (reduced) | 66.81 +- 0.14 | - |  |  |
| rms dscores W_q+W_k | 256 | 63.11 (reduced) | 64.07 +- 0.088 | - |  |  |
| rms dscores W_q+W_k | 1024 | 63.11 (reduced) | 63.35 +- 0.071 | - |  |  |

#### exponents gqa / adam (MC slope 256 -> 1024)

rules: W_q: init -0.5, lr -1.0, eps -1.0; W_k: init -0.5, lr -1.0, eps -1.0; W_v: init -0.5, lr -1.0, eps -1.0; W_o: init -1.0, lr -1.0, eps 0.0; score factor {'scores': 0.0}

| quantity | MC slope | limit's slope, same widths | engine exponent |
|---|---|---|---|
| scores at init | -0.001 +- 0.002 | +0.000 +- 0.001 | 0.0 |
| y at init | -0.504 +- 0.006 | - | -0.5 |
| first-step dscores (all) | -0.008 +- 0.001 | +0.000 +- 0.000 | 0.0 |
| first-step dy (all) | -0.019 +- 0.002 | -0.017 +- 0.001 | 0.0 |
| gradient RMS W_q (engine: eps) | -1.002 +- 0.005 | -1.000 +- 0.004 | -1.0 |
| gradient RMS W_k (engine: eps) | -1.001 +- 0.005 | -1.000 +- 0.004 | -1.0 |
| gradient RMS W_v (engine: eps) | -1.000 +- 0.007 | -1.000 +- 0.005 | -1.0 |
| gradient RMS W_o (engine: eps) | +0.004 +- 0.007 | +0.000 +- 0.005 | 0.0 |

### heads / sgd

| reading | width | limit | torch MC | engine | engine / MC | blocks |
|---|---|---|---|---|---|---|
| gain W_q | 64 | 125.2 (reduced) | 130.8 +- 1.3 | 133.1 | 1.017 +- 0.010 | >>> |
| gain W_q | 256 | 125.2 (reduced) | 129.2 +- 1.1 | 132.7 | 1.027 +- 0.009 | >>> |
| gain W_q | 1024 | 125.2 (reduced) | 128.8 +- 1.5 | - |  |  |
| step norm W_q | 64 | 11.19 (reduced) | 11.44 +- 0.055 | 11.53 | 1.009 +- 0.005 | >>> |
| step norm W_q | 256 | 11.19 (reduced) | 11.37 +- 0.05 | 11.52 | 1.013 +- 0.004 | >>> |
| step norm W_q | 1024 | 11.19 (reduced) | 11.35 +- 0.065 | - |  |  |
| gain W_k | 64 | 128.3 (reduced) | 134.3 +- 1.4 | 133.1 | 0.990 +- 0.010 | ><< |
| gain W_k | 256 | 128.3 (reduced) | 131.6 +- 1.2 | 132.7 | 1.008 +- 0.009 | >>< |
| gain W_k | 1024 | 128.3 (reduced) | 131.2 +- 1.5 | - |  |  |
| step norm W_k | 64 | 11.33 (reduced) | 11.59 +- 0.058 | 11.53 | 0.995 +- 0.005 | ><< |
| step norm W_k | 256 | 11.33 (reduced) | 11.47 +- 0.051 | 11.52 | 1.004 +- 0.004 | >>< |
| step norm W_k | 1024 | 11.33 (reduced) | 11.45 +- 0.066 | - |  |  |
| gain W_v | 64 | 307.1 (reduced) | 319.2 +- 2.6 | 316.3 | 0.991 +- 0.008 | ><< |
| gain W_v | 256 | 307.1 (reduced) | 312.4 +- 3.2 | 314.3 | 1.006 +- 0.010 | ><> |
| gain W_v | 1024 | 307.1 (reduced) | 314.2 +- 4.7 | - |  |  |
| step norm W_v | 64 | 17.52 (reduced) | 17.86 +- 0.073 | 17.79 | 0.996 +- 0.004 | ><< |
| step norm W_v | 256 | 17.52 (reduced) | 17.68 +- 0.092 | 17.73 | 1.003 +- 0.005 | ><> |
| step norm W_v | 1024 | 17.52 (reduced) | 17.73 +- 0.13 | - |  |  |
| gain W_o | 64 | 307.2 (reduced) | 318.3 +- 2.6 | 316.3 | 0.994 +- 0.008 | ><< |
| gain W_o | 256 | 307.2 (reduced) | 311.3 +- 3.2 | 314.3 | 1.009 +- 0.010 | >>> |
| gain W_o | 1024 | 307.2 (reduced) | 313.4 +- 4.7 | - |  |  |
| step norm W_o | 64 | 17.53 (reduced) | 17.84 +- 0.073 | 17.79 | 0.997 +- 0.004 | ><< |
| step norm W_o | 256 | 8.763 (reduced) | 8.823 +- 0.046 | 8.864 | 1.005 +- 0.005 | >>> |
| step norm W_o | 1024 | 4.382 (reduced) | 4.426 +- 0.033 | - |  |  |
| rms dy all | 64 | 59.21 (reduced) | 62.66 +- 0.37 | 42.37 | 0.676 +- 0.004 | <<< |
| rms dy all | 256 | 56.71 (reduced) | 57.72 +- 0.37 | 39.82 | 0.690 +- 0.004 | <<< |
| rms dy all | 1024 | 56.06 (reduced) | 56.78 +- 0.49 | - |  |  |
| rms dscores all | 64 | 17.89 (reduced) | 20.18 +- 0.14 | - |  |  |
| rms dscores all | 256 | 17.89 (reduced) | 18.6 +- 0.098 | - |  |  |
| rms dscores all | 1024 | 17.89 (reduced) | 18.26 +- 0.11 | - |  |  |
| rms dy W_q | 64 | 9.418 (reduced) | 10.64 +- 0.12 | 8.408 | 0.790 +- 0.009 | <<< |
| rms dy W_q | 256 | 7.187 (reduced) | 7.517 +- 0.057 | 7.1 | 0.944 +- 0.007 | <<< |
| rms dy W_q | 1024 | 6.51 (reduced) | 6.672 +- 0.048 | - |  |  |
| rms dscores W_q | 64 | 9.9 (reduced) | 11.11 +- 0.086 | - |  |  |
| rms dscores W_q | 256 | 9.9 (reduced) | 10.29 +- 0.058 | - |  |  |
| rms dscores W_q | 1024 | 9.9 (reduced) | 10.13 +- 0.063 | - |  |  |
| rms dy W_k | 64 | 10.27 (reduced) | 11.62 +- 0.15 | 8.958 | 0.771 +- 0.010 | <<< |
| rms dy W_k | 256 | 7.577 (reduced) | 7.87 +- 0.061 | 7.565 | 0.961 +- 0.007 | <<< |
| rms dy W_k | 1024 | 6.737 (reduced) | 6.849 +- 0.05 | - |  |  |
| rms dscores W_k | 64 | 10.1 (reduced) | 11.36 +- 0.089 | - |  |  |
| rms dscores W_k | 256 | 10.1 (reduced) | 10.46 +- 0.059 | - |  |  |
| rms dscores W_k | 1024 | 10.1 (reduced) | 10.27 +- 0.065 | - |  |  |
| rms dy W_v | 64 | 25.13 (reduced) | 26.34 +- 0.18 | 23.02 | 0.874 +- 0.006 | <<< |
| rms dy W_v | 256 | 23.72 (reduced) | 24.08 +- 0.17 | 21.54 | 0.895 +- 0.006 | <<< |
| rms dy W_v | 1024 | 23.36 (reduced) | 23.67 +- 0.23 | - |  |  |
| rms dy W_o | 64 | 23.89 (reduced) | 24.94 +- 0.17 | 24 | 0.962 +- 0.007 | <<< |
| rms dy W_o | 256 | 23.38 (reduced) | 23.65 +- 0.17 | 23.52 | 0.994 +- 0.007 | <<< |
| rms dy W_o | 1024 | 23.25 (reduced) | 23.51 +- 0.23 | - |  |  |
| rms dy W_o+W_v | 64 | 47.92 (reduced) | 50.08 +- 0.31 | 33.26 | 0.664 +- 0.004 | <<< |
| rms dy W_o+W_v | 256 | 46.82 (reduced) | 47.44 +- 0.33 | 31.9 | 0.672 +- 0.005 | <<< |
| rms dy W_o+W_v | 1024 | 46.54 (reduced) | 47.11 +- 0.45 | - |  |  |
| rms dy W_q+W_k | 64 | 18.79 (reduced) | 21.2 +- 0.22 | 17.02 | 0.803 +- 0.008 | <<< |
| rms dy W_q+W_k | 256 | 14.46 (reduced) | 15.07 +- 0.11 | 14.42 | 0.957 +- 0.007 | <<< |
| rms dy W_q+W_k | 1024 | 13.16 (reduced) | 13.44 +- 0.094 | - |  |  |
| rms dscores W_q+W_k | 64 | 17.89 (reduced) | 20.18 +- 0.14 | - |  |  |
| rms dscores W_q+W_k | 256 | 17.89 (reduced) | 18.6 +- 0.098 | - |  |  |
| rms dscores W_q+W_k | 1024 | 17.89 (reduced) | 18.26 +- 0.11 | - |  |  |

#### exponents heads / sgd (MC slope 256 -> 1024)

rules: W_q: init -0.5, lr 0.0, eps None; W_k: init -0.5, lr 0.0, eps None; W_v: init -0.5, lr 0.0, eps None; W_o: init -1.0, lr -1.0, eps None; score factor {'scores': 0.0}

| quantity | MC slope | limit's slope, same widths | engine exponent |
|---|---|---|---|
| scores at init | -0.001 +- 0.002 | +0.000 +- 0.001 | 0.0 |
| y at init | -0.500 +- 0.007 | - | -0.5 |
| first-step dscores (all) | -0.013 +- 0.006 | +0.000 +- 0.004 | 0.0 |
| first-step dy (all) | -0.012 +- 0.008 | -0.008 +- 0.006 | 0.0 |
| gradient RMS W_q (engine: eps) | -1.001 +- 0.005 | -1.000 +- 0.004 | None |
| gradient RMS W_k (engine: eps) | -1.001 +- 0.005 | -1.000 +- 0.004 | None |
| gradient RMS W_v (engine: eps) | -0.998 +- 0.007 | -1.000 +- 0.005 | None |
| gradient RMS W_o (engine: eps) | +0.002 +- 0.007 | +0.000 +- 0.005 | None |

### heads / adam

| reading | width | limit | torch MC | engine | engine / MC | blocks |
|---|---|---|---|---|---|---|
| gain W_q | 64 | 458.9 (reduced) | 463.6 +- 2 | 553.7 | 1.194 +- 0.005 | >>> |
| gain W_q | 256 | 458.9 (reduced) | 464.4 +- 1.9 | 552.9 | 1.190 +- 0.005 | >>> |
| gain W_q | 1024 | 458.9 (reduced) | 464.2 +- 2.6 | - |  |  |
| step norm W_q | 64 | 64 (reduced) | 64 +- 0 | 64 | 1.000 +- 0.000 | === |
| step norm W_q | 256 | 64 (reduced) | 64 +- 0 | 64 | 1.000 +- 0.000 | === |
| step norm W_q | 1024 | 64 (reduced) | 64 +- 0 | - |  |  |
| gain W_k | 64 | 461.3 (reduced) | 465.9 +- 2.1 | 553.7 | 1.188 +- 0.005 | >>> |
| gain W_k | 256 | 461.3 (reduced) | 465.1 +- 1.9 | 552.9 | 1.189 +- 0.005 | >>> |
| gain W_k | 1024 | 461.3 (reduced) | 466.2 +- 2.6 | - |  |  |
| step norm W_k | 64 | 64 (reduced) | 64 +- 0 | 64 | 1.000 +- 0.000 | === |
| step norm W_k | 256 | 64 (reduced) | 64 +- 0 | 64 | 1.000 +- 0.000 | === |
| step norm W_k | 1024 | 64 (reduced) | 64 +- 0 | - |  |  |
| gain W_v | 64 | 756.6 (reduced) | 770.5 +- 3 | 853.7 | 1.108 +- 0.004 | >>> |
| gain W_v | 256 | 756.6 (reduced) | 763.9 +- 3.7 | 850.9 | 1.114 +- 0.005 | >>> |
| gain W_v | 1024 | 756.6 (reduced) | 766.8 +- 5.5 | - |  |  |
| step norm W_v | 64 | 64 (reduced) | 64 +- 0 | 64 | 1.000 +- 0.000 | === |
| step norm W_v | 256 | 64 (reduced) | 64 +- 0 | 64 | 1.000 +- 0.000 | === |
| step norm W_v | 1024 | 64 (reduced) | 64 +- 0 | - |  |  |
| gain W_o | 64 | 276.4 (reduced) | 279.2 +- 1.1 | 301.9 | 1.081 +- 0.004 | >>> |
| gain W_o | 256 | 276.4 (reduced) | 277.2 +- 1.4 | 300.9 | 1.085 +- 0.005 | >>> |
| gain W_o | 1024 | 276.4 (reduced) | 280.7 +- 2.1 | - |  |  |
| step norm W_o | 64 | 22.63 (reduced) | 22.63 +- 0 | 22.63 | 1.000 +- 0.000 | === |
| step norm W_o | 256 | 11.31 (reduced) | 11.31 +- 0 | 11.31 | 1.000 +- 0.000 | === |
| step norm W_o | 1024 | 5.657 (reduced) | 5.657 +- 0 | - |  |  |
| rms dy all | 64 | 125 (reduced) | 128.1 +- 0.32 | 117.6 | 0.918 +- 0.002 | <<< |
| rms dy all | 256 | 116.2 (reduced) | 117 +- 0.23 | 107.4 | 0.918 +- 0.002 | <<< |
| rms dy all | 1024 | 113.8 (reduced) | 114.3 +- 0.25 | - |  |  |
| rms dscores all | 64 | 70.58 (reduced) | 74.64 +- 0.15 | - |  |  |
| rms dscores all | 256 | 70.58 (reduced) | 71.57 +- 0.096 | - |  |  |
| rms dscores all | 1024 | 70.58 (reduced) | 70.91 +- 0.076 | - |  |  |
| rms dy W_q | 64 | 31.72 (reduced) | 33.15 +- 0.13 | 35.09 | 1.059 +- 0.004 | >>> |
| rms dy W_q | 256 | 25.65 (reduced) | 26.03 +- 0.069 | 29.6 | 1.137 +- 0.003 | >>> |
| rms dy W_q | 1024 | 23.89 (reduced) | 24.02 +- 0.05 | - |  |  |
| rms dscores W_q | 64 | 38.89 (reduced) | 41.04 +- 0.089 | - |  |  |
| rms dscores W_q | 256 | 38.89 (reduced) | 39.46 +- 0.057 | - |  |  |
| rms dscores W_q | 1024 | 38.89 (reduced) | 39.11 +- 0.045 | - |  |  |
| rms dy W_k | 64 | 33.56 (reduced) | 34.96 +- 0.14 | 37.28 | 1.066 +- 0.004 | >>> |
| rms dy W_k | 256 | 26.33 (reduced) | 26.57 +- 0.072 | 31.53 | 1.186 +- 0.003 | >>> |
| rms dy W_k | 1024 | 24.18 (reduced) | 24.25 +- 0.051 | - |  |  |
| rms dscores W_k | 64 | 38.85 (reduced) | 41.11 +- 0.087 | - |  |  |
| rms dscores W_k | 256 | 38.85 (reduced) | 39.36 +- 0.058 | - |  |  |
| rms dscores W_k | 1024 | 38.85 (reduced) | 39 +- 0.046 | - |  |  |
| rms dy W_v | 64 | 59.22 (reduced) | 60.29 +- 0.16 | 62.14 | 1.031 +- 0.003 | >>> |
| rms dy W_v | 256 | 55.82 (reduced) | 56.11 +- 0.12 | 58.33 | 1.040 +- 0.002 | >>> |
| rms dy W_v | 1024 | 54.93 (reduced) | 55.11 +- 0.13 | - |  |  |
| rms dy W_o | 64 | 22.16 (reduced) | 22.41 +- 0.067 | 21.63 | 0.965 +- 0.003 | <<< |
| rms dy W_o | 256 | 21.75 (reduced) | 21.75 +- 0.059 | 21.3 | 0.979 +- 0.003 | <<< |
| rms dy W_o | 1024 | 21.64 (reduced) | 21.76 +- 0.075 | - |  |  |
| rms dy W_o+W_v | 64 | 78.8 (reduced) | 80.01 +- 0.2 | 65.79 | 0.822 +- 0.002 | <<< |
| rms dy W_o+W_v | 256 | 76 (reduced) | 76.26 +- 0.15 | 62.1 | 0.814 +- 0.002 | <<< |
| rms dy W_o+W_v | 1024 | 75.28 (reduced) | 75.61 +- 0.19 | - |  |  |
| rms dy W_q+W_k | 64 | 63.41 (reduced) | 66.09 +- 0.25 | 70.87 | 1.072 +- 0.004 | >>> |
| rms dy W_q+W_k | 256 | 51.38 (reduced) | 52.01 +- 0.13 | 60.1 | 1.156 +- 0.003 | >>> |
| rms dy W_q+W_k | 1024 | 47.9 (reduced) | 48.11 +- 0.096 | - |  |  |
| rms dscores W_q+W_k | 64 | 70.58 (reduced) | 74.64 +- 0.15 | - |  |  |
| rms dscores W_q+W_k | 256 | 70.58 (reduced) | 71.57 +- 0.096 | - |  |  |
| rms dscores W_q+W_k | 1024 | 70.58 (reduced) | 70.91 +- 0.076 | - |  |  |

#### exponents heads / adam (MC slope 256 -> 1024)

rules: W_q: init -0.5, lr -1.0, eps -1.0; W_k: init -0.5, lr -1.0, eps -1.0; W_v: init -0.5, lr -1.0, eps -1.0; W_o: init -1.0, lr -1.0, eps 0.0; score factor {'scores': 0.0}

| quantity | MC slope | limit's slope, same widths | engine exponent |
|---|---|---|---|
| scores at init | -0.001 +- 0.002 | +0.000 +- 0.001 | 0.0 |
| y at init | -0.500 +- 0.007 | - | -0.5 |
| first-step dscores (all) | -0.007 +- 0.001 | +0.000 +- 0.000 | 0.0 |
| first-step dy (all) | -0.017 +- 0.002 | -0.015 +- 0.001 | 0.0 |
| gradient RMS W_q (engine: eps) | -1.001 +- 0.005 | -1.000 +- 0.004 | -1.0 |
| gradient RMS W_k (engine: eps) | -1.001 +- 0.005 | -1.000 +- 0.004 | -1.0 |
| gradient RMS W_v (engine: eps) | -0.998 +- 0.007 | -1.000 +- 0.005 | -1.0 |
| gradient RMS W_o (engine: eps) | +0.002 +- 0.007 | +0.000 +- 0.005 | 0.0 |

### headsnorm / sgd

| reading | width | limit | torch MC | engine | engine / MC | blocks |
|---|---|---|---|---|---|---|
| gain W_q | 64 | 154.7 (reduced) | 159.3 +- 1.6 | refused |  |  |
| gain W_q | 256 | 154.7 (reduced) | 158.1 +- 1.4 | refused |  |  |
| step norm W_q | 64 | 12.44 (reduced) | 12.62 +- 0.062 | refused |  |  |
| step norm W_q | 256 | 12.44 (reduced) | 12.57 +- 0.054 | refused |  |  |
| gain W_k | 64 | 155.2 (reduced) | 159.9 +- 1.5 | refused |  |  |
| gain W_k | 256 | 155.2 (reduced) | 158.4 +- 1.3 | refused |  |  |
| step norm W_k | 64 | 12.46 (reduced) | 12.65 +- 0.06 | refused |  |  |
| step norm W_k | 256 | 12.46 (reduced) | 12.59 +- 0.053 | refused |  |  |
| gain W_v | 64 | 313.1 (reduced) | 322.8 +- 2.5 | refused |  |  |
| gain W_v | 256 | 313.1 (reduced) | 317.6 +- 3.2 | refused |  |  |
| step norm W_v | 64 | 17.7 (reduced) | 17.97 +- 0.07 | refused |  |  |
| step norm W_v | 256 | 17.7 (reduced) | 17.82 +- 0.091 | refused |  |  |
| gain W_o | 64 | 313.3 (reduced) | 322.5 +- 2.5 | refused |  |  |
| gain W_o | 256 | 313.3 (reduced) | 317 +- 3.2 | refused |  |  |
| step norm W_o | 64 | 17.7 (reduced) | 17.96 +- 0.07 | refused |  |  |
| step norm W_o | 256 | 8.85 (reduced) | 8.902 +- 0.045 | refused |  |  |
| rms dy all | 64 | 62.83 (reduced) | 65.35 +- 0.36 | refused |  |  |
| rms dy all | 256 | 59.58 (reduced) | 60.35 +- 0.37 | refused |  |  |
| rms dscores all | 64 | 24.09 (reduced) | 25.59 +- 0.2 | refused |  |  |
| rms dscores all | 256 | 24.09 (reduced) | 24.55 +- 0.15 | refused |  |  |
| rms dy W_q | 64 | 13.03 (reduced) | 14.07 +- 0.26 | refused |  |  |
| rms dy W_q | 256 | 9.365 (reduced) | 9.577 +- 0.08 | refused |  |  |
| rms dscores W_q | 64 | 13.96 (reduced) | 14.89 +- 0.2 | refused |  |  |
| rms dscores W_q | 256 | 13.96 (reduced) | 14.34 +- 0.14 | refused |  |  |
| rms dy W_k | 64 | 12.67 (reduced) | 13.47 +- 0.17 | refused |  |  |
| rms dy W_k | 256 | 9.243 (reduced) | 9.454 +- 0.078 | refused |  |  |
| rms dscores W_k | 64 | 14.14 (reduced) | 14.96 +- 0.17 | refused |  |  |
| rms dscores W_k | 256 | 14.14 (reduced) | 14.25 +- 0.1 | refused |  |  |
| rms dy W_v | 64 | 25.29 (reduced) | 26.22 +- 0.17 | refused |  |  |
| rms dy W_v | 256 | 23.89 (reduced) | 24.18 +- 0.17 | refused |  |  |
| rms dy W_o | 64 | 24.06 (reduced) | 24.86 +- 0.16 | refused |  |  |
| rms dy W_o | 256 | 23.55 (reduced) | 23.77 +- 0.17 | refused |  |  |
| rms dy W_o+W_v | 64 | 48.24 (reduced) | 49.9 +- 0.3 | refused |  |  |
| rms dy W_o+W_v | 256 | 47.16 (reduced) | 47.66 +- 0.33 | refused |  |  |
| rms dy W_q+W_k | 64 | 23.9 (reduced) | 25.49 +- 0.29 | refused |  |  |
| rms dy W_q+W_k | 256 | 17.99 (reduced) | 18.4 +- 0.12 | refused |  |  |
| rms dscores W_q+W_k | 64 | 24.09 (reduced) | 25.59 +- 0.2 | refused |  |  |
| rms dscores W_q+W_k | 256 | 24.09 (reduced) | 24.55 +- 0.15 | refused |  |  |

engine refusal: `UnsupportedFirstStepError: first-step coefficients of op kind 'norm' with attributes {'over': Reduction(extents=(Dim(name='head_dim', size=1, base_size=None),), axes=None, groups=1, rank=None), 'norm_kind': 'rms', 'eps': 1e-12}: q_norm: its statistic over a fixed-size group of rows whose law is not `

#### exponents headsnorm / sgd (MC slope 64 -> 256)

rules: W_q: init -0.5, lr 0.0, eps None; W_k: init -0.5, lr 0.0, eps None; W_v: init -0.5, lr 0.0, eps None; W_o: init -1.0, lr -1.0, eps None; score factor {'scores': 0.0}

| quantity | MC slope | limit's slope, same widths | engine exponent |
|---|---|---|---|
| scores at init | +0.001 +- 0.001 | +0.000 +- 0.000 | 0.0 |
| y at init | -0.488 +- 0.005 | - | -0.5 |
| first-step dscores (all) | -0.030 +- 0.007 | +0.000 +- 0.005 | 0.0 |
| first-step dy (all) | -0.057 +- 0.006 | -0.038 +- 0.006 | 0.0 |
| gradient RMS W_q (engine: eps) | -1.003 +- 0.005 | -1.000 +- 0.004 | None |
| gradient RMS W_k (engine: eps) | -1.003 +- 0.005 | -1.000 +- 0.004 | None |
| gradient RMS W_v (engine: eps) | -1.006 +- 0.005 | -1.000 +- 0.005 | None |
| gradient RMS W_o (engine: eps) | -0.006 +- 0.005 | +0.000 +- 0.005 | None |

### headsnorm / adam

| reading | width | limit | torch MC | engine | engine / MC | blocks |
|---|---|---|---|---|---|---|
| gain W_q | 64 | 504.6 (reduced) | 509.4 +- 2.1 | refused |  |  |
| gain W_q | 256 | 504.6 (reduced) | 510.3 +- 2 | refused |  |  |
| step norm W_q | 64 | 64 (reduced) | 64 +- 0 | refused |  |  |
| step norm W_q | 256 | 64 (reduced) | 64 +- 0 | refused |  |  |
| gain W_k | 64 | 510.4 (reduced) | 515.5 +- 2.1 | refused |  |  |
| gain W_k | 256 | 510.4 (reduced) | 515.2 +- 2 | refused |  |  |
| step norm W_k | 64 | 64 (reduced) | 64 +- 0 | refused |  |  |
| step norm W_k | 256 | 64 (reduced) | 64 +- 0 | refused |  |  |
| gain W_v | 64 | 767.9 (reduced) | 780.7 +- 2.8 | refused |  |  |
| gain W_v | 256 | 767.9 (reduced) | 774.7 +- 3.7 | refused |  |  |
| step norm W_v | 64 | 64 (reduced) | 64 +- 0 | refused |  |  |
| step norm W_v | 256 | 64 (reduced) | 64 +- 0 | refused |  |  |
| gain W_o | 64 | 280.6 (reduced) | 283.1 +- 1.1 | refused |  |  |
| gain W_o | 256 | 280.6 (reduced) | 281.3 +- 1.4 | refused |  |  |
| step norm W_o | 64 | 22.63 (reduced) | 22.63 +- 0 | refused |  |  |
| step norm W_o | 256 | 11.31 (reduced) | 11.31 +- 0 | refused |  |  |
| rms dy all | 64 | 131.2 (reduced) | 133.4 +- 0.28 | refused |  |  |
| rms dy all | 256 | 121.1 (reduced) | 121.6 +- 0.21 | refused |  |  |
| rms dscores all | 64 | 80.84 (reduced) | 83.55 +- 0.12 | refused |  |  |
| rms dscores all | 256 | 80.84 (reduced) | 81.48 +- 0.073 | refused |  |  |
| rms dy W_q | 64 | 36.62 (reduced) | 37.42 +- 0.14 | refused |  |  |
| rms dy W_q | 256 | 28.77 (reduced) | 29.03 +- 0.069 | refused |  |  |
| rms dscores W_q | 64 | 45.05 (reduced) | 46.49 +- 0.096 | refused |  |  |
| rms dscores W_q | 256 | 45.05 (reduced) | 45.44 +- 0.067 | refused |  |  |
| rms dy W_k | 64 | 36.99 (reduced) | 37.89 +- 0.13 | refused |  |  |
| rms dy W_k | 256 | 29.06 (reduced) | 29.27 +- 0.067 | refused |  |  |
| rms dscores W_k | 64 | 45.84 (reduced) | 47.44 +- 0.1 | refused |  |  |
| rms dscores W_k | 256 | 45.84 (reduced) | 46.14 +- 0.063 | refused |  |  |
| rms dy W_v | 64 | 59.12 (reduced) | 59.98 +- 0.16 | refused |  |  |
| rms dy W_v | 256 | 55.75 (reduced) | 55.98 +- 0.12 | refused |  |  |
| rms dy W_o | 64 | 22.1 (reduced) | 22.27 +- 0.066 | refused |  |  |
| rms dy W_o | 256 | 21.68 (reduced) | 21.66 +- 0.059 | refused |  |  |
| rms dy W_o+W_v | 64 | 78.67 (reduced) | 79.61 +- 0.19 | refused |  |  |
| rms dy W_o+W_v | 256 | 75.9 (reduced) | 76.09 +- 0.15 | refused |  |  |
| rms dy W_q+W_k | 64 | 70.98 (reduced) | 72.54 +- 0.23 | refused |  |  |
| rms dy W_q+W_k | 256 | 57 (reduced) | 57.46 +- 0.12 | refused |  |  |
| rms dscores W_q+W_k | 64 | 80.84 (reduced) | 83.55 +- 0.12 | refused |  |  |
| rms dscores W_q+W_k | 256 | 80.84 (reduced) | 81.48 +- 0.073 | refused |  |  |

engine refusal: `UnsupportedFirstStepError: first-step coefficients of op kind 'norm' with attributes {'over': Reduction(extents=(Dim(name='head_dim', size=1, base_size=None),), axes=None, groups=1, rank=None), 'norm_kind': 'rms', 'eps': 1e-12}: q_norm: its statistic over a fixed-size group of rows whose law is not `

#### exponents headsnorm / adam (MC slope 64 -> 256)

rules: W_q: init -0.5, lr -1.0, eps -1.0; W_k: init -0.5, lr -1.0, eps -1.0; W_v: init -0.5, lr -1.0, eps -1.0; W_o: init -1.0, lr -1.0, eps 0.0; score factor {'scores': 0.0}

| quantity | MC slope | limit's slope, same widths | engine exponent |
|---|---|---|---|
| scores at init | +0.001 +- 0.001 | +0.000 +- 0.000 | 0.0 |
| y at init | -0.488 +- 0.005 | - | -0.5 |
| first-step dscores (all) | -0.018 +- 0.001 | +0.000 +- 0.001 | 0.0 |
| first-step dy (all) | -0.067 +- 0.002 | -0.058 +- 0.001 | 0.0 |
| gradient RMS W_q (engine: eps) | -1.003 +- 0.005 | -1.000 +- 0.004 | -1.0 |
| gradient RMS W_k (engine: eps) | -1.003 +- 0.005 | -1.000 +- 0.004 | -1.0 |
| gradient RMS W_v (engine: eps) | -1.006 +- 0.005 | -1.000 +- 0.005 | -1.0 |
| gradient RMS W_o (engine: eps) | -0.006 +- 0.005 | +0.000 +- 0.005 | 0.0 |

### rope / sgd

| reading | width | limit | torch MC | engine | engine / MC | blocks |
|---|---|---|---|---|---|---|
| gain W_q | 64 | 128.6 (reduced) | 134.4 +- 1.5 | 133.1 | 0.990 +- 0.011 | <<< |
| gain W_q | 256 | 36.82 (reduced) | 37.28 +- 0.42 | 36.86 | 0.989 +- 0.011 | ><< |
| gain W_q | 1024 | 9.364 (reduced) | 9.42 +- 0.14 | - |  |  |
| step norm W_q | 64 | 11.34 (reduced) | 11.59 +- 0.065 | 11.53 | 0.995 +- 0.006 | <<< |
| step norm W_q | 256 | 6.068 (reduced) | 6.106 +- 0.035 | 6.071 | 0.994 +- 0.006 | ><< |
| step norm W_q | 1024 | 3.06 (reduced) | 3.069 +- 0.023 | - |  |  |
| gain W_k | 64 | 130.1 (reduced) | 136.2 +- 1.5 | 133.1 | 0.977 +- 0.011 | <<< |
| gain W_k | 256 | 36.88 (reduced) | 37.39 +- 0.43 | 36.86 | 0.986 +- 0.011 | ><< |
| gain W_k | 1024 | 9.37 (reduced) | 9.431 +- 0.14 | - |  |  |
| step norm W_k | 64 | 11.41 (reduced) | 11.67 +- 0.065 | 11.53 | 0.989 +- 0.006 | <<< |
| step norm W_k | 256 | 6.073 (reduced) | 6.114 +- 0.035 | 6.071 | 0.993 +- 0.006 | ><< |
| step norm W_k | 1024 | 3.061 (reduced) | 3.071 +- 0.023 | - |  |  |
| gain W_v | 64 | 309.4 (reduced) | 321.2 +- 2.7 | 316.3 | 0.985 +- 0.008 | ><< |
| gain W_v | 256 | 233.7 (reduced) | 237.3 +- 2.9 | 235.5 | 0.993 +- 0.012 | <<< |
| gain W_v | 1024 | 207.7 (reduced) | 213.4 +- 4.1 | - |  |  |
| step norm W_v | 64 | 17.59 (reduced) | 17.92 +- 0.074 | 17.79 | 0.992 +- 0.004 | ><< |
| step norm W_v | 256 | 15.29 (reduced) | 15.4 +- 0.094 | 15.35 | 0.996 +- 0.006 | <<< |
| step norm W_v | 1024 | 14.41 (reduced) | 14.61 +- 0.14 | - |  |  |
| gain W_o | 64 | 309 (reduced) | 320.4 +- 2.7 | 316.3 | 0.987 +- 0.008 | ><< |
| gain W_o | 256 | 233.7 (reduced) | 236.3 +- 2.9 | 235.5 | 0.997 +- 0.012 | ><> |
| gain W_o | 1024 | 207.8 (reduced) | 212.4 +- 4 | - |  |  |
| step norm W_o | 64 | 17.58 (reduced) | 17.9 +- 0.074 | 17.79 | 0.994 +- 0.004 | ><< |
| step norm W_o | 256 | 7.644 (reduced) | 7.686 +- 0.047 | 7.674 | 0.998 +- 0.006 | ><> |
| step norm W_o | 1024 | 3.604 (reduced) | 3.644 +- 0.035 | - |  |  |
| rms dy all | 64 | 60.57 (reduced) | 64.55 +- 0.42 | 43.74 | 0.678 +- 0.004 | <<< |
| rms dy all | 256 | 44.41 (reduced) | 44.94 +- 0.32 | 31.27 | 0.696 +- 0.005 | <<< |
| rms dy all | 1024 | 40.89 (reduced) | 41.4 +- 0.41 | - |  |  |
| rms dscores all | 64 | 24.19 (reduced) | 27.15 +- 0.21 | - |  |  |
| rms dscores all | 256 | 12.37 (reduced) | 12.78 +- 0.083 | - |  |  |
| rms dscores all | 1024 | 6.15 (reduced) | 6.215 +- 0.049 | - |  |  |
| rms dy W_q | 64 | 11.05 (reduced) | 12.76 +- 0.19 | 9.064 | 0.710 +- 0.010 | <<< |
| rms dy W_q | 256 | 2.688 (reduced) | 2.797 +- 0.028 | 2.358 | 0.843 +- 0.009 | <<< |
| rms dy W_q | 1024 | 0.6386 (reduced) | 0.6416 +- 0.0077 | - |  |  |
| rms dscores W_q | 64 | 12.84 (reduced) | 14.38 +- 0.12 | - |  |  |
| rms dscores W_q | 256 | 6.295 (reduced) | 6.499 +- 0.043 | - |  |  |
| rms dscores W_q | 1024 | 3.089 (reduced) | 3.119 +- 0.025 | - |  |  |
| rms dy W_k | 64 | 11.6 (reduced) | 13.41 +- 0.21 | 9.064 | 0.676 +- 0.011 | <<< |
| rms dy W_k | 256 | 2.719 (reduced) | 2.837 +- 0.029 | 2.358 | 0.831 +- 0.009 | <<< |
| rms dy W_k | 1024 | 0.6404 (reduced) | 0.6448 +- 0.0079 | - |  |  |
| rms dscores W_k | 64 | 12.97 (reduced) | 14.53 +- 0.12 | - |  |  |
| rms dscores W_k | 256 | 6.304 (reduced) | 6.518 +- 0.044 | - |  |  |
| rms dscores W_k | 1024 | 3.091 (reduced) | 3.124 +- 0.025 | - |  |  |
| rms dy W_v | 64 | 25.3 (reduced) | 26.53 +- 0.18 | 23.02 | 0.868 +- 0.006 | <<< |
| rms dy W_v | 256 | 21.27 (reduced) | 21.56 +- 0.16 | 20.56 | 0.954 +- 0.007 | <<< |
| rms dy W_v | 1024 | 20.25 (reduced) | 20.56 +- 0.21 | - |  |  |
| rms dy W_o | 64 | 24.05 (reduced) | 25.16 +- 0.17 | 24 | 0.954 +- 0.007 | <<< |
| rms dy W_o | 256 | 21 (reduced) | 21.19 +- 0.16 | 21.05 | 0.994 +- 0.007 | <<< |
| rms dy W_o | 1024 | 20.19 (reduced) | 20.39 +- 0.2 | - |  |  |
| rms dy W_o+W_v | 64 | 48.24 (reduced) | 50.5 +- 0.32 | 33.26 | 0.659 +- 0.004 | <<< |
| rms dy W_o+W_v | 256 | 42.03 (reduced) | 42.51 +- 0.31 | 29.43 | 0.692 +- 0.005 | <<< |
| rms dy W_o+W_v | 1024 | 40.38 (reduced) | 40.9 +- 0.41 | - |  |  |
| rms dy W_q+W_k | 64 | 21.97 (reduced) | 25.35 +- 0.37 | 18.13 | 0.715 +- 0.011 | <<< |
| rms dy W_q+W_k | 256 | 5.363 (reduced) | 5.587 +- 0.056 | 4.715 | 0.844 +- 0.008 | <<< |
| rms dy W_q+W_k | 1024 | 1.276 (reduced) | 1.284 +- 0.015 | - |  |  |
| rms dscores W_q+W_k | 64 | 24.19 (reduced) | 27.15 +- 0.21 | - |  |  |
| rms dscores W_q+W_k | 256 | 12.37 (reduced) | 12.78 +- 0.083 | - |  |  |
| rms dscores W_q+W_k | 1024 | 6.15 (reduced) | 6.215 +- 0.049 | - |  |  |

#### exponents rope / sgd (MC slope 256 -> 1024)

rules: W_q: init -0.5, lr 0.0, eps None; W_k: init -0.5, lr 0.0, eps None; W_v: init -0.5, lr 0.0, eps None; W_o: init -1.0, lr -1.0, eps None; score factor {'scores': -1.0}

| quantity | MC slope | limit's slope, same widths | engine exponent |
|---|---|---|---|
| scores at init | -0.504 +- 0.003 | -0.501 +- 0.001 | -0.5 |
| y at init | -0.543 +- 0.008 | - | -0.5 |
| first-step dscores (all) | -0.520 +- 0.007 | -0.504 +- 0.003 | -0.5 |
| first-step dy (all) | -0.059 +- 0.009 | -0.060 +- 0.006 | 0.0 |
| gradient RMS W_q (engine: eps) | -1.496 +- 0.007 | -1.494 +- 0.003 | None |
| gradient RMS W_k (engine: eps) | -1.497 +- 0.007 | -1.494 +- 0.003 | None |
| gradient RMS W_v (engine: eps) | -1.038 +- 0.008 | -1.042 +- 0.006 | None |
| gradient RMS W_o (engine: eps) | -0.038 +- 0.008 | -0.042 +- 0.006 | None |

### rope / adam

| reading | width | limit | torch MC | engine | engine / MC | blocks |
|---|---|---|---|---|---|---|
| gain W_q | 64 | 473.1 (reduced) | 476.7 +- 2.4 | 553.7 | 1.162 +- 0.006 | >>> |
| gain W_q | 256 | 258.6 (reduced) | 259.1 +- 1.4 | 291.4 | 1.125 +- 0.006 | >>> |
| gain W_q | 1024 | 131.5 (reduced) | 131.6 +- 0.97 | - |  |  |
| step norm W_q | 64 | 64 (reduced) | 64 +- 0 | 64 | 1.000 +- 0.000 | === |
| step norm W_q | 256 | 64 (reduced) | 64 +- 0 | 64 | 1.000 +- 0.000 | === |
| step norm W_q | 1024 | 64 (reduced) | 64 +- 0 | - |  |  |
| gain W_k | 64 | 475.3 (reduced) | 478.6 +- 2.4 | 553.7 | 1.157 +- 0.006 | >>> |
| gain W_k | 256 | 259 (reduced) | 259.3 +- 1.4 | 291.4 | 1.124 +- 0.006 | >>> |
| gain W_k | 1024 | 131.6 (reduced) | 131.7 +- 0.98 | - |  |  |
| step norm W_k | 64 | 64 (reduced) | 64 +- 0 | 64 | 1.000 +- 0.000 | === |
| step norm W_k | 256 | 64 (reduced) | 64 +- 0 | 64 | 1.000 +- 0.000 | === |
| step norm W_k | 1024 | 64 (reduced) | 64 +- 0 | - |  |  |
| gain W_v | 64 | 762.9 (reduced) | 775.1 +- 3 | 853.7 | 1.101 +- 0.004 | >>> |
| gain W_v | 256 | 641.7 (reduced) | 646.5 +- 3.7 | 736.7 | 1.139 +- 0.007 | >>> |
| gain W_v | 1024 | 585.9 (reduced) | 593.9 +- 5.6 | - |  |  |
| step norm W_v | 64 | 64 (reduced) | 64 +- 0 | 64 | 1.000 +- 0.000 | === |
| step norm W_v | 256 | 64 (reduced) | 64 +- 0 | 64 | 1.000 +- 0.000 | === |
| step norm W_v | 1024 | 64 (reduced) | 64 +- 0 | - |  |  |
| gain W_o | 64 | 278.6 (reduced) | 280.9 +- 1.1 | 301.9 | 1.075 +- 0.004 | >>> |
| gain W_o | 256 | 234.3 (reduced) | 234.5 +- 1.4 | 260.5 | 1.111 +- 0.006 | >>> |
| gain W_o | 1024 | 213.4 (reduced) | 217.7 +- 2.2 | - |  |  |
| step norm W_o | 64 | 22.63 (reduced) | 22.63 +- 0 | 22.63 | 1.000 +- 0.000 | === |
| step norm W_o | 256 | 11.31 (reduced) | 11.31 +- 0 | 11.31 | 1.000 +- 0.000 | === |
| step norm W_o | 1024 | 5.657 (reduced) | 5.657 +- 0 | - |  |  |
| rms dy all | 64 | 132.3 (reduced) | 135.8 +- 0.38 | 124.1 | 0.914 +- 0.003 | <<< |
| rms dy all | 256 | 97.6 (reduced) | 97.98 +- 0.21 | 90.7 | 0.926 +- 0.002 | <<< |
| rms dy all | 1024 | 86.19 (reduced) | 86.42 +- 0.17 | - |  |  |
| rms dscores all | 64 | 95.64 (reduced) | 100.4 +- 0.2 | - |  |  |
| rms dscores all | 256 | 92.14 (reduced) | 93.44 +- 0.14 | - |  |  |
| rms dscores all | 1024 | 91.14 (reduced) | 91.54 +- 0.11 | - |  |  |
| rms dy W_q | 64 | 37.79 (reduced) | 39.59 +- 0.18 | 37.85 | 0.956 +- 0.004 | <<< |
| rms dy W_q | 256 | 18.23 (reduced) | 18.52 +- 0.075 | 18.64 | 1.007 +- 0.004 | >>> |
| rms dy W_q | 1024 | 8.779 (reduced) | 8.77 +- 0.043 | - |  |  |
| rms dscores W_q | 64 | 50.54 (reduced) | 53.04 +- 0.12 | - |  |  |
| rms dscores W_q | 256 | 46.77 (reduced) | 47.48 +- 0.074 | - |  |  |
| rms dscores W_q | 1024 | 45.73 (reduced) | 45.94 +- 0.058 | - |  |  |
| rms dy W_k | 64 | 39.27 (reduced) | 41.1 +- 0.19 | 37.85 | 0.921 +- 0.004 | <<< |
| rms dy W_k | 256 | 18.43 (reduced) | 18.68 +- 0.078 | 18.64 | 0.998 +- 0.004 | <<< |
| rms dy W_k | 1024 | 8.807 (reduced) | 8.792 +- 0.043 | - |  |  |
| rms dscores W_k | 64 | 50.58 (reduced) | 53.14 +- 0.12 | - |  |  |
| rms dscores W_k | 256 | 46.81 (reduced) | 47.45 +- 0.076 | - |  |  |
| rms dscores W_k | 1024 | 45.77 (reduced) | 45.98 +- 0.057 | - |  |  |
| rms dy W_v | 64 | 59.52 (reduced) | 60.57 +- 0.16 | 62.14 | 1.026 +- 0.003 | >>> |
| rms dy W_v | 256 | 55.87 (reduced) | 56.1 +- 0.11 | 64.31 | 1.146 +- 0.002 | >>> |
| rms dy W_v | 1024 | 56.45 (reduced) | 56.54 +- 0.093 | - |  |  |
| rms dy W_o | 64 | 22.31 (reduced) | 22.53 +- 0.068 | 21.63 | 0.960 +- 0.003 | <<< |
| rms dy W_o | 256 | 22.28 (reduced) | 22.28 +- 0.059 | 21.92 | 0.984 +- 0.003 | <<< |
| rms dy W_o | 1024 | 23.41 (reduced) | 23.48 +- 0.062 | - |  |  |
| rms dy W_o+W_v | 64 | 79.24 (reduced) | 80.41 +- 0.2 | 65.79 | 0.818 +- 0.002 | <<< |
| rms dy W_o+W_v | 256 | 76.24 (reduced) | 76.42 +- 0.15 | 67.94 | 0.889 +- 0.002 | <<< |
| rms dy W_o+W_v | 1024 | 77.66 (reduced) | 77.92 +- 0.14 | - |  |  |
| rms dy W_q+W_k | 64 | 75.51 (reduced) | 78.96 +- 0.35 | 75.56 | 0.957 +- 0.004 | <<< |
| rms dy W_q+W_k | 256 | 36.45 (reduced) | 36.97 +- 0.15 | 37.28 | 1.008 +- 0.004 | >>> |
| rms dy W_q+W_k | 1024 | 17.56 (reduced) | 17.53 +- 0.085 | - |  |  |
| rms dscores W_q+W_k | 64 | 95.64 (reduced) | 100.4 +- 0.2 | - |  |  |
| rms dscores W_q+W_k | 256 | 92.14 (reduced) | 93.44 +- 0.14 | - |  |  |
| rms dscores W_q+W_k | 1024 | 91.14 (reduced) | 91.54 +- 0.11 | - |  |  |

#### exponents rope / adam (MC slope 256 -> 1024)

rules: W_q: init -0.5, lr -1.0, eps -1.5; W_k: init -0.5, lr -1.0, eps -1.5; W_v: init -0.5, lr -1.0, eps -1.0; W_o: init -1.0, lr -1.0, eps 0.0; score factor {'scores': -1.0}

| quantity | MC slope | limit's slope, same widths | engine exponent |
|---|---|---|---|
| scores at init | -0.504 +- 0.003 | -0.501 +- 0.001 | -0.5 |
| y at init | -0.543 +- 0.008 | - | -0.5 |
| first-step dscores (all) | -0.015 +- 0.001 | -0.008 +- 0.000 | 0.0 |
| first-step dy (all) | -0.091 +- 0.002 | -0.090 +- 0.001 | 0.0 |
| gradient RMS W_q (engine: eps) | -1.496 +- 0.007 | -1.494 +- 0.003 | -1.5 |
| gradient RMS W_k (engine: eps) | -1.497 +- 0.007 | -1.494 +- 0.003 | -1.5 |
| gradient RMS W_v (engine: eps) | -1.038 +- 0.008 | -1.042 +- 0.006 | -1.0 |
| gradient RMS W_o (engine: eps) | -0.038 +- 0.008 | -0.042 +- 0.006 | 0.0 |

### causal / sgd

| reading | width | limit | torch MC | engine | engine / MC | blocks |
|---|---|---|---|---|---|---|
| gain W_q | 64 | 93.31 (reduced) | 95.84 +- 1.3 | 96.9 | 1.011 +- 0.014 | >>> |
| gain W_q | 256 | 29.5 (reduced) | 30.03 +- 0.44 | 29.74 | 0.990 +- 0.014 | <>< |
| gain W_q | 1024 | 8.047 (reduced) | 8.099 +- 0.16 | - |  |  |
| step norm W_q | 64 | 9.66 (reduced) | 9.79 +- 0.067 | 9.844 | 1.006 +- 0.007 | >>> |
| step norm W_q | 256 | 5.431 (reduced) | 5.48 +- 0.04 | 5.454 | 0.995 +- 0.007 | <>< |
| step norm W_q | 1024 | 2.837 (reduced) | 2.846 +- 0.029 | - |  |  |
| gain W_k | 64 | 94.17 (reduced) | 96.13 +- 1.3 | 96.9 | 1.008 +- 0.014 | >>< |
| gain W_k | 256 | 29.56 (reduced) | 29.98 +- 0.45 | 29.74 | 0.992 +- 0.015 | <>< |
| gain W_k | 1024 | 8.056 (reduced) | 8.093 +- 0.16 | - |  |  |
| step norm W_k | 64 | 9.704 (reduced) | 9.805 +- 0.066 | 9.844 | 1.004 +- 0.007 | >>< |
| step norm W_k | 256 | 5.437 (reduced) | 5.475 +- 0.041 | 5.454 | 0.996 +- 0.007 | <>< |
| step norm W_k | 1024 | 2.838 (reduced) | 2.845 +- 0.029 | - |  |  |
| gain W_v | 64 | 497.8 (reduced) | 516.2 +- 4 | 507.8 | 0.984 +- 0.008 | <<< |
| gain W_v | 256 | 445 (reduced) | 448.8 +- 4.7 | 446.7 | 0.995 +- 0.011 | ><< |
| gain W_v | 1024 | 420.8 (reduced) | 431.4 +- 6.9 | - |  |  |
| step norm W_v | 64 | 22.31 (reduced) | 22.72 +- 0.088 | 22.54 | 0.992 +- 0.004 | <<< |
| step norm W_v | 256 | 21.09 (reduced) | 21.18 +- 0.11 | 21.14 | 0.998 +- 0.005 | ><< |
| step norm W_v | 1024 | 20.51 (reduced) | 20.77 +- 0.17 | - |  |  |
| gain W_o | 64 | 496.2 (reduced) | 514.9 +- 4 | 507.9 | 0.987 +- 0.008 | <<< |
| gain W_o | 256 | 445.2 (reduced) | 447.2 +- 4.7 | 446.8 | 0.999 +- 0.011 | ><< |
| gain W_o | 1024 | 421 (reduced) | 431 +- 6.9 | - |  |  |
| step norm W_o | 64 | 22.28 (reduced) | 22.69 +- 0.089 | 22.54 | 0.993 +- 0.004 | <<< |
| step norm W_o | 256 | 10.55 (reduced) | 10.57 +- 0.056 | 10.57 | 1.000 +- 0.005 | ><< |
| step norm W_o | 1024 | 5.13 (reduced) | 5.19 +- 0.041 | - |  |  |
| rms dy all | 64 | 80.95 (reduced) | 85.17 +- 0.51 | 58.59 | 0.688 +- 0.004 | <<< |
| rms dy all | 256 | 70.05 (reduced) | 70.64 +- 0.49 | 49.43 | 0.700 +- 0.005 | <<< |
| rms dy all | 1024 | 66.82 (reduced) | 68.01 +- 0.66 | - |  |  |
| rms dscores all | 64 | 20.52 (reduced) | 22.9 +- 0.2 | - |  |  |
| rms dscores all | 256 | 11.07 (reduced) | 11.47 +- 0.094 | - |  |  |
| rms dscores all | 1024 | 5.701 (reduced) | 5.762 +- 0.06 | - |  |  |
| rms dy W_q | 64 | 10.29 (reduced) | 11.58 +- 0.18 | 6.941 | 0.599 +- 0.010 | <<< |
| rms dy W_q | 256 | 2.84 (reduced) | 2.96 +- 0.041 | 2.028 | 0.685 +- 0.009 | <<< |
| rms dy W_q | 1024 | 0.7458 (reduced) | 0.7508 +- 0.013 | - |  |  |
| rms dscores W_q | 64 | 10.9 (reduced) | 12.18 +- 0.11 | - |  |  |
| rms dscores W_q | 256 | 5.63 (reduced) | 5.842 +- 0.048 | - |  |  |
| rms dscores W_q | 1024 | 2.863 (reduced) | 2.895 +- 0.03 | - |  |  |
| rms dy W_k | 64 | 10.59 (reduced) | 11.76 +- 0.19 | 7.353 | 0.625 +- 0.010 | <<< |
| rms dy W_k | 256 | 2.863 (reduced) | 2.984 +- 0.043 | 2.215 | 0.742 +- 0.011 | <<< |
| rms dy W_k | 1024 | 0.7473 (reduced) | 0.7508 +- 0.013 | - |  |  |
| rms dscores W_k | 64 | 11 (reduced) | 12.17 +- 0.11 | - |  |  |
| rms dscores W_k | 256 | 5.642 (reduced) | 5.834 +- 0.05 | - |  |  |
| rms dscores W_k | 1024 | 2.866 (reduced) | 2.893 +- 0.03 | - |  |  |
| rms dy W_v | 64 | 38.48 (reduced) | 40.31 +- 0.27 | 38.97 | 0.967 +- 0.006 | <<< |
| rms dy W_v | 256 | 34.6 (reduced) | 34.97 +- 0.26 | 34.69 | 0.992 +- 0.007 | ><< |
| rms dy W_v | 1024 | 33.31 (reduced) | 33.93 +- 0.34 | - |  |  |
| rms dy W_o | 64 | 36.51 (reduced) | 38.28 +- 0.26 | 35.36 | 0.924 +- 0.006 | <<< |
| rms dy W_o | 256 | 34.19 (reduced) | 34.36 +- 0.25 | 33.38 | 0.972 +- 0.007 | <<< |
| rms dy W_o | 1024 | 33.22 (reduced) | 33.79 +- 0.33 | - |  |  |
| rms dy W_o+W_v | 64 | 73.26 (reduced) | 76.78 +- 0.48 | 52.62 | 0.685 +- 0.004 | <<< |
| rms dy W_o+W_v | 256 | 68.4 (reduced) | 68.92 +- 0.48 | 48.14 | 0.699 +- 0.005 | <<< |
| rms dy W_o+W_v | 1024 | 66.43 (reduced) | 67.63 +- 0.66 | - |  |  |
| rms dy W_q+W_k | 64 | 20.29 (reduced) | 22.67 +- 0.34 | 13.61 | 0.600 +- 0.009 | <<< |
| rms dy W_q+W_k | 256 | 5.661 (reduced) | 5.902 +- 0.082 | 3.984 | 0.675 +- 0.009 | <<< |
| rms dy W_q+W_k | 1024 | 1.49 (reduced) | 1.499 +- 0.026 | - |  |  |
| rms dscores W_q+W_k | 64 | 20.52 (reduced) | 22.9 +- 0.2 | - |  |  |
| rms dscores W_q+W_k | 256 | 11.07 (reduced) | 11.47 +- 0.094 | - |  |  |
| rms dscores W_q+W_k | 1024 | 5.701 (reduced) | 5.762 +- 0.06 | - |  |  |

#### exponents causal / sgd (MC slope 256 -> 1024)

rules: W_q: init -0.5, lr 0.0, eps None; W_k: init -0.5, lr 0.0, eps None; W_v: init -0.5, lr 0.0, eps None; W_o: init -1.0, lr -1.0, eps None; score factor {'scores': -1.0}

| quantity | MC slope | limit's slope, same widths | engine exponent |
|---|---|---|---|
| scores at init | -0.503 +- 0.003 | -0.501 +- 0.001 | -0.5 |
| y at init | -0.524 +- 0.007 | - | -0.5 |
| first-step dscores (all) | -0.497 +- 0.010 | -0.478 +- 0.004 | -0.5 |
| first-step dy (all) | -0.027 +- 0.009 | -0.034 +- 0.006 | 0.0 |
| gradient RMS W_q (engine: eps) | -1.473 +- 0.009 | -1.469 +- 0.004 | None |
| gradient RMS W_k (engine: eps) | -1.472 +- 0.009 | -1.469 +- 0.004 | None |
| gradient RMS W_v (engine: eps) | -1.014 +- 0.007 | -1.020 +- 0.005 | None |
| gradient RMS W_o (engine: eps) | -0.013 +- 0.007 | -0.020 +- 0.005 | None |

### causal / adam

| reading | width | limit | torch MC | engine | engine / MC | blocks |
|---|---|---|---|---|---|---|
| gain W_q | 64 | 378.6 (reduced) | 378 +- 2.2 | 472.5 | 1.250 +- 0.007 | >>> |
| gain W_q | 256 | 218.8 (reduced) | 219.8 +- 1.5 | 261.8 | 1.191 +- 0.008 | >>> |
| gain W_q | 1024 | 115.1 (reduced) | 115.2 +- 1.1 | - |  |  |
| step norm W_q | 64 | 64 (reduced) | 64 +- 0 | 64 | 1.000 +- 0.000 | === |
| step norm W_q | 256 | 64 (reduced) | 64 +- 0 | 64 | 1.000 +- 0.000 | === |
| step norm W_q | 1024 | 64 (reduced) | 64 +- 0 | - |  |  |
| gain W_k | 64 | 379.1 (reduced) | 377.5 +- 2.2 | 472.5 | 1.252 +- 0.007 | >>> |
| gain W_k | 256 | 218.9 (reduced) | 219.2 +- 1.5 | 261.8 | 1.194 +- 0.008 | >>> |
| gain W_k | 1024 | 115.2 (reduced) | 115 +- 1.1 | - |  |  |
| step norm W_k | 64 | 64 (reduced) | 64 +- 0 | 64 | 1.000 +- 0.000 | === |
| step norm W_k | 256 | 64 (reduced) | 64 +- 0 | 64 | 1.000 +- 0.000 | === |
| step norm W_k | 1024 | 64 (reduced) | 64 +- 0 | - |  |  |
| gain W_v | 64 | 978.3 (reduced) | 993.6 +- 3.7 | 1082 | 1.089 +- 0.004 | >>> |
| gain W_v | 256 | 921.7 (reduced) | 925.7 +- 4.5 | 1015 | 1.096 +- 0.005 | >>> |
| gain W_v | 1024 | 895.7 (reduced) | 904.8 +- 6.7 | - |  |  |
| step norm W_v | 64 | 64 (reduced) | 64 +- 0 | 64 | 1.000 +- 0.000 | === |
| step norm W_v | 256 | 64 (reduced) | 64 +- 0 | 64 | 1.000 +- 0.000 | === |
| step norm W_v | 1024 | 64 (reduced) | 64 +- 0 | - |  |  |
| gain W_o | 64 | 357.1 (reduced) | 360.4 +- 1.4 | 382.6 | 1.062 +- 0.004 | >>> |
| gain W_o | 256 | 336.4 (reduced) | 336.6 +- 1.7 | 358.8 | 1.066 +- 0.005 | >>> |
| gain W_o | 1024 | 326.3 (reduced) | 331.3 +- 2.6 | - |  |  |
| step norm W_o | 64 | 22.63 (reduced) | 22.63 +- 0 | 22.63 | 1.000 +- 0.000 | === |
| step norm W_o | 256 | 11.31 (reduced) | 11.31 +- 0 | 11.31 | 1.000 +- 0.000 | === |
| step norm W_o | 1024 | 5.657 (reduced) | 5.657 +- 0 | - |  |  |
| rms dy all | 64 | 140.3 (reduced) | 143 +- 0.38 | 130.1 | 0.910 +- 0.002 | <<< |
| rms dy all | 256 | 111.1 (reduced) | 111.7 +- 0.25 | 101.4 | 0.908 +- 0.002 | <<< |
| rms dy all | 1024 | 99.28 (reduced) | 99.73 +- 0.24 | - |  |  |
| rms dscores all | 64 | 93.62 (reduced) | 99.2 +- 0.2 | - |  |  |
| rms dscores all | 256 | 90.3 (reduced) | 91.69 +- 0.14 | - |  |  |
| rms dscores all | 1024 | 89.33 (reduced) | 89.7 +- 0.12 | - |  |  |
| rms dy W_q | 64 | 38.7 (reduced) | 40.19 +- 0.2 | 33.85 | 0.842 +- 0.004 | <<< |
| rms dy W_q | 256 | 20.32 (reduced) | 20.64 +- 0.1 | 17.85 | 0.865 +- 0.004 | <<< |
| rms dy W_q | 1024 | 10.36 (reduced) | 10.32 +- 0.069 | - |  |  |
| rms dscores W_q | 64 | 49.6 (reduced) | 52.65 +- 0.12 | - |  |  |
| rms dscores W_q | 256 | 45.87 (reduced) | 46.67 +- 0.076 | - |  |  |
| rms dscores W_q | 1024 | 44.84 (reduced) | 45.07 +- 0.062 | - |  |  |
| rms dy W_k | 64 | 39.41 (reduced) | 40.61 +- 0.2 | 35.86 | 0.883 +- 0.004 | <<< |
| rms dy W_k | 256 | 20.43 (reduced) | 20.69 +- 0.1 | 19.49 | 0.942 +- 0.005 | <<< |
| rms dy W_k | 1024 | 10.37 (reduced) | 10.32 +- 0.068 | - |  |  |
| rms dscores W_k | 64 | 49.55 (reduced) | 52.46 +- 0.12 | - |  |  |
| rms dscores W_k | 256 | 45.88 (reduced) | 46.56 +- 0.076 | - |  |  |
| rms dscores W_k | 1024 | 44.85 (reduced) | 45.01 +- 0.062 | - |  |  |
| rms dy W_v | 64 | 72.53 (reduced) | 73.62 +- 0.2 | 83.01 | 1.128 +- 0.003 | >>> |
| rms dy W_v | 256 | 67.83 (reduced) | 68.14 +- 0.15 | 78.79 | 1.156 +- 0.003 | >>> |
| rms dy W_v | 1024 | 66.75 (reduced) | 67.02 +- 0.15 | - |  |  |
| rms dy W_o | 64 | 27.07 (reduced) | 27.31 +- 0.081 | 25.69 | 0.941 +- 0.003 | <<< |
| rms dy W_o | 256 | 26.45 (reduced) | 26.48 +- 0.073 | 25.51 | 0.963 +- 0.003 | <<< |
| rms dy W_o | 1024 | 26.36 (reduced) | 26.56 +- 0.09 | - |  |  |
| rms dy W_o+W_v | 64 | 96.5 (reduced) | 97.74 +- 0.24 | 86.9 | 0.889 +- 0.002 | <<< |
| rms dy W_o+W_v | 256 | 92.4 (reduced) | 92.71 +- 0.2 | 82.82 | 0.893 +- 0.002 | <<< |
| rms dy W_o+W_v | 1024 | 91.48 (reduced) | 91.99 +- 0.21 | - |  |  |
| rms dy W_q+W_k | 64 | 76.86 (reduced) | 79.47 +- 0.38 | 66.36 | 0.835 +- 0.004 | <<< |
| rms dy W_q+W_k | 256 | 40.57 (reduced) | 41.14 +- 0.2 | 35.06 | 0.852 +- 0.004 | <<< |
| rms dy W_q+W_k | 1024 | 20.71 (reduced) | 20.61 +- 0.14 | - |  |  |
| rms dscores W_q+W_k | 64 | 93.62 (reduced) | 99.2 +- 0.2 | - |  |  |
| rms dscores W_q+W_k | 256 | 90.3 (reduced) | 91.69 +- 0.14 | - |  |  |
| rms dscores W_q+W_k | 1024 | 89.33 (reduced) | 89.7 +- 0.12 | - |  |  |

#### exponents causal / adam (MC slope 256 -> 1024)

rules: W_q: init -0.5, lr -1.0, eps -1.5; W_k: init -0.5, lr -1.0, eps -1.5; W_v: init -0.5, lr -1.0, eps -1.0; W_o: init -1.0, lr -1.0, eps 0.0; score factor {'scores': -1.0}

| quantity | MC slope | limit's slope, same widths | engine exponent |
|---|---|---|---|
| scores at init | -0.503 +- 0.003 | -0.501 +- 0.001 | -0.5 |
| y at init | -0.524 +- 0.007 | - | -0.5 |
| first-step dscores (all) | -0.016 +- 0.001 | -0.008 +- 0.000 | 0.0 |
| first-step dy (all) | -0.081 +- 0.002 | -0.081 +- 0.001 | 0.0 |
| gradient RMS W_q (engine: eps) | -1.473 +- 0.009 | -1.469 +- 0.004 | -1.5 |
| gradient RMS W_k (engine: eps) | -1.472 +- 0.009 | -1.469 +- 0.004 | -1.5 |
| gradient RMS W_v (engine: eps) | -1.014 +- 0.007 | -1.020 +- 0.005 | -1.0 |
| gradient RMS W_o (engine: eps) | -0.013 +- 0.007 | -0.020 +- 0.005 | 0.0 |
