# Blind check: MoE, convolutions, pooling, linear recurrence (master bbf02df)

Engine code untouched; verified core built (`tools/build_core.py`); the Mathlib `lean_cache` build was not run (no
probe needs it). Every Monte Carlo uses its own plain-torch forward, checked equal to the shipped `GraphModel`
(gap <= 1e-9). Constants: stored-parameter gradient of the mean cross entropy on uniform random targets,
SGD gain = lr E||G||_F^2, Adam gain = lr E||G||_1. Three hashed seed blocks per claim unless marked.

## 1. Mismatch: Adam first-step constants of `shortconv` (the only op of the family the engine returns constants for)

Main config (in 16, out 8, 3 taps, B 4, T 8), 3 blocks x 2000 seeds, n = 1024 (n = 256 the same to 1%):

| param | closed (1-channel limit law) | MC ± SE | engine | engine/MC, blocks 1-3 |
|---|---|---|---|---|
| W_in E‖G‖₁ | 6.882 | 6.896 ± 0.007 | 7.774 | 1.127, 1.126, 1.130 |
| conv E‖G‖₁ | 1.382 | 1.386 ± 0.002 | 1.554 | 1.121, 1.119, 1.124 |
| head E‖G‖₁ | 225.8 | 226.8 ± 0.5 | 242.8 | 1.070, 1.068, 1.072 |
| W_in / conv / head E‖G‖_F² | 0.005981 / 0.001122 / 12.25 | 0.006006 / 0.001129 / 12.36 | 0.005992 / 0.001123 / 12.34 | 0.995-1.001 (SGD agrees) |

Controls, Adam engine/MC at n = 1024: one tap (3 blocks) W_in 1.291, 1.293, 1.288, head 1.263, 1.259, 1.256, conv
1.036, 1.032, 1.025; 512 uses (B 16, T 32; 1 block) W_in 1.119, conv 1.048, head 1.098 (it does not shrink with uses);
16 taps, 32 classes (1 block) W_in 1.029, conv 1.163, head 0.975.

Root cause, `tensor_engine/step_constants.py:1213-1214` (`expected_l1`, K >= 2 uses):

1. `root = gamma_root_var(law.effective_uses, d.kurt * x.kurt / 3 - 1)` reads all excess kurtosis of the signal and
   the input as i.i.d. per-use energy, which averages out as 1/K. `shortconv.first_step`
   (`primitives/shortconv.py:196-204`) puts the channel's tap norm there (kurt 3 (1 + 2/taps)), but that scale is
   shared by every use of the entry, as are a head column's spread over the classes and an input's direction norm.
   Correct law: E|G_ij| = sqrt(2/pi) E[S_ij] E sqrt(sum_u w_u), S the scale shared across the uses (factor
   E S / sqrt(E S^2) = chi_mean(dof) / sqrt(dof) at any K), only the per-use independent energies w_u in the root.
   One tap predicts head 1/sqrt(2/pi) = 1.253 and conv 1/0.965 = 1.036 (chi_7, the 8 classes): measured 1.26, 1.03.
2. The same line multiplies by `law.cols` and one root at `law.uses` = B T (`shortconv.py:207-209`), dropping the
   per-tap columns B (T - j) the law carries (`columns`, used in every other branch): a factor
   3 sqrt(32) / (sqrt(32) + sqrt(28) + sqrt(24)) = 1.071 on the taps (x 1.036 = 1.11, measured 1.12).

SGD: engine/MC -> 1 (0.91-0.96 at n = 64, 0.99 at 256, 0.995-1.001 at 1024): correct in the limit, residual O(1/n).

## 2. First-step constants the engine refuses (no engine number; closed form vs MC, 3 blocks)

Refusals: conv `primitives/linear.py:438`, 2D inputs "an input with several position axes", `grouped.py:60`,
`route.py:182`, `delta_rule.py:287`, `spatial_pool.py:176/259`, `position_reduce.py`, `norm` with gated rows. The
general laws below are what a rule would have to return (formulas in the scripts' docstrings).

E‖G‖_F² closed/MC at the largest width (smaller widths approach it as 1/n):

| case | params | closed/MC |
|---|---|---|
| conv1d (n 1024; kernel recursion over shifts) | c1, c2, head | 0.986 ± 0.010, 1.004 ± 0.022, 1.010 ± 0.027 |
| conv2d (n 512) | c1, c2, head | 1.001 ± 0.008, 1.025 ± 0.026, 1.020 ± 0.029 |
| conv2d + avg pool (n 512; pool matrix in the recursion) | c1, c2, head | 1.000 ± 0.007, 1.024 ± 0.025, 1.018 ± 0.028 |
| conv2d + max pool | MC only (c1 1.765e-4, c2 0.129, head 1.185 at n 512) | - |
| MoE soft, 4 experts (n 1024) | W_in, up, down, gate, head | 0.997, 0.999, 0.987, 0.976 ± 0.018, 0.988 (± 0.005-0.011) |
| MoE top-2 of 4 (n 1024) | W_in, up, down, gate, head | 0.993, 0.995, 0.986, 0.984 ± 0.020, 0.987 |
| linear recurrence (n 1024) | W_q, W_k, W_v, head | 0.981, 0.980, 0.965, 0.965 (± 0.016) |
| erasing delta rule | MC only | - |

MoE law: every expert-side parameter carries kappa = E sum_e w_e^2 (1/E soft at small logits, the selected weights
top-k), the gate q = E sum_e a_e^2 |v_e - r|^2 / |v|^2 and is quadratic in |x|^2; the recurrence's four parameters
share T3 = sum_{b,t} |h_t|^2 sum_{s,s'<=t} <h_s, h_s'>^2.

## 3. Exponents (MC log-log slopes over 4 sizes, 24 seeds, 1 block: no claim beyond the items marked)

- Conv 1D / 2D, avg and max pooling, width = channels: every forward, gradient, eps and update exponent agrees.
- Top-k MoE, experts axis (B 512, E 4..32): the gradient at W_in's output is flat, -0.026 ± 0.005, where the engine
  reads `min(experts^(1/2) n^-1, n^(-1/2))` and W_in's SGD lr `max(experts^(-1/2) n, n^(1/2))` (the AutoP finding,
  confirmed independently; an earlier pilot at the E^(1/2) branch gave +0.009 ± 0.014 against +0.25). Expert-side
  gradients -0.51 vs -1/2. Gate: stored gradient -1.04 ± 0.03 against eps `experts^(-1/2)`; -1/2 is the sparsity
  (k/E selected), the rest is sigmoid' at the selected scores (top order statistics of E logits), sub-polynomial in E.
- Soft MoE: init-scale readings agree within pre-asymptotic drift (softmax of RMS-1 logits at d 64).
- Recurrences (width): forward and stored-gradient (eps) exponents agree. `Derivation.grad` / `.delta` at q, k, v,
  W_in and the logits sit 1/2 above the first step (the scores q . k are CLT at init): the engine reads them at the
  training scale, as it states (`scan gradient independence`, `attainment step undetermined`), so the first update
  under its lr is n^(-1/2) below Theta(1). Not a bug; the first step is not maximal there.

## Scripts

`run_exponents.py CASE`, `run_shortconv.py --config {main,uses,one_tap,many}`, `run_conv_constants.py`,
`run_gated_constants.py`; `--block` picks the seed block, `--out` a JSON outside the tree.
