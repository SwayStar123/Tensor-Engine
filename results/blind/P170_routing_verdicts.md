# P170-routing: Stage-2 referee verdicts

Inputs read: the question (`results/pro_prompts/P170_blind_routing.md`), the canonical cells
(`results/blind/P170_routing_cells.md`) and `C:/blind/p170-models/prim_routing.py` (checked byte-identical to the
question's source). Probes: `C:/blind/p170-referee-routing/probe_moe.py`, `init_wide.py`, `probe_adam.py` (CPU, torch
2.13, 4 threads, one process at a time, full vocabulary 256, the agreed init: `out` and `router` std = default ×
(n/256)^-1/2). Data in every probe: one fixed random batch of 8 × 17 tokens per seed (inputs = first 16, targets =
shifted), the same batch on every step, so training runs are memorisation of a fixed batch. Slopes are least-squares
fits of log RMS against log n per seed, reported as mean ± sample sd over seeds.

## Shared derivation (ProbeMoE at init, agreed init)

x = tok(idx) has Θ(1) entries; router scores r = W_r x have RMS n^-1/2 (std n^-1 × √n), so p = 1/4 + O(n^-1/2);
values v_e and y are Θ(1); logits are O(n^-1/2), so δ = ∂ℓ/∂logits ≈ (uniform − onehot)/(B·T) is Θ(1) (up to the
fixed 1/128). g = ∂ℓ/∂y = W_outᵀ δ has entries Θ(n^-1) (std n^-1, 256 fixed terms).

The kept renormalised weights are a softmax over the two kept scores, q_e = e^{r_e} / Σ_kept e^{r_j}. Hence, for a kept e,
∂ℓ/∂p_e = gᵀ(v_e − y)/P and ∂ℓ/∂r_e = q_e gᵀ(v_e − y) (exact: Σ_kept p_e (v_e − y) = 0, so the softmax Jacobian's mean
term vanishes); both are zero for the two unkept experts. gᵀ(v_e − y) = δᵀ W_out (v_e − y) with v_e − y = q_f (v_e − v_f):
at init W_out is independent of the expert outputs and of the (vanishing-logit) δ, so this is a centred sum of n terms of
size n^-1 · Θ(1), i.e. Θ(n^-1/2). The coherent correction (δ's O(n^-1/2) logit-dependent part against W_out(v_e − y))
is O(n^-1). Once the readout has learned (ΔW_out ∝ Σ_s δ_s y_sᵀ, entries n^-1 coherent with y), gᵀ(v_e − y) picks up
Σ_s c_s y_s·(v_e − v_f)/n = Θ(1) kernel differences between the kept experts (same-expert kernel ≠ cross-expert kernel ≈
0), provided the selection pattern differs across positions (no exact expert symmetry or data cancellation). So the
router-score and probability gradients are Θ(n^-1/2) at init and Θ(1) in training.

## DIFF 3 / 2: init gradient of [t1]

**Raw cells:** `ProbeMoE` Table T [t1] `probs`, init grad RMS (R1 n^-1/2, R2 1, R3 n^-1/2); [t1] sub-expression
`self.router(x)`, init grad RMS (R1 n^-1/2, R2 1, R3 n/c).

**Verdict DIFF 2 (`probs`): R1=R3.** **DIFF 3 (`self.router(x)`): R1** (R3 n/c; its prose value n^-1/2 agrees with R1).
Confidence: **high**.

Derivation above: Θ(n^-1/2) at init, from an incoherent n-term sum against the independent init readout. R2's 1 is the
training-time scale (after the readout learns), not the init scale the cell asks for; R2's own assumption that the
output gradient is independent of the multiplied vector at init gives n^-1/2, not 1.

Experiment (`init_wide.py`, init only, no step; n = 128 … 4096, 16 seeds): slope of the RMS of ∂ℓ/∂probs −0.439 ± 0.025,
of ∂ℓ/∂(router scores) −0.478 ± 0.025, of ∂ℓ/∂router.weight −0.483 ± 0.031; seed-pooled local slopes between consecutive
widths scatter in [−0.37, −0.54] with no trend toward 0. Control ∂ℓ/∂y: −1.000 ± 0.001 (the agreed n^-1). An earlier
run (`probe_moe.py init`, n = 64 … 2048, 8 seeds) gave −0.424 ± 0.023 / −0.450 ± 0.021 / −0.461 ± 0.037. Consistent with
−1/2, excludes 0.

## DIFF 1: Table 2 (SGD), `ProbeMoE` `router.weight`, η and λ

**Raw cells:** η (R1 n^-1/2 on step 1, then n^-1; R2 n^-1; R3 as R1); λ (R1 n^1/2 on step 1, then n; R2 n; R3 as R1).

**Verdict: R1=R3**, with R2's n^-1 correct as the restriction to one time-independent exponent (and R1/R3 name the same
value for that case). Confidence: **high** on the mathematics, **medium** on the ranking (it rests on reading "maximal in
every layer" as per step, including step 1).

Derivation: under SGD the router's own score change is ΔW_r x' = −η Σ_s (∂ℓ/∂r_s)(x_s·x'), with x_s·x' = Θ(n) for a
repeated token (Θ(√n) otherwise). With ∂ℓ/∂r = Θ(n^-1/2) on step 1 and Θ(1) from the readout's first update on, a Θ(1)
score change needs η ∝ n^-1/2 on step 1 and η ∝ n^-1 afterwards. No single monomial does both: constant n^-1/2 blows the
router scores up as n^1/2 once training starts (top-2 saturates); constant n^-1 is stable and maximal from step 2 on but
its step-1 router update vanishes as n^-1/2, so the n → ∞ limit loses the router's step-1 contribution. The switch is
safe with heavy-ball momentum: after the drop, the carried G_1 enters at η ∝ n^-1, i.e. O(n^-1/2). So R1/R3's
schedule is correct and strictly more complete; R2's n^-1 is right if one time-independent exponent is required, but its
justification (the largest gradient over training sets a linear step) does not address the degenerate first step. The λ
cells follow from η (both keep ηλ fixed per step) and get the same verdict. Assumptions: the readout learns on step 1 (it
does under the agreed `out` η n^-1); the learned readout distinguishes the kept experts (no exact expert symmetry or data
cancellation).

Experiment (`probe_moe.py sgd`, Table-2 rules: heavy-ball 0.9, no decay, base lr 1.0 at n = 256 for every tensor scaled
by the agreed exponents, n = 64 … 1024, 5 seeds, 6 steps; "router dscore" = RMS of ΔW_r·x on the batch, the router's own
score change):

| router η rule | step 1 | step 2 | step 3 | step 4 | step 5 | step 6 |
|---|---|---|---|---|---|---|
| constant n^-1 | −0.62 ± 0.07 | −0.32 ± 0.05 | −0.08 ± 0.03 | +0.06 ± 0.04 | +0.06 ± 0.04 | +0.05 ± 0.03 |
| constant n^-1/2 | −0.12 ± 0.07 | +0.17 ± 0.05 | +0.33 ± 0.03 | +0.36 ± 0.03 | +0.35 ± 0.03 | +0.33 ± 0.04 |
| n^-1/2 on step 1, then n^-1 | −0.12 ± 0.07 | −0.33 ± 0.05 | −0.16 ± 0.02 | −0.01 ± 0.04 | +0.01 ± 0.03 | +0.01 ± 0.02 |

Router-score gradient RMS slope: −0.46 ± 0.04 at step 1, −0.20 ± 0.04 at step 2 (transitional), +0.03 ± 0.04 at step 3
under constant n^-1 (≈ 0 from step 3 on in every run). This matches the derivation: constant n^-1 is degenerate only on
step 1; constant n^-1/2 grows like n^{+1/3…+1/2} once the gradient is Θ(1); the schedule is Θ(1) on step 1 and from
step 4 on. Its step-2 slope (−0.33) is the transitional gradient (−0.17 at step 2) multiplied by n^-1, so step 2 is
not yet Θ(1) on this horizon; no extra rule fixes that without a further step-dependent factor. Caveat: one fixed batch
(memorisation), random tokens, n ≤ 1024.

## AGREE cells: check for a shared error

I re-derived every AGREE cell (both networks, Tables 1, 2, T) and found **no shared error**. Highlights:

- `router.weight` / `out.weight` init n^-1 (both optimizers) is needed, not merely allowed: with the default n^-1/2 the
  router path's contribution to ∂ℓ/∂x is the same order as the expert path's, so the embedding update gains a Θ(1)
  component along W_r0ᵀ, and W_r0 Δx ~ n^1/2 blows up (the readout argument of μP).
- SGD `tok` η n, `w_up`/`w_down`/`a`/`b` η 1, `out` η n^-1; Adam ε `tok`, `w_up`, `w_down`, `a`, `b` n^-1, `out` 1: all
  match the gradient-entry scales (x-, h-, s-gradients n^-1; output gradient Θ(1)).
- Adam `router.weight` ε n^-1/2 (shared): its gradient entries are n^-1/2 at init and Θ(1) in training, the AdamW
  analogue of DIFF 1. ε n^-1/2 tracks the init scale and becomes negligible later, which is harmless; ε Θ(1) would
  suppress the step-1 router update by n^-1/2. So it is correct as the largest admissible exponent (any ε ≤ n^-1/2
  works), not a single "tracking" value. All three say so in their qualifications. Not an error.
- Experiment (`probe_adam.py`, the agreed Table-1 rules, base lr 1e-2, base ε at n = 256 set equal to each tensor's init
  gradient-entry RMS so ε is active, n = 64 … 1024, 5 seeds, 4 steps), per-step change RMS slopes. ProbeMoE: router
  scores −0.15 ± 0.04 (step 1), +0.01 ± 0.03 (step 4); probs −0.15 / +0.08; hidden −0.10 / −0.07; values −0.10 / −0.09;
  y −0.03 / −0.02. ProbeGroupSoftmax: h −0.14 / −0.13; s −0.09 / −0.06. Medians flatten with n (e.g. ProbeMoE hidden
  0.130, 0.115, 0.106, 0.101, 0.098; GroupSoftmax h 0.182 … 0.120, local slopes −0.28 → −0.07). That is consistent with the
  agreed Θ(1) (Table T (c)) plus O(n^-1/2) finite-width corrections; none is near the −1/2 a wrong exponent would give.

## Summary

| DIFF # | cells | winner(s) | confidence |
|---|---|---|---|
| 1 | SGD `ProbeMoE` `router.weight` η, λ | R1=R3 (R2's n^-1 = the correct time-independent restriction; misses the degenerate step 1) | high (maths), medium (ranking) |
| 2 | Table T `ProbeMoE` [t1] `probs` init grad RMS | R1=R3 (n^-1/2) | high |
| 3 | Table T `ProbeMoE` [t1] `self.router(x)` init grad RMS | R1 (n^-1/2; R3 n/c, prose agrees) | high |
| AGREE | all other cells | no shared error found; router Adam ε n^-1/2 is an upper bound, not a unique value | medium-high |
