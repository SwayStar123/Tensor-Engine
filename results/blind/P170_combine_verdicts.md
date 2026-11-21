# P170-combine: Stage-2 referee verdicts

Inputs read: the question (`results/pro_prompts/P170_blind_combine.md`), the canonical cells
(`results/blind/P170_combine_cells.md`) and `C:/blind/p170-models/prim_combine.py`. Probes are CPU only
(torch 2.13, 4 threads), scripts and logs in `C:/blind/p170-referee-combine/`. Every probe uses the full vocabulary of 256,
batch 8 x 16, a learnable bigram stream (next = fixed random permutation of the current token w.p. 0.8, else uniform), the
agreed Table 1 rules (out and g init uniform ±16/n, hidden and readout lr ∝ 256/n, tok lr fixed, ε ∝ the agreed exponents,
λ = 0), and fits log RMS against log n per seed; reported as mean ± sample std over seeds.

## D1: `ProbeMix` Table T `[t2]` `weights = torch.sigmoid(self.g(x))`, init loss-gradient RMS

**Verdict: R1=R2 (n^-1/2). R3's `1` is wrong for init: it is the value from the first training step on.** Confidence: high.

Derivation. At one position, ∂ℓ/∂w_k = ⟨∂ℓ/∂m, v_k⟩ with ∂ℓ/∂m = W_bᵀ W_outᵀ δ, δ = softmax(z) − onehot. With
σ_out ∝ n^-1 the logits are z = O(n^-1/2), so δ = (uniform − onehot) + O(n^-1/2), independent of the network to leading order.
∂ℓ/∂m has entries n^-1 (W_outᵀδ: n^-1; W_bᵀ keeps it, n^1/2 · n^-1/2 · n^-1 = n^-1), and v_k (entries O(1)) is independent of W_b and
W_out at init. ⟨∂ℓ/∂m, v_k⟩ = δᵀ W_out (W_b v_k) is a centred sum of n independent terms of size n^-1: CLT size n^-1/2, not
the LLN size 1. The only correlated piece is the δ correction ∝ z, which contains w_k W_out W_b v_k and contributes
|W_out W_b v_k|² / V = O(n^-1), subleading. Order one requires W_out to have moved along W_b m (ΔW_out ∝ δ yᵀ with
y·W_b v_k = Θ(n)), which happens at the first readout update, i.e. in training, not at init. R3's reading (output gradient
held fixed and fully aligned with v_k) is the training-time statement applied to the init cell.

Experiment (`mix_gate_grad.py`, log `run1.log`): n ∈ {64, ..., 2048}, seeds 0-4, entry RMS of `weights.grad`.
- init (step 0): slope **−0.506 ± 0.009** (per seed −0.51, −0.50, −0.50, −0.51, −0.52).
- after 1 AdamW step: −0.085 ± 0.042; after 5: +0.011 ± 0.013; after 30: +0.011 ± 0.025 (order one).
- control ∂ℓ/∂m: −0.999 ± 0.002 at init, −0.99 throughout (the n^-1 every answer gives).
So the measurement fires at a different time than init (the detector can tell n^-1/2 from 1): n^-1/2 at init, 1 from
step 1 on. Confirms R1=R2 and confirms the training-time value R3 had in mind.

## AGREE cells: shared-error check

No shared error found. Spot checks (`agree_check.py`, log `run2.log`; n ∈ {64, ..., 1024}, seeds 0-2):
- Parameter gradient entry RMS (sets ε): tok, hidden matrices (a, b, c, v) −0.98 to −1.06 at init and at step 5 (ε n^-1);
  out −0.00 to −0.04 at init, −0.08 to −0.15 at step 5 (ε 1; the drift is finite-n loss-curve differences). Agrees.
- Tagged tensors: every init RMS slope ≈ 0 (Mix `weights`, `m`: −0.035, finite-n sigmoid saturation at n = 64 with g ±16/n,
  converging to 1/2); every init grad RMS ≈ −1.00 (Concat u, v, j; Dropout h, d; Detach h, s (cotangent, C1), y; Mix
  values −1.03, m −1.00). Agrees.
- Derivations of the remaining agreed rows check out: out σ n^-1 and g σ n^-1 (a fan-in-n, fixed-fan-out layer is
  readout-like; with σ n^-1/2 the trained gate gradient O(1) would send n^-1/2 cotangents into x, and hidden updates
  aligned with W_g,0 would give W_g,0 Δx ~ n^1/2); Adam η: tok 1, matrices and readouts n^-1; SGD η: tok n, hidden 1,
  readout-like n^-1; λ = −(η exponent) keeps ηλ, the per-step relative shrink, fixed (needed: the init component carries
  an O(1) part of each output); no β scaling (steps, batch fixed).

Remarks on the qualified agreements (not errors; for the record):
- ‡ `g.weight` Adam ε n^-1/2: measured `g.weight.grad` slope −0.452 ± 0.012 at init (−0.46 in the second probe), then
  −0.01 ± 0.06 after 1 step and +0.07 ± 0.03 at steps 5 and 30. The gate gradient therefore changes scale at the first
  step, so no monomial ε tracks it throughout: n^-1/2 never suppresses an update but falls below √v̂ by n^-1/2 from step 1
  on (the "ε small enough" limit); exponent 0 would shrink only the first gate update(s) by n^-1/2. All three say this.
  The probe shows the switch happens after one step here; R1/R2's "the switch step depends on the data" is an
  over-cautious statement, not a wrong one.
- ‡ SGD `g.weight` η n^-1: the same one-step switch means the fixed n^-1 loses only the first gate update (n^-1/2 instead of
  O(1)); later steps are maximal. Agreed and correctly qualified by R1/R2. R3's assumption that from step 2 on the gate is
  at its trained scale matches the measurement.

## Summary

| DIFF # | cells | winner(s) | confidence |
|---|---|---|---|
| D1 | `ProbeMix` T `[t2]` sigmoid weights, init grad RMS | R1=R2 (n^-1/2) | high |
| (AGREE) | all 298 others | no shared error found | high |
