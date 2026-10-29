/- Expanded batches, tanh with the logistic loss: a signed expanded batch (repeated, antipodal and zero inputs, signed
   labels consistent on each class) trains exactly like the distinct batch with labels κ_u and weights B' m_u / B
   (`dedup_tanh_weighted`). -/
import Mathlib.Probability.Moments.Basic
import TensorEngine.Proofs.AdamBatch.Dedup
import TensorEngine.Proofs.AdamBatch.TanhBatch
import TensorEngine.Proofs.Programs.Signs

set_option linter.deprecated false
set_option linter.unusedSectionVars false

open Finset MeasureTheory ProbabilityTheory Filter Topology

noncomputable section

namespace TensorEngine.Programs.AdamBatch

open InProb
open GenX (ylogistic)

variable {d : ℕ}

/-- Tanh with a logistic derivative whose contribution is multiplied by the
    sample's normalized multiplicity. -/
def weightedTanhCfg (B : ℕ) (hB : 0 < B) (ys : ℕ → ℝ) (xs : ℕ → Fin d → ℝ)
    (weight : ℕ → ℝ) (η β₁ β₂ ε : ℝ) : Cfg d where
  B := B
  Bpos := hB
  xs := xs
  act := Real.tanh
  dact := fun x => 1 - Real.tanh x ^ 2
  dl := fun b f => weight b * ylogistic (ys b) f
  η := η
  β₁ := β₁
  β₂ := β₂
  ε := ε

/-- The signed expanded batch: sample b has the input s_b x_(σ b) and the label y_b. -/
abbrev expCfg {B : ℕ} (hB : 0 < B) (σ : ℕ → ℕ) (s ys : ℕ → ℝ) (xs : ℕ → Fin d → ℝ) (η β₁ β₂ ε : ℝ) : Cfg d :=
  tanhCfg B hB ys (fun b j => s b * xs (σ b) j) η β₁ β₂ ε

/-- **A signed expanded tanh / logistic batch deduplicates to the distinct batch with labels κ_u and normalised
    multiplicity weights B' m_u / B** (s_b ∈ {1, −1, 0}; signed labels s_b y_b = κ_(σ b) when s_b ≠ 0; m_u the number of
    samples of class u with s_b ≠ 0): the exact finite-width identity behind weighted Adam; no Gram or limit
    hypothesis. -/
theorem dedup_tanh_weighted {B B' : ℕ} (hB : 0 < B) (hB' : 0 < B') (σ mult : ℕ → ℕ) (s ys κ : ℕ → ℝ)
    (xs : ℕ → Fin d → ℝ) (η β₁ β₂ ε : ℝ) (hmap : ∀ b < B, σ b < B') (hsgn : ∀ b < B, s b = 1 ∨ s b = -1 ∨ s b = 0)
    (hκ : ∀ b < B, s b ≠ 0 → s b * ys b = κ (σ b))
    (hfiber : ∀ u < B', ((range B).filter fun b => σ b = u ∧ s b ≠ 0).card = mult u) :
    Dedup (expCfg hB σ s ys xs η β₁ β₂ ε) (weightedTanhCfg B' hB' κ xs (fun u => (B' : ℝ) * mult u / B) η β₁ β₂ ε)
      σ s where
  act := rfl
  dact := rfl
  η := rfl
  β₁ := rfl
  β₂ := rfl
  ε := rfl
  agg := agg_fibers s (fun b => ylogistic (ys b)) (fun u => ylogistic (κ u)) hmap
    (fun b hb h0 f => by rw [GenX.ylogistic_smul, hκ b hb h0]) hfiber
  act_s := fun b hb z => GenX.tanh_sign (hsgn b hb) z
  dact_s := fun b hb h0 z => GenX.dtanh_sign (hsgn b hb) h0 z
  xs := fun _ _ => rfl

/-- Every step of weighted Adam on the distinct samples is exactly every step on the signed expanded batch, at every
    width and from every initial state. -/
theorem tanh_weighted_run_eq {B B' : ℕ} (hB : 0 < B) (hB' : 0 < B') (σ mult : ℕ → ℕ) (s ys κ : ℕ → ℝ)
    (xs : ℕ → Fin d → ℝ) (η β₁ β₂ ε : ℝ) (hmap : ∀ b < B, σ b < B') (hsgn : ∀ b < B, s b = 1 ∨ s b = -1 ∨ s b = 0)
    (hκ : ∀ b < B, s b ≠ 0 → s b * ys b = κ (σ b))
    (hfiber : ∀ u < B', ((range B).filter fun b => σ b = u ∧ s b ≠ 0).card = mult u) {n : ℕ} (S : Net n d) (t : ℕ) :
    run (weightedTanhCfg B' hB' κ xs (fun u => (B' : ℝ) * mult u / B) η β₁ β₂ ε) S t =
      run (expCfg hB σ s ys xs η β₁ β₂ ε) S t :=
  (dedup_tanh_weighted hB hB' σ mult s ys κ xs η β₁ β₂ ε hmap hsgn hκ hfiber).run_eq S t

end TensorEngine.Programs.AdamBatch
