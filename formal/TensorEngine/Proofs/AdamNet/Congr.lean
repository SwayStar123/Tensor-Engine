/- Two networks with the same Adam data and the same outer gradients take the same Adam steps and runs. -/
import TensorEngine.Proofs.AdamNet.Defs

noncomputable section

namespace TensorEngine.Programs.AdamNet

variable {T₁ T₂ Mat Vec : Type} [Fintype T₁] [Fintype T₂] {N₁ : Net T₁ Mat Vec} {N₂ : Net T₂ Mat Vec}

/-- The Adam data of two networks agree. -/
structure Net.SameAdam (N₁ : Net T₁ Mat Vec) (N₂ : Net T₂ Mat Vec) : Prop where
  β₁ : N₁.β₁ = N₂.β₁
  β₂ : N₁.β₂ = N₂.β₂
  mlr : N₁.mlr = N₂.mlr
  meps : N₁.meps = N₂.meps
  vlr : N₁.vlr = N₂.vlr
  veps : N₁.veps = N₂.veps
  vinit : N₁.vinit = N₂.vinit

variable {n : ℕ}

lemma Net.step_congr (h : N₁.SameAdam N₂)
    (hm : ∀ (W : Mat → Fin n → Fin n → ℝ) w k i j, N₁.mOuterW W w k i j = N₂.mOuterW W w k i j)
    (hv : ∀ (W : Mat → Fin n → Fin n → ℝ) w v i, N₁.vOuterW W w v i = N₂.vOuterW W w v i) (s : ℕ)
    (S : State Mat Vec n) : N₁.step s S = N₂.step s S := by
  simp only [Net.step, Net.acfg, h.β₁, h.β₂, h.meps, h.mlr, h.veps, h.vlr, hm, hv]

lemma Net.run_congr (h : N₁.SameAdam N₂)
    (hm : ∀ (W : Mat → Fin n → Fin n → ℝ) w k i j, N₁.mOuterW W w k i j = N₂.mOuterW W w k i j)
    (hv : ∀ (W : Mat → Fin n → Fin n → ℝ) w v i, N₁.vOuterW W w v i = N₂.vOuterW W w v i)
    (W₀ : Mat → Fin n → Fin n → ℝ) (g : Vec → Fin n → ℝ) (t : ℕ) : N₁.run W₀ g t = N₂.run W₀ g t := by
  induction t with
  | zero => simp only [Net.run, Net.init, Net.initVec, h.vinit]
  | succ t ih => simp only [Net.run, ih, Net.step_congr h hm hv]

end TensorEngine.Programs.AdamNet
