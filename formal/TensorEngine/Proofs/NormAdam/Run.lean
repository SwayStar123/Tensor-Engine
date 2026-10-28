/- Exact parameter unrolling for `NormAdam.run`; moments are handled in `Moments.lean`. -/
import TensorEngine.Proofs.NormAdam.Defs

noncomputable section

namespace TensorEngine.Programs.NormAdam

open TensorEngine.Programs

variable (c : Cfg) {n : ℕ} (S₀ : Net n)

def updateU (S : Net n) (s : ℕ) (i : Fin n) (j : Fin 2) : ℝ :=
  Training.adamUpd c.β₁ c.β₂ (c.εAdam / n) (s + 1)
    (c.β₁ * S.mU i j + (1 - c.β₁) * gradU c S i j)
    (c.β₂ * S.wU i j + (1 - c.β₂) * (gradU c S i j * gradU c S i j))

def updateW (S : Net n) (s : ℕ) (i j : Fin n) : ℝ :=
  Training.adamUpd c.β₁ c.β₂ (c.εAdam / (n * Real.sqrt n)) (s + 1)
    (c.β₁ * S.mW i j + (1 - c.β₁) * gradW c S i j)
    (c.β₂ * S.wW i j + (1 - c.β₂) * (gradW c S i j * gradW c S i j))

def updateV (S : Net n) (s : ℕ) (i : Fin n) : ℝ :=
  Training.adamUpd c.β₁ c.β₂ (c.εAdam / n) (s + 1)
    (c.β₁ * S.mv i + (1 - c.β₁) * gradV c S i)
    (c.β₂ * S.wv i + (1 - c.β₂) * (gradV c S i * gradV c S i))

def updateG (S : Net n) (s : ℕ) (i : Fin n) : ℝ :=
  Training.adamUpd c.β₁ c.β₂ (c.εAdam / n) (s + 1)
    (c.β₁ * S.mg i + (1 - c.β₁) * gradG c S i)
    (c.β₂ * S.wg i + (1 - c.β₂) * (gradG c S i * gradG c S i))

@[simp] lemma step_U (S : Net n) (s : ℕ) (i : Fin n) (j : Fin 2) :
    (step c S s).U i j = S.U i j - c.η * updateU c S s i j := rfl

@[simp] lemma step_W (S : Net n) (s : ℕ) (i j : Fin n) :
    (step c S s).W i j = S.W i j - c.η / Real.sqrt n * updateW c S s i j := rfl

@[simp] lemma step_v (S : Net n) (s : ℕ) (i : Fin n) :
    (step c S s).v i = S.v i - c.η * updateV c S s i := rfl

@[simp] lemma step_g (S : Net n) (s : ℕ) (i : Fin n) :
    (step c S s).g i = S.g i - c.ηG * updateG c S s i := rfl

theorem run_parameters (t : ℕ) :
    (∀ i j, (run c S₀ t).U i j = S₀.U i j - c.η * ∑ s : Fin t, updateU c (run c S₀ s) s i j) ∧
    (∀ i j, (run c S₀ t).W i j = S₀.W i j - c.η / Real.sqrt n * ∑ s : Fin t, updateW c (run c S₀ s) s i j) ∧
    (∀ i, (run c S₀ t).v i = S₀.v i - c.η * ∑ s : Fin t, updateV c (run c S₀ s) s i) ∧
    (∀ i, (run c S₀ t).g i = S₀.g i - c.ηG * ∑ s : Fin t, updateG c (run c S₀ s) s i) := by
  induction t with
  | zero => simp [run]
  | succ t ih =>
      rcases ih with ⟨hU, hW, hv, hg⟩
      refine ⟨fun i j => ?_, fun i j => ?_, fun i => ?_, fun i => ?_⟩
      · rw [run, step_U, hU, Fin.sum_univ_castSucc]
        simp only [Fin.val_castSucc, Fin.val_last]
        ring
      · rw [run, step_W, hW, Fin.sum_univ_castSucc]
        simp only [Fin.val_castSucc, Fin.val_last]
        ring
      · rw [run, step_v, hv, Fin.sum_univ_castSucc]
        simp only [Fin.val_castSucc, Fin.val_last]
        ring
      · rw [run, step_g, hg, Fin.sum_univ_castSucc]
        simp only [Fin.val_castSucc, Fin.val_last]
        ring

end TensorEngine.Programs.NormAdam
