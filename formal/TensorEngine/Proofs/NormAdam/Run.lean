/- Exact unrolling of every trainable parameter in the executed normalised Adam run.

   Together with `run_moments`, this records the complete finite-width state.  It is the
   parameter-side invariant needed by the outer-event program: the remaining work is to identify
   these sums with row functions of that program. -/
import TensorEngine.Proofs.NormAdam.Moments

noncomputable section

namespace TensorEngine.Programs.NormAdam

open TensorEngine.Programs

variable (c : Cfg) {n : ℕ} (S₀ : Net n)

/-- The update applied to one `U` entry at zero-based step `s`. -/
def updateU (S : Net n) (s : ℕ) (i : Fin n) (j : Fin 2) : ℝ :=
  Training.adamUpd c.β₁ c.β₂ (c.εAdam / n) (s + 1)
    (c.β₁ * S.mU i j + (1 - c.β₁) * gradU c S i j)
    (c.β₂ * S.wU i j + (1 - c.β₂) * (gradU c S i j * gradU c S i j))

/-- The update applied to one `W` entry at zero-based step `s`. -/
def updateW (S : Net n) (s : ℕ) (i j : Fin n) : ℝ :=
  Training.adamUpd c.β₁ c.β₂ (c.εAdam / (n * Real.sqrt n)) (s + 1)
    (c.β₁ * S.mW i j + (1 - c.β₁) * gradW c S i j)
    (c.β₂ * S.wW i j + (1 - c.β₂) * (gradW c S i j * gradW c S i j))

/-- The update applied to one `v` entry at zero-based step `s`. -/
def updateV (S : Net n) (s : ℕ) (i : Fin n) : ℝ :=
  Training.adamUpd c.β₁ c.β₂ (c.εAdam / n) (s + 1)
    (c.β₁ * S.mv i + (1 - c.β₁) * gradV c S i)
    (c.β₂ * S.wv i + (1 - c.β₂) * (gradV c S i * gradV c S i))

@[simp] lemma step_U (S : Net n) (s : ℕ) (i : Fin n) (j : Fin 2) :
    (step c S s).U i j = S.U i j - c.η * updateU c S s i j := rfl

@[simp] lemma step_W (S : Net n) (s : ℕ) (i j : Fin n) :
    (step c S s).W i j = S.W i j - c.η / Real.sqrt n * updateW c S s i j := rfl

@[simp] lemma step_v (S : Net n) (s : ℕ) (i : Fin n) :
    (step c S s).v i = S.v i - c.η * updateV c S s i := rfl

/-- All three parameter arrays are their initial values minus the sum of the exact shipped
    Adam updates. No assumption on the initial accumulators is needed. -/
theorem run_parameters (t : ℕ) :
    (∀ i j, (run c S₀ t).U i j = S₀.U i j - c.η * ∑ s : Fin t, updateU c (run c S₀ s) s i j) ∧
    (∀ i j, (run c S₀ t).W i j = S₀.W i j - c.η / Real.sqrt n * ∑ s : Fin t, updateW c (run c S₀ s) s i j) ∧
    (∀ i, (run c S₀ t).v i = S₀.v i - c.η * ∑ s : Fin t, updateV c (run c S₀ s) s i) := by
  induction t with
  | zero => simp [run]
  | succ t ih =>
      rcases ih with ⟨hU, hW, hv⟩
      refine ⟨fun i j => ?_, fun i j => ?_, fun i => ?_⟩
      · rw [run, step_U, hU, Fin.sum_univ_castSucc]
        simp only [Fin.val_castSucc, Fin.val_last]
        ring
      · rw [run, step_W, hW, Fin.sum_univ_castSucc]
        simp only [Fin.val_castSucc, Fin.val_last]
        ring
      · rw [run, step_v, hv, Fin.sum_univ_castSucc]
        simp only [Fin.val_castSucc, Fin.val_last]
        ring

end TensorEngine.Programs.NormAdam
