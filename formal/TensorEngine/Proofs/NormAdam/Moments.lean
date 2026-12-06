/- Adam's stored moments in the executed normalised network are exactly the EMAs of its
   entrywise gradient history.  This is the state invariant needed before coupling the history
   through W to the outer-event GenX program. -/
import TensorEngine.Proofs.NormAdam.Defs
import TensorEngine.Proofs.Programs.Adam.History

noncomputable section

namespace TensorEngine.Programs.NormAdam

open TensorEngine.Programs

variable (c : Cfg) {n : ℕ} (S₀ : Net n)

def zeroMoments : Prop :=
  S₀.mU = 0 ∧ S₀.wU = 0 ∧ S₀.mW = 0 ∧ S₀.wW = 0 ∧ S₀.mv = 0 ∧ S₀.wv = 0 ∧ S₀.mg = 0 ∧ S₀.wg = 0

theorem run_moments (h₀ : zeroMoments S₀) (t : ℕ) :
    (∀ i j, (run c S₀ t).mU i j = AdamMlp.ema c.β₁ (fun r : Fin t => gradU c (run c S₀ r) i j)) ∧
    (∀ i j, (run c S₀ t).wU i j = AdamMlp.ema c.β₂ (fun r : Fin t =>
      gradU c (run c S₀ r) i j * gradU c (run c S₀ r) i j)) ∧
    (∀ i j, (run c S₀ t).mW i j = AdamMlp.ema c.β₁ (fun r : Fin t => gradW c (run c S₀ r) i j)) ∧
    (∀ i j, (run c S₀ t).wW i j = AdamMlp.ema c.β₂ (fun r : Fin t =>
      gradW c (run c S₀ r) i j * gradW c (run c S₀ r) i j)) ∧
    (∀ i, (run c S₀ t).mv i = AdamMlp.ema c.β₁ (fun r : Fin t => gradV c (run c S₀ r) i)) ∧
    (∀ i, (run c S₀ t).wv i = AdamMlp.ema c.β₂ (fun r : Fin t =>
      gradV c (run c S₀ r) i * gradV c (run c S₀ r) i)) ∧
    (∀ i, (run c S₀ t).mg i = AdamMlp.ema c.β₁ (fun r : Fin t => gradG c (run c S₀ r) i)) ∧
    (∀ i, (run c S₀ t).wg i = AdamMlp.ema c.β₂ (fun r : Fin t =>
      gradG c (run c S₀ r) i * gradG c (run c S₀ r) i)) := by
  induction t with
  | zero =>
      rcases h₀ with ⟨hmU, hwU, hmW, hwW, hmv, hwv, hmg, hwg⟩
      simp [run, AdamMlp.ema, hmU, hwU, hmW, hwW, hmv, hwv, hmg, hwg]
  | succ t ih =>
      rcases ih with ⟨hmU, hwU, hmW, hwW, hmv, hwv, hmg, hwg⟩
      simp only [run, step]
      constructor
      · intro i j
        rw [AdamMlp.ema_succ, hmU]
        rfl
      constructor
      · intro i j
        rw [AdamMlp.ema_succ, hwU]
        rfl
      constructor
      · intro i j
        rw [AdamMlp.ema_succ, hmW]
        rfl
      constructor
      · intro i j
        rw [AdamMlp.ema_succ, hwW]
        rfl
      constructor
      · intro i
        rw [AdamMlp.ema_succ, hmv]
        rfl
      constructor
      · intro i
        rw [AdamMlp.ema_succ, hwv]
        rfl
      constructor
      · intro i
        rw [AdamMlp.ema_succ, hmg]
        rfl
      · intro i
        rw [AdamMlp.ema_succ, hwg]
        rfl

end TensorEngine.Programs.NormAdam
