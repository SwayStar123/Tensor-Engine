import TensorEngine.Proofs.TP4bLimits.Mu.Training
import TensorEngine.Proofs.Programs.Adam.Defs

noncomputable section

namespace TensorEngine.Programs.Mu

open Limits (PLn PseudoLipschitz)

variable {M V S B : ℕ}

def PairKernel.Regular (p : PairKernel (Row M V S)) : Prop :=
  (∀ j, (p.rows j).kernels KernelPL) ∧
  ∃ L d, PLn (fun z : (Fin p.arity → ℝ) × (Fin p.arity → ℝ) => p.value z.1 z.2) L d

def Fields.Regular (A : Fields M V S) : Prop :=
  (∀ m, (A.matrix m).Regular) ∧ (∀ v, (A.vector v).kernels KernelPL) ∧
  (∀ s, (A.scalar s).kernels KernelPL)

/-- A PL derivative has polynomial growth, giving the PL kernel required by Setup 2.6.3. -/
theorem smooth_kernel_pl {r k : ℕ} {f : (Fin (r+1) → Fin k → ℝ) → ℝ}
    (hf : SmoothKernel f) : KernelPL f := by
  sorry

theorem pair_point_regular {k : ℕ} (f : (Fin k → ℝ) → ℝ) (hf : ∃ L p, PseudoLipschitz f L p)
    (xs : Fin k → PairKernel (Row M V S)) (hx : ∀ j, (xs j).Regular) :
    (PairKernel.point f xs).Regular := by
  sorry

theorem matVec_regular {A : Fields M V S} (ha : A.Regular) (m : Fin M) (tr : Bool)
    (e : Row M V S) (he : e.kernels KernelPL) : (A.matVec m tr e).kernels KernelPL := by
  sorry

theorem subst_regular {A : Fields M V S} (ha : A.Regular) (e : Row M V S) (he : e.kernels KernelPL) :
    (A.subst e).kernels KernelPL := by
  sorry

theorem pull_regular {A : Fields M V S} (ha : A.Regular) (e bar : Row M V S)
    (he : e.kernels SmoothKernel) (hb : bar.kernels KernelPL) : (pull A e bar).Regular := by
  sorry

/-- Assumptions 2.3.2 and 2.9.17 suffice at each finite horizon, with time-dependent degrees. -/
theorem assignments_regular (u : Routine M V S B) (hu : u.Regular) (o : Outputs M V S B)
    (ho : ∀ b, (o b).kernels SmoothKernel) (t : ℕ) :
    (assignments u o t).1.Regular ∧ ∀ j, ((assignments u o t).2 j).Regular := by
  sorry

/-- The two damping positions share the bias-corrected EMA history [eqn:Adam, TP4b:478-493]. -/
def dampedAdam (β₁ β₂ inside outside : ℝ) : HistoryMap := fun t g =>
  let m := AdamMlp.ema β₁ g / (1 - β₁^(t+1))
  let v := AdamMlp.ema β₂ (fun j => g j * g j) / (1 - β₂^(t+1))
  m / (Real.sqrt (v + inside^2) + outside)

/-- The denominator stays positive even when some history weights vanish at β₂ = 0. -/
theorem damped_adam_regular {β₁ β₂ a b : ℝ} (h₂ : 0 ≤ β₂) (h₂' : β₂ < 1)
    (ha : 0 ≤ a) (hb : 0 ≤ b) (h : 0 < a + b) : RegularQ (dampedAdam β₁ β₂ a b) := by
  sorry

/-- The paper puts the positive damping inside the root [eqn:Adam]. -/
def paperAdam (β₁ β₂ ε : ℝ) : HistoryMap := dampedAdam β₁ β₂ ε 0

theorem paper_adam_regular {β₁ β₂ ε : ℝ} (h₂ : 0 ≤ β₂) (h₂' : β₂ < 1)
    (hε : 0 < ε) : RegularQ (paperAdam β₁ β₂ ε) :=
  damped_adam_regular h₂ h₂' hε.le le_rfl (by simpa using hε)

/-- Positive outside-root damping suffices for the executed update at each finite horizon. -/
theorem shipped_adam_regular (c : AdamMlp.Cfg) (h₂ : 0 ≤ c.β₂) (h₂' : c.β₂ < 1) (hε : 0 < c.ε) :
    RegularQ (fun _ g => AdamMlp.adS c g) := by
  have h := damped_adam_regular (β₁ := c.β₁) h₂ h₂' (a := 0) le_rfl hε.le (by simpa using hε)
  unfold dampedAdam at h
  simpa only [AdamMlp.adS, Training.adamUpd, zero_pow two_ne_zero, add_zero] using h

end TensorEngine.Programs.Mu
