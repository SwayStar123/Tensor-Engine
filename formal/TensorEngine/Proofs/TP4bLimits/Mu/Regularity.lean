import TensorEngine.Proofs.TP4bLimits.Mu.Training
import TensorEngine.Proofs.Programs.Adam.AdamMap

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

/-- The shipped outside-root ε convention meets [assm:MLPsmooth] at each positive ε. -/
theorem shipped_adam_regular (c : AdamMlp.Cfg) (h₂ : 0 < c.β₂) (h₂' : c.β₂ < 1) (hε : 0 < c.ε) :
    RegularQ (fun _ g => AdamMlp.adS c g) := by
  intro t
  obtain ⟨L, _, hL⟩ := AdamMlp.adS_lip c h₂ h₂' hε (t+1)
  exact ⟨L, 0, fun x y => by simpa only [pow_zero, mul_one] using hL x y⟩

/-- Bias-corrected Adam with the paper's inside-root damping [eqn:Adam, TP4b:489-493]. -/
def paperAdam (β₁ β₂ ε : ℝ) : HistoryMap := fun t g =>
  let a := fun (β : ℝ) (j : Fin (t+1)) => (1-β) * β^(t-j.val) / (1-β^(t+1))
  (∑ j, a β₁ j * g j) / Real.sqrt ((∑ j, a β₂ j * (g j)^2) + ε^2)

theorem paper_adam_regular {β₁ β₂ ε : ℝ} (h₁ : 0 ≤ β₁) (h₁' : β₁ < 1)
    (h₂ : 0 ≤ β₂) (h₂' : β₂ < 1) (hε : 0 < ε) : RegularQ (paperAdam β₁ β₂ ε) := by
  sorry

end TensorEngine.Programs.Mu
