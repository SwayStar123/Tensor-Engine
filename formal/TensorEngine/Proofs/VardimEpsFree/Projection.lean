import TensorEngine.Proofs.VardimPL.Defs

noncomputable section

namespace TensorEngine.VardimReal

variable {C : Type} {k T p : ℕ} {L r : ℝ}

/-- P71 (6.1) projects only the scalar reads, coordinatewise about their limiting values. -/
def projectMoment (a r x : ℝ) : ℝ := a + Limits.clip r (x - a)

theorem projectMoment_of_mem {a x : ℝ} (hx : |x - a| ≤ r) : projectMoment a r x = x := by
  rw [projectMoment, Limits.clip_of_abs_le hx]
  ring

/-- The closed scalar box restricts the PL estimate uniformly over every history row. -/
structure JointPLOnMomentBox (f : (Fin k → ℝ) → (Fin k → ℝ) → ℝ) (α : ℕ → ℝ)
    (r L : ℝ) (p : ℕ) : Prop where
  measurable : Measurable (Function.uncurry f)
  bound : ∀ μ μ' u u', (∀ b : Fin k, |μ b - α b| ≤ r) → (∀ b : Fin k, |μ' b - α b| ≤ r) →
    |f μ u - f μ' u'| ≤ L * (1 + ‖Fin.append μ u‖ + ‖Fin.append μ' u'‖) ^ p *
      ‖Fin.append μ u - Fin.append μ' u'‖

/-- P71 F2 uses a common positive radius over the finite instruction horizon. -/
structure LocalFeedbackPLProgram (S : Spec C) (T : ℕ) (α : ℕ → ℝ) (r L : ℝ) (p : ℕ) : Prop where
  radius_pos : 0 < r
  L_nonneg : 0 ≤ L
  input : ∀ k < T, JointPLOnMomentBox (fun μ u => S.σ k * S.φ k μ u) α r L p
  moment : ∀ b < T, JointPLOnMomentBox (S.ψ b) α r L p

/-- Both kinds of instruction see the same projected scalar prefix on the original weights. -/
def Spec.projectMoments (S : Spec C) (α : ℕ → ℝ) (r : ℝ) : Spec C :=
  { S with
    φ := fun k μ => S.φ k (fun b => projectMoment (α b) r (μ b))
    ψ := fun k μ => S.ψ k (fun b => projectMoment (α b) r (μ b)) }

/-- P71 (6.2) bounds the extended joint PL constant using the finite prefix of the box centre. -/
def projectedPLConst (α : ℕ → ℝ) (T : ℕ) (r L : ℝ) (p : ℕ) : ℝ :=
  L * (1 + 2 * (‖fun b : Fin T => α b‖ + r)) ^ p

theorem JointPLOnMomentBox.project {f : (Fin k → ℝ) → (Fin k → ℝ) → ℝ} {α : ℕ → ℝ}
    (hf : JointPLOnMomentBox f α r L p) (hr : 0 ≤ r) (hL : 0 ≤ L) (hk : k ≤ T) :
    Limits.PseudoLipschitz (fun v : Fin (k + k) → ℝ =>
      f (fun b => projectMoment (α b) r (v (Fin.castAdd k b))) (fun j => v (Fin.natAdd k j)))
      (projectedPLConst α T r L p) p := by
  sorry

theorem LocalFeedbackPLProgram.project {S : Spec C} {α : ℕ → ℝ} (P : LocalFeedbackPLProgram S T α r L p) :
    FeedbackPLProgram (S.projectMoments α r) T (projectedPLConst α T r L p) p := by
  refine ⟨?_, fun k hk => (P.input k hk).project P.radius_pos.le P.L_nonneg hk.le,
    fun b hb => (P.moment b hb).project P.radius_pos.le P.L_nonneg hb.le⟩
  unfold projectedPLConst
  have hr := P.radius_pos
  have hL := P.L_nonneg
  positivity

end TensorEngine.VardimReal
