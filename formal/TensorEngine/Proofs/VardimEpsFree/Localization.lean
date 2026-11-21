import TensorEngine.Proofs.VardimEpsFree.Projection
import TensorEngine.Proofs.VardimPL.PlusMaster

open MeasureTheory Filter Topology

noncomputable section

namespace TensorEngine.VardimReal

open Programs

variable {C : Type} [DecidableEq C] {S : Spec C} {T : ℕ} {α : ℕ → ℝ} {r L : ℝ} {p : ℕ}

/-- Matching frozen reads give identical rows even for externally supplied hat and coefficient arrays. -/
theorem row_projectMoments_freeze (S : Spec C) (α β γ : ℕ → ℝ) (r : ℝ)
    (h : ∀ b < T, projectMoment (α b) r (β b) = γ b) (a : ℕ → ℕ → ℝ) (z : ℕ → ℝ) :
    ((S.projectMoments α r).freeze β).row a z T = (S.freeze γ).row a z T := by
  sorry

/-- Prop 13 preserves the Gaussian covariance and transpose corrections at every frozen stage. -/
theorem stage_projectMoments_freeze (S : Spec C) (α β γ : ℕ → ℝ) (r : ℝ) (ρ : C → ℝ)
    (h : ∀ b < T, projectMoment (α b) r (β b) = γ b) :
    ((S.projectMoments α r).freeze β).stage ρ T = (S.freeze γ).stage ρ T := by
  sorry

/-- A frozen row law only reads the scalar prefix used by its input maps. -/
theorem realLimit_projectMoments_freeze (S : Spec C) (α β γ : ℕ → ℝ) (r : ℝ) (ρ : C → ℝ)
    (h : ∀ b < T, projectMoment (α b) r (β b) = γ b) (c : C) (ψ : (Fin T → ℝ) → ℝ) :
    ((S.projectMoments α r).freeze β).realLimit ρ c ψ = (S.freeze γ).realLimit ρ c ψ := by
  simp only [Spec.realLimit, Spec.realRow, stage_projectMoments_freeze S α β γ r ρ h,
    row_projectMoments_freeze S α β γ r h]

/-- P71 Prop 13 fixes the causally computed scalar centres at the chosen ratio. -/
theorem alpha_projectMoments (S : Spec C) (ρ : C → ℝ) (hr : 0 ≤ r) (b : ℕ) :
    (S.projectMoments (S.alpha ρ) r).alpha ρ b = S.alpha ρ b := by
  sorry

/-- P71 (6.3) takes the exit of the projected execution from the open box. -/
def staysInMomentBox (S : Spec C) (T : ℕ) (α : ℕ → ℝ) (r : ℝ) (N : C → ℕ) : Set (WIdx S N → ℝ) :=
  {W | ∀ b < T, |outMoment S N W b - α b| < r}

theorem execute_eq_on_momentBox (S : Spec C) (T : ℕ) (α : ℕ → ℝ) (r : ℝ)
    (N : C → ℕ) (W : WIdx S N → ℝ)
    (hW : W ∈ staysInMomentBox (S.projectMoments α r) T α r N) :
    execute S N W T = execute (S.projectMoments α r) N W T ∧
      ∀ b < T, outMoment S N W b = outMoment (S.projectMoments α r) N W b := by
  sorry

theorem momentBox_exit_tendsto {n : ℕ → C → ℕ} (hr : 0 < r)
    (h : ∀ b < T, CvP (fun m => law S (n m)) (fun m W => outMoment S (n m) W b) (α b)) :
    Tendsto (fun m => law S (n m) (staysInMomentBox S T α r (n m))ᶜ) atTop (𝓝 0) := by
  sorry

variable [Fintype C] {ρ : C → ℝ} {ν : ℕ → ℕ} {n : ℕ → C → ℕ}

/-- A profile-indexed observable can use any diverging integer reference width in the ratio limit. -/
theorem cvp_of_reference_width (S : Spec C) (Y : ∀ N : C → ℕ, (WIdx S N → ℝ) → ℝ) (a : ℝ)
    (hρ : ∀ c, 0 < ρ c)
    (h : ∀ N : ℕ → C → ℕ, (∀ c, Tendsto (fun m => (N m c : ℝ) / m) atTop (𝓝 (ρ c))) →
      CvP (fun m => law S (N m)) (fun m => Y (N m)) a)
    (hν : Tendsto ν atTop atTop) (hn : ∀ c, Tendsto (fun m => (n m c : ℝ) / ν m) atTop (𝓝 (ρ c))) :
    CvP (fun m => law S (n m)) (fun m => Y (n m)) a := by
  sorry

theorem projected_outMoment_cvp (P : LocalFeedbackPLProgram S T (S.alpha ρ) r L p)
    (hρ : ∀ c, 0 < ρ c) (hν : Tendsto ν atTop atTop)
    (hn : ∀ c, Tendsto (fun m => (n m c : ℝ) / ν m) atTop (𝓝 (ρ c))) (b : ℕ) (hb : b < T) :
    CvP (fun m => law S (n m)) (fun m W => outMoment (S.projectMoments (S.alpha ρ) r) (n m) W b)
      (S.alpha ρ b) := by
  let Q := S.projectMoments (S.alpha ρ) r
  refine cvp_of_reference_width Q (fun N W => outMoment Q N W b) _ hρ (fun N hN => ?_) hν hn
  exact ((executed_frozen_gap_tendsto P.project ρ hρ hN).2 b hb).congr_lim
    (alpha_projectMoments S ρ P.radius_pos.le b)

/-- P71 Prop 13, TP III [A:366-379], localises feedback with exact same-weight agreement off a vanishing exit. -/
theorem localize_moment_feedback (P : LocalFeedbackPLProgram S T (S.alpha ρ) r L p)
    (hρ : ∀ c, 0 < ρ c) (hν : Tendsto ν atTop atTop)
    (hn : ∀ c, Tendsto (fun m => (n m c : ℝ) / ν m) atTop (𝓝 (ρ c))) :
    let α := S.alpha ρ
    let Q := S.projectMoments α r
    FeedbackPLProgram Q T (projectedPLConst α T r L p) p ∧
      Tendsto (fun m => law S (n m) (staysInMomentBox Q T α r (n m))ᶜ) atTop (𝓝 0) ∧
      ∀ m W, W ∈ staysInMomentBox Q T α r (n m) →
        execute S (n m) W T = execute Q (n m) W T ∧
          ∀ b < T, outMoment S (n m) W b = outMoment Q (n m) W b := by
  refine ⟨P.project, momentBox_exit_tendsto (S := S.projectMoments (S.alpha ρ) r) P.radius_pos
    (projected_outMoment_cvp P hρ hν hn), ?_⟩
  exact fun m W => execute_eq_on_momentBox S T (S.alpha ρ) r (n m) W

#print axioms localize_moment_feedback

end TensorEngine.VardimReal
