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
  have hstage : ((S.projectMoments α r).freeze β).stage ρ T = (S.freeze γ).stage ρ T :=
    stage_projectMoments_freeze S α β γ r ρ h
  -- With the same stage coefficients, the two class-masked rows agree at every hat vector.
  have hrow (z : EuclideanSpace ℝ (Fin T)) :
      ((S.projectMoments α r).freeze β).realRow ρ T c z = (S.freeze γ).realRow ρ T c z := by
    funext k
    have hclass : ((S.projectMoments α r).freeze β).outputClass (k : ℕ) =
        (S.freeze γ).outputClass (k : ℕ) := rfl
    unfold Spec.realRow
    rw [hclass, hstage, row_projectMoments_freeze S α β γ r h ((S.freeze γ).stage ρ T).coef (padHats z)]
  -- The common stage also fixes the Gaussian measure in both integrals.
  unfold Spec.realLimit
  rw [hstage]
  exact integral_congr_ae (Eventually.of_forall fun z => congrArg ψ (hrow z))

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
  let Q := S.projectMoments α r
  change ∀ b < T, |outMoment Q N W b - α b| < r at hW
  induction T with
  | zero => exact ⟨rfl, fun b hb => (Nat.not_lt_zero b hb).elim⟩
  | succ k ih =>
    have hbox : ∀ b < k, |outMoment Q N W b - α b| < r :=
      fun b hb => hW b (Nat.lt_succ_of_lt hb)
    obtain ⟨hG, hm⟩ := ih hbox
    -- Both instruction maps read this prefix, and projection fixes every entry.
    have hμ : (fun b : Fin k => outMoment S N W b) =
        fun b : Fin k => projectMoment (α b) r (outMoment Q N W b) := by
      funext b
      exact (hm b b.isLt).trans (projectMoment_of_mem (hbox b b.isLt).le).symm
    have hin : input S N (execute S N W k) = input Q N (execute Q N W k) := by
      funext i
      rw [input_execute S N W k i, hμ, hG]
      exact (input_execute Q N W k i).symm
    -- The moment average uses the same scalar prefix and the same history rows.
    have hlast : outMoment S N W k = outMoment Q N W k := by
      rw [outMoment_eq S N W k, hμ, hG]
      exact (outMoment_eq Q N W k).symm
    constructor
    · -- Both matrix orientations apply the same weights to the common input.
      simp only [execute, next]
      rw [hin, hG] <;> rfl
    · intro b hb
      rcases Nat.lt_or_eq_of_le (Nat.le_of_lt_succ hb) with hlt | rfl
      · exact hm b hlt
      · exact hlast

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
  intro α Q
  have hP : FeedbackPLProgram Q T (projectedPLConst α T r L p) p := P.project
  -- Projection preserves the weight indices and their Gaussian law.
  have hmom : ∀ b < T, CvP (fun m => law Q (n m)) (fun m W => outMoment Q (n m) W b) (α b) := by
    intro b hb
    exact projected_outMoment_cvp (S := S) (T := T) (ρ := ρ) (r := r) (ν := ν) (n := n)
      P hρ hν hn b hb
  have hexit : Tendsto (fun m => law Q (n m) (staysInMomentBox Q T α r (n m))ᶜ) atTop (𝓝 0) :=
    momentBox_exit_tendsto (S := Q) (T := T) (α := α) (r := r) (n := n) P.radius_pos hmom
  refine ⟨hP, hexit, ?_⟩
  -- On the box, every projected prefix agrees with the original execution on the same seed.
  intro m W hW
  exact execute_eq_on_momentBox S T α r (n m) W hW

#print axioms localize_moment_feedback

end TensorEngine.VardimReal
