import TensorEngine.Proofs.Programs.BPLikePlus.YangDerivative
import TensorEngine.Proofs.VardimEpsFree.Localization

open MeasureTheory ProbabilityTheory

noncomputable section

namespace TensorEngine.VardimReal

variable {C : Type} [DecidableEq C] (S : Spec C) (ρ : C → ℝ) {T : ℕ} {r L : ℝ} {p : ℕ}

local notation "Q" => S.projectMoments (S.alpha ρ) r
local notation "F" => S.freeze (S.alpha ρ)

private theorem centre_fixed (hr : 0 ≤ r) (b : ℕ) : projectMoment (S.alpha ρ b) r (S.alpha ρ b) = S.alpha ρ b :=
  projectMoment_of_mem (by simpa only [sub_self, abs_zero] using hr)

private theorem project_alpha (hr : 0 ≤ r) : (Q).alpha ρ = S.alpha ρ :=
  funext (alpha_projectMoments S ρ hr)

/-- Freezing the projected program at the limiting centre gives the original frozen recursion. -/
private theorem project_stage (hr : 0 ≤ r) (k : ℕ) : ((Q).freeze (S.alpha ρ)).stage ρ k = (F).stage ρ k :=
  stage_projectMoments_freeze (T := k) S (S.alpha ρ) _ _ r ρ fun b _ => centre_fixed S ρ hr b

private theorem project_hats (hr : 0 ≤ r) : (Q).feedbackHats ρ T = S.feedbackHats ρ T := by
  rw [Spec.feedbackHats, Spec.feedbackHats, project_alpha S ρ hr, project_stage S ρ hr]

private theorem project_row (hr : 0 ≤ r) (c : C) (h : EuclideanSpace ℝ (Fin T)) :
    (Q).feedbackRow ρ T c h = S.feedbackRow ρ T c h := by
  funext k
  rw [Spec.feedbackRow, Spec.feedbackRow, project_alpha S ρ hr]
  unfold Spec.realRow
  rw [project_stage S ρ hr, row_projectMoments_freeze S (S.alpha ρ) _ _ r fun b _ => centre_fixed S ρ hr b]
  rfl

private theorem project_input (hr : 0 ≤ r) (k : Fin T) (h : EuclideanSpace ℝ (Fin T)) :
    (Q).feedbackInput ρ k h = S.feedbackInput ρ k h := by
  unfold Spec.feedbackInput
  rw [project_row S ρ hr, project_alpha S ρ hr]
  exact congrArg (fun μ => S.σ k * S.φ k μ _) (funext fun b => centre_fixed S ρ hr b)

private theorem project_dot (hr : 0 ≤ r) (k : Fin T) : (Q).feedbackDot ρ k = S.feedbackDot ρ k := by
  funext h
  unfold Spec.feedbackDot
  rw [project_row S ρ hr]
  rfl

private theorem project_coefVec (hr : 0 ≤ r) (k : ℕ) (i : Fin k) :
    (((Q).freeze (S.alpha ρ)).stage ρ k).coefVec ((Q).freeze (S.alpha ρ)) ρ k i =
      ((F).stage ρ k).coefVec F ρ k i := by
  -- Both coefficient vectors are recorded by the next stage.
  have h : (((Q).freeze (S.alpha ρ)).stage ρ (k + 1)).coef k i = ((F).stage ρ (k + 1)).coef k i := by
    rw [project_stage S ρ hr]
  rwa [Spec.stage_succ_coef, Spec.stage_succ_coef, ite_eq_left rfl, ite_eq_left rfl, dite_eq_left i.isLt,
    dite_eq_left i.isLt] at h

private theorem project_unwinding (hr : 0 ≤ r) (k : ℕ) : (Q).feedbackUnwinding ρ k = S.feedbackUnwinding ρ k := by
  funext u
  unfold Spec.feedbackUnwinding Stage.input
  rw [project_alpha S ρ hr, project_stage S ρ hr,
    row_projectMoments_freeze (T := k) S (S.alpha ρ) _ _ r fun b _ => centre_fixed S ρ hr b]
  unfold Spec.rowInput
  exact congrArg (fun μ => S.σ k * S.φ k μ _) (funext fun b => centre_fixed S ρ hr b)

private theorem project_hatPartial (hr : 0 ≤ r) (k : Fin T) (Φ : (Fin k → ℝ) → ℝ) (i : Fin k) :
    (Q).hatPartial ρ k Φ i = S.hatPartial ρ k Φ i := by
  unfold Spec.hatPartial
  rw [project_hats S ρ hr]

/-- TP3 defn:ZVarDim [A:321] and rem:ExpectationPartialDerVarDim [A:346] for local feedback (ε-free norms). -/
theorem local_feedback_zdot_identification (P : LocalFeedbackPLProgram S T (S.alpha ρ) r L p)
    (hT : JointPLOnMomentBox (S.ψ T) (S.alpha ρ) r L p) (hρ : ∀ c, 0 < ρ c) :
    (((F).stage ρ T).hatCov T).PosSemidef ∧
    (∀ i j : Fin T, ((F).stage ρ T).hatCov T i j = if S.sameClass i j then
      S.hatScale ρ i * ∫ h, S.feedbackInput ρ i h * S.feedbackInput ρ j h ∂S.feedbackHats ρ T else 0) ∧
    iIndepFun (fun a : Fin S.M × Bool => fun h : EuclideanSpace ℝ (Fin T) =>
      fun i : {i : Fin T // (S.mat i, S.tr i) = a} => h i.val) (S.feedbackHats ρ T) ∧
    (∀ b (hb : b ≤ T), S.alpha ρ b = ∫ h, S.ψ b (fun j => S.alpha ρ j)
      (fun i => S.feedbackRow ρ T (S.momentClass b) h (Fin.castLE hb i)) ∂S.feedbackHats ρ T) ∧
    (∀ k : Fin T,
      (∀ h, S.feedbackRow ρ T (S.outputClass k) h k = h k + ∑ i : Fin k, if S.reverse k i then
        ((F).stage ρ k).coefVec F ρ k i * S.feedbackInput ρ (Fin.castLE k.isLt.le i) h else 0) ∧
      -- Normal equations in both orientations; [P:1424] states forward W only.
      (∀ i : Fin k, S.reverse k i →
        (∫ h, S.feedbackInput ρ (Fin.castLE k.isLt.le i) h * S.feedbackDot ρ k h ∂S.feedbackHats ρ T) =
          (S.aspect ρ k)⁻¹ * ∫ h, h (Fin.castLE k.isLt.le i) * S.feedbackInput ρ k h ∂S.feedbackHats ρ T) ∧
      ∀ (a : Fin k → ℝ) (Y : EuclideanSpace ℝ (Fin T) → ℝ),
        (∀ h, Y h = ∑ j : Fin k, if S.reverse k j then
          a j * S.feedbackInput ρ (Fin.castLE k.isLt.le j) h else 0) →
        (∀ i : Fin k, S.reverse k i →
          (∫ h, S.feedbackInput ρ (Fin.castLE k.isLt.le i) h * Y h ∂S.feedbackHats ρ T) =
            (S.aspect ρ k)⁻¹ *
              ∫ h, h (Fin.castLE k.isLt.le i) * S.feedbackInput ρ k h ∂S.feedbackHats ρ T) →
        Y =ᵐ[S.feedbackHats ρ T] S.feedbackDot ρ k) ∧
    ∀ k : Fin T, (∀ j ≤ k.val, Differentiable ℝ (fun u => S.σ j * S.φ j (fun b => S.alpha ρ b) u)) →
      S.feedbackDot ρ k =ᵐ[S.feedbackHats ρ T] fun h => ∑ j : Fin k, if S.reverse k j then
        S.hatScale ρ k * S.hatPartial ρ k (S.feedbackUnwinding ρ k) j *
          S.feedbackInput ρ (Fin.castLE k.isLt.le j) h else 0 := by
  have hr := P.radius_pos.le
  have PQ := P.project
  -- The projection is globally PL and has the same centres, frozen law and corrections.
  have hTQ : (Q).MomentPL T := ⟨_, _, hT.project hr P.L_nonneg le_rfl⟩
  have key := cdc_plus_zdot_identification (Q) ρ PQ hρ hTQ
  have hψ (b : ℕ) (u : Fin b → ℝ) : (Q).ψ b (fun j => S.alpha ρ j) u = S.ψ b (fun j => S.alpha ρ j) u :=
    congrArg (fun μ => S.ψ b μ u) (funext fun j => centre_fixed S ρ hr j)
  simp only [project_alpha S ρ hr] at key
  simp only [project_coefVec S ρ hr] at key
  simp only [project_hats S ρ hr, project_row S ρ hr, project_input S ρ hr, project_dot S ρ hr,
    project_stage S ρ hr, hψ] at key
  refine ⟨key.1, key.2.1, key.2.2.1, key.2.2.2.1, key.2.2.2.2, fun k hd => ?_⟩
  have hdQ (j : ℕ) (hj : j ≤ k.val) :
      Differentiable ℝ (fun u => (Q).σ j * (Q).φ j (fun b => (Q).alpha ρ b) u) := by
    rw [project_alpha S ρ hr]
    simpa only [Spec.projectMoments, centre_fixed S ρ hr] using hd j hj
  have h := cdc_plus_zdot_derivative (Q) ρ PQ hρ k hdQ
  simp only [project_hats S ρ hr, project_dot S ρ hr, project_hatPartial S ρ hr, project_unwinding S ρ hr,
    project_input S ρ hr] at h
  exact h

end TensorEngine.VardimReal
