import TensorEngine.Proofs.VardimPL.PlusMaster
import TensorEngine.Proofs.VardimPL.LawStability

open MeasureTheory ProbabilityTheory Filter Topology Finset
open scoped Matrix MatrixOrder

noncomputable section

namespace TensorEngine.VardimReal

variable {C : Type} [DecidableEq C] (S : Spec C) (ρ : C → ℝ)

/-- The joint centered hat law in TP3 defn:ZVarDim [A:333], including singular stages. -/
abbrev Spec.feedbackHats (T : ℕ) : Measure (EuclideanSpace ℝ (Fin T)) :=
  multivariateGaussian 0 (((S.freeze (S.alpha ρ)).stage ρ T).hatCov T)

/-- The class row tested by P71 Theorem 1 (1.3). -/
abbrev Spec.feedbackRow (T : ℕ) (c : C) :=
  (S.freeze (S.alpha ρ)).realRow ρ T c

/-- Read the original Nonlin⁺ at its scalar limits in the input CDC of the multiplication. -/
def Spec.feedbackInput {T : ℕ} (k : Fin T) (h : EuclideanSpace ℝ (Fin T)) : ℝ :=
  S.σ k * S.φ k (fun b => S.alpha ρ b)
    (fun j => S.feedbackRow ρ T (S.inputClass k) h (Fin.castLE k.isLt.le j))

/-- The correction of the actual limit row of a multiplication. -/
def Spec.feedbackDot {T : ℕ} (k : Fin T) (h : EuclideanSpace ℝ (Fin T)) : ℝ :=
  S.feedbackRow ρ T (S.outputClass k) h k - h k

variable {T : ℕ} {L : ℝ} {p : ℕ}

local notation "F" => S.freeze (S.alpha ρ)
local notation "ν" => S.feedbackHats ρ T
local notation "X" => S.feedbackInput ρ (T := T)
local notation "D" => S.feedbackDot ρ (T := T)

/-- Reading an older input under the final hat law preserves both its CDC and its frozen parameters. -/
theorem feedbackInput_eq_stage (k : Fin T) (h : EuclideanSpace ℝ (Fin T)) :
    X k h = ((F).stage ρ T).input F T k (padHats h) := by
  sorry

/-- The frozen limit of a prefix reads scalar parameters strictly before the end of that prefix. -/
theorem freeze_realLimit_congr {a b : ℕ → ℝ} {k : ℕ} (hab : ∀ i < k, a i = b i)
    (c : C) (f : (Fin k → ℝ) → ℝ) :
    (S.freeze a).realLimit ρ c f = (S.freeze b).realLimit ρ c f := by
  sorry

/-- ZMoment [A:47] uses the marginal of the same final hat law as ZMatMul. -/
theorem alpha_eq_feedback_expect (P : FeedbackPLProgram S T L p) (hρ : ∀ c, 0 < ρ c) (b : Fin T) :
    S.alpha ρ b = ∫ h, S.ψ b (fun j => S.alpha ρ j)
      (fun i => S.feedbackRow ρ T (S.momentClass b) h (Fin.castLE b.isLt.le i)) ∂ν := by
  sorry

/-- ZHat [A:333] uses the original fan-in in both orientations. -/
theorem feedback_hat_cov (P : FeedbackPLProgram S T L p) (hρ : ∀ c, 0 < ρ c) (i j : Fin T) :
    ((F).stage ρ T).hatCov T i j = if S.sameClass i j then
      S.hatScale ρ i * ∫ h, X i h * X j h ∂ν else 0 := by
  sorry

/-- The fitted value in ZDot [A:338] uses the masked least-norm coefficients of [A:346-352]. -/
theorem feedback_dot_fit (P : FeedbackPLProgram S T L p) (hρ : ∀ c, 0 < ρ c) (k : Fin T)
    (h : EuclideanSpace ℝ (Fin T)) :
    D k h = ∑ i : Fin k, if S.reverse k i then
      ((F).stage ρ k).coefVec F ρ k i * X (Fin.castLE k.isLt.le i) h else 0 := by
  sorry

/-- The adjoint equation is normalized by input width divided by output width. -/
theorem feedback_dot_normal (P : FeedbackPLProgram S T L p) (hρ : ∀ c, 0 < ρ c)
    (k : Fin T) (i : Fin k) (hi : S.reverse k i) :
    (∫ h, X (Fin.castLE k.isLt.le i) h * D k h ∂ν) =
      (S.aspect ρ k)⁻¹ * ∫ h, h (Fin.castLE k.isLt.le i) * X k h ∂ν := by
  sorry

/-- Equal reverse normal equations give equal fitted random variables even for a singular Gram. -/
theorem feedback_dot_unique (P : FeedbackPLProgram S T L p) (hρ : ∀ c, 0 < ρ c)
    (k : Fin T) (a : Fin k → ℝ)
    (Y : EuclideanSpace ℝ (Fin T) → ℝ)
    (hY : ∀ h, Y h = ∑ j : Fin k, if S.reverse k j then a j * X (Fin.castLE k.isLt.le j) h else 0)
    (hn : ∀ i : Fin k, S.reverse k i →
      (∫ h, X (Fin.castLE k.isLt.le i) h * Y h ∂ν) =
        (S.aspect ρ k)⁻¹ * ∫ h, h (Fin.castLE k.isLt.le i) * X k h ∂ν) :
    Y =ᵐ[ν] D k := by
  sorry

/-- P71 Theorem 1 (1.3), Yang's derivative-free defn:ZVarDim [A:321] and rem:ExpectationPartialDerVarDim [A:346]. -/
theorem cdc_plus_zdot_identification (P : FeedbackPLProgram S T L p) (hρ : ∀ c, 0 < ρ c) :
    (((F).stage ρ T).hatCov T).PosSemidef ∧
    (∀ i j : Fin T, ((F).stage ρ T).hatCov T i j = if S.sameClass i j then
      S.hatScale ρ i * ∫ h, X i h * X j h ∂ν else 0) ∧
    (∀ b : Fin T, S.alpha ρ b = ∫ h, S.ψ b (fun j => S.alpha ρ j)
      (fun i => S.feedbackRow ρ T (S.momentClass b) h (Fin.castLE b.isLt.le i)) ∂ν) ∧
    ∀ k : Fin T,
      (∀ h, S.feedbackRow ρ T (S.outputClass k) h k = h k + ∑ i : Fin k, if S.reverse k i then
        ((F).stage ρ k).coefVec F ρ k i * X (Fin.castLE k.isLt.le i) h else 0) ∧
      (∀ i : Fin k, S.reverse k i →
        (∫ h, X (Fin.castLE k.isLt.le i) h * D k h ∂ν) =
          (S.aspect ρ k)⁻¹ * ∫ h, h (Fin.castLE k.isLt.le i) * X k h ∂ν) ∧
      ∀ (a : Fin k → ℝ) (Y : EuclideanSpace ℝ (Fin T) → ℝ),
        (∀ h, Y h = ∑ j : Fin k, if S.reverse k j then a j * X (Fin.castLE k.isLt.le j) h else 0) →
        (∀ i : Fin k, S.reverse k i →
          (∫ h, X (Fin.castLE k.isLt.le i) h * Y h ∂ν) =
            (S.aspect ρ k)⁻¹ * ∫ h, h (Fin.castLE k.isLt.le i) * X k h ∂ν) → Y =ᵐ[ν] D k := by
  refine ⟨(F).stage_posSemidef ρ (P.freeze_pl _) hρ le_rfl, feedback_hat_cov S ρ P hρ,
    alpha_eq_feedback_expect S ρ P hρ, fun k => ⟨?_, feedback_dot_normal S ρ P hρ k,
      feedback_dot_unique S ρ P hρ k⟩⟩
  intro h
  have he := feedback_dot_fit S ρ P hρ k h
  unfold Spec.feedbackDot at he
  linarith

end TensorEngine.VardimReal
