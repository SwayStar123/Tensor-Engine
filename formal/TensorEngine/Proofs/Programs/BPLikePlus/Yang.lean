import Mathlib.Probability.Distributions.Gaussian.HasGaussianLaw.Independence
import TensorEngine.Proofs.TransposeBounds.Limit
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

/-- Joint regularity of one register, also usable for the final read after the last MatMul. -/
def Spec.MomentPL (b : ℕ) : Prop :=
  ∃ L p, Limits.PseudoLipschitz (fun w : Fin (b + b) → ℝ =>
    S.ψ b (fun i => w (Fin.castAdd b i)) (fun i => w (Fin.natAdd b i))) L p

theorem FeedbackPLProgram.momentPL_le (P : FeedbackPLProgram S T L p) (hT : S.MomentPL T)
    {b : ℕ} (hb : b ≤ T) : S.MomentPL b := by
  rcases lt_or_eq_of_le hb with h | rfl
  · exact ⟨L, p, P.moment_pl b h⟩
  · exact hT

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
theorem alpha_eq_feedback_expect (P : FeedbackPLProgram S T L p) (hρ : ∀ c, 0 < ρ c)
    (hT : S.MomentPL T) (b : ℕ) (hb : b ≤ T) :
    S.alpha ρ b = ∫ h, S.ψ b (fun j => S.alpha ρ j)
      (fun i => S.feedbackRow ρ T (S.momentClass b) h (Fin.castLE hb i)) ∂ν := by
  sorry

/-- ZHat [A:333] uses the original fan-in in both orientations. -/
theorem feedback_hat_cov (P : FeedbackPLProgram S T L p) (hρ : ∀ c, 0 < ρ c) (i j : Fin T) :
    ((F).stage ρ T).hatCov T i j = if S.sameClass i j then
      S.hatScale ρ i * ∫ h, X i h * X j h ∂ν else 0 := by
  sorry

/-- Joint independence of the hat vectors grouped by matrix label and orientation (TP3 ZHat [N:119]). -/
theorem feedback_hat_indep (P : FeedbackPLProgram S T L p) (hρ : ∀ c, 0 < ρ c) :
    iIndepFun (fun a : Fin S.M × Bool => fun h : EuclideanSpace ℝ (Fin T) =>
      fun i : {i : Fin T // (S.mat i, S.tr i) = a} => h i.val) ν := by
  let I (a : Fin S.M × Bool) := {i : Fin T // (S.mat i, S.tr i) = a}
  let pick : EuclideanSpace ℝ (Fin T) →L[ℝ] ((a : Fin S.M × Bool) → I a → ℝ) :=
    ContinuousLinearMap.pi fun a => ContinuousLinearMap.pi fun i : I a => EuclideanSpace.proj i.val
  have hg : HasGaussianLaw (fun (h : EuclideanSpace ℝ (Fin T)) a (i : I a) => h i.val) ν :=
    (IsGaussian.hasGaussianLaw_id (μ := ν)).map_fun pick
  apply hg.iIndepFun_of_covariance_eval
  intro a b hab i j
  have hne : ¬ S.sameClass i.val j.val := fun he =>
    hab (i.property.symm.trans ((Prod.ext he.1 he.2).trans j.property))
  rw [covariance_eval_multivariateGaussian ((F).stage_posSemidef ρ (P.freeze_pl _) hρ le_rfl),
    feedback_hat_cov S ρ P hρ, if_neg hne]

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
  let e : Fin k → Fin T := Fin.castLE k.isLt.le
  let a := ((F).stage ρ k).coefVec F ρ k
  let w (j : Fin k) : ℝ := if S.reverse k j then a j else 0
  have hX (t : Fin T) : X t = fun h =>
      (F).rowInput ((F).row ((F).stage ρ T).coef (padHats h) T) t :=
    funext (feedbackInput_eq_stage S ρ t)
  have hm (t : Fin T) : MemLp (X t) 2 ν := by
    rw [hX t]
    exact TransposeBounds.memLp_input F ρ (P.freeze_pl _) t.isLt
  -- Read both sides of the stage normal equation under the final hat law.
  have hi' : (F).reverse k i := hi
  have hG (j : Fin k) : ((F).stage ρ k).gram F k i j = if S.reverse k j then
      ∫ h, X (e i) h * X (e j) h ∂ν else 0 := by
    simpa only [hi', true_and, hX] using
      TransposeBounds.gram_eq F ρ (P.freeze_pl _) hρ k.isLt i j
  have hpad (h : EuclideanSpace ℝ (Fin T)) : padHats h i = h (e i) :=
    dif_pos (i.isLt.trans k.isLt)
  have hb : ((F).stage ρ k).cross F k i = ∫ h, h (e i) * X k h ∂ν := by
    simpa only [if_pos hi', hpad, hX] using
      TransposeBounds.cross_eq F ρ (P.freeze_pl _) hρ k.isLt i
  calc
    -- Pair the pointwise fit with the input at i and distribute over the history.
    _ = ∫ h, ∑ j : Fin k, w j * (X (e i) h * X (e j) h) ∂ν := by
      refine integral_congr_ae (ae_of_all _ fun h => ?_)
      rw [feedback_dot_fit S ρ P hρ k h, mul_sum]
      refine sum_congr rfl fun j _ => ?_
      rw [mul_left_comm (w j) (X (e i) h) (X (e j) h)]
      simp only [w, ite_mul, zero_mul, a]
    _ = ∑ j : Fin k, ((F).stage ρ k).gram F k i j * a j := by
      rw [integral_finsetSum univ fun j _ => ((hm (e i)).integrable_mul (hm (e j))).const_mul (w j)]
      refine sum_congr rfl fun j _ => ?_
      rw [integral_const_mul, hG]
      by_cases hj : S.reverse k j
      · simpa only [w, if_pos hj] using mul_comm (a j) (∫ h, X (e i) h * X (e j) h ∂ν)
      · simp only [w, if_neg hj, zero_mul]
    -- The pseudoinverse solves the normal equation even for a singular Gram matrix.
    _ = (S.aspect ρ k)⁻¹ * ((F).stage ρ k).cross F k i :=
      congrFun ((F).coefVec_normal ρ (P.freeze_pl _) hρ k.isLt).1 i
    _ = _ := by rw [hb]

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
theorem cdc_plus_zdot_identification (P : FeedbackPLProgram S T L p) (hρ : ∀ c, 0 < ρ c)
    (hT : S.MomentPL T) :
    (((F).stage ρ T).hatCov T).PosSemidef ∧
    (∀ i j : Fin T, ((F).stage ρ T).hatCov T i j = if S.sameClass i j then
      S.hatScale ρ i * ∫ h, X i h * X j h ∂ν else 0) ∧
    iIndepFun (fun a : Fin S.M × Bool => fun h : EuclideanSpace ℝ (Fin T) =>
      fun i : {i : Fin T // (S.mat i, S.tr i) = a} => h i.val) ν ∧
    (∀ b (hb : b ≤ T), S.alpha ρ b = ∫ h, S.ψ b (fun j => S.alpha ρ j)
      (fun i => S.feedbackRow ρ T (S.momentClass b) h (Fin.castLE hb i)) ∂ν) ∧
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
    feedback_hat_indep S ρ P hρ, alpha_eq_feedback_expect S ρ P hρ hT, fun k => ⟨?_, feedback_dot_normal S ρ P hρ k,
      feedback_dot_unique S ρ P hρ k⟩⟩
  intro h
  have he := feedback_dot_fit S ρ P hρ k h
  unfold Spec.feedbackDot at he
  linarith

end TensorEngine.VardimReal
