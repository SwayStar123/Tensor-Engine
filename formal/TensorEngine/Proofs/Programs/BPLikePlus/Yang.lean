import Mathlib.Probability.Distributions.Gaussian.HasGaussianLaw.Independence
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
  let st := (F).stage ρ T
  -- Restrict the final row to the step that appended coordinate k.
  have hrow : (F).row st.coef (padHats h) T k =
      h k + ∑ i : Fin k, st.coef k i * st.input F k i (padHats h) := by
    calc
      _ = (F).row st.coef (padHats h) (k.val + 1) (Fin.last k.val) :=
        (F).row_castLE st.coef (padHats h) k.isLt (Fin.last k.val)
      _ = _ := by
        simp only [Spec.row, Fin.snoc_last, Stage.input, padHats, dif_pos k.isLt]
  change (if (F).outputClass k = S.outputClass k then (F).row st.coef (padHats h) T k else 0) - h k = _
  rw [if_pos (show (F).outputClass k = S.outputClass k from rfl), hrow, add_sub_cancel_left]
  refine Finset.sum_congr rfl fun i _ => ?_
  -- Later stages preserve the coefficients set by this step.
  have hc : st.coef k i = ((F).stage ρ k).coefVec F ρ k i := by
    calc
      _ = ((F).stage ρ (k.val + 1)).coef k i :=
        (F).stage_coef_of_le ρ k.isLt (Nat.lt_succ_self k.val) i
      _ = _ := by simp only [(F).stage_succ_coef ρ k k i, if_pos rfl, dif_pos i.isLt]
  rw [hc]
  by_cases hi : S.reverse k i
  · rw [if_pos hi, feedbackInput_eq_stage S ρ]
    -- Both row lengths give the same input on the prefix ending at i.
    rw [st.input_eq F i.isLt.le, st.input_eq F (i.isLt.trans k.isLt).le]
  · rw [if_neg hi, ((F).coefVec_normal ρ (P.freeze_pl _) hρ k.isLt).2 i hi, zero_mul]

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
  let x (i : Fin k) (h : EuclideanSpace ℝ (Fin T)) :=
    if S.reverse k i then X (Fin.castLE k.isLt.le i) h else 0
  let fit (c : Fin k → ℝ) (h : EuclideanSpace ℝ (Fin T)) := ∑ i, c i * x i h
  let b := ((F).stage ρ k).coefVec F ρ k
  have hYa : Y = fit a := by
    funext h
    simpa only [fit, x, mul_ite, mul_zero] using hY h
  have hDb : D k = fit b := by
    funext h
    simpa only [fit, b, x, mul_ite, mul_zero] using feedback_dot_fit S ρ P hρ k h
  -- Each active input is a pseudo-Lipschitz function of the final Gaussian hats.
  have hx (i : Fin k) : MemLp (x i) 2 ν := by
    by_cases hi : S.reverse k i
    · have hiT : i.val < T := i.isLt.trans k.isLt
      obtain ⟨_, _, hp⟩ := (F).exists_prefixPL_rowInput (P.freeze_pl _)
        ((F).stage ρ T).coef (le_refl T) hiT.le hiT
      refine (memLp_congr_ae (ae_of_all ν fun h => ?_)).mpr (hp.memLp_gaussian ν)
      simpa only [x, if_pos hi] using feedbackInput_eq_stage S ρ (Fin.castLE k.isLt.le i) h
    · simp only [x, if_neg hi]
      exact memLp_const (0 : ℝ)
  have hfit (c : Fin k → ℝ) : MemLp (fit c) 2 ν :=
    memLp_finsetSum univ fun i _ => (hx i).const_mul (c i)
  let err := fun h => fit a h - fit b h
  have herr : MemLp err 2 ν := (hfit a).sub (hfit b)
  -- Subtract the two normal equations on each reverse input.
  have horth (i : Fin k) : (∫ h, x i h * err h ∂ν) = 0 := by
    simp only [err, mul_sub]
    rw [integral_sub ((hx i).integrable_mul (hfit a)) ((hx i).integrable_mul (hfit b))]
    apply sub_eq_zero.mpr
    change (∫ h, x i h * fit a h ∂ν) = ∫ h, x i h * fit b h ∂ν
    by_cases hi : S.reverse k i
    · simpa only [x, if_pos hi, hYa, hDb] using
        (hn i hi).trans (feedback_dot_normal S ρ P hρ k i hi).symm
    · simp only [x, if_neg hi, zero_mul]
  -- Orthogonality extends by linearity to both fitted values.
  have horthFit (c : Fin k → ℝ) : (∫ h, fit c h * err h ∂ν) = 0 := calc
    _ = ∫ h, ∑ i, c i * (x i h * err h) ∂ν := by simp only [fit, Finset.sum_mul, mul_assoc]
    _ = ∑ i, ∫ h, c i * (x i h * err h) ∂ν :=
      integral_finsetSum univ fun i _ => ((hx i).integrable_mul herr).const_mul (c i)
    _ = 0 := by simp only [integral_const_mul, horth, mul_zero, Finset.sum_const_zero]
  have hsq : (∫ h, err h * err h ∂ν) = 0 := calc
    _ = ∫ h, fit a h * err h - fit b h * err h ∂ν :=
      integral_congr_ae (ae_of_all _ fun h => sub_mul (fit a h) (fit b h) (err h))
    _ = (∫ h, fit a h * err h ∂ν) - (∫ h, fit b h * err h ∂ν) :=
      integral_sub ((hfit a).integrable_mul herr) ((hfit b).integrable_mul herr)
    _ = 0 := by rw [horthFit a, horthFit b, sub_self]
  -- The integrable square vanishes almost everywhere.
  have hz := (integral_eq_zero_iff_of_nonneg (f := fun h => err h * err h)
    (fun h => mul_self_nonneg (err h)) (herr.integrable_mul herr)).mp hsq
  rw [hYa, hDb]
  filter_upwards [hz] with h hh
  change err h * err h = 0 at hh
  exact sub_eq_zero.mp (mul_self_eq_zero.mp hh)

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
