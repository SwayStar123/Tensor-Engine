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
  let row := S.feedbackRow ρ T (S.inputClass k) h
  let input (u : Fin k → ℝ) := S.σ k * S.φ k (fun b => S.alpha ρ b) u
  change input (fun j => row (Fin.castLE k.isLt.le j)) =
    input (fun j => if hj : j.val < T then row ⟨j.val, hj⟩ else 0)
  apply congrArg input
  -- Every coordinate read before k is in the final row, with the same input-class mask.
  funext j
  rw [dif_pos (lt_trans j.isLt k.isLt)]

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
  let μ : Fin b → ℝ := fun j => S.alpha ρ j
  let β (j : ℕ) := if j < b then S.alpha ρ j else 0
  let mask (z : Fin b → ℝ) (i : Fin b) := if (F).outputClass i = S.momentClass b then z i else 0
  let read (h : ℕ → ℝ) := S.ψ b μ (mask ((F).row ((F).stage ρ b).coef h b))
  have hF := P.freeze_pl (S.alpha ρ)
  -- At b = T the terminal moment hypothesis supplies continuity of the joint test.
  obtain ⟨Lψ, pψ, hp⟩ := FeedbackPLProgram.momentPL_le S P hT hb
  have hψ : Continuous fun x : (Fin b → ℝ) × (Fin b → ℝ) => S.ψ b x.1 x.2 :=
    (hp.continuous.comp (Fin.continuous_append b b)).congr fun x => by
      simp only [Function.comp, Fin.append_left, Fin.append_right]
  have hrow : Continuous fun h : EuclideanSpace ℝ (Fin b) =>
      mask ((F).row ((F).stage ρ b).coef (padHats h) b) :=
    continuous_pi fun i => continuous_if_const _ (fun _ => by
      obtain ⟨K, e, hi⟩ := (F).exists_prefixPL_row hF ((F).stage ρ b).coef hb i
      exact hi.continuous b) fun _ => continuous_const
  have hread : Continuous fun h : EuclideanSpace ℝ (Fin b) => read (padHats h) :=
    hψ.comp ((continuous_const (y := μ)).prodMk hrow)
  -- Equal hats below b give equal rows there, so the Gaussian prefix marginal applies.
  have hmarg := (F).expect_stage_of_le ρ hF hρ hb read (fun h h' hh =>
    congrArg (fun z => S.ψ b μ (mask z))
      ((F).row_congr (a := ((F).stage ρ b).coef) (fun _ _ _ => rfl) hh)) hread.aestronglyMeasurable
  calc
    S.alpha ρ b = (S.freeze β).realLimit ρ (S.momentClass b) (S.ψ b μ) := Spec.alpha.eq_1 S ρ b
    -- The truncated and full scalar assignments agree on every register used by this prefix.
    _ = (F).realLimit ρ (S.momentClass b) (S.ψ b μ) :=
      freeze_realLimit_congr S ρ (a := β) (b := S.alpha ρ) (k := b)
        (fun j hj => if_pos hj) (S.momentClass b) (S.ψ b μ)
    _ = ((F).stage ρ T).expect T read := hmarg.symm
    _ = _ := by
      change (∫ h, read (padHats h) ∂ν) = _
      refine integral_congr_ae (.of_forall fun h => ?_)
      -- Later stages retain the coefficients and row coordinates of the first b uses.
      have hcoef : (F).row ((F).stage ρ T).coef (padHats h) b =
          (F).row ((F).stage ρ b).coef (padHats h) b :=
        (F).row_congr (fun j hj l => (F).stage_coef_of_le ρ hb hj l) (fun _ _ => rfl)
      apply congrArg (S.ψ b μ)
      funext i
      simp only [mask, Spec.feedbackRow, Spec.realRow, (F).row_castLE _ _ hb i, hcoef]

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
