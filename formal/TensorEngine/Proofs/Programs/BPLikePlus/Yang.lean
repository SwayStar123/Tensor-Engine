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
  let row := S.feedbackRow ρ T (S.inputClass k) h
  let input (u : Fin k → ℝ) := S.σ k * S.φ k (fun b => S.alpha ρ b) u
  change input (fun j => row (Fin.castLE k.isLt.le j)) =
    input (fun j => if hj : j.val < T then row ⟨j.val, hj⟩ else 0)
  apply congrArg input
  -- Every coordinate read before k is in the final row, with the same input-class mask.
  funext j
  rw [dif_pos (lt_trans j.isLt k.isLt)]
  exact congrArg row (Fin.ext rfl)

/-- The frozen limit of a prefix reads scalar parameters strictly before the end of that prefix. -/
theorem freeze_realLimit_congr {a b : ℕ → ℝ} {k : ℕ} (hab : ∀ i < k, a i = b i)
    (c : C) (f : (Fin k → ℝ) → ℝ) :
    (S.freeze a).realLimit ρ c f = (S.freeze b).realLimit ρ c f := by
  -- A frozen nonlinearity at instruction i sees precisely the scalar tuple indexed by Fin i.
  have hinput {n i : ℕ} (hi : i ≤ k) (z : Fin n → ℝ) :
      (S.freeze a).rowInput z i = (S.freeze b).rowInput z i := by
    have he : (fun t : Fin i => a t.val) = fun t : Fin i => b t.val :=
      funext fun t => hab t (t.isLt.trans_le hi)
    change S.σ i * S.φ i (fun t : Fin i => a t) _ = S.σ i * S.φ i (fun t : Fin i => b t) _
    rw [he]
    -- Both scalar assignments use the same class-masked history.
    rfl
  -- With the coefficients fixed, snoc uses only inputs from the preceding row.
  have hrow (q : ℕ → ℕ → ℝ) (h : ℕ → ℝ) (n : ℕ) (hn : n ≤ k) :
      (S.freeze a).row q h n = (S.freeze b).row q h n := by
    induction n with
    | zero => rfl
    | succ n ih =>
      have hn' : n ≤ k := (Nat.le_succ n).trans hn
      have ht (i : Fin n) := hinput (i.isLt.le.trans hn') ((S.freeze b).row q h n)
      simp only [Spec.row, ih hn', ht]
  have hstage (n : ℕ) (hn : n ≤ k) : (S.freeze a).stage ρ n = (S.freeze b).stage ρ n := by
    induction n with
    | zero => rfl
    | succ n ih =>
      have hn' : n ≤ k := (Nat.le_succ n).trans hn
      let st := (S.freeze b).stage ρ n
      simp only [Spec.stage, ih hn']
      change st.step (S.freeze a) ρ n = st.step (S.freeze b) ρ n
      have hx (i : ℕ) (hi : i ≤ n) :
          st.input (S.freeze a) n i = st.input (S.freeze b) n i := by
        funext h
        rw [Stage.input, hrow st.coef h n hn']
        exact hinput (hi.trans hn') _
      -- The two fits use the same reverse Gram matrix and cross moments, including at singular stages.
      have hg : st.gram (S.freeze a) n = st.gram (S.freeze b) n := by
        ext i j
        simp only [Stage.gram, Matrix.of_apply, hx i i.isLt.le, hx j j.isLt.le]
        -- Freezing preserves the matrix label and orientation in the reverse mask.
        rfl
      have hb : st.cross (S.freeze a) n = st.cross (S.freeze b) n := by
        funext i
        simp only [Stage.cross, hx n le_rfl]
        rfl
      have hq : st.coefVec (S.freeze a) ρ n = st.coefVec (S.freeze b) ρ n := by
        simp only [Stage.coefVec, hg, hb]
        -- The aspect ratio depends only on the instruction's input and output classes.
        rfl
      unfold Stage.step
      apply congrArg₂ Stage.mk
      · funext i j
        by_cases hij : (i = n ∧ j ≤ n) ∨ (j = n ∧ i ≤ n)
        · obtain ⟨hi, hj⟩ : i ≤ n ∧ j ≤ n := by
            rcases hij with ⟨rfl, hj⟩ | ⟨rfl, hi⟩
            · exact ⟨le_rfl, hj⟩
            · exact ⟨hi, le_rfl⟩
          simp only [if_pos hij, hx i hi, hx j hj]
          -- The covariance mask and its fan-in scale use only the matrix metadata.
          rfl
        · simp only [if_neg hij]
      · funext i j
        simp only [hq]
  -- Both the Gaussian measure and the tested class row now agree pointwise.
  unfold Spec.realLimit
  rw [hstage k le_rfl]
  refine integral_congr_ae (ae_of_all _ fun h => ?_)
  apply congrArg f
  funext i
  -- The common output-class mask selects the same coordinate of the two prefix rows.
  change (if S.outputClass i = c then (S.freeze a).row ((S.freeze a).stage ρ k).coef (padHats h) k i else 0) =
    (if S.outputClass i = c then (S.freeze b).row ((S.freeze b).stage ρ k).coef (padHats h) k i else 0)
  rw [hstage k le_rfl, hrow _ _ k le_rfl]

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
      simp only [mask, Spec.feedbackRow, Spec.realRow, (F).row_castLE _ _ hb i, hcoef, Fin.val_castLE]

/-- ZHat [A:333] uses the original fan-in in both orientations. -/
theorem feedback_hat_cov (P : FeedbackPLProgram S T L p) (hρ : ∀ c, 0 < ρ c) (i j : Fin T) :
    ((F).stage ρ T).hatCov T i j = if S.sameClass i j then
      S.hatScale ρ i * ∫ h, X i h * X j h ∂ν else 0 := by
  -- Apply the covariance recursion at the full horizon with the scalar limits frozen.
  have hcov := (F).stage_cov_eq ρ (P.freeze_pl (S.alpha ρ)) hρ (le_refl T) i.isLt j.isLt
  -- Both input histories lie inside the final row, so only the class masks remain.
  have hlt (k : Fin T) (t : Fin k) : t.val < T := t.isLt.trans k.isLt
  simp only [Stage.expect, Stage.input, Spec.rowInput, hlt i, hlt j, ↓reduceDIte] at hcov
  exact hcov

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
  -- Read the appended coordinate using its inputs in the final row.
  have hrow : (F).row st.coef (padHats h) T k =
      padHats h k + ∑ i : Fin k, st.coef k i * (F).rowInput ((F).row st.coef (padHats h) T) i :=
    TransposeBounds.row_entry F st.coef (padHats h) k.isLt
  have hhat : padHats h k = h k := dite_eq_left k.isLt
  change (if (F).outputClass k = S.outputClass k then (F).row st.coef (padHats h) T k else 0) - h k = _
  rw [if_pos (show (F).outputClass k = S.outputClass k from rfl), hrow, hhat, add_sub_cancel_left]
  refine Finset.sum_congr rfl fun i _ => ?_
  -- Later stages preserve the coefficients set by this step.
  have hc : st.coef k i = ((F).stage ρ k).coefVec F ρ k i := by
    calc
      _ = ((F).stage ρ (k.val + 1)).coef k i :=
        (F).stage_coef_of_le ρ k.isLt (Nat.lt_succ_self k.val) i
      _ = _ := by
        rw [(F).stage_succ_coef ρ k k i, ite_eq_left rfl, dite_eq_left i.isLt]
  rw [hc]
  by_cases hi : S.reverse k i
  · rw [if_pos hi]
    -- Embedding i into the final horizon preserves its instruction number.
    apply congrArg (fun u : ℝ => ((F).stage ρ k).coefVec F ρ k i * u)
    simpa only [Stage.input, Fin.val_castLE, st] using
      (feedbackInput_eq_stage S ρ (Fin.castLE k.isLt.le i) h).symm
  · rw [if_neg hi, ((F).coefVec_normal ρ (P.freeze_pl _) hρ k.isLt).2 i hi, zero_mul]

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
    have hg := TransposeBounds.gram_eq F ρ (P.freeze_pl _) hρ k.isLt i j
    simp only [hi', true_and] at hg
    -- The frozen reverse mask is the original mask, and the embedded indices have the same values.
    simp only [hX, e, Fin.val_castLE]
    exact hg
  have hpad (h : EuclideanSpace ℝ (Fin T)) : padHats h i = h (e i) :=
    dif_pos (i.isLt.trans k.isLt)
  have hb : ((F).stage ρ k).cross F k i = ∫ h, h (e i) * X k h ∂ν := by
    simpa only [if_pos hi', hpad, hX] using
      TransposeBounds.cross_eq F ρ (P.freeze_pl _) hρ k.isLt i
  calc
    -- Pair the pointwise fit with the input at i and distribute over the history.
    _ = ∫ h, ∑ j : Fin k, w j * (X (e i) h * X (e j) h) ∂ν := by
      refine integral_congr_ae (ae_of_all _ fun h => ?_)
      change X (e i) h * D k h = ∑ j : Fin k, w j * (X (e i) h * X (e j) h)
      -- Move the reverse mask onto the coefficient before distributing the product.
      have hfit : D k h = ∑ j : Fin k, w j * X (e j) h := by
        simpa only [w, ite_mul, zero_mul, a, e] using feedback_dot_fit S ρ P hρ k h
      rw [hfit, mul_sum]
      refine sum_congr rfl fun j _ => ?_
      exact mul_left_comm (X (e i) h) (w j) (X (e j) h)
    -- Each pair of L² inputs has an integrable product, so the sum can leave the integral.
    _ = ∑ j : Fin k, ∫ h, w j * (X (e i) h * X (e j) h) ∂ν :=
      integral_finsetSum (f := fun j h => w j * (X (e i) h * X (e j) h)) univ
        fun j _ => ((hm (e i)).integrable_mul (hm (e j))).const_mul (w j)
    _ = ∑ j : Fin k, ((F).stage ρ k).gram F k i j * a j := by
      refine sum_congr rfl fun j _ => ?_
      change (∫ h, w j * (X (e i) h * X (e j) h) ∂ν) = ((F).stage ρ k).gram F k i j * a j
      rw [integral_const_mul, hG j]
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
      -- The prefix embedding selects instruction i in the final stage.
      simpa only [x, if_pos hi, Stage.input, Fin.val_castLE] using
        feedbackInput_eq_stage S ρ (Fin.castLE k.isLt.le i) h
    · simp only [x, if_neg hi]
      exact memLp_const (0 : ℝ)
  have hfit (c : Fin k → ℝ) : MemLp (fit c) 2 ν :=
    memLp_finsetSum univ fun i _ => (hx i).const_mul (c i)
  let err := fun h => fit a h - fit b h
  have herr : MemLp err 2 ν := (hfit a).sub (hfit b)
  -- Subtract the two normal equations on each reverse input.
  have horth (i : Fin k) : (∫ h, x i h * err h ∂ν) = 0 := by
    simp only [err, mul_sub]
    -- Specify both pointwise products in the integral subtraction rule.
    rw [integral_sub (f := fun h => x i h * fit a h) (g := fun h => x i h * fit b h)
      ((hx i).integrable_mul (hfit a)) ((hx i).integrable_mul (hfit b))]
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
