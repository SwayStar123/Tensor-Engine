/- The ordered sandwich for the limit row map of `VardimReal.Spec.stage` (the real-ratio recursion whose class averages
   `cdc_master_real_ratios` / `netsor_master_vardim_real_pl` prove are the width limit). It reaches no engine graph:
   no shipped graph is moment-free with all classes growing. For a transposed use k of matrix w whose earlier
   transposed uses of w all follow its earlier forward uses, in L² of the limit hats: Z_k = H + r Σ_t ⟪ξ_t, X⟫ dir_t,
   H the use's hat, r = fan_out / fan_in its hat scale, ξ an orthonormal basis of the span of w's forward hats, dir
   orthonormal in the span of their inputs, H ⟂ dir and ‖H‖² = r ‖X‖²; so `sandwich` gives
   r E X² ≤ E Z² ≤ r (1 + r) E X². -/
import Mathlib.Probability.Independence.Integration
import TensorEngine.Proofs.TransposeBounds.Core
import TensorEngine.Proofs.TransposeBounds.Link
import TensorEngine.Proofs.VardimReal.RealRecursionLaw
import TensorEngine.Proofs.VardimReal.L2Tendsto

open MeasureTheory ProbabilityTheory Finset Submodule
open scoped RealInnerProductSpace Matrix

noncomputable section

namespace TensorEngine.TransposeBounds

open VardimReal

/-! ### Centred Gaussian vectors -/

section Gaussian

variable {m : ℕ} {A : Matrix (Fin m) (Fin m) ℝ}

lemma memLp_coord (j : Fin m) : MemLp (fun ω : EuclideanSpace ℝ (Fin m) => ω j) 2 (multivariateGaussian 0 A) :=
  IsGaussian.memLp_dual _ (EuclideanSpace.proj j) 2 (by norm_num)

lemma integral_coord (j : Fin m) : ∫ ω, ω j ∂multivariateGaussian 0 A = 0 := by
  have := (EuclideanSpace.proj (𝕜 := ℝ) j).integral_comp_comm
    (IsGaussian.integrable_id (μ := multivariateGaussian (0 : EuclideanSpace ℝ (Fin m)) A))
  simpa using this

lemma integral_coord_mul (hA : A.PosSemidef) (i j : Fin m) :
    ∫ ω, ω i * ω j ∂multivariateGaussian 0 A = A i j := by
  have h := covariance_eval_multivariateGaussian (μ := 0) hA i j
  rw [covariance_eq_sub (memLp_coord i) (memLp_coord j), integral_coord, integral_coord, mul_zero, sub_zero] at h
  exact h

/-- A coordinate uncorrelated with the first i is orthogonal to every function of them. -/
lemma integral_coord_mul_prefix (hA : A.PosSemidef) {i : ℕ} (hi : i ≤ m) (k : Fin m)
    (hk : ∀ j : Fin m, (j : ℕ) < i → A j k = 0) {K : ℝ} {e : ℕ} {F : (ℕ → ℝ) → ℝ} (hF : PrefixPL i K e F) :
    ∫ ω, ω k * F (padHats ω) ∂multivariateGaussian 0 A = 0 := by
  set μ := multivariateGaussian (0 : EuclideanSpace ℝ (Fin m)) A
  set L : EuclideanSpace ℝ (Fin m) →L[ℝ] (Fin i → ℝ) × (Fin 1 → ℝ) :=
    (ContinuousLinearMap.pi fun j : Fin i => EuclideanSpace.proj (Fin.castLE hi j)).prod
      (ContinuousLinearMap.pi fun _ : Fin 1 => EuclideanSpace.proj k)
  have hL : HasGaussianLaw (fun ω => (fun j : Fin i => ω (Fin.castLE hi j), fun _ : Fin 1 => ω k)) μ :=
    IsGaussian.hasGaussianLaw_id.map_fun L
  have hind := hL.indepFun_of_covariance_eval (Y := fun (_ : Fin 1) (ω : EuclideanSpace ℝ (Fin m)) => ω k)
    (X := fun (j : Fin i) (ω : EuclideanSpace ℝ (Fin m)) => ω (Fin.castLE hi j))
    fun j _ => by rw [covariance_eval_multivariateGaussian hA]; exact hk _ j.isLt
  set G : (Fin i → ℝ) → ℝ := fun u => F (padHats (WithLp.toLp 2 u))
  have hG : Continuous G := (hF.continuous i).comp (PiLp.continuous_toLp 2 _)
  have hcomp := (hind.comp (φ := G) (ψ := fun y : Fin 1 → ℝ => y 0) hG.measurable
    (by fun_prop : Measurable fun y : Fin 1 → ℝ => y 0)).symm
  have hFG : ∀ ω : EuclideanSpace ℝ (Fin m), F (padHats ω) = G fun j => ω (Fin.castLE hi j) := fun ω =>
    hF.eq_of_agree fun s hs => by simp [padHats, hs, hs.trans_le hi]
  have h := hcomp.integral_fun_mul_eq_mul_integral (by fun_prop)
    ((hG.comp (by fun_prop : Continuous fun ω : EuclideanSpace ℝ (Fin m) => fun j : Fin i =>
      ω (Fin.castLE hi j))).aestronglyMeasurable)
  simp only [Function.comp_def] at h
  simp_rw [hFG]
  rw [h, integral_coord, zero_mul]

end Gaussian

/-! ### The real-ratio recursion -/

section Recursion

variable {C : Type} [DecidableEq C] (S : Spec C) (ρ : C → ℝ)

/-- The input of instruction i read from the rows of a stage k ≥ i is its input in the rows of any later stage. -/
lemma input_stage {k T i : ℕ} (hk : k ≤ T) (hik : i ≤ k) (h : ℕ → ℝ) :
    S.rowInput (S.row (S.stage ρ k).coef h k) i = S.rowInput (S.row (S.stage ρ T).coef h T) i := by
  rw [S.rowInput_row_of_le _ _ hik, S.rowInput_row_of_le _ _ (hik.trans hk),
    S.row_congr (a' := (S.stage ρ T).coef) (h' := h)
      (fun i' hi' j => (S.stage_coef_of_le ρ hk (by omega) j).symm) (fun _ _ => rfl)]

/-- Row entry k is its hat plus Σ_(i<k) a_ki X_i. -/
lemma row_entry (a : ℕ → ℕ → ℝ) (h : ℕ → ℝ) {k T : ℕ} (hk : k < T) :
    S.row a h T ⟨k, hk⟩ = h k + ∑ i : Fin k, a k i * S.rowInput (S.row a h T) i := by
  have := S.row_castLE a h (k := k + 1) (k' := T) (Nat.succ_le_of_lt hk) (Fin.last k)
  rw [show Fin.castLE (Nat.succ_le_of_lt hk) (Fin.last k) = ⟨k, hk⟩ from rfl] at this
  rw [this, Spec.row, Fin.snoc_last]
  congr 1
  refine sum_congr rfl fun i _ => ?_
  rw [S.rowInput_row_of_le a h i.isLt.le, S.rowInput_row_of_le a h (i.isLt.trans hk).le]

variable {T : ℕ} {L : ℝ} {p : ℕ} (P : PLProgram S T L p) (hρ : ∀ c, 0 < ρ c)
include P

lemma memLp_input {i : ℕ} (hi : i < T) : MemLp (fun ω => S.rowInput (S.row (S.stage ρ T).coef (padHats ω) T) i) 2
    (multivariateGaussian 0 ((S.stage ρ T).hatCov T)) := by
  obtain ⟨K, e, hF⟩ := S.exists_prefixPL_rowInput P (S.stage ρ T).coef (k := T) (i := i) le_rfl hi.le hi
  exact hF.memLp_gaussian _

omit P in
lemma memLp_hat {i : ℕ} (hi : i < T) :
    MemLp (fun ω => padHats ω i) 2 (multivariateGaussian 0 ((S.stage ρ T).hatCov T)) :=
  (prefixPL_coord hi).memLp_gaussian _

include hρ

lemma expect_eq {k : ℕ} (hk : k ≤ T) (f : (ℕ → ℝ) → ℝ) (hf : ∀ h h', (∀ i < k, h i = h' i) → f h = f h')
    (hc : Continuous fun v : EuclideanSpace ℝ (Fin k) => f (padHats v)) :
    (S.stage ρ k).expect k f = ∫ ω, f (padHats ω) ∂multivariateGaussian 0 ((S.stage ρ T).hatCov T) :=
  (S.expect_stage_of_le ρ P hρ hk f hf hc.aestronglyMeasurable).symm

/-- The Gram entries of the reverse history of use k, in L² of the limit hats. -/
lemma gram_eq {k : ℕ} (hk : k < T) (i j : Fin k) :
    (S.stage ρ k).gram S k i j = if S.reverse k i ∧ S.reverse k j then
      ∫ ω, S.rowInput (S.row (S.stage ρ T).coef (padHats ω) T) i *
        S.rowInput (S.row (S.stage ρ T).coef (padHats ω) T) j ∂multivariateGaussian 0 ((S.stage ρ T).hatCov T)
      else 0 := by
  simp only [Stage.gram, Matrix.of_apply]
  split_ifs
  · obtain ⟨Ki, ei, hi⟩ := S.exists_prefixPL_rowInput P (S.stage ρ k).coef hk.le i.isLt.le (i.isLt.trans hk)
    obtain ⟨Kj, ej, hj⟩ := S.exists_prefixPL_rowInput P (S.stage ρ k).coef hk.le j.isLt.le (j.isLt.trans hk)
    rw [expect_eq S ρ P hρ hk.le _ (fun h h' hh => by simp only [Stage.input, hi.eq_of_agree hh, hj.eq_of_agree hh])
      ((hi.continuous k).mul (hj.continuous k))]
    simp only [Stage.input, input_stage S ρ hk.le i.isLt.le, input_stage S ρ hk.le j.isLt.le]
  · rfl

/-- The cross moments of use k with its reverse hats, in L² of the limit hats. -/
lemma cross_eq {k : ℕ} (hk : k < T) (i : Fin k) :
    (S.stage ρ k).cross S k i = if S.reverse k i then
      ∫ ω, padHats ω i * S.rowInput (S.row (S.stage ρ T).coef (padHats ω) T) k
        ∂multivariateGaussian 0 ((S.stage ρ T).hatCov T) else 0 := by
  simp only [Stage.cross]
  split_ifs
  · obtain ⟨K, e, hX⟩ := S.exists_prefixPL_rowInput P (S.stage ρ k).coef hk.le le_rfl hk
    rw [expect_eq S ρ P hρ hk.le _
      (fun h h' hh => by simp only [Stage.input, hX.eq_of_agree hh, hh i i.isLt])
      (((prefixPL_coord i.isLt).continuous k).mul (hX.continuous k))]
    simp only [Stage.input, input_stage S ρ hk.le le_rfl]
  · rfl

/-- The hat covariance: t_i E[X_i X_j] within an oriented class, 0 across. -/
lemma hat_inner {i j : ℕ} (hi : i < T) (hj : j < T) :
    ∫ ω, padHats ω i * padHats ω j ∂multivariateGaussian 0 ((S.stage ρ T).hatCov T) =
      if S.sameClass i j then S.hatScale ρ i *
        ∫ ω, S.rowInput (S.row (S.stage ρ T).coef (padHats ω) T) i *
          S.rowInput (S.row (S.stage ρ T).coef (padHats ω) T) j ∂multivariateGaussian 0 ((S.stage ρ T).hatCov T)
      else 0 := by
  have hpad : ∀ (ω : EuclideanSpace ℝ (Fin T)) (l : ℕ) (hl : l < T), padHats ω l = ω ⟨l, hl⟩ := fun ω l hl => by
    simp [padHats, hl]
  simp_rw [hpad _ i hi, hpad _ j hj]
  rw [integral_coord_mul (S.stage_posSemidef ρ P hρ le_rfl)]
  simp only [Stage.hatCov, Matrix.of_apply]
  rw [S.cov_eq ρ (m := max i j) (by omega) (le_max_left _ _) (le_max_right _ _) (by omega)]
  split_ifs
  · obtain ⟨Ki, ei, hXi⟩ := S.exists_prefixPL_rowInput P (S.stage ρ T).coef (k := i) (i := i) hi.le le_rfl hi
    obtain ⟨Kj, ej, hXj⟩ := S.exists_prefixPL_rowInput P (S.stage ρ T).coef (k := j) (i := j) hj.le le_rfl hj
    rw [expect_eq S ρ P hρ (k := max i j) (by omega) _
      (fun h h' hh => by
        rw [hXi.eq_of_agree fun s hs => hh s (by omega), hXj.eq_of_agree fun s hs => hh s (by omega)])
      ((hXi.continuous _).mul (hXj.continuous _))]
    simp only [← S.rowInput_row_of_le _ _ hi.le, ← S.rowInput_row_of_le _ _ hj.le]
    rfl
  · rfl

/-- A hat is orthogonal to every input computed before the first use of its oriented class. -/
lemma hat_perp_input {k i : ℕ} (hk : k < T) (hik : i < k) (hcl : ∀ j < i, ¬ S.sameClass j k) :
    ∫ ω, padHats ω k * S.rowInput (S.row (S.stage ρ T).coef (padHats ω) T) i
      ∂multivariateGaussian 0 ((S.stage ρ T).hatCov T) = 0 := by
  obtain ⟨K, e, hX⟩ := S.exists_prefixPL_rowInput P (S.stage ρ T).coef (k := i) (i := i) (hik.trans hk).le le_rfl
    (hik.trans hk)
  have hpad : ∀ ω : EuclideanSpace ℝ (Fin T), padHats ω k = ω ⟨k, hk⟩ := fun ω => by simp [padHats, hk]
  simp_rw [hpad, S.rowInput_row_of_le _ _ (hik.trans hk).le]
  refine integral_coord_mul_prefix (S.stage_posSemidef ρ P hρ le_rfl) (hik.trans hk).le ⟨k, hk⟩
    (fun j hj => ?_) hX
  simp only [Stage.hatCov, Matrix.of_apply]
  rw [S.cov_eq ρ (m := k) hk (by omega) le_rfl (Or.inr rfl)]
  simp [hcl j hj]

end Recursion

/-! ### The sandwich for the recursion's map -/

section Sandwich

variable {C : Type} [DecidableEq C] (S : Spec C) (ρ : C → ℝ)

/-- The law of the limit hats of the first T instructions (`Spec.realLimit`'s measure). -/
abbrev hatLaw (T : ℕ) : Measure (EuclideanSpace ℝ (Fin T)) :=
  multivariateGaussian 0 ((S.stage ρ T).hatCov T)

lemma norm_sq_toLp {Ω : Type*} [MeasurableSpace Ω] {μ : Measure Ω} {f : Ω → ℝ} (hf : MemLp f 2 μ) :
    ‖hf.toLp f‖ ^ 2 = ∫ ω, f ω ^ 2 ∂μ := by
  rw [← real_inner_self_eq_norm_sq, inner_toLp hf hf]
  simp only [sq]

/-- An input read from its class's limit row is the input of the full row. -/
lemma rowInput_realRow {T : ℕ} (i : ℕ) (ω : EuclideanSpace ℝ (Fin T)) :
    S.rowInput (S.realRow ρ T (S.inputClass i) ω) i = S.rowInput (S.row (S.stage ρ T).coef (padHats ω) T) i := by
  simp only [Spec.rowInput, Spec.realRow]
  congr 2
  funext t
  split_ifs <;> simp_all

/-- **The ordered sandwich for the limit row map.** A transposed use k (fan_out / fan_in = r = `hatScale k`) of a
matrix whose transposed uses before k all follow its forward uses before k: in L² of the limit hats its row is
Z = H + r Σ_t ⟪ξ_t, X⟫ dir_t with the hypotheses of `sandwich`, hence r E X² ≤ E Z² ≤ r (1 + r) E X². -/
theorem sandwich_limit {T : ℕ} {L : ℝ} {p : ℕ} (P : PLProgram S T L p) (hρ : ∀ c, 0 < ρ c) {k : ℕ} (hk : k < T)
    (htr : S.tr k = true)
    (hord : ∀ i j, i < j → j < k → S.mat i = S.mat k → S.mat j = S.mat k → S.tr i = true → S.tr j = true) :
    ∃ (d : ℕ) (ξ dir : Fin d → Lp ℝ 2 (hatLaw S ρ T)) (Z H X : Lp ℝ 2 (hatLaw S ρ T)),
      Z =ᵐ[hatLaw S ρ T] (fun ω => S.realRow ρ T (S.outputClass k) ω ⟨k, hk⟩) ∧
      H =ᵐ[hatLaw S ρ T] (fun ω => padHats ω k) ∧
      X =ᵐ[hatLaw S ρ T] (fun ω => S.rowInput (S.realRow ρ T (S.inputClass k) ω) k) ∧
      span ℝ (Set.range ξ) = span ℝ {F : Lp ℝ 2 (hatLaw S ρ T) | ∃ i < k, S.mat i = S.mat k ∧ S.tr i = false ∧
        F =ᵐ[hatLaw S ρ T] fun ω => padHats ω i} ∧
      (∀ t, dir t ∈ span ℝ {F : Lp ℝ 2 (hatLaw S ρ T) | ∃ i < k, S.mat i = S.mat k ∧ S.tr i = false ∧
        F =ᵐ[hatLaw S ρ T] fun ω => S.rowInput (S.realRow ρ T (S.inputClass i) ω) i}) ∧
      Orthonormal ℝ ξ ∧ Orthonormal ℝ dir ∧ (∀ t, ⟪H, dir t⟫ = 0) ∧
      ‖H‖ ^ 2 = S.hatScale ρ k * ‖X‖ ^ 2 ∧
      Z = H + S.hatScale ρ k • ∑ t, ⟪ξ t, X⟫ • dir t ∧
      S.realLimit ρ (S.outputClass k) (fun u => u ⟨k, hk⟩ ^ 2) =
        S.hatScale ρ k * S.realLimit ρ (S.inputClass k) (fun u : Fin T → ℝ => S.rowInput u k ^ 2) +
          S.hatScale ρ k ^ 2 * ∑ t, ⟪ξ t, X⟫ ^ 2 ∧
      S.hatScale ρ k * S.realLimit ρ (S.inputClass k) (fun u : Fin T → ℝ => S.rowInput u k ^ 2) ≤
        S.realLimit ρ (S.outputClass k) (fun u => u ⟨k, hk⟩ ^ 2) ∧
      S.realLimit ρ (S.outputClass k) (fun u => u ⟨k, hk⟩ ^ 2) ≤
        S.hatScale ρ k * (1 + S.hatScale ρ k) *
          S.realLimit ρ (S.inputClass k) (fun u : Fin T → ℝ => S.rowInput u k ^ 2) := by
  set μ := hatLaw S ρ T
  set a := (S.stage ρ T).coef
  set r := S.hatScale ρ k
  set inp : ℕ → EuclideanSpace ℝ (Fin T) → ℝ := fun i ω => S.rowInput (S.row a (padHats ω) T) i
  have hX : ∀ i : Fin k, MemLp (inp i) 2 μ := fun i => memLp_input S ρ P (i.isLt.trans hk)
  have hH : ∀ i : Fin k, MemLp (fun ω => padHats ω i) 2 μ := fun i => memLp_hat S ρ (i.isLt.trans hk)
  have hXk : MemLp (inp k) 2 μ := memLp_input S ρ P hk
  have hHk : MemLp (fun ω => padHats ω k) 2 μ := memLp_hat S ρ hk
  obtain ⟨Kz, ez, hZF⟩ := S.exists_prefixPL_row P a le_rfl ⟨k, hk⟩
  have hZk : MemLp (fun ω => S.row a (padHats ω) T ⟨k, hk⟩) 2 μ := hZF.memLp_gaussian μ
  set Xl := hXk.toLp (inp k)
  set Hl := hHk.toLp _
  set Zl := hZk.toLp _
  -- the reverse history of k: the forward uses of its matrix before k
  have hrev : ∀ i : ℕ, S.reverse k i ↔ S.mat i = S.mat k ∧ S.tr i = false := fun i => by
    simp [Spec.reverse, htr]
  set g : Fin k → Lp ℝ 2 μ := fun i => if S.reverse k i then (hH i).toLp _ else 0
  set x : Fin k → Lp ℝ 2 μ := fun i => if S.reverse k i then (hX i).toLp _ else 0
  have hgram : ∀ i j, ⟪g i, g j⟫ = ⟪x i, x j⟫ := fun i j => by
    by_cases hi : S.reverse k i <;> by_cases hj : S.reverse k j <;>
      simp only [g, x, hi, hj, ite_true, ite_false, inner_zero_left, inner_zero_right]
    rw [inner_toLp, inner_toLp, hat_inner S ρ P hρ (i.isLt.trans hk) (j.isLt.trans hk)]
    have hc : S.sameClass i j := ⟨((hrev i).1 hi).1.trans ((hrev j).1 hj).1.symm,
      ((hrev i).1 hi).2.trans ((hrev j).1 hj).2.symm⟩
    have h1 : S.hatScale ρ i = 1 := by
      simp only [Spec.hatScale, Spec.inputClass, ((hrev i).1 hi).2]
      exact div_self (hρ _).ne'
    simp only [hc, h1, ite_true, one_mul]
    rfl
  obtain ⟨d, ξ, dir, hξ, hdir, hspan, hdirx, hreg⟩ := regression_eq_gramSchmidt g x Xl hgram
  -- the recursion's Gram matrix and cross moments are those of g, x
  have hG : (Matrix.of fun i j => ⟪x i, x j⟫) = (S.stage ρ k).gram S k := by
    ext i j
    rw [gram_eq S ρ P hρ hk]
    by_cases hi : S.reverse k i <;> by_cases hj : S.reverse k j <;> simp [x, hi, hj, inner_toLp]
    all_goals rfl
  have hb : (fun i => ⟪g i, Xl⟫) = (S.stage ρ k).cross S k := by
    funext i
    rw [cross_eq S ρ P hρ hk]
    by_cases hi : S.reverse k i <;> simp [g, hi, Xl, inner_toLp]
    rfl
  have hGsa : IsSelfAdjoint (Matrix.of fun i j => ⟪x i, x j⟫) := by
    ext i j
    simp [Matrix.star_apply, real_inner_comm]
  set c := cfc (·⁻¹ : ℝ → ℝ) (Matrix.of fun i j => ⟪x i, x j⟫) *ᵥ fun i => ⟪g i, Xl⟫
  have hc0 : ∀ i : Fin k, ¬ S.reverse k i → c i = 0 := fun i hi =>
    VardimReal.cfc_inv_mulVec_eq_zero hGsa (fun j => by simp [x, hi]) _
  have hasp : (S.aspect ρ k)⁻¹ = r := by
    simp [Spec.aspect, Spec.hatScale, r, Spec.inputClass, Spec.outputClass, htr]
  have hcoef : ∀ i : Fin k, a k i = r * c i := fun i => by
    show (S.stage ρ T).coef k i = _
    rw [S.stage_coef_of_le ρ (Nat.succ_le_of_lt hk) (Nat.lt_succ_self k)]
    simp only [Spec.stage, Stage.step, ite_true, i.isLt, dite_true, Stage.coefVec, ← hG, ← hb, hasp]
    rfl
  -- the row is H + Σ_(i<k) a_ki X_i = H + r Σ_t ⟪ξ_t, X⟫ dir_t
  have hZeq : Zl = Hl + ∑ i : Fin k, a k i • (hX i).toLp (inp i) := by
    refine Lp.ext ?_
    filter_upwards [hZk.coeFn_toLp, Lp.coeFn_add Hl (∑ i : Fin k, a k i • (hX i).toLp (inp i)), hHk.coeFn_toLp,
      coeFn_sum_smul_toLp univ (fun i : Fin k => a k i) hX] with ω h1 h2 h3 h4
    rw [h1, h2, Pi.add_apply, h3, h4]
    exact row_entry S a (padHats ω) hk
  have hsum : ∑ i : Fin k, a k i • (hX i).toLp (inp i) = r • ∑ i, c i • x i := by
    rw [smul_sum]
    refine sum_congr rfl fun i _ => ?_
    rw [hcoef, mul_smul]
    by_cases hi : S.reverse k i
    · simp [x, hi]
    · simp [x, hi, hc0 i hi]
  have hZ' : Zl = Hl + r • ∑ t, ⟪ξ t, Xl⟫ • dir t := by rw [hZeq, hsum, hreg]
  -- H is orthogonal to the forward inputs, hence to every dir_t
  have hperp : ∀ t, ⟪Hl, dir t⟫ = 0 := fun t => by
    obtain ⟨β, hβ⟩ := (Submodule.mem_span_range_iff_exists_fun ℝ).1 (hdirx t)
    rw [← hβ, inner_sum]
    refine sum_eq_zero fun i _ => ?_
    rw [real_inner_smul_right]
    by_cases hi : S.reverse k i
    · obtain ⟨hm, hf⟩ := (hrev i).1 hi
      have hcl : ∀ j < (i : ℕ), ¬ S.sameClass j k := fun j hj hjk => by
        have := hord j i hj i.isLt hjk.1 hm (hjk.2.trans htr)
        simp [hf] at this
      simp only [x, hi, ite_true]
      rw [inner_toLp, hat_perp_input S ρ P hρ hk i.isLt hcl, mul_zero]
    · simp [x, hi]
  have hHn : ‖Hl‖ ^ 2 = r * ‖Xl‖ ^ 2 := by
    rw [norm_sq_toLp, norm_sq_toLp]
    simp_rw [sq]
    rw [hat_inner S ρ P hρ hk hk]
    simp only [show S.sameClass k k from ⟨rfl, rfl⟩, ite_true]
    rfl
  -- the spans
  have hspanH : span ℝ (Set.range g) = span ℝ {F : Lp ℝ 2 μ | ∃ i < k, S.mat i = S.mat k ∧ S.tr i = false ∧
      F =ᵐ[μ] fun ω => padHats ω i} := by
    refine le_antisymm (span_le.2 ?_) (span_le.2 ?_)
    · rintro _ ⟨i, rfl⟩
      by_cases hi : S.reverse k i
      · simp only [g, hi, ite_true]
        exact subset_span ⟨i, i.isLt, ((hrev i).1 hi).1, ((hrev i).1 hi).2, (hH i).coeFn_toLp⟩
      · simp only [g, hi, ite_false]
        exact zero_mem _
    · rintro F ⟨i, hi, hm, hf, hF⟩
      have hr : S.reverse k (⟨i, hi⟩ : Fin k) := (hrev i).2 ⟨hm, hf⟩
      refine subset_span ⟨⟨i, hi⟩, ?_⟩
      simp only [g, hr, ite_true]
      exact Lp.ext ((hH ⟨i, hi⟩).coeFn_toLp.trans hF.symm)
  have hspanX : span ℝ (Set.range x) ≤ span ℝ {F : Lp ℝ 2 μ | ∃ i < k, S.mat i = S.mat k ∧ S.tr i = false ∧
      F =ᵐ[μ] fun ω => S.rowInput (S.realRow ρ T (S.inputClass i) ω) i} := by
    refine span_le.2 ?_
    rintro _ ⟨i, rfl⟩
    by_cases hi : S.reverse k i
    · simp only [x, hi, ite_true]
      refine subset_span ⟨i, i.isLt, ((hrev i).1 hi).1, ((hrev i).1 hi).2, ?_⟩
      filter_upwards [(hX i).coeFn_toLp] with ω hω
      rw [hω, rowInput_realRow]
    · simp only [x, hi, ite_false]
      exact zero_mem _
  -- the realLimit forms of E Z² and E X²
  have hZ2 : S.realLimit ρ (S.outputClass k) (fun u => u ⟨k, hk⟩ ^ 2) = ‖Zl‖ ^ 2 := by
    rw [norm_sq_toLp]
    simp [Spec.realLimit, Spec.realRow, a, μ]
  have hX2 : S.realLimit ρ (S.inputClass k) (fun u : Fin T → ℝ => S.rowInput u k ^ 2) = ‖Xl‖ ^ 2 := by
    rw [norm_sq_toLp]
    simp only [Spec.realLimit, rowInput_realRow]
    rfl
  obtain ⟨hE, -, hlo, hup, -⟩ := sandwich ξ dir Xl Hl r hξ hdir hperp hHn
  rw [← hZ'] at hE hlo hup
  refine ⟨d, ξ, dir, Zl, Hl, Xl, ?_, hHk.coeFn_toLp, ?_, hspan.trans hspanH, fun t => hspanX (hdirx t), hξ, hdir,
    hperp, hHn, hZ', ?_, ?_, ?_⟩
  · filter_upwards [hZk.coeFn_toLp] with ω hω
    simp only [Spec.realRow, ite_true]
    exact hω
  · filter_upwards [hXk.coeFn_toLp] with ω hω
    rw [hω, rowInput_realRow]
  · rw [hZ2, hX2]
    exact hE
  · rw [hZ2, hX2]
    exact hlo
  · rw [hZ2, hX2]
    exact hup

end Sandwich

end TensorEngine.TransposeBounds
