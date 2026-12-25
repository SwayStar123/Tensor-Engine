/- Proofs of the generated claim statements of area UpdateNorms (`TensorEngine/Generated/UpdateNorms.lean`, generated
   from `tensor_engine/claims/update_norms.py`). One `<claim>_identity_holds` (and `<claim>_scaling_holds` when the
   claim has an exponent reading) per claim. Helper names carry the prefix `un` (the root file imports every area). -/
import Mathlib.Analysis.Real.Sqrt
import Mathlib.Basic.Real.Sign
import Mathlib.Probability.Moments.Basic
import Mathlib.Algebra.BigOperators.Ring.Finset
import TensorEngine.Generated.UpdateNorms

open MeasureTheory ProbabilityTheory

namespace TensorEngine

open Matrix

/-! ### Helpers -/

lemma un_sum_sq_nonneg {m n : ℕ} (Q : Fin m → Fin n → ℝ) : 0 ≤ ∑ i, ∑ j, Q i j ^ 2 :=
  Finset.sum_nonneg fun _ _ => Finset.sum_nonneg fun _ _ => sq_nonneg _

lemma un_sqrt_sq_mul {c : ℝ} (hc : 0 ≤ c) (y : ℝ) : Real.sqrt (c ^ 2 * y) = c * Real.sqrt y := by
  rw [Real.sqrt_mul (sq_nonneg c), Real.sqrt_sq hc]

lemma un_div_abs (x : ℝ) : x / |x| = ((SignType.sign x : SignType) : ℝ) := by
  rcases lt_trichotomy x 0 with h | h | h
  · rw [abs_of_neg h, sign_neg h, div_neg, div_self h.ne]
    simp
  · simp [h]
  · rw [abs_of_pos h, sign_pos h, div_self h.ne']
    simp

lemma un_sign_mul_self (x : ℝ) : ((SignType.sign x : SignType) : ℝ) * x = |x| := by
  rcases lt_trichotomy x 0 with h | h | h
  · rw [sign_neg h, abs_of_neg h]
    simp
  · simp [h]
  · rw [sign_pos h, abs_of_pos h]
    simp

lemma un_sign_sign (x : ℝ) :
    ((SignType.sign (((SignType.sign x : SignType) : ℝ)) : SignType) : ℝ) = ((SignType.sign x : SignType) : ℝ) := by
  rcases lt_trichotomy x 0 with h | h | h
  · simp [sign_neg h]
  · simp [h]
  · simp [sign_pos h]

/-- `sign (x / c) = sign x` for `c ≥ 0`, when `c = 0` forces `x = 0`. -/
lemma un_sign_div {x c : ℝ} (hc : 0 ≤ c) (h : c = 0 → x = 0) :
    ((SignType.sign (x / c) : SignType) : ℝ) = ((SignType.sign x : SignType) : ℝ) := by
  rcases hc.eq_or_lt with h0 | hpos
  · have hx := h h0.symm
    rw [← h0, hx]
    simp
  · rw [div_eq_mul_inv, sign_mul, sign_pos (inv_pos.mpr hpos), mul_one]

/-- A vector whose sum of squares has square root zero is zero. -/
lemma un_eq_zero_of_sqrt {n : ℕ} (y : Fin n → ℝ) (h : Real.sqrt (∑ j, y j ^ 2) = 0) (j : Fin n) : y j = 0 := by
  have hs : ∑ j, y j ^ 2 = 0 :=
    le_antisymm (Real.sqrt_eq_zero'.mp h) (Finset.sum_nonneg fun j _ => sq_nonneg _)
  have := (Finset.sum_eq_zero_iff_of_nonneg (fun j _ => sq_nonneg (y j))).mp hs j (Finset.mem_univ j)
  exact pow_eq_zero_iff (two_ne_zero) |>.mp this

/-! ### unit_rms_rescale -/

lemma un_rms_smul {m n : ℕ} (Q : Fin m → Fin n → ℝ) (c : ℝ) :
    Real.sqrt ((∑ i, ∑ j, (c * Q i j) ^ 2) / (m * n)) = |c| * Real.sqrt ((∑ i, ∑ j, Q i j ^ 2) / (m * n)) := by
  have h : ∑ i, ∑ j, (c * Q i j) ^ 2 = c ^ 2 * ∑ i, ∑ j, Q i j ^ 2 := by
    simp only [mul_pow, ← Finset.mul_sum]
  rw [h, mul_div_assoc, Real.sqrt_mul (sq_nonneg c), Real.sqrt_sq_eq_abs]

theorem unit_rms_rescale_identity_holds : unit_rms_rescale_identity := by
  intro m n Q c γ
  refine ⟨un_rms_smul Q c, ?_⟩
  rw [un_rms_smul Q]
  split_ifs with hS
  · rw [hS, zero_div, Real.sqrt_zero, mul_zero]
  · have hm : m ≠ 0 := by
      rintro rfl
      simp at hS
    have hn : n ≠ 0 := by
      rintro rfl
      simp at hS
    have hmn : (0 : ℝ) < m * n :=
      mul_pos (by exact_mod_cast Nat.pos_of_ne_zero hm) (by exact_mod_cast Nat.pos_of_ne_zero hn)
    have hρ : 0 < Real.sqrt ((∑ i, ∑ j, Q i j ^ 2) / (m * n)) :=
      Real.sqrt_pos.mpr (div_pos (lt_of_le_of_ne (un_sum_sq_nonneg Q) (Ne.symm hS)) hmn)
    rw [abs_div, abs_of_pos hρ, div_mul_cancel₀ _ hρ.ne']

theorem unit_rms_rescale_scaling_holds : unit_rms_rescale_scaling := by
  intro N g r hN
  rw [one_mul, one_mul, Real.rpow_add hN]

/-! ### orthogonal_full_rank_rms -/

lemma un_frob_UVt {m n r : ℕ} (U : Matrix (Fin m) (Fin r) ℝ) (V : Matrix (Fin n) (Fin r) ℝ)
    (hU : Uᵀ * U = 1) (hV : Vᵀ * V = 1) : ∑ i, ∑ j, (U * Vᵀ) i j ^ 2 = r := by
  set Q := U * Vᵀ with hQ
  have h1 : ∑ i, ∑ j, Q i j ^ 2 = trace (Q * Qᵀ) := by
    simp [Matrix.trace, Matrix.mul_apply, sq]
  have h2 : Q * Qᵀ = U * Uᵀ := by
    rw [hQ, Matrix.transpose_mul, Matrix.transpose_transpose,
      show U * Vᵀ * (V * Uᵀ) = U * (Vᵀ * V) * Uᵀ by simp only [Matrix.mul_assoc], hV, Matrix.mul_one]
  rw [h1, h2, Matrix.trace_mul_comm, hU, Matrix.trace_one, Fintype.card_fin]

theorem orthogonal_full_rank_rms_identity_holds : orthogonal_full_rank_rms_identity := by
  intro m n r U V hU hV hm hn
  have hF := un_frob_UVt U V hU hV
  have hm' : (0 : ℝ) < m := by exact_mod_cast hm
  have hn' : (0 : ℝ) < n := by exact_mod_cast hn
  have hmax : ((max m n : ℕ) : ℝ) * ((min m n : ℕ) : ℝ) = m * n := by
    rcases le_total m n with h | h
    · rw [max_eq_right h, min_eq_left h, mul_comm]
    · rw [max_eq_left h, min_eq_right h]
  have hmin : (0 : ℝ) < ((min m n : ℕ) : ℝ) := by exact_mod_cast lt_min hm hn
  have hmaxp : (0 : ℝ) < ((max m n : ℕ) : ℝ) := by exact_mod_cast lt_max_of_lt_left hm
  refine ⟨by rw [hF, one_mul], fun hr => ?_, fun γ => ?_⟩
  · rw [hF, hr, ← hmax]
    field_simp
  · rw [hF, mul_pow, Real.sq_sqrt hmaxp.le, ← hmax]
    field_simp

/-! ### orthogonal_band_rms -/

theorem orthogonal_band_rms_identity_holds : orthogonal_band_rms_identity := by
  intro m n r U V s hU hV
  set Q := U * diagonal s * Vᵀ with hQ
  have h1 : ∑ i, ∑ j, Q i j ^ 2 = trace (Q * Qᵀ) := by
    simp [Matrix.trace, Matrix.mul_apply, sq]
  have h2 : Q * Qᵀ = U * (diagonal s * diagonal s) * Uᵀ := by
    rw [hQ, Matrix.transpose_mul, Matrix.transpose_mul, Matrix.transpose_transpose, Matrix.diagonal_transpose]
    simp only [Matrix.mul_assoc]
    rw [← Matrix.mul_assoc Vᵀ V, hV, Matrix.one_mul]
  have hF : ∑ i, ∑ j, Q i j ^ 2 = ∑ k, s k ^ 2 := by
    rw [h1, h2, Matrix.trace_mul_comm, ← Matrix.mul_assoc, hU, Matrix.one_mul, Matrix.diagonal_mul_diagonal,
      Matrix.trace_diagonal]
    simp only [sq]
  refine ⟨hF, fun hb => ?_⟩
  rw [hF]
  have hlo : ∀ k, (17 / 25 : ℝ) ^ 2 ≤ s k ^ 2 := fun k => pow_le_pow_left₀ (by norm_num) (hb k).1 2
  have hhi : ∀ k, s k ^ 2 ≤ (121 / 100 : ℝ) ^ 2 := fun k =>
    pow_le_pow_left₀ (by linarith [(hb k).1]) (hb k).2 2
  have l := Finset.sum_le_sum fun k (_ : k ∈ Finset.univ) => hlo k
  have u := Finset.sum_le_sum fun k (_ : k ∈ Finset.univ) => hhi k
  simp only [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul] at l u
  constructor <;> linarith

/-! ### balanced_unit_rows -/

lemma un_row_unit {n : ℕ} (u : Fin n → ℝ) :
    ∑ j, (u j / Real.sqrt (∑ j', u j' ^ 2)) ^ 2 = if ∑ j', u j' ^ 2 = 0 then 0 else 1 := by
  by_cases hS : ∑ j', u j' ^ 2 = 0
  · simp [hS]
  · simp only [hS, ite_false]
    simp only [div_pow, ← Finset.sum_div, Real.sq_sqrt (Finset.sum_nonneg fun j _ => sq_nonneg (u j))]
    exact div_self hS

lemma un_norm_homog {n : ℕ} (u : Fin n → ℝ) {c : ℝ} (hc : 0 < c) (j : Fin n) :
    c * u j / Real.sqrt (∑ j', (c * u j') ^ 2) = u j / Real.sqrt (∑ j', u j' ^ 2) := by
  have h : ∑ j', (c * u j') ^ 2 = c ^ 2 * ∑ j', u j' ^ 2 := by
    simp only [mul_pow, ← Finset.mul_sum]
  rw [h, un_sqrt_sq_mul hc.le, mul_div_mul_left _ _ hc.ne']

lemma un_norm_scale {n : ℕ} (u : Fin n → ℝ) {c : ℝ} (hc : 0 < c) :
    Real.sqrt (∑ j, (c * u j) ^ 2) = c * Real.sqrt (∑ j, u j ^ 2) := by
  have h : ∑ j, (c * u j) ^ 2 = c ^ 2 * ∑ j, u j ^ 2 := by
    simp only [mul_pow, ← Finset.mul_sum]
  rw [h, un_sqrt_sq_mul hc.le]

theorem balanced_unit_rows_identity_holds : balanced_unit_rows_identity := by
  intro m n U
  refine ⟨fun i => un_row_unit (U i), fun i hn hS => ?_, fun c hc i j => ⟨?_, ?_⟩, fun c τ hc i => ?_⟩
  · have hn' : (0 : ℝ) < n := by exact_mod_cast hn
    have h1 := un_row_unit (U i)
    simp only [hS, ite_false] at h1
    simp only [mul_pow, ← Finset.mul_sum, Real.sq_sqrt hn'.le, h1, mul_one]
    exact div_self hn'.ne'
  · exact un_norm_homog (U i) hc j
  · exact un_norm_homog (fun i' => U i' j) hc i
  · have hrow : ∀ i', Real.sqrt (∑ j, (c * U i' j) ^ 2) = c * Real.sqrt (∑ j, U i' j ^ 2) :=
      fun i' => un_norm_scale (U i') hc
    simp only [hrow, ← Finset.mul_sum]
    rw [show τ * (c * ∑ i', Real.sqrt (∑ j, U i' j ^ 2)) / (m : ℝ)
        = c * (τ * (∑ i', Real.sqrt (∑ j, U i' j ^ 2)) / (m : ℝ)) by ring]
    exact mul_le_mul_iff_of_pos_left hc

theorem balanced_unit_rows_scaling_holds : balanced_unit_rows_scaling := by
  intro m n U N γ hN i j
  rw [zero_mul, Real.rpow_zero, one_mul]
  exact un_norm_homog (U i) (Real.rpow_pos_of_pos hN γ) j

/-! ### The row and column normalisations -/

/-- Row l2 normalisation (a zero row stays zero). -/
noncomputable def unRowN {m n : ℕ} (U : Matrix (Fin m) (Fin n) ℝ) : Matrix (Fin m) (Fin n) ℝ :=
  Matrix.of fun i j => U i j / Real.sqrt (∑ j', U i j' ^ 2)

/-- Column l2 normalisation (a zero column stays zero). -/
noncomputable def unColN {m n : ℕ} (U : Matrix (Fin m) (Fin n) ℝ) : Matrix (Fin m) (Fin n) ℝ :=
  Matrix.of fun i j => U i j / Real.sqrt (∑ i', U i' j ^ 2)

lemma un_rowN_diag {m n : ℕ} (U : Matrix (Fin m) (Fin n) ℝ) :
    unRowN U = Matrix.diagonal (fun i => (Real.sqrt (∑ j', U i j' ^ 2))⁻¹) * U := by
  ext i j
  simp [unRowN, Matrix.diagonal_mul, div_eq_inv_mul]

lemma un_colN_diag {m n : ℕ} (U : Matrix (Fin m) (Fin n) ℝ) :
    unColN U = U * Matrix.diagonal (fun j => (Real.sqrt (∑ i', U i' j ^ 2))⁻¹) := by
  ext i j
  simp [unColN, Matrix.mul_diagonal, div_eq_mul_inv]

lemma un_diag_step {m n : ℕ} (G X : Matrix (Fin m) (Fin n) ℝ)
    (hX : ∃ (d : Fin m → ℝ) (e : Fin n → ℝ), X = Matrix.diagonal d * G * Matrix.diagonal e) :
    ∃ (d : Fin m → ℝ) (e : Fin n → ℝ), unRowN (unColN X) = Matrix.diagonal d * G * Matrix.diagonal e := by
  obtain ⟨d, e, rfl⟩ := hX
  rw [un_colN_diag, un_rowN_diag]
  set c := fun j => (Real.sqrt (∑ i', (Matrix.diagonal d * G * Matrix.diagonal e) i' j ^ 2))⁻¹
  set r := fun i => (Real.sqrt (∑ j', (Matrix.diagonal d * G * Matrix.diagonal e * Matrix.diagonal c) i j' ^ 2))⁻¹
  refine ⟨fun i => r i * d i, fun j => e j * c j, ?_⟩
  rw [← Matrix.diagonal_mul_diagonal, ← Matrix.diagonal_mul_diagonal]
  simp only [Matrix.mul_assoc]

theorem balanced_diagonal_identity_holds : balanced_diagonal_identity := by
  intro m n
  show ∀ (G : Matrix (Fin m) (Fin n) ℝ) (keep : Fin m → ℝ) (k : ℕ),
      ∃ (d : Fin m → ℝ) (e : Fin n → ℝ),
        (fun U => unRowN (unColN U))^[k] (unRowN (Matrix.diagonal keep * G)) = Matrix.diagonal d * G * Matrix.diagonal e ∧
        ((fun U => unRowN (unColN U))^[k] (unRowN (Matrix.diagonal keep * G))).rank ≤ G.rank
  intro G keep k
  have key : ∀ k : ℕ, ∃ (d : Fin m → ℝ) (e : Fin n → ℝ),
      (fun U => unRowN (unColN U))^[k] (unRowN (Matrix.diagonal keep * G)) = Matrix.diagonal d * G * Matrix.diagonal e := by
    intro k
    induction k with
    | zero =>
      refine ⟨fun i => (Real.sqrt (∑ j', (Matrix.diagonal keep * G) i j' ^ 2))⁻¹ * keep i, fun _ => 1, ?_⟩
      rw [Function.iterate_zero_apply, un_rowN_diag, Matrix.diagonal_one, Matrix.mul_one, ← Matrix.mul_assoc,
        Matrix.diagonal_mul_diagonal]
    | succ k ih =>
      rw [Function.iterate_succ_apply']
      exact un_diag_step G _ ih
  obtain ⟨d, e, h⟩ := key k
  refine ⟨d, e, h, ?_⟩
  rw [h]
  exact (Matrix.rank_mul_le_left _ _).trans (Matrix.rank_mul_le_right _ _)

theorem balanced_diagonal_step_rank_at_most_gradient_rank_holds :
    balanced_diagonal_step_rank_at_most_gradient_rank := by
  intro m n _ _ G keep k
  obtain ⟨-, -, -, h⟩ := balanced_diagonal_identity_holds m n G keep k
  exact h

/-! ### balanced_rank_one_sign -/

lemma un_rowN_vec {m n : ℕ} (x : Fin m → ℝ) (y : Fin n → ℝ) :
    unRowN (Matrix.vecMulVec x y)
      = Matrix.vecMulVec (fun i => ((SignType.sign (x i) : SignType) : ℝ))
          (fun j => y j / Real.sqrt (∑ j', y j' ^ 2)) := by
  ext i j
  simp only [unRowN, Matrix.of_apply, Matrix.vecMulVec_apply]
  have h : ∑ j', (x i * y j') ^ 2 = x i ^ 2 * ∑ j', y j' ^ 2 := by
    simp only [mul_pow, ← Finset.mul_sum]
  rw [h, Real.sqrt_mul (sq_nonneg _), Real.sqrt_sq_eq_abs, ← un_div_abs, div_mul_div_comm]

lemma un_colN_vec {m n : ℕ} (x : Fin m → ℝ) (y : Fin n → ℝ) :
    unColN (Matrix.vecMulVec x y)
      = Matrix.vecMulVec (fun i => x i / Real.sqrt (∑ i', x i' ^ 2))
          (fun j => ((SignType.sign (y j) : SignType) : ℝ)) := by
  ext i j
  simp only [unColN, Matrix.of_apply, Matrix.vecMulVec_apply]
  have h : ∑ i', (x i' * y j) ^ 2 = (∑ i', x i' ^ 2) * y j ^ 2 := by
    simp only [mul_pow, ← Finset.sum_mul]
  rw [h, Real.sqrt_mul (Finset.sum_nonneg fun i _ => sq_nonneg (x i)), Real.sqrt_sq_eq_abs, ← un_div_abs,
    div_mul_div_comm]

/-- One column-then-row pass on `sign(a) wᵀ` with `sign w = sign b` gives `sign(a) (sign b / |sign b|)ᵀ`. -/
lemma un_pass {m n : ℕ} (a : Fin m → ℝ) (b w : Fin n → ℝ)
    (hw : ∀ j, ((SignType.sign (w j) : SignType) : ℝ) = ((SignType.sign (b j) : SignType) : ℝ)) :
    unRowN (unColN (Matrix.vecMulVec (fun i => ((SignType.sign (a i) : SignType) : ℝ)) w))
      = Matrix.vecMulVec (fun i => ((SignType.sign (a i) : SignType) : ℝ))
          (fun j => ((SignType.sign (b j) : SignType) : ℝ)
            / Real.sqrt (∑ j', ((SignType.sign (b j') : SignType) : ℝ) ^ 2)) := by
  rw [un_colN_vec, funext hw, un_rowN_vec]
  congr 1
  funext i
  rw [un_sign_div (Real.sqrt_nonneg _)
    (fun h => un_eq_zero_of_sqrt (fun i' => ((SignType.sign (a i') : SignType) : ℝ)) h i), un_sign_sign]

theorem balanced_rank_one_sign_identity_holds : balanced_rank_one_sign_identity := by
  intro m n a b
  show unRowN (Matrix.vecMulVec a b) = _ ∧
    (∀ k : ℕ, (fun U => unRowN (unColN U))^[k + 1] (unRowN (Matrix.vecMulVec a b)) = _) ∧ _ ∧ _ ∧
    (∀ k : ℕ, ∀ i, Matrix.mulVec (Real.sqrt n • (fun U => unRowN (unColN U))^[k + 1]
      (unRowN (Matrix.vecMulVec a b))) b i = _)
  have h0 := un_rowN_vec a b
  set sa : Fin m → ℝ := fun i => ((SignType.sign (a i) : SignType) : ℝ) with hsa
  set nb : ℝ := Real.sqrt (∑ j', ((SignType.sign (b j') : SignType) : ℝ) ^ 2) with hnb
  set Y := Matrix.vecMulVec sa (fun j => ((SignType.sign (b j) : SignType) : ℝ) / nb) with hY
  have hfirst : unRowN (unColN (unRowN (Matrix.vecMulVec a b))) = Y := by
    rw [h0]
    refine un_pass a b _ fun j => un_sign_div (Real.sqrt_nonneg _) (fun h => un_eq_zero_of_sqrt b h j)
  have hfix : unRowN (unColN Y) = Y := by
    refine un_pass a b _ fun j => ?_
    rw [un_sign_div (Real.sqrt_nonneg _) (fun h => ?_), un_sign_sign]
    exact un_eq_zero_of_sqrt (fun j' => ((SignType.sign (b j') : SignType) : ℝ)) h j
  have hiter : ∀ k : ℕ, (fun U => unRowN (unColN U))^[k + 1] (unRowN (Matrix.vecMulVec a b)) = Y := by
    intro k
    induction k with
    | zero => exact hfirst
    | succ k ih => rw [Function.iterate_succ_apply', ih, hfix]
  refine ⟨h0, hiter, fun keep => ?_, ?_, fun k i => ?_⟩
  · ext i j
    simp [Matrix.diagonal_mul, Matrix.vecMulVec_apply, mul_assoc]
  · refine Finset.sum_congr rfl fun j _ => ?_
    rcases lt_trichotomy (b j) 0 with h | h | h
    · simp [sign_neg h, h.ne]
    · simp [h]
    · simp [sign_pos h, h.ne']
  · rw [hiter k, hY]
    simp only [Matrix.mulVec, dotProduct, Matrix.smul_apply, Matrix.vecMulVec_apply, smul_eq_mul]
    rw [Finset.mul_sum]
    refine Finset.sum_congr rfl fun j _ => ?_
    rw [← un_sign_mul_self (b j)]
    ring

theorem balanced_rank_one_sign_rank_one_step_is_sign_outer_product_holds :
    balanced_rank_one_sign_rank_one_step_is_sign_outer_product := by
  intro m n a b _ _ keep k
  obtain ⟨-, -, hkeep, -, -⟩ := balanced_rank_one_sign_identity_holds m n a b
  obtain ⟨-, hiter, -, -, -⟩ := balanced_rank_one_sign_identity_holds m n (fun i => keep i * a i) b
  rw [hkeep keep]
  exact hiter k

/-! ### qk_clip -/

theorem qk_clip_identity_holds : qk_clip_identity := by
  refine ⟨fun d u v c η α hη => ?_, fun d e uc vc ur vr c η hη => ?_, fun s M τ hτ hM hs => ?_⟩
  · rw [dotProduct_smul, smul_dotProduct, smul_eq_mul, smul_eq_mul]
    have h : η ^ α * η ^ (1 - α) = η := by
      rw [← Real.rpow_add hη]
      simp
    rw [show c * (η ^ (1 - α) * (η ^ α * dotProduct u v)) = c * (η ^ α * η ^ (1 - α)) * dotProduct u v by ring, h]
    ring
  · rw [dotProduct_smul, smul_dotProduct, smul_dotProduct, smul_eq_mul, smul_eq_mul, smul_eq_mul]
    have h : Real.sqrt η * Real.sqrt η = η := Real.mul_self_sqrt hη
    rw [show Real.sqrt η * (Real.sqrt η * dotProduct uc vc) = (Real.sqrt η * Real.sqrt η) * dotProduct uc vc by ring,
      h]
    ring
  · have hone : M ≤ τ → min 1 (τ / M) = 1 := fun h => min_eq_left ((one_le_div hM).mpr h)
    have hfrac : τ ≤ M → min 1 (τ / M) = τ / M := fun h => min_eq_right ((div_le_one hM).mpr h)
    refine ⟨?_, fun h => by rw [hone h, one_mul], fun h hsM => ?_⟩
    · rcases le_or_gt M τ with h | h
      · rw [hone h, one_mul]
        exact hs.trans h
      · rw [hfrac h.le, abs_mul, abs_of_pos (div_pos hτ hM)]
        calc τ / M * |s| ≤ τ / M * M := mul_le_mul_of_nonneg_left hs (div_pos hτ hM).le
          _ = τ := div_mul_cancel₀ τ hM.ne'
    · rw [hfrac h.le, abs_mul, abs_of_pos (div_pos hτ hM), hsM]
      exact div_mul_cancel₀ τ hM.ne'

theorem qk_clip_scaling_holds : qk_clip_scaling := by
  intro N s C τ hN hC hτ
  simp only [zero_mul, Real.rpow_zero, one_mul]
  have hNs : 0 < N ^ s := Real.rpow_pos_of_pos (by linarith) s
  rcases le_or_gt s 0 with hs | hs
  · have h1 : N ^ s ≤ 1 := Real.rpow_le_one_of_one_le_of_nonpos hN hs
    rw [max_eq_left h1, mul_one]
    have h2 : τ / C ≤ τ / (C * N ^ s) :=
      div_le_div_of_nonneg_left hτ.le (mul_pos hC hNs) (by nlinarith)
    exact ⟨min_le_min_left 1 h2, (min_le_left _ _).trans (le_max_left _ _)⟩
  · have h1 : 1 ≤ N ^ s := Real.one_le_rpow hN hs.le
    rw [max_eq_right h1, min_mul_of_nonneg _ _ hNs.le, one_mul,
      show τ / (C * N ^ s) * N ^ s = τ / C by field_simp]
    exact ⟨min_le_min_right _ h1, (min_le_right _ _).trans (le_max_right _ _)⟩

end TensorEngine
