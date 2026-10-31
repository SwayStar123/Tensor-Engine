/- Proofs for the post-filter clock certificates generated from `tensor_engine/claims/post_filter.py`. -/
import TensorEngine.Generated.PostFilter
import TensorEngine.Proofs.Gelu.Cdf
import TensorEngine.Proofs.MuonBatch.RankCap

namespace TensorEngine

open Ops MeasureTheory

private lemma tail_sum (μ : ℝ) (p : ℕ) (h0 : 0 ≤ μ) (hμ : μ < 1) (hp : 0 < p) :
    HasSum (fun j : ℕ => ((1 - μ) * μ ^ (j + 2)) ^ p)
      ((1 - μ) ^ p * μ ^ (2 * p) / (1 - μ ^ p)) := by
  have hpow0 : 0 ≤ μ ^ p := pow_nonneg h0 p
  have hpow1 : μ ^ p < 1 := pow_lt_one₀ h0 hμ (Nat.ne_of_gt hp)
  have hs := (hasSum_geometric_of_lt_one hpow0 hpow1).mul_left ((1 - μ) ^ p * μ ^ (2 * p))
  convert hs using 1
  · funext j
    simp only [mul_pow, pow_add]
    ring
  · rw [div_eq_mul_inv]

private lemma complete_sum (μ : ℝ) (p : ℕ) (h0 : 0 ≤ μ) (hμ : μ < 1) (hp : 0 < p) :
    HasSum (fun j => (match j with
      | 0 => 1 - μ ^ 2
      | k + 1 => (1 - μ) * μ ^ (k + 2)) ^ p)
      ((1 - μ ^ 2) ^ p + (1 - μ) ^ p * μ ^ (2 * p) / (1 - μ ^ p)) := by
  rw [← hasSum_nat_add_iff' 1]
  simpa using tail_sum μ p h0 hμ hp

theorem post_filter_moments_identity_holds : post_filter_moments_identity := by
  intro μ B h0 h1 hB
  dsimp
  have hlead : 0 < 1 - μ ^ 2 := by nlinarith [sq_nonneg μ]
  have hS2 : 0 < (1 - μ ^ 2) ^ 2 + (1 - μ) ^ 2 * μ ^ 4 / (1 - μ ^ 2) := by positivity
  have hS3 : 0 < (1 - μ ^ 2) ^ 3 + (1 - μ) ^ 3 * μ ^ 6 / (1 - μ ^ 3) := by
    have : 0 < 1 - μ ^ 3 := by nlinarith [sq_nonneg μ, mul_self_nonneg (1 + μ)]
    positivity
  have hp4 : μ ^ 4 < 1 := pow_lt_one₀ h0 h1 (by norm_num)
  have hS4 : 0 < (1 - μ ^ 2) ^ 4 + (1 - μ) ^ 4 * μ ^ 8 / (1 - μ ^ 4) := by positivity
  refine ⟨complete_sum μ 2 h0 h1 (by norm_num), complete_sum μ 3 h0 h1 (by norm_num),
    complete_sum μ 4 h0 h1 (by norm_num), ?_, ?_, ?_, ?_⟩
  · positivity
  · positivity
  · exact div_mul_cancel₀ _ (ne_of_gt (Real.rpow_pos_of_pos hS2 _))
  · exact div_mul_cancel₀ _ (ne_of_gt hS4)

theorem post_filter_joint_clock_algebra_identity_holds : post_filter_joint_clock_algebra_identity := by
  intro κ _ _
  dsimp
  constructor
  · ring
  constructor
  · ring
  · ring

theorem post_filter_joint_clock_algebra_scaling_holds : post_filter_joint_clock_algebra_scaling := by
  intro κ unit
  ring

theorem post_filter_response_exponent_algebra_identity_holds : post_filter_response_exponent_algebra_identity := by
  intro m g h
  dsimp
  constructor
  · ring
  constructor <;> linarith

theorem post_filter_response_exponent_algebra_scaling_holds : post_filter_response_exponent_algebra_scaling := by
  intro m unit
  ring

theorem post_filter_sign_response_identity_holds : post_filter_sign_response_identity := by
  intro s hs
  have hzero : ∀ f : ℝ, |f| < s → (Real.sign (f + s) + Real.sign (f - s)) / 2 = 0 := by
    intro f hf
    rw [Real.sign_of_pos (by rw [abs_lt] at hf; linarith),
      Real.sign_of_neg (by rw [abs_lt] at hf; linarith)]
    norm_num
  refine ⟨?_, hzero, ?_⟩
  · have hi : HasDerivAt (fun f : ℝ => f / s) (1 / s) 0 := by
      simpa [div_eq_mul_inv, mul_comm] using (hasDerivAt_id 0).div_const s
    have hcdf : HasDerivAt normCdf (normPdf 0) (0 / s) := by
      simpa using Gelu.hasDerivAt_normCdf 0
    have hresp := (hcdf.comp 0 hi).const_mul 2 |>.sub_const 1
    have hconst : 2 * normPdf 0 = Real.sqrt (2 / Real.pi) := by
      rw [normPdf]
      rw [Real.sqrt_div (by positivity), Real.sqrt_mul (by positivity)]
      have h2 : Real.sqrt (2 : ℝ) ^ 2 = 2 := Real.sq_sqrt (by positivity)
      have hp : Real.sqrt Real.pi ≠ 0 := ne_of_gt (Real.sqrt_pos.2 Real.pi_pos)
      have htwo : Real.sqrt (2 : ℝ) ≠ 0 := ne_of_gt (Real.sqrt_pos.2 (by positivity))
      field_simp
      norm_num at ⊢
    rw [← hconst]
    convert hresp using 1
    · funext x
      simp [div_eq_mul_inv]
    · ring
  · apply (hasDerivAt_const (x := 0) (c := 0)).congr_of_eventuallyEq
    filter_upwards [Metric.ball_mem_nhds 0 hs] with f hf
    rw [Metric.mem_ball, dist_zero_right] at hf
    exact hzero f hf

/-! ### Muon's executed map `Ops.orthogonalise`: oddness, scale covariance, zero mean under a symmetric law -/

private lemma nsStepMatrix_neg {p q : ℕ} (a b c : ℝ) (X : Matrix (Fin p) (Fin q) ℝ) :
    nsStepMatrix a b c (-X) = -nsStepMatrix a b c X := by
  have h : (-X) * (-X).transpose = X * X.transpose := by simp
  simp only [nsStepMatrix, h, Matrix.mul_neg, smul_neg, neg_add]

private lemma nsStepMatrix_iterate_neg {p q : ℕ} (a b c : ℝ) (k : ℕ) (X : Matrix (Fin p) (Fin q) ℝ) :
    (nsStepMatrix a b c)^[k] (-X) = -(nsStepMatrix a b c)^[k] X := by
  induction k with
  | zero => rfl
  | succ k ih => rw [Function.iterate_succ_apply', Function.iterate_succ_apply', ih, nsStepMatrix_neg]

private lemma frob_sq_neg {m n : ℕ} (g : Fin m → Fin n → ℝ) :
    ∑ i, ∑ j, (-g) i j ^ 2 = ∑ i, ∑ j, g i j ^ 2 := by simp

theorem post_filter_muon_odd_identity_holds : post_filter_muon_odd_identity := by
  intro m n steps eps g
  have h1 := orthogonalise_eq steps eps (-g)
  have h2 := orthogonalise_eq steps eps g
  rw [frob_sq_neg] at h1
  have hM : Matrix.of (-g) = -Matrix.of g := rfl
  have key : Matrix.of (orthogonalise steps eps (-g)) = -Matrix.of (orthogonalise steps eps g) := by
    rw [h1, h2, hM]
    split_ifs
    · simp only [smul_neg, Matrix.transpose_neg, nsStepMatrix_iterate_neg]
    · simp only [smul_neg, nsStepMatrix_iterate_neg]
  exact key

theorem post_filter_muon_scale_identity_holds : post_filter_muon_scale_identity := by
  intro m n steps c eps g hc
  have hs : Real.sqrt (∑ i, ∑ j, (c • g) i j ^ 2) = c * Real.sqrt (∑ i, ∑ j, g i j ^ 2) := by
    have : ∑ i, ∑ j, (c • g) i j ^ 2 = c ^ 2 * ∑ i, ∑ j, g i j ^ 2 := by
      simp only [Pi.smul_apply, smul_eq_mul, mul_pow, ← Finset.mul_sum]
    rw [this, Real.sqrt_mul (sq_nonneg c), Real.sqrt_sq hc.le]
  have hden : (c * Real.sqrt (∑ i, ∑ j, g i j ^ 2) + c * eps)⁻¹ • Matrix.of (c • g)
      = (Real.sqrt (∑ i, ∑ j, g i j ^ 2) + eps)⁻¹ • Matrix.of g := by
    have e : (c * Real.sqrt (∑ i, ∑ j, g i j ^ 2) + c * eps)⁻¹ * c
        = (Real.sqrt (∑ i, ∑ j, g i j ^ 2) + eps)⁻¹ := by
      rw [← mul_add, mul_inv, mul_comm c⁻¹, mul_assoc, inv_mul_cancel₀ hc.ne', mul_one]
    have hM : Matrix.of (c • g) = c • Matrix.of g := rfl
    rw [hM, smul_smul, e]
  have h1 := orthogonalise_eq steps (c * eps) (c • g)
  have h2 := orthogonalise_eq steps eps g
  have key : Matrix.of (orthogonalise steps (c * eps) (c • g)) = Matrix.of (orthogonalise steps eps g) := by
    rw [h1, h2, hs, hden]
  exact key

private lemma continuous_orthogonalise {m n : ℕ} (steps : ℕ) {eps : ℝ} (heps : 0 < eps) :
    Continuous (fun g : Fin m → Fin n → ℝ => orthogonalise steps eps g) := by
  have hN : Continuous fun g : Fin m → Fin n → ℝ =>
      (Real.sqrt (∑ i, ∑ j, g i j ^ 2) + eps)⁻¹ • Matrix.of g := by
    have hs : Continuous fun g : Fin m → Fin n → ℝ => Real.sqrt (∑ i, ∑ j, g i j ^ 2) := by fun_prop
    exact Continuous.smul (Continuous.inv₀ (hs.add continuous_const)
      fun g => (add_pos_of_nonneg_of_pos (Real.sqrt_nonneg _) heps).ne') continuous_id
  have hstep : Continuous (nsStepMatrix nsA nsB nsC : Matrix (Fin m) (Fin n) ℝ → Matrix (Fin m) (Fin n) ℝ) := by
    unfold nsStepMatrix
    fun_prop
  have hstep' : Continuous (nsStepMatrix nsA nsB nsC : Matrix (Fin n) (Fin m) ℝ → Matrix (Fin n) (Fin m) ℝ) := by
    unfold nsStepMatrix
    fun_prop
  by_cases h : n < m
  · have e : (fun g : Fin m → Fin n → ℝ => orthogonalise steps eps g) = fun g =>
        (((nsStepMatrix nsA nsB nsC)^[steps]
          ((Real.sqrt (∑ i, ∑ j, g i j ^ 2) + eps)⁻¹ • Matrix.of g).transpose).transpose) :=
      funext fun g => by
        have := orthogonalise_eq steps eps g
        simp only [h, ↓reduceIte] at this
        exact this
    rw [e]
    exact ((hstep'.iterate steps).comp hN.matrix_transpose).matrix_transpose
  · have e : (fun g : Fin m → Fin n → ℝ => orthogonalise steps eps g) = fun g =>
        (nsStepMatrix nsA nsB nsC)^[steps] ((Real.sqrt (∑ i, ∑ j, g i j ^ 2) + eps)⁻¹ • Matrix.of g) :=
      funext fun g => by
        have := orthogonalise_eq steps eps g
        simp only [h, ↓reduceIte] at this
        exact this
    rw [e]
    exact (hstep.iterate steps).comp hN

private lemma norm_orthogonalise_le {m n : ℕ} (steps : ℕ) {eps : ℝ} (heps : 0 < eps) (g : Fin m → Fin n → ℝ) :
    ‖orthogonalise steps eps g‖ ≤ Real.sqrt ((121 / 100) ^ 2 * m) := by
  have hF := Rules.Actions.RankCap.orthogonalise_frobenius_le steps eps heps.le g m
    (Matrix.rank_le_height (Matrix.of g))
  refine (pi_norm_le_iff_of_nonneg (Real.sqrt_nonneg _)).2 fun i =>
    (pi_norm_le_iff_of_nonneg (Real.sqrt_nonneg _)).2 fun j => ?_
  rw [Real.norm_eq_abs]
  refine Real.abs_le_sqrt (le_trans ?_ hF)
  calc orthogonalise steps eps g i j ^ 2
      ≤ ∑ j', orthogonalise steps eps g i j' ^ 2 :=
        Finset.single_le_sum (f := fun j' => orthogonalise steps eps g i j' ^ 2)
          (fun _ _ => sq_nonneg _) (Finset.mem_univ j)
    _ ≤ ∑ i', ∑ j', orthogonalise steps eps g i' j' ^ 2 :=
        Finset.single_le_sum (f := fun i' => ∑ j', orthogonalise steps eps g i' j' ^ 2)
          (fun _ _ => Finset.sum_nonneg fun _ _ => sq_nonneg _) (Finset.mem_univ i)

theorem post_filter_muon_zero_mean_identity_holds : post_filter_muon_zero_mean_identity := by
  intro m n steps eps heps μ hμ hneg
  have hc := continuous_orthogonalise (m := m) (n := n) steps heps
  refine ⟨Integrable.of_bound hc.aestronglyMeasurable _
    (Filter.Eventually.of_forall fun g => norm_orthogonalise_le steps heps g), ?_⟩
  have hmap := integral_map (μ := μ) (φ := fun g : Fin m → Fin n → ℝ => -g) (measurable_neg.aemeasurable)
    (f := fun g => orthogonalise steps eps g) (by rw [hneg]; exact hc.aestronglyMeasurable)
  rw [hneg] at hmap
  have hodd : ∫ g, orthogonalise steps eps (-g) ∂μ = -∫ g, orthogonalise steps eps g ∂μ := by
    simp_rw [post_filter_muon_odd_identity_holds m n steps eps]
    exact integral_neg _
  rw [hodd] at hmap
  exact self_eq_neg.1 hmap

end TensorEngine
