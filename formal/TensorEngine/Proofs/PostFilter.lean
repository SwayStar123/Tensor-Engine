/- Proofs for the post-filter clock certificates generated from `tensor_engine/claims/post_filter.py`. -/
import TensorEngine.Generated.PostFilter
import TensorEngine.Proofs.Gelu.Cdf
import TensorEngine.Proofs.MuonBatch.RankCap
import TensorEngine.Proofs.Capture
import TensorEngine.Proofs.PostFilter.CoordShift
import TensorEngine.Proofs.PostFilter.Equivariant
import Mathlib.MeasureTheory.Integral.Pi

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

/-! ### Descent in expectation under iid Gaussian entries (`Capture.orthogonalise_descent` integrated) -/

private lemma integrable_entry_sq {m n : ℕ} (v : NNReal) (i : Fin m) (j : Fin n) :
    Integrable (fun g : Fin m → Fin n → ℝ => g i j ^ 2)
      (Measure.pi fun _ : Fin m => Measure.pi fun _ : Fin n => ProbabilityTheory.gaussianReal 0 v) := by
  have h : Integrable (fun x : ℝ => x ^ 2) (ProbabilityTheory.gaussianReal 0 v) :=
    (ProbabilityTheory.memLp_id_gaussianReal' 2 (by norm_num)).integrable_sq
  have hj : Integrable (fun x : Fin n → ℝ => x j ^ 2)
      (Measure.pi fun _ : Fin n => ProbabilityTheory.gaussianReal 0 v) :=
    integrable_comp_eval (μ := fun _ : Fin n => ProbabilityTheory.gaussianReal 0 v) (i := j)
      (f := fun x : ℝ => x ^ 2) h
  exact integrable_comp_eval (μ := fun _ : Fin m => Measure.pi fun _ : Fin n => ProbabilityTheory.gaussianReal 0 v)
    (i := i) (f := fun x : Fin n → ℝ => x j ^ 2) hj

private lemma sum_sq_pos {m n : ℕ} {g : Fin m → Fin n → ℝ} (hg : g ≠ 0) : 0 < ∑ i, ∑ j, g i j ^ 2 := by
  obtain ⟨i, hi⟩ := Function.ne_iff.1 hg
  obtain ⟨j, hj⟩ := Function.ne_iff.1 hi
  have hj' : g i j ≠ 0 := hj
  calc 0 < g i j ^ 2 := lt_of_le_of_ne (sq_nonneg _) (pow_ne_zero 2 hj').symm
    _ ≤ ∑ j', g i j' ^ 2 :=
        Finset.single_le_sum (f := fun j' => g i j' ^ 2) (fun _ _ => sq_nonneg _) (Finset.mem_univ j)
    _ ≤ ∑ i', ∑ j', g i' j' ^ 2 :=
        Finset.single_le_sum (f := fun i' => ∑ j', g i' j' ^ 2)
          (fun _ _ => Finset.sum_nonneg fun _ _ => sq_nonneg _) (Finset.mem_univ i)

private lemma abs_orthogonalise_le {m n : ℕ} (steps : ℕ) {eps : ℝ} (heps : 0 < eps) (g : Fin m → Fin n → ℝ)
    (i : Fin m) (j : Fin n) : |orthogonalise steps eps g i j| ≤ Real.sqrt ((121 / 100) ^ 2 * m) := by
  rw [← Real.norm_eq_abs]
  exact ((norm_le_pi_norm _ j).trans (norm_le_pi_norm _ i)).trans (norm_orthogonalise_le steps heps g)

private lemma continuous_orthogonalise_entry {m n : ℕ} (steps : ℕ) {eps : ℝ} (heps : 0 < eps) (i : Fin m)
    (j : Fin n) : Continuous fun g : Fin m → Fin n → ℝ => orthogonalise steps eps g i j :=
  (continuous_apply j).comp ((continuous_apply i).comp (continuous_orthogonalise steps heps))

/-- |g_ij Φ_ij(g)| ≤ B (1 + g_ij²), B the entrywise bound of Φ. -/
private lemma integrable_entry_mul_orthogonalise {m n : ℕ} (steps : ℕ) {eps : ℝ} (heps : 0 < eps) (v : NNReal)
    (i : Fin m) (j : Fin n) :
    Integrable (fun g : Fin m → Fin n → ℝ => g i j * orthogonalise steps eps g i j)
      (Measure.pi fun _ : Fin m => Measure.pi fun _ : Fin n => ProbabilityTheory.gaussianReal 0 v) := by
  have hc : Continuous fun g : Fin m → Fin n → ℝ => g i j * orthogonalise steps eps g i j :=
    Continuous.mul (by fun_prop) (continuous_orthogonalise_entry steps heps i j)
  refine Integrable.mono' (g := fun g : Fin m → Fin n → ℝ => Real.sqrt ((121 / 100) ^ 2 * m) * (1 + g i j ^ 2))
    (((integrable_const 1).add (integrable_entry_sq v i j)).const_mul _) hc.aestronglyMeasurable
    (Filter.Eventually.of_forall fun g => ?_)
  have h1 : |g i j| ≤ 1 + g i j ^ 2 := by nlinarith [sq_nonneg (|g i j| - 1), sq_abs (g i j)]
  rw [Real.norm_eq_abs, abs_mul, mul_comm (Real.sqrt _)]
  exact mul_le_mul h1 (abs_orthogonalise_le steps heps g i j) (abs_nonneg _) (by positivity)

theorem post_filter_muon_descent_mean_identity_holds : post_filter_muon_descent_mean_identity := by
  intro m n steps eps v heps hv hm hn μ D P
  have : NullSingletonClass (ProbabilityTheory.gaussianReal 0 v) :=
    ProbabilityTheory.nullSingletonClass_gaussianReal hv
  have : Nonempty (Fin m) := ⟨⟨0, hm⟩⟩
  have : Nonempty (Fin n) := ⟨⟨0, hn⟩⟩
  have : NullSingletonClass μ := Measure.pi_nullSingletonClass'
  have hden : ∀ g : Fin m → Fin n → ℝ, 0 < Real.sqrt (∑ i, ∑ j, g i j ^ 2) + eps := fun g =>
    add_pos_of_nonneg_of_pos (Real.sqrt_nonneg _) heps
  have hS : ∀ g : Fin m → Fin n → ℝ, 0 ≤ ∑ i, ∑ j, g i j ^ 2 := fun g =>
    Finset.sum_nonneg fun _ _ => Finset.sum_nonneg fun _ _ => sq_nonneg _
  have hD0 : 0 ≤ D := fun g => div_nonneg (hS g) (hden g).le
  have hsq : Integrable (fun g : Fin m → Fin n → ℝ => ∑ i, ∑ j, g i j ^ 2) μ :=
    integrable_finsetSum _ fun i _ => integrable_finsetSum _ fun j _ => integrable_entry_sq v i j
  -- D ≤ ‖g‖_F² / eps
  have hDi : Integrable D μ := by
    have hs : Continuous fun g : Fin m → Fin n → ℝ => ∑ i, ∑ j, g i j ^ 2 := by fun_prop
    refine Integrable.mono' (hsq.div_const eps)
      (hs.div (hs.sqrt.add continuous_const) fun g => (hden g).ne').aestronglyMeasurable
      (Filter.Eventually.of_forall fun g => ?_)
    rw [Real.norm_eq_abs, abs_of_nonneg (hD0 g)]
    exact div_le_div_of_nonneg_left (hS g) heps (by linarith [Real.sqrt_nonneg (∑ i, ∑ j, g i j ^ 2)])
  have hPi : Integrable P μ :=
    integrable_finsetSum _ fun i _ => integrable_finsetSum _ fun j _ =>
      integrable_entry_mul_orthogonalise steps heps v i j
  refine ⟨hPi, hDi, ?_, ?_⟩
  · rw [← integral_const_mul]
    refine integral_mono (hDi.const_mul _) hPi fun g => ?_
    have h := Capture.orthogonalise_descent steps eps heps.le g
    rw [mul_div_assoc] at h
    exact h
  · -- D > 0 off g = 0, a null set
    rw [integral_pos_iff_support_of_nonneg hD0 hDi]
    have hsub : ({0}ᶜ : Set (Fin m → Fin n → ℝ)) ⊆ Function.support D := fun g hg =>
      (div_pos (sum_sq_pos hg) (hden g)).ne'
    have h1 := measure_univ_le_add_compl (μ := μ) {0}
    rw [measure_univ, measure_singleton, zero_add] at h1
    exact lt_of_lt_of_le one_pos (h1.trans (measure_mono hsub))

/-! ### The susceptibility trace: Gaussian shift per entry (`PostFilter.hasDerivAt_entry`) -/

theorem post_filter_muon_susceptibility_trace_identity_holds : post_filter_muon_susceptibility_trace_identity := by
  intro m n steps eps v heps hv hm hn μ D R
  have hentry : ∀ (i : Fin m) (j : Fin n), HasDerivAt (R i j) ((∫ g, g i j * orthogonalise steps eps g i j ∂μ) / v) 0 :=
    fun i j => by
    have h := PostFilter.hasDerivAt_entry (F := fun g : Fin m → Fin n → ℝ => orthogonalise steps eps g i j)
      (continuous_orthogonalise_entry steps heps i j).measurable (abs_orthogonalise_le steps heps · i j) hv i j
    simpa only [mul_comm] using h
  have htrace : ∑ i, ∑ j, deriv (R i j) 0 = (∫ g, ∑ i, ∑ j, g i j * orthogonalise steps eps g i j ∂μ) / v := by
    simp only [fun i j => (hentry i j).deriv]
    rw [integral_finsetSum _ fun i _ => integrable_finsetSum _ fun j _ =>
      integrable_entry_mul_orthogonalise steps heps v i j, Finset.sum_div]
    refine Finset.sum_congr rfl fun i _ => ?_
    rw [integral_finsetSum _ fun j _ => integrable_entry_mul_orthogonalise steps heps v i j, Finset.sum_div]
  obtain ⟨_, _, hle, hpos⟩ := post_filter_muon_descent_mean_identity_holds m n steps eps v heps hv hm hn
  have hvpos : (0 : ℝ) < v := NNReal.coe_pos.2 (pos_iff_ne_zero.2 hv)
  refine ⟨hentry, htrace, ?_, ?_⟩
  · rw [htrace]
    exact div_le_div_of_nonneg_right hle hvpos.le
  · rw [htrace]
    exact div_pos (lt_of_lt_of_le (by positivity) hle) hvpos

/-! ### Degree zero: the response reads S / s only -/

theorem post_filter_degree_zero_scaling_identity_holds : post_filter_degree_zero_scaling_identity := by
  intro m n Q hQ Ω _ P Z Z' S s e hs
  have key : ∀ W : Fin m → Fin n → ℝ, Q (s * e) (S + s • W) = Q e (s⁻¹ • S + W) := fun W => by
    rw [← hQ s e (s⁻¹ • S + W) hs, smul_add, smul_smul, mul_inv_cancel₀ hs.ne', one_smul]
  exact ⟨fun i j => by simp only [key], fun i j k l => by simp only [key]⟩

/-! ### Signed-permutation equivariance: the susceptibility is a multiple of the identity -/

private lemma integrable_entry {m n : ℕ} (v : NNReal) (i : Fin m) (j : Fin n) :
    Integrable (fun g : Fin m → Fin n → ℝ => 1 + g i j ^ 2)
      (Measure.pi fun _ : Fin m => Measure.pi fun _ : Fin n => ProbabilityTheory.gaussianReal 0 v) :=
  (integrable_const 1).add (integrable_entry_sq v i j)

private lemma integrable_bounded_mul_entry {m n : ℕ} (v : NNReal) {F : (Fin m → Fin n → ℝ) → ℝ}
    (hF : Measurable F) {C : ℝ} (hC : ∀ g, |F g| ≤ C) (k : Fin m) (l : Fin n) :
    Integrable (fun g : Fin m → Fin n → ℝ => F g * g k l)
      (Measure.pi fun _ : Fin m => Measure.pi fun _ : Fin n => ProbabilityTheory.gaussianReal 0 v) := by
  have hm : Measurable fun g : Fin m → Fin n → ℝ => F g * g k l := hF.mul (by fun_prop)
  refine Integrable.mono' (g := fun g : Fin m → Fin n → ℝ => |C| * (1 + g k l ^ 2))
    ((integrable_entry v k l).const_mul _) hm.aestronglyMeasurable (Filter.Eventually.of_forall fun g => ?_)
  have h1 : |g k l| ≤ 1 + g k l ^ 2 := by nlinarith [sq_nonneg (|g k l| - 1), sq_abs (g k l)]
  rw [Real.norm_eq_abs, abs_mul]
  exact mul_le_mul ((hC g).trans (le_abs_self C)) h1 (abs_nonneg _) (abs_nonneg _)

theorem post_filter_invariant_susceptibility_identity_holds : post_filter_invariant_susceptibility_identity := by
  intro m n v C Q hv hQ hC hE μ R J i j k l
  have hQm : ∀ (i : Fin m) (j : Fin n), Measurable fun g : Fin m → Fin n → ℝ => Q g i j := fun i j =>
    (measurable_pi_apply j).comp ((measurable_pi_apply i).comp hQ)
  have hFm : ∀ (i : Fin m) (j : Fin n) (k : Fin m) (l : Fin n),
      Measurable fun g : Fin m → Fin n → ℝ => Q g i j * g k l := fun i j k l => (hQm i j).mul (by fun_prop)
  -- the pullback of Q_ij G_kl along a signed permutation
  have pull : ∀ (σ : Equiv.Perm (Fin m)) (τ : Equiv.Perm (Fin n)) (a : Fin m → ℝ) (b : Fin n → ℝ),
      (∀ i, a i = 1 ∨ a i = -1) → (∀ j, b j = 1 ∨ b j = -1) → ∀ i j k l,
      ∫ g, Q g i j * g k l ∂μ = a i * b j * (a k * b l) * ∫ g, Q g (σ i) (τ j) * g (σ k) (τ l) ∂μ :=
    fun σ τ a b ha hb i j k l => by
    rw [← PostFilter.integral_signedPerm v σ τ ha hb (hFm i j k l), ← integral_const_mul]
    refine integral_congr_ae (Filter.Eventually.of_forall fun g => ?_)
    have h : Q (PostFilter.signedPerm σ τ a b g) i j = a i * b j * Q g (σ i) (τ j) :=
      congrFun (congrFun (hE σ τ a b ha hb g) i) j
    change Q (PostFilter.signedPerm σ τ a b g) i j * (a k * b l * g (σ k) (τ l)) = _
    rw [h]
    ring
  have hderiv : HasDerivAt (R i j k l) ((∫ g, Q g i j * g k l ∂μ) / v) 0 :=
    PostFilter.hasDerivAt_entry (F := fun g => Q g i j) (hQm i j) (hC · i j) hv k l
  have hvpos : (0 : ℝ) < v := NNReal.coe_pos.2 (pos_iff_ne_zero.2 hv)
  split_ifs with h
  · obtain ⟨rfl, rfl⟩ := h
    -- permutations make the diagonal constant
    have hdiag : ∀ (i' : Fin m) (j' : Fin n), ∫ g, Q g i' j' * g i' j' ∂μ = ∫ g, Q g i j * g i j ∂μ :=
      fun i' j' => by
      have h := pull (Equiv.swap i' i) (Equiv.swap j' j) (fun _ => 1) (fun _ => 1) (fun _ => Or.inl rfl)
        (fun _ => Or.inl rfl) i' j' i' j'
      simpa using h
    have hsum : ∫ g, ∑ i, ∑ j, Q g i j * g i j ∂μ = m * n * ∫ g, Q g i j * g i j ∂μ := by
      rw [integral_finsetSum _ fun i _ => integrable_finsetSum _ fun j _ =>
        integrable_bounded_mul_entry v (hQm i j) (hC · i j) i j]
      have hrow : ∀ i' : Fin m, ∫ g, ∑ j', Q g i' j' * g i' j' ∂μ = n * ∫ g, Q g i j * g i j ∂μ := fun i' => by
        rw [integral_finsetSum _ fun j' _ => integrable_bounded_mul_entry v (hQm i' j') (hC · i' j') i' j']
        exact (Finset.sum_congr rfl fun j' _ => hdiag i' j').trans (by simp)
      exact (Finset.sum_congr rfl fun i' _ => hrow i').trans (by simp [mul_assoc])
    have hm : (m : ℝ) ≠ 0 := Nat.cast_ne_zero.2 (Fin.pos i).ne'
    have hn : (n : ℝ) ≠ 0 := Nat.cast_ne_zero.2 (Fin.pos j).ne'
    refine hderiv.congr_deriv ?_
    simp only [J, hsum]
    field_simp
  · refine hderiv.congr_deriv ?_
    suffices hz : ∫ g, Q g i j * g k l ∂μ = 0 by rw [hz, zero_div]
    by_cases hik : i = k
    · -- a sign flip of column l
      have hjl : j ≠ l := fun e => h ⟨hik, e⟩
      have hp := pull 1 1 (fun _ => 1) (fun c => if c = l then -1 else 1) (fun _ => Or.inl rfl)
        (fun c => by by_cases hc : c = l <;> simp [hc]) i j k l
      simp [hjl] at hp
      linarith
    · -- a sign flip of row k
      have hp := pull 1 1 (fun r => if r = k then -1 else 1) (fun _ => 1)
        (fun r => by by_cases hr : r = k <;> simp [hr]) (fun _ => Or.inl rfl) i j k l
      simp [hik] at hp
      linarith

theorem post_filter_muon_equivariant_identity_holds : post_filter_muon_equivariant_identity := by
  intro m n steps eps σ τ a b ha hb g
  exact PostFilter.orthogonalise_signedPerm steps eps σ τ ha hb g

theorem post_filter_muon_isotropic_susceptibility_identity_holds :
    post_filter_muon_isotropic_susceptibility_identity := by
  intro m n steps eps v heps hv hm hn μ R J
  obtain ⟨_, _, hle, hpos⟩ := post_filter_muon_descent_mean_identity_holds m n steps eps v heps hv hm hn
  have hvpos : (0 : ℝ) < v := NNReal.coe_pos.2 (pos_iff_ne_zero.2 hv)
  refine ⟨?_, ?_⟩
  · have hP : 0 < ∫ g, ∑ i, ∑ j, orthogonalise steps eps g i j * g i j ∂μ := by
      simp only [mul_comm (orthogonalise steps eps _ _ _)]
      exact lt_of_lt_of_le (by positivity) hle
    have hmn : (0 : ℝ) < m * n := by positivity
    exact div_pos hP (mul_pos hmn hvpos)
  · exact post_filter_invariant_susceptibility_identity_holds m n v (Real.sqrt ((121 / 100) ^ 2 * m))
      (orthogonalise steps eps) hv (continuous_orthogonalise steps heps).measurable
      (fun g i j => abs_orthogonalise_le steps heps g i j)
      (fun σ τ a b ha hb g => PostFilter.orthogonalise_signedPerm steps eps σ τ ha hb g)

end TensorEngine
