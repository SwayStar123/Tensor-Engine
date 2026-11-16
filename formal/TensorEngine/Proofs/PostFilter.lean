/- Proofs for the post-filter clock certificates generated from `tensor_engine/claims/post_filter.py`. -/
import Mathlib.MeasureTheory.Integral.Pi
import TensorEngine.Generated.PostFilter
import TensorEngine.Proofs.Capture
import TensorEngine.Proofs.Gelu.Cdf
import TensorEngine.Proofs.MuonBatch.RankCap
import TensorEngine.Proofs.PostFilter.CoordShift
import TensorEngine.Proofs.PostFilter.DiagBlock
import TensorEngine.Proofs.PostFilter.GaussFilter
import TensorEngine.Proofs.PostFilter.Nesterov
import TensorEngine.Proofs.PostFilter.OneSvd
import TensorEngine.Proofs.PostFilter.OuOptimum
import TensorEngine.Proofs.PostFilter.SignAverage
import TensorEngine.Proofs.PostFilter.QuinticDamping
import TensorEngine.Proofs.Updates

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

/-! ### A linear filter: the susceptibility scales by c / √v at the damping eps / √v -/

theorem linear_filter_susceptibility_identity_holds : linear_filter_susceptibility_identity := by
  intro m n T steps eps V w heps hV hm hn hv c v ν μ R i j
  set s := Real.sqrt v with hs
  have hs0 : 0 < s := Real.sqrt_pos.2 hv
  have hs2 : s ^ 2 = v := Real.sq_sqrt hv.le
  have heps' : 0 < eps / s := div_pos heps hs0
  let E : Fin m → Fin n → ℝ := Pi.single i (Pi.single j 1)
  let R1 : ℝ → ℝ := fun τ => ∫ g, orthogonalise steps (eps / s) (g + τ • E) i j ∂μ
  have hF : Continuous fun z : Fin m → Fin n → Fin T → ℝ => fun a b => ∑ t, w t * z a b t := by fun_prop
  have hlaw : ν.map (fun z a b => ∑ t, w t * z a b t) = μ.map (fun g a b => s * g a b) := by
    rw [PostFilter.matrix_filter_law, PostFilter.matrix_scale_law, hs2]
  have hR : ∀ τ, R i j τ = R1 ((c / s) * τ) := by
    intro τ
    let H : (Fin m → Fin n → ℝ) → ℝ := fun g => orthogonalise steps eps (g + (c * τ) • E) i j
    have hH : Continuous H := (continuous_orthogonalise_entry steps heps i j).comp (continuous_id.add continuous_const)
    have h1 : R i j τ = ∫ z, H (fun a b => ∑ t, w t * z a b t) ∂ν := by
      refine integral_congr_ae (Filter.Eventually.of_forall fun z => ?_)
      show orthogonalise steps eps _ i j = orthogonalise steps eps _ i j
      congr 2
      funext a b
      simp only [Pi.add_apply, Pi.smul_apply, smul_eq_mul, mul_add, Finset.sum_add_distrib, c, E]
      rw [← Finset.sum_mul]
      ring
    have h2 : ∫ z, H (fun a b => ∑ t, w t * z a b t) ∂ν = ∫ g, H g ∂(μ.map (fun g a b => s * g a b)) := by
      rw [← hlaw, integral_map hF.measurable.aemeasurable hH.aestronglyMeasurable]
    have hscale : Continuous fun g : Fin m → Fin n → ℝ => fun a b => s * g a b := by fun_prop
    rw [h1, h2, integral_map hscale.measurable.aemeasurable hH.aestronglyMeasurable]
    refine integral_congr_ae (Filter.Eventually.of_forall fun g => ?_)
    have key := post_filter_muon_scale_identity_holds m n steps s (eps / s) (g + ((c / s) * τ) • E) hs0
    rw [mul_div_cancel₀ _ hs0.ne'] at key
    have hg : s • (g + ((c / s) * τ) • E) = (fun a b => s * g a b) + (c * τ) • E := by
      funext a b
      simp only [Pi.smul_apply, Pi.add_apply, smul_eq_mul, mul_add]
      field_simp
    rw [hg] at key
    show orthogonalise steps eps _ i j = orthogonalise steps (eps / s) _ i j
    rw [← key]
  obtain ⟨hent, _⟩ := post_filter_muon_susceptibility_trace_identity_holds m n steps (eps / s) V heps' hV hm hn
  have hlin : HasDerivAt (fun τ : ℝ => (c / s) * τ) (c / s) 0 := by
    simpa using (hasDerivAt_id (0 : ℝ)).const_mul (c / s)
  have hcomp : HasDerivAt R1 ((∫ g, g i j * orthogonalise steps (eps / s) g i j ∂μ) / V) ((c / s) * 0) := by
    rw [mul_zero]
    exact hent i j
  have := hcomp.comp 0 hlin
  have hfun : R i j = R1 ∘ fun τ : ℝ => (c / s) * τ := funext hR
  rw [hfun]
  convert this using 1
  rw [mul_comm]

/-! ### The quintic's slope and the Frobenius normalisation's diagonal block -/

theorem quintic_deriv_rational_identity_holds : quintic_deriv_rational_identity := by
  unfold quintic_deriv_rational_identity
  intro p x Dq
  exact ⟨fun h hh => PostFilter.hasDerivAt_quintic_five h hh, PostFilter.quintic_slope_neg 2 (Or.inl rfl),
    PostFilter.quintic_slope_neg 4 (Or.inr (Or.inl rfl)), PostFilter.quintic_slope_neg 25600 (Or.inr (Or.inr rfl))⟩

theorem quintic_ge_linear_identity_holds : quintic_ge_linear_identity := by
  intro k t h0 h1
  obtain ⟨hlo, _⟩ := newton_schulz_band_identity_holds.2 k t h0 (by linarith)
  refine le_trans (le_min ?_ ?_) hlo
  · have hg : (1 : ℝ) ≤ (321 / 100) ^ k := one_le_pow₀ (by norm_num)
    nlinarith
  · nlinarith

theorem diag_block_psd_identity_holds : diag_block_psd_identity := by
  intro n d u α hd hu hα M μ ν
  have hpsd : M.PosSemidef ↔ α * (1 + Real.sqrt (μ * ν)) ≤ 2 := by
    rw [show M = PostFilter.diagBlock d u α from rfl, PostFilter.diagBlock_psd_iff]
    exact PostFilter.form_nonneg_iff hd hu hα
  refine ⟨hpsd, fun hα1 => ?_⟩
  subst hα1
  have par_psd : (∃ c : ℝ, ∀ i, d i * u i = c * u i) → M.PosSemidef := by
    rintro ⟨c, hc⟩
    rw [hpsd]
    have h1 : μ * ν = 1 := PostFilter.mu_nu_of_parallel hd hu hc
    rw [h1, Real.sqrt_one]
    norm_num
  have psd_par : M.PosSemidef → ∃ c : ℝ, ∀ i, d i * u i = c * u i := by
    intro h
    have h0 : dotProduct u (Matrix.mulVec M u) = 0 := by
      rw [show M = PostFilter.diagBlock d u 1 from rfl, PostFilter.diagBlock_quad]
      exact PostFilter.form_self d u hu
    have hz := (h.dotProduct_mulVec_zero_iff (x := u)).1 (by simpa using h0)
    refine ⟨μ, fun i => ?_⟩
    have := congrFun hz i
    rw [show M = PostFilter.diagBlock d u 1 from rfl, PostFilter.diagBlock_mulVec_self d u hu i] at this
    have h2 : (d i * u i - PostFilter.mu d u * u i) / 2 = 0 := this
    show d i * u i = PostFilter.mu d u * u i
    linarith
  constructor
  · rintro ⟨hn, _⟩ hc
    exact hn (par_psd hc)
  · intro hn
    refine ⟨fun h => hn (psd_par h), ?_⟩
    have hi : ∃ i, u i ^ 2 < 1 := by
      by_contra H
      push Not at H
      have hsub : ∀ i j : Fin n, i = j := by
        intro i j
        by_contra hij
        have h2 : u i ^ 2 + u j ^ 2 ≤ ∑ k, u k ^ 2 := by
          rw [← Finset.sum_pair (f := fun k => u k ^ 2) hij]
          exact Finset.sum_le_sum_of_subset_of_nonneg (Finset.subset_univ _) fun k _ _ => sq_nonneg _
        linarith [H i, H j]
      obtain ⟨i0, _⟩ := PostFilter.exists_ne_zero hu
      exact hn ⟨d i0, fun i => by rw [hsub i i0]⟩
    obtain ⟨i, hi⟩ := hi
    refine ⟨Pi.single i 1, ?_⟩
    rw [show M = PostFilter.diagBlock d u 1 from rfl, PostFilter.diagBlock_quad]
    have hform : PostFilter.diagForm d u 1 (Pi.single i 1) = d i * (1 - u i ^ 2) := by
      simp [PostFilter.diagForm, Pi.single_apply]
      ring
    rw [hform]
    exact mul_pos (hd i) (by linarith)

/-! ### The Nesterov taps, their affine-drift response and the quintic's sup bound -/

theorem nesterov_filter_constants_identity_holds : nesterov_filter_constants_identity := by
  unfold nesterov_filter_constants_identity
  constructor
  · intro β h0 h1 w
    exact ⟨fun T => ⟨PostFilter.nesterov_sum_c β h1.ne T, PostFilter.nesterov_sum_v β (by nlinarith) T,
      PostFilter.nesterov_sum_l β h1.ne T⟩, PostFilter.hasSum_nesterov_c h0 h1, PostFilter.hasSum_nesterov_v h0 h1,
      PostFilter.hasSum_nesterov_l h0 h1⟩
  · intro ρ2
    refine ⟨?_, ?_, ?_⟩ <;> simp only [ρ2] <;> norm_num

theorem affine_drift_filter_identity_holds : affine_drift_filter_identity := by
  unfold affine_drift_filter_identity
  constructor
  · intro T w μ d
    have e : ∀ j : ℕ, w j * (μ - j * d) = w j * μ - ((j : ℝ) * w j) * d := fun j => by ring
    simp only [e, Finset.sum_sub_distrib, ← Finset.sum_mul]
  · intro β μ d h0 h1 w
    have hβ : β ≠ 1 := h1.ne
    have e : ∀ j : ℕ, w j * (μ - j * d) = w j * μ - ((j : ℝ) * w j) * d := fun j => by ring
    have h1' : (1 : ℝ) - β ≠ 0 := sub_ne_zero.2 hβ.symm
    refine ⟨fun T => ?_, ?_, ?_⟩
    · simp only [e, Finset.sum_sub_distrib, ← Finset.sum_mul]
      rw [show ∑ j ∈ Finset.range (T + 1), w j = _ from PostFilter.nesterov_sum_c β hβ T,
        show ∑ j ∈ Finset.range (T + 1), (j : ℝ) * w j = _ from PostFilter.nesterov_sum_l β hβ T]
    · simp only [e]
      exact ((PostFilter.hasSum_nesterov_c h0 h1).mul_right μ).sub ((PostFilter.hasSum_nesterov_l h0 h1).mul_right d)
    · field_simp

theorem quintic_iterate_bound_identity_holds : quintic_iterate_bound_identity := by
  refine ⟨fun t h0 h1 => ⟨PostFilter.quintic_nonneg h0, PostFilter.quintic_le_five_fourths h0 h1⟩, fun t h0 h1 => ?_⟩
  obtain ⟨a, b, c⟩ := PostFilter.quintic_iterate_bound h0 (by linarith) 5
  exact ⟨a, le_min b c⟩

/-! ### P91 (47) and P92 (9.4): the quintic's equal-arm slope and its deviation from linear -/

theorem quintic_h_deriv_rational_identity_holds : quintic_h_deriv_rational_identity := by
  unfold quintic_h_deriv_rational_identity
  intro p x U V h
  refine ⟨fun r hr => ⟨?_, PostFilter.hasDerivAt_quintic_five_sqrt r hr, PostFilter.hasDerivAt_quintic_h r hr⟩,
    PostFilter.quintic_h_neg⟩
  have h5 := PostFilter.quintic_iterate_eq_mul 5 (Real.sqrt r)
  rw [Real.sq_sqrt hr.le] at h5
  exact h5

theorem ns_universal_damping_301_identity_holds : ns_universal_damping_301_identity := by
  unfold ns_universal_damping_301_identity
  intro p K0
  obtain ⟨hK, h301⟩ := PostFilter.damping_arith
  refine ⟨fun t ht => ⟨_, (PostFilter.quintic_deriv_dev ht).1, (PostFilter.quintic_deriv_dev ht).2⟩, hK,
    by norm_num, fun e he => PostFilter.damping_bracket hK he⟩

theorem one_svd_diag_derivative_identity_holds : one_svd_diag_derivative_identity := by
  intro n N c t H Ψ q dd
  exact ⟨fun x y h => PostFilter.dd_quotient c N h, PostFilter.hasDerivAt_oddPoly c N,
    fun i k => PostFilter.psi_diag_deriv t H c N i k⟩

theorem nesterov_hermite_multiplier_identity_holds : nesterov_hermite_multiplier_identity := by
  unfold nesterov_hermite_multiplier_identity
  constructor
  · intro β h0 h1 w v r1
    have hv := PostFilter.nesterov_v_pos h0 h1
    have h1' : (1 : ℝ) - β ≠ 0 := sub_ne_zero.2 h1.ne'
    have hb2 : (1 : ℝ) - β ^ 2 ≠ 0 := by nlinarith
    have hvne : v ≠ 0 := hv.ne'
    refine ⟨?_, fun l => ?_, fun q hq => ?_, ?_⟩
    · have := PostFilter.hasSum_nesterov_v h0 h1
      rwa [← PostFilter.nesterov_v_form h0 h1] at this
    · have := PostFilter.hasSum_nesterov_lag h0 h1 l
      have e : v * (r1 * β ^ l) = β ^ l * ((1 + β) * β ^ 2 + β ^ 5 / (1 - β ^ 2)) := by
        rw [show r1 = ((1 + β) * β ^ 2 + β ^ 5 / (1 - β ^ 2)) / v from rfl]
        field_simp
      rw [e]
      exact this
    · have hq0 : β ^ q < 1 := pow_lt_one₀ h0 h1 (by omega)
      have := (hasSum_geometric_of_lt_one (pow_nonneg h0 q) hq0).mul_left (r1 ^ q)
      convert this using 1
      · funext l
        rw [mul_pow, ← pow_mul, ← pow_mul, mul_comm l q]
      · rw [div_eq_mul_inv]
    · have hb2p : 0 < 1 - β ^ 2 := by nlinarith
      have hN : 1 + 2 * β - 2 * β ^ 3 ≠ 0 := by
        have := mul_nonneg h0 hb2p.le
        nlinarith
      have hvf := PostFilter.nesterov_v_form h0 h1
      simp only [r1, v, hvf]
      field_simp
      ring
  · intro r1f A
    refine ⟨?_, ?_, ?_, ?_, ?_, ?_⟩ <;> simp only [A, r1f] <;> norm_num [abs_le]

theorem self_induced_snr_closed_form_identity_holds : self_induced_snr_closed_form_identity := by
  intro a b δ c k s l N K H D A B C0
  have mat : ∀ (M₁ M₂ : Matrix (Fin 2) (Fin 2) ℝ), (∀ i j, M₁ i j = M₂ i j) → M₁ = M₂ := fun _ _ h => by
    ext i j
    exact h i j
  refine ⟨?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
  · apply mat
    intro i j
    fin_cases i <;> fin_cases j <;>
      simp only [A, B, C0, K, H, δ, c, k, Matrix.mul_apply, Fin.sum_univ_two, Matrix.transpose_apply,
        Matrix.sub_apply, Matrix.smul_apply, Matrix.vecMulVec_apply, Matrix.of_apply, Matrix.cons_val',
        Matrix.cons_val_zero, Matrix.cons_val_one, Matrix.cons_val_fin_one, Matrix.empty_val',
        smul_eq_mul, Fin.zero_eta, Fin.mk_one, Fin.isValue] <;> ring
  · ext i
    fin_cases i <;>
      simp [A, B, D, δ, c, l, Matrix.mulVec, dotProduct, Fin.sum_univ_two, Matrix.sub_apply, Matrix.one_apply] <;> ring
  · simp [A, D, δ, c, l, Matrix.det_fin_two]
    ring
  · simp [A, c, Matrix.det_fin_two, Matrix.trace_fin_two]
    ring
  · simp [A, H, c, k, Matrix.det_fin_two, Matrix.trace_fin_two]
    ring
  · simp [A, K, δ, c, Matrix.det_fin_two]
    ring
  · simp only [K, H, δ, c, k, N]
    ring
  · intro hs
    simp only [c, N, s] at hs ⊢
    field_simp
    ring
  · intro hs hD
    field_simp
    simp only [c, l, δ, s, D]
    ring
  · intro hs hN hK hH hD
    field_simp
    simp only [c, k, l, δ, s, N, K, H, D]
    ring
  · intro hb ha
    subst hb
    have h2 : (2 : ℝ) - a ≠ 0 := sub_ne_zero.2 (Ne.symm ha)
    simp only [c, k, l, δ, s, N, K, H, D]
    norm_num
    field_simp
    ring

theorem ou_optimum_unique_identity_holds : ou_optimum_unique_identity := by
  intro R hR F0 F1
  refine ⟨?_, fun z => PostFilter.hasDerivAt_ouF hR z, fun z => PostFilter.hasDerivAt_ouF' z, ?_⟩
  · obtain ⟨z, hz, hr⟩ := PostFilter.ou_root_exists hR
    exact ⟨z, ⟨hz, hr⟩, fun y hy => PostFilter.ou_root_unique hy.2 hr⟩
  · intro z0 _ h0
    exact ⟨PostFilter.ou_second h0, fun z hz => PostFilter.ou_min hR h0 hz⟩

theorem cubic_step_sign_average_identity_holds : cubic_step_sign_average_identity := by
  intro m n M i j a b ε hb hε hR R G
  have hsum : (∑ e : Fin m → Fin n → Bool, G e i j * ∑ l, ∑ k, G e i k * G e l k * G e l j) / 2 ^ (m * n)
      = M i j ^ 2 * (∑ k, M i k ^ 2 + ∑ l, M l j ^ 2 - M i j ^ 2) := by
    have := PostFilter.sum_cubic M i j
    rw [div_eq_iff (by positivity)]
    rw [mul_comm]
    exact this
  refine ⟨hsum, ?_, PostFilter.cubic_step_average M i j a b ε hb hε hR, fun u h0 h1 => ?_⟩
  · have hR2 : R ^ 2 = ∑ p, ∑ q, M p q ^ 2 :=
      Real.sq_sqrt (Finset.sum_nonneg fun _ _ => Finset.sum_nonneg fun _ _ => sq_nonneg _)
    rw [hR2]
    exact mul_le_mul_of_nonneg_left (PostFilter.row_col_le M i j) (sq_nonneg _)
  · nlinarith [mul_nonneg h0 (sub_nonneg.2 h1)]

end TensorEngine
