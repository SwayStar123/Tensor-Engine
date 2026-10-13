/- The μP limit of one SGD step of the one-hidden-layer network (Tensor Programs IV), in probability as the
   width n → ∞ (weights redrawn at every n: rows of an iid N(0, 1) array).

   * `out_init_limit`: f → 0 at init (μP readout 1/n); `chi_limit`: χ = ℓ'(f) → χ̊ = ℓ'(0).
   * `outAfter_limit`: f' → f̊' = E[(Z^v − η χ̊ φ(Z^h)) φ(Z^h̄ − η χ̊ ⟨ξ,ξ̄⟩/d Z^v φ'(Z^h))] (`outLimit`).
   * `featureChange_limit`: ms(h̄' − h̄) → (η χ̊ ⟨ξ,ξ̄⟩/d)² E φ'(Z^h)² (a positive empirical
     mean-square limit under the support and coefficient conditions);
     `featureChange_limit_pos`: positive derivative support and a nonzero coefficient make the limit positive.
   * `featureChange_ntk_limit`: under NTK scaling (readout 1/√n, lr η) ms(h̄' − h̄) → 0 (bounded ℓ').
   Hypotheses: φ Lipschitz, φ' measurable and bounded (tanh, sigmoid, relu with any value of relu'(0),
   gelu, silu: φ' need not be continuous, since one step of this network needs only an iid law of large
   numbers over rows, no Gaussian conditioning), ℓ' continuous at 0. -/
import Mathlib.Analysis.Real.Sqrt
import Mathlib.MeasureTheory.Integral.Bochner.Basic
import Mathlib.Probability.Moments.Basic
import Mathlib.Algebra.BigOperators.Ring.Finset
import TensorEngine.Proofs.Programs.Training.Step
import TensorEngine.Proofs.Programs.Training.ParamLLN
import TensorEngine.Proofs.ActLower.Gaussian
import TensorEngine.Proofs.Gelu.Gaussian

open MeasureTheory ProbabilityTheory Finset Filter Topology

noncomputable section

namespace TensorEngine.Programs.Training

variable {d : ℕ}

lemma hrow_eq (ξ : Fin d → ℝ) (r : Fin (d + 1) → ℝ) : hrow ξ r = hinit ξ (Fin.init r) := rfl

/-- ‖ξ‖₁ / √d: the linear growth constant of the pre-activation. -/
def inA (ξ : Fin d → ℝ) : ℝ := (∑ j, |ξ j|) * (1 / Real.sqrt d)

lemma inA_nonneg (ξ : Fin d → ℝ) : 0 ≤ inA ξ := by unfold inA; positivity

lemma abs_hrow_le (ξ : Fin d → ℝ) (r : Fin (d + 1) → ℝ) : |hrow ξ r| ≤ inA ξ * ‖r‖ := by
  unfold hrow inA
  have h0 : 0 ≤ 1 / Real.sqrt d := by positivity
  rw [abs_mul, abs_of_nonneg h0]
  have h : |∑ j, r j.castSucc * ξ j| ≤ (∑ j, |ξ j|) * ‖r‖ := by
    refine (abs_sum_le_sum_abs _ _).trans ?_
    rw [Finset.sum_mul]
    refine sum_le_sum fun j _ => ?_
    rw [abs_mul, mul_comm]
    exact mul_le_mul_of_nonneg_left (by simpa [Real.norm_eq_abs] using norm_le_pi_norm r j.castSucc)
      (abs_nonneg _)
  calc |∑ j, r j.castSucc * ξ j| * (1 / Real.sqrt d) ≤ (∑ j, |ξ j|) * ‖r‖ * (1 / Real.sqrt d) := by gcongr
    _ = (∑ j, |ξ j|) * (1 / Real.sqrt d) * ‖r‖ := by ring

lemma abs_vrow_le (r : Fin (d + 1) → ℝ) : |vrow r| ≤ ‖r‖ := by
  simpa [vrow, Real.norm_eq_abs] using norm_le_pi_norm r (Fin.last d)

lemma measurable_hrow (ξ : Fin d → ℝ) : Measurable (hrow ξ) := by
  unfold hrow
  fun_prop

lemma measurable_vrow : Measurable (vrow (d := d)) := measurable_pi_apply _

lemma le_one_add_norm {k : ℕ} (r : Fin k → ℝ) : ‖r‖ ≤ 1 + ‖r‖ := by linarith

/-! ### Gaussian integrals over the readout coordinate (Fubini over the last coordinate) -/

lemma integral_sq_std : ∫ x, x ^ 2 ∂(gaussianReal 0 1) = 1 := by
  have h := variance_eq_sub (memLp_id_gaussianReal' (μ := 0) (v := 1) 2 (by simp))
  simp only [variance_id_gaussianReal, id, integral_id_gaussianReal] at h
  have h' : ∫ x, x ^ 2 ∂(gaussianReal 0 1) = ((gaussianReal 0 1)[(fun x : ℝ => x) ^ 2]) := by
    simp [Pi.pow_apply]
  rw [h']
  simp at h
  linarith

/-- E[Z^v F(U-row)] = 0: the readout entry is centred and independent of the input-weight row. -/
lemma integral_vrow_mul (F : (Fin d → ℝ) → ℝ)
    (hF : Integrable (fun r : Fin (d + 1) → ℝ => vrow r * F (Fin.init r)) (stdPi (d + 1))) :
    ∫ r, vrow r * F (Fin.init r) ∂(stdPi (d + 1)) = 0 := by
  unfold stdPi at hF ⊢
  rw [Limits.integral_pi_snoc (fun _ => gaussianReal 0 1) hF]
  simp only [vrow, Fin.snoc_last, Fin.init_snoc]
  simp [integral_mul_const, integral_id_gaussianReal]

/-- E[(Z^v)² F(U-row)] = E F(U-row). -/
lemma integral_vrow_sq_mul (F : (Fin d → ℝ) → ℝ)
    (hF : Integrable (fun r : Fin (d + 1) → ℝ => vrow r ^ 2 * F (Fin.init r)) (stdPi (d + 1))) :
    ∫ r, vrow r ^ 2 * F (Fin.init r) ∂(stdPi (d + 1)) = ∫ u, F u ∂(stdPi d) := by
  unfold stdPi at hF ⊢
  rw [Limits.integral_pi_snoc (fun _ => gaussianReal 0 1) hF]
  simp only [vrow, Fin.snoc_last, Fin.init_snoc]
  simp only [integral_mul_const, integral_sq_std, one_mul]

/-! ### At init -/

/-- At init with the μP readout 1/n, f = (1/n) Σ_i v_i φ(h_i) → E[Z^v φ(Z^h)] = 0 in probability. -/
theorem out_init_limit {φ : ℝ → ℝ} {Lφ : ℝ} (hφ : ∀ x y, |φ x - φ y| ≤ Lφ * |x - y|) (ξ : Fin d → ℝ) :
    CvP (fun n => Limits.weightLaw n (d + 1)) (fun n E => out φ (1 / n) (Ue E) (ve E) ξ) 0 := by
  have hL := lip_nonneg hφ
  have hφc := continuous_of_lip hφ
  set f : (Fin (d + 1) → ℝ) → ℝ := fun r => vrow r * φ (hrow ξ r)
  have hfm : Measurable f := measurable_vrow.mul (hφc.measurable.comp (measurable_hrow ξ))
  have hfb : ∀ r, |f r| ≤ (|φ 0| + Lφ * inA ξ) * (1 + ‖r‖) ^ 2 := by
    intro r
    have h1 := abs_vrow_le r
    have h2 : |φ (hrow ξ r)| ≤ |φ 0| + Lφ * (inA ξ * ‖r‖) :=
      (abs_le_of_lip hφ (hrow ξ r)).trans (by gcongr; exact abs_hrow_le ξ r)
    have hA := inA_nonneg ξ
    have hs : ‖r‖ ≤ 1 + ‖r‖ := le_one_add_norm r
    simp only [f, abs_mul]
    have h3 : |φ (hrow ξ r)| ≤ |φ 0| + Lφ * (inA ξ * (1 + ‖r‖)) := h2.trans (by gcongr)
    have hs1 : 1 ≤ 1 + ‖r‖ := by linarith [norm_nonneg r]
    calc |vrow r| * |φ (hrow ξ r)| ≤ (1 + ‖r‖) * (|φ 0| + Lφ * (inA ξ * (1 + ‖r‖))) :=
          mul_le_mul (h1.trans hs) h3 (abs_nonneg _) (by positivity)
      _ = (1 + ‖r‖) * |φ 0| + Lφ * inA ξ * (1 + ‖r‖) ^ 2 := by ring
      _ ≤ (1 + ‖r‖) ^ 2 * |φ 0| + Lφ * inA ξ * (1 + ‖r‖) ^ 2 := by
          gcongr
          nlinarith
      _ = (|φ 0| + Lφ * inA ξ) * (1 + ‖r‖) ^ 2 := by ring
  have hmem := memLp_of_sq_bound hfm.aestronglyMeasurable _ hfb
  have h0 : ∫ r, f r ∂(stdPi (d + 1)) = 0 :=
    integral_vrow_mul (fun u => φ (hinit ξ u)) (hmem.integrable one_le_two)
  refine CvP.congr (fun n E => ?_) ((lln_memLp hmem).congr_lim h0)
  rw [out_mup]

/-- χ = ℓ'(f) → χ̊ = ℓ'(0) in probability (ℓ' continuous at 0). -/
theorem chi_limit {φ dloss : ℝ → ℝ} {Lφ : ℝ} (hφ : ∀ x y, |φ x - φ y| ≤ Lφ * |x - y|)
    (hℓ : ContinuousAt dloss 0) (ξ : Fin d → ℝ) :
    CvP (fun n => Limits.weightLaw n (d + 1)) (fun n E => chi φ dloss (1 / n) (Ue E) (ve E) ξ) (dloss 0) :=
  (out_init_limit hφ ξ).comp dloss hℓ

/-! ### After one μP SGD step -/

lemma stepMap_eq_affine (φ φ' : ℝ → ℝ) (η θ : ℝ) (ξ ξ' : Fin d → ℝ) (r : Fin (d + 1) → ℝ) :
    stepMap φ φ' η θ ξ ξ' r
      = (vrow r - θ * (η * φ (hrow ξ r)))
        * φ (hrow ξ' r - θ * (η * gram ξ ξ' * (vrow r * φ' (hrow ξ r)))) := by
  simp only [stepMap]
  rw [show η * θ * φ (hrow ξ r) = θ * (η * φ (hrow ξ r)) by ring,
    show η * θ * gram ξ ξ' * (vrow r * φ' (hrow ξ r)) = θ * (η * gram ξ ξ' * (vrow r * φ' (hrow ξ r))) by ring]

/-- **One μP SGD step, TP4 limit.** The output after one step on input ξ̄ converges in probability to
    f̊' = E[(Z^v − η χ̊ φ(Z^h)) φ(Z^h̄ − η χ̊ (⟨ξ,ξ̄⟩/d) Z^v φ'(Z^h))], χ̊ = ℓ'(0). -/
theorem outAfter_limit {φ φ' dloss : ℝ → ℝ} {Lφ M : ℝ} (hφ : ∀ x y, |φ x - φ y| ≤ Lφ * |x - y|)
    (hφ'm : Measurable φ') (hM : ∀ x, |φ' x| ≤ M) (hℓ : ContinuousAt dloss 0) (η : ℝ)
    (ξ ξ' : Fin d → ℝ) :
    CvP (fun n => Limits.weightLaw n (d + 1))
      (fun n E => outAfter φ φ' dloss (1 / n) (η * n) (η * n) (Ue E) (ve E) ξ ξ')
      (outLimit φ φ' η (dloss 0) ξ ξ') := by
  have hL := lip_nonneg hφ
  have hφc := continuous_of_lip hφ
  have hM0 : 0 ≤ M := (abs_nonneg _).trans (hM 0)
  have hA := inA_nonneg ξ
  have hA' := inA_nonneg ξ'
  set D : ℝ := 1 + inA ξ + inA ξ' + |η| * (|φ 0| + Lφ * inA ξ) + |η| * |gram ξ ξ'| * M with hD
  have hc1 : 0 ≤ |η| * (|φ 0| + Lφ * inA ξ) := by positivity
  have hc2 : 0 ≤ |η| * |gram ξ ξ'| * M := by positivity
  have hle : ∀ (c x : ℝ) (r : Fin (d + 1) → ℝ), 0 ≤ c → c ≤ D → x ≤ c * (1 + ‖r‖) → x ≤ D * (1 + ‖r‖) :=
    fun c x r _ hcD hx => hx.trans (mul_le_mul_of_nonneg_right hcD (by positivity))
  have hχ := chi_limit hφ hℓ ξ
  have h := lln_affine hφ (a := vrow) (b := fun r => η * φ (hrow ξ r)) (e := hrow ξ')
    (g := fun r => η * gram ξ ξ' * (vrow r * φ' (hrow ξ r)))
    measurable_vrow ((hφc.measurable.comp (measurable_hrow ξ)).const_mul η) (measurable_hrow ξ')
    ((measurable_vrow.mul (hφ'm.comp (measurable_hrow ξ))).const_mul _) (D := D)
    (fun r => hle 1 _ r zero_le_one (by linarith) (by linarith [abs_vrow_le r, le_one_add_norm r]))
    (fun r => by
      refine hle (|η| * (|φ 0| + Lφ * inA ξ)) _ r hc1 (by linarith) ?_
      have h2 : |φ (hrow ξ r)| ≤ |φ 0| + Lφ * (inA ξ * ‖r‖) :=
        (abs_le_of_lip hφ (hrow ξ r)).trans (by gcongr; exact abs_hrow_le ξ r)
      have hs : ‖r‖ ≤ 1 + ‖r‖ := le_one_add_norm r
      have hs1 : 1 ≤ 1 + ‖r‖ := by linarith [norm_nonneg r]
      rw [abs_mul]
      calc |η| * |φ (hrow ξ r)| ≤ |η| * (|φ 0| + Lφ * (inA ξ * ‖r‖)) := by gcongr
        _ ≤ |η| * (|φ 0| * (1 + ‖r‖) + Lφ * (inA ξ * (1 + ‖r‖))) := by
            gcongr
            nlinarith [abs_nonneg (φ 0)]
        _ = |η| * (|φ 0| + Lφ * inA ξ) * (1 + ‖r‖) := by ring)
    (fun r => hle (inA ξ') _ r hA' (by linarith)
      ((abs_hrow_le ξ' r).trans (mul_le_mul_of_nonneg_left (le_one_add_norm r) hA')))
    (fun r => by
      refine hle (|η| * |gram ξ ξ'| * M) _ r hc2 (by linarith) ?_
      simp only [abs_mul]
      calc |η| * |gram ξ ξ'| * (|vrow r| * |φ' (hrow ξ r)|) ≤ |η| * |gram ξ ξ'| * ((1 + ‖r‖) * M) := by
            gcongr
            · exact (abs_vrow_le r).trans (le_one_add_norm r)
            · exact hM _
        _ = |η| * |gram ξ ξ'| * M * (1 + ‖r‖) := by ring)
    (dloss 0) hχ
  refine CvP.congr (fun n E => ?_) (h.congr_lim ?_)
  · rw [outAfter_mup]
    congr 1
    refine Finset.sum_congr rfl fun i _ => ?_
    rw [stepMap_eq_affine]
  · unfold outLimit
    congr 1
    funext r
    rw [stepMap_eq_affine]

/-! ### The feature change -/

lemma memLp_featSq {φ' : ℝ → ℝ} {M : ℝ} (hφ'm : Measurable φ') (hM : ∀ x, |φ' x| ≤ M) (ξ : Fin d → ℝ) :
    MemLp (fun r : Fin (d + 1) → ℝ => (vrow r * φ' (hrow ξ r)) ^ 2) 2 (stdPi (d + 1)) := by
  have hM0 : 0 ≤ M := (abs_nonneg _).trans (hM 0)
  refine memLp_of_sq_bound ((measurable_vrow.mul (hφ'm.comp (measurable_hrow ξ))).pow_const 2).aestronglyMeasurable
    (M ^ 2) fun r => ?_
  rw [abs_pow, abs_mul]
  have h1 : |vrow r| ≤ 1 + ‖r‖ := (abs_vrow_le r).trans (le_one_add_norm r)
  calc (|vrow r| * |φ' (hrow ξ r)|) ^ 2 ≤ ((1 + ‖r‖) * M) ^ 2 := by
        gcongr
        exact hM _
    _ = M ^ 2 * (1 + ‖r‖) ^ 2 := by ring

/-- E[(Z^v φ'(Z^h))²] = E[φ'(Z^h)²]. -/
lemma integral_featSq {φ' : ℝ → ℝ} {M : ℝ} (hφ'm : Measurable φ') (hM : ∀ x, |φ' x| ≤ M) (ξ : Fin d → ℝ) :
    ∫ r, (vrow r * φ' (hrow ξ r)) ^ 2 ∂(stdPi (d + 1)) = ∫ u, φ' (hinit ξ u) ^ 2 ∂(stdPi d) := by
  have h := integral_vrow_sq_mul (d := d) (fun u => φ' (hinit ξ u) ^ 2)
    (by
      refine ((memLp_featSq hφ'm hM ξ).integrable one_le_two).congr (Eventually.of_forall fun r => ?_)
      simp only [hrow_eq]
      ring)
  rw [← h]
  congr 1
  funext r
  rw [hrow_eq]
  ring

/-- **Feature learning.** Under μP the mean square of the feature change h̄' − h̄ (on any input ξ̄)
    converges to (η χ̊ ⟨ξ,ξ̄⟩/d)² E φ'(Z^h)², Z^h ~ N(0, |ξ|²/d): a positive empirical
    mean-square limit under the support and coefficient conditions. -/
theorem featureChange_limit {φ φ' dloss : ℝ → ℝ} {Lφ M : ℝ} (hφ : ∀ x y, |φ x - φ y| ≤ Lφ * |x - y|)
    (hφ'm : Measurable φ') (hM : ∀ x, |φ' x| ≤ M) (hℓ : ContinuousAt dloss 0) (η : ℝ)
    (ξ ξ' : Fin d → ℝ) :
    CvP (fun n => Limits.weightLaw n (d + 1))
      (fun n E => Ops.meanSquare n
        (fun i => hidAfter φ φ' dloss (1 / n) (η * n) (Ue E) (ve E) ξ ξ' i - hid (Ue E) ξ' i))
      ((η * dloss 0 * gram ξ ξ') ^ 2 * ∫ u, φ' (hinit ξ u) ^ 2 ∂(stdPi d)) := by
  have hχ := chi_limit hφ hℓ ξ
  have hc := hχ.comp (fun c => (η * c * gram ξ ξ') ^ 2) (by fun_prop)
  have hav := lln_memLp (memLp_featSq hφ'm hM ξ)
  rw [integral_featSq hφ'm hM ξ] at hav
  refine CvP.congr (fun n E => ?_) (hc.mul hav)
  rw [Ops.meanSquare_eq]
  simp only [featureChange_mup]
  rw [← mul_div_assoc, Finset.mul_sum]
  congr 1
  refine Finset.sum_congr rfl fun i _ => ?_
  ring

/-- Positive derivative-support measure and a nonzero coefficient imply a positive square-moment limit. -/
theorem featureChange_limit_pos {φ' : ℝ → ℝ} {M : ℝ} (hφ'm : Measurable φ') (hM : ∀ x, |φ' x| ≤ M)
    (ξ : Fin d → ℝ) (hne : 0 < (stdPi d) {u | φ' (hinit ξ u) ≠ 0}) {c : ℝ} (hc : c ≠ 0) :
    0 < c ^ 2 * ∫ u, φ' (hinit ξ u) ^ 2 ∂(stdPi d) := by
  refine mul_pos (by positivity) ?_
  have hint : Integrable (fun u => φ' (hinit ξ u) ^ 2) (stdPi d) := by
    refine Integrable.of_bound (C := M ^ 2) ?_ (Eventually.of_forall fun u => ?_)
    · have : Measurable (hinit ξ) := by unfold hinit; fun_prop
      exact ((hφ'm.comp this).pow_const 2).aestronglyMeasurable
    · rw [Real.norm_eq_abs, abs_pow]
      exact pow_le_pow_left₀ (abs_nonneg _) (hM _) 2
  rw [integral_pos_iff_support_of_nonneg (fun u => sq_nonneg _) hint]
  have hs : Function.support (fun u => φ' (hinit ξ u) ^ 2) = {u | φ' (hinit ξ u) ≠ 0} := by
    ext u
    simp [Function.mem_support]
  rwa [hs]

/-- ReLU's derivative has a positive square moment at every nondegenerate centred Gaussian. -/
theorem relu_deriv_gaussian_pos (v : NNReal) (hv : v ≠ 0) :
    0 < ∫ z, (Ops.reluVjp 1 z) ^ 2 ∂(gaussianReal 0 v) := by
  rw [ActLower.gauss_reluVjp_sq v hv]
  norm_num

/-- SiLU's derivative has a uniformly positive square moment, including at a degenerate Gaussian. -/
theorem silu_deriv_gaussian_pos (v : NNReal) :
    0 < ∫ z, (Ops.siluVjp 1 z) ^ 2 ∂(gaussianReal 0 v) := by
  have h := (ActLower.gauss_siluVjp_sq v).1
  norm_num at h
  linarith

/-- Exact GELU's derivative has a uniformly positive square moment, including at a degenerate Gaussian. -/
theorem gelu_deriv_gaussian_pos (v : NNReal) :
    0 < ∫ z, (Gelu.geluD z) ^ 2 ∂(gaussianReal 0 v) := by
  have h := (Gelu.gauss_geluVjp_sq v).1
  simpa [Gelu.geluVjp_one] using lt_of_lt_of_le (by norm_num : (0 : ℝ) < 1 / 4) h

/-- **Contrast: NTK scaling** (readout multiplier 1/√n, learning rate η for the input weights). With a
    bounded loss derivative (|ℓ'| ≤ B, e.g. logistic loss), ms(h̄' − h̄) → 0: no feature learning. -/
theorem featureChange_ntk_limit {φ φ' dloss : ℝ → ℝ} {M B : ℝ} (hφ'm : Measurable φ')
    (hM : ∀ x, |φ' x| ≤ M) (hB : ∀ x, |dloss x| ≤ B) (η : ℝ) (ξ ξ' : Fin d → ℝ) :
    CvP (fun n => Limits.weightLaw n (d + 1))
      (fun n E => Ops.meanSquare n
        (fun i => hidAfter φ φ' dloss (1 / Real.sqrt n) η (Ue E) (ve E) ξ ξ' i - hid (Ue E) ξ' i))
      0 := by
  set μ2 := ∫ r, (vrow r * φ' (hrow ξ r)) ^ 2 ∂(stdPi (d + 1))
  set c := (η * B * gram ξ ξ') ^ 2 * (|μ2| + 1)
  have hav := lln_memLp (memLp_featSq hφ'm hM ξ)
  intro ε hε
  have hsmall : ∀ᶠ n : ℕ in atTop, c / n < ε :=
    (tendsto_const_div_atTop_nhds_zero_nat c).eventually (gt_mem_nhds hε)
  refine tendsto_of_tendsto_of_tendsto_of_le_of_le' tendsto_const_nhds (hav 1 one_pos)
    (Eventually.of_forall fun n => zero_le) ?_
  filter_upwards [hsmall] with n hn
  refine measure_mono fun E hE => ?_
  simp only [Set.mem_setOf_eq] at hE ⊢
  by_contra hlt
  rw [not_le] at hlt
  have hX : Ops.meanSquare n
      (fun i => hidAfter φ φ' dloss (1 / Real.sqrt n) η (Ue E) (ve E) ξ ξ' i - hid (Ue E) ξ' i)
      = (η * chi φ dloss (1 / Real.sqrt n) (Ue E) (ve E) ξ * gram ξ ξ') ^ 2
        * ((∑ i, (vrow (E i) * φ' (hrow ξ (E i))) ^ 2) / n) / n := by
    rw [Ops.meanSquare_eq]
    simp only [featureChange_ntk]
    have hs : (1 / Real.sqrt n) ^ 2 = 1 / n := by
      rw [div_pow, one_pow, Real.sq_sqrt (Nat.cast_nonneg _)]
    set K := η * chi φ dloss (1 / Real.sqrt n) (Ue E) (ve E) ξ * gram ξ ξ'
    have hterm : ∀ y : ℝ, (-K * (1 / Real.sqrt n) * y) ^ 2 = K ^ 2 * y ^ 2 * (1 / n) := fun y => by
      rw [← hs]
      ring
    simp only [hterm]
    rw [← Finset.sum_mul, ← Finset.mul_sum]
    ring
  set A := (∑ i, (vrow (E i) * φ' (hrow ξ (E i))) ^ 2) / n
  have hA0 : 0 ≤ A := by positivity
  have hAle : A ≤ |μ2| + 1 := by
    have := (abs_lt.1 hlt).2
    linarith [le_abs_self μ2]
  have hχ : |chi φ dloss (1 / Real.sqrt n) (Ue E) (ve E) ξ| ≤ B := hB _
  have hB0 : 0 ≤ B := (abs_nonneg _).trans (hB 0)
  rw [hX, sub_zero, abs_of_nonneg (by positivity)] at hE
  have hsq : (η * chi φ dloss (1 / Real.sqrt n) (Ue E) (ve E) ξ * gram ξ ξ') ^ 2 ≤ (η * B * gram ξ ξ') ^ 2 := by
    have hχ2 : chi φ dloss (1 / Real.sqrt n) (Ue E) (ve E) ξ ^ 2 ≤ B ^ 2 := by
      rw [sq_le_sq, abs_of_nonneg hB0]
      exact hχ
    rw [mul_pow, mul_pow, mul_pow, mul_pow]
    exact mul_le_mul_of_nonneg_right (mul_le_mul_of_nonneg_left hχ2 (sq_nonneg _)) (sq_nonneg _)
  have hnum : (η * chi φ dloss (1 / Real.sqrt n) (Ue E) (ve E) ξ * gram ξ ξ') ^ 2 * A ≤ c :=
    mul_le_mul hsq hAle hA0 (sq_nonneg _)
  have : (η * chi φ dloss (1 / Real.sqrt n) (Ue E) (ve E) ξ * gram ξ ξ') ^ 2 * A / n ≤ c / n :=
    div_le_div_of_nonneg_right hnum (Nat.cast_nonneg n)
  linarith

end TensorEngine.Programs.Training
