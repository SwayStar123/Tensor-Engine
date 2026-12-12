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
import TensorEngine.Proofs.Gelu.Gaussian
import TensorEngine.Proofs.Programs.NonSmooth.RegLLN
import TensorEngine.Proofs.Programs.NonSmooth.Scalar
import TensorEngine.Proofs.Programs.Training.Step

open MeasureTheory ProbabilityTheory Finset Filter Topology

noncomputable section

namespace TensorEngine.Programs.Training

open GenX.NonSmooth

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

lemma reg_hu {Θ : Type*} [SeminormedAddCommGroup Θ] {θ₀ : Θ}
    {u : Θ → (Fin (d + 1) → ℝ) → Fin d → ℝ}
    (hu' : ∀ j, LocReg (fun θ r => u θ r j) θ₀) (x : Fin d → ℝ) :
    LocReg (fun θ r => hu (u θ r) x) θ₀ :=
  (LocReg.finset_sum Finset.univ fun j _ => (hu' j).mul (LocReg.const (x j))).mul (LocReg.const (1 / Real.sqrt d))

section Rows

variable {Θ : Type*} [SeminormedAddCommGroup Θ] {θ₀ : Θ}

lemma reg_hrow (ξ : Fin d → ℝ) : LocReg (fun _ r => hrow ξ r) θ₀ :=
  reg_hu (u := fun _ r => Fin.init r) (fun j => LocReg.of_pl (pseudoLipschitz_coord j.castSucc)) ξ

lemma reg_vrow : LocReg (K := d + 1) (fun _ r => vrow r) θ₀ :=
  LocReg.of_pl (pseudoLipschitz_coord (Fin.last d))

/-- The derivative is only evaluated on the initial row. -/
lemma reg_feat {φ' : ℝ → ℝ} {M : ℝ} (hm : Measurable φ') (hM : ∀ x, |φ' x| ≤ M) (ξ : Fin d → ℝ) :
    LocReg (fun _ r => vrow r * φ' (hrow ξ r)) θ₀ :=
  reg_vrow.mul (LocReg.of_row (hm.comp (measurable_hrow ξ)) ((abs_nonneg _).trans (hM 0)) 0
    fun r => by simpa using hM (hrow ξ r))

end Rows

lemma reg_scalar {k : ℕ} (c : ℝ) : LocReg (K := k) (fun θ _ => θ) c :=
  LocReg.param fun _ _ => le_of_eq (Real.norm_eq_abs _).symm

lemma memLp_out_row {φ : ℝ → ℝ} {Lφ : ℝ} (hφ : ∀ x y, |φ x - φ y| ≤ Lφ * |x - y|) (ξ : Fin d → ℝ) :
    MemLp (fun r : Fin (d + 1) → ℝ => vrow r * φ (hrow ξ r)) 2 (stdPi (d + 1)) :=
  ((reg_vrow (θ₀ := (0 : ℝ))).mul ((reg_hrow ξ).comp hφ)).memLp

lemma integral_out_row {φ : ℝ → ℝ} {Lφ : ℝ} (hφ : ∀ x y, |φ x - φ y| ≤ Lφ * |x - y|) (ξ : Fin d → ℝ) :
    ∫ r, vrow r * φ (hrow ξ r) ∂(stdPi (d + 1)) = 0 :=
  integral_vrow_mul (fun u => φ (hinit ξ u)) ((memLp_out_row hφ ξ).integrable one_le_two)

/-! ### At init -/

/-- At init with the μP readout 1/n, f = (1/n) Σ_i v_i φ(h_i) → E[Z^v φ(Z^h)] = 0 in probability. -/
theorem out_init_limit {φ : ℝ → ℝ} {Lφ : ℝ} (hφ : ∀ x y, |φ x - φ y| ≤ Lφ * |x - y|) (ξ : Fin d → ℝ) :
    CvP (fun n => Limits.weightLaw n (d + 1)) (fun n E => out φ (1 / n) (Ue E) (ve E) ξ) 0 := by
  refine CvP.congr (fun n E => ?_) ((CvP.pi_mean _ (memLp_out_row hφ ξ)).congr_lim (integral_out_row hφ ξ))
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
  have hc := (reg_scalar (k := d + 1) (dloss 0)).const_mul η
  have hr : LocReg (fun θ r => stepMap φ φ' η θ ξ ξ' r) (dloss 0) :=
    (reg_vrow.sub (hc.mul ((reg_hrow ξ).comp hφ))).mul
      (((reg_hrow ξ').sub ((hc.mul (LocReg.const (gram ξ ξ'))).mul (reg_feat hφ'm hM ξ))).comp hφ)
  refine CvP.congr (fun n E => (outAfter_mup φ φ' dloss η E ξ ξ').symm)
    (lln_param_reg hr (fun n E => chi φ dloss (1 / n) (Ue E) (ve E) ξ) ?_)
  simpa only [CvP, Real.norm_eq_abs] using chi_limit hφ hℓ ξ

/-! ### The feature change -/

lemma memLp_featSq {φ' : ℝ → ℝ} {M : ℝ} (hφ'm : Measurable φ') (hM : ∀ x, |φ' x| ≤ M) (ξ : Fin d → ℝ) :
    MemLp (fun r : Fin (d + 1) → ℝ => (vrow r * φ' (hrow ξ r)) ^ 2) 2 (stdPi (d + 1)) :=
  (reg_feat (θ₀ := (0 : ℝ)) hφ'm hM ξ).sq.memLp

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
  have hc := ((reg_scalar (k := d + 1) (dloss 0)).const_mul η).mul (LocReg.const (gram ξ ξ'))
  have hav := lln_param_reg (hc.sq.mul (reg_feat hφ'm hM ξ).sq)
    (fun n E => chi φ dloss (1 / n) (Ue E) (ve E) ξ)
    (by simpa only [CvP, Real.norm_eq_abs] using chi_limit hφ hℓ ξ)
  rw [integral_const_mul, integral_featSq hφ'm hM ξ] at hav
  refine CvP.congr (fun n E => ?_) hav
  simp only [Ops.meanSquare_eq, featureChange_mup, mul_pow, neg_sq]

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
  have hav := CvP.pi_mean _ (memLp_featSq hφ'm hM ξ)
  intro ε hε
  have hsmall : ∀ᶠ n : ℕ in atTop, c / n < ε :=
    (tendsto_const_div_atTop_nhds_zero_nat c).eventually (gt_mem_nhds hε)
  refine tendsto_of_tendsto_of_tendsto_of_le_of_le' tendsto_const_nhds (hav 1 one_pos)
    (Eventually.of_forall fun n => zero_le) ?_
  filter_upwards [hsmall] with n hn
  refine measure_mono fun E hE => ?_
  simp only [Set.mem_ofPred_eq] at hE ⊢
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
