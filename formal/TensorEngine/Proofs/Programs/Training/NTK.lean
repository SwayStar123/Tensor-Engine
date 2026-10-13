/- NTK contrast without a bounded loss derivative. Under NTK scaling (readout multiplier 1/√n) the output at
   init f = (1/√n) Σ_i v_i φ(h_i) does not converge to a constant, but E f² = E[Z^v φ(Z^h)]² ... = Var(v φ(h))
   is bounded uniformly in n (`ntk_out_tight`, Chebyshev), so χ = ℓ'(f) stays bounded in probability for any
   continuous ℓ' (e.g. f − y, squared loss), and the feature change, which carries n^(-1/2), vanishes:
   ms(h̄' − h̄) → 0 in probability (`featureChange_ntk_limit_cont`). -/
import Mathlib.Analysis.Real.Sqrt
import Mathlib.MeasureTheory.Integral.Bochner.Basic
import Mathlib.Probability.Moments.Basic
import Mathlib.Algebra.BigOperators.Ring.Finset
import TensorEngine.Proofs.Programs.Training.Limit

open MeasureTheory ProbabilityTheory Finset Filter Topology

noncomputable section

namespace TensorEngine.Programs.Training

variable {d : ℕ}

lemma memLp_out_row {φ : ℝ → ℝ} {Lφ : ℝ} (hφ : ∀ x y, |φ x - φ y| ≤ Lφ * |x - y|) (ξ : Fin d → ℝ) :
    MemLp (fun r : Fin (d + 1) → ℝ => vrow r * φ (hrow ξ r)) 2 (stdPi (d + 1)) := by
  have hL := lip_nonneg hφ
  refine memLp_of_sq_bound (measurable_vrow.mul ((continuous_of_lip hφ).measurable.comp
    (measurable_hrow ξ))).aestronglyMeasurable (|φ 0| + Lφ * inA ξ) fun r => ?_
  have h1 := abs_vrow_le r
  have h2 : |φ (hrow ξ r)| ≤ |φ 0| + Lφ * (inA ξ * ‖r‖) :=
    (abs_le_of_lip hφ (hrow ξ r)).trans (by gcongr; exact abs_hrow_le ξ r)
  have hs : ‖r‖ ≤ 1 + ‖r‖ := le_one_add_norm r
  have hs1 : 1 ≤ 1 + ‖r‖ := by linarith [norm_nonneg r]
  have hA := inA_nonneg ξ
  have h3 : |φ (hrow ξ r)| ≤ |φ 0| + Lφ * (inA ξ * (1 + ‖r‖)) := h2.trans (by gcongr)
  rw [abs_mul]
  calc |vrow r| * |φ (hrow ξ r)| ≤ (1 + ‖r‖) * (|φ 0| + Lφ * (inA ξ * (1 + ‖r‖))) :=
        mul_le_mul (h1.trans hs) h3 (abs_nonneg _) (by positivity)
    _ = (1 + ‖r‖) * |φ 0| + Lφ * inA ξ * (1 + ‖r‖) ^ 2 := by ring
    _ ≤ (1 + ‖r‖) ^ 2 * |φ 0| + Lφ * inA ξ * (1 + ‖r‖) ^ 2 := by
        gcongr
        nlinarith
    _ = (|φ 0| + Lφ * inA ξ) * (1 + ‖r‖) ^ 2 := by ring

/-- **Tightness of the NTK output at init**: P(|f| ≥ K) ≤ Var(Z^v φ(Z^h)) / K² at every width. -/
theorem ntk_out_tight {φ : ℝ → ℝ} {Lφ : ℝ} (hφ : ∀ x y, |φ x - φ y| ≤ Lφ * |x - y|) (ξ : Fin d → ℝ)
    {n : ℕ} (hn : 0 < n) {K : ℝ} (hK : 0 < K) :
    Limits.weightLaw n (d + 1) {E | K ≤ |out φ (1 / Real.sqrt n) (Ue E) (ve E) ξ|}
      ≤ ENNReal.ofReal (Var[fun r => vrow r * φ (hrow ξ r); stdPi (d + 1)] / K ^ 2) := by
  set g : (Fin (d + 1) → ℝ) → ℝ := fun r => vrow r * φ (hrow ξ r)
  have hg := memLp_out_row hφ ξ
  have hg0 : ∫ r, g r ∂(stdPi (d + 1)) = 0 :=
    integral_vrow_mul (fun u => φ (hinit ξ u)) (hg.integrable one_le_two)
  obtain ⟨hL2, hmean, hvar⟩ := pi_avg_gen (stdPi (d + 1)) hg hn
  have hn' : (0 : ℝ) < n := Nat.cast_pos.2 hn
  have hsq : Real.sqrt n * Real.sqrt n = n := Real.mul_self_sqrt hn'.le
  have hs0 : Real.sqrt n ≠ 0 := (Real.sqrt_pos.2 hn').ne'
  set X : (Fin n → Fin (d + 1) → ℝ) → ℝ := fun y => Real.sqrt n * ((∑ i, g (y i)) / n)
  have hX : ∀ E, out φ (1 / Real.sqrt n) (Ue E) (ve E) ξ = X E := by
    intro E
    rw [out_eq]
    simp only [hid_Ue, ve_apply, X, g]
    field_simp
    rw [Real.sq_sqrt hn'.le]
  have hXL2 : MemLp X 2 (Measure.pi fun _ : Fin n => stdPi (d + 1)) := hL2.const_mul _
  have hXmean : (Measure.pi fun _ : Fin n => stdPi (d + 1))[X] = 0 := by
    simp only [X]
    rw [integral_const_mul, hmean, hg0, mul_zero]
  have hXvar : Var[X; Measure.pi fun _ : Fin n => stdPi (d + 1)] = Var[g; stdPi (d + 1)] := by
    simp only [X]
    rw [variance_const_mul, hvar, Real.sq_sqrt hn'.le]
    field_simp
    rfl
  have hcheb := meas_ge_le_variance_div_sq hXL2 hK
  rw [hXmean, hXvar] at hcheb
  simp only [sub_zero] at hcheb
  rw [weightLaw_eq_pi]
  simp_rw [hX]
  exact hcheb

/-- **NTK contrast, any continuous ℓ'**: readout 1/√n, learning rate η: ms(h̄' − h̄) → 0 in probability. -/
theorem featureChange_ntk_limit_cont {φ φ' dloss : ℝ → ℝ} {Lφ M : ℝ}
    (hφ : ∀ x y, |φ x - φ y| ≤ Lφ * |x - y|) (hφ'm : Measurable φ') (hM : ∀ x, |φ' x| ≤ M)
    (hℓ : Continuous dloss) (η : ℝ) (ξ ξ' : Fin d → ℝ) :
    CvP (fun n => Limits.weightLaw n (d + 1))
      (fun n E => Ops.meanSquare n
        (fun i => hidAfter φ φ' dloss (1 / Real.sqrt n) η (Ue E) (ve E) ξ ξ' i - hid (Ue E) ξ' i))
      0 := by
  set μ2 := ∫ r, (vrow r * φ' (hrow ξ r)) ^ 2 ∂(stdPi (d + 1))
  set V := Var[fun r => vrow r * φ (hrow ξ r); stdPi (d + 1)]
  have hav := lln_memLp (memLp_featSq hφ'm hM ξ)
  intro ε hε
  refine ENNReal.tendsto_nhds_zero.2 fun δ hδ => ?_
  by_cases htop : δ = ⊤
  · exact Eventually.of_forall fun n => by rw [htop]; exact le_top
  have hδr : 0 < δ.toReal := ENNReal.toReal_pos hδ.ne' htop
  have hV : 0 ≤ V := variance_nonneg _ _
  -- the tightness level K
  set K : ℝ := Real.sqrt (2 * V / δ.toReal) + 1
  have hK : 0 < K := by positivity
  have hKV : ENNReal.ofReal (V / K ^ 2) ≤ δ / 2 := by
    have hK2 : 2 * V / δ.toReal < K ^ 2 := by
      have h1 : Real.sqrt (2 * V / δ.toReal) ^ 2 = 2 * V / δ.toReal := Real.sq_sqrt (by positivity)
      nlinarith [Real.sqrt_nonneg (2 * V / δ.toReal)]
    have h2 : V / K ^ 2 ≤ δ.toReal / 2 := by
      rw [div_le_iff₀ (by positivity)]
      rw [div_lt_iff₀ hδr] at hK2
      nlinarith
    calc ENNReal.ofReal (V / K ^ 2) ≤ ENNReal.ofReal (δ.toReal / 2) := ENNReal.ofReal_le_ofReal h2
      _ = δ / 2 := by
          rw [ENNReal.ofReal_div_of_pos two_pos, ENNReal.ofReal_toReal htop]
          simp
  obtain ⟨B, hB⟩ := isCompact_Icc.exists_bound_of_continuousOn (s := Set.Icc (-K) K) hℓ.continuousOn
  have hB0 : 0 ≤ B := (norm_nonneg _).trans (hB 0 ⟨by linarith, by linarith⟩)
  set c := (η * B * gram ξ ξ') ^ 2 * (|μ2| + 1)
  have hsmall : ∀ᶠ n : ℕ in atTop, c / n < ε :=
    (tendsto_const_div_atTop_nhds_zero_nat c).eventually (gt_mem_nhds hε)
  have hhalf : (0 : ENNReal) < δ / 2 := ENNReal.half_pos hδ.ne'
  have hev := (tendsto_order.1 (hav 1 one_pos)).2 (δ / 2) hhalf
  filter_upwards [hsmall, hev, eventually_gt_atTop 0] with n hn hevn hn0
  have hsub : {E : Fin n → Fin (d + 1) → ℝ | ε ≤ |Ops.meanSquare n
        (fun i => hidAfter φ φ' dloss (1 / Real.sqrt n) η (Ue E) (ve E) ξ ξ' i - hid (Ue E) ξ' i) - 0|}
      ⊆ {E | K ≤ |out φ (1 / Real.sqrt n) (Ue E) (ve E) ξ|}
        ∪ {E | 1 ≤ |(∑ i, (vrow (E i) * φ' (hrow ξ (E i))) ^ 2) / n - μ2|} := by
    intro E hE
    by_contra hc
    simp only [Set.mem_union, Set.mem_setOf_eq, not_or, not_le] at hc hE
    obtain ⟨hf, hlt⟩ := hc
    set A := (∑ i, (vrow (E i) * φ' (hrow ξ (E i))) ^ 2) / n
    have hA0 : 0 ≤ A := by positivity
    have hAle : A ≤ |μ2| + 1 := by
      have := (abs_lt.1 hlt).2
      linarith [le_abs_self μ2]
    have hχ : |chi φ dloss (1 / Real.sqrt n) (Ue E) (ve E) ξ| ≤ B := by
      have := hB (out φ (1 / Real.sqrt n) (Ue E) (ve E) ξ) ⟨by linarith [(abs_lt.1 hf).1], by
        linarith [(abs_lt.1 hf).2]⟩
      simpa [chi, Real.norm_eq_abs] using this
    have hX : Ops.meanSquare n
        (fun i => hidAfter φ φ' dloss (1 / Real.sqrt n) η (Ue E) (ve E) ξ ξ' i - hid (Ue E) ξ' i)
        = (η * chi φ dloss (1 / Real.sqrt n) (Ue E) (ve E) ξ * gram ξ ξ') ^ 2 * A / n := by
      rw [Ops.meanSquare_eq]
      simp only [featureChange_ntk]
      have hs : (1 / Real.sqrt n) ^ 2 = 1 / n := by
        rw [div_pow, one_pow, Real.sq_sqrt (Nat.cast_nonneg _)]
      set Kc := η * chi φ dloss (1 / Real.sqrt n) (Ue E) (ve E) ξ * gram ξ ξ'
      have hterm : ∀ y : ℝ, (-Kc * (1 / Real.sqrt n) * y) ^ 2 = Kc ^ 2 * y ^ 2 * (1 / n) := fun y => by
        rw [← hs]
        ring
      simp only [hterm, A]
      rw [← Finset.sum_mul, ← Finset.mul_sum]
      ring
    rw [hX, sub_zero, abs_of_nonneg (by positivity)] at hE
    have hχ2 : chi φ dloss (1 / Real.sqrt n) (Ue E) (ve E) ξ ^ 2 ≤ B ^ 2 := by
      rw [sq_le_sq, abs_of_nonneg hB0]
      exact hχ
    have hsq : (η * chi φ dloss (1 / Real.sqrt n) (Ue E) (ve E) ξ * gram ξ ξ') ^ 2 ≤ (η * B * gram ξ ξ') ^ 2 := by
      rw [mul_pow, mul_pow, mul_pow, mul_pow]
      exact mul_le_mul_of_nonneg_right (mul_le_mul_of_nonneg_left hχ2 (sq_nonneg _)) (sq_nonneg _)
    have hnum : (η * chi φ dloss (1 / Real.sqrt n) (Ue E) (ve E) ξ * gram ξ ξ') ^ 2 * A ≤ c :=
      mul_le_mul hsq hAle hA0 (sq_nonneg _)
    have : (η * chi φ dloss (1 / Real.sqrt n) (Ue E) (ve E) ξ * gram ξ ξ') ^ 2 * A / n ≤ c / n :=
      div_le_div_of_nonneg_right hnum (Nat.cast_nonneg n)
    linarith
  calc Limits.weightLaw n (d + 1) _ ≤ Limits.weightLaw n (d + 1) {E | K ≤ |out φ (1 / Real.sqrt n) (Ue E) (ve E) ξ|}
        + Limits.weightLaw n (d + 1) {E | 1 ≤ |(∑ i, (vrow (E i) * φ' (hrow ξ (E i))) ^ 2) / n - μ2|} :=
        (measure_mono hsub).trans (measure_union_le _ _)
    _ ≤ δ / 2 + δ / 2 := add_le_add ((ntk_out_tight hφ ξ hn0 hK).trans hKV) hevn.le
    _ = δ := ENNReal.add_halves δ

end TensorEngine.Programs.Training
