/- Tools for conditioning layer by layer on a product space (the past ω ~ μ n times a fresh ζ ~ N(0, I_n)):
   `lln_paramProd` (the law of large numbers with random parameters that depend on the past), `cvP_chi2_weighted`
   (conditional Chebyshev for Σ D_i² (ζ_i² − 1)), the quadratic minimum, and the unit-vector fourth moment. -/
import Mathlib.Probability.Distributions.Gaussian.Real
import TensorEngine.Proofs.Programs.NonSmooth.RegLLN
import TensorEngine.Proofs.Programs.Rate.Envelope
import TensorEngine.Soundness.Rates
import TensorEngine.Soundness.Vec

open MeasureTheory ProbabilityTheory Filter Topology Finset

noncomputable section

namespace TensorEngine.Soundness

open Programs (Tight CvP stdG)
open Programs.GenX.NonSmooth

section Prod

variable {Ω : ℕ → Type*} [∀ n, MeasurableSpace (Ω n)] (μ : ∀ n, Measure (Ω n)) [∀ n, IsProbabilityMeasure (μ n)]

omit [∀ n, IsProbabilityMeasure (μ n)] in
private lemma cvP_prod_fst {X : ∀ n, Ω n → ℝ} {c : ℝ} (h : CvP μ X c) :
    CvP (fun n => (μ n).prod (stdG (Fin n))) (fun n p => X n p.1) c :=
  h.transport (fun _ => measurable_fst) fun n => by
    rw [Measure.map_fst_prod, measure_univ, one_smul]

private lemma cvP_prod_snd {X : ∀ n, (Fin n → ℝ) → ℝ} {c : ℝ} (h : CvP (fun n => stdG (Fin n)) X c) :
    CvP (fun n => (μ n).prod (stdG (Fin n))) (fun n p => X n p.2) c :=
  h.transport (fun _ => measurable_snd) fun n => by
    rw [Measure.map_snd_prod, measure_univ, one_smul]

/-- An L² Lipschitz bound suffices for random vector parameters and fresh Gaussian samples. -/
theorem lln_paramProd {r : ℕ} (Ψ : (Fin r → ℝ) → ℝ → ℝ) (θs : Fin r → ℝ) (K : ℝ → ℝ)
    (hΨ : MemLp (Ψ θs) 2 (gaussianReal 0 1)) (hK : MemLp K 2 (gaussianReal 0 1))
    (hlip : ∀ θ x, ‖θ - θs‖ ≤ 1 → |Ψ θ x - Ψ θs x| ≤ ‖θ - θs‖ * K x)
    {θ : ∀ n, Ω n → Fin r → ℝ} (hθ : ∀ a, CvP μ (fun n ω => θ n ω a) (θs a)) :
    CvP (fun n => (μ n).prod (stdG (Fin n))) (fun n p => (∑ i, Ψ (θ n p.1) (p.2 i)) / n)
      (∫ x, Ψ θs x ∂(gaussianReal 0 1)) := by
  let ν := fun n => (μ n).prod (stdG (Fin n))
  have hs : ∀ a, CvP ν (fun n p => θ n p.1 a) (θs a) :=
    fun a => cvP_prod_fst μ (X := fun n ω => θ n ω a) (hθ a)
  have avg {g : ℝ → ℝ} (hg : MemLp g 2 (gaussianReal 0 1)) :
      CvP ν (fun n p => (∑ i, g (p.2 i)) / n) (∫ x, g x ∂gaussianReal 0 1) :=
    cvP_prod_snd μ (X := fun n z => (∑ i, g (z i)) / n) (CvP.pi_mean _ hg)
  let a := fun j : ℕ => 1 / ((j : ℝ) + 1)
  have hd : Tendsto (fun j => a j * ∫ x, |K x| ∂gaussianReal 0 1) atTop (𝓝 0) := by
    simpa only [a, zero_mul] using tendsto_one_div_add_atTop_nhds_zero_nat.mul_const (∫ x, |K x| ∂gaussianReal 0 1)
  refine Rate.lln_envelope Rate.rateIdeal_probRate (μ := ν) (F := Ψ) (θ₀ := θs)
    (D := fun j x => a j * |K x|) ?_ hd (fun _ p => p.2) (fun n p => θ n p.1) (avg hΨ) ?_
    (fun _ hδ => tendsto_norm_of_cvP hs hδ)
  · intro j t x ht
    exact (hlip t x (ht.trans (inv_succ_le_one j))).trans
      ((mul_le_mul_of_nonneg_left (le_abs_self _) (norm_nonneg _)).trans
        (mul_le_mul_of_nonneg_right ht (abs_nonneg _)))
  · intro j
    rw [← integral_const_mul]
    exact avg (g := fun x => a j * |K x|) (hK.abs.const_mul (a j))

/-! ### Weighted χ² -/

/-- Chebyshev for `(1/n) Σ c_i² (z_i² − 1)` under `z ~ N(0, I_n)`: variance `2 Σ c_i⁴ / n²`. -/
private lemma chi2_fibre {n : ℕ} (hn : 0 < n) (c : Fin n → ℝ) {ε : ℝ} (hε : 0 < ε) :
    stdG (Fin n) {z | ε ≤ |(∑ i, c i ^ 2 * z i ^ 2) / n - (∑ i, c i ^ 2) / n|}
      ≤ ENNReal.ofReal (2 * ((∑ i, c i ^ 4) / n) / (n * ε ^ 2)) := by
  have hn' : (n : ℝ) ≠ 0 := by exact_mod_cast hn.ne'
  set g : Fin n → ℝ → ℝ := fun i x => c i ^ 2 / n * x ^ 2 with hg
  set Y : (Fin n → ℝ) → ℝ := ∑ i, fun z => g i (z i) with hY
  have hYa : ∀ z, Y z = ∑ i, g i (z i) := fun z => by simp [Y]
  have hmem : ∀ i, MemLp (g i) 2 (gaussianReal 0 1) := fun i => memLp_sq_gauss.const_mul _
  have hcomp : ∀ i, MemLp (fun z : Fin n → ℝ => g i (z i)) 2 (stdG (Fin n)) := fun i =>
    (hmem i).comp_measurePreserving (measurePreserving_eval (fun _ : Fin n => gaussianReal 0 1) i)
  have hL2 : MemLp Y 2 (stdG (Fin n)) := memLp_finsetSum' _ fun i _ => hcomp i
  have hint : ∀ i, ∫ z, g i (z i) ∂(stdG (Fin n)) = c i ^ 2 / n := by
    intro i
    have hE : MeasurePreserving (fun z : Fin n → ℝ => z i) (stdG (Fin n)) (gaussianReal 0 1) :=
      measurePreserving_eval (fun _ : Fin n => gaussianReal 0 1) i
    have h := integral_map (μ := stdG (Fin n)) (φ := fun z : Fin n → ℝ => z i) (f := g i)
      (measurable_pi_apply i).aemeasurable (by
        rw [hE.map_eq]
        exact (hmem i).aestronglyMeasurable)
    rw [hE.map_eq] at h
    simp only [g]
    rw [← h, integral_const_mul, integral_sq_std, mul_one]
  have hmean : (stdG (Fin n))[Y] = (∑ i, c i ^ 2) / n := by
    simp_rw [hYa]
    rw [integral_finsetSum _ fun i _ => (hcomp i).integrable one_le_two]
    simp only [hint, ← sum_div]
  have hvar : Var[Y; stdG (Fin n)] = 2 * ((∑ i, c i ^ 4) / n) / n := by
    rw [hY, show stdG (Fin n) = Measure.pi fun _ : Fin n => gaussianReal 0 1 from rfl,
      variance_sum_pi hmem]
    simp only [g, variance_const_mul, Limits.variance_sq_gaussianReal, NNReal.coe_one, one_pow]
    have h : ∀ i : Fin n, (c i ^ 2 / n) ^ 2 * (2 * 1) = 2 * (c i ^ 4 / n / n) := fun i => by
      field_simp
    simp_rw [h]
    rw [← Finset.mul_sum, ← Finset.sum_div, ← Finset.sum_div, mul_div_assoc]
  have hcheb := meas_ge_le_variance_div_sq hL2 hε
  rw [hmean, hvar] at hcheb
  refine le_trans (le_of_eq ?_) (hcheb.trans_eq ?_)
  · congr 1
    ext z
    have h : ∑ i, c i ^ 2 / n * z i ^ 2 = (∑ i, c i ^ 2 * z i ^ 2) / n := by
      rw [Finset.sum_div]
      exact Finset.sum_congr rfl fun i _ => by ring
    simp only [Set.mem_ofPred_eq, hYa, g, h]
  · congr 1
    field_simp

/-- `(1/n) Σ D_i² ζ_i² − (1/n) Σ D_i² → 0` in probability for weights `D` of the past with `(1/n) Σ D_i⁴` tight
    and `ζ ~ N(0, I_n)` fresh (conditional Chebyshev on each fibre). -/
theorem cvP_chi2_weighted (D : ∀ n, Ω n → Fin n → ℝ) (hD : ∀ n, Measurable (D n))
    (h4 : Tight μ fun n ω => (∑ i, D n ω i ^ 4) / n) :
    CvP (fun n => (μ n).prod (stdG (Fin n)))
      (fun n p => (∑ i, D n p.1 i ^ 2 * p.2 i ^ 2) / n - (∑ i, D n p.1 i ^ 2) / n) 0 := by
  intro ε hε
  refine ENNReal.tendsto_nhds_zero.2 fun δ hδ => ?_
  have hδ2 : 0 < δ / 2 := ENNReal.half_pos hδ.ne'
  obtain ⟨B, hB⟩ := h4 (δ / 2) hδ2
  have hrate : Tendsto (fun n : ℕ => ENNReal.ofReal (2 * B / (n * ε ^ 2))) atTop (𝓝 0) := by
    rw [← ENNReal.ofReal_zero]
    refine ENNReal.tendsto_ofReal ?_
    have : Tendsto (fun n : ℕ => 2 * B / ε ^ 2 / (n : ℝ)) atTop (𝓝 0) :=
      tendsto_const_div_atTop_nhds_zero_nat _
    refine this.congr fun n => ?_
    rw [div_div, mul_comm (ε ^ 2)]
  filter_upwards [hB, ENNReal.tendsto_nhds_zero.1 hrate (δ / 2) hδ2, eventually_gt_atTop 0] with n h1 h2 hn
  set S4 : Ω n → ℝ := fun ω => (∑ i, D n ω i ^ 4) / n with hS4
  have hDm : ∀ i, Measurable fun p : Ω n × (Fin n → ℝ) => D n p.1 i := fun i =>
    (measurable_pi_apply i).comp ((hD n).comp measurable_fst)
  have hZm : ∀ i, Measurable fun p : Ω n × (Fin n → ℝ) => p.2 i := fun i =>
    (measurable_pi_apply i).comp measurable_snd
  have hS4m : Measurable fun p : Ω n × (Fin n → ℝ) => S4 p.1 := by
    simp only [S4]
    fun_prop
  have hFm : MeasurableSet {p : Ω n × (Fin n → ℝ) |
      ε ≤ |(∑ i, D n p.1 i ^ 2 * p.2 i ^ 2) / n - (∑ i, D n p.1 i ^ 2) / n| ∧ S4 p.1 ≤ B} := by
    have hXm : Measurable fun p : Ω n × (Fin n → ℝ) =>
        (∑ i, D n p.1 i ^ 2 * p.2 i ^ 2) / n - (∑ i, D n p.1 i ^ 2) / n := by
      fun_prop
    exact (measurableSet_le measurable_const (continuous_abs.measurable.comp hXm)).inter
      (measurableSet_le hS4m measurable_const)
  have hF : (μ n).prod (stdG (Fin n)) {p | ε ≤ |(∑ i, D n p.1 i ^ 2 * p.2 i ^ 2) / n - (∑ i, D n p.1 i ^ 2) / n|
      ∧ S4 p.1 ≤ B} ≤ ENNReal.ofReal (2 * B / (n * ε ^ 2)) := by
    refine prod_le (μ n) hFm fun ω => ?_
    by_cases hω : S4 ω ≤ B
    · refine (measure_mono fun z hz => hz.1).trans ((chi2_fibre hn (D n ω) hε).trans (ENNReal.ofReal_le_ofReal ?_))
      have : (0 : ℝ) < n * ε ^ 2 := by positivity
      rw [div_le_div_iff_of_pos_right this]
      linarith
    · rw [show Prod.mk ω ⁻¹' _ = ∅ from Set.eq_empty_of_forall_notMem fun z hz => hω hz.2]
      simp
  have hsub : {p : Ω n × (Fin n → ℝ) | ε ≤ |(∑ i, D n p.1 i ^ 2 * p.2 i ^ 2) / n - (∑ i, D n p.1 i ^ 2) / n - 0|}
      ⊆ (fun p => p.1) ⁻¹' {ω | B < S4 ω} ∪ {p | ε ≤ |(∑ i, D n p.1 i ^ 2 * p.2 i ^ 2) / n
        - (∑ i, D n p.1 i ^ 2) / n| ∧ S4 p.1 ≤ B} := by
    intro p hp
    by_cases hS : S4 p.1 ≤ B
    · exact Or.inr ⟨by simpa using hp, hS⟩
    · exact Or.inl (not_le.1 hS)
  have hfst : (μ n).prod (stdG (Fin n)) ((fun p => p.1) ⁻¹' {ω | B < S4 ω}) ≤ δ / 2 := by
    rw [← Set.prod_univ, Measure.prod_prod, measure_univ, mul_one]
    exact h1
  calc (μ n).prod (stdG (Fin n)) _ ≤ _ := measure_mono hsub
    _ ≤ _ := measure_union_le _ _
    _ ≤ δ / 2 + δ / 2 := add_le_add hfst (hF.trans h2)
    _ = δ := ENNReal.add_halves δ

end Prod

/-! ### Deterministic vector facts -/

section Vectors

/-- Minimum of the quadratic `β ↦ Σ (v_i + β u_i)²`. -/
lemma sum_sq_add_smul_ge {m : ℕ} (v u : Fin m → ℝ) (hu : u ≠ 0) (β : ℝ) :
    ∑ i, v i ^ 2 - (∑ i, v i * u i) ^ 2 / ∑ i, u i ^ 2 ≤ ∑ i, (v i + β * u i) ^ 2 := by
  obtain ⟨j, hj⟩ := Function.ne_iff.1 hu
  have hS : 0 < ∑ i, u i ^ 2 :=
    lt_of_lt_of_le (by simpa using pow_pos (abs_pos.2 hj) 2) (single_le_sum (f := fun i => u i ^ 2)
      (fun i _ => sq_nonneg (u i)) (mem_univ j))
  have hexp : ∑ i, (v i + β * u i) ^ 2 = ∑ i, v i ^ 2 + 2 * β * ∑ i, v i * u i + β ^ 2 * ∑ i, u i ^ 2 := by
    simp only [mul_sum, ← sum_add_distrib]
    exact sum_congr rfl fun i _ => by ring
  rw [hexp]
  generalize ∑ i, v i * u i = P at *
  generalize ∑ i, u i ^ 2 = S at *
  have h : (P + β * S) ^ 2 / S = P ^ 2 / S + 2 * β * P + β ^ 2 * S := by
    field_simp
    ring
  have h0 : 0 ≤ (P + β * S) ^ 2 / S := by positivity
  linarith

/-- The fourth moment of the unit vector `v / |v|` is `kurt v / w`. -/
lemma sum_pow4_unit {w : ℕ} (v : Fin w → ℝ) (hv : rms v ≠ 0) :
    ∑ i, (v i / Real.sqrt (∑ j, v j ^ 2)) ^ 4 = kurt v / w := by
  have hw : 0 < w := by
    rcases Nat.eq_zero_or_pos w with rfl | h
    · simp [rms] at hv
    · exact h
  have hw' : (0 : ℝ) < w := Nat.cast_pos.2 hw
  have hS : 0 < ∑ j, v j ^ 2 := by
    refine lt_of_le_of_ne (sum_nonneg fun j _ => sq_nonneg (v j)) fun h => hv ?_
    simp [rms, ← h]
  have h4 : Real.sqrt (∑ j, v j ^ 2) ^ 4 = (∑ j, v j ^ 2) ^ 2 := by
    rw [show 4 = 2 * 2 from rfl, pow_mul, Real.sq_sqrt hS.le]
  have hr : rms v ^ 4 = ((∑ j, v j ^ 2) / w) ^ 2 := by
    rw [← rms_sq]
    ring
  simp only [div_pow, h4, ← sum_div]
  unfold kurt
  rw [hr]
  field_simp

end Vectors

end TensorEngine.Soundness
