/- Laws of large numbers and Gaussian dot products for the soundness proof: `lln_param` with a vector of random
   parameters, the RMS of a standard Gaussian vector, and conditional Chebyshev / anti-concentration for ⟨a, Z⟩. -/
import Mathlib.Analysis.Real.Pi.Bounds
import TensorEngine.Soundness.Defs
import TensorEngine.Proofs.Programs.Training.ParamLLN
import TensorEngine.Proofs.Programs.Stability.Tail

open MeasureTheory ProbabilityTheory Filter Topology

noncomputable section

namespace TensorEngine.Soundness

open Programs (Tight CvP stdPi stdG)
open Programs.Training (lln_memLp)

/-- Coordinatewise convergence in probability gives the sup norm: `‖θ − θs‖` is eventually small. -/
private lemma tendsto_norm_of_cvP {Ω : ℕ → Type*} [∀ n, MeasurableSpace (Ω n)] {μ : ∀ n, Measure (Ω n)}
    {r : ℕ} {θs : Fin r → ℝ} {θ : ∀ n, Ω n → Fin r → ℝ}
    (hθ : ∀ a, CvP μ (fun n ω => θ n ω a) (θs a)) {δ : ℝ} (hδ : 0 < δ) :
    Tendsto (fun n => μ n {ω | δ ≤ ‖θ n ω - θs‖}) atTop (𝓝 0) := by
  have hsum : Tendsto (fun n => ∑ a, μ n {ω | δ ≤ |θ n ω a - θs a|}) atTop (𝓝 0) := by
    simpa using tendsto_finsetSum Finset.univ fun a _ => hθ a δ hδ
  refine tendsto_of_tendsto_of_tendsto_of_le_of_le' tendsto_const_nhds hsum
    (Eventually.of_forall fun n => zero_le) (Eventually.of_forall fun n => ?_)
  refine le_trans (measure_mono fun ω hω => ?_) (measure_iUnion_fintype_le _ _)
  simp only [Set.mem_ofPred_eq] at hω
  simp only [Set.mem_iUnion, Set.mem_ofPred_eq]
  by_contra hc
  push Not at hc
  exact absurd hω (not_le.2 ((pi_norm_lt_iff hδ).2 fun a => by simpa using hc a))

/-- `lln_param` from its two sample averages: the averages of `Ψ θs` and of the Lipschitz constant `K` over any
    samples `s` converge, and the random parameter `θ` (any dependence on the samples) converges coordinatewise. -/
theorem lln_param_of_cvP {Ω : ℕ → Type*} [∀ n, MeasurableSpace (Ω n)] {μ : ∀ n, Measure (Ω n)} {X : Type*}
    {r : ℕ} (Ψ : (Fin r → ℝ) → X → ℝ) (θs : Fin r → ℝ) (K : X → ℝ)
    (hlip : ∀ θ x, ‖θ - θs‖ ≤ 1 → |Ψ θ x - Ψ θs x| ≤ ‖θ - θs‖ * K x) (s : ∀ n, Ω n → Fin n → X)
    {θ : ∀ n, Ω n → Fin r → ℝ} {a b : ℝ}
    (hA : CvP μ (fun n ω => (∑ i, Ψ θs (s n ω i)) / n) a)
    (hB : CvP μ (fun n ω => (∑ i, K (s n ω i)) / n) b)
    (hθ : ∀ c, CvP μ (fun n ω => θ n ω c) (θs c)) :
    CvP μ (fun n ω => (∑ i, Ψ (θ n ω) (s n ω i)) / n) a := by
  intro ε hε
  set δ : ℝ := min 1 (ε / (2 * (|b| + 1))) with hδ
  have hδ0 : 0 < δ := lt_min one_pos (div_pos hε (by positivity))
  have hδ1 : δ ≤ 1 := min_le_left _ _
  have hδb : δ * (|b| + 1) ≤ ε / 2 := by
    have h1 : δ ≤ ε / (2 * (|b| + 1)) := min_le_right _ _
    calc δ * (|b| + 1) ≤ ε / (2 * (|b| + 1)) * (|b| + 1) := by gcongr
      _ = ε / 2 := by field_simp
  have hsub : ∀ n, {ω : Ω n | ε ≤ |(∑ i, Ψ (θ n ω) (s n ω i)) / n - a|}
      ⊆ ({ω | ε / 2 ≤ |(∑ i, Ψ θs (s n ω i)) / n - a|} ∪ {ω | δ ≤ ‖θ n ω - θs‖})
        ∪ {ω | 1 ≤ |(∑ i, K (s n ω i)) / n - b|} := by
    intro n ω hω
    by_contra hc
    simp only [Set.mem_union, Set.mem_ofPred_eq, not_or, not_le] at hc hω
    obtain ⟨⟨hA', hθ'⟩, hB'⟩ := hc
    have hθ1 : ‖θ n ω - θs‖ ≤ 1 := hθ'.le.trans hδ1
    have hn : (0 : ℝ) ≤ n := Nat.cast_nonneg n
    have hBle : (∑ i, K (s n ω i)) / n ≤ |b| + 1 := by
      have := (abs_lt.1 hB').2
      linarith [le_abs_self b]
    have hdiff : |(∑ i, Ψ (θ n ω) (s n ω i)) / n - (∑ i, Ψ θs (s n ω i)) / n|
        ≤ ‖θ n ω - θs‖ * ((∑ i, K (s n ω i)) / n) := by
      rw [← sub_div, abs_div, abs_of_nonneg hn, ← Finset.sum_sub_distrib, mul_div_assoc', Finset.mul_sum]
      exact div_le_div_of_nonneg_right ((Finset.abs_sum_le_sum_abs _ _).trans
        (Finset.sum_le_sum fun i _ => hlip _ _ hθ1)) hn
    have h1 : ‖θ n ω - θs‖ * ((∑ i, K (s n ω i)) / n) ≤ ‖θ n ω - θs‖ * (|b| + 1) :=
      mul_le_mul_of_nonneg_left hBle (norm_nonneg _)
    have h2 : ‖θ n ω - θs‖ * (|b| + 1) < δ * (|b| + 1) := mul_lt_mul_of_pos_right hθ' (by positivity)
    have h3 := abs_sub_le ((∑ i, Ψ (θ n ω) (s n ω i)) / n) ((∑ i, Ψ θs (s n ω i)) / n) a
    linarith
  refine tendsto_of_tendsto_of_tendsto_of_le_of_le' tendsto_const_nhds
    (by simpa using ((hA (ε / 2) (by positivity)).add (tendsto_norm_of_cvP hθ hδ0)).add (hB 1 one_pos))
    (Eventually.of_forall fun n => zero_le)
    (Eventually.of_forall fun n => (measure_mono (hsub n)).trans
      ((measure_union_le _ _).trans (add_le_add_left (measure_union_le _ _) _)))

/-- `lln_param` with a vector of random parameters. -/
theorem lln_paramN {q r : ℕ} (Ψ : (Fin r → ℝ) → (Fin q → ℝ) → ℝ) (θs : Fin r → ℝ) (K : (Fin q → ℝ) → ℝ)
    (hΨ : MemLp (Ψ θs) 2 (stdPi q)) (hK : MemLp K 2 (stdPi q))
    (hlip : ∀ θ x, ‖θ - θs‖ ≤ 1 → |Ψ θ x - Ψ θs x| ≤ ‖θ - θs‖ * K x)
    {θ : ∀ n, (Fin n → Fin q → ℝ) → Fin r → ℝ}
    (hθ : ∀ a, CvP (fun n => Limits.weightLaw n q) (fun n E => θ n E a) (θs a)) :
    CvP (fun n => Limits.weightLaw n q) (fun n E => (∑ i, Ψ (θ n E) (E i)) / n) (∫ x, Ψ θs x ∂(stdPi q)) :=
  lln_param_of_cvP (μ := fun n => Limits.weightLaw n q) Ψ θs K hlip (fun _ E i => E i)
    (a := ∫ x, Ψ θs x ∂(stdPi q)) (b := ∫ x, K x ∂(stdPi q)) (lln_memLp hΨ) (lln_memLp hK) hθ

/-- `Z²` is square integrable for `Z ~ N(0, 1)`. -/
lemma memLp_sq_gauss : MemLp (fun x : ℝ => x ^ 2) 2 (gaussianReal 0 1) := by
  rw [memLp_two_iff_integrable_sq (by fun_prop)]
  have := (memLp_id_gaussianReal (μ := 0) (v := 1) 4).integrable_norm_pow (by norm_num)
  refine this.congr (Eventually.of_forall fun x => ?_)
  simp only [id, Real.norm_eq_abs]
  rw [← pow_mul, show 2 * 2 = 4 by norm_num, pow_abs, abs_of_nonneg (by positivity)]

/-- `E Z² = 1` for `Z ~ N(0, 1)`. -/
lemma integral_sq_gauss : ∫ x, x ^ 2 ∂(gaussianReal 0 1) = 1 := by
  have h := variance_eq_integral (μ := gaussianReal 0 1) (X := fun x : ℝ => x) measurable_id.aemeasurable
  rw [variance_fun_id_gaussianReal, integral_id_gaussianReal] at h
  simpa using h.symm

lemma cvP_rms_gauss : CvP (fun n => stdG (Fin n)) (fun _ g => rms g) 1 := by
  have h := (CvP.pi_mean (gaussianReal 0 1) memLp_sq_gauss).sqrt
  rw [integral_sq_gauss, Real.sqrt_one] at h
  exact h

/-! ### Gaussian dot products -/

section Dot

variable {n : ℕ}

private lemma map_dot (c : Fin n → ℝ) :
    (stdG (Fin n)).map (fun z => ∑ j, c j * z j) = gaussianReal 0 (∑ j, c j ^ 2).toNNReal := by
  have h := Programs.Stab.map_sum_gaussian c
  unfold stdG
  simpa only [mul_comm] using h

private lemma dot_zero {c : Fin n → ℝ} (h : ∑ j, c j ^ 2 = 0) (z : Fin n → ℝ) : ∑ j, c j * z j = 0 := by
  have := (Finset.sum_eq_zero_iff_of_nonneg fun j _ => sq_nonneg (c j)).1 h
  exact Finset.sum_eq_zero fun j hj => by simp [pow_eq_zero_iff (two_ne_zero) |>.1 (this j hj)]

private lemma measurableSet_dot {Ω' : Type*} [MeasurableSpace Ω'] (a : Ω' → Fin n → ℝ) (ha : Measurable a)
    (t : ℝ) : MeasurableSet {ω : Ω' × (Fin n → ℝ) | t * Real.sqrt (∑ j, a ω.1 j ^ 2) < |∑ j, a ω.1 j * ω.2 j|} ∧
      MeasurableSet {ω : Ω' × (Fin n → ℝ) | |∑ j, a ω.1 j * ω.2 j| < t * Real.sqrt (∑ j, a ω.1 j ^ 2)} := by
  have hA : ∀ j, Measurable fun ω : Ω' × (Fin n → ℝ) => a ω.1 j := fun j =>
    (measurable_pi_apply j).comp (ha.comp measurable_fst)
  have hZ : ∀ j, Measurable fun ω : Ω' × (Fin n → ℝ) => ω.2 j := fun j =>
    (measurable_pi_apply j).comp measurable_snd
  exact ⟨measurableSet_lt (by fun_prop) (by fun_prop), measurableSet_lt (by fun_prop) (by fun_prop)⟩

/-- Fubini for a product with the Gaussian: a bound on every section is a bound on the product. -/
lemma prod_le {Ω' : Type*} [MeasurableSpace Ω'] (μ' : Measure Ω') [IsProbabilityMeasure μ']
    {S : Set (Ω' × (Fin n → ℝ))} (hS : MeasurableSet S) {β : ENNReal}
    (h : ∀ ω, stdG (Fin n) (Prod.mk ω ⁻¹' S) ≤ β) : (μ'.prod (stdG (Fin n))) S ≤ β := by
  rw [Measure.prod_apply hS]
  calc ∫⁻ ω, stdG (Fin n) (Prod.mk ω ⁻¹' S) ∂μ' ≤ ∫⁻ _, β ∂μ' := lintegral_mono h
    _ = β := by simp

private lemma stdG_dot_tail (c : Fin n → ℝ) {t : ℝ} (ht : 0 < t) :
    stdG (Fin n) {z | t * Real.sqrt (∑ j, c j ^ 2) < |∑ j, c j * z j|} ≤ ENNReal.ofReal (1 / t ^ 2) := by
  have hmeas : Measurable fun z : Fin n → ℝ => ∑ j, c j * z j := by fun_prop
  by_cases h0 : ∑ j, c j ^ 2 = 0
  · simp [dot_zero h0, h0]
  have hs : 0 < Real.sqrt (∑ j, c j ^ 2) := Real.sqrt_pos.2 (lt_of_le_of_ne (by positivity) (Ne.symm h0))
  have hmem : MemLp id 2 (gaussianReal 0 (∑ j, c j ^ 2).toNNReal) := memLp_id_gaussianReal 2
  have hcheb := meas_ge_le_variance_div_sq hmem (mul_pos ht hs)
  rw [show ∫ x, id x ∂gaussianReal 0 (∑ j, c j ^ 2).toNNReal = 0 from integral_id_gaussianReal,
    variance_id_gaussianReal, Real.coe_toNNReal _ (by positivity), mul_pow, Real.sq_sqrt (by positivity)] at hcheb
  have h1 : (∑ j, c j ^ 2) / (t ^ 2 * ∑ j, c j ^ 2) = 1 / t ^ 2 := by
    field_simp
  rw [h1] at hcheb
  calc stdG (Fin n) {z | t * Real.sqrt (∑ j, c j ^ 2) < |∑ j, c j * z j|}
      ≤ stdG (Fin n) ((fun z => ∑ j, c j * z j) ⁻¹' {x | t * Real.sqrt (∑ j, c j ^ 2) ≤ |x|}) :=
        measure_mono fun z (hz : t * Real.sqrt (∑ j, c j ^ 2) < |∑ j, c j * z j|) => hz.le
    _ = gaussianReal 0 (∑ j, c j ^ 2).toNNReal {x | t * Real.sqrt (∑ j, c j ^ 2) ≤ |x|} := by
        rw [← map_dot c, Measure.map_apply hmeas (measurableSet_le (by fun_prop) (by fun_prop))]
    _ ≤ _ := by simpa using hcheb

private lemma stdG_dot_small (c : Fin n → ℝ) {t : ℝ} (ht : 0 < t) :
    stdG (Fin n) {z | |∑ j, c j * z j| < t * Real.sqrt (∑ j, c j ^ 2)} ≤ ENNReal.ofReal t := by
  have hmeas : Measurable fun z : Fin n → ℝ => ∑ j, c j * z j := by fun_prop
  by_cases h0 : ∑ j, c j ^ 2 = 0
  · simp [dot_zero h0, h0]
  have hpos : 0 < ∑ j, c j ^ 2 := lt_of_le_of_ne (by positivity) (Ne.symm h0)
  have hs : 0 < Real.sqrt (∑ j, c j ^ 2) := Real.sqrt_pos.2 hpos
  have hv : (∑ j, c j ^ 2).toNNReal ≠ 0 := by simpa using hpos
  set s := Real.sqrt (∑ j, c j ^ 2) with hsdef
  have hI : {x : ℝ | |x| < t * s} = Set.Ioo (-(t * s)) (t * s) := by
    ext x
    simp [abs_lt]
  have hmap : stdG (Fin n) {z | |∑ j, c j * z j| < t * s}
      = gaussianReal 0 (∑ j, c j ^ 2).toNNReal {x | |x| < t * s} := by
    rw [← map_dot c, Measure.map_apply hmeas (measurableSet_lt (by fun_prop) (by fun_prop))]
    rfl
  have hpdf : ∀ x, gaussianPDF 0 (∑ j, c j ^ 2).toNNReal x ≤ ENNReal.ofReal (s⁻¹ * (Real.sqrt (2 * Real.pi))⁻¹) := by
    intro x
    rw [gaussianPDF_def]
    refine ENNReal.ofReal_le_ofReal ?_
    have hexp : Real.exp (-(x - 0) ^ 2 / (2 * ∑ j, c j ^ 2)) ≤ 1 := by
      refine Real.exp_le_one_iff.2 ?_
      have : 0 ≤ (x - 0) ^ 2 / (2 * ∑ j, c j ^ 2) := by positivity
      rw [neg_div]
      linarith
    rw [gaussianPDFReal_def]
    simp only [Real.coe_toNNReal _ hpos.le]
    rw [Real.sqrt_mul (by positivity), ← hsdef, mul_inv, mul_comm s⁻¹]
    exact mul_le_of_le_one_right (by positivity) hexp
  rw [hmap, hI, gaussianReal_apply 0 hv]
  calc ∫⁻ x in Set.Ioo (-(t * s)) (t * s), gaussianPDF 0 (∑ j, c j ^ 2).toNNReal x
      ≤ ∫⁻ _ in Set.Ioo (-(t * s)) (t * s), ENNReal.ofReal (s⁻¹ * (Real.sqrt (2 * Real.pi))⁻¹) := lintegral_mono hpdf
    _ = ENNReal.ofReal (s⁻¹ * (Real.sqrt (2 * Real.pi))⁻¹) * ENNReal.ofReal (t * s - -(t * s)) := by
        rw [setLIntegral_const, Real.volume_Ioo]
    _ = ENNReal.ofReal (2 * t / Real.sqrt (2 * Real.pi)) := by
        rw [← ENNReal.ofReal_mul (by positivity)]
        congr 1
        field_simp
        ring
    _ ≤ ENNReal.ofReal t := by
        refine ENNReal.ofReal_le_ofReal ?_
        have h2 : 2 ≤ Real.sqrt (2 * Real.pi) := by
          rw [Real.le_sqrt' (by norm_num)]
          linarith [Real.pi_gt_three]
        rw [div_le_iff₀ (by linarith)]
        nlinarith

/-- Conditional Chebyshev for ⟨a, Z⟩ with Z ~ N(0, I) independent of a. The plan's statement has `≤` in the event,
    which is false at a = 0 (the event is everything) for t > 1; the strict event is the true one. -/
lemma gauss_dot_tail {Ω' : Type*} [MeasurableSpace Ω'] (μ' : Measure Ω') [IsProbabilityMeasure μ'] {n : ℕ}
    (a : Ω' → Fin n → ℝ) (ha : Measurable a) {t : ℝ} (ht : 0 < t) :
    (μ'.prod (stdG (Fin n))) {ω | t * Real.sqrt (∑ j, a ω.1 j ^ 2) < |∑ j, a ω.1 j * ω.2 j|}
      ≤ ENNReal.ofReal (1 / t ^ 2) :=
  prod_le μ' (measurableSet_dot a ha t).1 fun ω => stdG_dot_tail (a ω) ht

/-- Gaussian anti-concentration of ⟨a, Z⟩ (density ≤ 1/√(2π)). -/
lemma gauss_dot_small {Ω' : Type*} [MeasurableSpace Ω'] (μ' : Measure Ω') [IsProbabilityMeasure μ'] {n : ℕ}
    (a : Ω' → Fin n → ℝ) (ha : Measurable a) {t : ℝ} (ht : 0 < t) :
    (μ'.prod (stdG (Fin n))) {ω | |∑ j, a ω.1 j * ω.2 j| < t * Real.sqrt (∑ j, a ω.1 j ^ 2)}
      ≤ ENNReal.ofReal t :=
  prod_le μ' (measurableSet_dot a ha t).2 fun ω => stdG_dot_small (a ω) ht

end Dot

end TensorEngine.Soundness
