/- Fourth-moment law of large numbers with the explicit m⁻² rate, for iid samples in any measurable space:
   E (Σ_{i<k} X_i)⁴ = k m₄ + 3 k (k-1) m₂² for independent centred X_i in L⁴, then Markov on the fourth power.
   The rate is summable in m, which is what Borel–Cantelli needs. -/
import Mathlib.Analysis.PSeries
import Mathlib.Probability.Independence.Integration
import Mathlib.Probability.Moments.Variance

open MeasureTheory ProbabilityTheory

noncomputable section

namespace TensorEngine.ProgramsAS

lemma integrable_pow_of_memLp_four {Ω : Type*} [MeasurableSpace Ω] {P : Measure Ω} [IsProbabilityMeasure P]
    {f : Ω → ℝ} (hf : MemLp f 4 P) {j : ℕ} (hj : j ≤ 4) : Integrable (fun ω => f ω ^ j) P := by
  rcases Nat.eq_zero_or_pos j with rfl | hj0
  · simp
  have h : MemLp f (j : ENNReal) P := hf.mono_exponent (by exact_mod_cast hj)
  have hn := h.integrable_norm_pow'
  exact (integrable_norm_iff (hf.aestronglyMeasurable.pow j)).1 (by simpa [norm_pow] using hn)

/-- Moments of a sum of independent centred L⁴ variables with common second and fourth moments. -/
lemma sum_moments {Ω ι : Type*} [MeasurableSpace Ω] {P : Measure Ω} [IsProbabilityMeasure P] [DecidableEq ι]
    {X : ι → Ω → ℝ} (hind : iIndepFun X P) (hL : ∀ i, MemLp (X i) 4 P) (h0 : ∀ i, ∫ ω, X i ω ∂P = 0)
    {m2 m4 : ℝ} (h2 : ∀ i, ∫ ω, X i ω ^ 2 ∂P = m2) (h4 : ∀ i, ∫ ω, X i ω ^ 4 ∂P = m4) (s : Finset ι) :
    MemLp (∑ i ∈ s, X i) 4 P ∧ ∫ ω, (∑ i ∈ s, X i) ω ^ 2 ∂P = s.card * m2 ∧
      ∫ ω, (∑ i ∈ s, X i) ω ^ 4 ∂P = s.card * m4 + 3 * s.card * (s.card - 1) * m2 ^ 2 := by
  induction s using Finset.induction_on with
  | empty => simp
  | insert a s ha ih =>
    obtain ⟨hS, h2S, h4S⟩ := ih
    set S : Ω → ℝ := ∑ i ∈ s, X i with hSdef
    have hT := hL a
    have hST : IndepFun S (X a) P :=
      hind.indepFun_finsetSum_of_notMem₀ (fun i => (hL i).aemeasurable) ha
    have hES : ∫ ω, S ω ∂P = 0 := by
      simp only [hSdef, Finset.sum_apply]
      rw [integral_finsetSum _ fun i _ => (hL i).integrable (by norm_num)]
      simp [h0]
    have hSi := fun j (hj : j ≤ 4) => integrable_pow_of_memLp_four hS hj
    have hTi := fun j (hj : j ≤ 4) => integrable_pow_of_memLp_four hT hj
    have hint : ∀ j k : ℕ, j ≤ 4 → k ≤ 4 → Integrable (fun ω => S ω ^ j * X a ω ^ k) P := by
      intro j k hj hk
      exact (hST.comp (by fun_prop : Measurable fun x : ℝ => x ^ j)
        (by fun_prop : Measurable fun x : ℝ => x ^ k)).integrable_mul (hSi j hj) (hTi k hk)
    have hmul : ∀ j k : ℕ, ∫ ω, S ω ^ j * X a ω ^ k ∂P = (∫ ω, S ω ^ j ∂P) * ∫ ω, X a ω ^ k ∂P := by
      intro j k
      exact hST.integral_fun_comp_mul_comp hS.aemeasurable hT.aemeasurable
        (by fun_prop : Continuous fun x : ℝ => x ^ j).aestronglyMeasurable
        (by fun_prop : Continuous fun x : ℝ => x ^ k).aestronglyMeasurable
    have hE1 : ∫ ω, X a ω ^ 1 ∂P = 0 := by simpa using h0 a
    have hS1 : ∫ ω, S ω ^ 1 ∂P = 0 := by simpa using hES
    have hsum : ∑ i ∈ insert a s, X i = X a + S := by rw [Finset.sum_insert ha]
    have hcard : ((insert a s).card : ℝ) = s.card + 1 := by
      rw [Finset.card_insert_of_notMem ha]
      push_cast
      ring
    rw [hsum, hcard]
    refine ⟨hT.add hS, ?_, ?_⟩
    · have hpt : ∀ ω, (X a + S) ω ^ 2 = S ω ^ 2 + 2 * (S ω ^ 1 * X a ω ^ 1) + X a ω ^ 2 := by
        intro ω
        simp only [Pi.add_apply]
        ring
      have i11 := hint 1 1 (by norm_num) (by norm_num)
      have e1 : Integrable (fun ω => S ω ^ 2 + 2 * (S ω ^ 1 * X a ω ^ 1)) P :=
        (hSi 2 (by norm_num)).add (i11.const_mul 2)
      simp_rw [hpt]
      rw [integral_add e1 (hTi 2 (by norm_num)), integral_add (hSi 2 (by norm_num)) (i11.const_mul 2),
        integral_const_mul, hmul, h2S, hS1, h2]
      ring
    · have hpt : ∀ ω, (X a + S) ω ^ 4 = S ω ^ 4 + 4 * (S ω ^ 3 * X a ω ^ 1) + 6 * (S ω ^ 2 * X a ω ^ 2)
          + 4 * (S ω ^ 1 * X a ω ^ 3) + X a ω ^ 4 := by
        intro ω
        simp only [Pi.add_apply]
        ring
      have i31 := hint 3 1 (by norm_num) (by norm_num)
      have i22 := hint 2 2 (by norm_num) (by norm_num)
      have i13 := hint 1 3 (by norm_num) (by norm_num)
      have iS4 := hSi 4 le_rfl
      have e1 : Integrable (fun ω => S ω ^ 4 + 4 * (S ω ^ 3 * X a ω ^ 1)) P := iS4.add (i31.const_mul 4)
      have e2 : Integrable (fun ω => S ω ^ 4 + 4 * (S ω ^ 3 * X a ω ^ 1) + 6 * (S ω ^ 2 * X a ω ^ 2)) P :=
        e1.add (i22.const_mul 6)
      have e3 : Integrable (fun ω => S ω ^ 4 + 4 * (S ω ^ 3 * X a ω ^ 1) + 6 * (S ω ^ 2 * X a ω ^ 2)
          + 4 * (S ω ^ 1 * X a ω ^ 3)) P := e2.add (i13.const_mul 4)
      simp_rw [hpt]
      rw [integral_add e3 (hTi 4 le_rfl), integral_add e2 (i13.const_mul 4), integral_add e1 (i22.const_mul 6),
        integral_add iS4 (i31.const_mul 4), integral_const_mul, integral_const_mul, integral_const_mul,
        hmul, hmul, hmul, h4S, h4, hE1, hS1, h2, h2S]
      ring

/-- Fourth-moment LLN for iid samples in any space, with C = E(ψ-μ)⁴ + 3 (E(ψ-μ)²)² and the m⁻² rate. -/
theorem lln_pi_fourth {X : Type*} [MeasurableSpace X] (ν : Measure X) [IsProbabilityMeasure ν] {ψ : X → ℝ}
    (hψ : MemLp ψ 4 ν) {m : ℕ} (hm : 0 < m) {ε : ℝ} (hε : 0 < ε) :
    (Measure.pi fun _ : Fin m => ν) {y | ε ≤ |(∑ i, ψ (y i)) / m - ∫ x, ψ x ∂ν|}
      ≤ ENNReal.ofReal ((∫ x, (ψ x - ∫ z, ψ z ∂ν) ^ 4 ∂ν + 3 * (∫ x, (ψ x - ∫ z, ψ z ∂ν) ^ 2 ∂ν) ^ 2)
        / (ε ^ 4 * m ^ 2)) := by
  set μ := ∫ x, ψ x ∂ν with hμ
  set P := Measure.pi fun _ : Fin m => ν with hP
  set φ : X → ℝ := fun x => ψ x - μ with hφ
  have hφL : MemLp φ 4 ν := hψ.sub (memLp_const μ)
  set Z : Fin m → (Fin m → X) → ℝ := fun i y => φ (y i) with hZ
  have hind : iIndepFun Z P := iIndepFun_pi (μ := fun _ : Fin m => ν) (X := fun _ => φ) fun _ => hφL.aemeasurable
  have hZL : ∀ i, MemLp (Z i) 4 P := fun i => hφL.comp_measurePreserving (measurePreserving_eval _ i)
  have hmom : ∀ (i : Fin m) (k : ℕ), ∫ y, Z i y ^ k ∂P = ∫ x, φ x ^ k ∂ν := by
    intro i k
    have h := integral_map (μ := P) (φ := fun y : Fin m → X => y i) (f := fun x => φ x ^ k)
      (measurable_pi_apply i).aemeasurable
      (by rw [(measurePreserving_eval _ i).map_eq]; exact hφL.aestronglyMeasurable.pow k)
    rw [(measurePreserving_eval _ i).map_eq] at h
    exact h.symm
  have hφ0 : ∫ x, φ x ∂ν = 0 := by
    simp only [hφ]
    rw [integral_sub (hψ.integrable (by norm_num)) (integrable_const μ)]
    simp [hμ]
  have h0 : ∀ i, ∫ y, Z i y ∂P = 0 := fun i => by simpa [hφ0] using hmom i 1
  obtain ⟨hS, -, h4S⟩ := sum_moments hind hZL h0 (fun i => hmom i 2) (fun i => hmom i 4) Finset.univ
  set m2 := ∫ x, φ x ^ 2 ∂ν
  set m4 := ∫ x, φ x ^ 4 ∂ν
  have hm0 : (0 : ℝ) < m := by exact_mod_cast hm
  set f : (Fin m → X) → ℝ := fun y => ((∑ i, ψ (y i)) / m - μ) ^ 4 with hf
  have hfS : ∀ y, f y = (∑ i, Z i) y ^ 4 / (m : ℝ) ^ 4 := by
    intro y
    simp only [hf, hZ, hφ, Finset.sum_apply, Finset.sum_sub_distrib, Finset.sum_const, Finset.card_univ,
      Fintype.card_fin, nsmul_eq_mul]
    field_simp
  have hfint : Integrable f P := by
    have := (integrable_pow_of_memLp_four hS (le_refl 4)).div_const ((m : ℝ) ^ 4)
    exact this.congr (Filter.Eventually.of_forall fun y => (hfS y).symm)
  have hfI : ∫ y, f y ∂P ≤ (m4 + 3 * m2 ^ 2) / (m : ℝ) ^ 2 := by
    simp_rw [hfS]
    rw [integral_div, h4S]
    simp only [Finset.card_univ, Fintype.card_fin]
    rw [div_le_div_iff₀ (by positivity) (by positivity)]
    have hm1 : (1 : ℝ) ≤ m := by exact_mod_cast hm
    have h4 : 0 ≤ m4 := integral_nonneg fun x => by positivity
    have hmm : 0 ≤ (m : ℝ) * (m - 1) := mul_nonneg hm0.le (sub_nonneg.2 hm1)
    have hnn : 0 ≤ (m : ℝ) ^ 2 * (m4 * ((m : ℝ) * (m - 1)) + 3 * m2 ^ 2 * m) :=
      mul_nonneg (sq_nonneg _) (add_nonneg (mul_nonneg h4 hmm) (by positivity))
    nlinarith [hnn]
  have hsub : {y | ε ≤ |(∑ i, ψ (y i)) / m - μ|} ⊆ {y | ε ^ 4 ≤ f y} := by
    intro y hy
    have h := pow_le_pow_left₀ hε.le hy 4
    rwa [Even.pow_abs (by decide)] at h
  have hmark := mul_meas_ge_le_integral_of_nonneg (μ := P) (Filter.Eventually.of_forall fun y => by positivity)
    hfint (ε ^ 4)
  have hreal : P.real {y | ε ^ 4 ≤ f y} ≤ (m4 + 3 * m2 ^ 2) / (ε ^ 4 * (m : ℝ) ^ 2) := by
    rw [le_div_iff₀ (by positivity)]
    have := hmark.trans hfI
    calc P.real {y | ε ^ 4 ≤ f y} * (ε ^ 4 * (m : ℝ) ^ 2) = ε ^ 4 * P.real {y | ε ^ 4 ≤ f y} * (m : ℝ) ^ 2 := by ring
      _ ≤ (m4 + 3 * m2 ^ 2) / (m : ℝ) ^ 2 * (m : ℝ) ^ 2 := by gcongr
      _ = m4 + 3 * m2 ^ 2 := by field_simp
  calc P {y | ε ≤ |(∑ i, ψ (y i)) / m - μ|} ≤ P {y | ε ^ 4 ≤ f y} := measure_mono hsub
    _ = ENNReal.ofReal (P.real {y | ε ^ 4 ≤ f y}) := (ofReal_measureReal (measure_ne_top _ _)).symm
    _ ≤ _ := ENNReal.ofReal_le_ofReal hreal

/-- The fourth-moment bound with the m-independent constant pulled out: a O(m⁻²) tail. -/
theorem lln_pi_fourth_le {X : Type*} [MeasurableSpace X] (ν : Measure X) [IsProbabilityMeasure ν]
    {ψ : X → ℝ} (hψ : MemLp ψ 4 ν) {ε : ℝ} (hε : 0 < ε) :
    ∃ C : ℝ, 0 ≤ C ∧ ∀ m : ℕ, 0 < m →
      (Measure.pi fun _ : Fin m => ν) {y | ε ≤ |(∑ i, ψ (y i)) / m - ∫ x, ψ x ∂ν|}
        ≤ ENNReal.ofReal (C / (m : ℝ) ^ 2) := by
  set C0 := ∫ x, (ψ x - ∫ z, ψ z ∂ν) ^ 4 ∂ν + 3 * (∫ x, (ψ x - ∫ z, ψ z ∂ν) ^ 2 ∂ν) ^ 2
  refine ⟨C0 / ε ^ 4, ?_, fun m hm => ?_⟩
  · have h4 : 0 ≤ ∫ x, (ψ x - ∫ z, ψ z ∂ν) ^ 4 ∂ν := integral_nonneg fun x => by positivity
    positivity
  · refine (lln_pi_fourth ν hψ hm hε).trans_eq ?_
    rw [div_div]

/-- The tail probabilities of the fourth-moment law are summable in the sample size (Borel–Cantelli). -/
theorem lln_pi_fourth_tsum_ne_top {X : Type*} [MeasurableSpace X] (ν : Measure X) [IsProbabilityMeasure ν]
    {ψ : X → ℝ} (hψ : MemLp ψ 4 ν) {ε : ℝ} (hε : 0 < ε) :
    ∑' m : ℕ, (Measure.pi fun _ : Fin m => ν) {y | ε ≤ |(∑ i, ψ (y i)) / m - ∫ x, ψ x ∂ν|} ≠ ⊤ := by
  obtain ⟨C, hC, hbound⟩ := lln_pi_fourth_le ν hψ hε
  rw [tsum_eq_zero_add' ENNReal.summable]
  refine ENNReal.add_ne_top.2 ⟨measure_ne_top _ _, ?_⟩
  have hsum : Summable fun n : ℕ => C / ((n + 1 : ℕ) : ℝ) ^ 2 := by
    have := (summable_nat_add_iff 1).2 (Real.summable_one_div_nat_pow.2 one_lt_two)
    exact (this.mul_left C).congr fun n => by simp [div_eq_mul_inv]
  refine ne_top_of_le_ne_top (b := ENNReal.ofReal (∑' n : ℕ, C / ((n + 1 : ℕ) : ℝ) ^ 2))
    ENNReal.ofReal_ne_top ?_
  rw [ENNReal.ofReal_tsum_of_nonneg (fun n => by positivity) hsum]
  exact ENNReal.tsum_le_tsum fun n => hbound (n + 1) n.succ_pos

end TensorEngine.ProgramsAS
