/- Counterexamples to the stronger readings of tested-use noncancellation and update coherence
   (claim `sign_noncancellation_counterexamples`). -/
import Mathlib.Probability.Independence.Basic
import Mathlib.MeasureTheory.Measure.Lebesgue.Basic
import Mathlib.Basic.Real.Sign
import Mathlib.Analysis.SpecialFunctions.Pow.Real
import Mathlib.MeasureTheory.Measure.Real
import Mathlib.Analysis.Real.Pi.Bounds

open MeasureTheory ProbabilityTheory

namespace TensorEngine.SignStein

/-- Two independent Rademacher terms cancel with probability exactly 1/2. -/
theorem rademacher_cancel {Ω : Type*} [MeasureSpace Ω] [IsProbabilityMeasure (volume : Measure Ω)]
    (Z₁ Z₂ : Ω → ℝ) (hind : IndepFun Z₁ Z₂) (hm₁ : Measurable Z₁) (hm₂ : Measurable Z₂)
    (h₁p : volume.real {ω | Z₁ ω = 1} = 1 / 2) (h₁m : volume.real {ω | Z₁ ω = -1} = 1 / 2)
    (h₂p : volume.real {ω | Z₂ ω = 1} = 1 / 2) (h₂m : volume.real {ω | Z₂ ω = -1} = 1 / 2) :
    volume.real {ω | Z₁ ω + Z₂ ω = 0} = 1 / 2 ∧
      ∀ θ : ℝ, 0 < θ → volume.real {ω | θ ≤ (Z₁ ω + Z₂ ω) ^ 2} ≤ 1 / 2 := by
  have hs : ∀ (Z : Ω → ℝ) (a : ℝ), Measurable Z → MeasurableSet {ω | Z ω = a} :=
    fun Z a hZ => hZ (measurableSet_singleton a)
  set A₁ := {ω | Z₁ ω = 1}
  set B₁ := {ω | Z₁ ω = -1}
  set A₂ := {ω | Z₂ ω = 1}
  set B₂ := {ω | Z₂ ω = -1}
  have hind' : ∀ s t : Set ℝ, MeasurableSet s → MeasurableSet t →
      volume.real (Z₁ ⁻¹' s ∩ Z₂ ⁻¹' t) = volume.real (Z₁ ⁻¹' s) * volume.real (Z₂ ⁻¹' t) := fun s t hs ht => by
    simp only [Measure.real, hind.measure_inter_preimage_eq_mul s t hs ht, ENNReal.toReal_mul]
  have hAB : volume.real (A₁ ∩ B₂) = 1 / 4 := by
    rw [show A₁ ∩ B₂ = Z₁ ⁻¹' {1} ∩ Z₂ ⁻¹' {-1} from rfl, hind' _ _ (measurableSet_singleton _)
      (measurableSet_singleton _)]
    rw [show Z₁ ⁻¹' {1} = A₁ from rfl, show Z₂ ⁻¹' {-1} = B₂ from rfl, h₁p, h₂m]
    norm_num
  have hBA : volume.real (B₁ ∩ A₂) = 1 / 4 := by
    rw [show B₁ ∩ A₂ = Z₁ ⁻¹' {-1} ∩ Z₂ ⁻¹' {1} from rfl, hind' _ _ (measurableSet_singleton _)
      (measurableSet_singleton _)]
    rw [show Z₁ ⁻¹' {-1} = B₁ from rfl, show Z₂ ⁻¹' {1} = A₂ from rfl, h₁m, h₂p]
    norm_num
  have hdis : ∀ (Z : Ω → ℝ), Disjoint {ω | Z ω = 1} {ω | Z ω = -1} := fun Z =>
    Set.disjoint_left.2 fun ω h1 h2 => by
      simp only [Set.mem_setOf_eq] at h1 h2
      rw [h1] at h2
      norm_num at h2
  -- off A ∪ B the variable is null
  have hnull : ∀ (Z : Ω → ℝ), Measurable Z → volume.real {ω | Z ω = 1} = 1 / 2 →
      volume.real {ω | Z ω = -1} = 1 / 2 → volume.real ({ω | Z ω = 1} ∪ {ω | Z ω = -1})ᶜ = 0 := by
    intro Z hZ hp hm
    rw [measureReal_compl ((hs Z 1 hZ).union (hs Z (-1) hZ)), measureReal_union (hdis Z) (hs Z (-1) hZ), hp, hm]
    simp
    norm_num
  have hN := measureReal_union_le (μ := volume) (A₁ ∪ B₁)ᶜ (A₂ ∪ B₂)ᶜ
  rw [hnull Z₁ hm₁ h₁p h₁m, hnull Z₂ hm₂ h₂p h₂m] at hN
  have hzero : MeasurableSet {ω | Z₁ ω + Z₂ ω = 0} := (hm₁.add hm₂) (measurableSet_singleton 0)
  have hsub : {ω | Z₁ ω + Z₂ ω = 0} ⊆ ((A₁ ∩ B₂) ∪ (B₁ ∩ A₂)) ∪ ((A₁ ∪ B₁)ᶜ ∪ (A₂ ∪ B₂)ᶜ) := by
    intro ω h
    simp only [Set.mem_setOf_eq] at h
    simp only [A₁, A₂, B₁, B₂, Set.mem_union, Set.mem_inter_iff, Set.mem_compl_iff, Set.mem_setOf_eq]
    by_cases h1 : Z₁ ω = 1
    · by_cases h2 : Z₂ ω = -1
      · exact Or.inl (Or.inl ⟨h1, h2⟩)
      · by_cases h2' : Z₂ ω = 1
        · rw [h1, h2'] at h; norm_num at h
        · exact Or.inr (Or.inr (by tauto))
    · by_cases h1' : Z₁ ω = -1
      · by_cases h2 : Z₂ ω = 1
        · exact Or.inl (Or.inr ⟨h1', h2⟩)
        · by_cases h2' : Z₂ ω = -1
          · rw [h1', h2'] at h; norm_num at h
          · exact Or.inr (Or.inr (by tauto))
      · exact Or.inr (Or.inl (by tauto))
  have hsup : (A₁ ∩ B₂) ∪ (B₁ ∩ A₂) ⊆ {ω | Z₁ ω + Z₂ ω = 0} := by
    rintro ω (⟨h1, h2⟩ | ⟨h1, h2⟩) <;> simp only [Set.mem_setOf_eq, A₁, A₂, B₁, B₂] at h1 h2 ⊢ <;>
      rw [h1, h2] <;> norm_num
  have hdisj : Disjoint (A₁ ∩ B₂) (B₁ ∩ A₂) :=
    Set.disjoint_left.2 fun ω h1 h2 => Set.disjoint_left.1 (hdis Z₁) h1.1 h2.1
  have hmeasBA : MeasurableSet (B₁ ∩ A₂) := (hs Z₁ (-1) hm₁).inter (hs Z₂ 1 hm₂)
  have hunion : volume.real ((A₁ ∩ B₂) ∪ (B₁ ∩ A₂)) = 1 / 2 := by
    rw [measureReal_union hdisj hmeasBA, hAB, hBA]; norm_num
  have hhalf : volume.real {ω | Z₁ ω + Z₂ ω = 0} = 1 / 2 := by
    apply le_antisymm
    · calc volume.real {ω | Z₁ ω + Z₂ ω = 0}
          ≤ volume.real (((A₁ ∩ B₂) ∪ (B₁ ∩ A₂)) ∪ ((A₁ ∪ B₁)ᶜ ∪ (A₂ ∪ B₂)ᶜ)) := measureReal_mono hsub
        _ ≤ volume.real ((A₁ ∩ B₂) ∪ (B₁ ∩ A₂)) + volume.real ((A₁ ∪ B₁)ᶜ ∪ (A₂ ∪ B₂)ᶜ) :=
          measureReal_union_le _ _
        _ ≤ 1 / 2 + 0 := by
          rw [hunion]
          have : 0 ≤ volume.real ((A₁ ∪ B₁)ᶜ ∪ (A₂ ∪ B₂)ᶜ) := measureReal_nonneg
          linarith
        _ = 1 / 2 := by norm_num
    · rw [← hunion]; exact measureReal_mono hsup
  refine ⟨hhalf, fun θ hθ => ?_⟩
  have hsub2 : {ω | θ ≤ (Z₁ ω + Z₂ ω) ^ 2} ⊆ {ω | Z₁ ω + Z₂ ω = 0}ᶜ := by
    intro ω h h0
    simp only [Set.mem_setOf_eq] at h h0
    rw [h0] at h
    norm_num at h
    linarith
  calc volume.real {ω | θ ≤ (Z₁ ω + Z₂ ω) ^ 2} ≤ volume.real {ω | Z₁ ω + Z₂ ω = 0}ᶜ := measureReal_mono hsub2
    _ = 1 / 2 := by rw [measureReal_compl hzero, hhalf]; simp; norm_num

/-- The kurtosis family: x = ±√K w.p. 1/(2K), 0 otherwise; c = 1 and any remainder in [-√3, √3]: μ = K^{-1/2}. -/
theorem kurtosis_family (K : ℝ) (hK : 3 ≤ K) :
    1 / (2 * K) + 1 / (2 * K) + (1 - 1 / K) = 1 ∧
    1 / (2 * K) * Real.sqrt K ^ 2 + 1 / (2 * K) * (-Real.sqrt K) ^ 2 + (1 - 1 / K) * 0 ^ 2 = 1 ∧
    1 / (2 * K) * Real.sqrt K ^ 4 + 1 / (2 * K) * (-Real.sqrt K) ^ 4 + (1 - 1 / K) * 0 ^ 4 = K ∧
    ∀ r : ℝ, |r| < Real.sqrt 3 →
      1 / (2 * K) * (Real.sqrt K * Real.sign (Real.sqrt K + r))
        + 1 / (2 * K) * (-Real.sqrt K * Real.sign (-Real.sqrt K + r)) + (1 - 1 / K) * (0 * Real.sign (0 + r))
        = 1 / Real.sqrt K ∧
      (1 / Real.sqrt K) / (1 / Real.sqrt (1 ^ 2 + 1)) = Real.sqrt (2 / K) := by
  have hK0 : 0 < K := by linarith
  have hs : Real.sqrt K ^ 2 = K := Real.sq_sqrt hK0.le
  have hspos : 0 < Real.sqrt K := Real.sqrt_pos.2 hK0
  have h3 : Real.sqrt 3 ≤ Real.sqrt K := Real.sqrt_le_sqrt hK
  refine ⟨by field_simp; ring, ?_, ?_, fun r hr => ⟨?_, ?_⟩⟩
  · rw [neg_sq, hs]; field_simp; ring
  · have : Real.sqrt K ^ 4 = K ^ 2 := by rw [show (4 : ℕ) = 2 * 2 from rfl, pow_mul, hs]
    rw [show (-Real.sqrt K) ^ 4 = Real.sqrt K ^ 4 by ring, this]; field_simp; ring
  · have hr' := abs_lt.1 hr
    rw [Real.sign_of_pos (by linarith), Real.sign_of_neg (by linarith)]
    field_simp
    nlinarith [hs]
  · rw [show (1 : ℝ) ^ 2 + 1 = 2 by norm_num, Real.sqrt_div' 2 hK0.le]
    field_simp

/-- A shared remainder: iid Rademacher inputs, balanced signs, R_j = ε_j X_j r: y = n 1{|r| < c}. -/
theorem shared_remainder (m : ℕ) (X : Fin (2 * m) → ℝ) (c r : ℝ) (hX : ∀ j, X j = 1 ∨ X j = -1) (hc : 0 < c)
    (hr : |r| ≠ c) :
    ∑ j : Fin (2 * m), X j * Real.sign (c * X j + (if (j : ℕ) < m then 1 else -1) * X j * r)
      = if |r| < c then 2 * (m : ℝ) else 0 := by
  set g : ℕ → ℝ := fun i => Real.sign (c + (if i < m then 1 else -1) * r)
  have hterm : ∀ j : Fin (2 * m), X j * Real.sign (c * X j + (if (j : ℕ) < m then 1 else -1) * X j * r) = g j := by
    intro j
    have e : c * X j + (if (j : ℕ) < m then 1 else -1) * X j * r = X j * (c + (if (j : ℕ) < m then 1 else -1) * r) := by
      ring
    rw [e]
    rcases hX j with h | h <;> rw [h]
    · simp [g]
    · simp only [g, neg_one_mul, Real.sign_neg, neg_neg]
  rw [Finset.sum_congr rfl fun j _ => hterm j, Fin.sum_univ_eq_sum_range g (2 * m), two_mul, Finset.sum_range_add]
  have h1 : ∑ x ∈ Finset.range m, g x = m * Real.sign (c + r) := by
    rw [Finset.sum_congr rfl fun x hx => show g x = Real.sign (c + r) by
      simp [g, Finset.mem_range.1 hx]]
    simp
  have h2 : ∑ x ∈ Finset.range m, g (m + x) = m * Real.sign (c - r) := by
    rw [Finset.sum_congr rfl fun x _ => show g (m + x) = Real.sign (c - r) by
      simp only [g, show ¬ (m + x < m) by omega, if_false]; ring_nf]
    simp
  rw [h1, h2]
  split_ifs with hrc
  · have := abs_lt.1 hrc
    rw [Real.sign_of_pos (by linarith), Real.sign_of_pos (by linarith)]
    ring
  · have hgt : c < |r| := lt_of_le_of_ne (not_lt.1 hrc) (Ne.symm hr)
    rcases lt_abs.1 hgt with h | h
    · rw [Real.sign_of_pos (by linarith), Real.sign_of_neg (by linarith)]; ring
    · rw [Real.sign_of_neg (by linarith), Real.sign_of_pos (by linarith)]; ring

/-- The uniform law on [-√3, √3] puts c / √3 on |R| < c. -/
theorem uniform_small (c : ℝ) (hc : 0 < c) (hc3 : c ≤ Real.sqrt 3) :
    (1 / (2 * Real.sqrt 3)) * volume.real (Set.Icc (-Real.sqrt 3) (Real.sqrt 3) ∩ {r | |r| < c}) = c / Real.sqrt 3 := by
  have h3 : 0 < Real.sqrt 3 := by positivity
  have hset : Set.Icc (-Real.sqrt 3) (Real.sqrt 3) ∩ {r | |r| < c} = Set.Ioo (-c) c := by
    ext r
    simp only [Set.mem_inter_iff, Set.mem_Icc, Set.mem_setOf_eq, Set.mem_Ioo, abs_lt]
    constructor
    · exact fun h => h.2
    · exact fun h => ⟨⟨by linarith [h.1], by linarith [h.2]⟩, h⟩
  rw [hset, Measure.real, Real.volume_Ioo, ENNReal.toReal_ofReal (by linarith)]
  field_simp
  ring

end TensorEngine.SignStein

namespace TensorEngine.SignStein

/-- The ReLU upper family (P41 open answer (20)–(22)): σ² = (π-1)/(2π), m = (2π)^{-1/2}, a = π-1, k = π/2, G_t =
    (1+t)Z₊ + (a-t)(-Z)₊ - k|W|: Cov(Z₊, G_t) = t/2, E G_t = 0 and Var G_t = Q₀ + (1-a)t + t². Only the arithmetic
    on the given ReLU moments σ², m (not derived here). -/
theorem relu_family (t : ℝ) :
    let σ2 := (Real.pi - 1) / (2 * Real.pi)
    let m := 1 / Real.sqrt (2 * Real.pi)
    let a := Real.pi - 1
    let k := Real.pi / 2
    (1 + t) * σ2 - (a - t) * m ^ 2 = t / 2 ∧ (1 + t) * m + (a - t) * m - k * (2 * m) = 0 ∧
    (1 + t) ^ 2 * σ2 + (a - t) ^ 2 * σ2 - 2 * (1 + t) * (a - t) * m ^ 2 + k ^ 2 * (1 - 4 * m ^ 2)
      = 3 * Real.pi ^ 2 / 4 - 2 * Real.pi + 1 + (1 - a) * t + t ^ 2 := by
  intro σ2 m a k
  have hpi : 0 < Real.pi := Real.pi_pos
  have hm : m ^ 2 = 1 / (2 * Real.pi) := by
    simp only [m, div_pow, one_pow, Real.sq_sqrt (by positivity : (0 : ℝ) ≤ 2 * Real.pi)]
  refine ⟨?_, by simp only [a, k]; ring, ?_⟩
  · rw [hm]; simp only [σ2, a]; field_simp; ring
  · rw [hm]; simp only [σ2, a, k]; field_simp; ring

/-- The ReLU limits and roots: the upper family's limiting response factor L₀ = 2/√(1+π²/4) - 1 is positive (π² < 12),
    and the lower family's raw response 2/√(1+k²) - 1 vanishes at k = √3 where its covariance factor π - 2k does not. -/
theorem relu_roots :
    0 < 2 / Real.sqrt (1 + Real.pi ^ 2 / 4) - 1 ∧ 2 / Real.sqrt (1 + Real.sqrt 3 ^ 2) - 1 = 0 ∧
      Real.pi - 2 * Real.sqrt 3 ≠ 0 := by
  have hp := Real.pi_lt_d2
  have hp3 := Real.pi_gt_three
  have h3 : (17 : ℝ) / 10 < Real.sqrt 3 := by
    rw [Real.lt_sqrt (by norm_num)]; norm_num
  refine ⟨?_, ?_, ?_⟩
  · have hs : Real.sqrt (1 + Real.pi ^ 2 / 4) < 2 := by
      rw [Real.sqrt_lt' (by norm_num)]; nlinarith
    have hs0 : 0 < Real.sqrt (1 + Real.pi ^ 2 / 4) := Real.sqrt_pos.2 (by positivity)
    rw [sub_pos, lt_div_iff₀ hs0]; linarith
  · rw [Real.sq_sqrt (by norm_num : (0 : ℝ) ≤ 3), show (1 : ℝ) + 3 = 2 ^ 2 by norm_num,
      Real.sqrt_sq (by norm_num : (0 : ℝ) ≤ 2)]
    norm_num
  · intro h; linarith

end TensorEngine.SignStein
