-- owner: S-G9
import TensorEngine.Proofs.GaussPi
import TensorEngine.Proofs.VardimRate.BetaStar.Truncation
import TensorEngine.Proofs.VardimRate.BetaStar.TruncatedMGF

open MeasureTheory ProbabilityTheory Finset Set Filter
open scoped ENNReal Topology

noncomputable section

namespace TensorEngine.VardimReal.BetaStar

/-- One-sided Nagaev bound, obtained by truncating each independent summand. -/
private theorem nagaev_upper {Ω : Type} [MeasurableSpace Ω] (μ : Measure Ω) [IsProbabilityMeasure μ]
    {N : ℕ} (hN : 0 < N) (X : Fin N → Ω → ℝ) (hX : ∀ i, Measurable (X i))
    (hind : iIndepFun X μ) (hcX : ∀ i, Integrable (X i) μ ∧ ∫ ω, X i ω ∂μ = 0)
    {K c α t : ℝ} (hK : 1 ≤ K) (hc : 0 < c) (hα : 0 < α) (hα₁ : α ≤ 1) (ht : 0 < t)
    (htail : ∀ i u, 0 ≤ u → μ {ω | u ≤ |X i ω|} ≤ ENNReal.ofReal (K * Real.exp (-(c * u ^ α))))
    (hb : truncBias K c α * N * Real.exp (-(c/2 * (t/4) ^ α)) ≤ t/4) :
    μ {ω | t ≤ ∑ i, X i ω} ≤ ENNReal.ofReal
      (N * K * Real.exp (-(c * (t/4) ^ α)) +
        Real.exp (-(min (c * (t/4) ^ α) (t^2 / (8 * truncB K c α * N))))) := by
  let M := t/4
  let B := truncB K c α
  let C₁ := truncBias K c α * Real.exp (-(c/2 * M^α))
  have hK0 := zero_lt_one.trans_le hK
  have hB : 0 < B := truncB_pos hK0 hc hα
  have hM : 0 < M := by unfold M; positivity
  have hn : (0 : ℝ) < N := by exact_mod_cast hN
  let a₁ := c/2*M^(α-1)
  let a₂ := t/(4*B*N)
  let lam := min a₁ a₂
  have ha₁ : 0 < a₁ := mul_pos (half_pos hc) (Real.rpow_pos_of_pos hM _)
  have ha₂ : 0 < a₂ := div_pos ht (by positivity)
  have hlam : 0 < lam := lt_min ha₁ ha₂
  have hcut : lam * B * N ≤ t/4 := by
    calc
      _ ≤ a₂ * B * N :=
        mul_le_mul_of_nonneg_right (mul_le_mul_of_nonneg_right (min_le_right _ _) hB.le) hn.le
      _ = _ := by dsimp [a₂]; field_simp
  have hstretch : lam*t/2 = min (c*M^α) (t^2/(8*B*N)) := by
    have htM : t = 4*M := by dsimp [M]; ring
    have hfirst : a₁*t/2 = c*M^α := by
      conv_lhs => rw [htM]
      unfold a₁
      rw [show c/2*M^(α-1)*(4*M)/2 = c*(M^(α-1)*M) by ring,
        ← Real.rpow_add_one hM.ne', sub_add_cancel]
    have hsecond : a₂*t/2 = t^2/(8*B*N) := by dsimp [a₂]; field_simp; ring
    change min a₁ a₂ * t/2 = _
    rw [div_eq_mul_inv, mul_assoc, min_mul_of_nonneg _ _ (by positivity)]
    congr 1
    · calc
        _ = a₁*t/2 := by ring
        _ = _ := hfirst
    · calc
        _ = a₂*t/2 := by ring
        _ = _ := hsecond
  let Y (i : Fin N) := truncate M (X i)
  have hYm (i : Fin N) : Measurable (Y i) :=
    (hX i).indicator (measurableSet_le (continuous_abs.measurable.comp (hX i)) measurable_const)
  let g : ℝ → ℝ := {u : ℝ | |u| ≤ M}.indicator id
  have hgm : Measurable g := measurable_id.indicator
    (measurableSet_le continuous_abs.measurable measurable_const)
  have hYind : iIndepFun Y μ := by
    convert hind.comp (fun _ => g) (fun _ => hgm) using 1
    funext i x
    by_cases hx : |X i x| ≤ M <;> simp [Y, truncate, g, hx]
  have hmgf (i : Fin N) := truncated_mgf_bound μ (X i) (hX i) (hcX i).1 (hcX i).2
    hK0.le hc hα hα₁ hM hlam.le (min_le_left a₁ a₂) (htail i)
  let Z : Ω → ℝ := ∑ i, Y i
  have hZi : Integrable (fun x => Real.exp (lam*Z x)) μ :=
    hYind.integrable_exp_mul_sum hYm (s := univ) (fun i _ => (hmgf i).1)
  have hZmgf : mgf Z μ lam ≤ Real.exp (N * (lam*C₁ + lam^2*B)) := by
    unfold Z
    rw [hYind.mgf_sum hYm]
    calc
      _ ≤ ∏ _i : Fin N, Real.exp (lam*C₁ + lam^2*B) :=
        prod_le_prod₀ (fun _ _ => mgf_nonneg) (fun i _ => (hmgf i).2)
      _ = _ := by simp only [prod_const, card_univ, Fintype.card_fin, Real.exp_nat_mul]
  have hb' : (N:ℝ)*C₁ ≤ t/4 := by
    convert hb using 1
    unfold C₁ M
    ring
  have hbudget : -lam*t + N * (lam*C₁ + lam^2*B) ≤ -(lam*t/2) := by
    have h₁ := mul_le_mul_of_nonneg_left hb' hlam.le
    have h₂ := mul_le_mul_of_nonneg_left hcut hlam.le
    linarith only [h₁, h₂]
  have hZT : μ {x | t ≤ Z x} ≤ ENNReal.ofReal (Real.exp (-(lam*t/2))) := by
    rw [← ofReal_measureReal (measure_ne_top _ _)]
    apply ENNReal.ofReal_le_ofReal
    calc
      _ ≤ Real.exp (-lam*t) * mgf Z μ lam := measure_ge_le_exp_mul_mgf t hlam.le hZi
      _ ≤ Real.exp (-lam*t) * Real.exp (N*(lam*C₁+lam^2*B)) :=
        mul_le_mul_of_nonneg_left hZmgf (Real.exp_pos _).le
      _ ≤ _ := by rw [← Real.exp_add]; exact Real.exp_le_exp.mpr hbudget
  let E : Set Ω := ⋃ i, {x | M < |X i x|}
  have hE : μ E ≤ ENNReal.ofReal (N*K*Real.exp (-(c*M^α))) := by
    refine (measure_iUnion_fintype_le μ _).trans ?_
    calc
      _ ≤ ∑ _i : Fin N, ENNReal.ofReal (K * Real.exp (-(c*M^α))) :=
        sum_le_sum fun i _ =>
          (measure_mono (show {x | M < |X i x|} ⊆ {x | M ≤ |X i x|} from
            fun x hx => le_of_lt (show M < |X i x| from hx))).trans (htail i M hM.le)
      _ = _ := by
        rw [sum_const, card_univ, Fintype.card_fin, nsmul_eq_mul, ← ENNReal.ofReal_natCast,
          ← ENNReal.ofReal_mul (Nat.cast_nonneg N), ← mul_assoc]
  have hsub : {x | t ≤ ∑ i, X i x} ⊆ E ∪ {x | t ≤ Z x} := by
    intro x hx
    by_cases he : x ∈ E
    · exact Or.inl he
    · right
      have hv (i : Fin N) : Y i x = X i x := by
        have hlt : ¬M < |X i x| := fun hh => he (mem_iUnion.2 ⟨i, hh⟩)
        exact indicator_of_mem (show x ∈ {z | |X i z| ≤ M} from le_of_not_gt hlt) _
      change t ≤ Z x
      unfold Z
      simp only [Finset.sum_apply, hv]
      exact hx
  refine (measure_mono hsub).trans ((measure_union_le _ _).trans ((add_le_add hE hZT).trans_eq ?_))
  rw [← ENNReal.ofReal_add (by positivity) (Real.exp_pos _).le, hstretch]

/-- Truncated Chernoff for independent, not necessarily identically distributed, centered summands. -/
theorem nagaev {Ω : Type} [MeasurableSpace Ω] (μ : Measure Ω) [IsProbabilityMeasure μ]
    {N : ℕ} (hN : 0 < N) (X : Fin N → Ω → ℝ) (hX : ∀ i, Measurable (X i))
    (hind : iIndepFun X μ) (hcX : ∀ i, Integrable (X i) μ ∧ ∫ ω, X i ω ∂μ = 0)
    {K c α t : ℝ} (hK : 1 ≤ K) (hc : 0 < c) (hα : 0 < α) (hα₁ : α ≤ 1) (ht : 0 < t)
    (htail : ∀ i u, 0 ≤ u → μ {ω | u ≤ |X i ω|} ≤ ENNReal.ofReal (K * Real.exp (-(c * u ^ α))))
    (hb : truncBias K c α * N * Real.exp (-(c/2 * (t/4) ^ α)) ≤ t/4) :
    μ {ω | t ≤ |∑ i, X i ω|} ≤ ENNReal.ofReal
      (2 * N * K * Real.exp (-(c * (t/4) ^ α)) +
        2 * Real.exp (-(min (c * (t/4) ^ α) (t^2 / (8 * truncB K c α * N))))) := by
  let Z (i : Fin N) (ω : Ω) := -X i ω
  have hZ (i) : Measurable (Z i) := (hX i).neg
  have hZi : iIndepFun Z μ := hind.comp (fun _ x => -x) (fun _ => measurable_neg)
  have hZc (i) : Integrable (Z i) μ ∧ (∫ ω, Z i ω ∂μ) = 0 := by
    refine ⟨(hcX i).1.neg, ?_⟩
    simp [Z, integral_neg, (hcX i).2]
  have hZtail (i) (u : ℝ) (hu : 0 ≤ u) :
      μ {ω | u ≤ |Z i ω|} ≤ ENNReal.ofReal (K * Real.exp (-(c*u^α))) := by
    simpa only [Z, abs_neg] using htail i u hu
  have h₁ := nagaev_upper μ hN X hX hind hcX hK hc hα hα₁ ht htail hb
  have h₂ := nagaev_upper μ hN Z hZ hZi hZc hK hc hα hα₁ ht hZtail hb
  have hsub : {ω | t ≤ |∑ i, X i ω|} ⊆
      {ω | t ≤ ∑ i, X i ω} ∪ {ω | t ≤ ∑ i, Z i ω} := by
    intro ω hω
    change t ≤ |∑ i, X i ω| at hω
    rcases le_abs.mp hω with h | h
    · exact Or.inl h
    · right
      change t ≤ ∑ i, Z i ω
      simpa only [Z, sum_neg_distrib] using h
  refine (measure_mono hsub).trans ((measure_union_le _ _).trans ((add_le_add h₁ h₂).trans_eq ?_))
  have hK' : 0 ≤ K := zero_le_one.trans hK
  rw [← ENNReal.ofReal_add (by positivity) (by positivity)]
  congr 1
  ring

/-- Fixed-threshold Gaussian row concentration, uniform over an envelope. -/
def AverageLaw (d r : ℕ) (A δ : ℝ) : Prop :=
    ∃ K > (0 : ℝ), ∃ c > (0 : ℝ), ∃ N₀ : ℕ, ∀ (N : ℕ), N₀ ≤ N →
    ∀ (f : (Fin d → ℝ) → ℝ), Measurable f → (∀ z, |f z| ≤ A * (1 + ‖z‖ ^ r)) →
      (Measure.pi fun _ : Fin N => Programs.stdPi d)
        {z | δ ≤ |(∑ i, (f (z i) - ∫ x, f x ∂Programs.stdPi d)) / N|} ≤
        ENNReal.ofReal (K * Real.exp (-(c * (N : ℝ) ^ (min 1 (2 / (r : ℝ))))))

/-- Corollary 1a on standard Gaussian rows; scales are part of the integrand. -/
theorem gaussian_average (d r : ℕ) (hr : 0 < r) (A δ : ℝ) (hδ : 0 < δ) (hδ₁ : δ ≤ 1) :
    AverageLaw d r A δ := by
  sorry

/-- Root-N Gaussian fluctuation bound on the admissible Y window. -/
def RootLaw (d r : ℕ) (A : ℝ) : Prop :=
    ∃ K > (0 : ℝ), ∃ C₂ > (0 : ℝ), ∀ (N : ℕ), 16 ≤ N → ∀ (Y : ℝ),
    4 * Real.log N + C₂ ≤ Y → Y ≤ (N : ℝ) ^ (1 / ((r : ℝ) - 1)) →
    ∀ (f : (Fin d → ℝ) → ℝ), Measurable f → (∀ z, |f z| ≤ A * (1 + ‖z‖ ^ r)) →
      (Measure.pi fun _ : Fin N => Programs.stdPi d)
        {z | K * Real.sqrt Y ≤ |(∑ i, (f (z i) - ∫ x, f x ∂Programs.stdPi d)) / Real.sqrt N|} ≤
        ENNReal.ofReal (C₂ * Real.exp (-(Y/2)))

/-- Corollary 1b on standard Gaussian rows. -/
theorem gaussian_root_fluctuation (d r : ℕ) (hr : 2 ≤ r) (A : ℝ) :
    RootLaw d r A := by
  sorry

end TensorEngine.VardimReal.BetaStar
