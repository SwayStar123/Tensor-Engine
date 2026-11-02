import TensorEngine.Proofs.VardimReal.SwapMoment

open MeasureTheory ProbabilityTheory Finset
open scoped ENNReal

noncomputable section

namespace TensorEngine.VardimReal

variable {C : Type} [DecidableEq C] (S : Spec C) {N : C → ℕ}

omit [DecidableEq C] in
private theorem rowSize_sq (d : C) (hn : 0 < N d) (x : ℕ → ℝ) :
    ‖rowSize N d x‖ ^ (2 : ℝ) = ∑ j : Fin (N d), (1 / (N d : ℝ)) * ‖x j‖ ^ (2 : ℝ) := by
  have hn' : (0 : ℝ) < N d := by exact_mod_cast hn
  simp only [Real.rpow_two]
  have h0 : 0 ≤ rowSize N d x := div_nonneg (norm_nonneg _) (Real.sqrt_nonneg _)
  rw [Real.norm_of_nonneg h0, rowSize, rowNorm,
    div_pow, Real.sq_sqrt hn'.le, EuclideanSpace.real_norm_sq_eq, ← mul_sum, one_div, div_eq_inv_mul]
  simp [rowVec]

omit [DecidableEq C] in
private theorem rowSize_eq_sqrt (d : C) (hn : 0 < N d) (x : ℕ → ℝ) :
    rowSize N d x = Real.sqrt ((∑ j : Fin (N d), x j ^ 2) / N d) := by
  have hn' : (0 : ℝ) < N d := by exact_mod_cast hn
  rw [rowSize, rowNorm, rowVec, EuclideanSpace.norm_eq, Real.sqrt_div' _ hn'.le]
  simp

omit [DecidableEq C] in
/-- For `p ≥ 2` the normalised energy norm of an array inherits the coordinate `L^p` bounds (Jensen). -/
theorem eLpNorm_rowSize_le {Ω : Type*} [MeasurableSpace Ω] (μ : Measure Ω) (d : C) (hn : 0 < N d)
    {p : ℝ} (hp : 2 ≤ p) (Y : Ω → ℕ → ℝ) {I : ℝ}
    (hY : ∀ j : Fin (N d), AEStronglyMeasurable (fun ω => Y ω j) μ)
    (hI : ∀ j : Fin (N d), eLpNorm (fun ω => Y ω j) (ENNReal.ofReal p) μ ≤ ENNReal.ofReal I) :
    eLpNorm (fun ω => rowSize N d (Y ω)) (ENNReal.ofReal p) μ ≤ ENNReal.ofReal I := by
  have hn' : (0 : ℝ) < N d := by exact_mod_cast hn
  have hs : AEStronglyMeasurable (fun ω => rowSize N d (Y ω)) μ := by
    simp_rw [rowSize_eq_sqrt d hn]
    have hsum : AEStronglyMeasurable (fun ω => ∑ j : Fin (N d), Y ω j ^ 2) μ := by
      have := Finset.aestronglyMeasurable_sum univ fun (j : Fin (N d)) _ => (hY j).pow 2
      convert this using 1
      funext ω
      simp [Finset.sum_apply]
    have hdiv : AEStronglyMeasurable (fun ω => (∑ j : Fin (N d), Y ω j ^ 2) / N d) μ := by
      fun_prop
    exact Real.continuous_sqrt.comp_aestronglyMeasurable hdiv
  have hexp : ENNReal.ofReal (p / 2) * ENNReal.ofReal 2 = ENNReal.ofReal p := by
    rw [← ENNReal.ofReal_mul (by linarith)]
    congr 1
    ring
  have hq : 1 ≤ ENNReal.ofReal (p / 2) := ENNReal.one_le_ofReal.2 (by linarith)
  have hY2 : ∀ j : Fin (N d), eLpNorm (fun ω => ‖Y ω j‖ ^ (2 : ℝ)) (ENNReal.ofReal (p / 2)) μ ≤
      ENNReal.ofReal I ^ (2 : ℝ) := by
    intro j
    rw [eLpNorm_norm_rpow _ (hY j) two_pos, hexp]
    exact ENNReal.rpow_le_rpow (hI j) two_pos.le
  have hG : (fun ω => ‖rowSize N d (Y ω)‖ ^ (2 : ℝ)) =
      ∑ j : Fin (N d), (1 / (N d : ℝ)) • fun ω => ‖Y ω j‖ ^ (2 : ℝ) := by
    funext ω
    rw [rowSize_sq d hn, Finset.sum_apply]
    rfl
  have hmain : eLpNorm (fun ω => rowSize N d (Y ω)) (ENNReal.ofReal p) μ ^ (2 : ℝ) ≤
      ENNReal.ofReal I ^ (2 : ℝ) := by
    have h1 := eLpNorm_norm_rpow (p := ENNReal.ofReal (p / 2)) _ hs two_pos
    rw [hexp, hG] at h1
    rw [← h1]
    refine (eLpNorm_sum_le hq).trans ?_
    simp_rw [eLpNorm_const_smul]
    calc ∑ j : Fin (N d), ‖(1 / (N d : ℝ))‖ₑ *
          eLpNorm (fun ω => ‖Y ω j‖ ^ (2 : ℝ)) (ENNReal.ofReal (p / 2)) μ
        ≤ ∑ _j : Fin (N d), ‖(1 / (N d : ℝ))‖ₑ * ENNReal.ofReal I ^ (2 : ℝ) :=
          sum_le_sum fun j _ => mul_le_mul' le_rfl (hY2 j)
      _ = ENNReal.ofReal I ^ (2 : ℝ) := by
          rw [sum_const, card_univ, Fintype.card_fin, nsmul_eq_mul, ← mul_assoc,
            Real.enorm_eq_ofReal (by positivity), ← ENNReal.ofReal_natCast,
            ← ENNReal.ofReal_mul (by positivity)]
          simp [hn'.ne']
  simpa only [ENNReal.rpow_two] using (ENNReal.pow_le_pow_left_iff two_ne_zero).1
    (by simpa only [ENNReal.rpow_two] using hmain)

omit [DecidableEq C] in
/-- The event mean is measurable in `ξ` when the statistic is jointly measurable. -/
theorem measurable_eventMean {a : ℕ} (h : (WIdx S N → ℝ) → (Fin a → ℕ → ℝ) → ℕ → ℝ) (K : ℝ) (i : ℕ)
    (hM : Measurable fun p : (WIdx S N → ℝ) × (Fin a → ℕ → ℝ) => h p.1 p.2 i) :
    Measurable fun ξ => eventMean S N K (fun W => h W ξ i) := by
  have hs : StronglyMeasurable fun p : (Fin a → ℕ → ℝ) × (WIdx S N → ℝ) => h p.2 p.1 i :=
    (hM.comp measurable_swap).stronglyMeasurable
  exact (hs.integral_prod_right' (ν := (law S N).restrict (operatorEvent S N K))).measurable.div_const _

/-- Equation (3.14), the `L^p(ξ)` bound `‖μ_i(ξ)‖ ≤ (E + 2√2 H)(1 + Σ I_r)` for the mean on the operator
event, from per-coordinate moment bounds on the initial arrays (any joint law). -/
theorem eventMean_lp {a : ℕ} (cls : Fin a → C) (c : C)
    (h : (WIdx S N → ℝ) → (Fin a → ℕ → ℝ) → ℕ → ℝ) {K H E : ℝ} (hH : 0 ≤ H) (hE0 : 0 ≤ E)
    (hNc : 0 < N c) (hNr : ∀ r, 0 < N (cls r))
    (hE : Equivariant S cls c h) (hL : XiLipschitz S cls c K H h)
    (hM : ∀ i, Measurable fun p : (WIdx S N → ℝ) × (Fin a → ℕ → ℝ) => h p.1 p.2 i)
    (hB : ∀ ξ i, ∃ B, ∀ W ∈ operatorEvent S N K, |h W ξ i| ≤ B)
    (hP : 0 < law S N (operatorEvent S N K))
    (hB7 : ∀ W ∈ operatorEvent S N K, ∀ ξ,
      (∑ j : Fin (N c), |h W ξ j|) / N c ≤ E * (1 + ∑ r, rowSize N (cls r) (ξ r)))
    {Ω : Type*} [MeasurableSpace Ω] (μ : Measure Ω) [IsProbabilityMeasure μ]
    (X : Ω → Fin a → ℕ → ℝ) (hX : AEMeasurable X μ) {p : ℝ} (hp : 2 ≤ p) (I : Fin a → ℝ)
    (hI0 : ∀ r, 0 ≤ I r)
    (hI : ∀ r (j : Fin (N (cls r))),
      eLpNorm (fun ω => X ω r j) (ENNReal.ofReal p) μ ≤ ENNReal.ofReal (I r))
    (i : Fin (N c)) :
    eLpNorm (fun ω => eventMean S N K (fun W => h W (X ω) i)) (ENNReal.ofReal p) μ ≤
      ENNReal.ofReal ((E + 2 * Real.sqrt 2 * H) * (1 + ∑ r, I r)) := by
  have hX' : ∀ r j, AEStronglyMeasurable (fun ω => X ω r j) μ := fun r j =>
    (((measurable_pi_apply j).comp (measurable_pi_apply r) :
      Measurable fun x : Fin a → ℕ → ℝ => x r j).comp_aemeasurable hX).aestronglyMeasurable
  have hmeas : AEStronglyMeasurable (fun ω => eventMean S N K (fun W => h W (X ω) i)) μ :=
    (measurable_eventMean S h K i (hM i)).comp_aemeasurable hX |>.aestronglyMeasurable
  have hMs : ∀ ξ i, Measurable fun W => h W ξ i := fun ξ i => (hM i).comp measurable_prodMk_right
  let R := univ.filter (fun r => cls r = c)
  let s : Fin a → Ω → ℝ := fun r ω => rowSize N (cls r) (X ω r)
  let F : Ω → ℝ := fun ω => E + ∑ r, (E + Real.sqrt 2 * H) * s r ω +
    ∑ r ∈ R, Real.sqrt 2 * H * ‖X ω r i‖
  have hc : 0 ≤ Real.sqrt 2 * H := mul_nonneg (Real.sqrt_nonneg _) hH
  have hq : 1 ≤ ENNReal.ofReal p := ENNReal.one_le_ofReal.2 (by linarith)
  have hs0 : ∀ r ω, 0 ≤ s r ω := fun r ω => div_nonneg (norm_nonneg _) (Real.sqrt_nonneg _)
  -- pointwise domination by a sum of `L^p` pieces
  have hpt : ∀ ω, ‖eventMean S N K (fun W => h W (X ω) i)‖ ≤ F ω := by
    intro ω
    rw [Real.norm_eq_abs]
    refine (eventMean_abs_le S cls c h hH hNc hE hL hMs hB hP hB7 (X ω) i).trans ?_
    have hR : ∑ r ∈ R, s r ω ≤ ∑ r, s r ω :=
      sum_le_sum_of_subset_of_nonneg (subset_univ _) fun r _ _ => hs0 r ω
    simp only [F, Real.norm_eq_abs]
    rw [sum_add_distrib]
    simp only [R, s, ← mul_sum] at hR ⊢
    nlinarith [mul_le_mul_of_nonneg_left hR hc]
  have hsL : ∀ r, eLpNorm (s r) (ENNReal.ofReal p) μ ≤ ENNReal.ofReal (I r) := fun r =>
    eLpNorm_rowSize_le μ (cls r) (hNr r) hp (X · r) (fun j => hX' r j) (hI r)
  have hXL : ∀ r ∈ R, eLpNorm (fun ω => ‖X ω r i‖) (ENNReal.ofReal p) μ ≤ ENNReal.ofReal (I r) := by
    intro r hr
    have hcr : cls r = c := (mem_filter.1 hr).2
    have hi : (i : ℕ) < N (cls r) := hcr ▸ i.isLt
    rw [eLpNorm_norm _ (hX' r i)]
    exact hI r ⟨i, hi⟩
  have hF0 : ∀ ω, 0 ≤ F ω := fun ω =>
    add_nonneg (add_nonneg hE0 (sum_nonneg fun r _ => mul_nonneg (add_nonneg hE0 hc) (hs0 r ω)))
      (sum_nonneg fun r _ => mul_nonneg hc (norm_nonneg _))
  have hF : F = (fun _ => E) + ∑ r, ((E + Real.sqrt 2 * H) • s r) +
      ∑ r ∈ R, ((Real.sqrt 2 * H) • fun ω => ‖X ω r i‖) := by
    funext ω
    simp [F, Finset.sum_apply]
  have h1 : eLpNorm F (ENNReal.ofReal p) μ ≤ ENNReal.ofReal E +
      ∑ r, ENNReal.ofReal ((E + Real.sqrt 2 * H) * I r) +
        ∑ r ∈ R, ENNReal.ofReal (Real.sqrt 2 * H * I r) := by
    rw [hF]
    refine (eLpNorm_add_le hq).trans (add_le_add ((eLpNorm_add_le hq).trans (add_le_add ?_ ?_)) ?_)
    · rw [eLpNorm_const _ (ENNReal.ofReal_pos.2 (by linarith)).ne' (IsProbabilityMeasure.ne_zero μ)]
      simp [Real.enorm_eq_ofReal hE0]
    · refine (eLpNorm_sum_le hq).trans (sum_le_sum fun r _ => ?_)
      rw [eLpNorm_const_smul, Real.enorm_eq_ofReal (by positivity), ENNReal.ofReal_mul (by positivity)]
      gcongr
      exact hsL r
    · refine (eLpNorm_sum_le hq).trans (sum_le_sum fun r hr => ?_)
      rw [eLpNorm_const_smul, Real.enorm_eq_ofReal hc, ENNReal.ofReal_mul hc]
      gcongr
      exact hXL r hr
  have h2 : eLpNorm (fun ω => eventMean S N K (fun W => h W (X ω) i)) (ENNReal.ofReal p) μ ≤
      eLpNorm F (ENNReal.ofReal p) μ := by
    refine eLpNorm_mono hmeas fun ω => (hpt ω).trans ?_
    rw [Real.norm_of_nonneg (hF0 ω)]
  refine (h2.trans h1).trans ?_
  have hs1 : ∀ r, 0 ≤ (E + Real.sqrt 2 * H) * I r := fun r => mul_nonneg (add_nonneg hE0 hc) (hI0 r)
  have hs2 : ∀ r, 0 ≤ Real.sqrt 2 * H * I r := fun r => mul_nonneg hc (hI0 r)
  rw [← ENNReal.ofReal_sum_of_nonneg fun r _ => hs1 r, ← ENNReal.ofReal_sum_of_nonneg fun r _ => hs2 r,
    ← ENNReal.ofReal_add hE0 (sum_nonneg fun r _ => hs1 r),
    ← ENNReal.ofReal_add (add_nonneg hE0 (sum_nonneg fun r _ => hs1 r)) (sum_nonneg fun r _ => hs2 r)]
  apply ENNReal.ofReal_le_ofReal
  have hRI : ∑ r ∈ R, I r ≤ ∑ r, I r :=
    sum_le_sum_of_subset_of_nonneg (subset_univ _) fun r _ _ => hI0 r
  have hsI : 0 ≤ ∑ r, I r := sum_nonneg fun r _ => hI0 r
  rw [← mul_sum, ← mul_sum]
  nlinarith [mul_le_mul_of_nonneg_left hRI hc]

#print axioms measurable_eventMean
#print axioms eLpNorm_rowSize_le
#print axioms eventMean_lp

end TensorEngine.VardimReal
