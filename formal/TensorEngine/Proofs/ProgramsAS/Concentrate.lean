/- From convergence in probability to complete convergence on the matrix law (P68 (19)–(24), (4)–(5)): a statistic
   that stays within ε of its limit on the Euclidean r-neighbourhood of a set of probability at least ½ deviates by ε
   with probability at most `(k + √2)^(2k) / r^(2k)` (`DistMoment`); at radius n^δ around typical sets whose
   complements have probability → 0 this is O(n⁻²), hence a.s. under every coupling of the widths. -/
import TensorEngine.Proofs.ProgramsAS.Cor
import TensorEngine.Proofs.ProgramsAS.DistMoment

open MeasureTheory ProbabilityTheory Filter Topology Metric
open scoped ENNReal

noncomputable section

namespace TensorEngine.ProgramsAS

open Programs (Idx matsLaw)
open Rate

/-- **Deviation bound from a typical set** (P68 (24) + (27)): if `|T V - t| < ε` whenever `V` is within Euclidean
distance `r` of `A` and `P(A) ≥ ½`, then `P(|T - t| ≥ ε) ≤ (k + √2)^(2k) / r^(2k)`. -/
theorem deviation_le_of_typical {M n : ℕ} (k : ℕ) {T : (Idx M n → ℝ) → ℝ} {A : Set (Idx M n → ℝ)}
    {t ε r : ℝ} (hr : 0 < r) (hA : 1 / 2 ≤ (matsLaw M n).real A)
    (hT : ∀ W ∈ A, ∀ V, √(∑ i, (V i - W i) ^ 2) < r → |T V - t| < ε) :
    (matsLaw M n).real {V | ε ≤ |T V - t|} ≤ (k + √2) ^ (2 * k) / r ^ (2 * k) := by
  set e : (Idx M n → ℝ) → EuclideanSpace ℝ (Idx M n) := WithLp.toLp 2
  have he : Measurable e := (PiLp.continuous_toLp 2 _).measurable
  have hmap : (matsLaw M n).map e = stdGaussian _ := map_pi_eq_stdGaussian
  set A' : Set (EuclideanSpace ℝ (Idx M n)) := WithLp.ofLp ⁻¹' A
  have hA' : 1 / 2 ≤ (stdGaussian _).real A' := by
    refine hA.trans (ENNReal.toReal_mono (measure_ne_top _ _) ?_)
    rw [← hmap]
    exact Measure.le_map_apply he.aemeasurable A'
  set S := {y : EuclideanSpace ℝ (Idx M n) | r ≤ infDist y A'}
  have hS : MeasurableSet S := measurableSet_le measurable_const (continuous_infDist_pt A').measurable
  have hne : A'.Nonempty := Set.nonempty_iff_ne_empty.2 fun h0 => by
    rw [h0, measureReal_empty] at hA'
    norm_num at hA'
  have hsub : {V | ε ≤ |T V - t|} ⊆ e ⁻¹' S := fun V hV => by
    by_contra hlt
    obtain ⟨y, hy, hdist⟩ := (infDist_lt_iff hne).1 (not_le.1 hlt)
    refine (not_lt.2 hV) (hT _ hy V ?_)
    simpa [EuclideanSpace.dist_eq, Real.dist_eq, sq_abs, e] using hdist
  refine (measureReal_mono hsub).trans ?_
  rw [measureReal_def, ← Measure.map_apply he hS, hmap, ← measureReal_def]
  exact measureReal_le_infDist_le hA' k hr

/-- `C / (n^δ)^(2k) ≤ C / n²` for `n ≥ 1` once `δ k ≥ 1`. -/
private lemma div_rpow_pow_le {C δ : ℝ} (hC : 0 ≤ C) {k n : ℕ} (hk : 1 ≤ δ * k) (hn : 1 ≤ n) :
    C / ((n : ℝ) ^ δ) ^ (2 * k) ≤ C / (n : ℝ) ^ 2 := by
  have hn' : (1 : ℝ) ≤ n := by exact_mod_cast hn
  refine div_le_div_of_nonneg_left hC (by positivity) ?_
  rw [← Real.rpow_mul_natCast (by positivity), ← Real.rpow_natCast (n : ℝ) 2]
  exact Real.rpow_le_rpow_of_exponent_le hn' (by push_cast; linarith)

/-- **Complete convergence from typical sets** (P68 (4)–(5)): if for every ε the statistic stays within ε of `t` on
the Euclidean `n^δ`-neighbourhood of the complement of bad sets `B n` with `P(B n) → 0`, its ε-bad events are
O(n⁻²). -/
theorem cvI_invSq_of_typical {M : ℕ} {T : ∀ n, (Idx M n → ℝ) → ℝ} {t δ : ℝ} (hδ : 0 < δ)
    (h : ∀ ε > 0, ∃ B : ∀ n, Set (Idx M n → ℝ), ProbRate (fun n => matsLaw M n (B n)) ∧
      ∀ᶠ n in atTop, ∀ W ∉ B n, ∀ V, √(∑ i, (V i - W i) ^ 2) < (n : ℝ) ^ δ → |T n V - t| < ε) :
    CvI InvSqRate (fun n => matsLaw M n) T t := by
  intro ε hε
  obtain ⟨B, hB, hT⟩ := h ε hε
  have hhalf : ∀ᶠ n in atTop, matsLaw M n (B n) < 2⁻¹ :=
    hB.eventually (gt_mem_nhds (ENNReal.inv_pos.2 ENNReal.ofNat_ne_top))
  obtain ⟨N, hN⟩ := eventually_atTop.1 (hT.and hhalf)
  set k := ⌈δ⁻¹⌉₊
  have hk : 1 ≤ δ * k := by
    rw [← mul_inv_cancel₀ hδ.ne']
    exact mul_le_mul_of_nonneg_left (Nat.le_ceil _) hδ.le
  set C := (k + √2) ^ (2 * k)
  refine ⟨ENNReal.ofReal (C + N ^ 2), ENNReal.ofReal_ne_top, fun n hn => ?_⟩
  show matsLaw M n {V | ε ≤ |T n V - t|} ≤ _
  rw [← ofReal_div_sq _ (by omega), ← ofReal_measureReal]
  refine ENNReal.ofReal_le_ofReal ?_
  have hn' : (0 : ℝ) < n := by exact_mod_cast hn
  rcases le_or_gt N n with hNn | hNn
  · obtain ⟨hTn, hBn⟩ := hN n hNn
    have hA : 1 / 2 ≤ (matsLaw M n).real (B n)ᶜ := by
      have h1 := measureReal_union_le (μ := matsLaw M n) (B n) (B n)ᶜ
      rw [Set.union_compl_self, probReal_univ] at h1
      have h2 : (matsLaw M n).real (B n) ≤ 1 / 2 := by
        refine (ENNReal.toReal_mono (by simp) hBn.le).trans_eq ?_
        norm_num
      linarith
    refine (deviation_le_of_typical k (by positivity) hA hTn).trans
      ((div_rpow_pow_le (by positivity) hk hn).trans ?_)
    gcongr
    linarith [sq_nonneg (N : ℝ)]
  · refine measureReal_le_one.trans ?_
    rw [le_div_iff₀ (by positivity), one_mul]
    have : (n : ℝ) ≤ N := by exact_mod_cast hNn.le
    nlinarith [show 0 ≤ C by positivity]

/-- The same almost surely, under every coupling of the widths. -/
theorem ae_tendsto_of_typical {M : ℕ} {T : ∀ n, (Idx M n → ℝ) → ℝ} {t δ : ℝ} (hδ : 0 < δ)
    (h : ∀ ε > 0, ∃ B : ∀ n, Set (Idx M n → ℝ), ProbRate (fun n => matsLaw M n (B n)) ∧
      ∀ᶠ n in atTop, ∀ W ∉ B n, ∀ V, √(∑ i, (V i - W i) ^ 2) < (n : ℝ) ^ δ → |T n V - t| < ε)
    {Ω' : Type*} [MeasurableSpace Ω'] (P : Measure Ω') (W : ∀ n, Ω' → Idx M n → ℝ)
    (hW : ∀ n, Measurable (W n)) (hlaw : ∀ n, P.map (W n) = matsLaw M n) : ∀ᵐ ω ∂P, Tendsto (fun n => T n (W n ω)) atTop (𝓝 t) :=
  ae_tendsto_of_invSq (cvI_invSq_of_typical hδ h) P W hW hlaw

end TensorEngine.ProgramsAS
