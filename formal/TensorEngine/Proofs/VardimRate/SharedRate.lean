import TensorEngine.Proofs.VardimRate.Shared

open MeasureTheory Filter Finset
open scoped NNReal ENNReal Topology

noncomputable section

namespace TensorEngine.VardimReal

open Programs

variable {C : Type} [Fintype C] [Nonempty C] {T : ℕ}

namespace Forward

/-- P72 Lemma 2 maximally: one fixed PL test leaves its η-band after sample size N with probability O(N^-s). -/
theorem prefixAverage_sup_tail {k : ℕ} (hk : k ≤ T) {g : (Fin k → ℝ) → ℝ} {L : ℝ} {p : ℕ}
    (hg : Limits.PseudoLipschitz g L p) {η : ℝ} (hη : 0 < η) (s : ℕ) :
    ∃ K : ℝ≥0, ∀ N : ℕ, 1 ≤ N → sharedLaw T {E | ∃ N' ≥ N, η ≤ |prefixAverage k g E N' - ∫ ξ, g ξ ∂stdPi k|} ≤
      K * ((N : ℝ≥0∞)⁻¹) ^ s := by
  let r := s + 2
  let c := ((4 * (r : ℝ)) ^ (2 * r) * ∫ ξ, |g ξ| ^ (2 * r) ∂stdPi k) / η ^ (2 * r)
  have hL : MemLp g (2 * (r : ℝ≥0∞)) (stdPi k) := by
    simpa only [Nat.cast_mul, Nat.cast_ofNat] using memLp_nat_of_pl (by positivity : 0 < 2 * r) hg
  -- One sample size: transport to an iid sample and apply the even-moment tail at order s + 2.
  have hone (M : ℕ) (hM : 0 < M) : sharedLaw T {E | η ≤ |prefixAverage k g E M - ∫ ξ, g ξ ∂stdPi k|} ≤
      ENNReal.ofReal c * ((M : ℝ≥0∞)⁻¹) ^ r := by
    let B := {X : Fin M → Fin k → ℝ | η ≤ |(∑ i, g (X i)) / M - ∫ ξ, g ξ ∂stdPi k|}
    have hm : Measurable (fun X : Fin M → Fin k → ℝ => ∑ i, g (X i)) :=
      Finset.measurable_sum univ fun i _ => hg.continuous.measurable.comp (measurable_pi_apply i)
    have hB : MeasurableSet B := measurableSet_le measurable_const (((hm.div_const _).sub_const _).abs)
    have hΦ : MeasurePreserving (fun (E : ℕ → Fin T → ℝ) (i : Fin M) (t : Fin k) => eg (E i) t) (sharedLaw T)
        (Measure.pi fun _ : Fin M => stdPi k) :=
      (measurePreserving_pi (fun _ : Fin M => stdPi T) (fun _ => stdPi k)
        (fun _ => prefix_measurePreserving hk)).comp
          ⟨measurable_pi_iff.2 fun _ => measurable_pi_apply _, CLT.iid_prefix_law (stdPi T) M⟩
    change sharedLaw T ((fun (E : ℕ → Fin T → ℝ) (i : Fin M) (t : Fin k) => eg (E i) t) ⁻¹' B) ≤ _
    rw [hΦ.measure_preimage hB.nullMeasurableSet]
    refine (iid_average_tail_even (stdPi k) g (by positivity : 0 < r) hg.continuous.measurable hL hη hM).trans_eq ?_
    have hM' : 0 < (M : ℝ) := by exact_mod_cast hM
    rw [← div_div, ENNReal.ofReal_div_of_pos (pow_pos hM' r), ENNReal.ofReal_pow hM'.le, ENNReal.ofReal_natCast,
      div_eq_mul_inv, ENNReal.inv_pow]
  -- Sum the tails beyond N, paying N^-s once and a summable (j + 1)^-2 per sample size.
  obtain ⟨Z, hZ⟩ : ∃ Z : ℝ≥0, ∑' j : ℕ, (1 : ℝ≥0∞) / ((j : ℝ≥0∞) + 1) ^ 2 = (Z : ℝ≥0∞) :=
    ⟨_, (ENNReal.coe_toNNReal (Rate.tsum_inv_sq_ne_top ENNReal.one_ne_top)).symm⟩
  refine ⟨c.toNNReal * Z, fun N hN => ?_⟩
  calc
    _ ≤ sharedLaw T (⋃ j : ℕ, {E | η ≤ |prefixAverage k g E (N + j) - ∫ ξ, g ξ ∂stdPi k|}) := by
      refine measure_mono fun E ⟨N', hN', hE⟩ => Set.mem_iUnion.2 ⟨N' - N, ?_⟩
      change η ≤ |prefixAverage k g E (N + (N' - N)) - _|
      rwa [Nat.add_sub_cancel' hN']
    _ ≤ ∑' j : ℕ, ENNReal.ofReal c * (((N + j : ℕ) : ℝ≥0∞)⁻¹) ^ r :=
      (measure_iUnion_le _).trans (ENNReal.tsum_le_tsum fun j => hone _ (by omega))
    _ ≤ ∑' j : ℕ, ENNReal.ofReal c * ((N : ℝ≥0∞)⁻¹) ^ s * (1 / ((j : ℝ≥0∞) + 1) ^ 2) := by
      refine ENNReal.tsum_le_tsum fun j => ?_
      rw [mul_assoc]
      refine mul_le_mul_right ?_ _
      rw [pow_add, one_div, ENNReal.inv_pow (a := (j : ℝ≥0∞) + 1)]
      have hNj : (N : ℝ≥0∞) ≤ ((N + j : ℕ) : ℝ≥0∞) := by exact_mod_cast Nat.le_add_right N j
      have hj : (j : ℝ≥0∞) + 1 ≤ ((N + j : ℕ) : ℝ≥0∞) := by exact_mod_cast (show j + 1 ≤ N + j by omega)
      exact mul_le_mul' (pow_le_pow_left' (ENNReal.inv_le_inv.2 hNj) s)
        (pow_le_pow_left' (ENNReal.inv_le_inv.2 hj) 2)
    _ = _ := by
      rw [ENNReal.tsum_mul_left, hZ, ENNReal.coe_mul]
      unfold ENNReal.ofReal
      ring

/-- Events failing beyond minimum width N with probability O(N^-s) have complements forming a filter. -/
private lemma exists_shared_filter (s : ℕ) :
    ∃ l : Filter ((C → ℕ) × (ℕ → Fin T → ℝ)), ∀ P : (C → ℕ) × (ℕ → Fin T → ℝ) → Prop,
      (∀ᶠ z in l, P z) ↔ ∃ K : ℝ≥0, ∀ N : ℕ, 1 ≤ N →
        sharedLaw T {E | ∃ n : C → ℕ, N ≤ minDim n ∧ ¬ P (n, E)} ≤ K * ((N : ℝ≥0∞)⁻¹) ^ s := by
  let mass (U : Set ((C → ℕ) × (ℕ → Fin T → ℝ))) (N : ℕ) :=
    sharedLaw T {E | ∃ n : C → ℕ, N ≤ minDim n ∧ (n, E) ∈ U}
  refine ⟨Filter.comk (fun U => ∃ K : ℝ≥0, ∀ N : ℕ, 1 ≤ N → mass U N ≤ K * ((N : ℝ≥0∞)⁻¹) ^ s) ?_ ?_ ?_,
    fun _ => Iff.rfl⟩
  · exact ⟨0, fun N _ => by simp [mass]⟩
  · rintro V ⟨K, hK⟩ U hUV
    refine ⟨K, fun N hN => le_trans (measure_mono ?_) (hK N hN)⟩
    rintro E ⟨n, hn, hE⟩
    exact ⟨n, hn, hUV hE⟩
  · rintro U ⟨K, hK⟩ V ⟨K', hK'⟩
    refine ⟨K + K', fun N hN => ?_⟩
    -- The same width factor multiplies both constants in the union bound.
    have hle : mass (U ∪ V) N ≤ mass U N + mass V N := by
      refine le_trans (measure_mono ?_) (measure_union_le _ _)
      rintro E ⟨n, hn, hE | hE⟩
      exacts [Or.inl ⟨n, hn, hE⟩, Or.inr ⟨n, hn, hE⟩]
    exact hle.trans (by simpa only [ENNReal.coe_add, add_mul] using add_le_add (hK N hN) (hK' N hN))

end Forward

variable [DecidableEq C] (S : Spec C) {L Lψ : ℝ} {p pψ : ℕ}

/-- P72 Prop 20, rate form: some profile of minimum width ≥ N deviates by ε with probability ≤ K N^-s. -/
theorem vardim_shared_innovations_rate (P : PLProgram S T L p) (hf : S.Forward T) (c : C)
    (ψ : (Fin T → ℝ) → ℝ) (hψ : Limits.PseudoLipschitz ψ Lψ pψ) (ε : ℝ) (hε : 0 < ε) (s : ℕ) :
    ∃ K : ℝ≥0, ∀ N : ℕ, 1 ≤ N → Forward.sharedLaw T {E | ∃ n : C → ℕ, N ≤ minDim n ∧
      ε ≤ |empiricalAverage S n (Forward.sharedHistory S n E) c ψ - S.realLimit (fun _ => 1) c ψ|} ≤
        K * ((N : ℝ≥0∞)⁻¹) ^ s := by
  obtain ⟨l, hl⟩ := Forward.exists_shared_filter (C := C) (T := T) s
  have hmin (n : C → ℕ) (b : C) : minDim n ≤ n b := Finset.inf'_le n (mem_univ b)
  -- Each fixed average is controlled by its maximal tail, since every class width is at least minDim.
  have hfix : ∀ k ≤ T, ∀ (b : C) (g : (Fin k → ℝ) → ℝ) (L : ℝ) (p : ℕ), Limits.PseudoLipschitz g L p →
      Tendsto (fun z => Forward.rowAverage z.1 b g (Forward.restrictSeeds z.1 z.2)) l
        (𝓝 (∫ ξ, g ξ ∂stdPi k)) := by
    intro k hk b g L p hg
    refine Metric.tendsto_nhds.2 fun η hη => (hl _).2 ?_
    obtain ⟨K, hK⟩ := Forward.prefixAverage_sup_tail hk hg hη s
    refine ⟨K, fun N hN => le_trans (measure_mono ?_) (hK N hN)⟩
    rintro E ⟨n, hn, hE⟩
    rw [Real.dist_eq, not_lt] at hE
    exact ⟨n b, hn.trans (hmin n b), hE⟩
  have hpos : ∀ᶠ z in l, ∀ b, 0 < z.1 b := by
    refine (hl _).2 ⟨0, fun N hN => ?_⟩
    refine le_of_eq_of_le (measure_mono_null ?_ measure_empty) zero_le
    rintro E ⟨n, hn, hE⟩
    exact hE fun b => (hN.trans hn).trans (hmin n b)
  have hzero : ∀ k ≤ T, ∀ u < k, cholRec S.mat (Forward.refGram S T k) u u = 0 → ∀ᶠ z in l,
      cholRec S.mat (Forward.sampleGram S z.1 T k (Forward.restrictSeeds z.1 z.2)) u u = 0 := by
    intro k hk u hu h0
    refine (hl _).2 ⟨0, fun N hN => ?_⟩
    refine le_of_eq_of_le (measure_mono_null ?_ (ae_iff.1 (Forward.ae_shared_zero_pivot S P hf))) zero_le
    rintro E ⟨n, hn, hE⟩ hgood
    exact hE (hgood n (fun b => (hN.trans hn).trans (hmin n b)) k hk u hu h0)
  have hlim := Forward.empiricalAverage_tendsto_of S (l := l) (fun z => z.1)
    (fun z => Forward.restrictSeeds z.1 z.2) P hf hfix hpos hzero c hψ
  obtain ⟨K, hK⟩ := (hl _).1 (Metric.tendsto_nhds.1 hlim ε hε)
  refine ⟨K, fun N hN => le_trans (measure_mono ?_) (hK N hN)⟩
  rintro E ⟨n, hn, hE⟩
  refine ⟨n, hn, ?_⟩
  rw [Real.dist_eq, not_lt]
  exact hE

end TensorEngine.VardimReal
