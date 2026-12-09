import TensorEngine.Proofs.VardimRate.Shared

open MeasureTheory Filter Finset
open scoped NNReal ENNReal Topology

noncomputable section

namespace TensorEngine.VardimReal

open Programs Programs.Measurable

variable {C : Type} [Fintype C] [Nonempty C] {T : ℕ}

namespace Forward

/-- Maximal tail: one fixed measurable test with moments of order 2(s + 2) leaves its η-band after sample size N with
probability O(N^-s). -/
theorem prefixAverage_sup_tail {k : ℕ} (hk : k ≤ T) {g : (Fin k → ℝ) → ℝ} (hm : Measurable g) {s : ℕ}
    (hg : MemLp g ((2 * (s + 2) : ℕ) : ℝ≥0∞) (stdPi k)) {η : ℝ} (hη : 0 < η) :
    ∃ K : ℝ≥0, ∀ N : ℕ, 1 ≤ N → sharedLaw T {E | ∃ N' ≥ N, η ≤ |prefixAverage k g E N' - ∫ ξ, g ξ ∂stdPi k|} ≤
      K * ((N : ℝ≥0∞)⁻¹) ^ s := by
  let r := s + 2
  let c := ((4 * (r : ℝ)) ^ (2 * r) * ∫ ξ, |g ξ| ^ (2 * r) ∂stdPi k) / η ^ (2 * r)
  have hL : MemLp g (2 * (r : ℝ≥0∞)) (stdPi k) := by
    simpa only [Nat.cast_mul, Nat.cast_ofNat] using hg
  -- One sample size: transport to an iid sample and apply the even-moment tail at order s + 2.
  have hone (M : ℕ) (hM : 0 < M) : sharedLaw T {E | η ≤ |prefixAverage k g E M - ∫ ξ, g ξ ∂stdPi k|} ≤
      ENNReal.ofReal c * ((M : ℝ≥0∞)⁻¹) ^ r := by
    let B := {X : Fin M → Fin k → ℝ | η ≤ |(∑ i, g (X i)) / M - ∫ ξ, g ξ ∂stdPi k|}
    have hsum : Measurable (fun X : Fin M → Fin k → ℝ => ∑ i, g (X i)) :=
      Finset.measurable_sum univ fun i _ => hm.comp (measurable_pi_apply i)
    have hB : MeasurableSet B := measurableSet_le measurable_const (((hsum.div_const _).sub_const _).abs)
    have hΦ : MeasurePreserving (fun (E : ℕ → Fin T → ℝ) (i : Fin M) (t : Fin k) => eg (E i) t) (sharedLaw T)
        (Measure.pi fun _ : Fin M => stdPi k) :=
      (measurePreserving_pi (fun _ : Fin M => stdPi T) (fun _ => stdPi k)
        (fun _ => prefix_measurePreserving hk)).comp
          ⟨measurable_pi_iff.2 fun _ => measurable_pi_apply _, CLT.iid_prefix_law (stdPi T) M⟩
    change sharedLaw T ((fun (E : ℕ → Fin T → ℝ) (i : Fin M) (t : Fin k) => eg (E i) t) ⁻¹' B) ≤ _
    rw [hΦ.measure_preimage hB.nullMeasurableSet]
    refine (iid_average_tail_even (stdPi k) g (by positivity : 0 < r) hm hL hη hM).trans_eq ?_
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
  refine exists_bound_filter (fun N : ℕ => 1 ≤ N) (fun N => ((N : ℝ≥0∞)⁻¹) ^ s)
    (fun N U => sharedLaw T {E | ∃ n : C → ℕ, N ≤ minDim n ∧ (n, E) ∈ U}) (fun _ => by simp)
    (fun _ _ _ h => measure_mono fun E hE => ?_) (fun _ U V => le_trans (measure_mono fun E hE => ?_)
      (measure_union_le _ _))
  · obtain ⟨n, hn, hE⟩ := hE
    exact ⟨n, hn, h hE⟩
  · obtain ⟨n, hn, hE | hE⟩ := hE
    exacts [Or.inl ⟨n, hn, hE⟩, Or.inr ⟨n, hn, hE⟩]

end Forward

variable [DecidableEq C] (S : Spec C)

/-- Rate form of `vardim_shared_innovations_as` under P72's shared-innovation coupling (Prop 20), with its hypotheses
and no pivot condition: for a Borel controlled test continuous at a.e. point of the class limit row, some profile of
minimum width ≥ N deviates by ≥ ε with outer probability ≤ K N^-s. -/
theorem vardim_shared_innovations_rate (P : Forward.MeasProgram S T) (hf : S.Forward T)
    (hφ : ∀ k < T, Controlled fun u : Fin k → ℝ => S.σ k * S.φ k 0 u)
    (hφc : ∀ k < T, ∀ᵐ ξ ∂stdPi k, ContinuousAt (fun u => S.rowInput u k) (mv (Forward.refFactor S T k) ξ)) (c : C)
    (ψ : (Fin T → ℝ) → ℝ) (hψm : Measurable ψ) (hψ : Controlled ψ)
    (hψc : ∀ᵐ ξ ∂stdPi T, ContinuousAt ψ fun t : Fin T =>
      if S.outputClass t = c then mv (Forward.refFactor S T T) ξ t else 0)
    (ε : ℝ) (hε : 0 < ε) (s : ℕ) :
    ∃ K : ℝ≥0, ∀ N : ℕ, 1 ≤ N → Forward.sharedLaw T {E | ∃ n : C → ℕ, N ≤ minDim n ∧
      ε ≤ |empiricalAverage S n (Forward.sharedHistory S n E) c ψ - S.realLimit (fun _ => 1) c ψ|} ≤
        K * ((N : ℝ≥0∞)⁻¹) ^ s := by
  obtain ⟨l, hl⟩ := Forward.exists_shared_filter (C := C) (T := T) s
  have hmin (n : C → ℕ) (b : C) : minDim n ≤ n b := Finset.inf'_le n (mem_univ b)
  -- Each fixed average of a Borel controlled test is controlled by its maximal tail, as every width is ≥ minDim.
  have hfix : ∀ k ≤ T, ∀ (b : C) (g : (Fin k → ℝ) → ℝ), Measurable g → Controlled g →
      Tendsto (fun z : (C → ℕ) × (ℕ → Fin T → ℝ) => prefixAverage k g z.2 (z.1 b)) l (𝓝 (∫ ξ, g ξ ∂stdPi k)) := by
    intro k hk b g hm hg
    refine Metric.tendsto_nhds.2 fun η hη => (hl _).2 ?_
    obtain ⟨K, hK⟩ := Forward.prefixAverage_sup_tail hk hm (s := s) (hg.memLp_nat hm _) hη
    refine ⟨K, fun N hN => le_trans (measure_mono ?_) (hK N hN)⟩
    rintro E ⟨n, hn, hE⟩
    rw [Real.dist_eq, not_lt] at hE
    exact ⟨n b, hn.trans (hmin n b), hE⟩
  -- So the cell frequencies and envelope means, hence every class prefix, are typical along the filter.
  have htyp (k : ℕ) (hk : k ≤ T) (b : C) : Forward.TypicalAlong k l (fun z => z.2) fun z => z.1 b :=
    ⟨fun q w => hfix k hk b _ (measurable_one.indicator (Forward.measurableSet_cell q w))
      ((controlled_const 1).of_abs_le fun u => by
        rw [abs_of_nonneg (Set.indicator_nonneg (fun _ _ => zero_le_one) u)]
        exact Set.indicator_le_self' (fun _ _ => zero_le_one) u),
     fun m j => hfix k hk b _ (Forward.continuous_expEnv m j).measurable
      (controlled_exp _ (zero_lt_one.trans_le (Forward.one_le_envExp j)) (Forward.envExp_lt_two j))⟩
  have hpos : ∀ᶠ z in l, ∀ b, 0 < z.1 b := by
    refine (hl _).2 ⟨0, fun N hN => ?_⟩
    refine le_of_eq_of_le (measure_mono_null ?_ measure_empty) zero_le
    rintro E ⟨n, hn, hE⟩
    exact hE fun b => (hN.trans hn).trans (hmin n b)
  have hlim := Forward.empiricalAverage_tendsto_typical S P hf hφ hφc (fun z => z.1) (fun z => z.2) htyp hpos c hψm hψ
    hψc
  obtain ⟨K, hK⟩ := (hl _).1 (Metric.tendsto_nhds.1 hlim ε hε)
  refine ⟨K, fun N hN => le_trans (measure_mono ?_) (hK N hN)⟩
  rintro E ⟨n, hn, hE⟩
  refine ⟨n, hn, ?_⟩
  rw [Real.dist_eq, not_lt]
  exact hE

end TensorEngine.VardimReal
