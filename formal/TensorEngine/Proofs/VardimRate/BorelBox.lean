/- The VarDim Borel theorem with transposes, uniform on balanced boxes (gaps G5a, G9).

   Two local theorems (`vardim_borel_local_rate`) whose neighbourhoods meet have order-one tails below 1/2 at large
   minimum width, so one draw tracks both centres and they are within 2ε (`abs_sub_lt_of_tails`). Profiles ⌈j r⌉ reach
   every minimum-normalised r (`exists_profile_near`), so the centre is uniformly close on a neighbourhood
   (`realLimit_near`): this gives continuity of ρ ↦ realLimit ρ (`continuousOn_realLimit`) and lets the centre move
   with the profile (`moving_local_rate`). Finitely many such neighbourhoods cover the compact set of normalised ratios
   of `Balanced` profiles (`vardim_borel_balanced_rate`). Corollaries: a.s. tracking on summable box schedules, and
   along n_c / w → ρ_c convergence in probability and, if Σ w⁻ˢ < ∞, almost surely (`vardim_borel_ratio_tendsto`). -/
import TensorEngine.Proofs.VardimRate.BalancedTracking
import TensorEngine.Proofs.VardimRate.BorelLocal

open MeasureTheory Filter Finset
open scoped ENNReal Topology

noncomputable section

namespace TensorEngine.VardimReal.Forward

open Programs Programs.Measurable VardimRate

variable {C : Type} [Fintype C] [DecidableEq C] [Nonempty C]

omit [DecidableEq C] in
/-- Ratios with every coordinate ≥ 1 and one equal to 1 are their own minimum normalisation. -/
lemma normalise_eq {r : C → ℝ} (h1 : ∀ c, 1 ≤ r c) (h2 : ∃ c, r c = 1) : normalise r = r := by
  obtain ⟨c, hc⟩ := h2
  have h : univ.inf' univ_nonempty r = 1 := le_antisymm (hc ▸ inf'_le _ (mem_univ c)) (le_inf' _ _ fun b _ => h1 b)
  funext b
  show r b / univ.inf' univ_nonempty r = r b
  rw [h, div_one]

omit [DecidableEq C] in
/-- ρ / min ρ has every coordinate ≥ 1 and one equal to 1. -/
lemma normalise_normal {ρ : C → ℝ} (hρ : ∀ c, 0 < ρ c) : (∀ c, 1 ≤ normalise ρ c) ∧ ∃ c, normalise ρ c = 1 := by
  obtain ⟨c, -, hc⟩ := exists_mem_eq_inf' univ_nonempty ρ
  refine ⟨fun b => (one_le_div (inf'_pos hρ)).2 (inf'_le _ (mem_univ b)), c, ?_⟩
  show ρ c / univ.inf' univ_nonempty ρ = 1
  rw [hc, div_self (hρ c).ne']

omit [DecidableEq C] in
lemma minimumRatios_eq (n : C → ℕ) : minimumRatios n = normalise fun c => (n c : ℝ) := by
  funext c
  show (n c : ℝ) / (minDim n : ℕ) = (n c : ℝ) / univ.inf' univ_nonempty fun c => (n c : ℝ)
  rw [minDim, apply_inf'_eq_inf'_comp univ_nonempty (Nat.cast : ℕ → ℝ) fun x y => Nat.cast_min x y]
  rfl

omit [DecidableEq C] in
lemma minimumRatios_normal {n : C → ℕ} (hn : ∀ c, 0 < n c) :
    (∀ c, 1 ≤ minimumRatios n c) ∧ ∃ c, minimumRatios n c = 1 := by
  rw [minimumRatios_eq]
  exact normalise_normal fun c => Nat.cast_pos.2 (hn c)

omit [DecidableEq C] in
lemma normalise_div {v : C → ℝ} {κ : ℝ} (hκ : 0 < κ) : normalise (fun b => v b / κ) = normalise v := by
  have h : univ.inf' univ_nonempty (fun b => v b / κ) = univ.inf' univ_nonempty v / κ :=
    (apply_inf'_eq_inf'_comp univ_nonempty (· / κ) fun x y => (min_div_div_right hκ.le x y).symm).symm
  funext b
  show v b / κ / univ.inf' univ_nonempty (fun b => v b / κ) = v b / univ.inf' univ_nonempty v
  rw [h, div_div_div_cancel_right₀ hκ.ne']

omit [DecidableEq C] in
lemma continuousAt_normalise {ρ : C → ℝ} (hρ : ∀ b, 0 < ρ b) : ContinuousAt normalise ρ :=
  continuousAt_pi.2 fun b => (continuous_apply b).continuousAt.div
    (ContinuousAt.finset_inf'_apply univ_nonempty fun c _ => (continuous_apply c).continuousAt) (inf'_pos hρ).ne'

omit [DecidableEq C] in
/-- The profiles ⌈j r⌉ have minimum j and ratios → r: they reach every neighbourhood of a normalised r at every
    minimum width. -/
lemma exists_profile_near {r : C → ℝ} (h1 : ∀ c, 1 ≤ r c) (h2 : ∃ c, r c = 1) {V : Set (C → ℝ)} (hV : V ∈ 𝓝 r)
    (M : ℕ) : ∃ n : C → ℕ, (∀ c, 0 < n c) ∧ minimumRatios n ∈ V ∧ M ≤ minDim n := by
  obtain ⟨c₀, hc₀⟩ := h2
  let n (j : ℕ) (c : C) : ℕ := ⌈r c * j⌉₊
  have hle (j : ℕ) (c : C) : j ≤ n j c := by
    have : (j : ℝ) ≤ r c * j := le_mul_of_one_le_left (Nat.cast_nonneg j) (h1 c)
    exact_mod_cast this.trans (Nat.le_ceil _)
  have hmin (j : ℕ) : minDim (n j) = j :=
    le_antisymm ((minDim_le (n j) c₀).trans_eq (by simp [n, hc₀])) ((le_inf'_iff _ _).2 fun c _ => hle j c)
  have hr : Tendsto (fun j : ℕ => minimumRatios (n j)) atTop (𝓝 r) := tendsto_pi_nhds.2 fun c =>
    ((tendsto_nat_ceil_mul_div_atTop (zero_le_one.trans (h1 c))).comp tendsto_natCast_atTop_atTop).congr fun j => by
      rw [Function.comp_apply, minimumRatios, hmin]
  obtain ⟨j, hjV, hj⟩ := ((hr.eventually hV).and (eventually_ge_atTop (max M 1))).exists
  have hj1 : 1 ≤ j := (le_max_right M 1).trans hj
  exact ⟨n j, fun c => hj1.trans (hle j c), hjV, (hmin j).symm ▸ (le_max_left M 1).trans hj⟩

variable (S : Spec C) {T : ℕ}

/-- Two order-one tails, on ratio sets U and U', at profiles of every minimum width with ratios in both: one draw
    tracks both centres, so they are within 2ε. -/
lemma abs_sub_lt_of_tails (c : C) (ψ : (Fin T → ℝ) → ℝ) {a b ε K K' : ℝ} (hK : 0 ≤ K) (hK' : 0 ≤ K')
    {U U' : Set (C → ℝ)}
    (hU : ∀ n : C → ℕ, (∀ c, 0 < n c) → minimumRatios n ∈ U → law S n {W | ε ≤ |executedAverage S n c ψ W - a|} ≤
      ENNReal.ofReal (K * (minDim n : ℝ) ^ (-((1 : ℕ) : ℤ))))
    (hU' : ∀ n : C → ℕ, (∀ c, 0 < n c) → minimumRatios n ∈ U' → law S n {W | ε ≤ |executedAverage S n c ψ W - b|} ≤
      ENNReal.ofReal (K' * (minDim n : ℝ) ^ (-((1 : ℕ) : ℤ))))
    (hn : ∀ M : ℕ, ∃ n : C → ℕ, (∀ c, 0 < n c) ∧ minimumRatios n ∈ U ∩ U' ∧ M ≤ minDim n) : |a - b| < 2 * ε := by
  obtain ⟨n, hpos, ⟨hnU, hnU'⟩, hM⟩ := hn (⌈K + K'⌉₊ + 1)
  have hm : K + K' < minDim n := by
    have h1 := Nat.le_ceil (K + K')
    have h2 : ((⌈K + K'⌉₊ + 1 : ℕ) : ℝ) ≤ minDim n := by exact_mod_cast hM
    push_cast at h2
    linarith
  have hm0 : (0 : ℝ) < minDim n := (add_nonneg hK hK').trans_lt hm
  have hlt : K * (minDim n : ℝ) ^ (-((1 : ℕ) : ℤ)) + K' * (minDim n : ℝ) ^ (-((1 : ℕ) : ℤ)) < 1 := by
    rw [Nat.cast_one, zpow_neg, zpow_one, ← add_mul, ← div_eq_mul_inv, div_lt_one hm0]
    exact hm
  by_contra hab
  have hsub : (Set.univ : Set (WIdx S n → ℝ)) ⊆
      {W | ε ≤ |executedAverage S n c ψ W - a|} ∪ {W | ε ≤ |executedAverage S n c ψ W - b|} := fun W _ => by
    by_contra h
    simp only [Set.mem_union, Set.mem_ofPred_eq, not_or, not_le] at h
    exact hab (by linarith [abs_sub_le a (executedAverage S n c ψ W) b, abs_sub_comm a (executedAverage S n c ψ W)])
  have h1 := ((measure_mono hsub).trans (measure_union_le _ _)).trans (add_le_add (hU n hpos hnU) (hU' n hpos hnU'))
  rw [measure_univ, ← ENNReal.ofReal_add (mul_nonneg hK (zpow_nonneg hm0.le _))
    (mul_nonneg hK' (zpow_nonneg hm0.le _))] at h1
  exact absurd (h1.trans_lt (ENNReal.ofReal_lt_one.2 hlt)) (lt_irrefl 1)

variable (P : MeasProgram S T) (hφ : ∀ k < T, PolyBounded fun u : Fin k → ℝ => S.σ k * S.φ k 0 u) (c : C)
  {ψ : (Fin T → ℝ) → ℝ} (hψm : Measurable ψ) (hψ : PolyBounded ψ)
include P hφ hψm hψ

/-- The centre is within ε of realLimit ρ for all ratios whose normalisation lies in an open neighbourhood of ρ/min ρ. -/
lemma realLimit_near {ρ : C → ℝ} (hρ : ∀ b, 0 < ρ b) {ε : ℝ} (hε : 0 < ε) :
    ∃ V : Set (C → ℝ), IsOpen V ∧ normalise ρ ∈ V ∧ ∀ r : C → ℝ, (∀ b, 0 < r b) → normalise r ∈ V →
      |S.realLimit r c ψ - S.realLimit ρ c ψ| < ε := by
  obtain ⟨U, hU, K, hK, h⟩ := vardim_borel_local_rate S hρ P hφ c hψm hψ (half_pos hε) 1
  refine ⟨interior U, isOpen_interior, mem_interior_iff_mem_nhds.2 hU, fun r hr hrU => ?_⟩
  obtain ⟨Ur, hUr, Kr, hKr, hr'⟩ := vardim_borel_local_rate S hr P hφ c hψm hψ (half_pos hε) 1
  obtain ⟨h1, h2⟩ := normalise_normal hr
  have := abs_sub_lt_of_tails S c ψ hKr hK hr' h fun M =>
    exists_profile_near h1 h2 (inter_mem hUr (mem_interior_iff_mem_nhds.1 hrU)) M
  linarith

/-- **The moving-centre local theorem**: on an open neighbourhood of ρ / min ρ, the tail around the profile's own
    centre realLimit (n / min n) is O((min n)⁻ˢ) with one constant. -/
lemma moving_local_rate {ρ : C → ℝ} (hρ : ∀ b, 0 < ρ b) {ε : ℝ} (hε : 0 < ε) (s : ℕ) :
    ∃ O : Set (C → ℝ), IsOpen O ∧ normalise ρ ∈ O ∧ ∃ K : ℝ, 0 ≤ K ∧ ∀ n : C → ℕ, (∀ b, 0 < n b) →
      minimumRatios n ∈ O → law S n {W | ε ≤ |executedAverage S n c ψ W - S.realLimit (minimumRatios n) c ψ|} ≤
        ENNReal.ofReal (K * (minDim n : ℝ) ^ (-(s : ℤ))) := by
  obtain ⟨V, hVo, hV, hnear⟩ := realLimit_near S P hφ c hψm hψ hρ (half_pos hε)
  obtain ⟨U, hU, K, hK, h⟩ := vardim_borel_local_rate S hρ P hφ c hψm hψ (half_pos hε) s
  refine ⟨V ∩ interior U, hVo.inter isOpen_interior, ⟨hV, mem_interior_iff_mem_nhds.2 hU⟩, K, hK,
    fun n hn hnO => ?_⟩
  obtain ⟨h1, h2⟩ := minimumRatios_normal hn
  have hc := hnear _ (fun b => zero_lt_one.trans_le (h1 b)) (by rw [normalise_eq h1 h2]; exact hnO.1)
  refine (measure_mono fun W hW => ?_).trans (h n hn (interior_subset hnO.2))
  change ε ≤ |_ - _| at hW
  change ε / 2 ≤ |_ - _|
  linarith [abs_sub_le (executedAverage S n c ψ W) (S.realLimit ρ c ψ) (S.realLimit (minimumRatios n) c ψ),
    abs_sub_comm (S.realLimit ρ c ψ) (S.realLimit (minimumRatios n) c ψ)]

/-- **The VarDim Borel theorem with transposes, uniform on a box**: for a moment-free program with Borel polynomially
    bounded gates and any transposes and a Borel polynomially bounded test ψ, P(|(1/n_c) Σ_i ψ(Z_i) −
    realLimit (n / min n) ψ_c| ≥ ε) ≤ K (min n)⁻ˢ at every profile n with `Balanced n R (min n)`. -/
theorem vardim_borel_balanced_rate {R ε : ℝ} (hε : 0 < ε) (s : ℕ) :
    ∃ K : ℝ, 0 ≤ K ∧ ∀ n : C → ℕ, Balanced n R (minDim n) →
      law S n {W | ε ≤ |executedAverage S n c ψ W - S.realLimit (minimumRatios n) c ψ|} ≤
        ENNReal.ofReal (K * (minDim n : ℝ) ^ (-(s : ℤ))) := by
  let F (b : C) : Set (C → ℝ) := {v | v b = 1}
  let B : Set (C → ℝ) := Set.Icc (fun _ => 1) (fun _ => R) ∩ ⋃ b, F b
  have hB : IsCompact B := isCompact_Icc.inter_right
    (isClosed_iUnion_of_finite fun b => isClosed_eq (continuous_apply b) continuous_const)
  have hpos (r : B) (b : C) : 0 < r.1 b := zero_lt_one.trans_le (r.2.1.1 b)
  choose O hO hrO K hK hbound using fun r : B => moving_local_rate S P hφ c hψm hψ (hpos r) hε s
  have hcover : B ⊆ ⋃ r : B, O r := fun r hr => Set.mem_iUnion.2 ⟨⟨r, hr⟩, by
    simpa only [normalise_eq hr.1.1 (Set.mem_iUnion (s := F).1 hr.2)] using hrO ⟨r, hr⟩⟩
  obtain ⟨t, ht⟩ := hB.elim_finite_subcover O hO hcover
  refine ⟨∑ r ∈ t, K r, sum_nonneg fun r _ => hK r, fun n hn => ?_⟩
  have hm : minimumRatios n ∈ B := by
    obtain ⟨h1, h2⟩ := minimumRatios_normal hn.pos
    have hd : (0 : ℝ) < minDim n := zero_lt_one.trans_le hn.one_le
    exact ⟨⟨h1, fun b => (div_le_iff₀ hd).2 (hn.upper b)⟩, Set.mem_iUnion (s := F).2 h2⟩
  obtain ⟨r, hr, hnr⟩ := Set.mem_iUnion₂.1 (ht hm)
  refine (hbound r n hn.pos hnr).trans (ENNReal.ofReal_le_ofReal (mul_le_mul_of_nonneg_right ?_
    (zpow_nonneg (Nat.cast_nonneg _) _)))
  exact single_le_sum (fun r _ => hK r) hr

/-- Under every coupling of a box schedule with Σ (min n)⁻ˢ < ∞, the class average tracks its moving centre a.s. -/
theorem vardim_borel_balanced_as_of_summable {R : ℝ} (n : ℕ → C → ℕ) (hbox : ∀ m, Balanced (n m) R (minDim (n m)))
    {s : ℕ} (hs : (∑' m, ((minDim (n m) : ℝ≥0∞)⁻¹) ^ s) ≠ ∞)
    {Ω : Type*} [MeasurableSpace Ω] (μ : Measure Ω) (W : ∀ m, Ω → WIdx S (n m) → ℝ)
    (hW : ∀ m, Measurable (W m)) (hlaw : ∀ m, μ.map (W m) = law S (n m)) :
    ∀ᵐ ω ∂μ, Tendsto (fun m => executedAverage S (n m) c ψ (W m ω) -
      S.realLimit (minimumRatios (n m)) c ψ) atTop (𝓝 0) :=
  ae_tendsto_of_box_rate S (X := fun n W => executedAverage S n c ψ W - S.realLimit (minimumRatios n) c ψ)
    (fun _ hε => vardim_borel_balanced_rate S P hφ c hψm hψ hε s) n hbox hs μ W hW hlaw

/-- Along ratios n_c / w → ρ_c > 0, deviations from realLimit ρ are eventually O(w⁻ˢ) at every order. -/
theorem borel_ratio_tail {ρ : C → ℝ} (hρ : ∀ b, 0 < ρ b) (n : ℕ → C → ℕ) {w : ℕ → ℝ}
    (hn : ∀ b, Tendsto (fun m => (n m b : ℝ) / w m) atTop (𝓝 (ρ b))) {ε : ℝ} (hε : 0 < ε) (s : ℕ) :
    ∃ K : ℝ≥0∞, K ≠ ∞ ∧ ∀ᶠ m in atTop,
      law S (n m) {W | ε ≤ |executedAverage S (n m) c ψ W - S.realLimit ρ c ψ|} ≤
        K * ((ENNReal.ofReal (w m))⁻¹) ^ s := by
  obtain ⟨R, a, ha, hev⟩ := eventually_balanced_minDim hρ hn
  obtain ⟨U, hU, K, hK, h⟩ := vardim_borel_local_rate S hρ P hφ c hψm hψ hε s
  have hr : Tendsto (fun m => normalise fun b => (n m b : ℝ) / w m) atTop (𝓝 (normalise ρ)) :=
    (continuousAt_normalise hρ).tendsto.comp (tendsto_pi_nhds.2 hn)
  refine tail_le_of_minDim (n := n) hK ha ?_
  filter_upwards [hev, hr.eventually hU] with m ⟨hbal, hw, haw⟩ hmU
  refine ⟨hw, haw, h _ hbal.pos ?_⟩
  rwa [minimumRatios_eq, ← normalise_div hw]

/-- **Ratio-convergent schedules**: along n_c / w → ρ_c > 0, the class average converges to realLimit ρ in
    probability if w → ∞, and almost surely under every coupling if Σ w⁻ˢ < ∞. -/
theorem vardim_borel_ratio_tendsto {ρ : C → ℝ} (hρ : ∀ b, 0 < ρ b) (n : ℕ → C → ℕ) {w : ℕ → ℝ}
    (hn : ∀ b, Tendsto (fun m => (n m b : ℝ) / w m) atTop (𝓝 (ρ b))) :
    (Tendsto w atTop atTop →
      CvP (fun m => law S (n m)) (fun m => executedAverage S (n m) c ψ) (S.realLimit ρ c ψ)) ∧
    ∀ s : ℕ, (∑' m, ((ENNReal.ofReal (w m))⁻¹) ^ s) ≠ ∞ →
      ∀ {Ω : Type*} [MeasurableSpace Ω] (μ : Measure Ω) (W : ∀ m, Ω → WIdx S (n m) → ℝ),
      (∀ m, Measurable (W m)) → (∀ m, μ.map (W m) = law S (n m)) →
      ∀ᵐ ω ∂μ, Tendsto (fun m => executedAverage S (n m) c ψ (W m ω)) atTop (𝓝 (S.realLimit ρ c ψ)) := by
  refine ⟨fun hw ε hε => ?_, fun s hs Ω _ μ W hW hlaw =>
    ProgramsAS.ae_tendsto_of_summable (X := fun m => executedAverage S (n m) c ψ) (fun ε hε => ?_) μ W hW hlaw⟩
  · obtain ⟨K, hK, h⟩ := borel_ratio_tail S P hφ c hψm hψ hρ n hn hε 1
    simp only [pow_one] at h
    have h0 := ENNReal.Tendsto.const_mul (tendsto_inv_iff.2 (ENNReal.tendsto_ofReal_atTop.comp hw))
      (Or.inr hK)
    rw [ENNReal.inv_top, mul_zero] at h0
    exact tendsto_of_tendsto_of_tendsto_of_le_of_le' tendsto_const_nhds h0 (Eventually.of_forall fun _ => zero_le) h
  · obtain ⟨K, hK, h⟩ := borel_ratio_tail S P hφ c hψm hψ hρ n hn hε s
    refine tsum_ne_top_of_eventually_le (fun m => measure_ne_top _ _) h ?_
    rw [ENNReal.tsum_mul_left]
    exact ENNReal.mul_ne_top hK hs

/-- ρ ↦ realLimit ρ is continuous on (0, ∞)^C. -/
theorem continuousOn_realLimit : ContinuousOn (fun ρ => S.realLimit ρ c ψ) {ρ | ∀ b, 0 < ρ b} := by
  have hopen : IsOpen {ρ : C → ℝ | ∀ b, 0 < ρ b} := by
    simpa only [Set.ofPred_forall] using isOpen_iInter_of_finite fun b => isOpen_lt continuous_const (continuous_apply b)
  intro ρ hρ
  refine ContinuousAt.continuousWithinAt (Metric.tendsto_nhds.2 fun ε hε => ?_)
  obtain ⟨V, hVo, hV, hnear⟩ := realLimit_near S P hφ c hψm hψ hρ hε
  filter_upwards [hopen.mem_nhds hρ, (continuousAt_normalise hρ).preimage_mem_nhds (hVo.mem_nhds hV)] with r hr hrV
  rw [Real.dist_eq]
  exact hnear r hr hrV

#print axioms vardim_borel_balanced_rate
#print axioms vardim_borel_balanced_as_of_summable
#print axioms vardim_borel_ratio_tendsto
#print axioms continuousOn_realLimit

end TensorEngine.VardimReal.Forward
