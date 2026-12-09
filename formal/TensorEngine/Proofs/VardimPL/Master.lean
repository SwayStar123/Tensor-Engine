/- p7c §9: the real-ratio VarDim master theorem for pseudo-Lipschitz programs and tests. The clipped program is
   Lipschitz, so the Lipschitz master theorem applies; the clipping error is O(1/K) in L¹, closing an ε/3 split. -/
import TensorEngine.Proofs.VardimPL.Truncation
import TensorEngine.Proofs.VardimReal.Identified
import TensorEngine.Proofs.VardimRate.Defs

open MeasureTheory Filter Topology Finset

noncomputable section

namespace TensorEngine.VardimReal

open Programs
open TensorEngine.Limits (clip clip_of_abs_le abs_clip_le_abs clip_lipschitz)

/-! ### Limits in probability against L¹ bounds (p7 §5, p7c (9.5)) -/

section L1

variable {Ω : ℕ → Type*} [∀ m, MeasurableSpace (Ω m)] {μ : ∀ m, Measure (Ω m)}
    [∀ m, IsProbabilityMeasure (μ m)]

/-- p7 Lemma `deterministic_limits_l1_comparison`, for a difference dominated by integrable `g`. -/
theorem deterministic_limits_l1_comparison {U V : ∀ m, Ω m → ℝ} {u v d : ℝ} (hU : CvP μ U u) (hV : CvP μ V v)
    (hd : ∀ᶠ m in atTop, ∃ g : Ω m → ℝ, Integrable g (μ m) ∧ (∀ ω, |U m ω - V m ω| ≤ g ω) ∧
      ∫ ω, g ω ∂μ m ≤ d) :
    |u - v| ≤ d := by
  by_contra! hlt
  obtain ⟨m₀, g₀, -, hle₀, hgd₀⟩ := hd.exists
  have hd0 : 0 ≤ d := (integral_nonneg fun ω => (abs_nonneg _).trans (hle₀ ω)).trans hgd₀
  set ε := (|u - v| - d) / 3 with hεd
  have hε : 0 < ε := by positivity
  have hcov : ∀ᶠ m in atTop, 1 ≤ μ m
      {ω | ε ≤ |U m ω - V m ω - (u - v)|} + ENNReal.ofReal (d / (d + 2 * ε)) := by
    filter_upwards [hd] with m ⟨g, hg, hle, hgd⟩
    have hM := (Univ.meas_ge_le_ofReal_integral hg (fun ω => (abs_nonneg _).trans (hle ω))
      (show 0 < d + 2 * ε by positivity)).trans
      (ENNReal.ofReal_le_ofReal (div_le_div_of_nonneg_right hgd (by positivity)))
    calc (1 : ENNReal) = μ m Set.univ := measure_univ.symm
      _ ≤ μ m ({ω | ε ≤ |U m ω - V m ω - (u - v)|} ∪ {ω | d + 2 * ε ≤ g ω}) :=
          measure_mono fun ω _ => by
          by_contra! h
          simp only [Set.mem_union, Set.mem_ofPred_eq, not_or, not_le] at h
          have := abs_sub_abs_le_abs_sub (u - v) (U m ω - V m ω)
          rw [abs_sub_comm (u - v) (U m ω - V m ω)] at this
          linarith [hle ω, hεd]
      _ ≤ _ := (measure_union_le _ _).trans (add_le_add le_rfl hM)
  have h1 := ge_of_tendsto ((hU.sub hV ε hε).add tendsto_const_nhds) hcov
  rw [zero_add, ENNReal.one_le_ofReal, le_div_iff₀ (by positivity)] at h1
  linarith

variable {A : ∀ m, Ω m → ℝ} {AK : ℕ → ∀ m, Ω m → ℝ} {ℓK : ℕ → ℝ} {ℓ Ctr : ℝ}

/-- p7c (9.5): the ε/3 split between the clipping error, the clipped limits and their bias. -/
theorem cvp_of_l1_truncation
    (htr : ∀ K : ℕ, 1 ≤ K → ∀ᶠ m in atTop,
      Integrable (fun ω => |A m ω - AK K m ω|) (μ m) ∧ ∫ ω, |A m ω - AK K m ω| ∂μ m ≤ Ctr / K)
    (hK : ∀ K : ℕ, 1 ≤ K → CvP μ (AK K) (ℓK K))
    (hbias : ∀ K : ℕ, 1 ≤ K → |ℓK K - ℓ| ≤ Ctr / K) :
    CvP μ A ℓ := by
  intro ε hε
  rw [ENNReal.tendsto_nhds_zero]
  intro δ hδ
  obtain ⟨r, -, hr, hrδ⟩ := ENNReal.lt_iff_exists_real_btwn.1 hδ
  rw [ENNReal.ofReal_pos] at hr
  obtain ⟨K, hK1, hKs⟩ := ((eventually_ge_atTop 1).and ((tendsto_order.1
    (tendsto_const_div_atTop_nhds_zero_nat Ctr)).2 _ (lt_min (by positivity : 0 < ε / 3)
      (by positivity : 0 < r * ε / 6)))).exists
  have hr2 : ∀ᶠ m in atTop, μ m {ω | ε / 3 ≤ |AK K m ω - ℓK K|} ≤ ENNReal.ofReal (r / 2) :=
    ENNReal.tendsto_nhds_zero.1 (hK K hK1 _ (by positivity)) _ (ENNReal.ofReal_pos.2 (by positivity))
  filter_upwards [htr K hK1, hr2] with m ⟨hi, he⟩ hm
  have hM : μ m {ω | ε / 3 ≤ |A m ω - AK K m ω|} ≤ ENNReal.ofReal (r / 2) := by
    refine (Univ.meas_ge_le_ofReal_integral hi (fun _ => abs_nonneg _) (by positivity)).trans
      (ENNReal.ofReal_le_ofReal ?_)
    rw [div_le_iff₀ (by positivity)]
    nlinarith [min_le_right (ε / 3) (r * ε / 6)]
  calc μ m {ω | ε ≤ |A m ω - ℓ|}
      ≤ μ m ({ω | ε / 3 ≤ |A m ω - AK K m ω|} ∪ {ω | ε / 3 ≤ |AK K m ω - ℓK K|}) :=
          measure_mono fun ω hω => by
        by_contra! h
        simp only [Set.mem_union, Set.mem_ofPred_eq, not_or, not_le] at h hω
        have := abs_sub_le (A m ω) (AK K m ω) ℓ
        have := abs_sub_le (AK K m ω) (ℓK K) ℓ
        linarith [hbias K hK1, min_le_left (ε / 3) (r * ε / 6)]
    _ ≤ ENNReal.ofReal (r / 2) + ENNReal.ofReal (r / 2) := (measure_union_le _ _).trans (add_le_add hM hm)
    _ ≤ δ := by rw [← ENNReal.ofReal_add (by positivity) (by positivity), add_halves]; exact hrδ.le

/-- p7 Lemma `limit_clip_bias`: the clipped limits are within the truncation bound of their limit. -/
theorem limit_clip_bias
    (htr : ∀ K : ℕ, 1 ≤ K → ∀ᶠ m in atTop,
      Integrable (fun ω => |A m ω - AK K m ω|) (μ m) ∧ ∫ ω, |A m ω - AK K m ω| ∂μ m ≤ Ctr / K)
    (hK : ∀ K : ℕ, 1 ≤ K → CvP μ (AK K) (ℓK K)) (hℓ : Tendsto ℓK atTop (𝓝 ℓ)) {K : ℕ}
        (hK1 : 1 ≤ K) :
    |ℓK K - ℓ| ≤ Ctr / K := by
  have h : ∀ L : ℕ, 1 ≤ L → |ℓK K - ℓK L| ≤ Ctr / K + Ctr / L := fun L hL =>
    deterministic_limits_l1_comparison (hK K hK1) (hK L hL) (((htr K hK1).and (htr L hL)).mono
      fun m ⟨⟨iK, eK⟩, ⟨iL, eL⟩⟩ =>
          ⟨fun ω => |A m ω - AK K m ω| + |A m ω - AK L m ω|, iK.add iL, fun ω => by
        simpa only [sub_sub_sub_cancel_left, add_comm] using abs_sub (A m ω - AK L m ω) (A m ω - AK K m ω), by
        rw [integral_add iK iL]
        linarith⟩)
  exact le_of_tendsto_of_tendsto (tendsto_const_nhds.sub hℓ).abs
    (by simpa using tendsto_const_nhds.add (tendsto_const_div_atTop_nhds_zero_nat Ctr))
    ((eventually_ge_atTop 1).mono h)

/-! ### `Lʳ` convergence (p7 §5, p7c (9.8)) -/

/-- p7c (9.8): convergence in probability with eventually bounded `2r`-th moments gives `Lʳ` convergence. -/
theorem tendsto_integral_pow_of_cvp {A : ∀ m, Ω m → ℝ} {ℓ Mb : ℝ} (hA : CvP μ A ℓ)
    (hm : ∀ m, Measurable (A m)) {r : ℕ} (hr : 1 ≤ r)
    (hb : ∀ᶠ m in atTop, Integrable (fun ω => |A m ω - ℓ| ^ (2 * r)) (μ m) ∧
      ∫ ω, |A m ω - ℓ| ^ (2 * r) ∂μ m ≤ Mb) :
    (∀ᶠ m in atTop, Integrable (fun ω => |A m ω - ℓ| ^ r) (μ m)) ∧
      Tendsto (fun m => ∫ ω, |A m ω - ℓ| ^ r ∂μ m) atTop (𝓝 0) := by
  have hY (m : ℕ) : Measurable fun ω => |A m ω - ℓ| :=
    continuous_abs.measurable.comp ((hm m).sub measurable_const)
  have hint : ∀ᶠ m in atTop, Integrable (fun ω => |A m ω - ℓ| ^ r) (μ m) := hb.mono fun m ⟨hi, _⟩ =>
    (show Integrable (fun ω => 1 + |A m ω - ℓ| ^ (2 * r)) (μ m) from (integrable_const 1).add hi).mono'
      ((hY m).pow_const r).aestronglyMeasurable (ae_of_all _ fun ω => by
      have hy := abs_nonneg (A m ω - ℓ)
      rw [Real.norm_eq_abs, abs_of_nonneg (by positivity)]
      rcases le_total |A m ω - ℓ| 1 with h | h
      · linarith [pow_le_one₀ hy h (n := r), pow_nonneg hy (2 * r)]
      · linarith [pow_le_pow_right₀ h (show r ≤ 2 * r by omega)])
  refine ⟨hint, tendsto_order.2 ⟨fun a ha => Eventually.of_forall fun m =>
    ha.trans_le (integral_nonneg fun ω => by positivity), fun δ hδ => ?_⟩⟩
  set ε := min 1 (δ / 4)
  have hε : 0 < ε := lt_min one_pos (by positivity)
  set t := 1 + 4 * |Mb| / δ
  have ht : 1 ≤ t := le_add_of_nonneg_right (by positivity)
  have hεr : ε ^ r ≤ δ / 4 :=
    (pow_le_of_le_one hε.le (min_le_left _ _) (by omega)).trans (min_le_right _ _)
  have hMt : Mb / t ^ r ≤ δ / 4 := by
    have htr : t ≤ t ^ r := le_self_pow₀ ht (by omega)
    have hδt : δ * t = δ + 4 * |Mb| := by
      simp only [t]
      field_simp
    rw [div_le_iff₀ (by positivity)]
    nlinarith [le_abs_self Mb]
  have hP : ∀ᶠ m in atTop, t ^ r * (μ m).real {ω | ε ≤ |A m ω - ℓ|} < δ / 4 := by
    have h := ((ENNReal.tendsto_toReal ENNReal.zero_ne_top).comp (hA ε hε)).const_mul (t ^ r)
    rw [ENNReal.toReal_zero, mul_zero] at h
    exact h.eventually (gt_mem_nhds (by positivity))
  filter_upwards [hb, hint, hP] with m ⟨hi, hv⟩ hir hPm
  set E := {ω | ε ≤ |A m ω - ℓ|}
  have hE : MeasurableSet E := measurableSet_le measurable_const (hY m)
  have hI1 : Integrable (fun ω => ε ^ r + E.indicator (fun _ => t ^ r) ω) (μ m) :=
    (integrable_const _).add ((integrable_const _).indicator hE)
  have hpt (ω : Ω m) : |A m ω - ℓ| ^ r ≤
      ε ^ r + E.indicator (fun _ => t ^ r) ω + |A m ω - ℓ| ^ (2 * r) / t ^ r := by
    have hy := abs_nonneg (A m ω - ℓ)
    have hind : 0 ≤ E.indicator (fun _ => t ^ r) ω := Set.indicator_nonneg (fun _ _ => by positivity) ω
    have hq : 0 ≤ |A m ω - ℓ| ^ (2 * r) / t ^ r := by positivity
    rcases lt_or_ge |A m ω - ℓ| ε with h | h
    · linarith [pow_le_pow_left₀ hy h.le r]
    rw [Set.indicator_of_mem (show ω ∈ E from h)]
    rcases le_total |A m ω - ℓ| t with h' | h'
    · linarith [pow_le_pow_left₀ hy h' r, pow_nonneg hε.le r]
    have htr : t ^ r ≤ |A m ω - ℓ| ^ r := pow_le_pow_left₀ (by linarith) h' r
    have : |A m ω - ℓ| ^ r ≤ |A m ω - ℓ| ^ (2 * r) / t ^ r := by
      rw [le_div_iff₀ (by positivity), two_mul, pow_add]
      exact mul_le_mul_of_nonneg_left htr (by positivity)
    linarith [pow_nonneg hε.le r, pow_nonneg (by linarith : (0 : ℝ) ≤ t) r]
  calc ∫ ω, |A m ω - ℓ| ^ r ∂μ m
      ≤ ∫ ω, (ε ^ r + E.indicator (fun _ => t ^ r) ω + |A m ω - ℓ| ^ (2 * r) / t ^ r) ∂μ m :=
        integral_mono hir (hI1.add (hi.div_const _)) hpt
    _ = ε ^ r + (μ m).real E * t ^ r + (∫ ω, |A m ω - ℓ| ^ (2 * r) ∂μ m) / t ^ r := by
        rw [integral_add hI1 (hi.div_const _), integral_add (integrable_const _)
          ((integrable_const _).indicator hE), integral_const, integral_indicator_const _ hE, integral_div]
        simp [smul_eq_mul]
    _ < δ := by
        have := div_le_div_of_nonneg_right hv (by positivity : (0 : ℝ) ≤ t ^ r)
        linarith [mul_comm ((μ m).real E) (t ^ r)]

end L1

/-! ### Moments of the class average -/

section Moments

variable {C : Type} [DecidableEq C] (S : Spec C) {T : ℕ} {N : C → ℕ}

/-- The `(q+1)`-th power of a class average's deviation from `a`, against the instructions' empirical moments. -/
theorem pow_abs_empiricalAverage_sub_le {ψ : (Fin T → ℝ) → ℝ} {Lψ : ℝ} {pψ : ℕ}
    (hψ : Limits.PseudoLipschitz ψ Lψ pψ) (a : ℝ) {c : C} (hn : 0 < N c) (q : ℕ) (W : WIdx S N → ℝ) :
    |empiricalAverage S N (execute S N W T) c ψ - a| ^ (q + 1) ≤
      (|ψ 0 - a| + |Lψ|) ^ (q + 1) * ((T : ℝ) + 1) ^ (pψ * (q + 1) + q) *
        (1 + ∑ j : Fin T, empMoment S N W j (pψ * (q + 1) + q + 1)) := by
  have hn' : (0 : ℝ) < N c := by exact_mod_cast hn
  set e := pψ * (q + 1) + q
  set D := |ψ 0 - a| + |Lψ|
  set h : Fin (N c) → Fin T → ℝ := fun i => history S c (execute S N W T) i
  have hf : Limits.PseudoLipschitz (fun u => ψ u - a) Lψ pψ := fun u v => by simpa using hψ u v
  have hpt (i : Fin (N c)) : |ψ (h i) - a| ^ (q + 1) ≤
      D ^ (q + 1) * ((T : ℝ) + 1) ^ e * (1 + ∑ j, |h i j| ^ (e + 1)) := by
    have hs := Limits.pi_norm_le_sum_abs (h i)
    have h1 : |ψ (h i) - a| ≤ D * (1 + ∑ j, |h i j|) ^ (pψ + 1) := (hf.growth (h i)).trans (by gcongr)
    calc |ψ (h i) - a| ^ (q + 1) ≤ (D * (1 + ∑ j, |h i j|) ^ (pψ + 1)) ^ (q + 1) :=
          pow_le_pow_left₀ (abs_nonneg _) h1 _
      _ = D ^ (q + 1) * (1 + ∑ j, |h i j|) ^ (e + 1) := by
          rw [mul_pow, ← pow_mul]
          congr 2
          ring
      _ ≤ _ := by
          rw [mul_assoc]
          gcongr
          exact one_add_sum_pow_le (x := fun j => |h i j|) (fun j => abs_nonneg _) e
  have hA : empiricalAverage S N (execute S N W T) c ψ - a = (∑ i, (ψ (h i) - a)) / N c := by
    rw [sum_sub_distrib, sum_const, card_univ, Fintype.card_fin, nsmul_eq_mul, sub_div,
      mul_div_cancel_left₀ _ hn'.ne']
    rfl
  have hJ := pow_sum_div_card_le_sum_pow (s := univ) (f := fun i : Fin (N c) => |ψ (h i) - a|)
    (fun i _ => abs_nonneg _) q
  rw [card_univ, Fintype.card_fin] at hJ
  calc |empiricalAverage S N (execute S N W T) c ψ - a| ^ (q + 1)
      ≤ ((∑ i, |ψ (h i) - a|) / N c) ^ (q + 1) := by
        rw [hA, abs_div, abs_of_pos hn']
        gcongr
        exact abs_sum_le_sum_abs _ _
    _ = (∑ i, |ψ (h i) - a|) ^ (q + 1) / (N c : ℝ) ^ q / N c := by rw [div_pow, div_div, ← pow_succ]
    _ ≤ (∑ i, |ψ (h i) - a| ^ (q + 1)) / N c := by gcongr
    _ ≤ (∑ i, D ^ (q + 1) * ((T : ℝ) + 1) ^ e * (1 + ∑ j, |h i j| ^ (e + 1))) / N c := by
        gcongr with i
        exact hpt i
    _ = D ^ (q + 1) * ((T : ℝ) + 1) ^ e * (1 + ∑ j, (∑ i, |h i j| ^ (e + 1)) / N c) := by
        rw [← mul_sum, sum_add_distrib, sum_const, card_univ, Fintype.card_fin, nsmul_eq_mul, sum_comm,
          ← sum_div]
        field_simp
    _ ≤ _ := by
        gcongr with j
        exact pow_avg_le S W c j (by omega)

end Moments

/-! ### Eventual balance (p7c (9.6)) -/

/-- Ratios `n_c / w → ρ_c > 0` eventually put the schedule in a box whose minimum is at least `a w`. -/
theorem eventually_balanced_minDim {C : Type} [Fintype C] [Nonempty C] {ρ : C → ℝ} (hρ : ∀ c, 0 < ρ c)
    {n : ℕ → C → ℕ} {w : ℕ → ℝ}
    (hn : ∀ c, Tendsto (fun m => (n m c : ℝ) / w m) atTop (𝓝 (ρ c))) :
    ∃ R a : ℝ, 0 < a ∧
      ∀ᶠ m in atTop, Balanced (n m) R (minDim (n m)) ∧ 0 < w m ∧ a * w m ≤ minDim (n m) := by
  obtain ⟨lo, _, hlo⟩ := Finset.exists_min_image Finset.univ ρ Finset.univ_nonempty
  obtain ⟨hi, _, hhi⟩ := Finset.exists_max_image Finset.univ ρ Finset.univ_nonempty
  have hlohi : ρ lo ≤ ρ hi := hhi lo (Finset.mem_univ _)
  refine ⟨4 * ρ hi / ρ lo, ρ lo / 2, half_pos (hρ lo), ?_⟩
  have hev : ∀ᶠ m in atTop, ∀ c, (n m c : ℝ) / w m ∈ Set.Ioo (ρ c / 2) (2 * ρ c) :=
    eventually_all.2 fun c => (hn c).eventually (Ioo_mem_nhds (by linarith [hρ c]) (by linarith [hρ c]))
  filter_upwards [hev] with m h
  obtain ⟨c₀, _, hc₀⟩ := Finset.exists_mem_eq_inf' Finset.univ_nonempty (n m)
  have hmin : (minDim (n m) : ℝ) = n m c₀ := congrArg Nat.cast hc₀
  -- A positive ratio forces a positive denominator.
  have hw : 0 < w m := by
    by_contra! hw
    linarith [(h c₀).1, hρ c₀, div_nonpos_of_nonneg_of_nonpos (Nat.cast_nonneg (n m c₀)) hw]
  have hlow (c : C) : ρ c / 2 * w m < n m c := (lt_div_iff₀ hw).1 (h c).1
  have ha : ρ lo / 2 * w m ≤ minDim (n m) := by
    rw [hmin]
    refine le_trans (mul_le_mul_of_nonneg_right ?_ hw.le) (hlow c₀).le
    linarith [hlo c₀ (Finset.mem_univ _)]
  have hpos : 0 < n m c₀ := by exact_mod_cast (mul_pos (half_pos (hρ c₀)) hw).trans (hlow c₀)
  refine ⟨⟨?_, ?_, fun c => ?_, fun c => ?_⟩, hw, ha⟩
  · rw [hmin]
    exact_mod_cast hpos
  · rw [le_div_iff₀ (hρ lo)]
    linarith [hρ lo]
  · exact_mod_cast (Finset.inf'_le (n m) (Finset.mem_univ c) : minDim (n m) ≤ n m c)
  · calc
      (n m c : ℝ) ≤ 2 * ρ hi * w m := ((div_lt_iff₀ hw).1 (h c).2).le.trans
        (mul_le_mul_of_nonneg_right (by linarith [hhi c (Finset.mem_univ _)]) hw.le)
      _ = 4 * ρ hi / ρ lo * (ρ lo / 2 * w m) := by
        field_simp [(hρ lo).ne']
        ring
      _ ≤ _ := mul_le_mul_of_nonneg_left ha (div_pos (by linarith [hρ lo]) (hρ lo)).le

/-- Widths with `n_c(m) / m → ρ_c > 0` are eventually balanced with a fixed ratio. -/
theorem eventually_balanced {C : Type} [Fintype C] {ρ : C → ℝ} (hρ : ∀ c, 0 < ρ c) {n : ℕ → C → ℕ}
    (hn : ∀ c, Tendsto (fun m => (n m c : ℝ) / m) atTop (𝓝 (ρ c))) :
    ∃ R : ℝ, ∀ᶠ m in atTop, ∃ ν, Balanced (n m) R ν := by
  rcases isEmpty_or_nonempty C with hC | hC
  · exact ⟨1, Eventually.of_forall fun _ => ⟨1, ⟨le_rfl, le_rfl, isEmptyElim, isEmptyElim⟩⟩⟩
  obtain ⟨R, _, -, h⟩ := eventually_balanced_minDim (w := fun m : ℕ => (m : ℝ)) hρ hn
  exact ⟨R, h.mono fun m hm => ⟨_, hm.1⟩⟩

/-- p7c (9.8) for a class average: convergence in probability, continuity in the weights and empirical moments
    bounded uniformly over balanced profiles give `Lʳ` convergence, `r ∈ ℕ≥1`. -/
theorem empiricalAverage_lr {C : Type} [DecidableEq C] [Fintype C] (S : Spec C) {T : ℕ} {c : C}
    {ψ : (Fin T → ℝ) → ℝ} {Lψ : ℝ} {pψ : ℕ} (hψ : Limits.PseudoLipschitz ψ Lψ pψ) {ρ : C → ℝ}
    (hρ : ∀ c, 0 < ρ c) {n : ℕ → C → ℕ} (hn : ∀ c, Tendsto (fun m => (n m c : ℝ) / m) atTop (𝓝 (ρ c))) {ℓ : ℝ}
    (hcvp : CvP (fun m => law S (n m)) (fun m W => empiricalAverage S (n m) (execute S (n m) W T) c ψ) ℓ)
    (hc : ∀ N, Continuous fun W : WIdx S N → ℝ => empiricalAverage S N (execute S N W T) c ψ)
    (hM : ∀ R : ℝ, ∃ M : ℕ → ℕ → ℝ, ∀ (N : C → ℕ) (ν : ℝ), Balanced N R ν → ∀ k < T, ∀ q : ℕ,
      Integrable (fun W => empMoment S N W k q) (law S N) ∧ ∫ W, empMoment S N W k q ∂law S N ≤ M k q)
    {r : ℕ} (hr : 1 ≤ r) :
    (∀ᶠ m in atTop, Integrable (fun W => |empiricalAverage S (n m) (execute S (n m) W T) c ψ - ℓ| ^ r)
      (law S (n m))) ∧
      Tendsto (fun m => ∫ W, |empiricalAverage S (n m) (execute S (n m) W T) c ψ - ℓ| ^ r ∂law S (n m)) atTop
        (𝓝 0) := by
  obtain ⟨R, hR⟩ := eventually_balanced hρ hn
  obtain ⟨M, hM⟩ := hM R
  obtain ⟨q, hq⟩ : ∃ q, 2 * r = q + 1 := ⟨2 * r - 1, by omega⟩
  set e := pψ * (q + 1) + q + 1
  set G := (|ψ 0 - ℓ| + |Lψ|) ^ (q + 1) * ((T : ℝ) + 1) ^ (pψ * (q + 1) + q)
  have hG : 0 ≤ G := by positivity
  refine tendsto_integral_pow_of_cvp hcvp (fun m => (hc (n m)).measurable) hr
    (Mb := G * (1 + ∑ j : Fin T, M j e)) ?_
  rw [hq]
  filter_upwards [hR] with m ⟨ν, hBm⟩
  have hmom (j : Fin T) := hM (n m) ν hBm j j.isLt e
  have hI : Integrable (fun W => G * (1 + ∑ j : Fin T, empMoment S (n m) W j e)) (law S (n m)) :=
    ((integrable_const 1).add (integrable_finsetSum _ fun j _ => (hmom j).1)).const_mul _
  have hle (W : WIdx S (n m) → ℝ) := pow_abs_empiricalAverage_sub_le S hψ ℓ (hBm.pos c) q W
  have hi : Integrable (fun W => |empiricalAverage S (n m) (execute S (n m) W T) c ψ - ℓ| ^ (q + 1))
      (law S (n m)) :=
    hI.mono' (((hc (n m)).sub continuous_const).abs.pow _).aestronglyMeasurable (ae_of_all _ fun W => by
      rw [Real.norm_eq_abs, abs_of_nonneg (by positivity)]
      exact hle W)
  refine ⟨hi, (integral_mono hi hI hle).trans ?_⟩
  rw [integral_const_mul, integral_add (integrable_const 1) (integrable_finsetSum _ fun j _ => (hmom j).1),
    integral_finsetSum _ fun j _ => (hmom j).1, integral_const, probReal_univ, one_smul]
  gcongr with j
  exact (hmom j).2

/-! ### Clipped programs and tests (p7c §§5, 9) -/

/-- Clipping the arguments at a level `K ≥ 0` keeps the pseudo-Lipschitz data. -/
theorem pseudoLipschitz_comp_clip {k : ℕ} {f : (Fin k → ℝ) → ℝ} {L : ℝ} {p : ℕ}
    (hf : Limits.PseudoLipschitz f L p) (hL : 0 ≤ L) {K : ℝ} (hK : 0 ≤ K) :
    Limits.PseudoLipschitz (fun u => f fun j => clip K (u j)) L p := fun u v => by
  have hc : ∀ w : Fin k → ℝ, ‖fun j => clip K (w j)‖ ≤ ‖w‖ := fun w =>
    (pi_norm_le_iff_of_nonneg (norm_nonneg w)).2 fun j => by
      simpa [Real.norm_eq_abs] using (abs_clip_le_abs hK (w j)).trans (norm_le_pi_norm w j)
  have hd : ‖(fun j => clip K (u j)) - fun j => clip K (v j)‖ ≤ ‖u - v‖ :=
    (pi_norm_le_iff_of_nonneg (norm_nonneg _)).2 fun j => by
      simpa [Real.norm_eq_abs] using (clip_lipschitz K (u j) (v j)).trans (norm_le_pi_norm (u - v) j)
  refine (hf _ _).trans ?_
  gcongr
  exacts [hc u, hc v]

/-- A moment-free program's inputs with clipped arguments read the clipped history only. -/
theorem PLProgram.clipped_φ {C : Type} {S : Spec C} {T : ℕ} {L : ℝ} {p : ℕ} (P : PLProgram S T L p) (K : ℝ)
    {k : ℕ} (hk : k < T) (μ u : Fin k → ℝ) : (S.clipped K).φ k μ u = S.φ k 0 fun j => clip K (u j) :=
  P.momentFree k hk _ 0 _

/-- The clipped inputs are pseudo-Lipschitz with the original data. -/
theorem PLProgram.clip_pl {C : Type} {S : Spec C} {T : ℕ} {L : ℝ} {p : ℕ} (P : PLProgram S T L p) {K : ℝ}
    (hK : 0 ≤ K) : PLProgram ({ S with φ := (S.clipped K).φ } : Spec C) T L p where
  L_nonneg := P.L_nonneg
  momentFree k hk μ μ' _ := P.momentFree k hk _ _ _
  pl k hk u v := by
    simp only [P.clipped_φ K hk]
    exact pseudoLipschitz_comp_clip (P.pl k hk) P.L_nonneg hK u v

/-- Clipping at level `K → ∞` converges to the identity pointwise, after any map. -/
theorem tendsto_comp_clip {k : ℕ} {β : Type*} [TopologicalSpace β] (g : (Fin k → ℝ) → β)
    (u : Fin k → ℝ) :
    Tendsto (fun K : ℕ => g fun j => clip K (u j)) atTop (𝓝 (g u)) :=
  tendsto_const_nhds.congr' ((tendsto_natCast_atTop_atTop.eventually_ge_atTop ‖u‖).mono fun K hK => by
    dsimp only
    rw [show (fun j => clip K (u j)) = u from funext fun j => clip_of_abs_le ((norm_le_pi_norm u j).trans hK)])

/-! ### The master theorem (p7c (9.1)–(9.2)) -/

/-- p7c Theorem `netsor_master_vardim_real_pseudoLipschitz` (9.1)–(9.2): in probability and in `Lʳ`, `r ∈ ℕ≥1`. -/
theorem netsor_master_vardim_real_pl {C : Type} [DecidableEq C] [Fintype C] (S : Spec C) {T : ℕ} {L Lψ : ℝ}
    {p pψ : ℕ} (P : PLProgram S T L p) (c : C) (ψ : (Fin T → ℝ) → ℝ)
    (hψ : Limits.PseudoLipschitz ψ Lψ pψ) (ρ : C → ℝ) (hρ : ∀ c, 0 < ρ c) (n : ℕ → C → ℕ)
    (hn : ∀ c, Tendsto (fun m => (n m c : ℝ) / m) atTop (𝓝 (ρ c))) :
    CvP (fun m => law S (n m)) (fun m W => empiricalAverage S (n m) (execute S (n m) W T) c ψ)
      (S.realLimit ρ c ψ) ∧
      ContinuousAt (fun ρ' => S.realLimit ρ' c ψ) ρ ∧
      ∀ r : ℕ, 1 ≤ r →
        (∀ᶠ m in atTop, Integrable (fun W => |empiricalAverage S (n m) (execute S (n m) W T) c ψ -
          S.realLimit ρ c ψ| ^ r) (law S (n m))) ∧
        Tendsto (fun m => ∫ W, |empiricalAverage S (n m) (execute S (n m) W T) c ψ - S.realLimit ρ c ψ| ^ r
          ∂law S (n m)) atTop (𝓝 0) := by
  obtain ⟨R, hR⟩ := eventually_balanced hρ hn
  obtain ⟨Ctr, hCtr⟩ := truncation_l1 S (R := R) P hψ
  have hℓ := S.realLimit_pl_stability (fun K => (S.clipped K).φ) P (fun K => P.clip_pl K.cast_nonneg)
    (fun k hk u => (tendsto_comp_clip (fun v => S.σ k * S.φ k 0 v) u).congr fun K => by
      rw [P.clipped_φ K hk]) (fun K => clipTest K ψ) ψ
    (fun K => pseudoLipschitz_comp_clip hψ.abs_const (abs_nonneg _) K.cast_nonneg) (tendsto_comp_clip ψ)
    (fun _ => hρ) hρ tendsto_const_nhds c
  have htr (K : ℕ) (hK : 1 ≤ K) := hR.mono fun m ⟨ν, hB⟩ => hCtr (n m) ν hB c (K := K) (by exact_mod_cast hK)
  -- the clipped program and its φ-only version differ only in the unread moment maps
  have hK (K : ℕ) (_ : 1 ≤ K) : CvP (fun m => law S (n m))
      (fun m W => empiricalAverage (S.clipped K) (n m) (execute (S.clipped K) (n m) W T) c (clipTest K ψ))
      (({ S with φ := (S.clipped K).φ } : Spec C).realLimit ρ c (clipTest K ψ)) := by
    have hL := P.clipped (K := K) K.cast_nonneg
    have h := netsor_master_vardim_real_deg1_test ({ S with φ := (S.clipped K).φ } : Spec C) ρ hρ
      ⟨hL.L_nonneg, hL.momentFree, hL.lipschitz⟩ c _
      (pl1_of_lipschitz (by positivity) (clipTest_sub_le hψ K.cast_nonneg)) n hn
    have e : ∀ m (W : WIdx S (n m) → ℝ), execute ({ S with φ := (S.clipped K).φ } : Spec C) (n m) W T =
        execute (S.clipped K) (n m) W T := fun m W =>
      (execute_dropMoments ({ S with φ := (S.clipped K).φ } : Spec C) hL.momentFree (n m) W le_rfl).symm.trans
        (execute_dropMoments (S.clipped K) hL.momentFree (n m) W le_rfl)
    simp only [e] at h
    exact h
  have hcvp := cvp_of_l1_truncation htr hK fun K hK1 => limit_clip_bias htr hK hℓ hK1
  exact ⟨hcvp, S.realLimit_pl_continuousAt P c ψ hψ ρ hρ, fun r hr =>
    empiricalAverage_lr S hψ hρ hn hcvp (fun _ => continuous_empiricalAverage S P hψ.continuous c)
      (fun R => uniform_moments_pl (R := R) S P) hr⟩

#print axioms deterministic_limits_l1_comparison
#print axioms cvp_of_l1_truncation
#print axioms limit_clip_bias
#print axioms tendsto_integral_pow_of_cvp
#print axioms pow_abs_empiricalAverage_sub_le
#print axioms eventually_balanced_minDim
#print axioms eventually_balanced
#print axioms pseudoLipschitz_comp_clip
#print axioms PLProgram.clip_pl
#print axioms tendsto_comp_clip
#print axioms empiricalAverage_lr
#print axioms netsor_master_vardim_real_pl

end TensorEngine.VardimReal
