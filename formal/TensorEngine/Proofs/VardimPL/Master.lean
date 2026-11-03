/- p7c §9: the real-ratio VarDim master theorem for pseudo-Lipschitz programs and tests by truncation. The clipped
   program is Lipschitz and its clipped test degree-1 pseudo-Lipschitz, so the Lipschitz master theorem applies to
   it; the clipping error is O(1/K) in L¹ and the clipped limits converge, which closes an ε/3 split. -/
import TensorEngine.Proofs.Programs.Univ.Markov
import TensorEngine.Proofs.VardimPL.Truncation
import TensorEngine.Proofs.VardimReal.Identified

open MeasureTheory Filter Topology Finset

noncomputable section

namespace TensorEngine.VardimReal

open Programs

/-! ### Limits in probability against L¹ bounds (p7 §5, p7c (9.5)) -/

section L1

variable {Ω : ℕ → Type*} [∀ m, MeasurableSpace (Ω m)] {μ : ∀ m, Measure (Ω m)} [∀ m, IsProbabilityMeasure (μ m)]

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
  have hcov : ∀ᶠ m in atTop, 1 ≤ μ m {ω | ε ≤ |U m ω - V m ω - (u - v)|} + ENNReal.ofReal (d / (d + 2 * ε)) := by
    filter_upwards [hd] with m ⟨g, hg, hle, hgd⟩
    have hM := (Univ.meas_ge_le_ofReal_integral hg (fun ω => (abs_nonneg _).trans (hle ω))
      (show 0 < d + 2 * ε by positivity)).trans
      (ENNReal.ofReal_le_ofReal (div_le_div_of_nonneg_right hgd (by positivity)))
    calc (1 : ENNReal) = μ m Set.univ := measure_univ.symm
      _ ≤ μ m ({ω | ε ≤ |U m ω - V m ω - (u - v)|} ∪ {ω | d + 2 * ε ≤ g ω}) := measure_mono fun ω _ => by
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
    (hK : ∀ K : ℕ, 1 ≤ K → CvP μ (AK K) (ℓK K)) (hbias : ∀ K : ℕ, 1 ≤ K → |ℓK K - ℓ| ≤ Ctr / K) :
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
      ≤ μ m ({ω | ε / 3 ≤ |A m ω - AK K m ω|} ∪ {ω | ε / 3 ≤ |AK K m ω - ℓK K|}) := measure_mono fun ω hω => by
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
    (hK : ∀ K : ℕ, 1 ≤ K → CvP μ (AK K) (ℓK K)) (hℓ : Tendsto ℓK atTop (𝓝 ℓ)) {K : ℕ} (hK1 : 1 ≤ K) :
    |ℓK K - ℓ| ≤ Ctr / K := by
  have h : ∀ L : ℕ, 1 ≤ L → |ℓK K - ℓK L| ≤ Ctr / K + Ctr / L := fun L hL =>
    deterministic_limits_l1_comparison (hK K hK1) (hK L hL) (((htr K hK1).and (htr L hL)).mono
      fun m ⟨⟨iK, eK⟩, ⟨iL, eL⟩⟩ => ⟨fun ω => |A m ω - AK K m ω| + |A m ω - AK L m ω|, iK.add iL, fun ω => by
        simpa only [sub_sub_sub_cancel_left, add_comm] using abs_sub (A m ω - AK L m ω) (A m ω - AK K m ω), by
        rw [integral_add iK iL]
        linarith⟩)
  exact le_of_tendsto_of_tendsto (tendsto_const_nhds.sub hℓ).abs
    (by simpa using tendsto_const_nhds.add (tendsto_const_div_atTop_nhds_zero_nat Ctr))
    ((eventually_ge_atTop 1).mono h)

end L1

/-! ### Eventual balance (p7c (9.6)) -/

/-- Widths with `n_c(m) / m → ρ_c > 0` are eventually balanced with a fixed ratio. -/
theorem eventually_balanced {C : Type} [Fintype C] {ρ : C → ℝ} (hρ : ∀ c, 0 < ρ c) {n : ℕ → C → ℕ}
    (hn : ∀ c, Tendsto (fun m => (n m c : ℝ) / m) atTop (𝓝 (ρ c))) :
    ∃ R : ℝ, ∀ᶠ m in atTop, ∃ ν, Balanced (n m) R ν := by
  have hs : 0 ≤ ∑ c, (ρ c)⁻¹ := sum_nonneg fun c _ => (inv_pos.2 (hρ c)).le
  set a := (∑ c, (ρ c)⁻¹ + 1)⁻¹
  have ha : 0 < a := by positivity
  have hal : ∀ c, a ≤ ρ c := fun c => by
    rw [inv_le_comm₀ (by positivity) (hρ c)]
    linarith [single_le_sum (f := fun c => (ρ c)⁻¹) (fun c _ => (inv_pos.2 (hρ c)).le) (mem_univ c)]
  set b := ∑ c, ρ c + a
  have hb : a ≤ b := le_add_of_nonneg_left (sum_nonneg fun c _ => (hρ c).le)
  have hbu : ∀ c, ρ c ≤ b := fun c => by
    linarith [single_le_sum (f := ρ) (fun c _ => (hρ c).le) (mem_univ c)]
  refine ⟨4 * b / a, ?_⟩
  have hev : ∀ᶠ m in atTop, ∀ c, (n m c : ℝ) / m ∈ Set.Ioo (ρ c / 2) (2 * ρ c) :=
    eventually_all.2 fun c => (hn c).eventually (Ioo_mem_nhds (by linarith [hρ c]) (by linarith [hρ c]))
  filter_upwards [hev, tendsto_natCast_atTop_atTop.eventually_ge_atTop (2 / a), eventually_gt_atTop 0]
    with m h hm hm0
  have hm0' : (0 : ℝ) < m := Nat.cast_pos.2 hm0
  refine ⟨m * a / 2, ⟨?_, ?_, fun c => ?_, fun c => ?_⟩⟩
  · rw [div_le_iff₀ ha] at hm
    linarith
  · rw [le_div_iff₀ ha]
    linarith
  · have := (div_lt_div_iff₀ two_pos hm0').1 (h c).1
    nlinarith [hal c]
  · have := (div_lt_iff₀ hm0').1 (h c).2
    rw [show 4 * b / a * (m * a / 2) = 2 * b * m by field_simp; ring]
    nlinarith [hbu c]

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

/-- The clipped program is pseudo-Lipschitz with the original data. -/
theorem PLProgram.clip_pl {C : Type} {S : Spec C} {T : ℕ} {L : ℝ} {p : ℕ} (P : PLProgram S T L p) {K : ℝ}
    (hK : 0 ≤ K) : PLProgram (S.clipped K) T L p where
  L_nonneg := P.L_nonneg
  momentFree k hk μ μ' _ := P.momentFree k hk μ μ' _
  pl k hk := pseudoLipschitz_comp_clip (P.pl k hk) P.L_nonneg hK

/-- Clipping at level `K → ∞` converges to the identity pointwise, after any map. -/
theorem tendsto_comp_clip {k : ℕ} {β : Type*} [TopologicalSpace β] (g : (Fin k → ℝ) → β) (u : Fin k → ℝ) :
    Tendsto (fun K : ℕ => g fun j => clip K (u j)) atTop (𝓝 (g u)) :=
  tendsto_const_nhds.congr' ((tendsto_natCast_atTop_atTop.eventually_ge_atTop ‖u‖).mono fun K hK => by
    dsimp only
    rw [show (fun j => clip K (u j)) = u from funext fun j => clip_of_abs_le ((norm_le_pi_norm u j).trans hK)])

/-! ### The master theorem (p7c (9.1)–(9.2)) -/

/-- p7c Theorem `netsor_master_vardim_real_pseudoLipschitz` (9.1)–(9.2). -/
theorem netsor_master_vardim_real_pl {C : Type} [DecidableEq C] [Fintype C] (S : Spec C) {T : ℕ} {L Lψ : ℝ}
    {p pψ : ℕ} (P : PLProgram S T L p) (c : C) (ψ : (Fin T → ℝ) → ℝ) (hψ : Limits.PseudoLipschitz ψ Lψ pψ)
    (ρ : C → ℝ) (hρ : ∀ c, 0 < ρ c) (n : ℕ → C → ℕ) (hn : ∀ c, Tendsto (fun m => (n m c : ℝ) / m) atTop (𝓝 (ρ c))) :
    CvP (fun m => law S (n m)) (fun m W => empiricalAverage S (n m) (execute S (n m) W T) c ψ) (S.realLimit ρ c ψ) ∧
      ContinuousAt (fun ρ' => S.realLimit ρ' c ψ) ρ := by
  refine ⟨?_, S.realLimit_pl_continuousAt P c ψ hψ ρ hρ⟩
  obtain ⟨R, hR⟩ := eventually_balanced hρ hn
  obtain ⟨Ctr, hCtr⟩ := truncation_l1 S (R := R) P (fun k hk => single_le_sum
    (f := fun k => |S.σ k * S.φ k 0 0|) (fun _ _ => abs_nonneg _) (mem_range.2 hk)) hψ
  have hℓ := S.realLimit_pl_stability (fun K => (S.clipped K).φ) P (fun K => P.clip_pl K.cast_nonneg)
    (fun k _ => tendsto_comp_clip _) (fun K => clipTest K ψ) ψ
    (fun K => pseudoLipschitz_comp_clip hψ.abs_const (abs_nonneg _) K.cast_nonneg) (tendsto_comp_clip ψ)
    (fun _ => hρ) hρ tendsto_const_nhds c
  have htr (K : ℕ) (hK : 1 ≤ K) := hR.mono fun m ⟨ν, hB⟩ => hCtr (n m) ν hB c (K := K) (by exact_mod_cast hK)
  have hK (K : ℕ) (_ : 1 ≤ K) := netsor_master_vardim_real_deg1_test (S.clipped K) ρ hρ
    (P.clipped K.cast_nonneg) c _ (pl1_of_lipschitz (by positivity) (clipTest_sub_le hψ K.cast_nonneg)) n hn
  exact cvp_of_l1_truncation htr hK fun K hK1 => limit_clip_bias htr hK hℓ hK1

#print axioms deterministic_limits_l1_comparison
#print axioms cvp_of_l1_truncation
#print axioms limit_clip_bias
#print axioms eventually_balanced
#print axioms pseudoLipschitz_comp_clip
#print axioms PLProgram.clip_pl
#print axioms tendsto_comp_clip
#print axioms netsor_master_vardim_real_pl

end TensorEngine.VardimReal
