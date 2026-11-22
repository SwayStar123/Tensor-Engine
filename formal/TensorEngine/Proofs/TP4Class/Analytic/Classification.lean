import TensorEngine.Proofs.TP4Class.Analytic.Witnesses

noncomputable section
namespace TensorEngine.TP4Class.Analytic

open Filter MeasureTheory

variable {k d : ℕ}

/-- A positive eventual lower bound survives squaring and passage to the limit. -/
private theorem not_starLower_of_sq_limit_zero (N : Network k d) (s : Statistic k d)
    (hzero : AtLimit (fun n z => (s n z) ^ 2) 0) : ¬ StarLower N s := by
  rintro ⟨A, hA⟩
  letI : IsProbabilityMeasure (widthLaw k d) := by
    unfold widthLaw
    infer_instance
  unfold AtLimit at hzero
  have hbad : ∀ᵐ z ∂widthLaw k d, False := by
    filter_upwards [hzero, hA] with z hz hAz
    obtain ⟨hpos, hlower⟩ := hAz
    have hsq : ∀ᶠ n in atTop, (A (initialHistory N z)) ^ 2 ≤ (s n (z n)) ^ 2 := by
      filter_upwards [hlower] with n hn
      rw [← sq_abs (s n (z n))]
      exact pow_le_pow_left₀ hpos.le hn 2
    exact (not_le_of_gt (pow_pos hpos 2)) (ge_of_tendsto hz hsq)
  obtain ⟨_, h⟩ := hbad.exists
  exact h

theorem incompatible_observations (N : Network k d) (kind o) (l : Layer k) :
    Fixes N kind o l → ¬ Moves N kind o l := by
  intro hfix hmove
  cases o with
  | displacement =>
    obtain ⟨u, t, _, ξ, hlower⟩ := hmove
    exact not_starLower_of_sq_limit_zero N _ (hfix u t ξ) hlower
  | kernel =>
    obtain ⟨u, t, _, ξ, ζ, hlower⟩ := hmove
    have hlimit : AtLimit (gramChange N kind u t l ξ ζ) 0 := hfix u t ξ ζ
    have hsq : AtLimit (fun n z => (gramChange N kind u t l ξ ζ n z) ^ 2) 0 := by
      unfold AtLimit at hlimit ⊢
      filter_upwards [hlimit] with z hz
      simpa only [zero_pow (show (2 : ℕ) ≠ 0 from Nat.succ_ne_zero 1)] using hz.pow 2
    exact not_starLower_of_sq_limit_zero N _ hsq hlower

/-- The last hidden layer includes the entire body in its prefix. -/
private theorem prefixRate_last (p : AbcParam (k + 1)) :
    prefixRate p (Fin.last k) = p.r := by
  simp [prefixRate, AbcParam.r, Fin.le_last]

/-- Enlarging a prefix can only decrease its minimum. -/
private theorem prefixRate_antitone (p : AbcParam (k + 1)) : Antitone (prefixRate p) := by
  intro l j hlj
  have hl : (Finset.univ.filter (· ≤ l)).Nonempty :=
    ⟨l, Finset.mem_filter.mpr ⟨Finset.mem_univ l, le_rfl⟩⟩
  unfold prefixRate
  refine (Finset.le_inf'_iff hl p.layerR).2 ?_
  intro i hi
  have hi' : i ∈ Finset.univ.filter (· ≤ j) :=
    Finset.mem_filter.mpr ⟨Finset.mem_univ i, (Finset.mem_filter.mp hi).2.trans hlj⟩
  exact Finset.inf'_le p.layerR hi'

/-- The full-body minimum bounds each prefix from below. -/
private theorem r_le_prefixRate (p : AbcParam (k + 1)) (l : Layer k) :
    p.r ≤ prefixRate p l := by
  rw [← prefixRate_last p]
  exact prefixRate_antitone p (Fin.le_last l)

/-- Local form of thm:main (1)–(3), detecting the first maximally updated layer [MP:612–618, 1086–1104]. -/
theorem layer_modes (p : AbcParam (k + 1)) (d : ℕ) [NeZero d] (hp : p.Pseudostable)
    (hs : 1/2 < p.initCost (Fin.last _)) : ∀ᶠ φ in paperActivations, ∀ l kind o,
    (Moves (model p d φ) kind o l ↔ prefixRate p l = 0) ∧
    (Fixes (model p d φ) kind o l ↔ 0 < prefixRate p l) := by
  have diagonal : ∀ l : Layer k, ∀ᶠ φ in paperActivations, prefixRate p l = 0 →
      ∀ kind, ∃ t : ℕ, 0 < t ∧ DiagonalWitness (model p d φ) l kind t := by
    intro l
    by_cases hzero : prefixRate p l = 0
    · rcases le_or_gt (p.initCost (Fin.last _)) (p.stepCost (Fin.last _)) with hn | hn
      · filter_upwards [immediate_diagonal p d hp hn l hzero] with φ hw
        exact fun _ kind => ⟨1, by norm_num, hw kind⟩
      · filter_upwards [delayed_diagonal p d hp hn l hzero] with φ hw
        exact fun _ kind => ⟨2, by norm_num, hw kind⟩
    · exact Eventually.of_forall fun _ h => (hzero h).elim
  filter_upwards [smooth_paper, activation_witnesses, Filter.eventually_all.2 diagonal] with φ hφ ha hd
  have hstable : Stable (model p d φ) := stable_of_conditions (model p d φ) hφ ha.1 hp hs
  intro l kind o
  have hnonneg : 0 ≤ prefixRate p l := le_trans hp.2.1 (r_le_prefixRate p l)
  have move_of_zero (hzero : prefixRate p l = 0) : Moves (model p d φ) kind o l := by
    obtain ⟨t, ht, hw⟩ := hd l hzero kind
    exact moves_of_diagonal (model p d φ) hstable ht hw o
  have fix_of_pos (hpos : 0 < prefixRate p l) : Fixes (model p d φ) kind o l :=
    fixes_of_prefix_pos (model p d φ) hφ hp hs l hpos kind o
  refine ⟨⟨?_, move_of_zero⟩, ⟨?_, fix_of_pos⟩⟩
  · intro hm
    refine le_antisymm (le_of_not_gt ?_) hnonneg
    intro hpos
    exact incompatible_observations (model p d φ) kind o l (fix_of_pos hpos) hm
  · intro hf
    refine lt_of_le_of_ne hnonneg ?_
    intro hzero
    exact incompatible_observations (model p d φ) kind o l hf (move_of_zero hzero.symm)

/-- TP4 Thm 3.4, thm:nontriviality [TP4:711–713, MP:84–87]. -/
theorem nontriviality_iff (p : AbcParam (k + 1)) (d : ℕ) [NeZero d] :
    ∀ᶠ φ in paperActivations, Stable (model p d φ) →
      (Nontrivial (model p d φ) ↔ p.ReadoutTight) := by
  by_cases hc : p.Pseudostable ∧ 1/2 < p.initCost (Fin.last _)
  · obtain ⟨hp, hs⟩ := hc
    by_cases hf : p.ReadoutTight
    · by_cases hr : p.r = 0
      · filter_upwards [zero_r_response p d hp hr hf] with φ h
        exact fun _ => ⟨fun _ => hf, fun _ => h.1⟩
      · filter_upwards [smooth_paper, activation_witnesses] with φ hφ ha
        exact fun _ => ⟨fun _ => hf, fun _ =>
          positive_r_nontrivial _ hφ ha.2 hp (lt_of_le_of_ne hp.2.1 (Ne.symm hr)) hf⟩
    · filter_upwards [smooth_paper] with φ hφ
      exact fun _ => ⟨fun h => (h (trivial_of_strict_facets _ hφ hp hs hf)).elim,
        fun h => (hf h).elim⟩
  · filter_upwards [stability_iff p d] with φ h
    exact fun s => (hc (h.1 s)).elim

/-- TP4 Thm 3.8, thm:kernelregimeMain [TP4:745–747, MP:725–765, 1086–1104]. -/
theorem kernel_regime_iff (p : AbcParam (k + 1)) (d : ℕ) [NeZero d] :
    ∀ᶠ φ in paperActivations, Stable (model p d φ) → Nontrivial (model p d φ) →
      (KernelRegime (model p d φ) ↔ 0 < p.r) := by
  by_cases hc : p.Pseudostable ∧ p.ReadoutTight
  · by_cases hr : p.r = 0
    · filter_upwards [zero_r_response p d hc.1 hr hc.2] with φ h
      exact fun _ _ => ⟨fun a => (h.2 a).elim, fun b => ((ne_of_gt b) hr).elim⟩
    · filter_upwards [smooth_paper] with φ hφ
      have hpos := lt_of_le_of_ne hc.1.2.1 (Ne.symm hr)
      exact fun _ _ => ⟨fun _ => hpos, fun _ =>
        ⟨_, positive_r_kernel (model p d φ) hφ hc.1 hpos⟩⟩
  · filter_upwards [stability_iff p d, nontriviality_iff p d] with φ h₁ h₂
    exact fun s nt => (hc ⟨(h₁.1 s).1, (h₂ s).1 nt⟩).elim

structure LayerClassification (N : Network k d) : Prop where
  moving : ∀ kind o, ((∃ l, Moves N kind o l) ↔ N.param.r = 0) ∧
    (Moves N kind o (Fin.last k) ↔ N.param.r = 0)
  fixed : ∀ kind o, ((∀ l, Fixes N kind o l) ↔ 0 < N.param.r) ∧
    (Fixes N kind o (Fin.last k) ↔ 0 < N.param.r)
  propagation : ∀ l j, l ≤ j → (∃ kind o, Moves N kind o l) → ∀ kind o, Moves N kind o j

theorem classify_prefixes (N : Network k d) (hp : N.param.Pseudostable)
    (hl : ∀ l kind o, (Moves N kind o l ↔ prefixRate N.param l = 0) ∧
      (Fixes N kind o l ↔ 0 < prefixRate N.param l)) : LayerClassification N := by
  have hr_nonneg : 0 ≤ N.param.r := hp.2.1
  have zero_of_le (l j : Layer k) (hlj : l ≤ j) (hz : prefixRate N.param l = 0) :
      prefixRate N.param j = 0 := by
    exact le_antisymm ((prefixRate_antitone N.param hlj).trans_eq hz)
      (hr_nonneg.trans (r_le_prefixRate N.param j))
  refine ⟨?_, ?_, ?_⟩
  · intro kind o
    have hlast : Moves N kind o (Fin.last k) ↔ N.param.r = 0 := by
      simpa only [prefixRate_last] using (hl (Fin.last k) kind o).1
    refine ⟨⟨?_, fun hr => ⟨Fin.last k, hlast.mpr hr⟩⟩, hlast⟩
    rintro ⟨l, hm⟩
    rw [← prefixRate_last N.param]
    exact zero_of_le l (Fin.last k) (Fin.le_last l) ((hl l kind o).1.mp hm)
  · intro kind o
    have hlast : Fixes N kind o (Fin.last k) ↔ 0 < N.param.r := by
      simpa only [prefixRate_last] using (hl (Fin.last k) kind o).2
    refine ⟨⟨fun hf => hlast.mp (hf (Fin.last k)), ?_⟩, hlast⟩
    intro hr l
    exact (hl l kind o).2.mpr (hr.trans_le (r_le_prefixRate N.param l))
  · rintro l j hlj ⟨kind, o, hm⟩ kind' o'
    exact (hl j kind' o').1.mpr (zero_of_le l j hlj ((hl l kind o).1.mp hm))

/-- TP4 thm:main (1)–(5) [MP:146–178], with the NNGP recursion on the readout-only face. -/
theorem classification (p : AbcParam (k + 1)) (d : ℕ) [NeZero d] :
    ∀ᶠ φ in paperActivations, let N := model p d φ
      Stable N → Nontrivial N → LayerClassification N ∧ (KernelRegime N ↔ 0 < p.r) ∧
      (p.r = 0 → (∀ ξ, AtLimit (initialLogit N ξ) 0) ∧ ∀ u t ξ, ∃ a, AtLimit (logits N u t ξ) a) ∧
      (0 < p.r → 1 < p.initCost (Fin.last _) + p.r → p.stepCost (Fin.last _) = 1 → KernelDynamics N (featureCov φ (k+1))) := by
  by_cases hc : p.Pseudostable ∧ 1/2 < p.initCost (Fin.last _)
  · filter_upwards [smooth_paper, layer_modes p d hc.1 hc.2, kernel_regime_iff p d] with φ hφ hl hK
    exact fun s nt => ⟨classify_prefixes _ hc.1 hl, hK s nt,
      fun hr => deterministic_of_zero_r (model p d φ) hφ hc.1 hr,
      fun hr hh ho => readout_only_kernel (model p d φ) hφ hc.1 hr hh ho⟩
  · filter_upwards [stability_iff p d] with φ h
    exact fun s _ => (hc (h.1 s)).elim

/-- TP4 Thm 3.6 on the last-layer feature and feature kernel [TP4:720–732, thm:featurelearningMain]. -/
theorem feature_learning_iff (p : AbcParam (k + 1)) (d : ℕ) [NeZero d] :
    ∀ᶠ φ in paperActivations, let N := model p d φ
      Stable N → Nontrivial N →
      (Moves N .post .displacement (Fin.last k) ↔ p.r = 0) ∧
      (Moves N .post .kernel (Fin.last k) ↔ p.r = 0) := by
  filter_upwards [classification p d] with φ h
  exact fun s nt => ⟨((h s nt).1.moving _ _).2, ((h s nt).1.moving _ _).2⟩

/-- TP4 Cor 3.9 gives exclusive alternatives for the executed logits and features [TP4:766–768, cor:dichotomyMain]. -/
theorem dynamical_dichotomy (p : AbcParam (k + 1)) (d : ℕ) [NeZero d] :
    ∀ᶠ φ in paperActivations, let N := model p d φ
      Stable N → Nontrivial N →
      (Moves N .post .displacement (Fin.last k) ∨ KernelRegime N) ∧
      ¬ (Moves N .post .displacement (Fin.last k) ∧ KernelRegime N) := by
  filter_upwards [feature_learning_iff p d, kernel_regime_iff p d, stability_iff p d] with φ h₁ h₂ h₃
  intro _ s nt
  rw [(h₁ s nt).1, h₂ s nt]
  have modes := exponent_dichotomy (h₃.1 s).1.2.1
  exact ⟨modes.imp And.left And.left, fun h => (ne_of_gt h.2) h.1⟩

/-- TP4 Cor 3.10 excludes a surviving initialization GP under feature learning [TP4:775–777, cor:FLnoGP]. -/
theorem feature_learning_zero_init (p : AbcParam (k + 1)) (d : ℕ) [NeZero d] :
    ∀ᶠ φ in paperActivations, let N := model p d φ
      Stable N → Nontrivial N → Moves N .post .displacement (Fin.last k) →
      ∀ ξ, AtLimit (initialLogit N ξ) 0 := by
  filter_upwards [classification p d] with φ h
  intro _ s nt hmove
  have H := h s nt
  exact (H.2.2.1 ((H.1.moving _ _).2.1 hmove)).1

-- MP:781 says “then for all $\xi\in\isp$, $\mathring f_t(\xi) \asto 0$”; here s=q=r=1 and the slope is one.
/-- The converse of thm:main (4) fails on a nontrivial readout-only face [MP:172–178, 780–787]. -/
theorem deterministic_positive_r_example :
    let p : AbcParam 1 := ⟨Fin.lastCases (motive := fun _ => ℝ) (1/2) (fun _ => 0), Fin.lastCases (motive := fun _ => ℝ) (1/2) (fun _ => 0), 0⟩
    let N := model p 1 Real.tanh
    0 < p.r ∧ p.ReadoutMaxUpdate ∧ 1 < p.initCost (Fin.last 1) + p.r ∧
      Stable N ∧ Nontrivial N ∧ KernelDynamics N (featureCov Real.tanh 1) ∧
      (∀ ξ, AtLimit (initialLogit N ξ) 0) ∧ (∀ u t ξ, ∃ a, AtLimit (logits N u t ξ) a) ∧
      ∃ a, a ≠ 0 ∧ AtLimit (logits N (probe (1 : Input 1) 1) 1 1) a := by
  sorry

end TensorEngine.TP4Class.Analytic
