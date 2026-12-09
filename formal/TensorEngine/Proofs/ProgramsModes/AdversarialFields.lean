import TensorEngine.Proofs.ProgramsAS.Coupling
import TensorEngine.Proofs.ProgramsModes.RowLimits
import TensorEngine.Proofs.VardimRate.BalancedTracking
import TensorEngine.Proofs.VardimRate.SharedWitness

/-! P444 Prop T2.CE: a.s. convergence does not give a.s. convergence of conditional means given varying two-atom
    fields once complete convergence fails, even under P72's shared-innovation coupling. -/

open MeasureTheory Filter Topology ProbabilityTheory
open scoped ENNReal

noncomputable section

namespace TensorEngine.ProgramsModes

/-- On a measurable set D, the conditional expectation given `generateFrom {D}` equals the average over D a.e. -/
private lemma condExp_generateFrom_singleton_ae {Ω : Type*} [mΩ : MeasurableSpace Ω] (P : Measure Ω)
    [IsProbabilityMeasure P] {D : Set Ω} (hD : MeasurableSet D) {f : Ω → ℝ} (hf : Integrable f P) :
    ∀ᵐ ω ∂P, ω ∈ D → condExp (MeasurableSpace.generateFrom {D}) P f ω = (∫ x in D, f x ∂P) / P.real D := by
  classical
  let mD : MeasurableSpace Ω := MeasurableSpace.generateFrom {D}
  have hmD : mD ≤ mΩ := MeasurableSpace.generateFrom_singleton_le hD
  have hD_mD : MeasurableSet[mD] D := MeasurableSpace.measurableSet_generateFrom (Set.mem_singleton D)
  let c₁ : ℝ := (∫ x in D, f x ∂P) / P.real D
  let c₂ : ℝ := (∫ x in Dᶜ, f x ∂P) / P.real Dᶜ
  let g : Ω → ℝ := fun ω => if ω ∈ D then c₁ else c₂
  have hgmD : StronglyMeasurable[mD] g :=
    StronglyMeasurable.ite hD_mD stronglyMeasurable_const stronglyMeasurable_const
  have hgi : Integrable g P := by
    have hge : g = D.indicator (fun _ => c₁) + Dᶜ.indicator (fun _ => c₂) := by
      funext ω
      by_cases hω : ω ∈ D
      · simp only [g, Pi.add_apply, ite_eq_left hω, Set.indicator_of_mem hω,
          Set.indicator_of_notMem (show ω ∉ Dᶜ from fun h => h hω), add_zero]
      · simp only [g, Pi.add_apply, ite_eq_right hω, Set.indicator_of_notMem hω,
          Set.indicator_of_mem (show ω ∈ Dᶜ from hω), zero_add]
    rw [hge]
    exact ((integrable_const c₁).indicator hD).add ((integrable_const c₂).indicator hD.compl)
  have hpart (s : Set Ω) (hs : MeasurableSet[mΩ] s) (c : ℝ) (hc : c = (∫ x in s, f x ∂P) / P.real s)
      (hgs : ∀ x ∈ s, g x = c) : ∫ x in s, g x ∂P = ∫ x in s, f x ∂P := by
    rw [setIntegral_congr_fun hs hgs, setIntegral_const, smul_eq_mul, hc]
    by_cases h0 : P.real s = 0
    · have hs0 : P s = 0 := (measureReal_eq_zero_iff (measure_ne_top P s)).1 h0
      rw [h0, zero_mul, setIntegral_measure_zero f hs0]
    · exact mul_div_cancel₀ _ h0
  have hD_eq : ∫ x in D, g x ∂P = ∫ x in D, f x ∂P :=
    hpart D hD c₁ rfl fun _ hx => ite_eq_left hx
  have hDc_eq : ∫ x in Dᶜ, g x ∂P = ∫ x in Dᶜ, f x ∂P :=
    hpart Dᶜ hD.compl c₂ rfl fun _ hx => ite_eq_right hx
  have hae : g =ᵐ[P] condExp mD P f := by
    refine ae_eq_condExp_of_forall_setIntegral_eq hmD hf (fun s _ _ => hgi.integrableOn) ?_
      hgmD.aestronglyMeasurable
    intro s hs _
    rcases measurableSet_generateFrom_singleton_iff.1 hs with rfl | rfl | rfl | rfl
    · simp only [setIntegral_empty]
    · exact hD_eq
    · exact hDc_eq
    · rw [setIntegral_univ, setIntegral_univ, ← integral_add_compl hD hgi, ← integral_add_compl hD hf,
        hD_eq, hDc_eq]
  filter_upwards [hae] with ω hω hωD
  rw [← hω]
  exact ite_eq_left hωD

/-- The cumulative distribution function of an atomless probability measure on ℝ is continuous. -/
private lemma continuous_cdf_of_nullSingleton (μ : Measure ℝ) [IsProbabilityMeasure μ] [NullSingletonClass μ] :
    Continuous (cdf μ) := by
  have hleft (x : ℝ) : Function.leftLim (cdf μ) x = cdf μ x := by
    have h0 : ENNReal.ofReal (cdf μ x - Function.leftLim (cdf μ) x) = 0 := by
      rw [← (cdf μ).measure_singleton x, measure_cdf μ, MeasureTheory.measure_singleton]
    exact le_antisymm ((cdf μ).mono.leftLim_le le_rfl) (sub_nonpos.1 (ENNReal.ofReal_eq_zero.1 h0))
  refine continuous_iff_continuousAt.2 fun x => ?_
  exact (cdf μ).mono.continuousAt_iff_leftLim_eq_rightLim.2 ((hleft x).trans ((cdf μ).rightLim_eq x).symm)

/-- Under an atomless probability measure on ℝ, the preimage of [a, b] under the cdf has measure at most b - a. -/
private lemma measureReal_cdf_preimage_Icc_le (μ : Measure ℝ) [IsProbabilityMeasure μ] [NullSingletonClass μ]
    {a b : ℝ} (hab : a ≤ b) : μ.real ((cdf μ) ⁻¹' Set.Icc a b) ≤ b - a := by
  let F := cdf μ
  let S : Set ℝ := F ⁻¹' Set.Icc a b
  have hF_cont : Continuous F := continuous_cdf_of_nullSingleton μ
  have hleft (x : ℝ) : Function.leftLim F x = F x := by
    have h0 : ENNReal.ofReal (F x - Function.leftLim F x) = 0 := by
      rw [← F.measure_singleton x, measure_cdf μ, MeasureTheory.measure_singleton]
    exact le_antisymm (F.mono.leftLim_le le_rfl) (sub_nonpos.1 (ENNReal.ofReal_eq_zero.1 h0))
  have hS_closed : IsClosed S := isClosed_Icc.preimage hF_cont
  rcases S.eq_empty_or_nonempty with hS | ⟨x₀, hx₀⟩
  · change μ.real S ≤ b - a
    rw [hS, measureReal_empty]
    exact sub_nonneg.2 hab
  · let T (n : ℕ) : Set ℝ := S ∩ Set.Icc (x₀ - (n : ℝ)) (x₀ + (n : ℝ))
    have hT_mono : Monotone T := fun m n hmn x hx => by
      have hmnR : (m : ℝ) ≤ (n : ℝ) := Nat.cast_le.2 hmn
      exact ⟨hx.1, by linarith [hx.2.1], by linarith [hx.2.2]⟩
    have hS_eq : S = ⋃ n : ℕ, T n := by
      refine Set.Subset.antisymm (fun x hx => ?_) (Set.iUnion_subset fun n => Set.inter_subset_left)
      obtain ⟨n, hn⟩ := exists_nat_ge |x - x₀|
      refine Set.mem_iUnion.2 ⟨n, hx, ?_, ?_⟩
      · linarith [(abs_le.1 hn).1]
      · linarith [(abs_le.1 hn).2]
    have hT_le (n : ℕ) : μ (T n) ≤ ENNReal.ofReal (b - a) := by
      have hne_n : (T n).Nonempty := ⟨x₀, hx₀, by linarith [Nat.cast_nonneg (α := ℝ) n],
        by linarith [Nat.cast_nonneg (α := ℝ) n]⟩
      have hbddL : BddBelow (T n) := ⟨x₀ - n, fun x hx => hx.2.1⟩
      have hbddU : BddAbove (T n) := ⟨x₀ + n, fun x hx => hx.2.2⟩
      have hcl_n : IsClosed (T n) := hS_closed.inter isClosed_Icc
      let l := sInf (T n)
      let r := sSup (T n)
      have hl : l ∈ T n := hcl_n.csInf_mem hne_n hbddL
      have hr : r ∈ T n := hcl_n.csSup_mem hne_n hbddU
      have hsub : T n ⊆ Set.Icc l r := fun x hx => ⟨csInf_le hbddL hx, le_csSup hbddU hx⟩
      calc
        μ (T n) ≤ μ (Set.Icc l r) := measure_mono hsub
        _ = F.measure (Set.Icc l r) := by rw [measure_cdf μ]
        _ = ENNReal.ofReal (F r - F l) := by rw [F.measure_Icc l r, hleft l]
        _ ≤ ENNReal.ofReal (b - a) := ENNReal.ofReal_le_ofReal (by linarith [hl.1.1, hr.1.2])
    have hμS : μ S ≤ ENNReal.ofReal (b - a) := by
      rw [hS_eq, hT_mono.measure_iUnion]
      exact iSup_le hT_le
    exact ENNReal.toReal_le_of_le_ofReal (sub_nonneg.2 hab) hμS

/-- The wrapped arc `{u | Int.fract (u - s) < w}` has preimage probability at most `w` under `cdf (P.map Y) ∘ Y`. -/
private lemma measureReal_fract_arc_le {Ω : Type*} [MeasurableSpace Ω] (P : Measure Ω)
    [IsProbabilityMeasure P] {Y : Ω → ℝ} (hY : Measurable Y) [NullSingletonClass (P.map Y)]
    (s : ℝ) {w : ℝ} (hw : 0 ≤ w) :
    P.real {ω | Int.fract (cdf (P.map Y) (Y ω) - s) < w} ≤ w := by
  have : IsProbabilityMeasure (P.map Y) := (Measure.isProbabilityMeasure_map_iff hY.aemeasurable).2 inferInstance
  let F := cdf (P.map Y)
  have hF_cont : Continuous F := continuous_cdf_of_nullSingleton (P.map Y)
  have hIcc (a b : ℝ) (hab : a ≤ b) : P.real {ω | a ≤ F (Y ω) ∧ F (Y ω) ≤ b} ≤ b - a := by
    have hm : MeasurableSet (F ⁻¹' Set.Icc a b) := (isClosed_Icc.preimage hF_cont).measurableSet
    change P.real (Y ⁻¹' (F ⁻¹' Set.Icc a b)) ≤ b - a
    rw [← map_measureReal_apply hY hm]
    exact measureReal_cdf_preimage_Icc_le (P.map Y) hab
  by_cases hw1 : 1 ≤ w
  · refine (measureReal_mono (Set.subset_univ _) (measure_ne_top P _)).trans ?_
    rw [probReal_univ]
    exact hw1
  push Not at hw1
  let s₀ : ℝ := Int.fract s
  have hs₀_lo : 0 ≤ s₀ := Int.fract_nonneg s
  have hs₀_hi : s₀ < 1 := Int.fract_lt_one s
  have hfract (u : ℝ) : Int.fract (u - s) = Int.fract (u - s₀) := by
    have h : u - s = (u - s₀) - ((⌊s⌋ : ℤ) : ℝ) := by
      dsimp only [s₀]
      rw [Int.fract]
      ring
    rw [h, Int.fract_sub_intCast]
  have hlt_s₀ {u : ℝ} (hu0 : 0 ≤ u) (hus : u < s₀) : Int.fract (u - s₀) = u - s₀ + 1 := by
    have hfl : ⌊u - s₀⌋ = -1 := by
      refine Int.floor_eq_iff.2 ⟨?_, ?_⟩
      · push_cast
        linarith
      · push_cast
        linarith
    rw [Int.fract, hfl]
    push_cast
    ring
  have hge_s₀ {u : ℝ} (hus : s₀ ≤ u) (hu1 : u < 1) : Int.fract (u - s₀) = u - s₀ :=
    Int.fract_eq_self.2 ⟨by linarith, by linarith⟩
  by_cases hwrap : s₀ + w ≤ 1
  · have hsub : {ω | Int.fract (F (Y ω) - s) < w} ⊆
        {ω | s₀ ≤ F (Y ω) ∧ F (Y ω) ≤ s₀ + w} ∪ {ω | 1 ≤ F (Y ω) ∧ F (Y ω) ≤ 1} := by
      intro ω hω
      change Int.fract (F (Y ω) - s) < w at hω
      rw [hfract] at hω
      have h0 : 0 ≤ F (Y ω) := cdf_nonneg (P.map Y) (Y ω)
      have h1 : F (Y ω) ≤ 1 := cdf_le_one (P.map Y) (Y ω)
      by_cases heq1 : F (Y ω) = 1
      · exact Or.inr ⟨heq1.ge, heq1.le⟩
      · have hlt1 : F (Y ω) < 1 := lt_of_le_of_ne h1 heq1
        by_cases hcmp : F (Y ω) < s₀
        · rw [hlt_s₀ h0 hcmp] at hω
          linarith
        · push Not at hcmp
          rw [hge_s₀ hcmp hlt1] at hω
          exact Or.inl ⟨hcmp, by linarith⟩
    calc
      P.real {ω | Int.fract (F (Y ω) - s) < w}
          ≤ P.real ({ω | s₀ ≤ F (Y ω) ∧ F (Y ω) ≤ s₀ + w} ∪ {ω | 1 ≤ F (Y ω) ∧ F (Y ω) ≤ 1}) :=
            measureReal_mono hsub (measure_ne_top P _)
      _ ≤ P.real {ω | s₀ ≤ F (Y ω) ∧ F (Y ω) ≤ s₀ + w} + P.real {ω | 1 ≤ F (Y ω) ∧ F (Y ω) ≤ 1} :=
            measureReal_union_le _ _
      _ ≤ (s₀ + w - s₀) + (1 - 1) := add_le_add (hIcc s₀ (s₀ + w) (by linarith)) (hIcc 1 1 le_rfl)
      _ = w := by ring
  · push Not at hwrap
    have hsub : {ω | Int.fract (F (Y ω) - s) < w} ⊆
        {ω | 0 ≤ F (Y ω) ∧ F (Y ω) ≤ s₀ + w - 1} ∪ {ω | s₀ ≤ F (Y ω) ∧ F (Y ω) ≤ 1} := by
      intro ω hω
      change Int.fract (F (Y ω) - s) < w at hω
      rw [hfract] at hω
      have h0 : 0 ≤ F (Y ω) := cdf_nonneg (P.map Y) (Y ω)
      have h1 : F (Y ω) ≤ 1 := cdf_le_one (P.map Y) (Y ω)
      by_cases hcmp : F (Y ω) < s₀
      · rw [hlt_s₀ h0 hcmp] at hω
        exact Or.inl ⟨h0, by linarith⟩
      · push Not at hcmp
        exact Or.inr ⟨hcmp, h1⟩
    calc
      P.real {ω | Int.fract (F (Y ω) - s) < w}
          ≤ P.real ({ω | 0 ≤ F (Y ω) ∧ F (Y ω) ≤ s₀ + w - 1} ∪ {ω | s₀ ≤ F (Y ω) ∧ F (Y ω) ≤ 1}) :=
            measureReal_mono hsub (measure_ne_top P _)
      _ ≤ P.real {ω | 0 ≤ F (Y ω) ∧ F (Y ω) ≤ s₀ + w - 1} + P.real {ω | s₀ ≤ F (Y ω) ∧ F (Y ω) ≤ 1} :=
            measureReal_union_le _ _
      _ ≤ (s₀ + w - 1 - 0) + (1 - s₀) := add_le_add (hIcc 0 (s₀ + w - 1) (by linarith)) (hIcc s₀ 1 hs₀_hi.le)
      _ = w := by ring

/-- If nonnegative steps have unbounded partial sums, their wrapped arcs cover every real number infinitely often. -/
private lemma frequently_mem_fract_arcs {a : ℕ → ℝ} (ha : ∀ k, 0 ≤ a k)
    (hunbdd : ∀ t : ℝ, ∃ m : ℕ, t < ∑ k ∈ Finset.range m, a k) (u : ℝ) :
    ∃ᶠ m in atTop, Int.fract (u - ∑ k ∈ Finset.range m, a k) < a m := by
  classical
  let S (m : ℕ) : ℝ := ∑ k ∈ Finset.range m, a k
  have hS_mono : Monotone S := fun m n hmn =>
    Finset.sum_le_sum_of_subset_of_nonneg (Finset.range_mono hmn) fun k _ _ => ha k
  rw [Filter.frequently_atTop]
  intro N
  let n : ℤ := ⌊S N - u⌋ + 1
  let t : ℝ := u + (n : ℝ)
  have hSNt : S N < t := by
    have hlt : S N - u < (⌊S N - u⌋ : ℝ) + 1 := Int.lt_floor_add_one (S N - u)
    have hn : (n : ℝ) = (⌊S N - u⌋ : ℝ) + 1 := by
      dsimp only [n]
      push_cast
      rfl
    dsimp only [t]
    linarith
  have hex : ∃ k : ℕ, t < S k := hunbdd t
  let M : ℕ := Nat.find hex
  have hM : t < S M := Nat.find_spec hex
  have hNM : N < M := by
    by_contra hle
    have hMN : M ≤ N := not_lt.1 hle
    linarith [hS_mono hMN]
  have hmN : N ≤ M - 1 := by omega
  have hmM : (M - 1) + 1 = M := by omega
  have hm_lt : M - 1 < M := by omega
  have hSm : S (M - 1) ≤ t := not_lt.1 (Nat.find_min hex hm_lt)
  have hSm1 : t < S (M - 1) + a (M - 1) := by
    have hsucc : S ((M - 1) + 1) = S (M - 1) + a (M - 1) := Finset.sum_range_succ a (M - 1)
    rw [← hsucc, hmM]
    exact hM
  refine ⟨M - 1, hmN, ?_⟩
  have hshift : Int.fract (u - S (M - 1)) = Int.fract (t - S (M - 1)) := by
    have heq : t - S (M - 1) = (u - S (M - 1)) + (n : ℝ) := by
      dsimp only [t]
      ring
    rw [heq, Int.fract_add_intCast]
  change Int.fract (u - S (M - 1)) < a (M - 1)
  rw [hshift]
  by_cases ha1 : 1 ≤ a (M - 1)
  · exact (Int.fract_lt_one (t - S (M - 1))).trans_le ha1
  · push Not at ha1
    rw [Int.fract_eq_self.2 ⟨by linarith, by linarith⟩]
    linarith

/-- Upper-tail case of `exists_twoAtom_fields_frequently_far`: divergence of upper deviations yields adversarial fields. -/
private lemma exists_twoAtom_fields_frequently_upper {Ω : Type*} [MeasurableSpace Ω] (P : Measure Ω)
    [IsProbabilityMeasure P] {X : ℕ → Ω → ℝ} (hXm : ∀ m, Measurable (X m)) (hX : ∀ m, Integrable (X m) P)
    {ℓ ε : ℝ} (hε : 0 < ε) (has : ∀ᵐ ω ∂P, Tendsto (fun m => X m ω) atTop (𝓝 ℓ))
    (hdiv : ∑' m, P {ω | ε ≤ X m ω - ℓ} = ∞) {Y : Ω → ℝ} (hY : Measurable Y) [NullSingletonClass (P.map Y)] :
    ∃ D : ℕ → Set Ω, (∀ m, MeasurableSet (D m)) ∧
      ∀ᵐ ω ∂P, ∃ᶠ m in atTop, ε / 6 ≤ |condExp (MeasurableSpace.generateFrom {D m}) P (X m) ω - ℓ| := by
  have : IsProbabilityMeasure (P.map Y) := (Measure.isProbabilityMeasure_map_iff hY.aemeasurable).2 inferInstance
  let F := cdf (P.map Y)
  have hV_meas : Measurable (fun ω => F (Y ω)) := (continuous_cdf_of_nullSingleton (P.map Y)).measurable.comp hY
  let A (m : ℕ) : Set Ω := {ω | ε ≤ X m ω - ℓ}
  have hAm (m : ℕ) : MeasurableSet (A m) := measurableSet_le measurable_const ((hXm m).sub_const ℓ)
  let p (m : ℕ) : ℝ := P.real (A m)
  have hp_nonneg (m : ℕ) : 0 ≤ p m := measureReal_nonneg
  let S (m : ℕ) : ℝ := ∑ k ∈ Finset.range m, 2 * p k
  let J (m : ℕ) : Set Ω := {ω | Int.fract (F (Y ω) - S m) < 2 * p m}
  have hJm (m : ℕ) : MeasurableSet (J m) :=
    measurableSet_lt (measurable_fract.comp (hV_meas.sub_const (S m))) measurable_const
  let B (m : ℕ) : Set Ω := J m ∩ {ω | -ε / 4 ≤ X m ω - ℓ}
  have hBm (m : ℕ) : MeasurableSet (B m) :=
    (hJm m).inter (measurableSet_le measurable_const ((hXm m).sub_const ℓ))
  let D (m : ℕ) : Set Ω := A m ∪ B m
  have hDm (m : ℕ) : MeasurableSet (D m) := (hAm m).union (hBm m)
  refine ⟨D, hDm, ?_⟩
  -- Unboundedness of partial sums 2 p_k follows from divergence of Σ P(A_k).
  have hSunbdd : ∀ t : ℝ, ∃ m : ℕ, t < S m := by
    intro t
    by_contra hle
    push Not at hle
    have htop : (∑' k, P (A k)) ≤ ENNReal.ofReal (max t 0) := by
      rw [ENNReal.tsum_eq_iSup_nat]
      refine iSup_le fun m => ?_
      have hsum_eq : ∑ k ∈ Finset.range m, P (A k) = ENNReal.ofReal (∑ k ∈ Finset.range m, p k) := by
        rw [ENNReal.ofReal_sum_of_nonneg (fun k _ => measureReal_nonneg)]
        exact Finset.sum_congr rfl fun k _ => (ofReal_measureReal (measure_ne_top P (A k))).symm
      rw [hsum_eq]
      refine ENNReal.ofReal_le_ofReal ?_
      have h2 : ∑ k ∈ Finset.range m, p k ≤ S m :=
        Finset.sum_le_sum fun k _ => by linarith [hp_nonneg k]
      exact h2.trans ((hle m).trans (le_max_left t 0))
    dsimp only [A] at htop
    rw [hdiv] at htop
    exact ENNReal.ofReal_ne_top (top_le_iff.1 htop)
  -- On each D m, the conditional expectation exceeds ℓ + ε / 6 a.e.
  have hcond (m : ℕ) : ∀ᵐ ω ∂P, ω ∈ D m →
      ε / 6 ≤ condExp (MeasurableSpace.generateFrom {D m}) P (X m) ω - ℓ := by
    by_cases hD0 : P.real (D m) = 0
    · have h0 : P (D m) = 0 := (measureReal_eq_zero_iff (measure_ne_top P (D m))).1 hD0
      filter_upwards [measure_eq_zero_iff_ae_notMem.1 h0] with ω hω hmem
      exact absurd hmem hω
    · have hDpos : 0 < P.real (D m) := lt_of_le_of_ne measureReal_nonneg (Ne.symm hD0)
      have hJle : P.real (J m) ≤ 2 * p m :=
        measureReal_fract_arc_le P hY (S m) (by linarith [hp_nonneg m])
      have hBdiff_le : P.real (B m \ A m) ≤ 2 * p m :=
        (measureReal_mono (Set.sdiff_subset.trans Set.inter_subset_left) (measure_ne_top P (J m))).trans hJle
      have hDle : P.real (D m) ≤ 3 * p m := by
        have h1 : P.real (D m) ≤ p m + P.real (B m) := measureReal_union_le (A m) (B m)
        have h2 : P.real (B m) ≤ P.real (J m) :=
          measureReal_mono Set.inter_subset_left (measure_ne_top P (J m))
        linarith
      have hZint : Integrable (fun ω => X m ω - ℓ) P := (hX m).sub (integrable_const ℓ)
      have hdisj : Disjoint (A m) (B m \ A m) := Set.disjoint_left.2 fun _ hA hB => hB.2 hA
      have hDsplit : D m = A m ∪ (B m \ A m) := by
        ext ω
        by_cases hω : ω ∈ A m
        · simp [D, hω]
        · simp [D, hω]
      have hInt_ge : ε / 2 * p m ≤ ∫ ω in D m, (X m ω - ℓ) ∂P := by
        rw [hDsplit, setIntegral_union hdisj ((hBm m).diff (hAm m)) hZint.integrableOn hZint.integrableOn]
        have h1 : p m * ε ≤ ∫ ω in A m, (X m ω - ℓ) ∂P := calc
          p m * ε = ∫ _ in A m, ε ∂P := by rw [setIntegral_const, smul_eq_mul]
          _ ≤ ∫ ω in A m, (X m ω - ℓ) ∂P :=
            setIntegral_mono_on (integrable_const ε).integrableOn hZint.integrableOn (hAm m) fun _ hω => hω
        have h2 : P.real (B m \ A m) * (-ε / 4) ≤ ∫ ω in B m \ A m, (X m ω - ℓ) ∂P := calc
          P.real (B m \ A m) * (-ε / 4) = ∫ _ in B m \ A m, (-ε / 4) ∂P := by
            rw [setIntegral_const, smul_eq_mul]
          _ ≤ ∫ ω in B m \ A m, (X m ω - ℓ) ∂P :=
            setIntegral_mono_on (integrable_const (-ε / 4)).integrableOn hZint.integrableOn
              ((hBm m).diff (hAm m)) fun _ hω => hω.1.2
        have h3 : 2 * p m * (-ε / 4) ≤ P.real (B m \ A m) * (-ε / 4) :=
          mul_le_mul_of_nonpos_right hBdiff_le (by linarith)
        calc
          ε / 2 * p m = p m * ε + 2 * p m * (-ε / 4) := by ring
          _ ≤ (∫ ω in A m, (X m ω - ℓ) ∂P) + ∫ ω in B m \ A m, (X m ω - ℓ) ∂P :=
            add_le_add h1 (h3.trans h2)
      have hInt_sub : ∫ ω in D m, (X m ω - ℓ) ∂P = (∫ ω in D m, X m ω ∂P) - P.real (D m) * ℓ := by
        rw [integral_sub (hX m).integrableOn (integrable_const ℓ).integrableOn, setIntegral_const, smul_eq_mul]
      have havg : ε / 6 ≤ (∫ ω in D m, X m ω ∂P) / P.real (D m) - ℓ := by
        have hstep : ε / 6 * P.real (D m) ≤ ε / 2 * p m := calc
          ε / 6 * P.real (D m) ≤ ε / 6 * (3 * p m) := mul_le_mul_of_nonneg_left hDle (by positivity)
          _ = ε / 2 * p m := by ring
        have hmul : (ε / 6 + ℓ) * P.real (D m) ≤ ∫ ω in D m, X m ω ∂P := by
          rw [add_mul, mul_comm ℓ]
          linarith [hstep, hInt_ge, hInt_sub]
        rw [le_sub_iff_add_le, le_div_iff₀ hDpos]
        exact hmul
      filter_upwards [condExp_generateFrom_singleton_ae P (hDm m) (hX m)] with ω hω hmem
      rw [hω hmem]
      exact havg
  -- Combine a.e. conditional bounds with a.s. lower tail and typewriter coverage.
  filter_upwards [ae_all_iff.2 hcond, has] with ω hω hlim
  have hfreqJ : ∃ᶠ m in atTop, ω ∈ J m :=
    frequently_mem_fract_arcs (a := fun k => 2 * p k)
      (fun k => by linarith [hp_nonneg k]) hSunbdd (F (Y ω))
  have hev : ∀ᶠ m in atTop, -ε / 4 ≤ X m ω - ℓ := by
    filter_upwards [Metric.tendsto_nhds.1 hlim (ε / 4) (by positivity)] with m hm
    rw [Real.dist_eq] at hm
    linarith [(abs_lt.1 hm).1]
  refine (hfreqJ.and_eventually hev).mono fun m hm => ?_
  have hmem : ω ∈ D m := Or.inr hm
  exact (hω m hmem).trans (le_abs_self _)

/-- B's typewriter: if `X m → ℓ` a.s. but `Σ P(|X m - ℓ| ≥ ε) = ∞`, fields generated by one set each keep the
    conditional means ε/6 away from ℓ infinitely often, a.s. The sets are cut from a real variable with an atomless
    law. -/
theorem exists_twoAtom_fields_frequently_far {Ω : Type*} [MeasurableSpace Ω] (P : Measure Ω)
    [IsProbabilityMeasure P] {X : ℕ → Ω → ℝ} (hXm : ∀ m, Measurable (X m)) (hX : ∀ m, Integrable (X m) P)
    {ℓ ε : ℝ} (hε : 0 < ε) (has : ∀ᵐ ω ∂P, Tendsto (fun m => X m ω) atTop (𝓝 ℓ))
    (hdiv : ∑' m, P {ω | ε ≤ |X m ω - ℓ|} = ∞) {Y : Ω → ℝ} (hY : Measurable Y) [NullSingletonClass (P.map Y)] :
    ∃ D : ℕ → Set Ω, (∀ m, MeasurableSet (D m)) ∧
      ∀ᵐ ω ∂P, ∃ᶠ m in atTop, ε / 6 ≤ |condExp (MeasurableSpace.generateFrom {D m}) P (X m) ω - ℓ| := by
  have hle (m : ℕ) : P {ω | ε ≤ |X m ω - ℓ|} ≤
      P {ω | ε ≤ X m ω - ℓ} + P {ω | ε ≤ (-X m ω) - (-ℓ)} := by
    have hsub : {ω | ε ≤ |X m ω - ℓ|} ⊆ {ω | ε ≤ X m ω - ℓ} ∪ {ω | ε ≤ (-X m ω) - (-ℓ)} := by
      intro ω hω
      change ε ≤ |X m ω - ℓ| at hω
      rcases le_total 0 (X m ω - ℓ) with h | h
      · rw [abs_of_nonneg h] at hω
        exact Or.inl hω
      · rw [abs_of_nonpos h] at hω
        exact Or.inr (show ε ≤ -X m ω - -ℓ by linarith)
    exact (measure_mono hsub).trans (measure_union_le _ _)
  have hsum : (∑' m, P {ω | ε ≤ X m ω - ℓ}) + (∑' m, P {ω | ε ≤ (-X m ω) - (-ℓ)}) = ∞ := by
    rw [← ENNReal.tsum_add]
    refine top_le_iff.1 ?_
    rw [← hdiv]
    exact ENNReal.tsum_le_tsum hle
  rcases ENNReal.add_eq_top.1 hsum with hpos | hneg
  · exact exists_twoAtom_fields_frequently_upper P hXm hX hε has hpos hY
  · obtain ⟨D, hDm, hfreq⟩ := exists_twoAtom_fields_frequently_upper P (X := fun m ω => -X m ω)
      (fun m => (hXm m).neg) (fun m => (hX m).neg) hε (has.mono fun _ hω => hω.neg) hneg hY
    refine ⟨D, hDm, ?_⟩
    have hce (m : ℕ) : condExp (MeasurableSpace.generateFrom {D m}) P (fun ω => -X m ω) =ᵐ[P]
        fun ω => -condExp (MeasurableSpace.generateFrom {D m}) P (X m) ω :=
      condExp_neg (X m) (MeasurableSpace.generateFrom {D m})
    filter_upwards [hfreq, ae_all_iff.2 hce] with ω hω hneg_eq
    refine hω.mono fun m hm => ?_
    rw [hneg_eq m] at hm
    have heq : -condExp (MeasurableSpace.generateFrom {D m}) P (X m) ω - -ℓ =
        -(condExp (MeasurableSpace.generateFrom {D m}) P (X m) ω - ℓ) := by ring
    rw [heq, abs_neg] at hm
    exact hm

open VardimReal VardimRate

/-- Both classes at width ⌊log(k + 3)⌋: a balanced ratio schedule (ρ = 1, w_k = ⌊log(k + 3)⌋) with Σ w⁻ˢ = ∞. -/
def logProfile (k : ℕ) (_ : Bool) : ℕ := ⌊Real.log (↑(k + 3) : ℝ)⌋₊

/-- Every width of `logProfile` is positive. -/
private lemma logProfile_pos (k : ℕ) (b : Bool) : 0 < logProfile k b :=
  slowMinProfile_pos k true

/-- The inverse-power series of `logProfile` diverges at every natural exponent `s`. -/
private lemma logProfile_not_summable (s : ℕ) :
    ¬ Summable fun k => ((logProfile k true : ℝ))⁻¹ ^ s := by
  intro hsum
  have hfact : (0 : ℝ) < (s.factorial : ℝ) := Nat.cast_pos.2 (Nat.factorial_pos s)
  have hscaled : Summable fun k : ℕ => (s.factorial : ℝ)⁻¹ / ((k + 3 : ℕ) : ℝ) := by
    refine Summable.of_nonneg_of_le (fun k => by positivity) (fun k => ?_) hsum
    let m : ℝ := (k + 3 : ℕ)
    have hm₁ : 1 ≤ m := Nat.one_le_cast.2 (show 1 ≤ k + 3 by omega)
    have hm0 : 0 < m := zero_lt_one.trans_le hm₁
    have hd_pos : 0 < (logProfile k true : ℝ) := Nat.cast_pos.2 (logProfile_pos k true)
    have hd_le : (logProfile k true : ℝ) ≤ Real.log m := Nat.floor_le (Real.log_nonneg hm₁)
    have hexp : Real.log m ^ s ≤ (s.factorial : ℝ) * m := by
      have h1 := Real.pow_div_factorial_le_exp _ (Real.log_nonneg hm₁) s
      rw [Real.exp_log hm0, div_le_iff₀ hfact, mul_comm] at h1
      exact h1
    have hpow : (logProfile k true : ℝ) ^ s ≤ (s.factorial : ℝ) * m :=
      (pow_le_pow_left₀ hd_pos.le hd_le s).trans hexp
    rw [inv_pow]
    calc
      (s.factorial : ℝ)⁻¹ / m = 1 / ((s.factorial : ℝ) * m) := by
        rw [div_eq_mul_inv, one_div, mul_inv_rev, mul_comm]
      _ ≤ 1 / ((logProfile k true : ℝ) ^ s) :=
        one_div_le_one_div_of_le (pow_pos hd_pos s) hpow
      _ = ((logProfile k true : ℝ) ^ s)⁻¹ := one_div _
  apply Real.not_summable_one_div_natCast
  apply (summable_nat_add_iff (f := fun n : ℕ => 1 / (n : ℝ)) 3).1
  exact (summable_const_div_iff (f := fun k : ℕ => ((k + 3 : ℕ) : ℝ)) (inv_pos.2 hfact).ne').1 hscaled

/-- At every profile, `slowMinShared n` is measurable on the shared-innovation space. -/
private lemma measurable_slowMinShared (n : Bool → ℕ) : Measurable (slowMinShared n) := by
  obtain ⟨_, ⟨_, _, P⟩, -⟩ := slowMinInputs.encoded_regular slowMinTwoSpec slowMinTwoGate
    slowMin_two_controlled.1 slowMinTwo_gate_pl false (fun _ => 0) (Lψ := 0) (pψ := 0) (Blocks.pl_const 0)
  have havg : Measurable fun H : Fin (slowMinInputs.d + 2) → ℕ → ℝ =>
      empiricalAverage (slowMinInputs.encoded slowMinTwoSpec slowMinTwoGate) n H false
        (slowMinInputs.encodedTest (T := 2) false (fun u => u 2 ^ 2)) :=
    Forward.measurable_empiricalAverage_history _ n false
      (slowMinInputs.measurable_encodedTest false
        ((measurable_pi_apply (2 : Fin (slowMinInputs.d + 2))).pow_const 2))
  have hshared : Measurable (Forward.sharedHistory (slowMinInputs.encoded slowMinTwoSpec slowMinTwoGate) n) :=
    (Forward.measurable_cropped_resampled _ (P.toMeas.measurable_paddedInput n) _).comp
      (Forward.restrictSeeds_measurePreserving n).measurable
  exact havg.comp hshared

/-- At every positive profile, `slowMinShared n` is integrable under the shared-innovation law. -/
private lemma integrable_slowMinShared (n : Bool → ℕ) (hn : ∀ b, 0 < n b) :
    Integrable (slowMinShared n) (Forward.sharedLaw (slowMinInputs.d + 2)) := by
  let Z_avg (W : WIdx slowMinTwoSpec n → ℝ) : ℝ :=
    empiricalAverage slowMinTwoSpec n (execute slowMinTwoSpec n W 2) false (fun u => u 1 ^ 2)
  have hP : PLProgram slowMinTwoSpec 2 1 0 :=
    ⟨zero_le_one, fun _ _ _ _ _ => rfl, reluGramSpec_pl.pl⟩
  have hZ_meas : Measurable Z_avg :=
    (continuous_empiricalAverage slowMinTwoSpec (N := n) hP ((continuous_apply 1).pow 2) false).measurable
  have hexec1 (j : Fin (n true)) (W : WIdx slowMinTwoSpec n → ℝ) :
      execute slowMinTwoSpec n W 1 0 j =
        (1 / Real.sqrt (n false)) * ∑ l : Fin (n false), W ⟨(0 : Fin 2), j, l⟩ := by
    change Programs.eg (Ops.linear (m := n true) (n := n false) (1 / Real.sqrt (n false))
      (fun r l => W ⟨(0 : Fin 2), r, l⟩) (fun _ => (1 : ℝ) * 1)) j = _
    rw [Programs.eg_of_lt, Ops.linear_apply]
    simp only [mul_one]
    rw [mul_comm]
  have hexec2 (i : Fin (n false)) (W : WIdx slowMinTwoSpec n → ℝ) :
      execute slowMinTwoSpec n W 2 1 i =
        (1 / Real.sqrt (n true)) *
          ∑ j : Fin (n true), W ⟨(1 : Fin 2), i, j⟩ * max (execute slowMinTwoSpec n W 1 0 j) 0 := by
    have hoc0 : slowMinTwoSpec.outputClass (0 : Fin 1) = true := rfl
    have hhist (j : Fin (n true)) :
        history slowMinTwoSpec true (execute slowMinTwoSpec n W 1) j 0 = execute slowMinTwoSpec n W 1 0 j :=
      ite_eq_left hoc0
    change Programs.eg (Ops.linear (m := n false) (n := n true) (1 / Real.sqrt (n true))
      (fun r j => W ⟨(1 : Fin 2), r, j⟩)
      (fun j => (1 : ℝ) * max (history slowMinTwoSpec true (execute slowMinTwoSpec n W 1) j 0) 0)) i = _
    rw [Programs.eg_of_lt, Ops.linear_apply]
    simp only [hhist, one_mul]
    rw [mul_comm]
  have hZ_eq (W : WIdx slowMinTwoSpec n → ℝ) :
      Z_avg W = (∑ i : Fin (n false), execute slowMinTwoSpec n W 2 1 i ^ 2) / (n false : ℝ) := by
    have hoc1 : slowMinTwoSpec.outputClass (1 : Fin 2) = false := rfl
    change (∑ i : Fin (n false), history slowMinTwoSpec false (execute slowMinTwoSpec n W 2) i 1 ^ 2) /
      (n false : ℝ) = _
    refine congrArg (· / (n false : ℝ)) (Finset.sum_congr rfl fun i _ => ?_)
    have hhist2 : history slowMinTwoSpec false (execute slowMinTwoSpec n W 2) i 1 =
        execute slowMinTwoSpec n W 2 1 i := ite_eq_left hoc1
    rw [hhist2]
  have hcoord (a : WIdx slowMinTwoSpec n) :
      MemLp (fun W : WIdx slowMinTwoSpec n → ℝ => W a) 4 (law slowMinTwoSpec n) :=
    (memLp_id_gaussianReal' (μ := 0) (v := 1) 4 ENNReal.ofNat_ne_top).comp_measurePreserving
      (measurePreserving_eval (fun _ : WIdx slowMinTwoSpec n => gaussianReal 0 1) a)
  have h1 (j : Fin (n true)) :
      MemLp (fun W : WIdx slowMinTwoSpec n → ℝ => execute slowMinTwoSpec n W 1 0 j) 4 (law slowMinTwoSpec n) := by
    have heq1 : (fun W : WIdx slowMinTwoSpec n → ℝ => execute slowMinTwoSpec n W 1 0 j) =
        fun W => (1 / Real.sqrt (n false)) * ∑ l : Fin (n false), W ⟨(0 : Fin 2), j, l⟩ :=
      funext (hexec1 j)
    rw [heq1]
    exact (memLp_finsetSum Finset.univ fun l _ => hcoord ⟨(0 : Fin 2), j, l⟩).const_mul' (1 / Real.sqrt (n false))
  have hrelu (j : Fin (n true)) :
      MemLp (fun W : WIdx slowMinTwoSpec n → ℝ => max (execute slowMinTwoSpec n W 1 0 j) 0) 4
        (law slowMinTwoSpec n) := by
    refine (h1 j).of_le
      ((continuous_max.comp (continuous_id.prodMk continuous_const)).comp_aestronglyMeasurable
        (h1 j).aestronglyMeasurable) (ae_of_all _ fun W => ?_)
    rw [Real.norm_eq_abs, Real.norm_eq_abs, abs_of_nonneg (le_max_right _ _)]
    exact max_le (le_abs_self _) (abs_nonneg _)
  have : ENNReal.HolderTriple 4 4 2 := ⟨by
    have h4 : (4 : ℝ≥0∞) = 2 * 2 := by norm_num
    rw [h4, ENNReal.mul_inv (Or.inl two_ne_zero) (Or.inl ENNReal.ofNat_ne_top), ← mul_add,
      ENNReal.HolderConjugate.inv_add_inv_eq_one 2 2, mul_one]⟩
  have hprod (i : Fin (n false)) (j : Fin (n true)) :
      MemLp (fun W : WIdx slowMinTwoSpec n → ℝ =>
        W ⟨(1 : Fin 2), i, j⟩ * max (execute slowMinTwoSpec n W 1 0 j) 0) 2 (law slowMinTwoSpec n) :=
    (hcoord ⟨(1 : Fin 2), i, j⟩).fun_mul (hrelu j)
  have h2 (i : Fin (n false)) :
      MemLp (fun W : WIdx slowMinTwoSpec n → ℝ => execute slowMinTwoSpec n W 2 1 i) 2 (law slowMinTwoSpec n) := by
    have heq2 : (fun W : WIdx slowMinTwoSpec n → ℝ => execute slowMinTwoSpec n W 2 1 i) =
        fun W => (1 / Real.sqrt (n true)) *
          ∑ j : Fin (n true), W ⟨(1 : Fin 2), i, j⟩ * max (execute slowMinTwoSpec n W 1 0 j) 0 :=
      funext (hexec2 i)
    rw [heq2]
    exact (memLp_finsetSum Finset.univ fun j _ => hprod i j).const_mul' (1 / Real.sqrt (n true))
  have hZ_int : Integrable Z_avg (law slowMinTwoSpec n) := by
    have heqZ : Z_avg = fun W => (∑ i : Fin (n false), execute slowMinTwoSpec n W 2 1 i ^ 2) / (n false : ℝ) :=
      funext hZ_eq
    rw [heqZ]
    exact (integrable_finsetSum Finset.univ fun i _ => (h2 i).integrable_sq).div_const (n false : ℝ)
  have heq : slowMinInputs.inputAverage slowMinTwoSpec slowMinTwoGate n (T := 2) false (fun u => u 2 ^ 2) =
      Z_avg ∘ Prod.snd := rfl
  have hlaw : (Forward.sharedLaw (slowMinInputs.d + 2)).map (slowMinShared n) =
      (law slowMinTwoSpec n).map Z_avg := by
    rw [vardim_shared_vs_product.2.1 n hn, heq,
      ← Measure.map_map hZ_meas (slowMinInputs.weights_preserving slowMinTwoSpec n).measurable,
      (slowMinInputs.weights_preserving slowMinTwoSpec n).map_eq]
  have hid : IdentDistrib (slowMinShared n) Z_avg
      (Forward.sharedLaw (slowMinInputs.d + 2)) (law slowMinTwoSpec n) :=
    ⟨(measurable_slowMinShared n).aemeasurable, hZ_meas.aemeasurable, hlaw⟩
  exact hid.integrable_iff.2 hZ_int

/-- At every positive profile a deviation of the shared average has the probability of the native one. -/
private lemma shared_deviation_eq (n : Bool → ℕ) (hn : ∀ b, 0 < n b) (ε a : ℝ) :
    Forward.sharedLaw (slowMinInputs.d + 2) {E | ε ≤ |slowMinShared n E - a|} =
      slowMinInputs.inputLaw slowMinTwoSpec n
        {q | ε ≤ |slowMinInputs.inputAverage slowMinTwoSpec slowMinTwoGate n (T := 2) false
          (fun u => u 2 ^ 2) q - a|} := by
  have hP : PLProgram slowMinTwoSpec 2 1 0 :=
    ⟨zero_le_one, fun _ _ _ _ _ => rfl, reluGramSpec_pl.pl⟩
  have havg_meas : Measurable
      (slowMinInputs.inputAverage slowMinTwoSpec slowMinTwoGate n (T := 2) false (fun u => u 2 ^ 2)) :=
    ((continuous_empiricalAverage slowMinTwoSpec (N := n) hP ((continuous_apply 1).pow 2) false).measurable).comp
      measurable_snd
  have hB : MeasurableSet {x : ℝ | ε ≤ |x - a|} :=
    measurableSet_le measurable_const (measurable_id.sub_const a).abs
  have h := congrArg (· {x : ℝ | ε ≤ |x - a|}) (vardim_shared_vs_product.2.1 n hn)
  rwa [Measure.map_apply (measurable_slowMinShared n) hB, Measure.map_apply havg_meas hB] at h

/-- Along `logProfile`, the all-nonpositive hidden event makes the 1/2-deviation series diverge. -/
private lemma slowMinShared_logProfile_diverges :
    ∑' k, Forward.sharedLaw (slowMinInputs.d + 2)
      {E | 1 / 2 ≤ |slowMinShared (logProfile k) E - 1 / 2|} = ∞ := by
  let hidden (n : Bool → ℕ) (q : slowMinInputs.Rows n × (WIdx slowMinTwoSpec n → ℝ)) : Fin (n true) → ℝ :=
    Ops.linear (m := n true) (n := n false) (1 / Real.sqrt (n false))
      (matrix slowMinTwoSpec q.2 (slowMinTwoSpec.mat 0)) (fun _ => 1)
  have hhidden_law (n : Bool → ℕ) (hn : 0 < n false) :
      MeasurePreserving (hidden n) (slowMinInputs.inputLaw slowMinTwoSpec n) (Programs.stdPi (n true)) := by
    let entry (ij : Fin (n true) × Fin (n false)) : WIdx slowMinTwoSpec n :=
      ⟨slowMinTwoSpec.mat 0, ij⟩
    have hread : MeasurePreserving (fun (W : WIdx slowMinTwoSpec n → ℝ) ij => W (entry ij))
        (law slowMinTwoSpec n) (Programs.stdG (Fin (n true) × Fin (n false))) :=
      ⟨measurable_pi_iff.2 fun ij => measurable_pi_apply (entry ij),
        Programs.stdG_map_comp (g := entry) (fun _ _ h => eq_of_heq (Sigma.mk.inj h).2)⟩
    change MeasurePreserving (fun q : slowMinInputs.Rows n × (WIdx slowMinTwoSpec n → ℝ) =>
      Ops.linear (1 / Real.sqrt (n false)) (fun i j => q.2 (entry (i, j))) (fun _ => 1)) _ _
    exact (GaussianInputs.onesBlock_law (n true) (n false) hn).comp
      (hread.comp (slowMinInputs.weights_preserving slowMinTwoSpec n))
  have henergy_zero (n : Bool → ℕ) (q : slowMinInputs.Rows n × (WIdx slowMinTwoSpec n → ℝ))
      (hh : ∀ j, hidden n q j ≤ 0) :
      slowMinInputs.inputAverage slowMinTwoSpec slowMinTwoGate n (T := 2) false (fun u => u 2 ^ 2) q = 0 := by
    let G := slowMinInputs.executeWithInputs slowMinTwoSpec slowMinTwoGate n q.1 q.2
    have hfirst (j : Fin (n true)) : G 1 0 j = hidden n q j := by
      change Programs.eg (Ops.linear (m := n true) (n := n false) (1 / Real.sqrt (n false))
        (matrix slowMinTwoSpec q.2 (slowMinTwoSpec.mat 0)) (fun _ => (1 : ℝ) * 1)) j = _
      simpa only [hidden, one_mul] using (Programs.eg_of_lt (hidden n q) j)
    have hgate (j : Fin (n true)) : slowMinTwoGate 1
        (Fin.append (q.1 true j) (history slowMinTwoSpec true (G 1) j)) = 0 := by
      change max ((Fin.append (q.1 true j) (history slowMinTwoSpec true (G 1) j))
        (Fin.natAdd slowMinInputs.d (0 : Fin 1))) 0 = 0
      rw [Fin.append_right]
      change max (G 1 0 j) 0 = 0
      exact max_eq_right ((hfirst j).trans_le (hh j))
    have hout (i : Fin (n false)) : G 2 1 i = 0 := by
      let W : Fin (n false) → Fin (n true) → ℝ := matrix slowMinTwoSpec q.2 (slowMinTwoSpec.mat 1)
      change Programs.eg (Ops.linear (1 / Real.sqrt (n true)) W (fun j =>
        1 * slowMinTwoGate 1 (Fin.append (q.1 true j) (history slowMinTwoSpec true (G 1) j)))) i = 0
      rw [Programs.eg_of_lt, Ops.linear_apply]
      simp only [hgate, mul_zero, Finset.sum_const_zero, zero_mul]
    change (∑ i : Fin (n false), ((Fin.append (q.1 false i) (history slowMinTwoSpec false (G 2) i))
      (Fin.natAdd slowMinInputs.d (1 : Fin 2))) ^ 2) / n false = 0
    simp only [Fin.append_right]
    change (∑ i : Fin (n false), G 2 1 i ^ 2) / n false = 0
    simp only [hout, zero_pow (by norm_num : 2 ≠ 0), Finset.sum_const_zero, zero_div]
  let orthant (d : ℕ) := Set.univ.pi (fun _ : Fin d => Set.Iic (0 : ℝ))
  have hall_nonpos (d : ℕ) :
      Programs.stdPi d (orthant d) = ENNReal.ofReal ((1 / 2 : ℝ) ^ d) := by
    have hhalf : gaussianReal 0 1 (Set.Iic 0) = ENNReal.ofReal (1 / 2) :=
      (ofReal_cdf (gaussianReal 0 1) 0).symm.trans (congrArg ENNReal.ofReal Gelu.normCdf_zero)
    simp only [orthant, Programs.stdPi, Measure.pi_pi, hhalf, Finset.prod_const, Finset.card_univ,
      Fintype.card_fin, ENNReal.ofReal_pow (by norm_num : (0 : ℝ) ≤ 1 / 2)]
  have hm (d : ℕ) : MeasurableSet (orthant d) :=
    MeasurableSet.pi Set.countable_univ fun _ _ => measurableSet_Iic
  refine tsum_eq_top_of_slowMin_harmonic (b := 1) zero_lt_one fun k => ?_
  let n := logProfile k
  let m : ℝ := (k + 3 : ℕ)
  let d := n true
  have hm₁ : 1 ≤ m := Nat.one_le_cast.2 (show 1 ≤ k + 3 by omega)
  have hpos : 0 < m := zero_lt_one.trans_le hm₁
  have hd : (d : ℝ) ≤ Real.log m := Nat.floor_le (Real.log_nonneg hm₁)
  have hpow : (2 : ℝ) ^ d ≤ m := calc
    _ ≤ (Real.exp 1) ^ d := pow_le_pow_left₀ (by norm_num) Real.exp_one_gt_two.le d
    _ = Real.exp d := by rw [← Real.exp_nat_mul, mul_one]
    _ ≤ m := (Real.exp_le_exp.mpr hd).trans_eq (Real.exp_log hpos)
  have hsub : hidden n ⁻¹' orthant d ⊆
      {q | 1 / 2 ≤ |slowMinInputs.inputAverage slowMinTwoSpec slowMinTwoGate n (T := 2) false
        (fun u => u 2 ^ 2) q - 1 / 2|} := by
    intro q hq
    change 1 / 2 ≤ |slowMinInputs.inputAverage slowMinTwoSpec slowMinTwoGate n (T := 2) false
      (fun u => u 2 ^ 2) q - 1 / 2|
    rw [henergy_zero n q (fun j => hq j (Set.mem_univ j))]
    norm_num
  calc
    ENNReal.ofReal (1 / m) ≤ ENNReal.ofReal ((1 / 2 : ℝ) ^ d) := by
      rw [div_pow, one_pow]
      exact ENNReal.ofReal_le_ofReal (one_div_le_one_div_of_le (by positivity) hpow)
    _ = slowMinInputs.inputLaw slowMinTwoSpec n (hidden n ⁻¹' orthant d) := by
      rw [(hhidden_law n (logProfile_pos k false)).measure_preimage (hm d).nullMeasurableSet, hall_nonpos d]
    _ ≤ slowMinInputs.inputLaw slowMinTwoSpec n
        {q | 1 / 2 ≤ |slowMinInputs.inputAverage slowMinTwoSpec slowMinTwoGate n (T := 2) false
          (fun u => u 2 ^ 2) q - 1 / 2|} := measure_mono hsub
    _ = Forward.sharedLaw (slowMinInputs.d + 2) {E | 1 / 2 ≤ |slowMinShared n E - 1 / 2|} :=
      (shared_deviation_eq n (logProfile_pos k) (1 / 2) (1 / 2)).symm

/-- The witness program without its (zero) moment maps. -/
abbrev slowMinSpec : Spec Bool := (slowMinInputs.encoded slowMinTwoSpec slowMinTwoGate).dropMoments

/-- One independent weight draw per `logProfile` experiment: the product coupling's sample space. -/
private abbrev LogDraws := ∀ k, WIdx slowMinSpec (logProfile k) → ℝ

/-- The witness is jointly PL with moment feedback, and its encoded squared-output test is pseudo-Lipschitz. -/
private lemma slowMinSpec_regular :
    (∃ L p, PLProgram (slowMinInputs.encoded slowMinTwoSpec slowMinTwoGate) (slowMinInputs.d + 2) L p) ∧
      ∃ L p, Limits.PseudoLipschitz (slowMinInputs.encodedTest (T := 2) false
        (fun u : Fin (slowMinInputs.d + 2) → ℝ => u 2 ^ 2)) L p :=
  (slowMinInputs.encoded_regular slowMinTwoSpec slowMinTwoGate slowMin_two_controlled.1 slowMinTwo_gate_pl false
    (fun u => u 2 ^ 2) (by simpa only [pow_two] using
      pseudoLipschitz_mul_coord (2 : Fin (slowMinInputs.d + 2)) 2)).2

/-- Along `logProfile` TP3's a.s. conditional mode fails for the witness: under the product coupling with the
    full σ-algebra the conditional means are the class averages, and their 1/2-deviation series diverges, so
    the second Borel–Cantelli lemma rules out a.s. convergence. -/
private lemma not_modes_logProfile :
    ¬ RowModel.Modes.{0} (classRowModel slowMinSpec (slowMinInputs.d + 2) false (fun _ => 1) logProfile) := by
  intro h
  obtain ⟨⟨Lp, pp, P⟩, ⟨Lψ, pψ, hψ⟩⟩ := slowMinSpec_regular
  let D := classRowModel slowMinSpec (slowMinInputs.d + 2) false (fun _ => 1) logProfile
  let ψ := slowMinInputs.encodedTest (T := 2) false (fun u : Fin (slowMinInputs.d + 2) → ℝ => u 2 ^ 2)
  let f : (Fin ((slowMinInputs.d + 2) + (slowMinInputs.d + 2)) → ℝ) → ℝ :=
    fun v => ψ fun t => v (Fin.natAdd (slowMinInputs.d + 2) t)
  have hf : f ∈ plTests _ := ⟨_, _, pseudoLipschitz_comp_natAdd hψ.abs_const (abs_nonneg Lψ)⟩
  have hX (k : ℕ) : Measurable (D.average f k) :=
    D.measurable_average hf.choose_spec.choose_spec.continuous.measurable k (h.measurable_row k)
  have hℓ : D.expectation f = 1 / 2 :=
    (P.classRowLimit_dropMoments _ (fun _ => 1) false).trans (slowMin_two_realLimit _ fun _ => one_pos)
  have : ∀ k, IsProbabilityMeasure (D.law k) := D.law_prob
  have hint : ∀ᶠ k in atTop, Integrable (D.average f k) (D.law k) :=
    (h.averages f hf 1 le_rfl).1.mono fun k hk => by
      have h1 : Integrable (fun a => D.average f k a - D.expectation f) (D.law k) :=
        (integrable_norm_iff ((hX k).sub_const _).aestronglyMeasurable).1
          (by simpa only [pow_one, Real.norm_eq_abs] using hk)
      exact (h1.add (integrable_const (D.expectation f))).congr
        (Eventually.of_forall fun a => sub_add_cancel (D.average f k a) (D.expectation f))
  have hW (k : ℕ) : MeasurePreserving (fun ω : LogDraws => ω k) (Measure.infinitePi D.law) (D.law k) :=
    ⟨measurable_pi_apply k, Measure.infinitePi_map_eval D.law k⟩
  have has := h.conditionalAS f hf (Measure.infinitePi D.law) (fun k ω => ω k) hW
    (fun _ => (inferInstance : MeasurableSpace LogDraws)) fun _ => le_rfl
  -- The full σ-algebra leaves each integrable class average unchanged.
  have hprod : ∀ᵐ ω ∂Measure.infinitePi D.law, Tendsto (fun k => D.average f k (ω k)) atTop (𝓝 (1 / 2)) := by
    filter_upwards [has] with ω hω
    rw [← hℓ]
    refine hω.congr' (hint.mono fun k hk => ?_)
    rw [condExp_of_stronglyMeasurable le_rfl ((hX k).comp (measurable_pi_apply k)).stronglyMeasurable
      ((hW k).integrable_comp_of_integrable hk)]
    rfl
  have hfin := (ProgramsAS.ae_tendsto_product_iff (μ := D.law) hX).1 hprod (1 / 2) (by norm_num)
  -- The executed average is the native one in law, so the deviation series is the shared one.
  have hφ : ∀ k < 2, Measurable fun u => slowMinTwoSpec.σ k * slowMinTwoGate k u := fun k hk =>
    (slowMinTwo_gate_pl k hk).choose_spec.choose_spec.continuous.measurable
  have hterm (k : ℕ) : D.law k {a | 1 / 2 ≤ |D.average f k a - 1 / 2|} =
      Forward.sharedLaw (slowMinInputs.d + 2) {E | 1 / 2 ≤ |slowMinShared (logProfile k) E - 1 / 2|} := by
    rw [shared_deviation_eq _ (logProfile_pos k), slowMinInputs.input_deviation_eq slowMinTwoSpec slowMinTwoGate
      slowMin_two_controlled.1 hφ false ((measurable_pi_apply 2).pow_const 2) _ (logProfile_pos k)]
    refine congrArg (D.law k) (Set.ext fun W => ?_)
    change 1 / 2 ≤ |classAverage slowMinSpec (slowMinInputs.d + 2) false (logProfile k) f W - 1 / 2| ↔ _
    rw [P.classAverage_dropMoments]
    exact Iff.rfl
  exact hfin (by simpa only [hterm] using slowMinShared_logProfile_diverges)

/-- The two-layer witness of `vardim_shared_vs_product` along `logProfile`, a ratio schedule (ρ = 1) with Σ w⁻ˢ = ∞
    at every s. On P72's shared innovations the class average is integrable and converges a.s. to 1/2, yet two-atom
    fields keep its conditional means a fixed distance from 1/2 infinitely often, a.s. The witness is a jointly PL
    moment-feedback program and its class rows fail TP3's a.s. conditional mode (`RowModel.Modes`). -/
theorem vardim_shared_adversarial_fields :
    (∀ s : ℕ, ¬ Summable fun k => ((logProfile k true : ℝ))⁻¹ ^ s) ∧
    (∀ k, Integrable (slowMinShared (logProfile k)) (Forward.sharedLaw (slowMinInputs.d + 2))) ∧
    (∀ᵐ E ∂Forward.sharedLaw (slowMinInputs.d + 2),
      Tendsto (fun k => slowMinShared (logProfile k) E) atTop (𝓝 (1 / 2))) ∧
    (∃ δ > (0 : ℝ), ∃ D : ℕ → Set (ℕ → Fin (slowMinInputs.d + 2) → ℝ), (∀ k, MeasurableSet (D k)) ∧
      ∀ᵐ E ∂Forward.sharedLaw (slowMinInputs.d + 2), ∃ᶠ k in atTop,
        δ ≤ |condExp (MeasurableSpace.generateFrom {D k}) (Forward.sharedLaw (slowMinInputs.d + 2))
          (slowMinShared (logProfile k)) E - 1 / 2|) ∧
    (∃ L p, FeedbackPLProgram slowMinSpec (slowMinInputs.d + 2) L p) ∧
    (∀ b, Tendsto (fun k => (logProfile k b : ℝ) / (logProfile k true : ℝ)) atTop (𝓝 1)) ∧
    Tendsto (fun k => (logProfile k true : ℝ)) atTop atTop ∧
    ¬ RowModel.Modes.{0} (classRowModel slowMinSpec (slowMinInputs.d + 2) false (fun _ => 1) logProfile) := by
  have hprof : Tendsto logProfile atTop (profileAtTop Bool) := by
    refine tendsto_comap_iff.2 (tendsto_atTop_mono (fun k => ?_)
      (tendsto_atTop_mono (fun k => min_le_right _ _) slowMin_min_tendsto))
    show slowMinProfile k true ≤ minDim (logProfile k)
    exact Finset.le_inf' Finset.univ_nonempty _ fun _ _ => le_rfl
  have hconv : ∀ᵐ E ∂Forward.sharedLaw (slowMinInputs.d + 2),
      Tendsto (fun k => slowMinShared (logProfile k) E) atTop (𝓝 (1 / 2)) := by
    filter_upwards [vardim_shared_vs_product.2.2] with E hE
    exact (tendsto_profileAtTop_iff.2 hE.1).comp hprof
  let Y : (ℕ → Fin (slowMinInputs.d + 2) → ℝ) → ℝ := fun E => E 0 0
  have hY : Measurable Y :=
    (measurable_pi_apply (0 : Fin (slowMinInputs.d + 2))).comp (measurable_pi_apply 0)
  have hY_law : (Forward.sharedLaw (slowMinInputs.d + 2)).map Y = gaussianReal 0 1 := by
    have hcomp : Y = (fun v : Fin (slowMinInputs.d + 2) → ℝ => v 0) ∘ (fun E => E 0) := rfl
    rw [hcomp, ← Measure.map_map (measurable_pi_apply (0 : Fin (slowMinInputs.d + 2))) (measurable_pi_apply 0),
      Measure.infinitePi_map_eval]
    exact (measurePreserving_eval (fun _ : Fin (slowMinInputs.d + 2) => gaussianReal 0 1) 0).map_eq
  have : NullSingletonClass ((Forward.sharedLaw (slowMinInputs.d + 2)).map Y) := by
    rw [hY_law]
    exact nullSingletonClass_gaussianReal one_ne_zero
  obtain ⟨D, hDm, hfreq⟩ := exists_twoAtom_fields_frequently_far (Forward.sharedLaw (slowMinInputs.d + 2))
    (fun k => measurable_slowMinShared (logProfile k))
    (fun k => integrable_slowMinShared (logProfile k) (logProfile_pos k))
    (show (0 : ℝ) < 1 / 2 by norm_num) hconv slowMinShared_logProfile_diverges hY
  obtain ⟨⟨Lp, pp, P⟩, -⟩ := slowMinSpec_regular
  have hratio (b : Bool) :
      Tendsto (fun k => (logProfile k b : ℝ) / (logProfile k true : ℝ)) atTop (𝓝 1) :=
    tendsto_const_nhds.congr fun k => (div_self (Nat.cast_pos.2 (logProfile_pos k true)).ne').symm
  have hwidth : Tendsto (fun k => (logProfile k true : ℝ)) atTop atTop :=
    tendsto_natCast_atTop_atTop.comp (tendsto_atTop_mono (fun k => min_le_right _ _) slowMin_min_tendsto)
  exact ⟨logProfile_not_summable, fun k => integrable_slowMinShared (logProfile k) (logProfile_pos k),
    hconv, ⟨(1 / 2) / 6, by norm_num, D, hDm, hfreq⟩, ⟨Lp, pp, P.dropMoments⟩, hratio, hwidth,
    not_modes_logProfile⟩

#print axioms exists_twoAtom_fields_frequently_far
#print axioms vardim_shared_adversarial_fields

end TensorEngine.ProgramsModes
