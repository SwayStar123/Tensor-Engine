import Mathlib.Probability.Kernel.Disintegration.StandardBorel
import TensorEngine.Proofs.Programs.OuterRate.Complete
import TensorEngine.Proofs.Programs.OuterRate.Program
import TensorEngine.Proofs.ProgramsAS.Coupling

open MeasureTheory Filter Topology

noncomputable section

namespace TensorEngine.Programs.OuterRate

variable {Ω : Type*} [MeasurableSpace Ω] {ρ : Measure Ω}

/-- TP4b Def 1.2.5 [TP4b:433] on one specified space, simultaneously for all exponent allowances. -/
def ASRootRate (ρ : Measure Ω) (X : ℕ → Ω → ℝ) : Prop :=
  ∀ᵐ ω ∂ρ, ∀ ε : ℝ, 0 < ε →
    Tendsto (fun n : ℕ => (n : ℝ) ^ ((1 / 2 : ℝ) - ε) * X n ω) atTop (𝓝 0)

theorem ASRootRate.congr_eventually {X Y : ℕ → Ω → ℝ} (hX : ASRootRate ρ X)
    (he : ∀ᵐ ω ∂ρ, ∀ᶠ n in atTop, X n ω = Y n ω) : ASRootRate ρ Y := by
  filter_upwards [hX, he] with ω hω hxy
  intro ε hε
  exact (hω ε hε).congr' (hxy.mono fun n hn => by rw [hn])

private theorem rootScale_lt_iff {n : ℕ} (hn : 0 < n) (ε δ x : ℝ) :
    (n : ℝ) ^ (1 / 2 - ε) * x < δ ↔ x < δ * (n : ℝ) ^ (-(1 / 2 : ℝ) + ε) := by
  have hn' : (0 : ℝ) < n := by exact_mod_cast hn
  rw [show -(1 / 2 : ℝ) + ε = -(1 / 2 - ε) by ring, Real.rpow_neg hn'.le,
    ← div_eq_mul_inv, lt_div_iff₀' (Real.rpow_pos_of_pos hn' _)]

/-- The same reciprocal can refine both the exponent allowance and the multiplier. -/
private theorem rootThreshold_basis {ε δ : ℝ} (hε : 0 < ε) (hδ : 0 < δ) :
    ∃ j : ℕ, ∀ n : ℕ, 0 < n →
      1 / ((j : ℝ) + 1) * (n : ℝ) ^ (-(1 / 2 : ℝ) + 1 / ((j : ℝ) + 1)) ≤
        δ * (n : ℝ) ^ (-(1 / 2 : ℝ) + ε) := by
  obtain ⟨j, hj⟩ := exists_nat_one_div_lt (lt_min hε hδ)
  refine ⟨j, fun n hn => ?_⟩
  have hn' : (1 : ℝ) ≤ n := by exact_mod_cast Nat.succ_le_of_lt hn
  -- Shift the reciprocal bound by the common exponent offset.
  have hexp : -(1 / 2 : ℝ) + 1 / ((j : ℝ) + 1) ≤ -(1 / 2 : ℝ) + ε :=
    add_le_add_right (hj.le.trans (min_le_left ε δ)) (-(1 / 2 : ℝ))
  exact mul_le_mul (hj.le.trans (min_le_right _ _))
    (Real.rpow_le_rpow_of_exponent_le hn' hexp)
    (Real.rpow_nonneg (Nat.cast_nonneg n) _) hδ.le

/-- Borel–Cantelli at a countable sequence of exponent allowances on any realization of the laws. -/
theorem asRootRate_of_complete {A : ℕ → Type*} [∀ n, MeasurableSpace (A n)]
    {μ : ∀ n, Measure (A n)} {e : ∀ n, A n → ℝ} (h : RootRate μ e)
    (X : ∀ n, Ω → A n) (hm : ∀ n, Measurable (X n)) (hlaw : ∀ n, ρ.map (X n) = μ n) :
    ASRootRate ρ (fun n ω => e n (X n ω)) := by
  let q (j : ℕ) : ℝ := 1 / ((j : ℝ) + 1)
  have hq (j : ℕ) : 0 < q j := by
    dsimp [q]
    positivity
  have hgood (j : ℕ) : ∀ᵐ ω ∂ρ, ∀ᶠ m : ℕ in atTop,
      |e (m + 1) (X (m + 1) ω)| <
        q j * ((m + 1 : ℕ) : ℝ) ^ (-(1 / 2 : ℝ) + q j) := by
    -- Pull back the positive-width bad sets, which need not be measurable.
    let bad (m : ℕ) : Set (A (m + 1)) :=
      {x | q j * ((m + 1 : ℕ) : ℝ) ^ (-(1 / 2 : ℝ) + q j) ≤ |e (m + 1) x|}
    have hb := ProgramsAS.ae_eventually_of_summable (μ := fun m => μ (m + 1)) (A := bad)
      (h (q j) (hq j) (q j) (hq j)) ρ (fun m => X (m + 1)) (fun m => hm (m + 1))
      (fun m => hlaw (m + 1))
    filter_upwards [hb] with ω hω
    -- Outside the pulled-back tail the observation is strictly below its threshold.
    refine hω.mono fun m hm' => ?_
    change ¬ q j * ((m + 1 : ℕ) : ℝ) ^ (-(1 / 2 : ℝ) + q j) ≤
      |e (m + 1) (X (m + 1) ω)| at hm'
    exact lt_of_not_ge hm'
  -- Take the common full-measure set before choosing real ε and δ.
  filter_upwards [ae_all_iff.2 hgood] with ω hω
  intro ε hε
  apply (tendsto_add_atTop_iff_nat 1).1
  apply Metric.tendsto_nhds.2
  intro δ hδ
  obtain ⟨j, hj⟩ := rootThreshold_basis hε hδ
  filter_upwards [hω j] with m hsmall
  rw [Real.dist_eq, sub_zero, abs_mul, abs_of_nonneg (Real.rpow_nonneg (Nat.cast_nonneg _) _)]
  exact (rootScale_lt_iff (Nat.succ_pos m) ε δ _).2 (hsmall.trans_le (hj _ (Nat.succ_pos m)))

open scoped ENNReal in
/-- Activate countably many eventual bounds at deterministic widths on a common full-measure set. -/
private theorem exists_eventual_cutoffs [IsFiniteMeasure ρ] (bad : ℕ → ℕ → Set Ω)
    (hm : ∀ j n, MeasurableSet (bad j n))
    (h : ∀ j, ∀ᵐ ω ∂ρ, ∀ᶠ n in atTop, ω ∉ bad j n) :
    ∃ N : ℕ → ℕ, ∀ᵐ ω ∂ρ, ∀ᶠ n in atTop, ∀ j, N j ≤ n → ω ∉ bad j n := by
  let tail (j k : ℕ) : Set Ω := ⋃ n ≥ k, bad j n
  have hcut (j : ℕ) : ∃ k, ρ (tail j k) ≤ (2⁻¹ : ℝ≥0∞) ^ j := by
    have hmTail (k : ℕ) : MeasurableSet (tail j k) :=
      MeasurableSet.iUnion fun n => MeasurableSet.iUnion fun _ => hm j n
    have hanti : Antitone (tail j) := fun _ _ hkl =>
      Set.biUnion_subset_biUnion_left fun _ hn => hkl.trans hn
    -- The intersection consists of samples violating this bound arbitrarily late.
    have hnull : ρ (⋂ k, tail j k) = 0 := by
      apply measure_eq_zero_iff_ae_notMem.2
      filter_upwards [h j] with ω hω hmem
      obtain ⟨k, hk⟩ := eventually_atTop.1 hω
      obtain ⟨n, hn, hbad⟩ := Set.mem_iUnion₂.1 (Set.mem_iInter.1 hmem k)
      exact hk n hn hbad
    have hlim := tendsto_measure_iInter_atTop (μ := ρ) (fun k => (hmTail k).nullMeasurableSet)
      hanti ⟨0, measure_ne_top ρ _⟩
    rw [hnull] at hlim
    have hp : 0 < (2⁻¹ : ℝ≥0∞) ^ j := pos_iff_ne_zero.mpr (by simp)
    obtain ⟨k, hk⟩ := (hlim.eventually_lt_const hp).exists
    exact ⟨k, hk.le⟩
  choose N hN using hcut
  have hs : (∑' j, ρ (tail j (N j))) ≠ ⊤ := by
    refine ne_top_of_le_ne_top ?_ (ENNReal.tsum_le_tsum hN)
    simp [ENNReal.tsum_geometric_two]
  refine ⟨N, ?_⟩
  -- Borel–Cantelli handles all large j, and each of the finitely many others stabilizes.
  filter_upwards [ae_eventually_notMem (s := fun j => tail j (N j)) hs, ae_all_iff.2 h]
    with ω hlarge hfixed
  obtain ⟨J, hJ⟩ := eventually_atTop.1 hlarge
  have hsmall : ∀ᶠ n in atTop, ∀ j ∈ Finset.range J, ω ∉ bad j n :=
    (eventually_all_finset _).2 fun j _ => hfixed j
  filter_upwards [hsmall] with n hn j hj
  by_cases hlt : j < J
  · exact hn j (Finset.mem_range.mpr hlt)
  · exact fun hb => hJ j (le_of_not_gt hlt) (Set.mem_iUnion₂.2 ⟨n, hj, hb⟩)

/-- Truncate only the scalars at deterministic block thresholds, eventually leaving each sample intact. -/
theorem complete_input_modification {M d : ℕ} [IsProbabilityMeasure ρ]
    (X : ∀ n, Ω → Input M d n) (hm : ∀ n, Measurable (X n))
    (hμ : GaussianInputs (fun n => ρ.map (X n))) (hi : ASRootRate ρ fun n ω => ‖(X n ω).2‖) :
    ∃ Y : ∀ n, Ω → Input M d n, (∀ n, Measurable (Y n)) ∧ GaussianInputs (fun n => ρ.map (Y n)) ∧
      RootRate (fun n => ρ.map (Y n)) (fun _ x => ‖x.2‖) ∧
      (∀ᵐ ω ∂ρ, ∀ᶠ n in atTop, Y n ω = X n ω) := by
  classical
  let q (j : ℕ) : ℝ := 1 / ((j : ℝ) + 1)
  have hq (j : ℕ) : 0 < q j := by
    dsimp [q]
    positivity
  let bad (j n : ℕ) : Set Ω :=
    {ω | q j * (n : ℝ) ^ (-(1 / 2 : ℝ) + q j) ≤ ‖(X n ω).2‖}
  have hmBad (j n : ℕ) : MeasurableSet (bad j n) :=
    measurableSet_le measurable_const (hm n).snd.norm
  have hgood (j : ℕ) : ∀ᵐ ω ∂ρ, ∀ᶠ n in atTop, ω ∉ bad j n := by
    filter_upwards [hi] with ω hω
    filter_upwards [(hω (q j) (hq j)).eventually_lt_const (hq j), eventually_gt_atTop 0]
      with n hsmall hn
    exact not_le.mpr ((rootScale_lt_iff hn (q j) (q j) _).1 hsmall)
  obtain ⟨N, hN⟩ := exists_eventual_cutoffs bad hmBad hgood
  -- At each width, zero the scalars if any bound active at that width fails.
  let drop (n : ℕ) : Set Ω := ⋃ (j : ℕ) (_ : N j ≤ n), bad j n
  have hmDrop (n : ℕ) : MeasurableSet (drop n) :=
    MeasurableSet.iUnion fun j => MeasurableSet.iUnion fun _ => hmBad j n
  let Y (n : ℕ) (ω : Ω) : Input M d n :=
    ((X n ω).1, if ω ∈ drop n then 0 else (X n ω).2)
  have hY (n : ℕ) : Measurable (Y n) :=
    (hm n).fst.prodMk (Measurable.ite (hmDrop n) measurable_const (hm n).snd)
  refine ⟨Y, hY, ?_, ?_, ?_⟩
  · -- The first projection is pointwise the original matrix tuple.
    intro n
    have hmat := hμ n
    rw [Measure.map_map measurable_fst (hm n)] at hmat
    rw [Measure.map_map measurable_fst (hY n)]
    exact hmat
  · intro ε hε δ hδ
    obtain ⟨j, hj⟩ := rootThreshold_basis hε hδ
    -- Once j is active its strict bound makes the requested tail event empty.
    refine Rate.rateIdeal_summableRate.mono_eventually (b := 0) (fun _ => prob_le_one) ?_
      Rate.rateIdeal_summableRate.zero
    filter_upwards [eventually_ge_atTop (N j)] with m hmN
    apply le_of_eq
    change (ρ.map (Y (m + 1))) {x | δ * ((m + 1 : ℕ) : ℝ) ^ (-(1 / 2 : ℝ) + ε) ≤ |‖x.2‖|} = 0
    rw [Measure.map_apply (hY _) (measurableSet_le measurable_const measurable_snd.norm.abs)]
    apply measure_eq_zero_iff_ae_notMem.2
    refine Filter.Eventually.of_forall fun ω => ?_
    change ¬ δ * ((m + 1 : ℕ) : ℝ) ^ (-(1 / 2 : ℝ) + ε) ≤ |‖(Y (m + 1) ω).2‖|
    rw [not_le, abs_of_nonneg (norm_nonneg _)]
    refine lt_of_lt_of_le ?_ (hj _ (Nat.succ_pos m))
    by_cases hω : ω ∈ drop (m + 1)
    · simp only [Y, if_pos hω, norm_zero]
      exact mul_pos (hq j) (Real.rpow_pos_of_pos (by exact_mod_cast Nat.succ_pos m) _)
    · simp only [Y, if_neg hω]
      have hnot : ω ∉ bad j (m + 1) := fun hb =>
        hω (Set.mem_iUnion₂.2 ⟨j, hmN.trans (Nat.le_succ m), hb⟩)
      change ¬ q j * ((m + 1 : ℕ) : ℝ) ^ (-(1 / 2 : ℝ) + q j) ≤ ‖(X (m + 1) ω).2‖ at hnot
      exact lt_of_not_ge hnot
  · filter_upwards [hN] with ω hω
    filter_upwards [hω] with n hn
    have hkeep : ω ∉ drop n := by
      intro hdrop
      obtain ⟨j, hj, hb⟩ := Set.mem_iUnion₂.1 hdrop
      exact hn j hj hb
    change ((X n ω).1, if ω ∈ drop n then 0 else (X n ω).2) = X n ω
    rw [if_neg hkeep]

open ProbabilityTheory MeasurableSpace in
/-- Attach each second marginal conditionally on its observation of the same original sample. -/
theorem extend_width_couplings {A B : ℕ → Type*}
    [∀ n, MeasurableSpace (A n)] [∀ n, MeasurableSpace (B n)]
    [∀ n, StandardBorelSpace (A n)] [∀ n, StandardBorelSpace (B n)] [∀ n, Nonempty (B n)]
    (ρ : Measure Ω) [IsProbabilityMeasure ρ] (X : ∀ n, Ω → A n) (hm : ∀ n, Measurable (X n))
    (π : ∀ n, Measure (A n × B n)) (hlaw : ∀ n, (π n).map Prod.fst = ρ.map (X n)) :
    ∃ Q : Measure (Ω × (∀ n, B n)), Q.map Prod.fst = ρ ∧
      ∀ n, Q.map (fun z => (X n z.1, z.2 n)) = π n := by
  -- The first marginal has the full mass of the joint law.
  letI jointProb (n : ℕ) : IsProbabilityMeasure (π n) := by
    apply (Measure.isProbabilityMeasure_map_iff (μ := π n) measurable_fst.aemeasurable).mp
    rw [hlaw n]
    infer_instance
  let law (ω : Ω) : Measure (∀ n, B n) :=
    Measure.infinitePi fun n => (π n).condKernel (X n ω)
  letI lawProb (ω : Ω) : IsProbabilityMeasure (law ω) := by
    dsimp only [law]
    infer_instance
  -- On a finite cylinder the conditional product mass is a finite product of measurable functions.
  have hmeas : Measurable law := by
    refine Measurable.measure_of_isPiSystem_of_isProbabilityMeasure
      (generateFrom_squareCylinders (α := B)).symm
      (isPiSystem_squareCylinders (fun _ => isPiSystem_measurableSet)
        (fun _ => MeasurableSet.univ)) ?_
    rintro _ ⟨s, t, ht, rfl⟩
    have ht' (i : ℕ) : MeasurableSet (t i) := ht i (Set.mem_univ i)
    have mass (ω : Ω) : law ω ((s : Set ℕ).pi t) = ∏ i ∈ s, (π i).condKernel (X i ω) (t i) :=
      Measure.infinitePi_pi (fun i => (π i).condKernel (X i ω)) (fun i _ => ht' i)
    simp only [mass]
    exact Finset.measurable_fun_prod s fun i _ => ((π i).condKernel.measurable_coe (ht' i)).comp (hm i)
  let κ : Kernel Ω (∀ n, B n) := ⟨law, hmeas⟩
  letI : IsMarkovKernel κ := ⟨lawProb⟩
  refine ⟨ρ ⊗ₘ κ, Measure.fst_compProd ρ κ, fun n => ?_⟩
  let pair := fun z : Ω × (∀ i, B i) => (X n z.1, z.2 n)
  have hpair : Measurable pair :=
    ((hm n).comp measurable_fst).prodMk ((measurable_pi_apply n).comp measurable_snd)
  calc
    (ρ ⊗ₘ κ).map pair = (ρ.map (X n)) ⊗ₘ (π n).condKernel := by
      -- Compare the two integrals over the same original sample.
      ext1 s hs
      rw [Measure.map_apply hpair hs, Measure.compProd_apply (hpair hs), Measure.compProd_apply hs,
        lintegral_map (Kernel.measurable_kernel_prodMk_left (κ := (π n).condKernel) hs) (hm n)]
      refine lintegral_congr fun ω => ?_
      -- Evaluation at width n recovers that factor of the conditional product.
      have heval : (κ ω).map (fun y => y n) = (π n).condKernel (X n ω) :=
        Measure.infinitePi_map_eval (fun i => (π i).condKernel (X i ω)) n
      have hsection : MeasurableSet (Prod.mk (X n ω) ⁻¹' s) := measurable_prodMk_left hs
      -- Fixing ω in pair leaves the preimage of the section under coordinate evaluation.
      change (κ ω) ((fun y : ∀ i, B i => y n) ⁻¹' (Prod.mk (X n ω) ⁻¹' s)) = _
      rw [← heval, Measure.map_apply (measurable_pi_apply n) hsection]
    _ = π n := by
      -- Disintegrating against the specified first marginal reconstructs the joint law.
      have hfst : (π n).fst = ρ.map (X n) := hlaw n
      rw [← hfst]
      exact (π n).disintegrate (π n).condKernel

end TensorEngine.Programs.OuterRate
