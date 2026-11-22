import Mathlib.Analysis.Real.Pi.Bounds
import Mathlib.Analysis.SpecialFunctions.Pow.Asymptotics
import Mathlib.MeasureTheory.Integral.MeanInequalities
import TensorEngine.Proofs.Programs.OuterAS.Counterexample
import TensorEngine.Proofs.Programs.OuterNG.Transport

open MeasureTheory Filter Topology
open scoped ENNReal

noncomputable section

namespace TensorEngine.Programs.OuterNG

open Rate OuterAS OuterRate

/-- P74 §8, [TP4b:433]: outside summable exceptions the exact allowance is a deterministic subpower factor. -/
theorem completeOrder_iff_subpower_envelope {Ω : ℕ → Type*} [∀ n, MeasurableSpace (Ω n)]
    {μ : ∀ n, Measure (Ω n)} [∀ n, IsProbabilityMeasure (μ n)] (a : ℝ) (X : ∀ n, Ω n → ℝ) :
    CompleteOrder μ a X ↔ ∃ (u : ℕ → ℝ) (B : ∀ n, Set (Ω n)),
      (∀ n, 0 < u n) ∧ (∀ ε : ℝ, 0 < ε →
        Tendsto (fun n : ℕ => (n : ℝ) ^ (-ε) * u n) atTop (𝓝 0)) ∧
      (∀ n, MeasurableSet (B n)) ∧ SummableRate (fun n => μ n (B n)) ∧
      ∀ n, 0 < n → ∀ ω ∉ B n, |X n ω| ≤ (n : ℝ) ^ a * u n := by
  classical
  constructor
  · intro h
    let η (j : ℕ) : ℝ := (1 / 2 : ℝ) ^ j
    let E (j n : ℕ) : Set (Ω n) := {ω | (n : ℝ) ^ (a + η j) ≤ |X n ω|}
    have hη (j : ℕ) : 0 < η j := by
      dsimp [η]
      positivity
    have hsum (j : ℕ) : SummableRate (fun n => μ n (E j n)) := by
      change (∑' n, μ n (E j n)) ≠ ∞
      rw [tsum_eq_zero_add' ENNReal.summable]
      refine ENNReal.add_ne_top.2 ⟨measure_ne_top _ _, ?_⟩
      have h1 := h (η j) (hη j) 1 one_pos
      simp only [one_mul] at h1
      exact h1
    let budget (j : ℕ) : ℝ≥0∞ := 1 / ((j + 1 : ℕ) : ℝ≥0∞) ^ 2
    have hbudget : SummableRate budget := by
      simpa only [budget, Nat.cast_add, Nat.cast_one] using rateIdeal_summableRate.inv_sq 1 (by simp)
    have hcut (j : ℕ) : ∃ s : Finset ℕ,
        (∑' n, ((↑s : Set ℕ)ᶜ).indicator (fun k => μ k (E j k)) n) ≤ budget j := by
      have hb : 0 < budget j := by
        dsimp only [budget]
        rw [Rate.div_sq_eq (C := 1) (by simp) (Nat.succ_ne_zero j), ENNReal.ofReal_pos, ENNReal.toReal_one]
        positivity
      have htail := ENNReal.tendsto_tsum_compl_atTop_zero (hsum j)
      obtain ⟨s, hs⟩ := ((tendsto_order.1 htail).2 (budget j) hb).exists
      refine ⟨s, ?_⟩
      rw [← tsum_subtype ((↑s : Set ℕ)ᶜ) (fun n => μ n (E j n))]
      exact hs.le
    choose s hs using hcut
    -- Use the largest available threshold index up to the current width.
    let J (n : ℕ) := Nat.findGreatest (fun j => j = 0 ∨ n ∉ s j) n
    have hJ (j : ℕ) : ∀ᶠ n in atTop, j ≤ J n := by
      filter_upwards [eventually_ge_atTop (max j ((s j).sup id + 1))] with n hn
      apply Nat.le_findGreatest ((le_max_left _ _).trans hn)
      exact Or.inr fun hm => (not_le_of_gt (lt_of_lt_of_le (Nat.lt_succ_self _) ((le_max_right _ _).trans hn)))
        (Finset.le_sup (f := id) hm)
    let u (n : ℕ) := if n = 0 then 1 else (n : ℝ) ^ η (J n)
    let B (n : ℕ) := if J n = 0 then Set.univ else toMeasurable (μ n) (E (J n) n)
    have hu (n : ℕ) : 0 < u n := by
      by_cases hn : n = 0
      · simp [u, hn]
      · dsimp only [u]
        rw [if_neg hn]
        exact Real.rpow_pos_of_pos (by exact_mod_cast Nat.pos_of_ne_zero hn) _
    refine ⟨u, B, hu, ?_, ?_, ?_, ?_⟩
    · intro ε hε
      have hηlim : Tendsto η atTop (𝓝 0) :=
        tendsto_pow_atTop_nhds_zero_of_lt_one (by norm_num) (by norm_num)
      obtain ⟨j, hj⟩ := ((tendsto_order.1 hηlim).2 (ε / 2) (by positivity)).exists
      have hlim : Tendsto (fun n : ℕ => (n : ℝ) ^ (-(ε / 2))) atTop (𝓝 0) :=
        (tendsto_rpow_neg_atTop (half_pos hε)).comp tendsto_natCast_atTop_atTop
      refine tendsto_of_tendsto_of_tendsto_of_le_of_le' tendsto_const_nhds hlim ?_ ?_
      · exact Eventually.of_forall fun n => mul_nonneg (Real.rpow_nonneg (Nat.cast_nonneg n) _) (hu n).le
      · filter_upwards [eventually_ge_atTop 1, hJ j] with n hn hnj
        have hn₁ : (1 : ℝ) ≤ n := by exact_mod_cast hn
        have hn₀ : (0 : ℝ) < n := zero_lt_one.trans_le hn₁
        have hηj : η (J n) ≤ η j := by
          exact pow_le_pow_of_le_one (by norm_num) (by norm_num) hnj
        dsimp only [u]
        rw [if_neg (show n ≠ 0 by omega), ← Real.rpow_add hn₀]
        exact Real.rpow_le_rpow_of_exponent_le hn₁ (by linarith only [hηj, hj])
    · intro n
      by_cases hJn : J n = 0
      · simp [B, hJn]
      · dsimp only [B]
        rw [if_neg hJn]
        exact measurableSet_toMeasurable _ _
    · let cost (j n : ℕ) := ((↑(s j) : Set ℕ)ᶜ).indicator (fun k => μ k (E j k)) n
      have hcost : SummableRate (fun n => ∑' j, cost j n) := by
        change (∑' n, ∑' j, cost j n) ≠ ∞
        rw [ENNReal.tsum_comm]
        exact ne_top_of_le_ne_top hbudget (ENNReal.tsum_le_tsum hs)
      refine rateIdeal_summableRate.mono_eventually (fun _ => prob_le_one) ?_ hcost
      filter_upwards [hJ 1] with n hn
      have hJn : J n ≠ 0 := by omega
      have hns : n ∉ s (J n) :=
        (Nat.findGreatest_spec (P := fun j => j = 0 ∨ n ∉ s j) (Nat.zero_le n) (Or.inl rfl)).resolve_left hJn
      have hcurrent : cost (J n) n = μ n (E (J n) n) := Set.indicator_of_mem hns _
      dsimp only [B]
      rw [if_neg hJn, measure_toMeasurable, ← hcurrent]
      exact ENNReal.le_tsum (f := fun j => cost j n) (J n)
    · intro n hn ω hω
      have hJn : J n ≠ 0 := fun hj => hω (by simp [B, hj])
      have hEn : ω ∉ E (J n) n := fun he =>
        hω (by simpa only [B, if_neg hJn] using subset_toMeasurable (μ n) (E (J n) n) he)
      dsimp only [u]
      rw [if_neg hn.ne', ← Real.rpow_add (by exact_mod_cast hn : (0 : ℝ) < n)]
      exact (lt_of_not_ge hEn).le
  · rintro ⟨u, B, _, hu, _, hB, hgood⟩ ε hε δ hδ
    have hlim := (hu ε hε).comp (tendsto_add_atTop_nat 1)
    have hB' : SummableRate (fun m => μ (m + 1) (B (m + 1))) :=
      ne_top_of_le_ne_top hB (ENNReal.tsum_comp_le_tsum_of_injective Nat.succ_injective (fun n => μ n (B n)))
    refine rateIdeal_summableRate.mono_eventually (fun _ => prob_le_one) ?_ hB'
    filter_upwards [(tendsto_order.1 hlim).2 δ hδ] with m hm
    let n := m + 1
    have hn₀ : (0 : ℝ) < n := by exact_mod_cast Nat.succ_pos m
    have hsmall : u n < δ * (n : ℝ) ^ ε := by
      calc
        u n = (n : ℝ) ^ ε * ((n : ℝ) ^ (-ε) * u n) := by
          rw [← mul_assoc, ← Real.rpow_add hn₀, add_neg_cancel, Real.rpow_zero, one_mul]
        _ < (n : ℝ) ^ ε * δ := mul_lt_mul_of_pos_left hm (Real.rpow_pos_of_pos hn₀ _)
        _ = _ := mul_comm _ _
    apply measure_mono
    intro ω hω
    simp only [Set.mem_setOf_eq] at hω
    by_contra hnot
    apply (not_lt_of_ge hω)
    calc
      |X n ω| ≤ (n : ℝ) ^ a * u n := hgood n (Nat.succ_pos m) ω hnot
      _ < (n : ℝ) ^ a * (δ * (n : ℝ) ^ ε) := mul_lt_mul_of_pos_left hsmall (Real.rpow_pos_of_pos hn₀ _)
      _ = δ * (n : ℝ) ^ (a + ε) := by rw [mul_left_comm, Real.rpow_add hn₀]

def logCopy (amplitude : CopySpace → ℝ) (n : ℕ) (ω : CopySpace) : ℝ :=
  (copyProgram 1 0 (0 : Fin 1)).avg (K := 1) copyTest
    (fun _ => amplitude ω * (Real.log ((n : ℝ) + 1) / Real.sqrt n)) (ω.2 n)

/-- P74 §8: scaled moments of this executed Avg diverge after every summable deletion [TP4b:433]. -/
theorem logCopy_scaled_moments (amplitude : CopySpace → ℝ) (hm : Measurable amplitude)
    (ha : ∀ᵐ ω ∂copyLaw, amplitude ω ∈ Set.Icc (1 : ℝ) 2) :
    RootRate (fun _ => copyLaw) (logCopy amplitude) ∧
      ∀ (k : ℕ), 0 < k → ∀ B : ℕ → Set CopySpace, (∀ n, MeasurableSet (B n)) →
        SummableRate (fun n => copyLaw (B n)) →
        Tendsto (fun n : ℕ => ∫ ω in (B n)ᶜ, |Real.sqrt n * logCopy amplitude n ω| ^ k ∂copyLaw)
          atTop atTop := by
  let L (n : ℕ) := Real.log ((n : ℝ) + 1)
  have hL (n : ℕ) : 0 ≤ L n := Real.log_nonneg (le_add_of_nonneg_left (Nat.cast_nonneg n))
  have hscaled (n : ℕ) (hn : 0 < n) (ω : CopySpace) :
      Real.sqrt n * logCopy amplitude n ω = amplitude ω * L n := by
    have hs : Real.sqrt n ≠ 0 := (Real.sqrt_pos.2 (by exact_mod_cast hn)).ne'
    unfold logCopy
    rw [(copy_values 1 0 (0 : Fin 1) _).1 n hn (ω.2 n)]
    change Real.sqrt n * (amplitude ω * (L n / Real.sqrt n)) = amplitude ω * L n
    calc
      _ = amplitude ω * (L n * (Real.sqrt n / Real.sqrt n)) := by ring
      _ = _ := by rw [div_self hs, mul_one]
  have habs (n : ℕ) (hn : 0 < n) (ω : CopySpace) (hω : 0 ≤ amplitude ω) :
      |Real.sqrt n * logCopy amplitude n ω| = amplitude ω * L n := by
    rw [hscaled n hn ω, abs_of_nonneg (mul_nonneg hω (hL n))]
  constructor
  · intro ε hε δ hδ
    have hnInf : Tendsto (fun m : ℕ => ((m + 1 : ℕ) : ℝ)) atTop atTop :=
      tendsto_natCast_atTop_atTop.comp (tendsto_add_atTop_nat 1)
    refine rateIdeal_summableRate.mono_eventually (fun _ => prob_le_one) ?_ rateIdeal_summableRate.zero
    filter_upwards [hnInf.eventually_ge_atTop 2,
      hnInf.eventually ((isLittleO_log_rpow_atTop hε).def (show 0 < δ / 8 by positivity))]
      with m hm hlog
    let n := m + 1
    have hn : 0 < n := Nat.succ_pos m
    have hn₀ : (0 : ℝ) < n := by exact_mod_cast hn
    have hs : 0 < Real.sqrt n := Real.sqrt_pos.2 hn₀
    change (2 : ℝ) ≤ n at hm
    have hwidth : (n : ℝ) + 1 ≤ (n : ℝ) ^ 2 := by
      nlinarith only [hm, mul_nonneg (sub_nonneg.mpr hm) (Nat.cast_nonneg n)]
    have hLle : L n ≤ 2 * Real.log (n : ℝ) := by
      calc
        L n ≤ Real.log ((n : ℝ) ^ 2) := Real.log_le_log (by positivity) hwidth
        _ = _ := by norm_num [Real.log_pow]
    have hp : 0 < (n : ℝ) ^ ε := Real.rpow_pos_of_pos hn₀ _
    have hlog' : |Real.log (n : ℝ)| ≤ (δ / 8) * (n : ℝ) ^ ε := by
      have hlog2 : ‖Real.log (n : ℝ)‖ ≤ δ / 8 * ‖(n : ℝ) ^ ε‖ := hlog
      simpa only [Real.norm_eq_abs, abs_of_pos hp] using hlog2
    have hsmall : 2 * L n < δ * (n : ℝ) ^ ε := by
      nlinarith only [hLle, le_abs_self (Real.log (n : ℝ)), hlog', mul_pos hδ hp]
    apply (measure_mono_null ?_ (ae_iff.1 ha)).le
    intro ω hω haω
    simp only [Set.mem_setOf_eq] at hω
    apply not_lt_of_ge hω
    apply (mul_lt_mul_iff_right₀ hs).mp
    calc
      Real.sqrt n * |logCopy amplitude n ω| = |Real.sqrt n * logCopy amplitude n ω| := by
        rw [abs_mul, abs_of_pos hs]
      _ = amplitude ω * L n := habs n hn ω (zero_le_one.trans haω.1)
      _ ≤ 2 * L n := mul_le_mul_of_nonneg_right haω.2 (hL n)
      _ < δ * (n : ℝ) ^ ε := hsmall
      _ = Real.sqrt n * (δ * (n : ℝ) ^ (-(1 / 2 : ℝ) + ε)) := by
        rw [Real.sqrt_eq_rpow, mul_left_comm, ← Real.rpow_add hn₀]
        rw [show (1 / 2 : ℝ) + (-(1 / 2 : ℝ) + ε) = ε by ring]
  · intro k hk B hBm hB
    have hmass : ∀ᶠ n in atTop, (1 / 2 : ℝ) ≤ copyLaw.real (B n)ᶜ := by
      have hzero := (ENNReal.summable_toReal hB).tendsto_atTop_zero
      filter_upwards [(tendsto_order.1 hzero).2 (1 / 2) (by norm_num)] with n hn
      rw [measureReal_compl (hBm n), probReal_univ]
      change (copyLaw.real (B n)) < 1 / 2 at hn
      linarith only [hn]
    have hLlim : Tendsto L atTop atTop :=
      Real.tendsto_log_atTop.comp (tendsto_atTop_add_const_right atTop 1 tendsto_natCast_atTop_atTop)
    have hpow : Tendsto (fun n => L n ^ k) atTop atTop := by
      have h := (tendsto_rpow_atTop (show (0 : ℝ) < k by exact_mod_cast hk)).comp hLlim
      simpa only [Function.comp_def, Real.rpow_natCast] using h
    refine tendsto_atTop.2 fun r => ?_
    filter_upwards [eventually_gt_atTop 0, hmass, hpow.eventually_ge_atTop (2 * r)] with n hn hmassn hr
    have hmeas : Measurable (fun ω => |Real.sqrt n * logCopy amplitude n ω| ^ k) := by
      simpa only [hscaled n hn] using (hm.mul_const (L n)).abs.pow_const k
    have hint : Integrable (fun ω => |Real.sqrt n * logCopy amplitude n ω| ^ k) copyLaw := by
      refine (integrable_const ((2 * L n) ^ k)).mono' hmeas.aestronglyMeasurable ?_
      filter_upwards [ha] with ω hω
      rw [Real.norm_eq_abs, abs_of_nonneg (pow_nonneg (abs_nonneg _) _), habs n hn ω (zero_le_one.trans hω.1)]
      exact pow_le_pow_left₀ (mul_nonneg (zero_le_one.trans hω.1) (hL n))
        (mul_le_mul_of_nonneg_right hω.2 (hL n)) _
    calc
      r ≤ (1 / 2 : ℝ) * L n ^ k := by linarith only [hr]
      _ ≤ copyLaw.real (B n)ᶜ * L n ^ k := mul_le_mul_of_nonneg_right hmassn (pow_nonneg (hL n) _)
      _ = ∫ _ in (B n)ᶜ, L n ^ k ∂copyLaw := by rw [setIntegral_const, smul_eq_mul]
      _ ≤ ∫ ω in (B n)ᶜ, |Real.sqrt n * logCopy amplitude n ω| ^ k ∂copyLaw := by
        refine integral_mono_ae (integrable_const _) hint.restrict (ae_restrict_of_ae ?_)
        filter_upwards [ha] with ω hω
        rw [habs n hn ω (zero_le_one.trans hω.1)]
        apply pow_le_pow_left₀ (hL n) _ k
        simpa only [one_mul] using mul_le_mul_of_nonneg_right hω.1 (hL n)

/-- Divide each row-value slice evenly among the indices at which that value appears. -/
private lemma split_empirical_coupling {j n : ℕ} (hn : n ≠ 0) (B : Fin n → Fin j → ℝ)
    (π : Measure ((Fin j → ℝ) × (Fin j → ℝ))) (hπ : π.fst = empiricalLaw B) :
    ∃ σ : Fin n → Measure ((Fin j → ℝ) × (Fin j → ℝ)), (∑ i, σ i) = π ∧
      (∀ i, σ i Set.univ = (n : ℝ≥0∞)⁻¹) ∧ ∀ i, ∀ᵐ z ∂(σ i), z.1 = B i := by
  classical
  let R := Fin j → ℝ
  let rows : Finset R := Finset.univ.image B
  let E (b : R) : Set (R × R) := Prod.fst ⁻¹' {b}
  let count (b : R) := (Finset.univ.filter fun i => B i = b).card
  have hE (b : R) : MeasurableSet (E b) := measurable_fst (measurableSet_singleton b)
  have hmem (i : Fin n) : B i ∈ rows := Finset.mem_image_of_mem _ (Finset.mem_univ i)
  have hcount (b : R) (hb : b ∈ rows) : (count b : ℝ≥0∞) ≠ 0 := by
    obtain ⟨i, _, hi⟩ := Finset.mem_image.mp hb
    have hp : 0 < count b := Finset.card_pos.mpr ⟨i, Finset.mem_filter.mpr ⟨Finset.mem_univ _, hi⟩⟩
    exact_mod_cast hp.ne'
  have hmass (b : R) : π (E b) = (n : ℝ≥0∞)⁻¹ * (count b : ℝ≥0∞) := by
    dsimp only [E]
    rw [← Measure.fst_apply (ρ := π) (measurableSet_singleton b), hπ,
      empiricalLaw, if_neg hn, Measure.smul_apply, smul_eq_mul, Measure.finsetSum_apply]
    congr 1
    calc
      ∑ i, Measure.dirac (B i) {b} = ∑ i : Fin n, if B i = b then (1 : ℝ≥0∞) else 0 := by
        refine Finset.sum_congr rfl fun i _ => ?_
        simp only [Measure.dirac_apply' _ (measurableSet_singleton b), Set.indicator,
          Set.mem_singleton_iff, Pi.one_apply]
      _ = _ := by
        rw [← Finset.sum_filter, Finset.sum_const, nsmul_eq_mul, mul_one]
  have hsupp : ∀ᵐ z ∂π, z.1 ∈ rows := by
    have hr : MeasurableSet (↑rows : Set R) := rows.finite_toSet.measurableSet
    rw [ae_iff]
    change π (Prod.fst ⁻¹' (↑rows : Set R)ᶜ) = 0
    rw [← Measure.fst_apply (ρ := π) hr.compl, hπ, empiricalLaw, if_neg hn,
      Measure.smul_apply, Measure.finsetSum_apply]
    have hd (i : Fin n) : Measure.dirac (B i) (↑rows : Set R)ᶜ = 0 := by
      have hnot : B i ∉ (↑rows : Set R)ᶜ := fun h => h (hmem i)
      rw [Measure.dirac_apply' _ hr.compl, Set.indicator_of_notMem hnot]
    simp [hd]
  let σ (i : Fin n) : Measure (R × R) := ((count (B i) : ℝ≥0∞)⁻¹) • π.restrict (E (B i))
  refine ⟨σ, ?_, ?_, ?_⟩
  · apply Measure.ext
    intro S hS
    rw [Measure.finsetSum_apply]
    calc
      ∑ i, σ i S = ∑ b ∈ rows, ∑ i ∈ Finset.univ.filter (fun i => B i = b), σ i S :=
        (Finset.sum_fiberwise_of_maps_to (g := B) (fun i _ => hmem i) (fun i => σ i S)).symm
      _ = ∑ b ∈ rows, π (S ∩ E b) := by
        refine Finset.sum_congr rfl fun b hb => ?_
        calc
          _ = ∑ _i ∈ Finset.univ.filter (fun i => B i = b), (count b : ℝ≥0∞)⁻¹ * π (S ∩ E b) := by
            refine Finset.sum_congr rfl fun i hi => ?_
            dsimp only [σ]
            rw [Measure.smul_apply, smul_eq_mul, Measure.restrict_apply hS, (Finset.mem_filter.mp hi).2]
          _ = _ := by
            rw [Finset.sum_const, nsmul_eq_mul, ← mul_assoc]
            change (count b : ℝ≥0∞) * ((count b : ℝ≥0∞)⁻¹) * π (S ∩ E b) = _
            rw [mul_comm (count b : ℝ≥0∞) _, ENNReal.inv_mul_cancel (hcount b hb) (ENNReal.natCast_ne_top _), one_mul]
      _ = π (⋃ b ∈ rows, S ∩ E b) := by
        symm
        refine measure_biUnion_finset ?_ (fun b _ => hS.inter (hE b))
        intro b _ c _ hbc
        exact Set.disjoint_left.mpr fun z hz hz' =>
          hbc ((show z.1 = b from hz.2).symm.trans (show z.1 = c from hz'.2))
      _ = π S := by
        apply measure_congr
        filter_upwards [hsupp] with z hz
        simp only [Set.mem_iUnion, Set.mem_inter_iff]
        exact propext ⟨fun ⟨_, _, h, _⟩ => h, fun h => ⟨z.1, hz, h, rfl⟩⟩
  · intro i
    dsimp only [σ]
    rw [Measure.smul_apply, smul_eq_mul, Measure.restrict_apply MeasurableSet.univ, Set.univ_inter, hmass]
    rw [mul_left_comm, ENNReal.inv_mul_cancel (hcount _ (hmem i)) (ENNReal.natCast_ne_top _), mul_one]
  · intro i
    dsimp only [σ]
    rw [ae_iff, Measure.smul_apply]
    rw [show (π.restrict (E (B i))) {z | ¬ z.1 = B i} = 0 from
      ae_iff.1 (ae_restrict_mem (hE (B i))), smul_zero]

/-- The Euclidean mean square of paired rows is the normalized trace mean square. -/
private lemma paired_row_cost {j n : ℕ} (hn : 0 < n) (A B : Fin n → Fin j → ℝ) :
    ((n : ℝ≥0∞)⁻¹ * ∑ i, rowDistance (A i) (B i) ^ (2 : ℝ)) ^ (1 / 2 : ℝ) =
      ENNReal.ofReal (traceDistance A B) := by
  let d (i : Fin n) : ℝ := ∑ c, (A i c - B i c) ^ 2
  have hd (i : Fin n) : 0 ≤ d i := Finset.sum_nonneg fun _ _ => sq_nonneg _
  have hrow (i : Fin n) : rowDistance (A i) (B i) ^ (2 : ℝ) = ENNReal.ofReal (d i) := by
    rw [rowDistance, edist_dist, ENNReal.rpow_two, ← ENNReal.ofReal_pow dist_nonneg, EuclideanSpace.dist_sq_eq]
    change ENNReal.ofReal (∑ c, dist (A i c) (B i c) ^ 2) = ENNReal.ofReal (d i)
    simp only [d, Real.dist_eq, sq_abs]
  have htrace : traceDistance A B = Real.sqrt ((∑ i, d i) / (n : ℝ)) := by
    unfold traceDistance Stab.ms
    rw [← Finset.sum_div]
    congr 1
    simp only [d]
    rw [Finset.sum_comm]
  have hn₀ : (0 : ℝ) < n := by exact_mod_cast hn
  have hs : 0 ≤ (∑ i, d i) / (n : ℝ) := div_nonneg (Finset.sum_nonneg fun i _ => hd i) hn₀.le
  rw [htrace, Real.sqrt_eq_rpow, ← ENNReal.ofReal_rpow_of_nonneg (p := 1 / 2) hs (by norm_num),
    ENNReal.ofReal_div_of_pos hn₀, ENNReal.ofReal_natCast]
  simp_rw [hrow]
  rw [← ENNReal.ofReal_sum_of_nonneg (fun i _ => hd i),
    div_eq_mul_inv (ENNReal.ofReal (∑ i, d i)) (n : ℝ≥0∞), mul_comm ((n : ℝ≥0∞)⁻¹)]

/-- The two empirical errors differ by at most the paired row error, P74 (V), [TP4b:lem:otimes_tp_comparison]. -/
theorem wasserstein_sampling_comparison {j n : ℕ} (A B : Fin n → Fin j → ℝ)
    (ν : Measure (Fin j → ℝ)) [IsProbabilityMeasure ν] :
    wasserstein 2 (empiricalLaw A) ν ≤ ENNReal.ofReal (traceDistance A B) +
      wasserstein 2 (empiricalLaw B) ν := by
  classical
  by_cases hn : n = 0
  · simp only [empiricalLaw, if_pos hn]
    exact le_add_left le_rfl
  -- Move the fixed paired cost across the inequality before taking the infimum.
  apply tsub_le_iff_left.mp
  refine le_iInf fun π => le_iInf fun hπ => le_iInf fun hν => ?_
  apply tsub_le_iff_left.mpr
  obtain ⟨σ, hσsum, hσmass, hσrow⟩ := split_empirical_coupling hn B π hπ
  let R := Fin j → ℝ
  let S := Fin n × (R × R)
  let insertIndex (i : Fin n) (z : R × R) : S := (i, z)
  have hinsert (i : Fin n) : Measurable (insertIndex i) := measurable_const.prodMk measurable_id
  let τ : Measure S := ∑ i, (σ i).map (insertIndex i)
  let pair (z : S) : R × R := (A z.1, z.2.2)
  have hpair : Measurable pair := ((measurable_of_finite A).comp measurable_fst).prodMk
    (measurable_snd.comp measurable_snd)
  let π' := τ.map pair
  have hmap (f : S → R) (hf : Measurable f) : τ.map f = ∑ i, (σ i).map (fun z => f (i, z)) := by
    apply Measure.ext
    intro t ht
    rw [Measure.map_apply hf ht]
    dsimp only [τ]
    simp only [Measure.finsetSum_apply]
    refine Finset.sum_congr rfl fun i _ => ?_
    rw [Measure.map_apply (hinsert i) (hf ht)]
    exact (Measure.map_apply (hf.comp (hinsert i)) ht).symm
  have hfst' : π'.fst = empiricalLaw A := by
    change (τ.map pair).map Prod.fst = _
    rw [Measure.map_map measurable_fst hpair, hmap _ (measurable_fst.comp hpair)]
    change (∑ i, (σ i).map (fun _ => A i)) = _
    simp only [Measure.map_const, hσmass, empiricalLaw, if_neg hn, Finset.smul_sum]
  have hsnd' : π'.snd = ν := by
    change (τ.map pair).map Prod.snd = _
    rw [Measure.map_map measurable_snd hpair, hmap _ (measurable_snd.comp hpair)]
    change (∑ i, (σ i).map Prod.snd) = _
    apply Measure.ext
    intro t ht
    rw [← hν, Measure.snd_apply (ρ := π) ht, ← hσsum]
    simp only [Measure.finsetSum_apply]
    exact Finset.sum_congr rfl fun i _ => Measure.map_apply measurable_snd ht
  have hτ (f : S → ℝ≥0∞) (hf : Measurable f) :
      (∫⁻ z, f z ∂τ) = ∑ i, ∫⁻ z, f (i, z) ∂(σ i) := by
    dsimp only [τ]
    rw [lintegral_finsetSum_measure]
    exact Finset.sum_congr rfl fun i _ => lintegral_map hf (hinsert i)
  let F (z : S) := rowDistance (A z.1) (B z.1)
  let G (z : S) := rowDistance (B z.1) z.2.2
  let cost (z : R × R) := rowDistance z.1 z.2 ^ (2 : ℝ)
  have hto : Continuous (WithLp.toLp 2 : R → EuclideanSpace ℝ (Fin j)) := PiLp.continuous_toLp 2 _
  have hrow : Measurable (fun z : R × R => rowDistance z.1 z.2) :=
    ((hto.comp continuous_fst).edist (hto.comp continuous_snd)).measurable
  have hF : Measurable F :=
    Measurable.comp (g := fun i : Fin n => rowDistance (A i) (B i)) (f := fun z : S => z.1)
      (measurable_of_finite _) measurable_fst
  have hG : Measurable G :=
    Measurable.comp (g := fun z : R × R => rowDistance z.1 z.2) (f := fun z : S => (B z.1, z.2.2))
      hrow (((measurable_of_finite B).comp measurable_fst).prodMk (measurable_snd.comp measurable_snd))
  have hcost : Measurable cost := by simpa only [cost, ENNReal.rpow_two, pow_two] using hrow.fun_mul hrow
  have hFint : (∫⁻ z, F z ^ (2 : ℝ) ∂τ) ^ (1 / 2 : ℝ) = ENNReal.ofReal (traceDistance A B) := by
    rw [hτ _ (by simpa only [ENNReal.rpow_two, pow_two] using hF.fun_mul hF)]
    change (∑ i, ∫⁻ _z, rowDistance (A i) (B i) ^ (2 : ℝ) ∂(σ i)) ^ (1 / 2 : ℝ) = _
    simp only [lintegral_const, hσmass]
    simp_rw [mul_comm (_ ^ (2 : ℝ)) ((n : ℝ≥0∞)⁻¹)]
    rw [← Finset.mul_sum]
    exact paired_row_cost (Nat.pos_of_ne_zero hn) A B
  have hGint : (∫⁻ z, G z ^ (2 : ℝ) ∂τ) = ∫⁻ z, cost z ∂π := by
    rw [hτ _ (by simpa only [ENNReal.rpow_two, pow_two] using hG.fun_mul hG), ← hσsum, lintegral_finsetSum_measure]
    refine Finset.sum_congr rfl fun i _ => lintegral_congr_ae ?_
    filter_upwards [hσrow i] with z hz
    simp only [G, cost, hz]
  calc
    wasserstein 2 (empiricalLaw A) ν ≤ (∫⁻ z, cost z ∂π') ^ (1 / 2 : ℝ) :=
      iInf_le_of_le π' (iInf_le_of_le hfst' (iInf_le _ hsnd'))
    _ = (∫⁻ z, cost (pair z) ∂τ) ^ (1 / 2 : ℝ) := by
      dsimp only [π']
      rw [lintegral_map hcost hpair]
    _ ≤ (∫⁻ z, (F + G) z ^ (2 : ℝ) ∂τ) ^ (1 / 2 : ℝ) := by
      apply ENNReal.rpow_le_rpow (z := 1 / 2) _ (by norm_num)
      apply lintegral_mono
      intro z
      apply ENNReal.rpow_le_rpow (z := 2) _ (by norm_num)
      exact edist_triangle (WithLp.toLp 2 (A z.1) : EuclideanSpace ℝ (Fin j))
        (WithLp.toLp 2 (B z.1)) (WithLp.toLp 2 z.2.2)
    _ ≤ (∫⁻ z, F z ^ (2 : ℝ) ∂τ) ^ (1 / 2 : ℝ) + (∫⁻ z, G z ^ (2 : ℝ) ∂τ) ^ (1 / 2 : ℝ) :=
      ENNReal.lintegral_Lp_add_le (p := 2) hF.aemeasurable hG.aemeasurable (by norm_num)
    _ = ENNReal.ofReal (traceDistance A B) + (∫⁻ z, cost z ∂π) ^ (1 / 2 : ℝ) := by rw [hFint, hGint]

open ProbabilityTheory in
/-- The standard normal density is bounded by one half on every translated interval. -/
private lemma gaussian_interval_mass_le (a r : ℝ) :
    gaussianReal 0 1 (Set.Icc (a - r) (a + r)) ≤ ENNReal.ofReal r := by
  have hs : (2 : ℝ) ≤ Real.sqrt (2 * Real.pi) :=
    Real.le_sqrt_of_sq_le (by linarith [Real.pi_gt_three])
  have hpdf (x : ℝ) : gaussianPDF 0 1 x ≤ ENNReal.ofReal (1 / 2 : ℝ) := by
    rw [gaussianPDF]
    apply ENNReal.ofReal_le_ofReal
    rw [gaussianPDFReal_def]
    simp only [NNReal.coe_one, mul_one, sub_zero]
    have hExp : Real.exp (-(x ^ 2) / 2) ≤ 1 := by
      exact Real.exp_le_one_iff.mpr
        (div_nonpos_of_nonpos_of_nonneg (neg_nonpos.mpr (sq_nonneg x)) (by norm_num))
    calc
      _ ≤ (Real.sqrt (2 * Real.pi))⁻¹ * 1 :=
        mul_le_mul_of_nonneg_left hExp (inv_nonneg.mpr (Real.sqrt_nonneg _))
      _ = 1 / Real.sqrt (2 * Real.pi) := by rw [mul_one, one_div]
      _ ≤ _ := div_le_div_of_nonneg_left zero_le_one (by norm_num) hs
  rw [gaussianReal_apply 0 (v := 1) one_ne_zero]
  calc
    _ ≤ ∫⁻ _ in Set.Icc (a - r) (a + r), ENNReal.ofReal (1 / 2 : ℝ) := lintegral_mono hpdf
    _ = _ := by
      rw [lintegral_const, Measure.restrict_apply_univ, Real.volume_Icc,
        ← ENNReal.ofReal_mul (by norm_num : (0 : ℝ) ≤ 1 / 2)]
      exact congrArg ENNReal.ofReal (by ring)

/-- The iid Gaussian ket has an n⁻¹ᐟᵈ sampling floor for all q ≥ 1, P74 (V), [TP4b:1241-1246]. -/
theorem gaussian_quantization_floor {d n : ℕ} (hd : 0 < d) (hn : 0 < n)
    (A : Fin n → Fin d → ℝ) {q : ℝ} (hq : 1 ≤ q) :
    ENNReal.ofReal ((1 / 4 : ℝ) * (n : ℝ) ^ (-(1 / (d : ℝ)))) ≤
      wasserstein q (empiricalLaw A) (stdPi d) := by
  classical
  have hnR : 0 < (n : ℝ) := by exact_mod_cast hn
  have hdR : 0 < (d : ℝ) := by exact_mod_cast hd
  have hq0 : 0 < q := lt_of_lt_of_le zero_lt_one hq
  let r : ℝ := (1 / 2) * (n : ℝ) ^ (-(1 / (d : ℝ)))
  have hr : 0 < r := mul_pos (by norm_num) (Real.rpow_pos_of_pos hnR _)
  have hscale : r / 2 = (1 / 4 : ℝ) * (n : ℝ) ^ (-(1 / (d : ℝ))) := by
    dsimp [r]
    ring
  have hrpow : (n : ℝ) * r ^ d = (1 / 2 : ℝ) ^ d := by
    have hexp : -(1 / (d : ℝ)) * (d : ℝ) = -1 := by
      rw [one_div, neg_mul, inv_mul_cancel₀ hdR.ne']
    dsimp [r]
    rw [mul_pow, ← Real.rpow_natCast ((n : ℝ) ^ (-(1 / (d : ℝ)))) d,
      ← Real.rpow_mul hnR.le, hexp, Real.rpow_neg_one]
    calc
      _ = (1 / 2 : ℝ) ^ d * ((n : ℝ) * (n : ℝ)⁻¹) := by ring
      _ = _ := by rw [mul_inv_cancel₀ hnR.ne', mul_one]
  have hhalf_pow : (1 / 2 : ℝ) ^ d ≤ (1 / 2 : ℝ) := by
    have hd1 : (1 : ℝ) ≤ d := by exact_mod_cast (Nat.succ_le_of_lt hd)
    calc
      (1 / 2 : ℝ) ^ d = (1 / 2 : ℝ) ^ (d : ℝ) := (Real.rpow_natCast _ _).symm
      _ ≤ (1 / 2 : ℝ) ^ (1 : ℝ) := Real.rpow_le_rpow_of_exponent_ge (by norm_num) (by norm_num) hd1
      _ = _ := Real.rpow_one _
  let half : ℝ≥0∞ := ENNReal.ofReal (1 / 2 : ℝ)
  have hhalf_le : half ≤ 1 := by
    rw [← ENNReal.ofReal_one]
    exact ENNReal.ofReal_le_ofReal (by norm_num)
  let cube (i : Fin n) : Set (Fin d → ℝ) :=
    Set.pi Set.univ (fun j => Set.Icc (A i j - r) (A i j + r))
  let covered : Set (Fin d → ℝ) := ⋃ i, cube i
  have hcovered : MeasurableSet covered :=
    MeasurableSet.iUnion fun i =>
      MeasurableSet.pi Set.countable_univ fun _ _ => measurableSet_Icc
  have hcube (i : Fin n) : stdPi d (cube i) ≤ ENNReal.ofReal r ^ d := by
    simp only [stdPi, cube, Measure.pi_pi]
    calc
      _ ≤ ∏ _ : Fin d, ENNReal.ofReal r :=
        Finset.prod_le_prod fun j _ => gaussian_interval_mass_le (A i j) r
      _ = _ := by simp only [Finset.prod_const, Finset.card_univ, Fintype.card_fin]
  have hmass : stdPi d covered ≤ half := by
    calc
      stdPi d covered ≤ ∑ i, stdPi d (cube i) := by
        simpa only [tsum_fintype] using (measure_iUnion_le (μ := stdPi d) cube)
      _ ≤ ∑ _ : Fin n, ENNReal.ofReal r ^ d := Finset.sum_le_sum fun i _ => hcube i
      _ = (n : ℝ≥0∞) * ENNReal.ofReal r ^ d := by
        simp only [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
      _ = ENNReal.ofReal ((n : ℝ) * r ^ d) := by
        rw [ENNReal.ofReal_mul hnR.le, ENNReal.ofReal_pow hr.le, ENNReal.ofReal_natCast]
      _ ≤ half := by
        rw [hrpow]
        exact ENNReal.ofReal_le_ofReal hhalf_pow
  rw [← hscale, wasserstein]
  refine le_iInf fun π => le_iInf fun hπ₁ => le_iInf fun hπ₂ => ?_
  have hRange : MeasurableSet (Set.range A) := (Set.finite_range A).measurableSet
  have hfirst : ∀ᵐ z ∂π, z.1 ∈ Set.range A := by
    rw [ae_iff]
    change π (Prod.fst ⁻¹' (Set.range A)ᶜ) = 0
    rw [← Measure.fst_apply hRange.compl, hπ₁, empiricalLaw, if_neg hn.ne']
    have hdirac (i : Fin n) : Measure.dirac (A i) (Set.range A)ᶜ = 0 := by
      have hi : A i ∉ (Set.range A)ᶜ := fun h => h ⟨i, rfl⟩
      rw [Measure.dirac_apply' _ hRange.compl, Set.indicator_of_notMem hi]
    simp only [Measure.smul_apply, smul_eq_mul, Measure.finsetSum_apply, hdirac,
      Finset.sum_const_zero, mul_zero]
  let far : Set ((Fin d → ℝ) × (Fin d → ℝ)) := Prod.snd ⁻¹' coveredᶜ
  have hfar : MeasurableSet far := measurable_snd hcovered.compl
  have hfar_mass : half ≤ π far := by
    change half ≤ π (Prod.snd ⁻¹' coveredᶜ)
    rw [← Measure.snd_apply hcovered.compl, hπ₂,
      measure_compl hcovered (measure_ne_top _ _), measure_univ]
    calc
      half = 1 - half := by
        dsimp [half]
        rw [← ENNReal.ofReal_one, ← ENNReal.ofReal_sub 1 (by norm_num : (0 : ℝ) ≤ 1 / 2)]
        exact congrArg ENNReal.ofReal (by norm_num)
      _ ≤ _ := tsub_le_tsub_left hmass _
  have hcost_far : ∀ᵐ z ∂π.restrict far, ENNReal.ofReal r ^ q ≤ rowDistance z.1 z.2 ^ q := by
    filter_upwards [ae_restrict_of_ae hfirst, ae_restrict_mem hfar] with z hzA hzfar
    apply ENNReal.rpow_le_rpow _ hq0.le
    by_contra hnot
    let x : EuclideanSpace ℝ (Fin d) := WithLp.toLp 2 z.1
    let y : EuclideanSpace ℝ (Fin d) := WithLp.toLp 2 z.2
    have hdist : dist x y < r := by
      by_contra h
      apply hnot
      change ENNReal.ofReal r ≤ edist x y
      rw [edist_dist]
      exact ENNReal.ofReal_le_ofReal (le_of_not_gt h)
    obtain ⟨i, hi⟩ := hzA
    change z.2 ∉ covered at hzfar
    apply hzfar
    refine Set.mem_iUnion.2 ⟨i, ?_⟩
    intro j _
    have hcoord : |A i j - z.2 j| ≤ dist x y := by
      rw [hi, ← Real.dist_eq]
      exact PiLp.dist_apply_le x y j
    have habs := abs_le.mp (hcoord.trans hdist.le)
    exact ⟨by linarith only [habs.2], by linarith only [habs.1]⟩
  have hcost : ENNReal.ofReal (r / 2) ^ q ≤ ∫⁻ z, rowDistance z.1 z.2 ^ q ∂π := by
    calc
      ENNReal.ofReal (r / 2) ^ q = ENNReal.ofReal r ^ q * half ^ q := by
        rw [show r / 2 = r * (1 / 2) by ring, ENNReal.ofReal_mul hr.le,
          ENNReal.mul_rpow_of_nonneg _ _ hq0.le]
      _ ≤ ENNReal.ofReal r ^ q * half := by
        exact mul_le_mul_right
          ((ENNReal.rpow_le_rpow_of_exponent_ge hhalf_le hq).trans_eq (ENNReal.rpow_one _)) _
      _ ≤ ENNReal.ofReal r ^ q * π far := mul_le_mul_right hfar_mass _
      _ = ∫⁻ _ in far, ENNReal.ofReal r ^ q ∂π := by
        rw [lintegral_const, Measure.restrict_apply_univ]
      _ ≤ ∫⁻ z in far, rowDistance z.1 z.2 ^ q ∂π := lintegral_mono_ae hcost_far
      _ ≤ ∫⁻ z, rowDistance z.1 z.2 ^ q ∂π :=
        lintegral_mono' Measure.restrict_le_self le_rfl
  have hroot : q * (1 / q) = 1 := by rw [one_div, mul_inv_cancel₀ hq0.ne']
  calc
    ENNReal.ofReal (r / 2) = (ENNReal.ofReal (r / 2) ^ q) ^ (1 / q) := by
      rw [← ENNReal.rpow_mul, hroot, ENNReal.rpow_one]
    _ ≤ _ := ENNReal.rpow_le_rpow hcost (by positivity)

-- P74 (V) couples to iid ket rows. Three initial vectors already have the joint input ket N(0,I₃) [TP4b:1101-1105].
/-- Pair the three actual Gaussian inputs with themselves at the same row index. -/
theorem gaussian_input_sampling_floor (M : ℕ) {n : ℕ} (hn : 0 < n) :
    MeasurePreserving (Prod.fst : PrimitiveDraw M 3 n → _) (primitiveLaw M 3 n)
      (Measure.pi fun _ : Fin n => stdPi 3) ∧
    ∀ x : PrimitiveDraw M 3 n, traceDistance x.1 x.1 = 0 ∧
      ENNReal.ofReal ((1 / 4 : ℝ) * (n : ℝ) ^ (-(1 / 3 : ℝ))) ≤ wasserstein 2 (empiricalLaw x.1) (stdPi 3) := by
  refine ⟨measurePreserving_fst, fun x => ?_⟩
  constructor
  · simp [traceDistance, Stab.ms]
  · exact gaussian_quantization_floor (by decide : 0 < 3) hn x.1 (by norm_num)

end TensorEngine.Programs.OuterNG
