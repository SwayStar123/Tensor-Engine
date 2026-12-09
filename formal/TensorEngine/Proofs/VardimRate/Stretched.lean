/- P444 §4 item 4, the sharp forward concentration: events whose complements have mass `K exp (-a (min n)^β)` for
   some `a > 0` form a filter, so the pathwise forward recursion (`Forward.sampleFactor_tendsto_of`) carries the
   exponent of its fixed class averages: Gram tests of degree `2p + 1` from two MatMuls on, the test of degree `pψ`. -/
import TensorEngine.Proofs.VardimRate.Forward
import TensorEngine.Proofs.VardimRate.SubWeibull

open MeasureTheory Filter
open scoped NNReal ENNReal Topology

noncomputable section

namespace TensorEngine.VardimReal

open Programs

variable {C : Type} [Fintype C] [Nonempty C]

/-- P444's class-sharp forward exponent (W1/W2 attain it): `min(1, 2/(pψ+1))` with at most one MatMul, `min(1, 1/(p+1), 2/(pψ+1))` from two
    on. -/
def forwardExponent (T p pψ : ℕ) : ℝ :=
  if T ≤ 1 then min 1 (2 / ((pψ : ℝ) + 1)) else min 1 (min (1 / ((p : ℝ) + 1)) (2 / ((pψ : ℝ) + 1)))

theorem forwardExponent_pos (T p pψ : ℕ) : 0 < forwardExponent T p pψ := by
  unfold forwardExponent
  split_ifs
  · exact lt_min one_pos (by positivity)
  · exact lt_min one_pos (lt_min (by positivity) (by positivity))

theorem forwardExponent_le_one (T p pψ : ℕ) : forwardExponent T p pψ ≤ 1 := by
  unfold forwardExponent
  split_ifs
  · exact min_le_left _ _
  · exact min_le_left _ _

/-- More MatMuls never raise the exponent. -/
theorem forwardExponent_anti {T D : ℕ} (h : T ≤ D) (p pψ : ℕ) : forwardExponent D p pψ ≤ forwardExponent T p pψ := by
  unfold forwardExponent
  by_cases hD : D ≤ 1
  · rw [if_pos hD, if_pos (h.trans hD)]
    exact le_rfl
  · by_cases hT : T ≤ 1
    · rw [if_neg hD, if_pos hT]
      exact min_le_min le_rfl (min_le_right _ _)
    · rw [if_neg hD, if_neg hT]
      exact le_rfl

/-- A bound `K exp (-a (min n)^β)` with some `a > 0`, uniformly over positive profiles. -/
def StretchedBound (β : ℝ) (bad : (C → ℕ) → ℝ≥0∞) : Prop :=
  ∃ a > (0 : ℝ), ∃ K : ℝ≥0, ∀ n : C → ℕ, (∀ c, 0 < n c) →
    bad n ≤ (K : ℝ≥0∞) * ENNReal.ofReal (Real.exp (-(a * (minDim n : ℝ) ^ β)))

namespace Forward

variable {T : ℕ}

/-- All fixed-threshold errors of a statistic on the innovation space have the stretched profile rate. -/
def TracksExp {V : Type*} [SeminormedAddCommGroup V] (β : ℝ) (T : ℕ)
    (X : (n : C → ℕ) → Seeds n T → V) (x : V) : Prop :=
  ∀ ε > (0 : ℝ), StretchedBound β fun n => Limits.weightLaw (outerWidth n) T {E | ε ≤ ‖X n E - x‖}

/-- Events whose complements have the stretched profile rate form a filter: the union bound keeps the smaller `a`. -/
theorem exists_stretched_filter (β : ℝ) :
    ∃ l : Filter (Σ n : C → ℕ, Seeds n T), ∀ p : (Σ n : C → ℕ, Seeds n T) → Prop,
      (∀ᶠ z in l, p z) ↔ StretchedBound β (fun n => Limits.weightLaw (outerWidth n) T {E | ¬ p ⟨n, E⟩}) := by
  let P (U : Set (Σ n : C → ℕ, Seeds n T)) : Prop :=
    StretchedBound β fun n => Limits.weightLaw (outerWidth n) T {E : Seeds n T | Sigma.mk n E ∈ U}
  refine ⟨Filter.comk P ⟨1, one_pos, 0, fun _ _ => by simp⟩
    (fun V ⟨a, ha, K, hK⟩ U hUV => ⟨a, ha, K, fun n hn => (measure_mono fun _ hE => hUV hE).trans (hK n hn)⟩)
    (fun U ⟨a, ha, K, hK⟩ V ⟨a', ha', K', hK'⟩ => ?_), fun _ => Iff.rfl⟩
  -- The smaller rate exponent bounds both terms of the union bound.
  refine ⟨min a a', lt_min ha ha', K + K', fun n hn => ?_⟩
  have hr : 0 ≤ (minDim n : ℝ) ^ β := Real.rpow_nonneg (Nat.cast_nonneg _) β
  have h1 : Real.exp (-(a * (minDim n : ℝ) ^ β)) ≤ Real.exp (-(min a a' * (minDim n : ℝ) ^ β)) :=
    Real.exp_le_exp.2 (neg_le_neg (mul_le_mul_of_nonneg_right (min_le_left a a') hr))
  have h2 : Real.exp (-(a' * (minDim n : ℝ) ^ β)) ≤ Real.exp (-(min a a' * (minDim n : ℝ) ^ β)) :=
    Real.exp_le_exp.2 (neg_le_neg (mul_le_mul_of_nonneg_right (min_le_right a a') hr))
  refine (measure_union_le _ _).trans ?_
  calc
    Limits.weightLaw (outerWidth n) T {E : Seeds n T | Sigma.mk n E ∈ U} +
        Limits.weightLaw (outerWidth n) T {E : Seeds n T | Sigma.mk n E ∈ V}
        ≤ (K : ℝ≥0∞) * ENNReal.ofReal (Real.exp (-(min a a' * (minDim n : ℝ) ^ β))) +
          (K' : ℝ≥0∞) * ENNReal.ofReal (Real.exp (-(min a a' * (minDim n : ℝ) ^ β))) :=
      add_le_add ((hK n hn).trans (mul_le_mul_right (ENNReal.ofReal_le_ofReal h1) _))
        ((hK' n hn).trans (mul_le_mul_right (ENNReal.ofReal_le_ofReal h2) _))
    _ = ((K + K' : ℝ≥0) : ℝ≥0∞) * ENNReal.ofReal (Real.exp (-(min a a' * (minDim n : ℝ) ^ β))) := by
      rw [ENNReal.coe_add, add_mul]

theorem TracksExp.tendsto {V : Type*} [SeminormedAddCommGroup V] {β : ℝ} {X : (n : C → ℕ) → Seeds n T → V}
    {x : V} (hX : TracksExp β T X x) {l : Filter (Σ n : C → ℕ, Seeds n T)}
    (hl : ∀ p : (Σ n : C → ℕ, Seeds n T) → Prop,
      (∀ᶠ z in l, p z) ↔ StretchedBound β (fun n => Limits.weightLaw (outerWidth n) T {E | ¬ p ⟨n, E⟩})) :
    Tendsto (fun z => X z.1 z.2) l (𝓝 x) :=
  Metric.tendsto_nhds.mpr fun δ hδ => (hl _).2 (by simpa only [dist_eq_norm, not_lt] using hX δ hδ)

theorem tracksExp_of_tendsto {V : Type*} [SeminormedAddCommGroup V] {β : ℝ} {X : (n : C → ℕ) → Seeds n T → V}
    {x : V} (h : ∀ l : Filter (Σ n : C → ℕ, Seeds n T), (∀ p : (Σ n : C → ℕ, Seeds n T) → Prop,
      (∀ᶠ z in l, p z) ↔ StretchedBound β (fun n => Limits.weightLaw (outerWidth n) T {E | ¬ p ⟨n, E⟩})) →
        Tendsto (fun z => X z.1 z.2) l (𝓝 x)) :
    TracksExp β T X x := by
  intro ε hε
  obtain ⟨l, hl⟩ := exists_stretched_filter (C := C) (T := T) β
  simpa only [dist_eq_norm, not_lt] using (hl _).1 (Metric.tendsto_nhds.mp (h l hl) ε hε)

/-- A fixed class average of a test of degree `q` (growth `q + 1`) has every exponent `β ≤ min(1, 2/(q+1))`. -/
theorem fixed_class_average_tracksExp {k : ℕ} (hk : k ≤ T) (c : C) (f : (Fin k → ℝ) → ℝ) {L : ℝ} {q : ℕ}
    (hf : Limits.PseudoLipschitz f L q) {β : ℝ} (hβ0 : 0 < β) (hβ : β ≤ min 1 (2 / ((q : ℝ) + 1))) :
    TracksExp β T (fun n E => rowAverage n c f E) (∫ ξ, f ξ ∂stdPi k) := by
  intro ε hε
  let α : ℝ := min 1 (2 / ((q : ℝ) + 1))
  have hα0 : 0 < α := lt_min one_pos (by positivity)
  have hα1 : α ≤ 1 := min_le_left _ _
  -- The polynomial growth of f gives a finite stretched-exponential moment at exponent α.
  obtain ⟨a₀, ha₀, hexp⟩ := integrable_exp_rpow_of_growth hf.continuous.measurable (A := |f 0| + |L|) hf.growth
  obtain ⟨a, ha, K, hK, htail⟩ := iid_average_stretched_tail (stdPi k) f hf.continuous.measurable
    ha₀ hα0 hα1 hexp hε
  refine ⟨a, ha, K.toNNReal, fun n hn => ?_⟩
  let bad := {X : Fin (n c) → Fin k → ℝ | ε ≤ |(∑ i, f (X i)) / n c - ∫ ξ, f ξ ∂stdPi k|}
  have hm : Measurable (fun X : Fin (n c) → Fin k → ℝ => ∑ i, f (X i)) :=
    Finset.measurable_sum Finset.univ fun i _ => hf.continuous.measurable.comp (measurable_pi_apply i)
  have hbad : MeasurableSet bad := measurableSet_le measurable_const (((hm.div_const _).sub_const _).abs)
  -- Transport the deviation event to an iid sample of exactly the class width.
  simp only [Real.norm_eq_abs]
  change Limits.weightLaw (outerWidth n) T
    ((fun (E : Seeds n T) i => prefixRows (n := n) k E (rowIndex n c i)) ⁻¹' bad) ≤ _
  rw [(classPrefix_measurePreserving hk n c).measure_preimage hbad.nullMeasurableSet]
  refine (htail (n c) (hn c)).trans ?_
  -- Both the width and the exponent shrink from (n c)^α to (minDim n)^β.
  have hminc : (minDim n : ℝ) ≤ (n c : ℝ) := Nat.cast_le.2 (Finset.inf'_le n (Finset.mem_univ c))
  have hnc1 : (1 : ℝ) ≤ (n c : ℝ) := Nat.one_le_cast.2 (Nat.succ_le_of_lt (hn c))
  have hpow : (minDim n : ℝ) ^ β ≤ (n c : ℝ) ^ α :=
    (Real.rpow_le_rpow (Nat.cast_nonneg _) hminc hβ0.le).trans
      (Real.rpow_le_rpow_of_exponent_le hnc1 hβ)
  have hexple : Real.exp (-(a * (n c : ℝ) ^ α)) ≤ Real.exp (-(a * (minDim n : ℝ) ^ β)) :=
    Real.exp_le_exp.2 (neg_le_neg (mul_le_mul_of_nonneg_left hpow ha.le))
  rw [ENNReal.ofReal_mul hK]
  exact mul_le_mul_right (ENNReal.ofReal_le_ofReal hexple) _

end Forward

variable [DecidableEq C] (S : Spec C) {T : ℕ} {L Lψ : ℝ} {p pψ : ℕ}

/-- P444 §4 item 4 (A Thm 1.2, B Thm T1.A2), forward moment-free programs on all positive profiles, no balanced box:
    at each tolerance the deviation from TP1's ratio-free limit has probability `K exp (-a (min n)^β)` with `β` the
    class-sharp forward exponent. The constant `a` depends on `ε`; its ε-dependence is not given. -/
theorem vardim_forward_stretched_rate (P : PLProgram S T L p) (hf : S.Forward T) (c : C)
    (ψ : (Fin T → ℝ) → ℝ) (hψ : Limits.PseudoLipschitz ψ Lψ pψ) (ε : ℝ) (hε : 0 < ε) :
    StretchedBound (forwardExponent T p pψ) fun n =>
      law S n {W | ε ≤ |empiricalAverage S n (execute S n W T) c ψ - S.realLimit (fun _ => 1) c ψ|} := by
  obtain ⟨l, hl⟩ := Forward.exists_stretched_filter (C := C) (T := T) (forwardExponent T p pψ)
  -- Positivity and exact zero pivots hold eventually along the stretched filter with constant 0.
  have hpos : ∀ᶠ z in l, ∀ b, 0 < z.1 b := by
    refine (hl _).2 ⟨1, one_pos, 0, fun n hn => ?_⟩
    exact (measure_mono_null (fun E hE => (hE hn).elim) measure_empty).le.trans zero_le
  have hzero : ∀ k ≤ T, ∀ u < k, cholRec S.mat (Forward.refGram S T k) u u = 0 →
      ∀ᶠ z in l, cholRec S.mat (Forward.sampleGram S z.1 T k z.2) u u = 0 := by
    intro k hk u hu h0
    refine (hl _).2 ⟨1, one_pos, 0, fun n hn => ?_⟩
    simpa only [ENNReal.coe_zero, zero_mul] using
      (ae_iff.mp (Forward.ae_sample_zero_pivot S P hf hu hk h0 n hn)).le
  -- Degree cap: Gram tests of degree 2p + 1 arise only when T ≥ 2.
  let d : ℕ := if 2 ≤ T then max (2 * p + 1) pψ else pψ
  have hd : 2 ≤ T → 2 * p + 1 ≤ d := fun hT => by
    dsimp only [d]
    rw [if_pos hT]
    exact le_max_left _ _
  have hψd : pψ ≤ d := by
    dsimp only [d]
    split_ifs
    · exact le_max_right _ _
    · exact le_rfl
  -- Every test of degree at most d has stretched exponent at least forwardExponent T p pψ.
  have hβ_le {q : ℕ} (hq : q ≤ d) : forwardExponent T p pψ ≤ min 1 (2 / ((q : ℝ) + 1)) := by
    unfold forwardExponent
    by_cases hT : T ≤ 1
    · have hT' : ¬ 2 ≤ T := by omega
      simp only [d, if_neg hT'] at hq
      rw [if_pos hT]
      refine min_le_min le_rfl (div_le_div_of_nonneg_left zero_le_two (by positivity) ?_)
      have hqR : (q : ℝ) ≤ (pψ : ℝ) := Nat.cast_le.2 hq
      linarith
    · have hT' : 2 ≤ T := by omega
      simp only [d, if_pos hT'] at hq
      rw [if_neg hT]
      rcases le_max_iff.1 hq with hq1 | hq2
      · refine min_le_min le_rfl ((min_le_left _ _).trans ?_)
        rw [div_le_div_iff₀ (by positivity) (by positivity)]
        have hqR : (q : ℝ) ≤ 2 * (p : ℝ) + 1 := by exact_mod_cast hq1
        linarith
      · refine min_le_min le_rfl ((min_le_right _ _).trans
          (div_le_div_of_nonneg_left zero_le_two (by positivity) ?_))
        have hqR : (q : ℝ) ≤ (pψ : ℝ) := Nat.cast_le.2 hq2
        linarith
  -- Fixed class averages converge along l for degree ≤ d, and trivially at k = 0.
  have hfix : ∀ k ≤ T, ∀ (b : C) (g : (Fin k → ℝ) → ℝ) (Lg : ℝ) (q : ℕ),
      Limits.PseudoLipschitz g Lg q → k = 0 ∨ q ≤ d →
        Tendsto (fun z : Σ n : C → ℕ, Forward.Seeds n T => Forward.rowAverage z.1 b g z.2) l
          (𝓝 (∫ ξ, g ξ ∂stdPi k)) := by
    intro k hk b g Lg q hg hq
    rcases hq with rfl | hqd
    · have hconst (ξ : Fin 0 → ℝ) : g ξ = g Fin.elim0 := congrArg g (Subsingleton.elim ξ Fin.elim0)
      have hint : (∫ ξ, g ξ ∂stdPi 0) = g Fin.elim0 := by
        calc
          (∫ ξ, g ξ ∂stdPi 0) = ∫ _ : Fin 0 → ℝ, g Fin.elim0 ∂stdPi 0 :=
            integral_congr_ae (ae_of_all _ hconst)
          _ = g Fin.elim0 := by rw [integral_const, probReal_univ, one_smul]
      refine tendsto_const_nhds.congr' ?_
      filter_upwards [hpos] with z hz
      rw [hint]
      symm
      calc
        Forward.rowAverage z.1 b g z.2
            = (∑ _i : Fin (z.1 b), g Fin.elim0) / z.1 b := by
              unfold Forward.rowAverage
              apply congrArg (fun x : ℝ => x / z.1 b)
              exact Finset.sum_congr rfl fun _ _ => hconst _
        _ = g Fin.elim0 := by
          rw [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul,
            mul_div_cancel_left₀ _ (Nat.cast_ne_zero.mpr (hz b).ne')]
    · exact (Forward.fixed_class_average_tracksExp hk b g hg
        (forwardExponent_pos T p pψ) (hβ_le hqd)).tendsto hl
  -- Carry convergence through the forward recursion and the final class average, then transfer via resampling.
  have hfac : Tendsto (fun z : Σ n : C → ℕ, Forward.Seeds n T => Forward.sampleFactor S z.1 T T z.2) l
      (𝓝 (Forward.refFactor S T T)) :=
    Forward.sampleFactor_tendsto_of S (ι := Σ n : C → ℕ, Forward.Seeds n T)
      (fun z => z.1) (fun z => z.2) P hf hd hfix hpos hzero T le_rfl
  have hlim : Tendsto (fun z : Σ n : C → ℕ, Forward.Seeds n T =>
      Forward.linearAverage z.1 c (Forward.classTest S c ψ) (Forward.sampleFactor S z.1 T T z.2) z.2) l
      (𝓝 (Forward.referenceMean S c ψ)) :=
    Forward.linearAverage_tendsto_of (ι := Σ n : C → ℕ, Forward.Seeds n T)
      (fun z => z.1) (fun z => z.2) hfix le_rfl c (Forward.classTest_pl S c ψ hψ) (Or.inr hψd) hfac
  have hbound : StretchedBound (forwardExponent T p pψ) fun n =>
      Limits.weightLaw (Forward.outerWidth n) T {E | ε ≤
        ‖Forward.linearAverage n c (Forward.classTest S c ψ) (Forward.sampleFactor S n T T E) E -
          Forward.referenceMean S c ψ‖} := by
    simpa only [dist_eq_norm, not_lt] using (hl _).1 (Metric.tendsto_nhds.1 hlim ε hε)
  rw [forward_realLimit_eq S P hf c ψ hψ (fun _ => 1) (fun _ => zero_lt_one)]
  obtain ⟨a, ha, K, hK⟩ := hbound
  refine ⟨a, ha, K, fun n hn => ?_⟩
  rw [Forward.executed_deviation_eq S P.toMeas hf c ψ hψ.continuous.measurable n hn ε
    (Forward.referenceMean S c ψ)]
  exact hK n hn

end TensorEngine.VardimReal
