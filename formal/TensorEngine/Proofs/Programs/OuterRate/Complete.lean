import TensorEngine.Proofs.Programs.Rate.Ideal
import TensorEngine.Proofs.Programs.Stability.Defs
import TensorEngine.Proofs.Programs.Univ.Markov

open MeasureTheory Filter Topology

noncomputable section

namespace TensorEngine.Programs.OuterRate

variable {Ω : ℕ → Type*} [∀ n, MeasurableSpace (Ω n)]

/-- TP4b Def 1.2.5 [TP4b:433] on one specified space, simultaneously for all exponent allowances. -/
def ASRootRate {S : Type*} [MeasurableSpace S] (ρ : Measure S) (X : ℕ → S → ℝ) : Prop :=
  ∀ᵐ ω ∂ρ, ∀ ε : ℝ, 0 < ε →
    Tendsto (fun n : ℕ => (n : ℝ) ^ ((1 / 2 : ℝ) - ε) * X n ω) atTop (𝓝 0)

/-- P74 (CR), summing the one-width tail probabilities over positive widths. -/
def CompleteOrder (μ : ∀ n, Measure (Ω n)) (a : ℝ) (X : ∀ n, Ω n → ℝ) : Prop :=
  ∀ ε : ℝ, 0 < ε → ∀ δ : ℝ, 0 < δ → Rate.SummableRate fun m =>
    μ (m + 1) {ω | δ * ((m + 1 : ℕ) : ℝ) ^ (a + ε) ≤ |X (m + 1) ω|}

abbrev RootRate (μ : ∀ n, Measure (Ω n)) := CompleteOrder μ (-(1 / 2 : ℝ))

theorem rootRate_zero (μ : ∀ n, Measure (Ω n)) : RootRate μ (fun _ _ => 0) := by
  intro ε hε δ hδ
  have empty_tail (m : ℕ) :
      {ω : Ω (m + 1) | δ * ((m + 1 : ℕ) : ℝ) ^ (-(1 / 2 : ℝ) + ε) ≤ |(0 : ℝ)|} = ∅ := by
    have hp : 0 < δ * ((m + 1 : ℕ) : ℝ) ^ (-(1 / 2 : ℝ) + ε) := by positivity
    -- A zero observation lies below the strictly positive threshold at every sample point.
    apply Set.eq_empty_iff_forall_notMem.mpr
    intro ω
    simpa only [Set.mem_setOf_eq, abs_zero] using (not_le.mpr hp)
  simp only [empty_tail, measure_empty]
  exact Rate.rateIdeal_summableRate.zero

/-- The Frobenius distance of two traces divided by the square root of the width. -/
def traceDistance {n k : ℕ} (A B : Fin n → Fin k → ℝ) : ℝ :=
  Real.sqrt (∑ c, Stab.ms fun i => A i c - B i c)

/-- Coordinate evaluation makes the normalized Frobenius error a Borel observable. -/
lemma measurable_traceDistance {n k : ℕ} :
    Measurable (fun v : (Fin n → Fin k → ℝ) × (Fin n → Fin k → ℝ) => traceDistance v.1 v.2) := by
  let A := Fin n → Fin k → ℝ
  -- Evaluate the row and then the column in each trace.
  have hentry (i : Fin n) (c : Fin k) : Continuous (fun a : A => a i c) :=
    (continuous_apply c).comp (continuous_apply i)
  have hsq (i : Fin n) (c : Fin k) : Continuous (fun v : A × A => (v.1 i c - v.2 i c) ^ 2) :=
    (((hentry i c).comp continuous_fst).sub ((hentry i c).comp continuous_snd)).pow 2
  -- The width is a constant denominator in each column's mean square.
  have hcol (c : Fin k) : Continuous (fun v : A × A => Stab.ms fun i => v.1 i c - v.2 i c) :=
    (continuous_finsetSum Finset.univ (fun i _ => hsq i c)).div_const (n : ℝ)
  exact (Real.continuous_sqrt.comp (continuous_finsetSum Finset.univ fun c _ => hcol c)).measurable

abbrev TraceRate {k : ℕ} (μ : ∀ n, Measure (Ω n)) (A B : ∀ n, Ω n → Fin n → Fin k → ℝ) :=
  RootRate μ fun n ω => traceDistance (A n ω) (B n ω)

/-- P74 §6, Markov at a freely chosen even order gives summable moving-threshold tails. -/
theorem rootRate_of_even_moments {μ : ∀ n, Measure (Ω n)} [∀ n, IsProbabilityMeasure (μ n)]
    {X : ∀ n, Ω n → ℝ}
    (h : ∀ p : ℕ, 0 < p → ∃ C : ℝ, ∀ n : ℕ, 0 < n →
      Integrable (fun ω => |X n ω| ^ (2 * p)) (μ n) ∧
      (∫ ω, |X n ω| ^ (2 * p) ∂(μ n)) ≤ C / (n : ℝ) ^ p) :
    RootRate μ X := by
  intro ε hε δ hδ
  -- At this moment order Markov gives at least two powers of width decay.
  obtain ⟨p, hp⟩ := exists_nat_gt (1 / ε)
  have hp₀ : 0 < p := by
    exact_mod_cast (lt_trans (one_div_pos.mpr hε) hp)
  have hpε : 1 < (p : ℝ) * ε := (div_lt_iff₀ hε).mp hp
  obtain ⟨C, hC⟩ := h p hp₀
  refine Rate.rateIdeal_summableRate.mono (fun m => ?_)
    (Rate.rateIdeal_summableRate.inv_sq (ENNReal.ofReal (C / δ ^ (2 * p))) ENNReal.ofReal_ne_top)
  let n := m + 1
  have hn : 0 < n := Nat.succ_pos m
  have hn₁ : (1 : ℝ) ≤ n := by exact_mod_cast Nat.succ_le_succ (Nat.zero_le m)
  have hn' : (0 : ℝ) < n := by exact_mod_cast hn
  let t := δ * (n : ℝ) ^ (-(1 / 2 : ℝ) + ε)
  have ht : 0 < t := mul_pos hδ (Real.rpow_pos_of_pos hn' _)
  obtain ⟨hI, hM⟩ := hC n hn
  let M := ∫ ω, |X n ω| ^ (2 * p) ∂(μ n)
  have hM₀ : 0 ≤ M := integral_nonneg fun ω => pow_nonneg (abs_nonneg _) _
  have hMn : M * (n : ℝ) ^ p ≤ C := (le_div_iff₀ (pow_pos hn' p)).mp hM
  -- The moment denominator and the powered threshold together dominate δ^(2p) n².
  have hwidth : (n : ℝ) ^ 2 ≤ (n : ℝ) ^ p * ((n : ℝ) ^ (-(1 / 2 : ℝ) + ε)) ^ (2 * p) := by
    rw [← Real.rpow_natCast (n : ℝ) 2, ← Real.rpow_natCast (n : ℝ) p,
      ← Real.rpow_mul_natCast hn'.le, ← Real.rpow_add hn']
    apply Real.rpow_le_rpow_of_exponent_le hn₁
    calc (2 : ℝ) ≤ 2 * ((p : ℝ) * ε) := by linarith only [hpε]
      _ = _ := by
        push_cast
        ring
  have hden : δ ^ (2 * p) * (n : ℝ) ^ 2 ≤ (n : ℝ) ^ p * t ^ (2 * p) := calc
    _ ≤ δ ^ (2 * p) * ((n : ℝ) ^ p * ((n : ℝ) ^ (-(1 / 2 : ℝ) + ε)) ^ (2 * p)) :=
      mul_le_mul_of_nonneg_left hwidth (pow_nonneg hδ.le _)
    _ = _ := by
      dsimp only [t]
      rw [mul_pow]
      ring
  -- Markov only needs integrability of the supplied power.
  calc
    μ n {ω | t ≤ |X n ω|} ≤ μ n {ω | t ^ (2 * p) ≤ |X n ω| ^ (2 * p)} :=
      measure_mono fun ω hω => pow_le_pow_left₀ ht.le hω _
    _ ≤ ENNReal.ofReal (M / t ^ (2 * p)) :=
      Univ.meas_ge_le_ofReal_integral hI (fun ω => pow_nonneg (abs_nonneg _) _) (pow_pos ht _)
    _ ≤ ENNReal.ofReal ((C / δ ^ (2 * p)) / (n : ℝ) ^ 2) := by
      apply ENNReal.ofReal_le_ofReal
      rw [div_div C, div_le_div_iff₀ (pow_pos ht _) (mul_pos (pow_pos hδ _) (pow_pos hn' _))]
      calc M * (δ ^ (2 * p) * (n : ℝ) ^ 2) ≤ M * ((n : ℝ) ^ p * t ^ (2 * p)) :=
             mul_le_mul_of_nonneg_left hden hM₀
        _ = (M * (n : ℝ) ^ p) * t ^ (2 * p) := (mul_assoc _ _ _).symm
        _ ≤ C * t ^ (2 * p) := mul_le_mul_of_nonneg_right hMn (pow_nonneg ht.le _)
    _ = _ := by
      simpa only [n, Nat.cast_add, Nat.cast_one] using (Rate.ofReal_div_sq (C / δ ^ (2 * p)) hn.ne')

/-- A polynomial in subpolynomial envelopes can multiply any finite sum of root-rate errors. -/
theorem rootRate_of_polynomial_bound {μ : ∀ n, Measure (Ω n)} [∀ n, IsProbabilityMeasure (μ n)]
    {k : ℕ} {X B : ∀ n, Ω n → ℝ} {e : Fin k → ∀ n, Ω n → ℝ} {C : ℝ} {q : ℕ}
    {bad : ∀ n, Set (Ω n)} (hbad : Rate.SummableRate fun n => μ n (bad n))
    (hB : CompleteOrder μ 0 B) (he : ∀ j, RootRate μ (e j))
    (h : ∀ n, 0 < n → ∀ ω ∉ bad n,
      |X n ω| ≤ C * (1 + |B n ω|) ^ q * ∑ j, |e j n ω|) :
    RootRate μ X := by
  classical
  intro ε hε δ hδ
  -- Allocate η to each of the q envelope factors and to the error.
  let η := ε / ((q : ℝ) + 1)
  have hη : 0 < η := div_pos hε (by positivity)
  have hsplit : η * (q : ℝ) + (-(1 / 2 : ℝ) + η) = -(1 / 2 : ℝ) + ε := calc
    _ = -(1 / 2 : ℝ) + η * ((q : ℝ) + 1) := by ring
    _ = _ := by rw [show η * ((q : ℝ) + 1) = ε from div_mul_cancel₀ _ (by positivity)]
  -- Choose the error multiplier small enough even when C or k is zero.
  let D : ℝ := |C| * 2 ^ q * k
  have hD : 0 ≤ D := by
    dsimp only [D]
    positivity
  let d := δ / (D + 1)
  have hd : 0 < d := div_pos hδ (by linarith)
  have hDd : D * d < δ := calc
    D * d < D * d + d := lt_add_of_pos_right _ hd
    _ = d * (D + 1) := by ring
    _ = δ := div_mul_cancel₀ _ (ne_of_gt (by linarith : 0 < D + 1))
  let bTail (n : ℕ) : Set (Ω n) := {ω | (n : ℝ) ^ η ≤ |B n ω|}
  let eTail (j : Fin k) (n : ℕ) : Set (Ω n) := {ω | d * (n : ℝ) ^ (-(1 / 2 : ℝ) + η) ≤ |e j n ω|}
  -- Reindex the exceptional sets by positive widths and sum the finitely many error tails.
  have hbad' : Rate.SummableRate (fun m => μ (m + 1) (bad (m + 1))) :=
    ne_top_of_le_ne_top hbad
      (ENNReal.tsum_comp_le_tsum_of_injective Nat.succ_injective (fun n => μ n (bad n)))
  have hbTail : Rate.SummableRate (fun m => μ (m + 1) (bTail (m + 1))) := by
    simpa only [bTail, zero_add, one_mul] using hB η hη 1 one_pos
  have heTail : Rate.SummableRate (fun m => ∑ j, μ (m + 1) (eTail j (m + 1))) :=
    Rate.rateIdeal_summableRate.finset_sum (a := fun j m => μ (m + 1) (eTail j (m + 1)))
      Finset.univ (fun j _ => he j η hη d hd)
  refine Rate.rateIdeal_summableRate.mono (fun m => ?_)
    (Rate.rateIdeal_summableRate.add (Rate.rateIdeal_summableRate.add hbad' hbTail) heTail)
  let n := m + 1
  have hn : 0 < n := Nat.succ_pos m
  have hn' : (0 : ℝ) < n := by exact_mod_cast hn
  have hn₁ : (1 : ℝ) ≤ n := by exact_mod_cast Nat.succ_le_succ (Nat.zero_le m)
  have hsub : {ω | δ * (n : ℝ) ^ (-(1 / 2 : ℝ) + ε) ≤ |X n ω|} ⊆
      (bad n ∪ bTail n) ∪ ⋃ j, eTail j n := by
    intro ω hX
    by_contra hout
    have hgood : ω ∉ bad n := fun hω => hout (Or.inl (Or.inl hω))
    have hb : |B n ω| ≤ (n : ℝ) ^ η :=
      (lt_of_not_ge (fun hω => hout (Or.inl (Or.inr hω)))).le
    have herr (j : Fin k) : |e j n ω| ≤ d * (n : ℝ) ^ (-(1 / 2 : ℝ) + η) :=
      (lt_of_not_ge (fun hω => hout (Or.inr (Set.mem_iUnion.2 ⟨j, hω⟩)))).le
    -- On the common good set, bound each envelope factor and each summand.
    have hpoly : (1 + |B n ω|) ^ q ≤ (2 * (n : ℝ) ^ η) ^ q := by
      apply pow_le_pow_left₀ (by positivity)
      linarith only [hb, Real.one_le_rpow hn₁ hη.le]
    have hsum : ∑ j, |e j n ω| ≤ (k : ℝ) * (d * (n : ℝ) ^ (-(1 / 2 : ℝ) + η)) := by
      simpa only [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul] using
        (Finset.sum_le_sum (s := Finset.univ) fun j _ => herr j)
    -- Membership in the output tail gives the reverse of the strict bound below.
    change δ * (n : ℝ) ^ (-(1 / 2 : ℝ) + ε) ≤ |X n ω| at hX
    apply not_lt_of_ge hX
    calc
      |X n ω| ≤ C * (1 + |B n ω|) ^ q * ∑ j, |e j n ω| := h n hn ω hgood
      _ ≤ |C| * (2 * (n : ℝ) ^ η) ^ q * ((k : ℝ) * (d * (n : ℝ) ^ (-(1 / 2 : ℝ) + η))) :=
        mul_le_mul (mul_le_mul (le_abs_self _) hpoly (by positivity) (abs_nonneg _)) hsum
          (Finset.sum_nonneg fun j _ => abs_nonneg _) (by positivity)
      _ = (D * d) * (n : ℝ) ^ (-(1 / 2 : ℝ) + ε) := by
        rw [← hsplit, Real.rpow_add hn' (η * (q : ℝ)) _, Real.rpow_mul_natCast hn'.le, mul_pow]
        dsimp only [D]
        ring
      _ < δ * (n : ℝ) ^ (-(1 / 2 : ℝ) + ε) := mul_lt_mul_of_pos_right hDd (Real.rpow_pos_of_pos hn' _)
  exact (measure_mono hsub).trans ((measure_union_le _ _).trans
    (add_le_add (measure_union_le _ _) (measure_iUnion_fintype_le (μ n) (fun j => eTail j n))))

end TensorEngine.Programs.OuterRate
