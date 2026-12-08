import TensorEngine.Proofs.Programs.Rate.Ideal
import TensorEngine.Proofs.Programs.Stability.Defs
import TensorEngine.Proofs.Programs.Univ.Markov

open MeasureTheory Filter Topology
open scoped ENNReal

noncomputable section

namespace TensorEngine.Rate.RateIdeal

/-- A geometric tail lies in every rate ideal. -/
theorem of_geometric {I : (ℕ → ℝ≥0∞) → Prop} {k : ℕ} (hI : RateIdeal I k) {a : ℕ → ℝ≥0∞} {r : ℝ} (hr₀ : 0 ≤ r)
    (hr : r < 1) (h : ∀ n, a n ≤ ENNReal.ofReal (r ^ n)) : I a := by
  have hr' : |r| < 1 := by rwa [abs_of_nonneg hr₀]
  have h1 (n : ℕ) : a n ≤ 1 :=
    (h n).trans (ENNReal.ofReal_le_one.2 (pow_le_one₀ hr₀ hr.le))
  obtain ⟨C, hC⟩ := (tendsto_pow_const_mul_const_pow_of_abs_lt_one k hr').bddAbove_range
  refine hI.of_le_div_pow h1 (C := ENNReal.ofReal C) ENNReal.ofReal_ne_top fun n hn => (h n).trans ?_
  have hn' : (0 : ℝ) < n := Nat.cast_pos.mpr hn
  rw [← ENNReal.ofReal_natCast, ← ENNReal.ofReal_pow (Nat.cast_nonneg n),
    ← ENNReal.ofReal_div_of_pos (pow_pos hn' _)]
  refine ENNReal.ofReal_le_ofReal ((le_div_iff₀ (pow_pos hn' _)).2 ?_)
  rw [mul_comm]
  exact hC ⟨n, rfl⟩

end TensorEngine.Rate.RateIdeal

namespace TensorEngine.Programs.OuterRate

/-- A rate ideal of any order, bundled: the classes the moving-threshold rates below are stated in. `summable` is P74's
    complete rate, `poly s` the rate O(n^-s). -/
structure TailIdeal where
  rate : (ℕ → ℝ≥0∞) → Prop
  order : ℕ
  ideal : Rate.RateIdeal rate order

namespace TailIdeal

/-- Complete convergence, P74 (CR). -/
abbrev summable : TailIdeal := ⟨Rate.SummableRate, 2, Rate.rateIdeal_summableRate⟩

/-- The rate O(n^-s); s ≥ 1 makes it null. -/
def poly (s : ℕ) (hs : s ≠ 0) : TailIdeal where
  rate a := ∃ C : ℝ≥0∞, C ≠ ∞ ∧ ∀ n, a n ≤ C / ((n : ℝ≥0∞) + 1) ^ s
  order := s
  ideal :=
    { null := fun ⟨C, hC, h⟩ => by
        have h0 : Tendsto (fun n : ℕ => C / (n : ℝ≥0∞)) atTop (𝓝 0) := by
          simpa only [mul_zero, div_eq_mul_inv] using
            ENNReal.Tendsto.const_mul ENNReal.tendsto_inv_nat_nhds_zero (Or.inr hC)
        refine tendsto_of_tendsto_of_tendsto_of_le_of_le tendsto_const_nhds h0 (fun _ => zero_le) fun n =>
          (h n).trans (ENNReal.div_le_div_left ?_ C)
        exact le_self_add.trans (le_self_pow₀ le_add_self hs)
      mono := fun h ⟨C, hC, hb⟩ => ⟨C, hC, fun n => (h n).trans (hb n)⟩
      add := fun ⟨C, hC, ha⟩ ⟨D, hD, hb⟩ => ⟨C + D, ENNReal.add_ne_top.2 ⟨hC, hD⟩, fun n => by
        rw [Pi.add_apply, ENNReal.add_div]
        exact add_le_add (ha n) (hb n)⟩
      inv_pow := fun C hC => ⟨C, hC, fun _ => le_rfl⟩ }

end TailIdeal

variable {Ω : ℕ → Type*} [∀ n, MeasurableSpace (Ω n)] {I : TailIdeal}

/-- TP4b Def 1.2.5 [TP4b:433] on one specified space, simultaneously for all exponent allowances. -/
def ASRootRate {S : Type*} [MeasurableSpace S] (ρ : Measure S) (X : ℕ → S → ℝ) : Prop :=
  ∀ᵐ ω ∂ρ, ∀ ε : ℝ, 0 < ε →
    Tendsto (fun n : ℕ => (n : ℝ) ^ ((1 / 2 : ℝ) - ε) * X n ω) atTop (𝓝 0)

/-- P74 (CR) for the tail ideal I: the one-width tail probabilities over positive widths lie in I. -/
def CompleteOrder (I : TailIdeal) (μ : ∀ n, Measure (Ω n)) (a : ℝ) (X : ∀ n, Ω n → ℝ) : Prop :=
  ∀ ε : ℝ, 0 < ε → ∀ δ : ℝ, 0 < δ → I.rate fun m =>
    μ (m + 1) {ω | δ * ((m + 1 : ℕ) : ℝ) ^ (a + ε) ≤ |X (m + 1) ω|}

abbrev RootRate (I : TailIdeal) (μ : ∀ n, Measure (Ω n)) := CompleteOrder I μ (-(1 / 2 : ℝ))

theorem rootRate_zero (I : TailIdeal) (μ : ∀ n, Measure (Ω n)) : RootRate I μ (fun _ _ => 0) := by
  intro ε hε δ hδ
  have empty_tail (m : ℕ) :
      {ω : Ω (m + 1) | δ * ((m + 1 : ℕ) : ℝ) ^ (-(1 / 2 : ℝ) + ε) ≤ |(0 : ℝ)|} = ∅ := by
    have hp : 0 < δ * ((m + 1 : ℕ) : ℝ) ^ (-(1 / 2 : ℝ) + ε) := by positivity
    -- A zero observation lies below the strictly positive threshold at every sample point.
    apply Set.eq_empty_iff_forall_notMem.mpr
    intro ω
    simpa only [Set.mem_setOf_eq, abs_zero] using (not_le.mpr hp)
  simp only [empty_tail, measure_empty]
  exact I.ideal.zero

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

abbrev TraceRate (I : TailIdeal) {k : ℕ} (μ : ∀ n, Measure (Ω n)) (A B : ∀ n, Ω n → Fin n → Fin k → ℝ) :=
  RootRate I μ fun n ω => traceDistance (A n ω) (B n ω)

lemma ofReal_div_pow (C : ℝ) (m k : ℕ) :
    ENNReal.ofReal (C / ((m + 1 : ℕ) : ℝ) ^ k) = ENNReal.ofReal C / ((m : ℝ≥0∞) + 1) ^ k := by
  rw [ENNReal.ofReal_div_of_pos (by positivity), ENNReal.ofReal_pow (by positivity), ENNReal.ofReal_natCast]
  push_cast
  rfl

/-- P74 §6, Markov at a freely chosen even order gives summable moving-threshold tails. -/
theorem rootRate_of_even_moments {μ : ∀ n, Measure (Ω n)} [∀ n, IsProbabilityMeasure (μ n)]
    {X : ∀ n, Ω n → ℝ}
    (h : ∀ p : ℕ, 0 < p → ∃ C : ℝ, ∀ n : ℕ, 0 < n →
      Integrable (fun ω => |X n ω| ^ (2 * p)) (μ n) ∧
      (∫ ω, |X n ω| ^ (2 * p) ∂(μ n)) ≤ C / (n : ℝ) ^ p) :
    RootRate I μ X := by
  intro ε hε δ hδ
  -- At this moment order Markov gives at least the ideal's order of width decay.
  obtain ⟨p, hp⟩ := exists_nat_gt (((I.order : ℝ) + 1) / ε)
  have hp₀ : 0 < p := by
    have h0 : (0 : ℝ) < ((I.order : ℝ) + 1) / ε := by positivity
    exact_mod_cast h0.trans hp
  have hpε : (I.order : ℝ) + 1 < (p : ℝ) * ε := (div_lt_iff₀ hε).mp hp
  obtain ⟨C, hC⟩ := h p hp₀
  refine I.ideal.mono (fun m => ?_) (I.ideal.inv_pow (ENNReal.ofReal (C / δ ^ (2 * p))) ENNReal.ofReal_ne_top)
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
  -- The moment denominator and the powered threshold together dominate δ^(2p) n^order.
  have hwidth : (n : ℝ) ^ I.order ≤ (n : ℝ) ^ p * ((n : ℝ) ^ (-(1 / 2 : ℝ) + ε)) ^ (2 * p) := by
    rw [← Real.rpow_natCast (n : ℝ) I.order, ← Real.rpow_natCast (n : ℝ) p,
      ← Real.rpow_mul_natCast hn'.le, ← Real.rpow_add hn']
    apply Real.rpow_le_rpow_of_exponent_le hn₁
    calc (I.order : ℝ) ≤ 2 * ((p : ℝ) * ε) := by linarith only [hpε, hp₀.le, hε]
      _ = _ := by
        push_cast
        ring
  have hden : δ ^ (2 * p) * (n : ℝ) ^ I.order ≤ (n : ℝ) ^ p * t ^ (2 * p) := calc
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
    _ ≤ ENNReal.ofReal ((C / δ ^ (2 * p)) / (n : ℝ) ^ I.order) := by
      apply ENNReal.ofReal_le_ofReal
      rw [div_div C, div_le_div_iff₀ (pow_pos ht _) (mul_pos (pow_pos hδ _) (pow_pos hn' _))]
      calc M * (δ ^ (2 * p) * (n : ℝ) ^ I.order) ≤ M * ((n : ℝ) ^ p * t ^ (2 * p)) :=
             mul_le_mul_of_nonneg_left hden hM₀
        _ = (M * (n : ℝ) ^ p) * t ^ (2 * p) := (mul_assoc _ _ _).symm
        _ ≤ C * t ^ (2 * p) := mul_le_mul_of_nonneg_right hMn (pow_nonneg ht.le _)
    _ = _ := ofReal_div_pow _ m I.order

/-- A polynomial in subpolynomial envelopes can multiply any finite sum of root-rate errors. -/
theorem rootRate_of_polynomial_bound {μ : ∀ n, Measure (Ω n)} [∀ n, IsProbabilityMeasure (μ n)]
    {k : ℕ} {X B : ∀ n, Ω n → ℝ} {e : Fin k → ∀ n, Ω n → ℝ} {C : ℝ} {q : ℕ}
    {bad : ∀ n, Set (Ω n)} (hbad : I.rate fun m => μ (m + 1) (bad (m + 1)))
    (hB : CompleteOrder I μ 0 B) (he : ∀ j, RootRate I μ (e j))
    (h : ∀ n, 0 < n → ∀ ω ∉ bad n,
      |X n ω| ≤ C * (1 + |B n ω|) ^ q * ∑ j, |e j n ω|) :
    RootRate I μ X := by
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
  -- Sum the exceptional set, the envelope tail and the finitely many error tails.
  have hbTail : I.rate (fun m => μ (m + 1) (bTail (m + 1))) := by
    simpa only [bTail, zero_add, one_mul] using hB η hη 1 one_pos
  have heTail : I.rate (fun m => ∑ j, μ (m + 1) (eTail j (m + 1))) :=
    I.ideal.finset_sum (a := fun j m => μ (m + 1) (eTail j (m + 1))) Finset.univ (fun j _ => he j η hη d hd)
  refine I.ideal.mono (fun m => ?_) (I.ideal.add (I.ideal.add hbad hbTail) heTail)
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
