import Mathlib.Algebra.Order.Floor.Div
import Mathlib.Analysis.SpecificLimits.Basic
import Mathlib.NumberTheory.Real.Irrational
import TensorEngine.Proofs.Programs.Plumbing

open MeasureTheory Filter Topology
open scoped ENNReal

noncomputable section

namespace TensorEngine.VardimReal

open Programs

/-- Natural ceiling division is the new commensurate base width. -/
def base (D m : ℕ) : ℕ := m ⌈/⌉ D

private theorem base_eq (D : ℕ) (hD : 0 < D) (m : ℕ) :
    base D m = ⌈(m : ℝ) / D⌉₊ := by
  have hd : (0 : ℝ) < D := by exact_mod_cast hD
  apply le_antisymm
  · rw [base, ceilDiv_le_iff_le_mul hD]
    have hm := (div_le_iff₀ hd).1 (Nat.le_ceil ((m : ℝ) / D))
    exact_mod_cast (show (m : ℝ) ≤ D * (⌈(m : ℝ) / D⌉₊ : ℝ) by simpa [mul_comm] using hm)
  · rw [Nat.ceil_le, div_le_iff₀ hd]
    have hm : m ≤ base D m * D := by
      simpa [base, mul_comm] using (le_smul_ceilDiv hD (b := m))
    exact_mod_cast hm

/-- Ceiling reindexing sends widths to infinity. -/
theorem base_tendsto (D : ℕ) (hD : 0 < D) : Tendsto (base D) atTop atTop := by
  have hd : (0 : ℝ) < D := by exact_mod_cast hD
  have ht : Tendsto (fun m : ℕ => (m : ℝ) / D) atTop atTop :=
    tendsto_natCast_atTop_atTop.atTop_div_const hd
  change Tendsto (fun m => base D m) atTop atTop
  simpa only [base_eq D hD, Function.comp_def] using tendsto_nat_ceil_atTop.comp ht

private theorem base_ratio (D : ℕ) (hD : 0 < D) :
    Tendsto (fun m : ℕ => (base D m : ℝ) / m) atTop (𝓝 (1 / (D : ℝ))) := by
  have ht := (tendsto_nat_ceil_mul_div_atTop (by positivity : (0 : ℝ) ≤ 1 / (D : ℝ))).comp
    tendsto_natCast_atTop_atTop
  simpa only [base_eq D hD, div_eq_mul_inv, one_mul, mul_comm (D : ℝ)⁻¹, Function.comp_def] using ht

/-- Finite positive real profiles admit a common eventually dominating rational profile. -/
theorem rational_upper_approximation {C : Type} [Fintype C]
    (ρ : C → ℝ) (hρ : ∀ c, 0 < ρ c)
    {η : ℝ} (hη : 0 < η) :
    ∃ D : ℕ, 0 < D ∧ ∃ s : C → ℕ, (∀ c, 0 < s c) ∧
      (∀ c, ρ c < (s c : ℝ) / D ∧ (s c : ℝ) / D < ρ c + η) ∧
      Tendsto (base D) atTop atTop ∧
      ∀ (n : C → ℕ → ℕ),
      (∀ c, Tendsto (fun m => (n c m : ℝ) / m) atTop (𝓝 (ρ c))) →
      (∀ᶠ m in atTop, ∀ c, n c m ≤ base D m * s c) ∧
      (∀ᶠ m in atTop, ∀ c, 0 < n c m) ∧
      (∀ᶠ m in atTop, ∀ c,
        1 - (n c m : ℝ) / (base D m * s c : ℕ) ≤ η) := by
  classical
  have hmin : ∀ t : Finset C, ∃ r : ℝ, 0 < r ∧ ∀ c ∈ t, r ≤ ρ c := by
    intro t
    induction t using Finset.induction_on with
    | empty => exact ⟨1, zero_lt_one, by simp⟩
    | @insert c t hc ih =>
      obtain ⟨r, hr, ht⟩ := ih
      refine ⟨min (ρ c) r, lt_min (hρ c) hr, ?_⟩
      intro b hb
      rcases Finset.mem_insert.1 hb with rfl | hb
      · exact min_le_left _ _
      · exact (min_le_right _ _).trans (ht b hb)
  obtain ⟨r, hr, hlow⟩ := hmin Finset.univ
  have hrho : ∀ c, r ≤ ρ c := fun c => hlow c (Finset.mem_univ _)
  let ε := min (η / 2) (η * r / 4)
  have hε : 0 < ε := lt_min (by positivity) (by positivity)
  have hεη : ε ≤ η / 2 := min_le_left _ _
  have hερ : ∀ c, ε ≤ η * ρ c / 4 := fun c =>
    (min_le_right _ _).trans (by nlinarith [hrho c])
  obtain ⟨d, hd⟩ := exists_nat_one_div_lt hε
  let D := d + 1
  have hD : 0 < D := Nat.succ_pos _
  have hd' : (0 : ℝ) < D := by exact_mod_cast hD
  have hi : 1 / (D : ℝ) < ε := by simpa [D] using hd
  let s : C → ℕ := fun c => ⌊ρ c * D⌋₊ + 1
  have hs : ∀ c, 0 < s c := fun _ => Nat.succ_pos _
  have hq : ∀ c, ρ c < (s c : ℝ) / D ∧ (s c : ℝ) / D < ρ c + ε := by
    intro c
    have hf := Nat.lt_floor_add_one (ρ c * D)
    have hg := Nat.floor_le (mul_nonneg (hρ c).le hd'.le)
    dsimp [s]
    push_cast
    constructor
    · exact (lt_div_iff₀ hd').2 hf
    · apply (div_lt_iff₀ hd').2
      have := (div_lt_iff₀ hd').1 hi
      nlinarith
  have hN : ∀ c, Tendsto (fun m => ((base D m * s c : ℕ) : ℝ) / m)
      atTop (𝓝 ((s c : ℝ) / D)) := by
    intro c
    convert (base_ratio D hD).const_mul (s c : ℝ) using 1 <;> simp [div_eq_mul_inv, mul_comm, mul_left_comm]
  refine ⟨D, hD, s, hs, (fun c => ⟨(hq c).1, by linarith [(hq c).2]⟩),
    base_tendsto D hD, ?_⟩
  intro n hn
  refine ⟨?_, ?_, ?_⟩
  · apply eventually_all.2
    intro c
    have ht := (hN c).sub (hn c)
    have hp := ht.eventually (lt_mem_nhds (sub_pos.2 (hq c).1))
    filter_upwards [hp, eventually_gt_atTop 0] with m hm hm0
    have hm' : (0 : ℝ) < m := by exact_mod_cast hm0
    have he : (n c m : ℝ) < (base D m * s c : ℕ) := by
      have : (n c m : ℝ) / m < ((base D m * s c : ℕ) : ℝ) / m := by linarith
      exact (div_lt_div_iff_of_pos_right hm').1 this
    exact_mod_cast he.le
  · apply eventually_all.2
    intro c
    filter_upwards [(hn c).eventually (lt_mem_nhds (hρ c)), eventually_gt_atTop 0] with m hm hm0
    have : (0 : ℝ) < n c m := pos_of_mul_pos_left (by simpa [div_eq_mul_inv] using hm)
      (inv_nonneg.2 (Nat.cast_nonneg m))
    exact_mod_cast this
  · apply eventually_all.2
    intro c
    have hq0 : (s c : ℝ) / D ≠ 0 := (lt_trans (hρ c) (hq c).1).ne'
    have ht : Tendsto (fun m => 1 - ((n c m : ℝ) / m) / (((base D m * s c : ℕ) : ℝ) / m))
        atTop (𝓝 (1 - ρ c / ((s c : ℝ) / D))) :=
      tendsto_const_nhds.sub ((hn c).div (hN c) hq0)
    have he : ρ c / ((s c : ℝ) / D) = ρ c * D / s c := by field_simp
    rw [he] at ht
    have hlim : 1 - ρ c * D / s c < η := by
      rw [← he]
      have hqpos : 0 < (s c : ℝ) / D := lt_trans (hρ c) (hq c).1
      apply (sub_lt_iff_lt_add).2
      have hh := (hq c).2
      have hh' := hερ c
      have : (1 - η) * ((s c : ℝ) / D) < ρ c := by
        nlinarith [(hq c).1, mul_pos hη (hρ c)]
      have hhdiv := (lt_div_iff₀ hqpos).2 this
      linarith
    have hu := ht.eventually (gt_mem_nhds hlim)
    filter_upwards [hu, eventually_gt_atTop 0] with m hm hm0
    have hm' : (m : ℝ) ≠ 0 := by exact_mod_cast hm0.ne'
    have hr : ((n c m : ℝ) / m) / (((base D m * s c : ℕ) : ℝ) / m) =
        (n c m : ℝ) / (base D m * s c : ℕ) := by simp [div_div_div_cancel_right₀ hm']
    rw [hr] at hm
    exact hm.le

/-- The rational upper profile is chosen from ρ and η alone, independently of execution and width sequence. -/
def rationalApproximant {C : Type} [Fintype C] (ρ : C → ℝ) (η : ℝ) : ℕ × (C → ℕ) :=
  if hv : (∀ c, 0 < ρ c) ∧ 0 < η then
    let h := rational_upper_approximation ρ hv.1 hv.2
    ⟨h.choose, h.choose_spec.2.choose⟩
  else ⟨1, fun _ => 1⟩

/-- The chosen profile dominates every sequence with the prescribed positive real ratios. -/
theorem rationalApproximant_spec {C : Type} [Fintype C] (ρ : C → ℝ) {η : ℝ}
    (hρ : ∀ c, 0 < ρ c) (hη : 0 < η) :
    let D := (rationalApproximant ρ η).1
    let s := (rationalApproximant ρ η).2
    0 < D ∧ (∀ c, 0 < s c) ∧
      (∀ c, ρ c < (s c : ℝ) / D ∧ (s c : ℝ) / D < ρ c + η) ∧
      Tendsto (base D) atTop atTop ∧
      ∀ (n : C → ℕ → ℕ),
      (∀ c, Tendsto (fun m => (n c m : ℝ) / m) atTop (𝓝 (ρ c))) →
      (∀ᶠ m in atTop, ∀ c, n c m ≤ base D m * s c) ∧
      (∀ᶠ m in atTop, ∀ c, 0 < n c m) ∧
      (∀ᶠ m in atTop, ∀ c, 1 - (n c m : ℝ) / (base D m * s c : ℕ) ≤ η) := by
  simp only [rationalApproximant, dite_eq_left (And.intro hρ hη)]
  have h := rational_upper_approximation ρ hρ hη
  exact ⟨h.choose_spec.1, h.choose_spec.2.choose_spec⟩

/-- The commensurate width uses the canonical denominator and multiplicities chosen from ρ and η. -/
def rationalProfile {C : Type} [Fintype C] (ρ : C → ℝ) (η : ℕ → ℝ) (j m : ℕ) (c : C) : ℕ :=
  base (rationalApproximant ρ (η j)).1 m * (rationalApproximant ρ (η j)).2 c

/-- Every real-ratio width sequence is eventually dominated by each canonical upper profile. -/
theorem rationalProfile_domination {C : Type} [Fintype C]
    (ρ : C → ℝ) (hρ : ∀ c, 0 < ρ c) (η : ℕ → ℝ) (hη : ∀ j, 0 < η j)
    (n : ℕ → C → ℕ)
    (hn : ∀ c, Tendsto (fun m => (n m c : ℝ) / m) atTop (𝓝 (ρ c))) (j : ℕ) :
    ∀ᶠ m in atTop, ∀ c, n m c ≤ rationalProfile ρ η j m c := by
  obtain ⟨_, _, _, _, hp⟩ := rationalApproximant_spec ρ hρ (hη j)
  exact (hp (fun c m => n m c) hn).1

/-- Convergence in probability is preserved by any diverging width reindexing. -/
theorem cvp_reindex {Ω : ℕ → Type*} [∀ m, MeasurableSpace (Ω m)]
    {μ : ∀ m, Measure (Ω m)} {X : ∀ m, Ω m → ℝ} {a : ℝ}
    (h : CvP μ X a) {r : ℕ → ℕ} (hr : Tendsto r atTop atTop) :
    CvP (fun m => μ (r m)) (fun m => X (r m)) a :=
  fun t ht => (h t ht).comp hr

/-- A variable dominated on events of probability → 1 by one vanishing in probability vanishes in probability. -/
theorem cvp_zero_of_le_on {Ω : ℕ → Type*} [∀ m, MeasurableSpace (Ω m)] {μ : ∀ m, Measure (Ω m)}
    {Y Z : ∀ m, Ω m → ℝ} {G : ∀ m, Set (Ω m)} (hZ : CvP μ Z 0)
    (hG : Tendsto (fun m => μ m (G m)ᶜ) atTop (𝓝 0))
    (h : ∀ᶠ m in atTop, ∀ ω ∈ G m, |Y m ω| ≤ Z m ω) :
    CvP μ Y 0 := by
  intro ε hε
  refine tendsto_of_tendsto_of_tendsto_of_le_of_le' tendsto_const_nhds (by simpa using hG.add (hZ ε hε))
    (Eventually.of_forall fun _ => zero_le)
    (h.mono fun m hm => (measure_mono fun ω hω => ?_).trans (measure_union_le _ _))
  by_cases hg : ω ∈ G m
  · right
    simp only [Set.mem_ofPred_eq, sub_zero] at hω ⊢
    exact hω.trans ((hm ω hg).trans (le_abs_self _))
  · exact Or.inl hg

/-- Hold the comparison profile fixed before refining it; no uniformity in j is needed. -/
theorem two_limit
    {Ω : ℕ → Type*} [∀ m, MeasurableSpace (Ω m)]
    (ν : ∀ m, Measure (Ω m)) (A : ∀ m, Ω m → ℝ) (hA : ∀ᶠ m in atTop, Measurable (A m))
    {Λ : ℕ → ℕ → Type*} [∀ j m, MeasurableSpace (Λ j m)]
    (μ : ∀ j m, Measure (Λ j m)) (π : ∀ j m, Λ j m → Ω m)
    (hπ : ∀ j, ∀ᶠ m in atTop, MeasurePreserving (π j m) (μ j m) (ν m))
    (B : ∀ j m, Λ j m → ℝ)
    (F' : ℕ → ℝ) (F : ℝ) (hcv : ∀ j, CvP (μ j) (B j) (F' j))
    (hF : Tendsto F' atTop (𝓝 F)) (e : ℕ → ℝ → ENNReal)
    (he : ∀ t > 0, Tendsto (fun j => e j t) atTop (𝓝 0))
    (hc : ∀ j t, 0 < t → ∀ᶠ m in atTop,
      μ j m {ω | t ≤ |A m (π j m ω) - B j m ω|} ≤ e j t) : CvP ν A F := by
  intro t ht
  apply ENNReal.tendsto_nhds_zero.2
  intro ε hε
  have ht3 : 0 < t / 3 := by positivity
  have hε2 : (0 : ENNReal) < ε / 2 := ENNReal.div_pos hε.ne' (by norm_num)
  have hj1 := (he (t / 3) ht3).eventually (gt_mem_nhds hε2)
  have hj2 := eventually_atTop.2 ((Metric.tendsto_atTop.1 hF) (t / 3) ht3)
  obtain ⟨j, hj1, hj2⟩ := (hj1.and hj2).exists
  have hsmall := ENNReal.tendsto_nhds_zero.1 (hcv j (t / 3) ht3) (ε / 2) hε2
  filter_upwards [hc j (t / 3) ht3, hsmall, hπ j, hA] with m hm hb hπm hAm
  have hset : {ω : Λ j m | t ≤ |A m (π j m ω) - F|} ⊆
      {ω | t / 3 ≤ |A m (π j m ω) - B j m ω|} ∪
      {ω | t / 3 ≤ |B j m ω - F' j|} := by
    intro ω hω
    by_contra hn
    simp only [Set.mem_union, Set.mem_ofPred_eq, not_or, not_le] at hn
    have hj : |F' j - F| < t / 3 := by simpa [Real.dist_eq] using hj2
    have hh := abs_add_three (A m (π j m ω) - B j m ω)
      (B j m ω - F' j) (F' j - F)
    have heq : A m (π j m ω) - B j m ω + (B j m ω - F' j) + (F' j - F) =
        A m (π j m ω) - F := by ring
    rw [heq] at hh
    change t ≤ |A m (π j m ω) - F| at hω
    linarith [hn.1, hn.2]
  have hmeas : MeasurableSet {ω : Ω m | t ≤ |A m ω - F|} := by measurability
  calc
    ν m {ω | t ≤ |A m ω - F|} = μ j m {ω | t ≤ |A m (π j m ω) - F|} :=
      (hπm.measure_preimage hmeas.nullMeasurableSet).symm
    _ ≤ μ j m {ω | t / 3 ≤ |A m (π j m ω) - B j m ω|} +
        μ j m {ω | t / 3 ≤ |B j m ω - F' j|} :=
      (measure_mono hset).trans (measure_union_le _ _)
    _ ≤ ε / 2 + ε / 2 := add_le_add (hm.trans hj1.le) hb
    _ = ε := ENNReal.add_halves ε

/-- Two deterministic probability limits of the same observations coincide. -/
theorem cvp_limit_unique {Ω : ℕ → Type*} [∀ m, MeasurableSpace (Ω m)]
    (ν : ∀ m, Measure (Ω m)) [∀ m, IsProbabilityMeasure (ν m)]
    (A : ∀ m, Ω m → ℝ) {a b : ℝ} (ha : CvP ν A a) (hb : CvP ν A b) : a = b := by
  by_contra hab
  let t := |a - b| / 2
  have ht : 0 < t := half_pos (abs_pos.2 (sub_ne_zero.2 hab))
  have hsmall (x : ℝ) (hx : CvP ν A x) :
      ∀ᶠ m in atTop, ν m {ω | t ≤ |A m ω - x|} ≤ (1 / 4 : ℝ≥0∞) :=
    ENNReal.tendsto_nhds_zero.1 (hx t ht) _ (by norm_num)
  obtain ⟨m, hm, hm'⟩ := ((hsmall a ha).and (hsmall b hb)).exists
  have hs : (Set.univ : Set (Ω m)) ⊆
      {ω | t ≤ |A m ω - a|} ∪ {ω | t ≤ |A m ω - b|} := by
    intro ω _
    by_contra hn
    simp only [Set.mem_union, Set.mem_ofPred_eq, not_or, not_le] at hn
    have hh := abs_sub_le a (A m ω) b
    rw [abs_sub_comm a (A m ω)] at hh
    dsimp [t] at hn
    linarith
  have hh := (measure_mono (μ := ν m) hs).trans (measure_union_le _ _)
  have : (1 : ℝ≥0∞) ≤ 1 / 4 + 1 / 4 := by
    simpa only [measure_univ] using hh.trans (add_le_add hm hm')
  have hreal := ENNReal.toReal_mono (by finiteness) this
  norm_num [ENNReal.toReal_add] at hreal

/-- Probability laws and vanishing coupling errors force the commensurate limits to be Cauchy. -/
theorem two_limit_cauchy
    {Ω : ℕ → Type*} [∀ m, MeasurableSpace (Ω m)]
    (ν : ∀ m, Measure (Ω m)) [∀ m, IsProbabilityMeasure (ν m)]
    (A : ∀ m, Ω m → ℝ) (hA : ∀ᶠ m in atTop, Measurable (A m))
    {Λ : ℕ → ℕ → Type*} [∀ j m, MeasurableSpace (Λ j m)]
    (μ : ∀ j m, Measure (Λ j m)) (π : ∀ j m, Λ j m → Ω m)
    (hπ : ∀ j, ∀ᶠ m in atTop, MeasurePreserving (π j m) (μ j m) (ν m))
    (B : ∀ j m, Λ j m → ℝ)
    (F' : ℕ → ℝ) (hcv : ∀ j, CvP (μ j) (B j) (F' j)) (e : ℕ → ℝ → ENNReal)
    (he : ∀ t > 0, Tendsto (fun j => e j t) atTop (𝓝 0))
    (hc : ∀ j t, 0 < t → ∀ᶠ m in atTop,
      μ j m {ω | t ≤ |A m (π j m ω) - B j m ω|} ≤ e j t) :
    ∃ F, Tendsto F' atTop (𝓝 F) ∧ CvP ν A F := by
  have hC : CauchySeq F' := by
    apply Metric.cauchySeq_iff.2
    intro ε hε
    let t := ε / 4
    have ht : 0 < t := by
      dsimp [t]
      positivity
    obtain ⟨J, hJ⟩ := eventually_atTop.1
      ((he t ht).eventually (gt_mem_nhds (by norm_num : (0 : ℝ≥0∞) < 1 / 8)))
    refine ⟨J, ?_⟩
    intro j hj k hk
    have hbound (i : ℕ) (hi : J ≤ i) :
        ∀ᶠ m in atTop, ν m {ω | 2 * t ≤ |A m ω - F' i|} ≤ (1 / 4 : ℝ≥0∞) := by
      have hsmall := ENNReal.tendsto_nhds_zero.1 (hcv i t ht)
        (1 / 8) (by norm_num)
      filter_upwards [hc i t ht, hsmall, hπ i, hA] with m hm hb hπm hAm
      have hs : {ω | 2 * t ≤ |A m (π i m ω) - F' i|} ⊆
          {ω | t ≤ |A m (π i m ω) - B i m ω|} ∪ {ω | t ≤ |B i m ω - F' i|} := by
        intro ω hω
        by_contra hn
        simp only [Set.mem_union, Set.mem_ofPred_eq, not_or, not_le] at hn
        have hh := abs_sub_le (A m (π i m ω)) (B i m ω) (F' i)
        change 2 * t ≤ |A m (π i m ω) - F' i| at hω
        linarith [hn.1, hn.2]
      have hmset : MeasurableSet {ω | 2 * t ≤ |A m ω - F' i|} := by measurability
      calc
        _ = μ i m {ω | 2 * t ≤ |A m (π i m ω) - F' i|} :=
          (hπm.measure_preimage hmset.nullMeasurableSet).symm
        _ ≤ μ i m {ω | t ≤ |A m (π i m ω) - B i m ω|} +
            μ i m {ω | t ≤ |B i m ω - F' i|} :=
          (measure_mono hs).trans (measure_union_le _ _)
        _ ≤ 1 / 8 + 1 / 8 := add_le_add (hm.trans (hJ i hi).le) hb
        _ = _ := by
          apply (ENNReal.toReal_eq_toReal_iff' (by finiteness) (by finiteness)).1
          norm_num [ENNReal.toReal_add]
    obtain ⟨m, hm, hm'⟩ := ((hbound j hj).and (hbound k hk)).exists
    have hex : ∃ ω : Ω m, |A m ω - F' j| < 2 * t ∧ |A m ω - F' k| < 2 * t := by
      by_contra hn
      have hs : (Set.univ : Set (Ω m)) ⊆
          {ω | 2 * t ≤ |A m ω - F' j|} ∪ {ω | 2 * t ≤ |A m ω - F' k|} := by
        intro ω _
        by_contra hω
        simp only [Set.mem_union, Set.mem_ofPred_eq, not_or, not_le] at hω
        exact hn ⟨ω, hω⟩
      have hh := (measure_mono (μ := ν m) hs).trans (measure_union_le _ _)
      have : (1 : ℝ≥0∞) ≤ 1 / 4 + 1 / 4 := by
        simpa only [measure_univ] using hh.trans (add_le_add hm hm')
      have hreal := ENNReal.toReal_mono (by finiteness) this
      norm_num [ENNReal.toReal_add] at hreal
    obtain ⟨ω, hω, hω'⟩ := hex
    have hh := abs_sub_le (F' j) (A m ω) (F' k)
    rw [abs_sub_comm (F' j) (A m ω)] at hh
    rw [Real.dist_eq]
    dsimp [t] at hω hω'
    linarith
  obtain ⟨F, hF⟩ := cauchySeq_tendsto_of_complete hC
  exact ⟨F, hF, two_limit ν A hA μ π hπ B F' F hcv hF e he hc⟩

/-- An irrational asymptotic ratio satisfies the rational-profile reduction hypotheses. -/
theorem irrational_ratio_witness :
    Irrational (Real.sqrt 2) ∧
    Tendsto (fun m : ℕ => (⌊Real.sqrt 2 * m⌋₊ : ℝ) / m) atTop (𝓝 (Real.sqrt 2)) ∧
    ∃ D : ℕ, 0 < D ∧ ∃ s : Unit → ℕ, (∀ c, 0 < s c) ∧
      (∀ c, Real.sqrt 2 < (s c : ℝ) / D ∧ (s c : ℝ) / D < Real.sqrt 2 + 1 / 10) ∧
      Tendsto (base D) atTop atTop ∧
      (∀ᶠ m : ℕ in atTop, ∀ c, ⌊Real.sqrt 2 * m⌋₊ ≤ base D m * s c) ∧
      (∀ᶠ m : ℕ in atTop, ∀ _c : Unit, 0 < ⌊Real.sqrt 2 * m⌋₊) ∧
      (∀ᶠ m : ℕ in atTop, ∀ c,
        1 - (⌊Real.sqrt 2 * m⌋₊ : ℝ) / (base D m * s c : ℕ) ≤ 1 / 10) := by
  have hlim : Tendsto (fun m : ℕ => (⌊Real.sqrt 2 * m⌋₊ : ℝ) / m)
      atTop (𝓝 (Real.sqrt 2)) := by
    simpa only [Function.comp_def] using
      (tendsto_nat_floor_mul_div_atTop (Real.sqrt_nonneg (2 : ℝ))).comp tendsto_natCast_atTop_atTop
  refine ⟨irrational_sqrt_two, hlim, ?_⟩
  obtain ⟨D, hD, s, hs, hq, hb, hp⟩ :=
    rational_upper_approximation (η := (1 : ℝ) / 10) (fun _ : Unit => Real.sqrt 2)
      (fun _ => Real.sqrt_pos.2 (by norm_num)) (by norm_num)
  exact ⟨D, hD, s, hs, hq, hb, hp (fun _ m => ⌊Real.sqrt 2 * m⌋₊) (fun _ => hlim)⟩

#print axioms base_tendsto
#print axioms rational_upper_approximation
#print axioms rationalApproximant_spec
#print axioms rationalProfile_domination
#print axioms cvp_reindex
#print axioms cvp_zero_of_le_on
#print axioms two_limit
#print axioms cvp_limit_unique
#print axioms two_limit_cauchy
#print axioms irrational_ratio_witness

end TensorEngine.VardimReal
