/- Binomial domination of a sign count by independent events of probability at most 1/2, plus a tight witness. -/
import TensorEngine.Generated.GateLevel
open MeasureTheory ProbabilityTheory Matrix
namespace TensorEngine.GateLevel

/-- The binomial tail b_m(k) = 2^-m Σ_{r=k}^m C(m, r). -/
noncomputable def binomTail (m k : ℕ) : ℝ := (∑ r ∈ Finset.Icc k m, (m.choose r : ℝ)) / 2 ^ m

lemma binomTail_zero (m : ℕ) : binomTail m 0 = 1 := by
  have h : ∑ r ∈ Finset.Icc 0 m, (m.choose r : ℝ) = 2 ^ m := by
    rw [← Finset.Ico_add_one_right_eq_Icc, ← Finset.range_eq_Ico]
    exact_mod_cast Nat.sum_range_choose m
  simp [binomTail, h]

lemma binomTail_nonneg (m k : ℕ) : 0 ≤ binomTail m k := by
  unfold binomTail
  positivity

/-- Pascal's rule summed over a tail. -/
lemma choose_tail_succ (m k : ℕ) :
    ∑ r ∈ Finset.Icc (k + 1) (m + 1), (m + 1).choose r
      = ∑ r ∈ Finset.Icc (k + 1) m, m.choose r + ∑ r ∈ Finset.Icc k m, m.choose r := by
  have hshift : ∑ r ∈ Finset.Icc (k + 1) (m + 1), (m + 1).choose r
      = ∑ x ∈ Finset.Ico k (m + 1), (m + 1).choose (x + 1) := by
    rw [Finset.sum_Ico_add', ← Finset.Ico_add_one_right_eq_Icc]
  have htop : ∑ r ∈ Finset.Icc (k + 1) (m + 1), m.choose r = ∑ r ∈ Finset.Icc (k + 1) m, m.choose r := by
    refine (Finset.sum_subset (Finset.Icc_subset_Icc_right (Nat.le_succ m)) fun x hx hx' => ?_).symm
    simp only [Finset.mem_Icc, not_and, not_le] at hx hx'
    exact Nat.choose_eq_zero_of_lt (hx' hx.1)
  rw [hshift, ← htop]
  simp_rw [Nat.choose_succ_succ', Finset.sum_add_distrib]
  rw [Finset.Ico_add_one_right_eq_Icc, add_comm, ← Finset.Ico_add_one_right_eq_Icc k m, Finset.sum_Ico_add',
    Finset.Ico_add_one_right_eq_Icc]

/-- Adding one independent event of probability at most 1/2 averages the tails at k + 1 and k. -/
lemma sign_tail_step {Ω : Type*} [MeasureSpace Ω] [IsProbabilityMeasure (volume : Measure Ω)] {n : ℕ}
    {A : Fin n → Set Ω} (hA : ∀ i, MeasurableSet (A i)) (hind : iIndepSet A)
    (hhalf : ∀ i, volume (A i) ≤ 1 / 2) {s : Finset (Fin n)} {j : Fin n} (hj : j ∉ s) (k : ℕ)
    (ih : ∀ k : ℕ, (volume : Measure Ω).real {ω | (k : ℝ) ≤ ∑ i ∈ s, (A i).indicator (fun _ => (1 : ℝ)) ω}
      ≤ binomTail s.card k) :
    (volume : Measure Ω).real {ω | ((k + 1 : ℕ) : ℝ) ≤ ∑ i ∈ insert j s, (A i).indicator (fun _ => (1 : ℝ)) ω}
      ≤ (binomTail s.card (k + 1) + binomTail s.card k) / 2 := by
  set f : Fin n → Ω → ℝ := fun i => (A i).indicator fun _ => 1 with hf
  have hmeas : ∀ i, Measurable (f i) := fun i => measurable_const.indicator (hA i)
  have hXY : IndepFun (∑ i ∈ s, f i) (f j) volume :=
    (hind.iIndepFun_indicator).indepFun_finsetSum_of_notMem hmeas hj
  have hX : ∀ ω, (∑ i ∈ s, f i) ω = ∑ i ∈ s, f i ω := fun ω => Finset.sum_apply ω s f
  set E1 := {ω | ((k + 1 : ℕ) : ℝ) ≤ ∑ i ∈ s, f i ω}
  set E0 := {ω | (k : ℝ) ≤ ∑ i ∈ s, f i ω}
  have hE : ∀ c : ℝ, {ω | c ≤ ∑ i ∈ s, f i ω} = (∑ i ∈ s, f i) ⁻¹' Set.Ici c := by
    intro c
    ext ω
    simp [hX]
  have h1 : f j ⁻¹' {1} = A j := by
    ext ω
    by_cases h : ω ∈ A j <;> simp [hf, h]
  have h0 : f j ⁻¹' {0} = (A j)ᶜ := by
    ext ω
    by_cases h : ω ∈ A j <;> simp [hf, h]
  have hmul : ∀ (c : ℝ) (T : Set ℝ), MeasurableSet T →
      (volume : Measure Ω).real ({ω | c ≤ ∑ i ∈ s, f i ω} ∩ f j ⁻¹' T)
        = (volume : Measure Ω).real {ω | c ≤ ∑ i ∈ s, f i ω} * (volume : Measure Ω).real (f j ⁻¹' T) := by
    intro c T hT
    rw [hE, measureReal_def, measureReal_def, measureReal_def,
      hXY.measure_inter_preimage_eq_mul _ _ measurableSet_Ici hT, ENNReal.toReal_mul]
  have hsplit : {ω | ((k + 1 : ℕ) : ℝ) ≤ ∑ i ∈ insert j s, f i ω} = (E1 ∩ (A j)ᶜ) ∪ (E0 ∩ A j) := by
    ext ω
    by_cases h : ω ∈ A j
    · simp [E1, E0, Finset.sum_insert hj, hf, h]
      rw [add_comm (k : ℝ) 1, add_le_add_iff_left]
    · simp [E1, E0, Finset.sum_insert hj, hf, h]
  have hdisj : Disjoint (E1 ∩ (A j)ᶜ) (E0 ∩ A j) :=
    Set.disjoint_left.2 fun ω h h' => h.2 h'.2
  have hmE0 : MeasurableSet E0 :=
    (Finset.measurable_sum s fun i _ => hmeas i) measurableSet_Ici
  have hp : (volume : Measure Ω).real (A j) ≤ 1 / 2 := by
    have := ENNReal.toReal_mono (by simp) (hhalf j)
    simpa [measureReal_def] using this
  have hab : (volume : Measure Ω).real E1 ≤ (volume : Measure Ω).real E0 :=
    measureReal_mono fun ω h => by
      simp only [E1, E0, Set.mem_ofPred_eq] at h ⊢
      push_cast at h
      linarith
  have hcompl : (volume : Measure Ω).real (A j)ᶜ = 1 - (volume : Measure Ω).real (A j) := by
    rw [measureReal_compl (hA j), probReal_univ]
  change (volume : Measure Ω).real {ω | ((k + 1 : ℕ) : ℝ) ≤ ∑ i ∈ insert j s, f i ω} ≤ _
  rw [hsplit, measureReal_union hdisj (hmE0.inter (hA j)), ← h0, ← h1, hmul _ _ (measurableSet_singleton _),
    hmul _ _ (measurableSet_singleton _), h0, h1, hcompl]
  have ha := ih (k + 1)
  have hb := ih k
  have hp0 := measureReal_nonneg (μ := (volume : Measure Ω)) (s := A j)
  nlinarith [mul_nonneg (sub_nonneg.2 hp) (sub_nonneg.2 hab)]

lemma binomTail_succ (m k : ℕ) :
    binomTail (m + 1) (k + 1) = (binomTail m (k + 1) + binomTail m k) / 2 := by
  have h := congrArg (fun x : ℕ => (x : ℝ)) (choose_tail_succ m k)
  push_cast at h
  rw [binomTail, binomTail, binomTail, h, pow_succ]
  field_simp

/-- Binomial domination of the count over any index set, by induction on it. -/
lemma sign_tail_le {Ω : Type*} [MeasureSpace Ω] [IsProbabilityMeasure (volume : Measure Ω)] {n : ℕ}
    {A : Fin n → Set Ω} (hA : ∀ i, MeasurableSet (A i)) (hind : iIndepSet A)
    (hhalf : ∀ i, volume (A i) ≤ 1 / 2) (s : Finset (Fin n)) (k : ℕ) :
    (volume : Measure Ω).real {ω | (k : ℝ) ≤ ∑ i ∈ s, (A i).indicator (fun _ => (1 : ℝ)) ω}
      ≤ binomTail s.card k := by
  induction s using Finset.induction_on generalizing k with
  | empty =>
    cases k with
    | zero => simp [binomTail_zero]
    | succ k =>
      have : {ω : Ω | ((k + 1 : ℕ) : ℝ) ≤ (0 : ℝ)} = ∅ := by
        ext ω
        simp only [Set.mem_ofPred_eq, Set.mem_empty_iff_false, iff_false, not_le]
        positivity
      simp only [Finset.sum_empty]
      rw [this, measureReal_empty]
      exact binomTail_nonneg _ _
  | insert j s hj ih =>
    cases k with
    | zero => simp [binomTail_zero]
    | succ k =>
      rw [Finset.card_insert_of_notMem hj, binomTail_succ]
      exact sign_tail_step hA hind hhalf hj k ih

/-- A count dominated by independent events of probability at most 1/2 has the binomial tail. -/
theorem sign_tail_domination : TensorEngine.sign_tail_domination_identity := by
  intro Ω _ _ n k A count hA hind hhalf hcount
  have hsub : {ω | k ≤ count ω}
      ⊆ {ω | (k : ℝ) ≤ ∑ i ∈ Finset.univ, (A i).indicator (fun _ => (1 : ℝ)) ω} :=
    fun ω (h : k ≤ count ω) => le_trans (by exact_mod_cast h) (hcount ω)
  calc volume {ω | k ≤ count ω}
      ≤ volume {ω | (k : ℝ) ≤ ∑ i ∈ Finset.univ, (A i).indicator (fun _ => (1 : ℝ)) ω} :=
        measure_mono hsub
    _ = ENNReal.ofReal ((volume : Measure Ω).real
          {ω | (k : ℝ) ≤ ∑ i ∈ Finset.univ, (A i).indicator (fun _ => (1 : ℝ)) ω}) :=
        (ofReal_measureReal).symm
    _ ≤ ENNReal.ofReal (binomTail n k) := by
        refine ENNReal.ofReal_le_ofReal ?_
        simpa using sign_tail_le hA hind hhalf Finset.univ k

lemma two_coins_apply (F : Finset (Bool × Bool)) :
    ((1 / 4 : ENNReal) • Measure.count) (F : Set (Bool × Bool)) = F.card / 4 := by
  rw [Measure.smul_apply, smul_eq_mul, Measure.count_apply_finset, div_eq_mul_inv, div_eq_mul_inv,
    one_mul, mul_comm]

/-- Two fair independent coins counted at k = 2 attain b_2(2) = 1/4: the binomial tail is tight. -/
theorem sign_tail_domination_witness :
    let μ : Measure (Bool × Bool) := (1 / 4 : ENNReal) • Measure.count
    let A : Fin 2 → Set (Bool × Bool) := ![{ω | ω.1 = true}, {ω | ω.2 = true}]
    let count : Bool × Bool → ℕ := fun ω => ω.1.toNat + ω.2.toNat
    IsProbabilityMeasure μ ∧ iIndepSet A μ ∧ (∀ i, μ (A i) ≤ 1 / 2) ∧
      (∀ ω, (count ω : ℝ) ≤ ∑ i, (A i).indicator (fun _ => (1 : ℝ)) ω) ∧
      μ {ω | 2 ≤ count ω} = ENNReal.ofReal ((∑ r ∈ Finset.Icc 2 2, ((2 : ℕ).choose r : ℝ)) / 2 ^ 2) := by
  intro μ A count
  have half : (2 : ENNReal) / 4 = 1 / 2 := by
    rw [show (4 : ENNReal) = 2 * 2 by norm_num, ENNReal.div_eq_inv_mul, ENNReal.mul_inv (by simp) (by simp),
      mul_assoc, ENNReal.inv_mul_cancel (by simp) (by simp), mul_one, one_div]
  have hA0 : A 0 = ↑({(true, false), (true, true)} : Finset (Bool × Bool)) := by
    ext ⟨a, b⟩
    cases a <;> cases b <;> simp [A]
  have hA1 : A 1 = ↑({(false, true), (true, true)} : Finset (Bool × Bool)) := by
    ext ⟨a, b⟩
    cases a <;> cases b <;> simp [A]
  have h01 : A 0 ∩ A 1 = ↑({(true, true)} : Finset (Bool × Bool)) := by
    ext ⟨a, b⟩
    cases a <;> cases b <;> simp [A]
  have hcount : {ω | 2 ≤ count ω} = ↑({(true, true)} : Finset (Bool × Bool)) := by
    ext ⟨a, b⟩
    cases a <;> cases b <;> simp [count]
  have hA : ∀ i, μ (A i) = 1 / 2 := by
    refine Fin.forall_fin_two.2 ⟨?_, ?_⟩
    · rw [hA0, two_coins_apply, Finset.card_pair (by decide)]
      exact_mod_cast half
    · rw [hA1, two_coins_apply, Finset.card_pair (by decide)]
      exact_mod_cast half
  have huniv : μ Set.univ = 1 := by
    rw [← Finset.coe_univ, two_coins_apply]
    exact ENNReal.div_self (by simp) (by simp)
  have hquarter : (1 : ENNReal) / 4 = (1 / 2) ^ 2 := by
    rw [one_div, one_div, ← ENNReal.inv_pow]
    norm_num
  refine ⟨⟨huniv⟩, ?_, fun i => (hA i).le, ?_, ?_⟩
  · rw [iIndepSet_iff_meas_biInter fun i => (Set.toFinite _).measurableSet]
    intro s
    have hs : s = ∅ ∨ s = {0} ∨ s = {1} ∨ s = {0, 1} := by
      revert s
      decide
    rcases hs with rfl | rfl | rfl | rfl
    · simpa using huniv
    · simp [hA]
    · simp [hA]
    · rw [Finset.set_biInter_insert, Finset.set_biInter_singleton, h01, two_coins_apply, Finset.prod_pair (by decide),
        hA, hA, ← pow_two, ← hquarter]
      simp
  · rintro ⟨a, b⟩
    cases a <;> cases b <;> norm_num [A, count, Fin.sum_univ_two]
  · rw [hcount, two_coins_apply]
    norm_num
    rw [ENNReal.ofReal_div_of_pos (by norm_num)]
    simp

end TensorEngine.GateLevel
