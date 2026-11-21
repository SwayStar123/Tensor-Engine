import TensorEngine.Proofs.Programs.Rate.Rows
import TensorEngine.Proofs.VardimRate.Resampling

open MeasureTheory Finset
open scoped ENNReal

noncomputable section

namespace TensorEngine.VardimReal.Forward

open Programs

/-- P72 Lemma 2 counts words in which every used sample index occurs at least twice. -/
theorem card_words_without_singletons (n s : ℕ) (hs : 0 < s) :
    (univ.filter (fun a : Fin (2 * s) → Fin n =>
      ∀ t, ∃ u, u ≠ t ∧ a u = a t)).card ≤ (2 * s) ^ (2 * s) * n ^ s := by
  sorry

/-- P72 (4), the centered even-moment estimate before applying Markov's inequality. -/
theorem iid_centered_sum_even {Ω : Type*} [MeasurableSpace Ω] (μ : Measure Ω) [IsProbabilityMeasure μ]
    (f : Ω → ℝ) {s : ℕ} (hs : 0 < s) (hf : Measurable f) (hL : MemLp f (2 * (s : ℝ≥0∞)) μ)
    (n : ℕ) :
    (∫ x : Fin n → Ω, (∑ i, (f (x i) - ∫ y, f y ∂μ)) ^ (2 * s) ∂(Measure.pi fun _ => μ)) ≤
      (4 * (s : ℝ)) ^ (2 * s) * (n : ℝ) ^ s * ∫ y, |f y| ^ (2 * s) ∂μ := by
  sorry

/-- P72 Lemma 2, with the sample-size-independent constant in (4). -/
theorem iid_average_tail_even {Ω : Type*} [MeasurableSpace Ω] (μ : Measure Ω) [IsProbabilityMeasure μ]
    (f : Ω → ℝ) {s : ℕ} (hs : 0 < s) (hf : Measurable f) (hL : MemLp f (2 * (s : ℝ≥0∞)) μ)
    {t : ℝ} (ht : 0 < t) {n : ℕ} (hn : 0 < n) :
    (Measure.pi fun _ : Fin n => μ) {x | t ≤ |(∑ i, f (x i)) / n - ∫ y, f y ∂μ|} ≤
      ENNReal.ofReal (((4 * (s : ℝ)) ^ (2 * s) * ∫ y, |f y| ^ (2 * s) ∂μ) /
        (t ^ (2 * s) * (n : ℝ) ^ s)) := by
  sorry

variable {C : Type} [Fintype C] [Nonempty C] {T : ℕ}

/-- All fixed-threshold errors of a statistic on the innovation space have the profile rate. -/
def Tracks {V : Type*} [SeminormedAddCommGroup V] (T : ℕ)
    (X : (n : C → ℕ) → Seeds n T → V) (x : V) : Prop :=
  ∀ ε > (0 : ℝ), ∀ s : ℕ, ProfileBound s fun n =>
    Limits.weightLaw (outerWidth n) T {E | ε ≤ ‖X n E - x‖}

def linearAverage {k : ℕ} (n : C → ℕ) (c : C) (f : (Fin k → ℝ) → ℝ)
    (A : Fin k → Fin k → ℝ) (E : Seeds n T) : ℝ :=
  (∑ i : Fin (n c), f (mv A (prefixRows (n := n) k E (rowIndex n c i)))) / n c

/-- P72 (16) for one fixed PL witness on the rows of its own class. -/
theorem fixed_class_average_tracks {k : ℕ} (hk : k ≤ T) (c : C) (f : (Fin k → ℝ) → ℝ)
    {L : ℝ} {p : ℕ} (hf : Limits.PseudoLipschitz f L p) :
    Tracks T (fun n E => (∑ i : Fin (n c), f (prefixRows (n := n) k E (rowIndex n c i))) / n c)
      (∫ ξ, f ξ ∂stdPi k) := by
  sorry

/-- P72 Lemma 5, one class average with random linear row coefficients as in (22). -/
theorem class_average_tracks {k : ℕ} (hk : k ≤ T) (c : C)
    (A : (n : C → ℕ) → Seeds n T → Fin k → Fin k → ℝ) (A₀ : Fin k → Fin k → ℝ)
    (hA : Tracks T A A₀) (f : (Fin k → ℝ) → ℝ) {L : ℝ} {p : ℕ}
    (hf : Limits.PseudoLipschitz f L p) :
    Tracks T (fun n E => linearAverage n c f (A n E) E)
      (∫ ξ, f (mv A₀ ξ) ∂stdPi k) := by
  sorry

open Filter Topology

/-- At fixed order, events whose complements have the profile bound form a filter. -/
private lemma exists_profile_filter (s : ℕ) :
    ∃ l : Filter (Σ n : C → ℕ, Seeds n T), ∀ p : (Σ n : C → ℕ, Seeds n T) → Prop,
      (∀ᶠ z in l, p z) ↔ ProfileBound s (fun n =>
        Limits.weightLaw (outerWidth n) T {E | ¬ p ⟨n, E⟩}) := by
  let mass (U : Set (Σ n : C → ℕ, Seeds n T)) (n : C → ℕ) :=
    Limits.weightLaw (outerWidth n) T {E | ⟨n, E⟩ ∈ U}
  refine ⟨Filter.comk (fun U => ProfileBound s (mass U)) ?_ ?_ ?_, fun _ => Iff.rfl⟩
  · refine ⟨0, fun n _ => ?_⟩
    simp [mass]
  · intro V hV U hUV
    obtain ⟨K, hK⟩ := hV
    refine ⟨K, fun n hn => (measure_mono ?_).trans (hK n hn)⟩
    exact fun E hE => hUV hE
  · intro U hU V hV
    obtain ⟨K, hK⟩ := hU
    obtain ⟨L, hL⟩ := hV
    refine ⟨K + L, fun n hn => ?_⟩
    -- The same profile factor multiplies both constants in the union bound.
    have hle : mass (U ∪ V) n ≤ mass U n + mass V n := measure_union_le _ _
    exact hle.trans (by simpa only [ENNReal.coe_add, add_mul] using add_le_add (hK n hn) (hL n hn))

/-- Local continuity of the singular Cholesky recursion on its exact zero-pivot branch. -/
theorem chol_tracks {M : ℕ} (mat : ℕ → Fin M) (k : ℕ)
    (Γ : (n : C → ℕ) → Seeds n T → ℕ → ℕ → ℝ) (Γ₀ : ℕ → ℕ → ℝ)
    (hΓ : ∀ a ≤ k, ∀ b ≤ k, mat a = mat b →
      Tracks T (fun n E => Γ n E a b) (Γ₀ a b))
    (hz : ∀ u < k, mat u = mat k → cholRec mat Γ₀ u u = 0 →
      ∀ n : C → ℕ, (∀ c, 0 < n c) → ∀ᵐ E ∂Limits.weightLaw (outerWidth n) T,
        cholRec mat (Γ n E) u u = 0) (t : ℕ) :
    Tracks T (fun n E => cholRec mat (Γ n E) k t) (cholRec mat Γ₀ k t) := by
  classical
  intro ε hε s
  obtain ⟨l, hl⟩ := exists_profile_filter (C := C) (T := T) s
  let G (z : Σ n : C → ℕ, Seeds n T) := Γ z.1 z.2
  -- The Gram tail bound puts every ball around the reference entry in this filter.
  have gram (a : ℕ) (ha : a ≤ k) (b : ℕ) (hb : b ≤ k) (hm : mat a = mat b) :
      Tendsto (fun z => G z a b) l (𝓝 (Γ₀ a b)) := by
    refine Metric.tendsto_nhds.mpr fun δ hδ => (hl _).2 ?_
    simpa only [G, dist_eq_norm, not_lt] using hΓ a ha b hb hm δ hδ s
  have pivot (u : ℕ) (hu : u < k) (hm : mat u = mat k) (h0 : cholRec mat Γ₀ u u = 0) :
      ∀ᶠ z in l, cholRec mat (G z) u u = 0 := by
    apply (hl _).2
    refine ⟨0, fun n hn => ?_⟩
    simpa only [ENNReal.coe_zero, zero_mul] using (ae_iff.mp (hz u hu hm h0 n hn)).le
  -- Earlier rows are needed only for the queried matrix, earlier columns within each row.
  have row : ∀ a, a ≤ k → mat a = mat k → ∀ b,
      Tendsto (fun z => cholRec mat (G z) a b) l (𝓝 (cholRec mat Γ₀ a b)) := by
    intro a
    induction a using Nat.strong_induction_on with
    | _ a iha =>
    intro ha hma b
    induction b using Nat.strong_induction_on with
    | _ b ihb =>
    rcases lt_trichotomy b a with hba | heq | hab
    · by_cases hm : mat b = mat a
      · have hbk : b < k := lt_of_lt_of_le hba ha
        have hmb : mat b = mat k := hm.trans hma
        simp only [fun B => cholRec_lt_same mat B hba hm]
        by_cases h0 : cholRec mat Γ₀ b b = 0
        · -- On the exact zero-pivot event, the entire quotient vanishes.
          rw [h0, div_zero]
          apply tendsto_const_nhds.congr'
          filter_upwards [pivot b hbk hmb h0] with z hz'
          rw [hz', div_zero]
        · -- Division is continuous at the nonzero reference pivot.
          refine ((gram a ha b hbk.le hm.symm).sub ?_).div (iha b hba hbk.le hmb b) h0
          refine tendsto_finsetSum (f := fun (j : Fin b) z => if mat j = mat a then
            cholRec mat (G z) b j * cholRec mat (G z) a j else 0) univ fun j _ => ?_
          by_cases hj : mat (j : ℕ) = mat a
          · simp only [hj, ite_true]
            exact (iha b hba hbk.le hmb j).mul (ihb j j.isLt)
          · simp only [hj, ite_false]
            exact tendsto_const_nhds
      · simp only [fun B => cholRec_lt_ne mat B hba hm]
        exact tendsto_const_nhds
    · subst b
      -- The diagonal uses the continuous real square root, including at zero.
      simp only [fun B => cholRec_diag mat B a]
      refine ((gram a ha a ha rfl).sub ?_).sqrt
      refine tendsto_finsetSum (f := fun (j : Fin a) z => if mat j = mat a then
        cholRec mat (G z) a j ^ 2 else 0) univ fun j _ => ?_
      by_cases hj : mat (j : ℕ) = mat a
      · simp only [hj, ite_true]
        exact (ihb j j.isLt).pow 2
      · simp only [hj, ite_false]
        exact tendsto_const_nhds
    · simp only [fun B => cholRec_gt mat B hab]
      exact tendsto_const_nhds
  have hev := Metric.tendsto_nhds.mp (row k le_rfl rfl t) ε hε
  simpa only [G, dist_eq_norm, not_lt] using (hl _).1 hev

end TensorEngine.VardimReal.Forward
