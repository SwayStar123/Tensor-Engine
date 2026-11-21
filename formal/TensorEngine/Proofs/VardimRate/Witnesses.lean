import TensorEngine.Proofs.Programs.Rate.Rows
import TensorEngine.Proofs.VardimRate.Resampling

open MeasureTheory Finset
open scoped ENNReal

noncomputable section

namespace TensorEngine.VardimReal.Forward

open Programs

private lemma card_image_le_of_no_singletons {n s : ℕ} (a : Fin (2 * s) → Fin n)
    (ha : ∀ t, ∃ u, u ≠ t ∧ a u = a t) : (univ.image a).card ≤ s := by
  -- Each used label accounts for at least two of the 2s positions.
  have h : 2 * (univ.image a).card ≤ (univ : Finset (Fin (2 * s))).card := by
    apply Finset.mul_card_image_le_card (f := a) univ 2
    intro b hb
    obtain ⟨t, _, rfl⟩ := Finset.mem_image.mp hb
    obtain ⟨u, hut, hu⟩ := ha t
    exact Finset.one_lt_card.mpr ⟨u, mem_filter.mpr ⟨mem_univ _, hu⟩,
      t, mem_filter.mpr ⟨mem_univ _, rfl⟩, hut⟩
  rw [Finset.card_univ, Fintype.card_fin] at h
  omega

/-- P72 Lemma 2 counts words in which every used sample index occurs at least twice. -/
theorem card_words_without_singletons (n s : ℕ) (hs : 0 < s) :
    (univ.filter (fun a : Fin (2 * s) → Fin n =>
      ∀ t, ∃ u, u ≠ t ∧ a u = a t)).card ≤ (2 * s) ^ (2 * s) * n ^ s := by
  classical
  let Code := (Fin (2 * s) → Fin s) × (Fin s → Fin n)
  calc
    _ ≤ (univ : Finset Code).card := by
      -- Decode a position pattern and its label table by composition.
      apply Finset.card_le_card_of_surjOn (fun p : Code => p.2 ∘ p.1)
      intro a ha
      let labels := univ.image a
      have hlabels : labels.card ≤ s := card_image_le_of_no_singletons a (mem_filter.mp ha).2
      let slot : labels ↪ Fin s := labels.equivFin.toEmbedding.trans (Fin.castLEEmb hlabels)
      let used (t : Fin (2 * s)) : labels := ⟨a t, mem_image_of_mem a (mem_univ t)⟩
      -- Pad unused slots with the first label, which exists for every word since s > 0.
      let pad : Fin s → Fin n := fun _ => a ⟨0, by omega⟩
      refine ⟨(slot ∘ used, Function.extend slot Subtype.val pad), mem_univ _, ?_⟩
      funext t
      exact slot.injective.extend_apply Subtype.val pad (used t)
    _ = s ^ (2 * s) * n ^ s := by
      simp only [Code, Finset.card_univ, Fintype.card_prod, Fintype.card_fun, Fintype.card_fin]
    _ ≤ _ := Nat.mul_le_mul_right _ (Nat.pow_le_pow_left (by omega : s ≤ 2 * s) _)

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

/-- Local continuity of the singular Cholesky recursion on its exact zero-pivot branch. -/
theorem chol_tracks {M : ℕ} (mat : ℕ → Fin M) (k : ℕ)
    (Γ : (n : C → ℕ) → Seeds n T → ℕ → ℕ → ℝ) (Γ₀ : ℕ → ℕ → ℝ)
    (hΓ : ∀ a ≤ k, ∀ b ≤ k, mat a = mat b →
      Tracks T (fun n E => Γ n E a b) (Γ₀ a b))
    (hz : ∀ u < k, mat u = mat k → cholRec mat Γ₀ u u = 0 →
      ∀ n : C → ℕ, (∀ c, 0 < n c) → ∀ᵐ E ∂Limits.weightLaw (outerWidth n) T,
        cholRec mat (Γ n E) u u = 0) (t : ℕ) :
    Tracks T (fun n E => cholRec mat (Γ n E) k t) (cholRec mat Γ₀ k t) := by
  sorry

end TensorEngine.VardimReal.Forward
