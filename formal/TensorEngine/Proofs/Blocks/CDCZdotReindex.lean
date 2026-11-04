/- Order-preserving reindexing of a matrix-use class, including zero Cholesky pivots. -/
import TensorEngine.Proofs.Programs.Chol

open Finset

noncomputable section

namespace TensorEngine.Blocks.CDC

open Programs

variable {M N : ℕ} {c : ℕ → Fin M} {d : ℕ → Fin N} {ι : ℕ → ℕ}

/-- Every member of a selected embedded class comes from exactly one original instruction. -/
def ClassReindex (c : ℕ → Fin M) (d : ℕ → Fin N) (ι : ℕ → ℕ) : Prop :=
  ∀ j k, d j = d (ι k) ↔ ∃ s, j = ι s ∧ c s = c k

lemma ClassReindex.eq_iff (h : ClassReindex c d ι) (hι : StrictMono ι) (s k : ℕ) :
    d (ι s) = d (ι k) ↔ c s = c k := by
  constructor
  · intro he
    obtain ⟨t, ht, hc⟩ := (h (ι s) k).1 he
    exact (hι.injective ht) ▸ hc
  · intro hc
    exact (h (ι s) k).2 ⟨s, rfl, hc⟩

/-- A sum over earlier embedded uses is the sum over earlier original uses. -/
lemma ClassReindex.sum (h : ClassReindex c d ι) (hι : StrictMono ι)
    {E : Type*} [AddCommMonoid E] (k l : ℕ) (f : ℕ → E) :
    (∑ j : Fin (ι k), if d j = d (ι l) then f j else 0) =
      ∑ s : Fin k, if c s = c l then f (ι s) else 0 := by
  have hs : (range (ι k)).filter (fun j => d j = d (ι l)) =
      ((range k).filter (fun s => c s = c l)).image ι := by
    ext j
    simp only [mem_filter, mem_range, mem_image]
    constructor
    · rintro ⟨hj, hc⟩
      obtain ⟨s, rfl, hcs⟩ := (h j l).1 hc
      exact ⟨s, ⟨hι.lt_iff_lt.1 hj, hcs⟩, rfl⟩
    · rintro ⟨s, ⟨hs, hc⟩, rfl⟩
      exact ⟨hι hs, (h.eq_iff hι s l).2 hc⟩
  rw [Fin.sum_univ_eq_sum_range (fun j => if d j = d (ι l) then f j else 0),
    Fin.sum_univ_eq_sum_range (fun s => if c s = c l then f (ι s) else 0),
    ← sum_filter, hs, sum_image (fun _ _ _ _ he => hι.injective he), sum_filter]

/-- Inserting instructions of other matrix-use classes does not alter Cholesky coefficients.
    No positive-pivot assumption is needed: both recursions use the same total inverse. -/
theorem cholRec_reindex (h : ClassReindex c d ι) (hι : StrictMono ι)
    {Γ Γ' : ℕ → ℕ → ℝ} (K : ℕ)
    (hΓ : ∀ k < K, ∀ s < K, c s = c k → Γ' (ι k) (ι s) = Γ k s) :
    ∀ k, k < K → ∀ s, cholRec d Γ' (ι k) (ι s) = cholRec c Γ k s := by
  intro k
  induction k using Nat.strong_induction_on with
  | h k ihk =>
    intro hk s
    induction s using Nat.strong_induction_on with
    | h s ihs =>
      rcases lt_trichotomy s k with hsk | hsk | hks
      · by_cases hc : c s = c k
        · rw [cholRec_lt_same d Γ' (hι hsk) ((h.eq_iff hι s k).2 hc),
            cholRec_lt_same c Γ hsk hc, hΓ k hk s (hsk.trans hk) hc,
            ihk s hsk (hsk.trans hk) s,
            h.sum hι s k (fun t => cholRec d Γ' (ι s) t * cholRec d Γ' (ι k) t)]
          congr 2
          apply sum_congr rfl
          intro t _
          split_ifs
          · rw [ihk s hsk (hsk.trans hk) t, ihs t t.isLt]
          · rfl
        · rw [cholRec_lt_ne c Γ hsk hc,
            cholRec_lt_ne d Γ' (hι hsk) (fun he => hc ((h.eq_iff hι s k).1 he))]
      · subst s
        rw [cholRec_diag, cholRec_diag, hΓ k hk k hk rfl,
          h.sum hι k k (fun t => cholRec d Γ' (ι k) t ^ 2)]
        congr 2
        apply sum_congr rfl
        intro t _
        split_ifs
        · rw [ihs t t.isLt]
        · rfl
      · rw [cholRec_gt c Γ hks, cholRec_gt d Γ' (hι hks)]

#print axioms cholRec_reindex

/-- Row k of Cholesky only reads the earlier Gram entries in k's own class. -/
theorem cholRec_congr_class {Γ Γ' : ℕ → ℕ → ℝ} (k : ℕ)
    (hΓ : ∀ a ≤ k, ∀ b ≤ k, c a = c k → c b = c k → Γ a b = Γ' a b) (s : ℕ) :
    cholRec c Γ k s = cholRec c Γ' k s := by
  have key : ∀ a, a ≤ k → c a = c k → ∀ b, cholRec c Γ a b = cholRec c Γ' a b := by
    intro a
    induction a using Nat.strong_induction_on with
    | h a iha =>
      intro ha hca b
      induction b using Nat.strong_induction_on with
      | h b ihb =>
        rcases lt_trichotomy b a with hba | hba | hab
        · by_cases hc : c b = c a
          · rw [cholRec_lt_same c Γ hba hc, cholRec_lt_same c Γ' hba hc,
              hΓ a ha b (hba.le.trans ha) hca (hc.trans hca),
              iha b hba (hba.le.trans ha) (hc.trans hca) b]
            congr 2
            apply sum_congr rfl
            intro t _
            split_ifs
            · rw [iha b hba (hba.le.trans ha) (hc.trans hca) t, ihb t t.isLt]
            · rfl
          · rw [cholRec_lt_ne c Γ hba hc, cholRec_lt_ne c Γ' hba hc]
        · subst b
          rw [cholRec_diag, cholRec_diag, hΓ a ha a ha hca hca]
          congr 2
          apply sum_congr rfl
          intro t _
          split_ifs
          · rw [ihb t t.isLt]
          · rfl
        · rw [cholRec_gt c Γ hab, cholRec_gt c Γ' hab]
  exact key k le_rfl rfl s

#print axioms cholRec_congr_class

end TensorEngine.Blocks.CDC
