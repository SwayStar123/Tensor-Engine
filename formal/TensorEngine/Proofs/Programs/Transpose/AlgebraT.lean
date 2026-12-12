/- The partner of a transposed use and the forward columns of the resampled program. -/
import TensorEngine.Proofs.Programs.Transpose.Defs
import TensorEngine.Proofs.Programs.Plumbing
import TensorEngine.Proofs.Programs.Resample

open MeasureTheory ProbabilityTheory Finset

noncomputable section

namespace TensorEngine.Programs

variable {M : ℕ} (mat : ℕ → Fin M) (tr : ℕ → Bool) (σ : ℕ → ℝ) (φ : (k : ℕ) → (Fin k → ℝ) → ℝ) {n : ℕ}

/-! ### Partners -/

lemma partner_unique {k s t : ℕ} (hFB : FwdThenBwd mat tr (k + 1)) (hs : s < k) (ht : t < k)
    (hms : mat s = mat k) (hmt : mat t = mat k) : s = t := by
  by_contra hne
  rcases lt_or_gt_of_ne hne with h | h
  · have h1 := (hFB s t h (by omega) (hms.trans hmt.symm)).2
    have h2 := (hFB t k ht (by omega) hmt).1
    rw [h1] at h2
    exact absurd h2 (by simp)
  · have h1 := (hFB t s h (by omega) (hmt.trans hms.symm)).2
    have h2 := (hFB s k hs (by omega) hms).1
    rw [h1] at h2
    exact absurd h2 (by simp)

lemma sum_partner {k s0 : ℕ} (hFB : FwdThenBwd mat tr (k + 1)) (hs0 : s0 < k) (hm : mat s0 = mat k)
    {α : Type*} [AddCommMonoid α] (F : Fin k → α) :
    ∑ s : Fin k, (if mat s = mat k then F s else 0) = F ⟨s0, hs0⟩ := by
  rw [Finset.sum_eq_single ⟨s0, hs0⟩]
  · simp [hm]
  · intro b _ hb
    rw [if_neg]
    intro hb'
    exact hb (Fin.ext (partner_unique mat tr hFB b.isLt hs0 hb' hm))
  · simp

lemma sum_no_partner {k : ℕ} (hno : ∀ s < k, mat s ≠ mat k) {α : Type*} [AddCommMonoid α] (F : Fin k → α) :
    ∑ s : Fin k, (if mat s = mat k then F s else 0) = 0 :=
  Finset.sum_eq_zero fun s _ => if_neg (hno s s.isLt)

lemma fresh_of_partner {k s0 : ℕ} (hFB : FwdThenBwd mat tr (k + 1)) (hs0 : s0 < k) (hm : mat s0 = mat k) :
    ∀ t < s0, mat t ≠ mat s0 := by
  intro t ht hmt
  have h1 := (hFB t s0 ht (by omega) hmt).2
  have h2 := (hFB s0 k hs0 (by omega) hm).1
  rw [h1] at h2
  exact absurd h2 (by simp)

lemma fresh_of_false {k : ℕ} (hFB : FwdThenBwd mat tr (k + 1)) (hk : tr k = false) : ∀ s < k, mat s ≠ mat k := by
  intro s hs hm
  have := (hFB s k hs (by omega) hm).2
  rw [hk] at this
  exact absurd this (by simp)

lemma aHat_eq {k : ℕ} (G : Fin n → Fin k → ℝ) :
    aHat σ φ G = Real.sqrt (ip (xin σ φ G k) (xin σ φ G k)) := by
  unfold aHat ip xin
  congr 2
  exact sum_congr rfl fun i _ => sq _

/-! ### The resampled program -/

lemma resT_succ_eq (k : ℕ) (E : Fin n → Fin (k + 1) → ℝ) :
    resT mat tr σ φ n (k + 1) E = fun i => Fin.snoc (α := fun _ => ℝ) (resT mat tr σ φ n k (initCol E) i)
      (bHat mat tr σ φ (resT mat tr σ φ n k (initCol E)) (fun i' => E i' (Fin.last k))
          * partIn mat σ φ k (resT mat tr σ φ n k (initCol E) i)
        + aHat σ φ (resT mat tr σ φ n k (initCol E)) * E i (Fin.last k)) := rfl

/-- A forward instruction's resampled column is ‖x̃^s‖_n e^s. -/
theorem resT_col_fwd : ∀ (k : ℕ) (E : Fin n → Fin k → ℝ) (i : Fin n) (s : Fin k),
    tr s = false → resT mat tr σ φ n k E i s
      = Real.sqrt (ip (xin σ φ (resT mat tr σ φ n k E) s) (xin σ φ (resT mat tr σ φ n k E) s)) * E i s
  | 0, _, _, s, _ => s.elim0
  | k + 1, E, i, s, hs => by
      have hG := resT_succ_eq mat tr σ φ k E
      refine Fin.lastCases ?_ (fun s' => ?_) s hs
      · intro hs
        rw [hG]
        simp only [Fin.snoc_last, Fin.val_last] at hs ⊢
        rw [xin_snoc σ φ _ _ le_rfl, ← aHat_eq, bHat, if_neg (by simp [hs]), zero_mul, zero_add]
      · intro hs
        rw [hG]
        simp only [Fin.snoc_castSucc, Fin.coe_castSucc] at hs ⊢
        rw [resT_col_fwd k (initCol E) i s' hs, xin_snoc σ φ _ _ s'.isLt.le]
        rfl

end TensorEngine.Programs
