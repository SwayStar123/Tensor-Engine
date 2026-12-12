/- Class invariance of the limit and the stored rows of the limit parameters. -/
import TensorEngine.Proofs.Programs.General.RowBasic

noncomputable section

namespace TensorEngine.Programs

variable {M : ℕ} (mat : ℕ → Fin M) (tr : ℕ → Bool) (σ : ℕ → ℝ) (φ : (k : ℕ) → (Fin k → ℝ) → ℝ)

lemma limStage_classmap {N N' : ℕ} (c : ℕ → Fin N) (c' : ℕ → Fin N') (hc : ∀ s t, c s = c t ↔ c' s = c' t) :
    ∀ k, limStage c σ φ k = limStage c' σ φ k
  | 0 => funext fun a => a.elim0
  | k + 1 => by
      funext a t
      simp only [limStage, limStage_classmap c c' hc k, cholRec_classmap c c' hc]

/-- The stored rows of the limit parameters are the rows computed at their own stage. -/
lemma pg_thetaStarG (K : ℕ) : ∀ k, ∀ s < k, ∀ t (ht : t ≤ s) (q : Fin 4),
    pg (thetaStarG mat tr σ φ K k) q s t
      = newRowStar mat tr σ φ K s (thetaStarG mat tr σ φ K s) ⟨t, Nat.lt_succ_of_le ht⟩ q
  | 0, s, hs, _, _, _ => absurd hs (Nat.not_lt_zero s)
  | k + 1, s, hs, t, ht, q => by
      show pg (growP (thetaStarG mat tr σ φ K k) (newRowStar mat tr σ φ K k (thetaStarG mat tr σ φ K k))) q s t = _
      rcases Nat.lt_succ_iff_lt_or_eq.1 hs with hs' | rfl
      · rw [pg_growP_old _ _ q hs' (lt_of_le_of_lt ht hs')]
        exact pg_thetaStarG K k s hs' t ht q
      · exact pg_growP_new _ _ q _

end TensorEngine.Programs
