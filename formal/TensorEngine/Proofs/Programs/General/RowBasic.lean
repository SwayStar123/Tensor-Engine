/- Lookup in finite rows and row states. -/
import TensorEngine.Proofs.Programs.General.Defs
import TensorEngine.Proofs.Programs.OddGauss

open MeasureTheory ProbabilityTheory Finset

noncomputable section

namespace TensorEngine.Programs

variable {k : ℕ}

lemma sg_snoc_lt (S : Fin k → Fin 2 → ℝ) (v : Fin 2 → ℝ) (q : Fin 2) {s : ℕ} (hs : s < k) :
    sg (Fin.snoc (α := fun _ => Fin 2 → ℝ) S v) q s = sg S q s := by
  unfold sg
  rw [dif_pos (hs.trans (Nat.lt_succ_self k)), dif_pos hs]
  have e1 : (⟨s, hs.trans (Nat.lt_succ_self k)⟩ : Fin (k + 1)) = Fin.castSucc ⟨s, hs⟩ := rfl
  rw [e1, Fin.snoc_castSucc]

lemma sg_snoc_last (S : Fin k → Fin 2 → ℝ) (v : Fin 2 → ℝ) (q : Fin 2) :
    sg (Fin.snoc (α := fun _ => Fin 2 → ℝ) S v) q k = v q := by
  unfold sg
  rw [dif_pos (Nat.lt_succ_self k)]
  have e1 : (⟨k, Nat.lt_succ_self k⟩ : Fin (k + 1)) = Fin.last k := rfl
  rw [e1, Fin.snoc_last]

lemma sg_of_lt (S : Fin k → Fin 2 → ℝ) (q : Fin 2) (s : Fin k) : sg S q s = S s q := by
  unfold sg
  rw [dif_pos s.isLt]

lemma eg_init (e : Fin (k + 1) → ℝ) {s : ℕ} (hs : s < k) : eg (Fin.init e) s = eg e s := by
  unfold eg
  rw [dif_pos hs, dif_pos (hs.trans (Nat.lt_succ_self k))]
  rfl

lemma eg_last (e : Fin (k + 1) → ℝ) : eg e k = e (Fin.last k) := by
  unfold eg
  rw [dif_pos (Nat.lt_succ_self k)]
  rfl

lemma eg_of_lt (e : Fin k → ℝ) (s : Fin k) : eg e s = e s := by
  unfold eg
  rw [dif_pos s.isLt]

lemma eg_lip (j : ℕ) (u v : Fin k → ℝ) : |eg u j - eg v j| ≤ 1 * ‖u - v‖ := by
  unfold eg
  split_ifs with h
  · rw [one_mul, ← Pi.sub_apply, ← Real.norm_eq_abs]
    exact norm_le_pi_norm (u - v) ⟨j, h⟩
  · simp

lemma continuous_eg (j : ℕ) : Continuous fun u : Fin k → ℝ => eg u j :=
  (LipschitzWith.of_dist_le_mul (K := 1) fun u v => by
    rw [Real.dist_eq, dist_eq_norm, NNReal.coe_one]
    exact eg_lip j u v).continuous

/-- Flipping one coordinate r of the row leaves every other coordinate. -/
lemma eg_flipA_ne (r : Fin k) (ξ : Fin k → ℝ) {s : ℕ} (hs : s ≠ r) : eg (flipA {r} ξ) s = eg ξ s := by
  unfold eg
  split_ifs with h
  · simp only [flipA, Finset.mem_singleton, Fin.ext_iff, hs, ↓reduceIte]
  · rfl

end TensorEngine.Programs
