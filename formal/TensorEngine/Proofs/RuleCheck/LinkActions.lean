/- The update structure's action on the layer's input (the `hUA` hypothesis of `deltaHyp_linear_of_actions` /
   `LinLayer.Claims`), derived from the update structures' claims where one states it:
   * an update independent of the input with iid mean-zero rows (claims.INDEPENDENT_UPDATE_ACTION, here through the
     same row identity as LINEAR_INIT_FORWARD): E ms(k D x) = k² s² n E ms(x), the gain n (fan_in) with the entry
     scale s²;
   * a flat-spectrum update ΔW = s Q, Q with orthonormal rows (Muon's orthogonalised step,
     claims.FLAT_UPDATE_ACTION): ms(k ΔW x) ≤ k² s² (n/m) ms(x) for every input, i.e. the gain n²/m (fan_in² over
     the rank m) with the entry scale s²/n (Σ Q² = m), the model's flat reading.
   The sign-like (Adam) action has no claim of this form (claims.SIGN_UPDATE_COHERENCE is about a Gaussian model of
   the step), so for Adam it stays a hypothesis. -/
import Mathlib.MeasureTheory.Integral.Bochner.Basic
import Mathlib.Probability.Independence.Basic
import Mathlib.Probability.Moments.Basic
import Mathlib.Algebra.BigOperators.Ring.Finset
import TensorEngine.Proofs.RuleCheck.Link4Claims
import TensorEngine.Proofs.RuleCheck.Link7
import TensorEngine.Proofs.Updates

set_option linter.unusedSimpArgs false
set_option linter.deprecated false

open MeasureTheory ProbabilityTheory

namespace TensorEngine.Rules

open Exp

variable {A : Finset String} {r : String → ℝ}

variable {Ω : ℝ → Type} [∀ N, MeasureSpace (Ω N)] [∀ N, IsProbabilityMeasure (volume : Measure (Ω N))]

/-- **The independent update's action**, from claims.INDEPENDENT_UPDATE_ACTION's hypotheses (each row of D with
    independent mean-zero entries of second moment s², in L², the row independent of the input x, entries of x in L²):
    E ms(k D x) = k² s² n E ms x. -/
theorem updateAction_independent (m nn : ℝ → ℕ) (kf s : ℝ → ℝ) (D : ∀ N, Fin (m N) → Fin (nn N) → Ω N → ℝ)
    (X : ∀ N, Ω N → Fin (nn N) → ℝ) (N : ℝ) (hm : (0 : ℝ) < m N) (hn : (0 : ℝ) < nn N)
    (hD2 : ∀ i j, MemLp (D N i j) 2) (hX2 : ∀ j, MemLp (fun ω => X N ω j) 2) (hiid : ∀ i, iIndepFun (D N i))
    (hD0 : ∀ i j, ∫ ω, D N i j ω = 0) (hDs : ∀ i j, ∫ ω, (D N i j ω) ^ 2 = s N ^ 2)
    (hind : ∀ i, IndepFun (fun ω j => D N i j ω) (fun ω j => X N ω j)) :
    EQ Ω m (linRV m nn kf (fun N ω i j => D N i j ω) X) N = kf N ^ 2 * s N ^ 2 * ((nn N : ℝ) * EQ Ω nn X N) := by
  have horth : ∀ i j j', j ≠ j' → ∫ ω, D N i j ω * D N i j' ω = 0 := fun i j j' hjj' => by
    rw [((hiid i).indepFun hjj').integral_fun_mul_eq_mul_integral (hD2 i j).aestronglyMeasurable
      (hD2 i j').aestronglyMeasurable, hD0, zero_mul]
  exact EQ_linear_init m nn kf s D X N hm hn hD2 hX2 horth hDs hind

/-- **The flat-spectrum update's action**, from claims.FLAT_UPDATE_ACTION: ΔW = s Q with Q having orthonormal rows at
    every draw (m ≤ n, Muon's orthogonalised step): E ms(k ΔW x) ≤ k² s² (n/m) E ms(x) = (n²/m) k² (s²/n) E ms(x). -/
theorem updateAction_flat (m nn : ℝ → ℕ) (kf s : ℝ → ℝ) (Q : ∀ N, Ω N → Fin (m N) → Fin (nn N) → ℝ)
    (X : ∀ N, Ω N → Fin (nn N) → ℝ) (hX : MsInt Ω nn X) (N : ℝ) (hm : (0 : ℝ) < m N) (hn : (0 : ℝ) < nn N)
    (hQ : ∀ ω (i i' : Fin (m N)), ∑ j, Q N ω i j * Q N ω i' j = if i = i' then 1 else 0) :
    EQ Ω m (linRV m nn kf (fun N ω i j => s N * Q N ω i j) X) N
      ≤ 1 * ((nn N : ℝ) ^ 2 / m N * (kf N ^ 2 * (s N ^ 2 / nn N) * EQ Ω nn X N)) := by
  have hpt : ∀ ω, Ops.meanSquare (m N) (linRV m nn kf (fun N ω i j => s N * Q N ω i j) X N ω)
      ≤ kf N ^ 2 * s N ^ 2 * (nn N / m N) * Ops.meanSquare (nn N) (X N ω) := by
    intro ω
    have hflat := ((flat_update_action_identity_holds (m N) (nn N) (kf N * s N) (Q N ω) (X N ω)).1 (hQ ω)).1
    have he : linRV m nn kf (fun N ω i j => s N * Q N ω i j) X N ω = Ops.linear (kf N * s N) (Q N ω) (X N ω) := by
      funext i
      simp only [linRV, Ops.linear_apply, Finset.sum_mul, Finset.mul_sum]
      exact Finset.sum_congr rfl fun j _ => by ring
    rw [he, Ops.meanSquare_eq, Ops.meanSquare_eq, hflat]
    have hsub : 0 ≤ ∑ j, (X N ω j - ∑ i, Q N ω i j * ∑ j', Q N ω i j' * X N ω j') ^ 2 :=
      Finset.sum_nonneg fun _ _ => sq_nonneg _
    have hS : 0 ≤ ∑ j, X N ω j ^ 2 := Finset.sum_nonneg fun _ _ => sq_nonneg _
    rw [div_le_iff₀ hm]
    have : (kf N * s N) ^ 2 * (∑ j, X N ω j ^ 2 - ∑ j, (X N ω j - ∑ i, Q N ω i j * ∑ j', Q N ω i j' * X N ω j') ^ 2)
        ≤ (kf N * s N) ^ 2 * ∑ j, X N ω j ^ 2 := mul_le_mul_of_nonneg_left (by linarith) (sq_nonneg _)
    calc _ ≤ (kf N * s N) ^ 2 * ∑ j, X N ω j ^ 2 := this
      _ = kf N ^ 2 * s N ^ 2 * (nn N / m N) * ((∑ j, X N ω j ^ 2) / nn N) * m N := by field_simp
  have := EQ_le_one (linRV m nn kf (fun N ω i j => s N * Q N ω i j) X) X hX (kf N ^ 2 * s N ^ 2 * (nn N / m N)) N hpt
  calc _ ≤ kf N ^ 2 * s N ^ 2 * (nn N / m N) * EQ Ω nn X N := this
    _ = _ := by field_simp

end TensorEngine.Rules
