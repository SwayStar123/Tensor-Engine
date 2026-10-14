/- Stage 1 summary lemmas: the stream's limit recursion with the engine's multiplier c = c0 L^-α. -/
import Mathlib.Probability.Moments.Basic
import TensorEngine.Proofs.ResidualLimit.Relu

open MeasureTheory ProbabilityTheory Filter Topology

noncomputable section

namespace TensorEngine.Programs.ResNet

open TensorEngine.Limits

section Depth

variable (act : ℝ → ℝ) (s0 σw c0 α C' C : ℝ)

lemma resQ_eq_qrec (c : ℝ) : resQ act s0 σw c = qrec (s0 ^ 2) (c ^ 2 * σw ^ 2) (Fsq act) := rfl

/-- The sandwich for the program's recursion, c = c0 L^-α. -/
theorem resQ_sandwich (hlow : ∀ q, 0 ≤ q → C' * q ≤ Fsq act q) (hup : ∀ q, 0 ≤ q → Fsq act q ≤ C * q)
    (hC' : 0 ≤ C') {L : ℕ} (hL : 1 ≤ L) {l : ℕ} (hl : l ≤ L) :
    s0 ^ 2 * (1 + C' * (c0 ^ 2 * σw ^ 2) * ((l : ℝ) / L) * (L : ℝ) ^ (1 - 2 * α))
      ≤ resQ act s0 σw (c0 * (L : ℝ) ^ (-α)) l ∧
    resQ act s0 σw (c0 * (L : ℝ) ^ (-α)) l
      ≤ s0 ^ 2 * Real.exp (C * (c0 ^ 2 * σw ^ 2) * ((l : ℝ) / L) * (L : ℝ) ^ (1 - 2 * α)) := by
  have h := qrec_sandwich (q0 := s0 ^ 2) (σ2 := c0 ^ 2 * σw ^ 2) (C' := C') (C := C) (α := α) (F := Fsq act)
    (sq_nonneg s0) (by positivity) hC' (fun q _ => Fsq_nonneg act q) hlow hup hL hl
  have hc : ∀ q : ℝ, (c0 * (L : ℝ) ^ (-α)) ^ 2 * σw ^ 2 = ((L : ℝ) ^ (-α)) ^ 2 * (c0 ^ 2 * σw ^ 2) :=
    fun _ => by ring
  rw [resQ_eq_qrec, hc 0]
  exact h

/-- α ≥ ½: the stream's mean square after l ≤ L blocks is at most s0² exp(C c0² σw²), uniformly in L. -/
theorem resQ_bounded (hα : 1 / 2 ≤ α) (hlow : ∀ q, 0 ≤ q → C' * q ≤ Fsq act q)
    (hup : ∀ q, 0 ≤ q → Fsq act q ≤ C * q) (hC' : 0 ≤ C') {L : ℕ} (hL : 1 ≤ L) {l : ℕ} (hl : l ≤ L) :
    resQ act s0 σw (c0 * (L : ℝ) ^ (-α)) l ≤ s0 ^ 2 * Real.exp (C * (c0 ^ 2 * σw ^ 2)) := by
  refine (resQ_sandwich act s0 σw c0 α C' C hlow hup hC' hL hl).2.trans ?_
  refine mul_le_mul_of_nonneg_left (Real.exp_le_exp.2 ?_) (sq_nonneg s0)
  have hC : 0 ≤ C := by
    have h1 := hup 1 zero_le_one; have h2 := hlow 1 zero_le_one
    have h3 := Fsq_nonneg act 1; nlinarith
  have hLpos : (0 : ℝ) < L := by exact_mod_cast hL
  have h1 : (L : ℝ) ^ (1 - 2 * α) ≤ 1 :=
    Real.rpow_le_one_of_one_le_of_nonpos (by exact_mod_cast hL) (by linarith)
  have h2 : (l : ℝ) / L ≤ 1 := by
    rw [div_le_one hLpos]; exact_mod_cast hl
  have h3 : 0 ≤ (l : ℝ) / L := by positivity
  have h4 : 0 ≤ C * (c0 ^ 2 * σw ^ 2) := by positivity
  calc C * (c0 ^ 2 * σw ^ 2) * ((l : ℝ) / L) * (L : ℝ) ^ (1 - 2 * α)
      ≤ C * (c0 ^ 2 * σw ^ 2) * 1 * 1 := by
        gcongr
    _ = _ := by ring

/-- α < ½: the stream's mean square after L blocks exceeds every bound for large L when F(q) ≥ C' q, C' > 0. -/
theorem resQ_diverges (hα : α < 1 / 2) (hs0 : s0 ≠ 0) (hcσ : c0 * σw ≠ 0) (hC' : 0 < C')
    (hlow : ∀ q, 0 ≤ q → C' * q ≤ Fsq act q) (B : ℝ) :
    ∃ L0 : ℕ, ∀ L : ℕ, L0 ≤ L → 1 ≤ L → B < resQ act s0 σw (c0 * (L : ℝ) ^ (-α)) L := by
  have hσ2 : 0 < c0 ^ 2 * σw ^ 2 := by
    have h : 0 < (c0 * σw) ^ 2 := by positivity
    nlinarith [h]
  obtain ⟨L0, hL0⟩ := qrec_diverges (q0 := s0 ^ 2) (σ2 := c0 ^ 2 * σw ^ 2) (C := C') (α := α) (F := Fsq act)
    (by positivity) hσ2 hC'
    (fun q _ => Fsq_nonneg act q) hlow hα B
  refine ⟨L0, fun L hL hL1 => ?_⟩
  have := hL0 L hL hL1
  rw [resQ_eq_qrec]
  have hc : (c0 * (L : ℝ) ^ (-α)) ^ 2 * σw ^ 2 = ((L : ℝ) ^ (-α)) ^ 2 * (c0 ^ 2 * σw ^ 2) := by ring
  rw [hc]
  exact this

end Depth

end TensorEngine.Programs.ResNet
