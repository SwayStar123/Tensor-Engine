/- Witnesses that the hypotheses are satisfiable.
   * `nonDegenerateG_example`: `NonDegenerateG` for a program outside the class FwdThenBwd (one matrix W used
     forward, then transposed, then forward again: g0 = W 1, g1 = Wᵀ 1, g2 = W x², x² = φ_2(g0, g1) any input).
   * `gia_fails_example`: a program of class FwdThenBwd satisfying `NonDegenerateT` whose limit has a nonzero Ż
     coefficient b*_2 = σ_2 (g0 = W0 1, g1 = W1 g0, g2 = W1ᵀ g1). -/
import Mathlib.Analysis.Real.Sqrt
import Mathlib.MeasureTheory.Integral.Bochner.Basic
import Mathlib.Probability.Moments.Basic
import TensorEngine.Proofs.Programs.General.Algebra
import TensorEngine.Proofs.Programs.Kernel
import TensorEngine.Proofs.Programs.Transpose.Defs

open MeasureTheory ProbabilityTheory Finset

noncomputable section

namespace TensorEngine.Programs

lemma gramG_const {M : ℕ} (mat : ℕ → Fin M) (tr : ℕ → Bool) (σ : ℕ → ℝ) (φ : (k : ℕ) → (Fin k → ℝ) → ℝ)
    {u : ℕ} (θ : ParG u) (hφ : ∀ v, φ u v = 1) : gramG mat tr σ φ u θ u u = σ u * σ u := by
  unfold gramG
  have h : ∀ v : Fin u → ℝ, inp σ φ u u v = σ u := by
    intro v
    simp only [inp, dif_pos le_rfl, hφ, mul_one]
  simp_rw [h]
  rw [integral_const]
  simp

/-- A program with one matrix used forward, transposed, forward again (not FwdThenBwd) satisfies
    `NonDegenerateG` at horizon 3 whenever the first two inputs are constant and σ_0, σ_1 ≠ 0 (any third input). -/
theorem nonDegenerateG_example (σ : ℕ → ℝ) (φ : (k : ℕ) → (Fin k → ℝ) → ℝ) (h0 : ∀ v, φ 0 v = 1)
    (h1 : ∀ v, φ 1 v = 1) (hσ0 : σ 0 ≠ 0) (hσ1 : σ 1 ≠ 0) :
    NonDegenerateG (fun _ => (0 : Fin 1)) (fun k => decide (k = 1)) σ φ 3 ∧
      ¬ FwdThenBwd (fun _ => (0 : Fin 1)) (fun k => decide (k = 1)) 3 := by
  refine ⟨fun u j huj hjK _ => ?_, fun h => ?_⟩
  · have hu : u = 0 ∨ u = 1 := by omega
    rcases hu with rfl | rfl
    · rw [cholRec_diag, gramG_const _ _ σ φ _ h0]
      simp only [univ_eq_empty, sum_empty, sub_zero]
      rw [Real.sqrt_mul_self_eq_abs]
      exact abs_ne_zero.2 hσ0
    · rw [cholRec_diag, gramG_const _ _ σ φ _ h1]
      have hc : cls (fun _ => (0 : Fin 1)) (fun k => decide (k = 1)) 0
          ≠ cls (fun _ => (0 : Fin 1)) (fun k => decide (k = 1)) 1 := by
        rw [Ne, cls_eq_iff]
        simp
      rw [Fin.sum_univ_one]
      simp only [Fin.val_zero, hc, if_false, sub_zero]
      rw [Real.sqrt_mul_self_eq_abs]
      exact abs_ne_zero.2 hσ1
  · have := (h 0 2 (by norm_num) (by norm_num) rfl).2
    simp at this

/-- The program of `gia_fails_example`: W0 at instruction 0, W1 at instructions 1 and 2. -/
abbrev matG : ℕ → Fin 2 := fun k => if k = 0 then 0 else 1

/-- Instruction 2 is the transposed use. -/
abbrev trG : ℕ → Bool := fun k => decide (k = 2)

lemma integral_sq_coord {k : ℕ} (c : ℝ) (i : Fin k) : ∫ ξ, (c * ξ i) ^ 2 ∂(stdPi k) = c ^ 2 := by
  have : (fun ξ : Fin k → ℝ => (c * ξ i) ^ 2) = fun ξ => c ^ 2 * (ξ i * ξ i) := by
    funext ξ
    ring
  rw [this, integral_const_mul, integral_coord_mul, if_pos rfl, mul_one]

/-- **GIA fails, with the hypotheses of `netsorT_master` satisfied** (a linear witness of class FwdThenBwd):
    g0 = W0 1, g1 = W1 g0, g2 = W1ᵀ g1 (backprop of the loss ½‖g1‖² through W1). The Ż coefficient of the
    transposed use is b*_2 = σ_2, so for σ_2 ≠ 0 the limit is not the gradient-independence prediction. -/
theorem gia_fails_example (σ : ℕ → ℝ) (φ : (k : ℕ) → (Fin k → ℝ) → ℝ) (h0 : ∀ v, φ 0 v = 1) (h1 : ∀ v, φ 1 v = v 0)
    (h2 : ∀ v, φ 2 v = v 1) (hσ0 : σ 0 ≠ 0) (hσ1 : σ 1 ≠ 0) :
    FwdThenBwd matG trG 3 ∧ NonDegenerateT matG trG σ φ 3 ∧ (thetaStar matG trG σ φ 3 (Fin.last 2)).2 = σ 2 := by
  have hz : ∀ ξ : Fin 2 → ℝ, phiT matG σ φ 2 (thetaStar matG trG σ φ 2) ξ
      = ![|σ 0| * ξ 0, |σ 1| * |σ 0| * ξ 1] := by
    intro ξ
    funext c
    fin_cases c
    · simp [phiT, thetaStar, partIn, inp, h0, Fin.snoc, trG, Real.sqrt_sq_eq_abs]
      left
      rfl
    · simp [phiT, thetaStar, partIn, inp, h0, h1, Fin.snoc, trG, matG, Real.sqrt_sq_eq_abs]
      left
      have : (fun ξ : Fin 1 → ℝ => (σ 1 * (|σ 0| * ξ 0)) ^ 2) = fun ξ => ((σ 1 * |σ 0|) * ξ 0) ^ 2 := by
        funext ξ
        ring
      rw [this, integral_sq_coord, Real.sqrt_sq_eq_abs, abs_mul, abs_abs]
  have hden : ∫ ξ, partIn matG σ φ 2 (phiT matG σ φ 2 (thetaStar matG trG σ φ 2) ξ) ^ 2 ∂(stdPi 2)
      = (σ 1 * |σ 0|) ^ 2 := by
    simp_rw [hz]
    simp [partIn, inp, h1, matG, Fin.sum_univ_two]
    have : (fun ξ : Fin 2 → ℝ => (σ 1 * (|σ 0| * ξ 0)) ^ 2) = fun ξ => ((σ 1 * |σ 0|) * ξ 0) ^ 2 := by
      funext ξ
      ring
    rw [this, integral_sq_coord]
  have hnum : ∫ ξ, partOut matG 2 (phiT matG σ φ 2 (thetaStar matG trG σ φ 2) ξ)
      * inp σ φ 2 2 (phiT matG σ φ 2 (thetaStar matG trG σ φ 2) ξ) ∂(stdPi 2) = σ 2 * (σ 1 * |σ 0|) ^ 2 := by
    simp_rw [hz]
    simp [partOut, inp, h2, matG, Fin.sum_univ_two]
    have : (fun ξ : Fin 2 → ℝ => |σ 1| * |σ 0| * ξ 1 * (σ 2 * (|σ 1| * |σ 0| * ξ 1)))
        = fun ξ => σ 2 * ((|σ 1| * |σ 0|) * ξ 1) ^ 2 := by
      funext ξ
      ring
    rw [this, integral_const_mul, integral_sq_coord, mul_pow, mul_pow, sq_abs, sq_abs]
  have hpos : (σ 1 * |σ 0|) ^ 2 ≠ 0 := pow_ne_zero 2 (mul_ne_zero hσ1 (abs_ne_zero.2 hσ0))
  refine ⟨?_, ?_, ?_⟩
  · intro s k hs hk hm
    interval_cases k <;> interval_cases s <;> simp_all [matG, trG]
  · intro k hk htr _
    interval_cases k
    · simp [trG] at htr
    · simp [trG] at htr
    · rw [hden]
      exact hpos
  · rw [thetaStar, Fin.snoc_last]
    simp only [trG, decide_true, if_true]
    rw [hnum, hden]
    field_simp

end TensorEngine.Programs
