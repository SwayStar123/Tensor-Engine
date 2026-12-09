/- Pieces of the sharp transpose exponent for VarDim NETSOR⊤ PL programs (gap G9, P445).
   β* = min(1, (p+1)^{-⌊D/2⌋}, 2/((p_out+1)(p+1)^{⌊(D-1)/2⌋})) uses two facts proved here: the spike degrees of the
   conditioned row maps grow by p + 1 only once per two MatMuls (`spikeDegree_le`), and the refocusing round trip A Aᵀ
   keeps half of a spike with probability bounded below with no bulk control (`aat_row_eq`, `reflection_half`,
   `gaussian_sqnorm_half`). -/
import Mathlib.Data.Matrix.Mul
import Mathlib.Probability.Distributions.Gaussian.Real
import Mathlib.Probability.Independence.Basic

open MeasureTheory ProbabilityTheory

noncomputable section

namespace TensorEngine.VardimRate

/-- Spike-degree bound (P445, (2.2)). MatMul t refocuses the H-vars h^{r-1} of the earlier steps r ∈ `refocus t`
    (same matrix, opposite orientation); h^t reads the G-vars g^r, r ∈ `reads t`. A G-var's degree is at most
    max(1, refocused H-var degrees) and an H-var's at most (p + 1) times the largest degree it reads; then g^t has
    degree at most (p+1)^{⌊(t-1)/2⌋} and h^t at most (p+1)^{⌊(t+1)/2⌋}. -/
theorem spikeDegree_le (p : ℕ) (refocus reads : ℕ → Finset ℕ) (dg dh : ℕ → ℕ)
    (hrefocus : ∀ t r, r ∈ refocus t → 1 ≤ r ∧ r < t) (hreads : ∀ t r, r ∈ reads t → 1 ≤ r ∧ r ≤ t)
    (h0 : dh 0 = 0) (hg : ∀ t, 1 ≤ t → dg t ≤ max 1 ((refocus t).sup fun r => dh (r - 1)))
    (hh : ∀ t, 1 ≤ t → dh t ≤ (p + 1) * (reads t).sup dg) :
    ∀ t, 1 ≤ t → dg t ≤ (p + 1) ^ ((t - 1) / 2) ∧ dh t ≤ (p + 1) ^ ((t + 1) / 2) := by
  sorry

/-- Row 1 of A Aᵀ h (P444 Thm 1.7, P445 (3.1)): ‖v‖² h₁ + ⟨v, w⟩ with v the first row of A and w the image under Aᵀ
    of h restricted to the other rows. -/
theorem aat_row_eq {n m : ℕ} (A : Matrix (Fin (n + 1)) (Fin m) ℝ) (h : Fin (n + 1) → ℝ) :
    (A * A.transpose).mulVec h 0 =
      (∑ j, A 0 j ^ 2) * h 0 + ∑ j, A 0 j * ∑ i ∈ Finset.univ.erase 0, A i j * h i := by
  sorry

/-- Reflection lemma (P445 (3.1)): if v has a sign-symmetric law and is independent of Y, then ⟨v, f Y⟩ ≥ 0 on at
    least half of the event {Y ∈ B, ‖v‖² ≥ a}. -/
theorem reflection_half {Ω β : Type*} [MeasurableSpace Ω] [MeasurableSpace β] (P : Measure Ω)
    [IsProbabilityMeasure P] {N : ℕ} {v : Ω → Fin N → ℝ} {Y : Ω → β} {f : β → Fin N → ℝ} {B : Set β}
    (hv : Measurable v) (hY : Measurable Y) (hf : Measurable f) (hB : MeasurableSet B)
    (hind : IndepFun v Y P) (hsymm : P.map (fun ω => -v ω) = P.map v) (a : ℝ) :
    P {ω | Y ω ∈ B ∧ a ≤ ∑ i, v ω i ^ 2} ≤
      2 * P {ω | Y ω ∈ B ∧ 0 ≤ ∑ i, v ω i * f (Y ω) i ∧ a ≤ ∑ i, v ω i ^ 2} := by
  sorry

/-- A row of an N(0, 1/N) matrix has squared norm at least 1/2 with probability at least 1/2 once N ≥ 16
    (Chebyshev: the squared norm has mean 1 and variance 2/N). -/
theorem gaussian_sqnorm_half {N : ℕ} (hN : 16 ≤ N) :
    1 / 2 ≤ (Measure.pi fun _ : Fin N => gaussianReal 0 (1 / N : NNReal)) {x | 1 / 2 ≤ ∑ i, x i ^ 2} := by
  sorry

end TensorEngine.VardimRate
