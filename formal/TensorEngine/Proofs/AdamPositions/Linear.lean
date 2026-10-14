/- The epsilon-dominant linearisation of Adam's first step in the positions model. -/
import Mathlib.MeasureTheory.Integral.Bochner.Basic
import Mathlib.Probability.Independence.Basic
import Mathlib.Probability.Moments.Basic
import Mathlib.Algebra.BigOperators.Ring.Finset
import TensorEngine.Proofs.AdamPositions.Model
import TensorEngine.Proofs.StepConstants.Wishart

open MeasureTheory ProbabilityTheory

namespace TensorEngine
namespace AdamPositions

variable {Ω : Type*} [MeasureSpace Ω] [IsProbabilityMeasure (volume : Measure Ω)]
variable {R K n : ℕ}

private instance : ENNReal.HolderTriple 4 4 2 := ⟨by
  rw [show (4 : ENNReal) = 2 * 2 by norm_num, ENNReal.mul_inv (by simp) (by simp), ← two_mul,
    ← mul_assoc, ENNReal.mul_inv_cancel (by simp) (by simp), one_mul]⟩

/-- The unbounded linear step used when epsilon dominates Adam's first denominator. -/
noncomputable def linearFirst (ε x : ℝ) : ℝ := x / ε

lemma measurable_linearFirst (ε : ℝ) : Measurable (linearFirst ε) := by
  unfold linearFirst
  fun_prop

/-- Isserlis' fourth-moment identity for two linear forms in standard Gaussian noise. -/
theorem StdNoise.integral_sq_lin_mul_lin {Z : Fin R → Ω → ℝ} (hZ : StdNoise Z)
    (a b : Fin R → ℝ) :
    ∫ ω, (lin b Z ω * lin a Z ω) ^ 2
      = (∑ l, b l * b l) * (∑ l, a l * a l) + 2 * (∑ l, a l * b l) ^ 2 := by
  let M : Fin R → Fin R → ℝ := fun i j => (b i * a j + a i * b j) / 2
  have hM : ∀ i j, M i j = M j i := by intro i j; simp [M]; ring
  have hquad : ∀ ω, ∑ i, ∑ j, Z i ω * M i j * Z j ω = lin b Z ω * lin a Z ω := by
    intro ω
    have hswap : ∑ i, ∑ j, a i * b j * Z i ω * Z j ω =
        ∑ i, ∑ j, b i * a j * Z i ω * Z j ω := by
      rw [Finset.sum_comm]
      apply Finset.sum_congr rfl
      intro i _
      apply Finset.sum_congr rfl
      intro j _
      ring
    calc
      ∑ i, ∑ j, Z i ω * M i j * Z j ω =
          ((∑ i, ∑ j, b i * a j * Z i ω * Z j ω) +
            ∑ i, ∑ j, a i * b j * Z i ω * Z j ω) / 2 := by
              simp_rw [M, show ∀ i j, Z i ω * ((b i * a j + a i * b j) / 2) * Z j ω =
                (b i * a j * Z i ω * Z j ω + a i * b j * Z i ω * Z j ω) / 2 by
                  intro i j; ring]
              calc
                _ = ∑ i, ((∑ j, b i * a j * Z i ω * Z j ω) +
                    ∑ j, a i * b j * Z i ω * Z j ω) / 2 := by
                      apply Finset.sum_congr rfl
                      intro i _
                      rw [← Finset.sum_div, Finset.sum_add_distrib]
                _ = _ := by
                  rw [← Finset.sum_div, Finset.sum_add_distrib]
      _ = ∑ i, ∑ j, b i * a j * Z i ω * Z j ω := by rw [hswap]; ring
      _ = lin b Z ω * lin a Z ω := by
        rw [lin, lin, Finset.sum_mul_sum]
        apply Finset.sum_congr rfl
        intro i _
        apply Finset.sum_congr rfl
        intro j _
        ring
  have hdiag : ∑ i, M i i = ∑ i, a i * b i := by
    apply Finset.sum_congr rfl
    intro i _
    simp [M]
    ring
  have hsq : ∑ i, ∑ j, M i j ^ 2 =
      ((∑ l, b l * b l) * (∑ l, a l * a l) + (∑ l, a l * b l) ^ 2) / 2 := by
    simp_rw [M, show ∀ i j, ((b i * a j + a i * b j) / 2) ^ 2 =
      (b i ^ 2 * a j ^ 2 + 2 * (a i * b i) * (a j * b j) + a i ^ 2 * b j ^ 2) / 4 by
        intro i j; ring]
    ring_nf
    rw [show (∑ i, ∑ j, (b i * a j * a i * b j * (1 / 2) + b i ^ 2 * a j ^ 2 * (1 / 4) +
        a i ^ 2 * b j ^ 2 * (1 / 4))) =
        (∑ i, ∑ j, b i * a j * a i * b j * (1 / 2)) +
        (∑ i, ∑ j, b i ^ 2 * a j ^ 2 * (1 / 4)) +
        (∑ i, ∑ j, a i ^ 2 * b j ^ 2 * (1 / 4)) by
      calc
        _ = ∑ i, ((∑ j, b i * a j * a i * b j * (1 / 2)) +
            (∑ j, b i ^ 2 * a j ^ 2 * (1 / 4)) +
            ∑ j, a i ^ 2 * b j ^ 2 * (1 / 4)) := by
              apply Finset.sum_congr rfl
              intro i _
              rw [Finset.sum_add_distrib, Finset.sum_add_distrib]
        _ = _ := by rw [Finset.sum_add_distrib, Finset.sum_add_distrib]]
    rw [Finset.sum_mul_sum, sq, Finset.sum_mul_sum]
    rw [show (∑ i, ∑ j, a i ^ 2 * b j ^ 2 * (1 / 4)) =
        ∑ i, ∑ j, b i ^ 2 * a j ^ 2 * (1 / 4) by
      rw [Finset.sum_comm]
      apply Finset.sum_congr rfl
      intro i _
      apply Finset.sum_congr rfl
      intro j _
      ring]
    rw [show (∑ i, ∑ j, b i * a j * a i * b j * (1 / 2)) =
        ∑ i, ∑ j, a i * b i * (a j * b j) * (1 / 2) by
      apply Finset.sum_congr rfl
      intro i _
      apply Finset.sum_congr rfl
      intro j _
      ring]
    have hp (f : Fin R → Fin R → ℝ) (c : ℝ) :
        (∑ i, ∑ j, f i j * c) = (∑ i, ∑ j, f i j) * c := by
      calc
        _ = ∑ i, (∑ j, f i j) * c := by
          apply Finset.sum_congr rfl
          intro i _
          rw [Finset.sum_mul]
        _ = _ := by rw [Finset.sum_mul]
    rw [hp, hp]
    ring
  calc
    ∫ ω, (lin b Z ω * lin a Z ω) ^ 2 =
        ∫ ω, (∑ i, ∑ j, Z i ω * M i j * Z j ω) ^ 2 := by
          congr 1
          funext ω
          rw [hquad]
    _ = (∑ i, M i i) ^ 2 + 2 * ∑ i, ∑ j, M i j ^ 2 := StepConstants.quad_second hZ M hM
    _ = (∑ l, b l * b l) * (∑ l, a l * a l) + 2 * (∑ l, a l * b l) ^ 2 := by
      rw [hdiag, hsq]
      ring

lemma StdNoise.memLp_lin_mul_lin {Z : Fin R → Ω → ℝ} (hZ : StdNoise Z)
    (a b : Fin R → ℝ) : MemLp (fun ω => lin b Z ω * lin a Z ω) 2 := by
  have h4a : MemLp (lin a Z) 4 := (hZ.gaussianLin a).memLp (by norm_num)
  have h4b : MemLp (lin b Z) 4 := (hZ.gaussianLin b).memLp (by norm_num)
  change MemLp (lin b Z * lin a Z) 2
  exact h4b.mul (p := (4 : ENNReal)) (q := (4 : ENNReal)) (r := (2 : ENNReal)) h4a

lemma indep_linear_terms (A : Fin K → Fin R → ℝ) (g : Fin K → ℝ) (q : Fin K)
    (Z : Fin n → Fin R → Ω → ℝ) (hind : iIndepFun (fun j ω l => Z j l ω)) (ε : ℝ) :
    iIndepFun (fun j ω => lin (A q) (Z j) ω * linearFirst ε (lin (gradVec A g) (Z j) ω)) := by
  exact hind.comp
    (fun _ (v : Fin R → ℝ) => (∑ l, A q l * v l) * linearFirst ε (∑ l, gradVec A g l * v l))
    (fun _ => Measurable.mul (by fun_prop) (measurable_linearFirst ε |>.comp (by fun_prop)))

/-- Exact finite-width and mean-square laws for the epsilon-dominant linear step `G / ε`. -/
theorem linear_positions (A : Fin K → Fin R → ℝ) (g : Fin K → ℝ) (q : Fin K)
    (Z : Fin n → Fin R → Ω → ℝ) (hZ : ∀ j, StdNoise (Z j))
    (hind : iIndepFun (fun j ω l => Z j l ω)) {ε : ℝ} (hε : ε ≠ 0) :
    (∀ j, ∫ ω, lin (A q) (Z j) ω * linearFirst ε
        (∑ k, g k * lin (A k) (Z j) ω) = posGamma A g q / ε) ∧
    (∀ j, ∫ ω, (lin (A q) (Z j) ω * linearFirst ε
        (∑ k, g k * lin (A k) (Z j) ω)) ^ 2
      = (gram A q q * posVar A g + 2 * posGamma A g q ^ 2) / ε ^ 2) ∧
    (∫ ω, (∑ j, lin (A q) (Z j) ω * linearFirst ε
        (∑ k, g k * lin (A k) (Z j) ω)) ^ 2
      = (n * gram A q q * posVar A g + n * (n + 1) * posGamma A g q ^ 2) / ε ^ 2) ∧
    (0 < n → ∫ ω, ((∑ j, lin (A q) (Z j) ω * linearFirst ε
        (∑ k, g k * lin (A k) (Z j) ω)) / n - posGamma A g q / ε) ^ 2
      = (gram A q q * posVar A g + posGamma A g q ^ 2) / (n * ε ^ 2)) := by
  simp_rw [sum_lin_comb]
  have hmean : ∀ j, ∫ ω, lin (A q) (Z j) ω * linearFirst ε (lin (gradVec A g) (Z j) ω)
      = posGamma A g q / ε := by
    intro j
    unfold linearFirst
    rw [show (fun ω => lin (A q) (Z j) ω * (lin (gradVec A g) (Z j) ω / ε)) =
        fun ω => (lin (A q) (Z j) ω * lin (gradVec A g) (Z j) ω) / ε by funext ω; ring,
      integral_div]
    have hcov := (hZ j).cov_lin (A q) (gradVec A g)
    simp [covariance, (hZ j).integral_lin] at hcov
    rw [hcov]
    rw [show ∑ l, A q l * gradVec A g l = posGamma A g q by
      rw [show ∑ l, A q l * gradVec A g l = ∑ l, gradVec A g l * A q l by
        apply Finset.sum_congr rfl; intro l _; ring, dot_gradVec_row]]
  have hsecond : ∀ j, ∫ ω, (lin (A q) (Z j) ω * linearFirst ε (lin (gradVec A g) (Z j) ω)) ^ 2
      = (gram A q q * posVar A g + 2 * posGamma A g q ^ 2) / ε ^ 2 := by
    intro j
    unfold linearFirst
    simp_rw [← mul_div_assoc, div_pow]
    rw [integral_div, (hZ j).integral_sq_lin_mul_lin, dot_gradVec_self, dot_gradVec_row]
    rfl
  have hlp : ∀ j, MemLp (fun ω => lin (A q) (Z j) ω * linearFirst ε (lin (gradVec A g) (Z j) ω)) 2 := by
    intro j
    unfold linearFirst
    have h := ((hZ j).memLp_lin_mul_lin (gradVec A g) (A q)).const_mul (1 / ε)
    convert h using 1
    ext ω
    simp [div_eq_mul_inv]
    ring
  refine ⟨hmean, hsecond, ?_, ?_⟩
  · rw [sum_sq_indep _ (posGamma A g q / ε) hlp (indep_linear_terms A g q Z hind ε) hmean]
    simp_rw [hsecond]
    simp
    field_simp
    ring
  · intro hn
    rw [avg_sq_indep hn _ (posGamma A g q / ε) hlp (indep_linear_terms A g q Z hind ε) hmean]
    simp_rw [hsecond]
    simp
    field_simp
    ring

end AdamPositions
end TensorEngine
