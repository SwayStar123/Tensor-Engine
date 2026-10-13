/- K = 2: the pair of round 3 (`Rates.kernel2`, `Rates.gauss2`, Cholesky form) without boundedness of φ. The 2 × 2
   matrix of a `Cov2` (`covMat`), its Cholesky factor (`cholMat`), the identity gaussK (covMat S) = gauss2 S
   (`gaussK_pair`), the kernel of the two inputs ![x, x'] is `covMat (Rates.kernel2 ..)` (`kernelK_pair`), and the
   smallest-eigenvalue lower bound det/(a + b) of a nondegenerate 2 × 2 covariance (`pairLam`). -/
import Mathlib.Analysis.Real.Sqrt
import Mathlib.MeasureTheory.Integral.Bochner.Basic
import Mathlib.Probability.Moments.Basic
import Mathlib.Algebra.BigOperators.Ring.Finset
import TensorEngine.Proofs.RatesPair.Final

open MeasureTheory ProbabilityTheory Matrix
open scoped MatrixOrder

noncomputable section

namespace TensorEngine.RatesPair

open Limits

lemma cholMat_mul (S : Rates.Cov2) (ha : 0 < S.a) (hd : 0 ≤ S.b - S.c ^ 2 / S.a) :
    cholMat S * (cholMat S).transpose = covMat S := by
  have hs : Real.sqrt S.a * Real.sqrt S.a = S.a := Real.mul_self_sqrt ha.le
  have hd2 : Real.sqrt (S.b - S.c ^ 2 / S.a) * Real.sqrt (S.b - S.c ^ 2 / S.a) = S.b - S.c ^ 2 / S.a :=
    Real.mul_self_sqrt hd
  have hsa : Real.sqrt S.a ≠ 0 := (Real.sqrt_pos.mpr ha).ne'
  ext i j
  fin_cases i <;> fin_cases j <;>
    simp [cholMat, covMat, Matrix.mul_apply, Fin.sum_univ_two]
  · exact hs
  · field_simp
  · field_simp
  · rw [div_mul_div_comm, hs, hd2]
    field_simp
    ring

lemma covMat_psd (S : Rates.Cov2) (ha : 0 < S.a) (hd : 0 ≤ S.b - S.c ^ 2 / S.a) : (covMat S).PosSemidef := by
  rw [← cholMat_mul S ha hd]
  have := Matrix.posSemidef_self_mul_conjTranspose (cholMat S)
  rwa [Matrix.conjTranspose_eq_transpose_of_trivial] at this

/-- **E g(U, U') for (U, U') ~ N(0, S) is `Rates.gauss2`:** the K = 2 case of `gaussK` (g continuous). -/
theorem gaussK_pair (S : Rates.Cov2) (ha : 0 < S.a) (hd : 0 ≤ S.b - S.c ^ 2 / S.a) {g : ℝ × ℝ → ℝ}
    (hg : Continuous g) : gaussK (covMat S) (fun y => g (y 0, y 1)) = Rates.gauss2 g S := by
  have hc : Continuous fun y : Fin 2 → ℝ => g (y 0, y 1) :=
    hg.comp ((continuous_apply 0).prodMk (continuous_apply 1))
  rw [gaussK_eq_factor (covMat_psd S ha hd) (cholMat S) (cholMat_mul S ha hd) hc]
  unfold Rates.gauss2
  refine integral_congr_ae (Filter.Eventually.of_forall fun z => ?_)
  simp [Matrix.mulVec, dotProduct, Fin.sum_univ_two, cholMat, Rates.chol]

/-- The smallest-eigenvalue bound: vᵀ [[a, c], [c, b]] v ≥ det/(a + b) |v|². -/
lemma pairLam_le (S : Rates.Cov2) (ha : 0 < S.a) (hd : 0 < S.b - S.c ^ 2 / S.a) (v : Fin 2 → ℝ) :
    pairLam S * ∑ a, v a ^ 2 ≤ quad (covMat S) v := by
  have hb : 0 < S.b := by
    have : 0 ≤ S.c ^ 2 / S.a := by positivity
    linarith
  have hab : 0 < S.a + S.b := by linarith
  set D := S.a * (S.b - S.c ^ 2 / S.a) with hD
  have hDpos : 0 < D := mul_pos ha hd
  have hDe : D = S.a * S.b - S.c ^ 2 := by
    rw [hD]
    field_simp
  set lam := pairLam S with hlam
  have hlam' : lam = D / (S.a + S.b) := rfl
  have hlam0 : 0 < lam := by rw [hlam']; positivity
  have hlamab : lam * (S.a + S.b) = D := by rw [hlam']; field_simp
  have hA : 0 < S.a - lam := by
    -- lam (a + b) = D = ab − c² ≤ ab < a (a + b)
    have h1 : lam * (S.a + S.b) < S.a * (S.a + S.b) := by
      rw [hlamab, hDe]
      nlinarith [sq_nonneg S.c, mul_pos ha hb, mul_pos ha ha]
    have := lt_of_mul_lt_mul_right h1 hab.le
    linarith
  have hdet : (S.a - lam) * (S.b - lam) - S.c ^ 2 = lam ^ 2 := by
    have : (S.a - lam) * (S.b - lam) - S.c ^ 2 = S.a * S.b - S.c ^ 2 - lam * (S.a + S.b) + lam ^ 2 := by ring
    rw [this, hlamab, hDe]
    ring
  have hq : quad (covMat S) v = S.a * v 0 ^ 2 + 2 * S.c * v 0 * v 1 + S.b * v 1 ^ 2 := by
    simp [quad, covMat, Fin.sum_univ_two]
    ring
  rw [hq, Fin.sum_univ_two]
  have key : (S.a - lam) * ((S.a - lam) * v 0 ^ 2 + 2 * S.c * v 0 * v 1 + (S.b - lam) * v 1 ^ 2)
      = ((S.a - lam) * v 0 + S.c * v 1) ^ 2 + lam ^ 2 * v 1 ^ 2 := by
    nlinarith [hdet]
  have hnn : 0 ≤ (S.a - lam) * ((S.a - lam) * v 0 ^ 2 + 2 * S.c * v 0 * v 1 + (S.b - lam) * v 1 ^ 2) := by
    rw [key]
    positivity
  have h2 : 0 ≤ (S.a - lam) * v 0 ^ 2 + 2 * S.c * v 0 * v 1 + (S.b - lam) * v 1 ^ 2 :=
    nonneg_of_mul_nonneg_right hnn hA
  nlinarith

lemma meanProd_comm (d : ℕ) (u v : Fin d → ℝ) : Rates.meanProd d u v = Rates.meanProd d v u := by
  unfold Rates.meanProd
  congr 1
  exact Finset.sum_congr rfl fun j _ => mul_comm _ _

/-- **The kernel of two inputs is the pair kernel:** `kernelK σ φ ![x, x'] k = covMat (Rates.kernel2 σ φ x x' k)`
    as long as the earlier pair kernels are nondegenerate (a > 0, b − c²/a > 0). -/
theorem kernelK_pair (σ : ℝ) {φ : ℝ → ℝ} {L : ℝ} (hφ : ∀ y y', |φ y - φ y'| ≤ L * |y - y'|) {d0 : ℕ}
    (x x' : Fin d0 → ℝ) :
    ∀ l, (∀ k < l, 0 < (Rates.kernel2 σ φ x x' k).a
        ∧ 0 < (Rates.kernel2 σ φ x x' k).b - (Rates.kernel2 σ φ x x' k).c ^ 2 / (Rates.kernel2 σ φ x x' k).a) →
      kernelK σ φ ![x, x'] l = covMat (Rates.kernel2 σ φ x x' l)
  | 0, _ => by
      ext i j
      fin_cases i <;> fin_cases j
      · show σ ^ 2 * Rates.meanProd d0 x x = σ ^ 2 * Ops.meanSquare d0 x
        rw [meanProd_self]
      · show σ ^ 2 * Rates.meanProd d0 x x' = σ ^ 2 * Rates.meanProd d0 x x'
        rfl
      · show σ ^ 2 * Rates.meanProd d0 x' x = σ ^ 2 * Rates.meanProd d0 x x'
        rw [meanProd_comm]
      · show σ ^ 2 * Rates.meanProd d0 x' x' = σ ^ 2 * Ops.meanSquare d0 x'
        rw [meanProd_self]
  | l + 1, hS => by
      have ih := kernelK_pair σ hφ x x' l fun k hk => hS k (Nat.lt_succ_of_lt hk)
      obtain ⟨ha, hd⟩ := hS l (Nat.lt_succ_self l)
      have hc := Rates.lip_continuous hφ
      set S := Rates.kernel2 σ φ x x' l with hSdef
      have e : ∀ i j : Fin 2, kernelK σ φ ![x, x'] (l + 1) i j
          = σ ^ 2 * gaussK (covMat S) (fun y => φ (y i) * φ (y j)) := by
        intro i j
        show σ ^ 2 * gaussK (kernelK σ φ ![x, x'] l) (fun y => φ (y i) * φ (y j)) = _
        rw [ih]
      have hg : ∀ g : ℝ × ℝ → ℝ, Continuous g → ∀ f : (Fin 2 → ℝ) → ℝ,
          (∀ y, f y = g (y 0, y 1)) → gaussK (covMat S) f = Rates.gauss2 g S := by
        intro g hgc f hf
        rw [show f = fun y => g (y 0, y 1) from funext hf]
        exact gaussK_pair S ha hd.le hgc
      ext i j
      rw [e]
      fin_cases i <;> fin_cases j
      · show σ ^ 2 * gaussK (covMat S) (fun y => φ (y 0) * φ (y 0)) = σ ^ 2 * Rates.gauss2 (fun y => φ y.1 ^ 2) S
        rw [hg (fun y => φ y.1 ^ 2) (by fun_prop) _ (fun y => by simp [sq])]
      · show σ ^ 2 * gaussK (covMat S) (fun y => φ (y 0) * φ (y 1))
          = σ ^ 2 * Rates.gauss2 (fun y => φ y.1 * φ y.2) S
        rw [hg (fun y => φ y.1 * φ y.2) (by fun_prop) _ (fun y => rfl)]
      · show σ ^ 2 * gaussK (covMat S) (fun y => φ (y 1) * φ (y 0))
          = σ ^ 2 * Rates.gauss2 (fun y => φ y.1 * φ y.2) S
        rw [hg (fun y => φ y.1 * φ y.2) (by fun_prop) _ (fun y => by simp [mul_comm])]
      · show σ ^ 2 * gaussK (covMat S) (fun y => φ (y 1) * φ (y 1)) = σ ^ 2 * Rates.gauss2 (fun y => φ y.2 ^ 2) S
        rw [hg (fun y => φ y.2 ^ 2) (by fun_prop) _ (fun y => by simp [sq])]

/-! ### The pair rates (K = 2) without boundedness -/

section pairrates

variable {σ : ℝ} {φ : ℝ → ℝ} {L : ℝ} {d0 : ℕ}

/-- Nondegeneracy of the pair kernel (a > 0, b − c²/a > 0) gives `KPD` with the lower bound `pairLam`. -/
lemma kpd_pair (x x' : Fin d0 → ℝ) (k : ℕ) (hk : 0 < (Rates.kernel2 σ φ x x' k).a
      ∧ 0 < (Rates.kernel2 σ φ x x' k).b - (Rates.kernel2 σ φ x x' k).c ^ 2 / (Rates.kernel2 σ φ x x' k).a)
    (hker : kernelK σ φ ![x, x'] k = covMat (Rates.kernel2 σ φ x x' k)) :
    KPD σ φ ![x, x'] (fun k => pairLam (Rates.kernel2 σ φ x x' k)) k := by
  obtain ⟨ha, hd⟩ := hk
  refine ⟨?_, fun v => ?_⟩
  · have hb : 0 < (Rates.kernel2 σ φ x x' k).b := by
      have : 0 ≤ (Rates.kernel2 σ φ x x' k).c ^ 2 / (Rates.kernel2 σ φ x x' k).a := by positivity
      linarith
    show 0 < pairLam (Rates.kernel2 σ φ x x' k)
    unfold pairLam
    positivity
  · show pairLam (Rates.kernel2 σ φ x x' k) * ∑ a, v a ^ 2 ≤ quad (kernelK σ φ ![x, x'] k) v
    rw [hker]
    exact pairLam_le _ ha hd v

theorem pair_cross_mse (hφ : ∀ y y', |φ y - φ y'| ≤ L * |y - y'|) (x x' : Fin d0 → ℝ) {n : ℕ} (hn : 0 < n)
    (l : ℕ) (hS : ∀ k < l, 0 < (Rates.kernel2 σ φ x x' k).a
      ∧ 0 < (Rates.kernel2 σ φ x x' k).b - (Rates.kernel2 σ φ x x' k).c ^ 2 / (Rates.kernel2 σ φ x x' k).a) :
    ∫⁻ z, ENNReal.ofReal ((Rates.meanProd n (pre d0 n σ φ x l z) (pre d0 n σ φ x' l z)
        - (Rates.kernel2 σ φ x x' l).c) ^ 2) ∂(law d0 n (l + 1))
      ≤ ENNReal.ofReal (crossConst σ φ L ![x, x'] (fun k => pairLam (Rates.kernel2 σ φ x x' k)) n l 0 1 / n) := by
  have hker := kernelK_pair σ hφ x x' l hS
  have h := cross_mse d0 (K := 2) two_pos ![x, x'] σ hφ (fun k => pairLam (Rates.kernel2 σ φ x x' k)) hn l
    (fun k hk => kpd_pair x x' k (hS k hk) (kernelK_pair σ hφ x x' k fun j hj => hS j (hj.trans hk))) 0 1
  rw [hker] at h
  exact h

theorem pair_cross_l1 (hφ : ∀ y y', |φ y - φ y'| ≤ L * |y - y'|) (x x' : Fin d0 → ℝ) {n : ℕ} (hn : 0 < n)
    (l : ℕ) (hS : ∀ k < l, 0 < (Rates.kernel2 σ φ x x' k).a
      ∧ 0 < (Rates.kernel2 σ φ x x' k).b - (Rates.kernel2 σ φ x x' k).c ^ 2 / (Rates.kernel2 σ φ x x' k).a) :
    ∫⁻ z, ENNReal.ofReal |Rates.meanProd n (pre d0 n σ φ x l z) (pre d0 n σ φ x' l z)
        - (Rates.kernel2 σ φ x x' l).c| ∂(law d0 n (l + 1))
      ≤ ENNReal.ofReal (Real.sqrt
        (crossConst σ φ L ![x, x'] (fun k => pairLam (Rates.kernel2 σ φ x x' k)) n l 0 1 / n)) := by
  have hker := kernelK_pair σ hφ x x' l hS
  have h := cross_l1 d0 (K := 2) two_pos ![x, x'] σ hφ (fun k => pairLam (Rates.kernel2 σ φ x x' k)) hn l
    (fun k hk => kpd_pair x x' k (hS k hk) (kernelK_pair σ hφ x x' k fun j hj => hS j (hj.trans hk))) 0 1
  rw [hker] at h
  exact h

lemma pair_psi_lip {ψ : ℝ × ℝ → ℝ} {Lψ : ℝ} (hψ : ∀ y y' : ℝ × ℝ, |ψ y - ψ y'| ≤ Lψ * (|y.1 - y'.1| + |y.2 - y'.2|)) :
    ∀ y y' : Fin 2 → ℝ, |(fun y : Fin 2 → ℝ => ψ (y 0, y 1)) y - (fun y : Fin 2 → ℝ => ψ (y 0, y 1)) y'|
      ≤ Lψ * ∑ a, |y a - y' a| := by
  intro y y'
  have := hψ (y 0, y 1) (y' 0, y' 1)
  simpa [Fin.sum_univ_two] using this

theorem pair_test_mse (hφ : ∀ y y', |φ y - φ y'| ≤ L * |y - y'|) (x x' : Fin d0 → ℝ) {n : ℕ} (hn : 0 < n)
    (l : ℕ) (hS : ∀ k ≤ l, 0 < (Rates.kernel2 σ φ x x' k).a
      ∧ 0 < (Rates.kernel2 σ φ x x' k).b - (Rates.kernel2 σ φ x x' k).c ^ 2 / (Rates.kernel2 σ φ x x' k).a)
    {ψ : ℝ × ℝ → ℝ} {Lψ : ℝ} (hψ : ∀ y y' : ℝ × ℝ, |ψ y - ψ y'| ≤ Lψ * (|y.1 - y'.1| + |y.2 - y'.2|)) :
    ∫⁻ z, ENNReal.ofReal (((∑ i, ψ (pre d0 n σ φ x l z i, pre d0 n σ φ x' l z i)) / n
        - Rates.gauss2 ψ (Rates.kernel2 σ φ x x' l)) ^ 2) ∂(law d0 n (l + 1))
      ≤ ENNReal.ofReal (testConst σ φ L Lψ ![x, x'] (fun k => pairLam (Rates.kernel2 σ φ x x' k)) n l / n) := by
  have hker := kernelK_pair σ hφ x x' l fun k hk => hS k hk.le
  have hpc : Continuous ψ := (Rates.PairLip.continuous (f := ψ) (Lf := Lψ) hψ)
  have h := test_mse d0 (K := 2) two_pos ![x, x'] σ hφ (fun k => pairLam (Rates.kernel2 σ φ x x' k)) hn l
    (fun k hk => kpd_pair x x' k (hS k hk) (kernelK_pair σ hφ x x' k fun j hj => hS j (hj.trans_le hk).le))
    (Ψ := fun y : Fin 2 → ℝ => ψ (y 0, y 1)) (LΨ := Lψ) (pair_psi_lip hψ)
  have e : gaussK (kernelK σ φ ![x, x'] l) (fun y : Fin 2 → ℝ => ψ (y 0, y 1))
      = Rates.gauss2 ψ (Rates.kernel2 σ φ x x' l) := by
    rw [hker]
    exact gaussK_pair _ (hS l le_rfl).1 (hS l le_rfl).2.le hpc
  rw [e] at h
  exact h

theorem pair_test_l1 (hφ : ∀ y y', |φ y - φ y'| ≤ L * |y - y'|) (x x' : Fin d0 → ℝ) {n : ℕ} (hn : 0 < n)
    (l : ℕ) (hS : ∀ k ≤ l, 0 < (Rates.kernel2 σ φ x x' k).a
      ∧ 0 < (Rates.kernel2 σ φ x x' k).b - (Rates.kernel2 σ φ x x' k).c ^ 2 / (Rates.kernel2 σ φ x x' k).a)
    {ψ : ℝ × ℝ → ℝ} {Lψ : ℝ} (hψ : ∀ y y' : ℝ × ℝ, |ψ y - ψ y'| ≤ Lψ * (|y.1 - y'.1| + |y.2 - y'.2|)) :
    ∫⁻ z, ENNReal.ofReal |(∑ i, ψ (pre d0 n σ φ x l z i, pre d0 n σ φ x' l z i)) / n
        - Rates.gauss2 ψ (Rates.kernel2 σ φ x x' l)| ∂(law d0 n (l + 1))
      ≤ ENNReal.ofReal (Real.sqrt
        (testConst σ φ L Lψ ![x, x'] (fun k => pairLam (Rates.kernel2 σ φ x x' k)) n l / n)) := by
  have hker := kernelK_pair σ hφ x x' l fun k hk => hS k hk.le
  have hpc : Continuous ψ := (Rates.PairLip.continuous (f := ψ) (Lf := Lψ) hψ)
  have h := test_l1 d0 (K := 2) two_pos ![x, x'] σ hφ (fun k => pairLam (Rates.kernel2 σ φ x x' k)) hn l
    (fun k hk => kpd_pair x x' k (hS k hk) (kernelK_pair σ hφ x x' k fun j hj => hS j (hj.trans_le hk).le))
    (Ψ := fun y : Fin 2 → ℝ => ψ (y 0, y 1)) (LΨ := Lψ) (pair_psi_lip hψ)
  have e : gaussK (kernelK σ φ ![x, x'] l) (fun y : Fin 2 → ℝ => ψ (y 0, y 1))
      = Rates.gauss2 ψ (Rates.kernel2 σ φ x x' l) := by
    rw [hker]
    exact gaussK_pair _ (hS l le_rfl).1 (hS l le_rfl).2.le hpc
  rw [e] at h
  exact h

end pairrates

end TensorEngine.RatesPair
