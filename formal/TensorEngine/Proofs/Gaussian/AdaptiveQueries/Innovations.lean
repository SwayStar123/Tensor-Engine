import Mathlib.LinearAlgebra.Matrix.DotProduct
import Mathlib.LinearAlgebra.Matrix.Symmetric
import Mathlib.LinearAlgebra.Matrix.ToLin
import Mathlib.Analysis.Matrix.MeasurableSpace
import Mathlib.Algebra.Ring.Idempotent

open MeasureTheory
open scoped Matrix

noncomputable section

namespace TensorEngine.Gaussian.AdaptiveQueries

variable {A : Type*} [Fintype A]

lemma measurable_dot {S I : Type*} [MeasurableSpace S] [Fintype I]
    {u v : S → I → ℝ} (hu : Measurable u) (hv : Measurable v) :
    Measurable fun z => dotProduct (u z) (v z) :=
  (show Continuous (fun p : (I → ℝ) × (I → ℝ) => dotProduct p.1 p.2) from
    continuous_fst.dotProduct continuous_snd).measurable.comp (hu.prodMk hv)

lemma measurable_mv {S : Type*} [MeasurableSpace S]
    {P : S → Matrix A A ℝ} {v : S → A → ℝ}
    (hP : ∀ i j, Measurable fun z => P z i j) (hv : Measurable v) :
    Measurable fun z => (P z).mulVec (v z) :=
  (show Continuous (fun p : Matrix A A ℝ × (A → ℝ) => p.1.mulVec p.2) from
    continuous_fst.matrix_mulVec continuous_snd).measurable.comp
      ((Matrix.measurable_iff.mpr hP).prodMk hv)

lemma innovation_mulVec (d H : A → ℝ) :
    ((dotProduct d d)⁻¹ • Matrix.vecMulVec d d).mulVec H =
      (dotProduct d H / dotProduct d d) • d := by
  rw [Matrix.smul_mulVec, Matrix.vecMulVec_mulVec]
  ext i
  change (dotProduct d d)⁻¹ * (d i * dotProduct d H) = (dotProduct d H / dotProduct d d) * d i
  ring

lemma dot_comm_mulVec {P : Matrix A A ℝ} (h : P.transpose = P) (u v : A → ℝ) :
    dotProduct u (P.mulVec v) = dotProduct (P.mulVec u) v := by
  exact ((show P.IsSymm from h).dotProduct_mulVec_comm (x := u) (y := v)).trans (dotProduct_comm _ _)

lemma projection_extend (P : Matrix A A ℝ) (hP : P.transpose = P) (hPP : P * P = P)
    (u : A → ℝ) :
    let d := u - P.mulVec u
    let R := (dotProduct d d)⁻¹ • Matrix.vecMulVec d d
    let S := P + R
    S.transpose = S ∧ S * S = S ∧
      ∀ H : A → ℝ, S.mulVec H = 0 ↔ P.mulVec H = 0 ∧ dotProduct u H = 0 := by
  let d := u - P.mulVec u
  let R := (dotProduct d d)⁻¹ • Matrix.vecMulVec d d
  let S := P + R
  have hd : P.mulVec d = 0 := by
    simp [d, Matrix.mulVec_sub, hPP]
  have hd' : ∀ H, dotProduct d (P.mulVec H) = 0 := by
    intro H
    rw [dot_comm_mulVec hP, hd, zero_dotProduct]
  have hR (H : A → ℝ) : R.mulVec H = (dotProduct d H / dotProduct d d) • d :=
    innovation_mulVec d H
  have hS (H : A → ℝ) : S.mulVec H = P.mulVec H + (dotProduct d H / dotProduct d d) • d := by
    rw [show S = P + R from rfl, Matrix.add_mulVec, hR]
  have hPS (H : A → ℝ) : P.mulVec (S.mulVec H) = P.mulVec H := by
    rw [hS, Matrix.mulVec_add, Matrix.mulVec_smul, hd, smul_zero, add_zero, Matrix.mulVec_mulVec, hPP]
  have hRS (H : A → ℝ) : R.mulVec (S.mulVec H) = R.mulVec H := by
    by_cases hz : dotProduct d d = 0
    · simp [hR, hz]
    rw [hR, hR, hS, dotProduct_add, dotProduct_smul, hd', smul_eq_mul, zero_add, div_mul_cancel₀ _ hz]
  have hSym : S.transpose = S := by
    simp only [S, R, Matrix.transpose_add, Matrix.transpose_smul, Matrix.transpose_vecMulVec, hP]
  have hIdem : S * S = S := by
    apply Matrix.mulVec_injective
    funext H
    rw [← Matrix.mulVec_mulVec, show S.mulVec (S.mulVec H) = P.mulVec (S.mulVec H) +
      R.mulVec (S.mulVec H) from Matrix.add_mulVec .., hPS, hRS]
    exact (Matrix.add_mulVec ..).symm
  refine ⟨hSym,hIdem,fun H => ?_⟩
  have hj : dotProduct d H = dotProduct u H - dotProduct u (P.mulVec H) := by
    rw [show d = u - P.mulVec u from rfl, sub_dotProduct, dot_comm_mulVec hP]
  constructor
  · intro he
    have hPH : P.mulVec H = 0 := by rw [← hPS, he, Matrix.mulVec_zero]
    refine ⟨hPH, ?_⟩
    by_cases hz : d = 0
    · simpa [hz, hPH] using hj.symm
    · have hr : (dotProduct d H / dotProduct d d) • d = 0 := by
        rwa [hS, hPH, zero_add] at he
      have hdd : dotProduct d d ≠ 0 := fun h => hz (dotProduct_self_eq_zero.1 h)
      have hu := (div_eq_zero_iff.1 ((smul_eq_zero.1 hr).resolve_right hz)).resolve_right hdd
      simpa [hPH, hu] using hj.symm
  · rintro ⟨hPH, hu⟩
    rw [hPH, hu, dotProduct_zero, sub_zero] at hj
    change S.mulVec H = 0
    rw [hS, hPH, hj, zero_div, zero_smul, add_zero]


lemma complement_mulVec_eq_self [DecidableEq A] {P : Matrix A A ℝ} (v : A → ℝ) :
    (1 - P).mulVec v = v ↔ P.mulVec v = 0 := by
  rw [Matrix.sub_mulVec, Matrix.one_mulVec, sub_eq_self]

/-- Symmetric maps fixing each other's images are equal. -/
lemma eq_of_mutual_fix {P Q : Matrix A A ℝ} (hp : P.transpose = P) (hq : Q.transpose = Q)
    (hPQ : ∀ v, P.mulVec (Q.mulVec v) = Q.mulVec v)
    (hQP : ∀ v, Q.mulVec (P.mulVec v) = P.mulVec v) : P = Q := by
  have h₁ : P * Q = Q := Matrix.mulVec_injective (funext fun v => by
    rw [← Matrix.mulVec_mulVec, hPQ])
  have h₂ : Q * P = P := Matrix.mulVec_injective (funext fun v => by
    rw [← Matrix.mulVec_mulVec, hQP])
  have h₃ := congrArg Matrix.transpose h₁
  rw [Matrix.transpose_mul, hp, hq, h₂] at h₃
  exact h₃

end TensorEngine.Gaussian.AdaptiveQueries
