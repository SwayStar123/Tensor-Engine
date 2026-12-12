import Mathlib.Algebra.Order.Star.Real
import TensorEngine.Proofs.BorelFeedback.Envelope
import TensorEngine.Proofs.Programs.Measurable.Limit

open Set Finset Filter MeasureTheory
open scoped ENNReal Topology Classical

noncomputable section

namespace TensorEngine.BorelFeedback.VarDim

open Programs Programs.Measurable

/-- Positive coordinate rescaling multiplies each Cholesky row by its own scale. -/
private lemma chol_rescale {m : ℕ} (c : ℕ → Fin m) (d : ℕ → ℝ) (hd : ∀ i, 0 < d i)
    {G H : ℕ → ℕ → ℝ} (h : ∀ i j, G i j = d i * d j * H i j) :
    ∀ i j, cholRec c G i j = d i * cholRec c H i j := by
  intro i
  induction i using Nat.strong_induction_on with
  | h i hi =>
    intro j
    induction j using Nat.strong_induction_on with
    | h j hj =>
      rcases lt_trichotomy j i with hji | rfl | hij
      · by_cases hc : c j = c i
        · rw [cholRec_lt_same c G hji hc, cholRec_lt_same c H hji hc, h, hi j hji j]
          have hs : (∑ a : Fin j, if c a = c i then cholRec c G j a * cholRec c G i a else 0) =
              d i * d j * ∑ a : Fin j, if c a = c i then cholRec c H j a * cholRec c H i a else 0 := by
            rw [Finset.mul_sum]
            refine sum_congr rfl fun a _ => ?_
            rw [hi j hji, hj a a.isLt]
            split <;> ring
          rw [hs, ← mul_sub, mul_assoc, mul_div_assoc, mul_div_mul_left _ _ (hd j).ne']
        · rw [cholRec_lt_ne c G hji hc, cholRec_lt_ne c H hji hc, mul_zero]
      · rw [cholRec_diag, cholRec_diag, h]
        have hs : (∑ a : Fin j, if c a = c j then cholRec c G j a ^ 2 else 0) =
            d j ^ 2 * ∑ a : Fin j, if c a = c j then cholRec c H j a ^ 2 else 0 := by
          rw [Finset.mul_sum]
          refine sum_congr rfl fun a _ => ?_
          rw [hj a a.isLt]
          split <;> ring
        rw [hs, ← pow_two, ← mul_sub, Real.sqrt_mul (sq_nonneg _), Real.sqrt_sq (hd _).le]
      · rw [cholRec_gt c G hij, cholRec_gt c H hij, mul_zero]

/-- Rescaling a normal system by a common factor also works for a singular matrix. -/
private lemma solve_rescale {S : Finset ℕ} {r t : ℝ} (hr : r ≠ 0)
    {G H : ℕ → ℕ → ℝ} {x y : ℕ → ℝ} (h : ∀ i ∈ S, ∀ j ∈ S, G i j = r * H i j)
    (hx : ∀ i ∈ S, x i = t * y i) (a : ℕ) :
    solveMat G S x a = t / r * solveMat H S y a := by
  have hG : gramMat G S = r • gramMat H S := Matrix.ext fun i j => h i i.2 j j.2
  have hv : (fun i : S => x i) = t • (fun i : S => y i) := funext fun i => hx i i.2
  let A := gramMat H S
  have hinv : (r • A)⁻¹ = r⁻¹ • A⁻¹ := by
    by_cases ha : IsUnit A.det
    · apply Matrix.inv_eq_left_inv
      rw [Matrix.smul_mul, Matrix.mul_smul, Matrix.nonsing_inv_mul _ ha, smul_smul,
        inv_mul_cancel₀ hr, one_smul]
    · have hz : A.det = 0 := not_not.mp (mt isUnit_iff_ne_zero.mpr ha)
      have hd : ¬IsUnit (r • A).det := by simp [Matrix.det_smul, hz]
      rw [Matrix.nonsing_inv_apply_not_isUnit _ hd, Matrix.nonsing_inv_apply_not_isUnit _ ha,
        smul_zero]
  unfold solveMat
  split_ifs
  · rw [hG, hv, hinv, Matrix.smul_mulVec, Matrix.mulVec_smul]
    simp only [Pi.smul_apply, smul_eq_mul]
    ring
  · rw [mul_zero]

/-- Regression conjugacy for a diagonal change of units constant on each orientation. -/
lemma stepRow_rescale {M k : ℕ} (mat : ℕ → Fin M) (tr : ℕ → Bool)
    (σ τ γ d : ℕ → ℝ) (hd : ∀ i, 0 < d i)
    (hc : ∀ i j, cls mat tr i = cls mat tr j → d i = d j)
    (f g : (i : ℕ) → Row i → ℝ) (μ ν : Measure (Row k)) (D : Row k → Row k)
    (hD : Measurable D) (he : ∀ u i, eg (D u) i = d i * eg u i)
    (hl : μ.map D = ν) (hm : ∀ i, Measurable (inp σ f k i))
    (hi : ∀ u i, inp σ f k i (D u) = d i * inp τ g k i u) (u : Row k) (z : ℝ) :
    stepRow mat tr σ f γ ν (D u, z) (Fin.last k) =
      d k * stepRow mat tr τ g γ μ (u, z) (Fin.last k) := by
  let G := popGram σ f ν
  let H := popGram τ g μ
  let T := retained mat tr τ g μ
  have hmap (F : Row k → ℝ) (hF : Measurable F) :
      (∫ x, F x ∂ν) = ∫ x, F (D x) ∂μ := by
    rw [← hl]
    exact integral_map hD.aemeasurable hF.aestronglyMeasurable
  have hG (i j : ℕ) : G i j = d i * d j * H i j := by
    unfold G H popGram
    rw [hmap (fun x => inp σ f k i x * inp σ f k j x) ((hm i).mul (hm j)), ← integral_const_mul]
    simp_rw [hi]
    exact integral_congr_ae (Filter.Eventually.of_forall fun x => by ring)
  have hT (w : Fin (2*M)) : retained mat tr σ f ν w = T w := by
    ext i
    rw [mem_retained_iff, mem_retained_iff, chol_rescale _ d hd hG, mul_ne_zero_iff]
    simp [H, (hd i).ne']
  have hsame (i : ℕ) (hi : i ∈ T (cls mat tr k)) : d i = d k :=
    hc i k (mem_retained_iff.1 hi).2.1
  have hcoef (i : ℕ) : cStar mat tr σ f ν i = cStar mat tr τ g μ i := by
    rw [cStar, cStar, hT]
    have hne := mul_ne_zero (hd k).ne' (hd k).ne'
    refine (solve_rescale (H := H) (y := fun j => H j k) (r := d k * d k) (t := d k * d k) hne ?_ ?_ i).trans ?_
    · intro a ha b hb
      exact (hG a b).trans (by rw [hsame a ha, hsame b hb])
    · intro a ha
      exact (hG a k).trans (by rw [hsame a ha])
    · rw [div_self hne, one_mul]
  have hres (x : Row k) : resStar mat tr σ f ν (D x) = d k * resStar mat tr τ g μ x := by
    rw [resStar, resStar, hi, hT, mul_sub, Finset.mul_sum]
    congr 1
    refine sum_congr rfl fun i h => ?_
    rw [hcoef, hi, hsame i h, mul_left_comm]
  have hmr : Measurable (resStar mat tr σ f ν) :=
    (hm k).sub (Finset.measurable_sum _ fun i _ => (hm i).const_mul _)
  have hq : qStar mat tr σ f ν = d k ^ 2 * qStar mat tr τ g μ := by
    rw [qStar, qStar, hmap _ (hmr.pow_const 2), ← integral_const_mul]
    simp_rw [hres, mul_pow]
  have hcross (a : ℕ) (ha : a ∈ T (oppClass mat tr k)) :
      dStar mat tr σ f γ ν a = d k / d a * dStar mat tr τ g γ μ a := by
    have hopp (i : ℕ) (hi : i ∈ T (oppClass mat tr k)) : d i = d a :=
      hc i a ((mem_retained_iff.1 hi).2.1.trans (mem_retained_iff.1 ha).2.1.symm)
    rw [dStar, dStar, hT]
    refine (solve_rescale (H := H) (y := fun i => γ k * ∫ x, eg x i * resStar mat tr τ g μ x ∂μ)
      (r := d a * d a) (t := d a * d k)
      (mul_ne_zero (hd a).ne' (hd a).ne') ?_ ?_ a).trans ?_
    · intro i hi j hj
      exact (hG i j).trans (by rw [hopp i hi, hopp j hj])
    · intro i h
      have hr : (∫ x, eg x i * resStar mat tr σ f ν x ∂ν) =
          d a * d k * ∫ x, eg x i * resStar mat tr τ g μ x ∂μ := by
        rw [hmap (fun x => eg x i * resStar mat tr σ f ν x) ((measurable_eg k i).mul hmr), ← integral_const_mul]
        simp_rw [he, hres, hopp i h]
        exact integral_congr_ae (Filter.Eventually.of_forall fun x => by ring)
      rw [hr]
      ring
    · rw [mul_div_mul_left _ _ (hd a).ne']
  have hmean : meanStar mat tr σ f γ ν (D u) = d k * meanStar mat tr τ g γ μ u := by
    rw [meanStar, meanStar, hT, hT, mul_add, Finset.mul_sum, Finset.mul_sum]
    congr 1
    · refine sum_congr rfl fun i h => ?_
      rw [hcoef, he, hsame i h, mul_left_comm]
    · refine sum_congr rfl fun i h => ?_
      rw [hcross i h, hi]
      field_simp [(hd i).ne']
  simp only [stepRow, Fin.snoc_last, hmean, hq, Real.sqrt_mul (sq_nonneg _),
    Real.sqrt_sq (hd k).le]
  ring

end TensorEngine.BorelFeedback.VarDim
