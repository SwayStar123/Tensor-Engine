/- Elliptical-potential bound of the rank-one swap chain (S7 plan §2.3 (vi)): the step sizes
   x_β = u_βᵀ V_β⁻¹ u_β, V_β = lam·I + Σ_{γ<β} u_γu_γᵀ, satisfy Σ_β min(1, x_β) ≤ k·log(1 + Σ|u_β|²/(k·lam))/log 2.
   Matrix determinant lemma (det V_{β+1} = det V_β·(1 + x_β)), then AM–GM on the eigenvalues of V_n. The bound is the
   potential lemma of Lai–Wei 1982 and Abbasi-Yadkori–Pál–Szepesvári 2011; Fang–Koike–Su (arXiv:2609.11557, Thm 2.1)
   telescope the same log-determinant. -/
import Mathlib.Algebra.Order.Star.Real
import Mathlib.Analysis.Convex.SpecificFunctions.Basic
import Mathlib.Analysis.Matrix.PosDef
import Mathlib.LinearAlgebra.Matrix.SchurComplement

open Matrix Finset

noncomputable section

namespace TensorEngine.Programs.OuterNG.Swap

variable {n k : ℕ}

/-- `V_β = lam·I + Σ_{γ < β} u_γ u_γᵀ`, the regularised Gram matrix of the first β rows. -/
def gram (lam : ℝ) (u : Fin n → Fin k → ℝ) (β : ℕ) : Matrix (Fin k) (Fin k) ℝ :=
  lam • 1 + ∑ γ with γ.val < β, vecMulVec (u γ) (u γ)

theorem gram_posDef {lam : ℝ} (hlam : 0 < lam) (u : Fin n → Fin k → ℝ) (β : ℕ) : (gram lam u β).PosDef :=
  (PosDef.one.smul hlam).add_posSemidef
    (posSemidef_sum _ fun γ _ => by simpa using posSemidef_vecMulVec_self_star (u γ))

theorem gram_succ (lam : ℝ) (u : Fin n → Fin k → ℝ) (β : Fin n) :
    gram lam u (β + 1) = gram lam u β + vecMulVec (u β) (u β) := by
  have h : ∀ γ : Fin n, (if γ.val < β.val + 1 then vecMulVec (u γ) (u γ) else 0) =
      (if γ.val < β.val then vecMulVec (u γ) (u γ) else 0) + if β = γ then vecMulVec (u γ) (u γ) else 0 := by
    intro γ
    rcases lt_trichotomy γ.val β.val with h | h | h
    · simp [h, Nat.lt_succ_of_lt h, (Fin.ne_of_lt h).symm]
    · simp [Fin.ext h]
    · simp [show ¬γ.val < β.val + 1 by omega, show ¬γ.val < β.val by omega, (Fin.ne_of_lt h)]
  simp only [gram, sum_filter, h, sum_add_distrib, sum_ite_eq, mem_univ, ite_true, add_assoc]

/-- The quadratic form u_βᵀ V_β⁻¹ u_β is nonnegative. -/
theorem gram_inv_nonneg {lam : ℝ} (hlam : 0 < lam) (u : Fin n → Fin k → ℝ) (β : ℕ) (v : Fin k → ℝ) :
    0 ≤ v ⬝ᵥ (gram lam u β)⁻¹ *ᵥ v := by
  simpa using (gram_posDef hlam u β).inv.posSemidef.dotProduct_mulVec_nonneg v

/-- Matrix determinant lemma along the chain. -/
theorem det_gram_succ {lam : ℝ} (hlam : 0 < lam) (u : Fin n → Fin k → ℝ) (β : Fin n) :
    (gram lam u (β + 1)).det = (gram lam u β).det * (1 + u β ⬝ᵥ (gram lam u β)⁻¹ *ᵥ u β) := by
  rw [gram_succ, vecMulVec_eq Unit,
    det_add_replicateCol_mul_replicateRow (isUnit_iff_ne_zero.2 (gram_posDef hlam u β).det_pos.ne'),
    det_unique (n := Unit)]
  simp only [Matrix.add_apply, one_apply_eq, Matrix.mul_apply, replicateRow_apply, replicateCol_apply,
    dotProduct, mulVec, Finset.mul_sum, Finset.sum_mul]
  congr 2
  rw [Finset.sum_comm]
  exact sum_congr rfl fun i _ => sum_congr rfl fun j _ => by ring

theorem min_one_le_log (x : ℝ) (hx : 0 ≤ x) : min 1 x ≤ Real.log (1 + x) / Real.log 2 := by
  have h2 : 0 < Real.log 2 := Real.log_pos one_lt_two
  rw [le_div_iff₀ h2]
  rcases le_total x 1 with h | h
  · have := (strictConcaveOn_log_Ioi.concaveOn).2 (by norm_num : (1 : ℝ) ∈ Set.Ioi 0)
      (by norm_num : (2 : ℝ) ∈ Set.Ioi 0) (by linarith : 0 ≤ 1 - x) hx (by ring)
    simp only [Real.log_one, smul_eq_mul, mul_zero, zero_add] at this
    rw [min_eq_right h]
    convert this using 2
    ring
  · rw [min_eq_left h, one_mul]
    exact Real.log_le_log two_pos (by linarith)

/-- AM–GM on the eigenvalues: log det A ≤ k·log(tr A / k) for positive definite A. -/
theorem log_det_le {A : Matrix (Fin k) (Fin k) ℝ} (hA : A.PosDef) :
    Real.log A.det ≤ k * Real.log (A.trace / k) := by
  rcases Nat.eq_zero_or_pos k with rfl | hk
  · simp
  have hμ := hA.eigenvalues_pos
  have hk' : (0 : ℝ) < k := Nat.cast_pos.2 hk
  rw [hA.isHermitian.det_eq_prod_eigenvalues, hA.isHermitian.trace_eq_sum_eigenvalues]
  simp only [RCLike.ofReal_real_eq_id, id]
  rw [Real.log_prod fun i _ => (hμ i).ne']
  have := (strictConcaveOn_log_Ioi.concaveOn).le_map_sum (t := univ) (w := fun _ => (k : ℝ)⁻¹)
    (p := hA.isHermitian.eigenvalues) (fun _ _ => by positivity) (by simp [hk'.ne'])
    (fun i _ => hμ i)
  simp only [smul_eq_mul, ← mul_sum] at this
  rw [div_eq_inv_mul]
  have := mul_le_mul_of_nonneg_left this hk'.le
  rwa [← mul_assoc, mul_inv_cancel₀ hk'.ne', one_mul] at this

/-- **Elliptical potential** (plan §2.3 (vi)). -/
theorem sum_min_potential {lam : ℝ} (hlam : 0 < lam) (u : Fin n → Fin k → ℝ) :
    ∑ β, min 1 (u β ⬝ᵥ (gram lam u β)⁻¹ *ᵥ u β) ≤
      k * Real.log (1 + (∑ β, u β ⬝ᵥ u β) / (k * lam)) / Real.log 2 := by
  set g : ℕ → ℝ := fun i => Real.log (gram lam u i).det
  have hstep : ∀ β : Fin n, Real.log (1 + u β ⬝ᵥ (gram lam u β)⁻¹ *ᵥ u β) = g (β + 1) - g β := by
    intro β
    simp only [g, det_gram_succ hlam]
    rw [Real.log_mul (gram_posDef hlam u β).det_pos.ne' (by linarith [gram_inv_nonneg hlam u β (u β)])]
    ring
  have htel : ∑ β : Fin n, Real.log (1 + u β ⬝ᵥ (gram lam u β)⁻¹ *ᵥ u β) = g n - g 0 := by
    simp only [hstep]
    rw [Fin.sum_univ_eq_sum_range (fun i => g (i + 1) - g i), sum_range_sub]
  have h0 : g 0 = k * Real.log lam := by
    simp [g, gram, Real.log_pow]
  have hn : (gram lam u n).trace = k * lam + ∑ β, u β ⬝ᵥ u β := by
    simp [gram, trace_add, trace_smul, trace_sum, trace_vecMulVec, mul_comm]
  have hlog := log_det_le (gram_posDef hlam u n)
  calc ∑ β, min 1 (u β ⬝ᵥ (gram lam u β)⁻¹ *ᵥ u β)
      ≤ ∑ β, Real.log (1 + u β ⬝ᵥ (gram lam u β)⁻¹ *ᵥ u β) / Real.log 2 :=
        sum_le_sum fun β _ => min_one_le_log _ (gram_inv_nonneg hlam u β (u β))
    _ = (g n - g 0) / Real.log 2 := by rw [← sum_div, htel]
    _ ≤ k * Real.log (1 + (∑ β, u β ⬝ᵥ u β) / (k * lam)) / Real.log 2 := by
        refine div_le_div_of_nonneg_right ?_ (Real.log_pos one_lt_two).le
        rcases Nat.eq_zero_or_pos k with hk | hk
        · subst hk
          simp [g]
        have hk' : (0 : ℝ) < k := Nat.cast_pos.2 hk
        have hS : 0 ≤ ∑ β, u β ⬝ᵥ u β := sum_nonneg fun β _ => by
          simpa using dotProduct_star_self_nonneg (u β)
        have htr : 0 < (gram lam u n).trace / k := by rw [hn]; positivity
        rw [h0, show 1 + (∑ β, u β ⬝ᵥ u β) / (k * lam) = (gram lam u n).trace / k / lam by
          rw [hn]; field_simp, Real.log_div htr.ne' hlam.ne']
        simp only [g]
        nlinarith [hlog]
