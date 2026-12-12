import Mathlib.Analysis.InnerProductSpace.PiL2
import Mathlib.Algebra.Order.Star.Real
import TensorEngine.Proofs.Gaussian.AdaptiveQueries.Innovations
import TensorEngine.Proofs.Programs.Defs

/-! Euclidean synthesis bounds for projected and labelled frame columns. -/

open scoped Matrix

noncomputable section

namespace TensorEngine.Programs.OuterNG.Transcript

open TensorEngine.Gaussian.AdaptiveQueries

/-- Coefficient synthesis is measured before taking norms, with a separate singleton-column bound. -/
def FrameBound {I H : Type*} [Fintype I] [NormedAddCommGroup H] [NormedSpace ℝ H]
    (A : I → H) (n h : ℕ) (B : ℝ) : Prop :=
  (∀ t : I → ℝ, ‖∑ e, t e • A e‖ ≤ B * (n : ℝ)^(-(h : ℝ) / 2) * Real.sqrt (dotProduct t t)) ∧
    ∀ e, ‖A e‖ ≤ B * (n : ℝ)^(-((h : ℝ) + 1) / 2)

variable {I : Type*} [Fintype I] [DecidableEq I]

lemma euclidean_norm_sq_dot (v : I → ℝ) :
    ‖(WithLp.toLp 2 v : EuclideanSpace ℝ I)‖^2 = dotProduct v v := by
  rw [EuclideanSpace.norm_sq_eq]
  simp only [dotProduct,Real.norm_eq_abs,sq_abs]
  simp only [pow_two]

lemma projection_norm_le (P : Matrix I I ℝ) (hs : P.transpose = P) (hi : P*P = P)
    (v : I → ℝ) :
    ‖(WithLp.toLp 2 (P.mulVec v) : EuclideanSpace ℝ I)‖ ≤ ‖(WithLp.toLp 2 v : EuclideanSpace ℝ I)‖ := by
  apply (sq_le_sq₀ (norm_nonneg _) (norm_nonneg _)).1
  rw [euclidean_norm_sq_dot,euclidean_norm_sq_dot]
  have horth : dotProduct (P.mulVec v) (v-P.mulVec v) = 0 := by
    rw [← dot_comm_mulVec hs, Matrix.mulVec_sub,Matrix.mulVec_mulVec,hi,sub_self,dotProduct_zero]
  have hnorm : dotProduct (v-P.mulVec v) (v-P.mulVec v) ≥ 0 :=
    Finset.sum_nonneg fun _ _ => mul_self_nonneg _
  have hsum : dotProduct v v = dotProduct (P.mulVec v) (P.mulVec v) +
      dotProduct (v-P.mulVec v) (v-P.mulVec v) := by
    have he : P.mulVec v + (v-P.mulVec v) = v := by abel
    calc
      _ = dotProduct (P.mulVec v+(v-P.mulVec v)) (P.mulVec v+(v-P.mulVec v)) := by rw [he]
      _ = _ := by
        rw [add_dotProduct,dotProduct_add,dotProduct_add,horth,dotProduct_comm (v-P.mulVec v) (P.mulVec v),horth]
        simp
  linarith

variable {n : ℕ}

/-- Synthesis of projected row basis vectors: Cauchy–Schwarz is paid in the column index only. -/
lemma projected_row_synthesis {n : ℕ} (hn : 0 < n) (P : Matrix (Fin n) (Fin n) ℝ)
    (hs : P.transpose = P) (hi : P*P = P) (c : Fin n × Fin n → ℝ) {B : ℝ}
    (hB : 0 ≤ B) (hc : ∀ e, |c e| ≤ B) :
    let D := fun e : Fin n × Fin n =>
      (c e / Real.sqrt n) • (WithLp.toLp 2 (P.mulVec (Pi.single e.1 1)) : EuclideanSpace ℝ (Fin n))
    (∀ t : Fin n × Fin n → ℝ, ‖∑ e, t e • D e‖ ≤ B * Real.sqrt (dotProduct t t)) ∧
      ∀ e, ‖D e‖ ≤ B / Real.sqrt n := by
  let D := fun e : Fin n × Fin n =>
    (c e / Real.sqrt n) • (WithLp.toLp 2 (P.mulVec (Pi.single e.1 1)) : EuclideanSpace ℝ (Fin n))
  have hn' : (0:ℝ) < n := by exact_mod_cast hn
  have hroot := Real.sqrt_pos.2 hn'
  constructor
  · intro t
    let v : Fin n → ℝ := fun i => ∑ j, t (i,j) * c (i,j)
    have hv : ‖(WithLp.toLp 2 v : EuclideanSpace ℝ (Fin n))‖ ≤
        Real.sqrt n * (B * Real.sqrt (dotProduct t t)) := by
      have ht : 0 ≤ dotProduct t t := Finset.sum_nonneg fun e _ => mul_self_nonneg _
      apply (sq_le_sq₀ (norm_nonneg _) (by positivity)).1
      rw [euclidean_norm_sq_dot,mul_pow,mul_pow,Real.sq_sqrt hn'.le,Real.sq_sqrt ht]
      change (∑ i : Fin n, v i * v i) ≤ (n:ℝ)*(B^2*(∑ e : Fin n × Fin n, t e * t e))
      rw [← mul_assoc,Fintype.sum_prod_type (fun e : Fin n × Fin n => t e*t e),Finset.mul_sum]
      refine Finset.sum_le_sum fun i _ => ?_
      have hc2 : (∑ j : Fin n, c (i,j)*c (i,j)) ≤ (n:ℝ)*B^2 := by
        calc
          _ ≤ ∑ _ : Fin n, B^2 := Finset.sum_le_sum fun j _ => by
            rw [← sq,← sq_abs]
            exact pow_le_pow_left₀ (abs_nonneg _) (hc (i,j)) _
          _ = _ := by simp
      have hv2 := Finset.sum_mul_sq_le_sq_mul_sq Finset.univ
        (fun j => t (i,j)) (fun j => c (i,j))
      exact (show v i*v i ≤ (∑ j, t (i,j)^2)*(∑ j, c (i,j)^2) from by simpa only [v,pow_two] using hv2).trans
        (by
          simp only [pow_two] at hc2 ⊢
          have ht₀ : 0 ≤ ∑ j : Fin n, t (i,j)*t (i,j) :=
            Finset.sum_nonneg fun j _ => mul_self_nonneg (t (i,j))
          exact (mul_le_mul_of_nonneg_left hc2 ht₀).trans_eq (mul_comm _ _))
    have heq : (∑ e, t e • D e) =
        (Real.sqrt n)⁻¹ • (WithLp.toLp 2 (P.mulVec v) : EuclideanSpace ℝ (Fin n)) := by
      have hvec : (∑ e : Fin n × Fin n, (t e*c e) • Pi.single e.1 (1:ℝ)) = v := by
        funext i
        simp only [Finset.sum_apply,Pi.smul_apply,smul_eq_mul,Pi.single_apply,mul_ite,mul_zero,mul_one,
          Fintype.sum_prod_type]
        calc
          _ = ∑ k : Fin n, if i = k then (∑ j : Fin n, t (k,j)*c (k,j)) else 0 := by
            refine Finset.sum_congr rfl fun k _ => ?_
            by_cases hk : i = k <;> simp [hk]
          _ = _ := by simp [v]
      let L : (Fin n → ℝ) →ₗ[ℝ] EuclideanSpace ℝ (Fin n) :=
        (WithLp.linearEquiv 2 ℝ _).symm.toLinearMap.comp P.mulVecLin
      have hm' : (∑ e : Fin n × Fin n, (t e*c e) • L (Pi.single e.1 1)) = L v := by
        simpa only [map_sum,map_smul] using congrArg L hvec
      change _ = (Real.sqrt n)⁻¹ • L v
      rw [← hm']
      simp only [Finset.smul_sum,D,smul_smul]
      refine Finset.sum_congr rfl fun e _ => ?_
      change (t e * (c e / Real.sqrt n)) • _ = ((Real.sqrt n)⁻¹ * (t e*c e)) • _
      congr 1
      ring
    rw [heq,norm_smul,Real.norm_eq_abs,abs_of_nonneg (inv_nonneg.2 hroot.le)]
    exact (mul_le_mul_of_nonneg_left ((projection_norm_le P hs hi v).trans hv) (inv_nonneg.2 hroot.le)).trans_eq
      (by rw [← mul_assoc,inv_mul_cancel₀ hroot.ne',one_mul])
  · intro e
    have hproj := projection_norm_le P hs hi (Pi.single e.1 1)
    have hunit : ‖(WithLp.toLp 2 (Pi.single e.1 1) : EuclideanSpace ℝ (Fin n))‖ = 1 := by
      simpa using PiLp.norm_toLp_single 2 (fun _ : Fin n => ℝ) e.1 1
    change ‖(c e / Real.sqrt n) • (_ : EuclideanSpace ℝ (Fin n))‖ ≤ _
    rw [norm_smul,Real.norm_eq_abs,abs_div,abs_of_pos hroot]
    exact (mul_le_mul (div_le_div_of_nonneg_right (hc e) hroot.le) (hproj.trans_eq hunit)
      (norm_nonneg _) (by positivity)).trans_eq (mul_one _)

def labelColumn {M : ℕ} (w : Fin M) (t : Bool) (Q : Matrix (Fin n) (Fin n) ℝ)
    (u : Idx M n → ℝ) (e : Idx M n) : EuclideanSpace ℝ (Fin n) :=
  if e.1 = w then
    (u e / Real.sqrt n) • WithLp.toLp 2
      (Q.mulVec (Pi.single (if t then e.2.2 else e.2.1) 1))
  else 0

lemma labelled_row_synthesis {M : ℕ} (hn : 0 < n) (w : Fin M) (t : Bool)
    (Q : Matrix (Fin n) (Fin n) ℝ) (hs : Q.transpose = Q) (hi : Q*Q=Q)
    (u : Idx M n → ℝ) {B : ℝ} (hB : 0 ≤ B) (hu : ∀ e, |u e| ≤ B) :
    (∀ z : Idx M n → ℝ, ‖∑ e, z e • labelColumn w t Q u e‖ ≤ B*Real.sqrt (dotProduct z z)) ∧
      ∀ e, ‖labelColumn w t Q u e‖ ≤ B / Real.sqrt n := by
  let E : Fin n × Fin n ≃ Fin n × Fin n :=
    if t then Equiv.prodComm _ _ else Equiv.refl _
  let c := fun e : Fin n × Fin n => u (w,E.symm e)
  obtain ⟨hsyn,hcol⟩ := projected_row_synthesis hn Q hs hi c hB (fun e => hu (w,E.symm e))
  let L := fun e : Fin n × Fin n =>
    (c e / Real.sqrt n) • (WithLp.toLp 2 (Q.mulVec (Pi.single e.1 1)) : EuclideanSpace ℝ (Fin n))
  have hD (e : Fin n × Fin n) : labelColumn w t Q u (w,e) = L (E e) := by
    cases t <;> simp [labelColumn,L,c,E]
  constructor
  · intro z
    let T := fun e : Fin n × Fin n => z (w,E.symm e)
    have hsum : (∑ e, z e • labelColumn w t Q u e) = ∑ e, T e • L e := by
      rw [Fintype.sum_prod_type]
      have hre (v : Fin M) : (∑ e : Fin n × Fin n, z (v,e) • labelColumn w t Q u (v,e)) =
          if v=w then ∑ e : Fin n × Fin n, z (w,e) • L (E e) else 0 := by
        by_cases hv : v=w
        · subst v
          simp only [if_true,hD]
        · simp [labelColumn,hv]
      simp_rw [hre,Finset.sum_ite_eq',Finset.mem_univ,if_true]
      calc
        _ = ∑ e, T (E e) • L (E e) := by simp [T]
        _ = _ := E.sum_comp (fun e => T e • L e)
    have hsub : dotProduct T T ≤ dotProduct z z := by
      unfold dotProduct
      have he : (∑ e : Fin n × Fin n, T e * T e) = ∑ e : Fin n × Fin n, z (w,e)*z (w,e) := by
        rw [← E.sum_comp]
        simp [T]
      rw [he,Fintype.sum_prod_type (fun e : Idx M n => z e*z e)]
      exact Finset.single_le_sum (f := fun v : Fin M => ∑ e : Fin n × Fin n, z (v,e)*z (v,e))
        (fun v _ => Finset.sum_nonneg fun _ _ => mul_self_nonneg _) (Finset.mem_univ w)
    rw [hsum]
    exact (hsyn T).trans (mul_le_mul_of_nonneg_left (Real.sqrt_le_sqrt hsub) hB)
  · rintro ⟨v,i,j⟩
    by_cases h : v=w
    · subst v
      rw [hD]
      exact hcol _
    · simp [labelColumn,h]
      positivity

end TensorEngine.Programs.OuterNG.Transcript
