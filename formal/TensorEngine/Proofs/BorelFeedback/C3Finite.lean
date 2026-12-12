import TensorEngine.Proofs.BorelFeedback.GaussianColumn

open Finset MeasureTheory ProbabilityTheory Polynomial
open scoped Classical

noncomputable section

namespace TensorEngine.BorelFeedback

open TensorEngine.Programs

/-- The same matrix applied once more to its normalized constant-input column. -/
def secondColumn {n : ℕ} (W : Idx 1 n → ℝ) (i : Fin n) : ℝ :=
  (1 / Real.sqrt n) * ∑ j, W (0,i,j) * gaussianColumn 0 W j

/-- The second output with affine mean feedback. -/
def affineColumn {n : ℕ} (W : Idx 1 n → ℝ) (i : Fin n) : ℝ :=
  gaussianColumn 0 W i + avg (gaussianColumn 0 W) * secondColumn W i

private lemma measurable_affineColumn {n : ℕ} (i : Fin n) :
    Measurable (fun W : Idx 1 n → ℝ => affineColumn W i) := by
  have hG (j : Fin n) : Measurable (fun W : Idx 1 n → ℝ => gaussianColumn 0 W j) :=
    (measurable_pi_apply j).comp (measurable_gaussianColumn 0)
  refine (hG i).add ((Programs.Measurable.measurable_winAvg n hG).mul ?_)
  exact (Finset.measurable_sum _ fun j _ => (measurable_pi_apply (0,i,j)).mul (hG j)).const_mul _

/-- Against any other row, the second-output difference has a nonzero cubic diagonal coefficient. -/
private lemma affineColumn_diagonal_polynomial {n : ℕ} {i j : Fin n} (hij : i ≠ j)
    (W : Idx 1 n → ℝ) :
    ∃ p : Polynomial ℝ, p ≠ 0 ∧ ∀ x,
      let V := Function.update W (0,i,i) x
      affineColumn V i - affineColumn V j = p.eval x := by
  let s : ℝ := 1 / Real.sqrt n
  let V (x : ℝ) := Function.update W (0,i,i) x
  let u := gaussianColumn 0 (V 0)
  let z := secondColumn (V 0)
  let m := avg u
  let a : ℝ := (n : ℝ)⁻¹ * s
  have hn : (0 : ℝ) < n := by exact_mod_cast i.isLt.pos
  have hs : 0 < s := by dsimp [s]; positivity
  have ha : 0 < a := mul_pos (inv_pos.2 hn) hs
  have hentry (x : ℝ) (r k : Fin n) :
      V x (0,r,k) = V 0 (0,r,k) + if r = i ∧ k = i then x else 0 := by
    by_cases hr : r = i <;> by_cases hk : k = i <;> simp [V, Function.update_apply, hr, hk]
  have hcol (x : ℝ) (r : Fin n) :
      gaussianColumn 0 (V x) r = u r + if r = i then s*x else 0 := by
    change s * (∑ k, V x (0,r,k)) = s * (∑ k, V 0 (0,r,k)) + _
    simp_rw [hentry x r, Finset.sum_add_distrib, mul_add]
    by_cases hr : r = i <;> simp [hr]
  have hmean (x : ℝ) : avg (gaussianColumn 0 (V x)) = m + a*x := by
    simp only [avg, Programs.Measurable.winAvg, Fin.isLt, ite_true, hcol, Finset.sum_add_distrib,
      Finset.sum_ite_eq', mem_univ, ite_true, mul_add, a, m]
    ring
  have hsecond (x : ℝ) (r : Fin n) :
      secondColumn (V x) r =
        z r + s * (V x (0,r,i) * (u i+s*x) - V 0 (0,r,i)*u i) := by
    change s * (∑ k, V x (0,r,k) * gaussianColumn 0 (V x) k) =
      s * (∑ k, V 0 (0,r,k) * u k) + _
    have hrest :
        ∑ k ∈ Finset.univ.erase i, V x (0,r,k) * gaussianColumn 0 (V x) k =
          ∑ k ∈ Finset.univ.erase i, V 0 (0,r,k) * u k := by
      refine sum_congr rfl fun k hk => ?_
      have hki := (mem_erase.1 hk).1
      simp [hentry x r k, hcol, hki]
    rw [← Finset.sum_erase_add _ _ (mem_univ i), hrest, hcol x i, if_pos rfl,
      ← Finset.sum_erase_add univ (fun k => V 0 (0,r,k) * u k) (mem_univ i)]
    ring
  let b := z i - z j
  let c := s * (V 0 (0,i,i)*s + u i) - s * (V 0 (0,j,i)*s)
  let d := s^2
  have hz (x : ℝ) : secondColumn (V x) i - secondColumn (V x) j = b + c*x + d*x^2 := by
    rw [hsecond x i, hsecond x j, hentry x i i, hentry x j i]
    simp only [and_self, ite_true, hij.symm, false_and, ite_false, add_zero]
    dsimp [b,c,d]
    ring
  let p : Polynomial ℝ :=
    C (u i - u j + m*b) + C (s + m*c + a*b)*X +
      C (m*d + a*c)*X^2 + C (a*d)*X^3
  refine ⟨p, ?_, ?_⟩
  · have hc : p.coeff 3 = a*d := by
      norm_num only [p, Polynomial.coeff_add, Polynomial.coeff_C, Polynomial.coeff_C_mul_X,
        Polynomial.coeff_C_mul_X_pow, add_zero, zero_add, ite_true, ite_false]
    intro hp
    rw [hp, Polynomial.coeff_zero] at hc
    exact (mul_pos ha (sq_pos_of_pos hs)).ne' hc.symm
  · intro x
    change affineColumn (V x) i - affineColumn (V x) j = _
    unfold affineColumn
    rw [hcol x i, hcol x j, if_pos rfl, if_neg hij.symm, hmean]
    calc
      _ = u i - u j + s*x + (m+a*x) * (secondColumn (V x) i - secondColumn (V x) j) := by ring
      _ = _ := by rw [hz]; simp [p]; ring

/-- The second output has distinct entries with probability one. -/
lemma affineColumn_injective_ae (n : ℕ) :
    ∀ᵐ W ∂matsLaw 1 n, Function.Injective (affineColumn W) := by
  have h : ∀ᵐ W ∂matsLaw 1 n, ∀ i j, i ≠ j → affineColumn W i ≠ affineColumn W j := by
    apply ae_all_iff.2
    intro i
    apply ae_all_iff.2
    intro j
    by_cases hij : i = j
    · exact ae_of_all _ fun _ hh => (hh hij).elim
    have hμ : NullSingletonClass (gaussianReal 0 1) := nullSingletonClass_gaussianReal one_ne_zero
    filter_upwards [ae_ne_zero_of_polynomial_fibre (0,i,i) (gaussianReal 0 1)
      ((measurable_affineColumn i).sub (measurable_affineColumn j)) (affineColumn_diagonal_polynomial hij)]
      with W hW _
    exact sub_ne_zero.mp hW
  filter_upwards [h] with W hW i j hij
  exact not_ne_iff.mp fun hne => hW i j hne hij

/-- A constant vector and any nonconstant column span the three affine inputs. -/
lemma affine_three_rank {n : ℕ} {z : Row n} {a b : ℝ} (hb : b ≠ 0)
    (hnc : ∃ i j, z i ≠ z j) :
    Module.finrank ℝ (Submodule.span ℝ (Set.range ![(1 : Row n), 1+a • z,b • z])) = 2 := by
  obtain ⟨i,j,hij⟩ := hnc
  let f : Fin 2 → Row n := ![1,z]
  have h₁ : (1 : Row n) ≠ 0 := by
    intro he
    have h := congrFun he i
    norm_num at h
  have hli : LinearIndependent ℝ f := (LinearIndependent.pair_iff' h₁).2 fun r hr =>
    hij ((by simpa using (congrFun hr i).symm : z i = r).trans (by simpa using congrFun hr j))
  have hf₀ : (1 : Row n) ∈ Submodule.span ℝ (Set.range f) := Submodule.subset_span ⟨0,rfl⟩
  have hf₁ : z ∈ Submodule.span ℝ (Set.range f) := Submodule.subset_span ⟨1,rfl⟩
  have he : Submodule.span ℝ (Set.range ![(1 : Row n), 1+a • z,b • z]) =
      Submodule.span ℝ (Set.range f) := by
    apply le_antisymm
    · apply Submodule.span_le.2
      rintro _ ⟨k,rfl⟩
      fin_cases k
      · exact hf₀
      · exact Submodule.add_mem _ hf₀ (Submodule.smul_mem _ _ hf₁)
      · exact Submodule.smul_mem _ _ hf₁
    · apply Submodule.span_le.2
      rintro _ ⟨k,rfl⟩
      fin_cases k
      · exact Submodule.subset_span ⟨0,rfl⟩
      · have hz : b • z ∈ Submodule.span ℝ (Set.range ![(1 : Row n), 1+a • z,b • z]) :=
          Submodule.subset_span ⟨2,rfl⟩
        change z ∈ Submodule.span ℝ (Set.range ![(1 : Row n), 1+a • z,b • z])
        have hm := Submodule.smul_mem _ b⁻¹ hz
        rw [smul_smul, inv_mul_cancel₀ hb, one_smul] at hm
        exact hm
  rw [he, finrank_span_eq_card hli, Fintype.card_fin]

end TensorEngine.BorelFeedback
