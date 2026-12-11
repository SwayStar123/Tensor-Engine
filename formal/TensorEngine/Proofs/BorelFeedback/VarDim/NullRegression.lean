import TensorEngine.Proofs.BorelFeedback.VarDim.Model
import TensorEngine.Proofs.Programs.Measurable.PopGS

open Finset MeasureTheory Filter
open scoped Classical Matrix

noncomputable section

namespace TensorEngine.BorelFeedback.VarDim

open Programs Programs.Measurable

variable {M k : ℕ} {mat : ℕ → Fin M} {tr : ℕ → Bool} {φ : (j : ℕ) → Row j → ℝ}
variable {σ τ : Fin (2*M) → ℝ} {μ ν : Measure (Row k)}

local notation "s₁" => (fun a => σ (cls mat tr a))
local notation "s₂" => (fun a => τ (cls mat tr a))

/-- In a single orientation block, changing class scales multiplies all inputs by one nonzero factor. -/
lemma inp_rescale_of_class {a : ℕ} {w : Fin (2*M)} (ha : a ≤ k) (hw : cls mat tr a = w)
    (hσ : σ w ≠ 0) (u : Row k) :
    inp s₂ φ k a u = (τ w / σ w) * inp s₁ φ k a u := by
  simp only [inp, dite_eq_left ha, hw, ← mul_assoc]
  rw [div_mul_cancel₀ _ hσ]

/-- An exact same-orientation combination transfers across equivalent laws and nonzero scales. -/
lemma inp_relation_change_measure {a : ℕ} (ha : a ≤ k) (J : Finset ℕ)
    (hJ : ∀ j ∈ J, j ≤ k ∧ cls mat tr j = cls mat tr a) (hσ : σ (cls mat tr a) ≠ 0)
    (hν : ν ≪ μ) (b : ℕ → ℝ)
    (h : ∀ᵐ u ∂μ, inp s₁ φ k a u = ∑ j ∈ J, b j * inp s₁ φ k j u) :
    ∀ᵐ u ∂ν, inp s₂ φ k a u = ∑ j ∈ J, b j * inp s₂ φ k j u := by
  filter_upwards [hν.ae_le h] with u hu
  rw [inp_rescale_of_class (σ := σ) (τ := τ) ha rfl hσ, hu, Finset.mul_sum]
  refine Finset.sum_congr rfl fun j hj => ?_
  rw [inp_rescale_of_class (σ := σ) (τ := τ) (hJ j hj).1 (hJ j hj).2 hσ]
  ring

/-- Zero diagonal Cholesky pivots are preserved by same-class rescaling with absolutely continuous data. -/
lemma zero_pivot_change_measure {a : ℕ} (ha : a < k)
    (hm : ∀ j, MemLp (inp s₁ φ k j) 2 μ) (hn : ∀ j, MemLp (inp s₂ φ k j) 2 ν)
    (hσ : σ (cls mat tr a) ≠ 0) (hν : ν ≪ μ)
    (h : cholRec (cls mat tr) (popGram s₁ φ μ) a a = 0) :
    cholRec (cls mat tr) (popGram s₂ φ ν) a a = 0 := by
  let J := (retained mat tr s₁ φ μ (cls mat tr a)).filter (· < a)
  let b := solveMat (popGram s₁ φ μ) J (fun j => popGram s₁ φ μ j a)
  have hJ (j : ℕ) (hj : j ∈ J) : j < a ∧ cls mat tr j = cls mat tr a := by
    exact ⟨(Finset.mem_filter.1 hj).2, (mem_retained_iff.1 (Finset.mem_filter.1 hj).1).2.1⟩
  have he := inp_relation_change_measure (τ := τ) ha.le J
    (fun j hj => ⟨((hJ j hj).1.trans ha).le, (hJ j hj).2⟩) hσ hν b
    (inp_ae_eq_of_pivot_zero hm ha h)
  let X := inpL2 hn
  have hlin : X a = ∑ j ∈ J, b j • X j := by
    apply Lp.ext
    filter_upwards [(hn a).coeFn_toLp, coeFn_sum_smul J b X, he,
      ae_all_iff.2 (fun j => (hn j).coeFn_toLp)] with u h₁ h₂ h₃ h₄
    change (hn a).toLp _ u = _
    rw [h₁, h₂, h₃]
    exact Finset.sum_congr rfl fun j _ => congrArg (b j * ·) (h₄ j).symm
  have hspan : X a ∈ Submodule.span ℝ (X '' (J : Set ℕ)) := by
    rw [hlin]
    exact Submodule.sum_mem _ fun j hj =>
      Submodule.smul_mem _ _ (Submodule.subset_span ⟨j, hj, rfl⟩)
  have hz := pivot_zero_of_mem_span (X := X) (c := cls mat tr)
    (fun j hj => hJ j hj) hspan
  rwa [gramB_inpL2 hn] at hz

/-- Coefficients of an exact relation on a retained basis are its normal-equation coefficients. -/
lemma exact_coefficients_of_ae_of_unit {s : ℕ → ℝ} (ν : Measure (Row k)) (J : Finset ℕ)
    (hd : IsUnit (gramMat (popGram s φ ν) J).det) (hL : ∀ j, MemLp (inp s φ k j) 2 ν)
    (b : ℕ → ℝ) (h : ∀ᵐ u ∂ν, inp s φ k k u = ∑ j ∈ J, b j * inp s φ k j u) :
    ∀ j ∈ J, b j = solveMat (popGram s φ ν) J (fun i => popGram s φ ν i k) j := by
  let Γ := popGram s φ ν
  let G := gramMat Γ J
  have hm : G *ᵥ (fun j : J => b j) = fun i : J => Γ i k := by
    funext i
    change (∑ j : J, Γ i j * b j) = Γ i k
    rw [Finset.sum_coe_sort J (fun j => Γ i j * b j)]
    let f (j : ℕ) (u : Row k) := b j * (inp s φ k i u * inp s φ k j u)
    have hfi (j : ℕ) (_ : j ∈ J) : Integrable (f j) ν :=
      ((hL i).integrable_mul (hL j)).const_mul _
    have hf (j : ℕ) : Γ i j * b j = ∫ u, f j u ∂ν := by
      rw [integral_const_mul]
      exact mul_comm _ _
    simp_rw [hf]
    rw [← integral_finsetSum _ hfi]
    refine integral_congr_ae (g := fun u => inp s φ k i u * inp s φ k k u) ?_
    filter_upwards [h] with u hu
    rw [hu, Finset.mul_sum]
    exact Finset.sum_congr rfl fun _ _ => by dsimp [f]; ring
  have hx := congrArg (fun x => G⁻¹ *ᵥ x) hm
  rw [Matrix.mulVec_mulVec, Matrix.nonsing_inv_mul _ (show IsUnit G.det from hd), Matrix.one_mulVec] at hx
  intro j hj
  simpa only [solveMat, dite_eq_left hj] using congrFun hx ⟨j,hj⟩

/-- Coefficients of an exact relation on a retained basis are its normal-equation coefficients. -/
lemma exact_coefficients_of_ae {s : ℕ → ℝ} (ν : Measure (Row k)) (J : Finset ℕ)
    {w : Fin (2*M)} (hJ : J ⊆ retained mat tr s φ ν w) (hL : ∀ j, MemLp (inp s φ k j) 2 ν)
    (b : ℕ → ℝ) (h : ∀ᵐ u ∂ν, inp s φ k k u = ∑ j ∈ J, b j * inp s φ k j u) :
    ∀ j ∈ J, b j = solveMat (popGram s φ ν) J (fun i => popGram s φ ν i k) j :=
  exact_coefficients_of_ae_of_unit ν J (isUnit_det_gramMat_retained hL hJ) hL b h

end TensorEngine.BorelFeedback.VarDim
