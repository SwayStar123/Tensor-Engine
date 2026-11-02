/- Deterministic covariance limits of random positive semidefinite matrices remain positive
   semidefinite, including singular limits. -/
import TensorEngine.Proofs.Blocks.GaussRows
import TensorEngine.Proofs.Programs.Plumbing

open MeasureTheory Matrix

noncomputable section

namespace TensorEngine.CLT

open Programs

/-- Entrywise convergence in probability preserves positive semidefiniteness. -/
theorem posSemidef_of_cvp {Ω : ℕ → Type*} [∀ n, MeasurableSpace (Ω n)]
    {μ : ∀ n, Measure (Ω n)} [∀ n, IsProbabilityMeasure (μ n)]
    {β : Type*} [Fintype β] {G : ∀ n, Ω n → Matrix β β ℝ} {K : Matrix β β ℝ}
    (hG : ∀ n ω, (G n ω).PosSemidef)
    (hlim : ∀ a b, CvP μ (fun n ω => G n ω a b) (K a b)) : K.PosSemidef := by
  rw [posSemidef_iff_dotProduct_mulVec]
  have hsymm : ∀ n ω a b, G n ω a b = G n ω b a := by
    intro n ω a b
    simpa only [star_trivial] using (hG n ω).isHermitian.apply b a
  refine ⟨?_, fun x => ?_⟩
  · ext a b
    simp only [conjTranspose_apply, star_trivial]
    have h1 := ((hlim a b).sub (hlim b a)).nonneg (fun n ω => by
      rw [hsymm n ω a b]
      simp)
    have h2 := ((hlim b a).sub (hlim a b)).nonneg (fun n ω => by
      rw [hsymm n ω b a]
      simp)
    linarith
  · have hq : CvP μ (fun n ω => star x ⬝ᵥ (G n ω *ᵥ x)) (star x ⬝ᵥ (K *ᵥ x)) := by
      simp only [dotProduct, mulVec]
      exact CvP.finset_sum _ fun a _ => (CvP.const _).mul
        (CvP.finset_sum _ fun b _ => (hlim a b).mul (CvP.const _))
    exact hq.nonneg fun n ω => (hG n ω).dotProduct_mulVec_nonneg x

/-- Empirical Gram limits are valid covariance matrices without a separate rank hypothesis. -/
theorem gram_limit_posSemidef {Ω : ℕ → Type*} [∀ n, MeasurableSpace (Ω n)]
    {μ : ∀ n, Measure (Ω n)} [∀ n, IsProbabilityMeasure (μ n)]
    {β : Type*} [Fintype β] [DecidableEq β]
    {α : ℕ → Type*} [∀ n, Fintype (α n)] [∀ n, DecidableEq (α n)]
    (A : ∀ n, Ω n → Matrix β (α n) ℝ) {K : Matrix β β ℝ}
    (hlim : ∀ a b, CvP μ (fun n ω => (A n ω * (A n ω).transpose) a b) (K a b)) :
    K.PosSemidef :=
  posSemidef_of_cvp (fun n ω => Blocks.posSemidef_mul_transpose (A n ω)) hlim

#print axioms posSemidef_of_cvp
#print axioms gram_limit_posSemidef

end TensorEngine.CLT
