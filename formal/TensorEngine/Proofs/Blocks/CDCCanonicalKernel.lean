/- The CDC Gaussian kernel expressed through the same canonical limit as the master theorem. -/
import TensorEngine.Proofs.Blocks.CDCMaster

open MeasureTheory ProbabilityTheory Finset

noncomputable section

namespace TensorEngine.Blocks.CDC

open Programs Programs.GenX

variable {C : Type} [DecidableEq C] {D : ℕ} (S : Spec C D)

/-- The scalar input Gram is an expectation under the canonical class history. -/
theorem inputCov_eq_canonical (hPL : BlockPL S.blocks) (hMF : BlockMomentFree S.blocks)
    {K : ℕ} (k l : Fin K) :
    inputCov S k l k.isLt.le l.isLt.le =
      ∫ ξ, inputTest S k k.isLt.le (canonicalClassRow S hPL K (S.inputClass k) ξ) *
        inputTest S l l.isLt.le (canonicalClassRow S hPL K (S.inputClass k) ξ)
        ∂stdPi (K * (D * D)) :=
  classLimit_eq_canonical S hPL hMF K (S.inputClass k) _
    ((inputTest_pl S hPL hMF k k.isLt.le).mul (inputTest_pl S hPL hMF l l.isLt.le))

/-- The Gaussian covariance recursion uses its own canonical limit law, including at zero pivots. -/
theorem blockHat_kernel_canonical (hPL : BlockPL S.blocks) (hMF : BlockMomentFree S.blocks)
    {K : ℕ} (k l : Fin K) (a c : Fin D)
    (ha : a.val < S.blocks.outD k) (hc : c.val < S.blocks.outD l) :
    (∫ ξ, blockHat S k a ξ * blockHat S l c ξ ∂stdPi (K * (D * D))) =
      if cls S.mat S.tr k = cls S.mat S.tr l ∧ a = c then
        ((S.size (S.inputClass k) : ℝ) / S.size (S.source (S.mat k))) *
          ∫ ξ, inputTest S k k.isLt.le (canonicalClassRow S hPL K (S.inputClass k) ξ) *
            inputTest S l l.isLt.le (canonicalClassRow S hPL K (S.inputClass k) ξ)
            ∂stdPi (K * (D * D))
      else 0 := by
  rw [blockHat_kernel S hPL hMF k l a c ha hc, inputCov_eq_canonical S hPL hMF k l]

#print axioms inputCov_eq_canonical
#print axioms blockHat_kernel_canonical

end TensorEngine.Blocks.CDC
