/- The iterated Gaussian integral of a pseudo-Lipschitz function of any weighted sum of the coordinates is the
   Gaussian average at variance Σ a_j² v_j (`ResidualLimit.gaussIter_strmL` is the case a = `cf c`). -/
import TensorEngine.Proofs.ResidualLimit.Gauss

open MeasureTheory ProbabilityTheory

noncomputable section

namespace TensorEngine.Rates

open Limits Programs.ResNet

/-- `gaussIter m v (f ∘ (a·)) = E f(√(Σ a_j² v_j) Z)` for f pseudo-Lipschitz. -/
theorem gaussIter_wsum : ∀ (m : ℕ) (a : Fin m → ℝ) (f : ℝ → ℝ) (La : ℝ) (p : ℕ), 0 ≤ La → PL1 f La p →
    ∀ v : Fin m → NNReal,
      gaussIter m v (fun u => f (∑ j, a j * u j)) = gaussAvg f (∑ j, a j ^ 2 * (v j : ℝ)).toNNReal
  | 0 => by
      intro a f La p _ _ v
      simp [gaussIter, gaussAvg, gaussianReal_zero_var]
  | m + 1 => by
      intro a f La p hL hf v
      obtain ⟨L', hL', hg⟩ := hf.cond hL (a (Fin.last m)) (v (Fin.last m))
      have h1 : (fun u : Fin m → ℝ => ∫ z, f (∑ j, a j * (Fin.snoc (α := fun _ => ℝ) u z : Fin (m + 1) → ℝ) j)
          ∂(gaussianReal 0 (v (Fin.last m))))
          = fun u => (fun x => ∫ z, f (x + a (Fin.last m) * z) ∂(gaussianReal 0 (v (Fin.last m))))
              (∑ j, a j.castSucc * u j) := by
        funext u
        simp only [Fin.sum_univ_castSucc, Fin.snoc_castSucc, Fin.snoc_last]
      have hq : (∑ j, a j ^ 2 * (v j : ℝ)).toNNReal
          = (∑ j : Fin m, a j.castSucc ^ 2 * (Fin.init v j : ℝ)).toNNReal
            + NNReal.mk (a (Fin.last m) ^ 2) (sq_nonneg _) * v (Fin.last m) := by
        rw [Fin.sum_univ_castSucc]
        apply NNReal.eq
        have h2 : 0 ≤ ∑ j : Fin m, a j.castSucc ^ 2 * (v j.castSucc : ℝ) :=
          Finset.sum_nonneg fun j _ => mul_nonneg (sq_nonneg _) (v _).2
        have h3 : 0 ≤ a (Fin.last m) ^ 2 * (v (Fin.last m) : ℝ) := mul_nonneg (sq_nonneg _) (v _).2
        rw [NNReal.coe_add, NNReal.coe_mul, NNReal.coe_mk, Real.coe_toNNReal _ (add_nonneg h2 h3)]
        exact congrArg (· + _) (Real.coe_toNNReal _ h2).symm
      show gaussIter m (Fin.init v) (fun u => ∫ z, f (∑ j, a j * (Fin.snoc (α := fun _ => ℝ) u z : Fin (m + 1) → ℝ) j)
        ∂(gaussianReal 0 (v (Fin.last m)))) = _
      rw [h1, gaussIter_wsum m (fun j => a j.castSucc) _ L' p hL' hg (Fin.init v), hq]
      exact integral_conv_gauss hL hf _ _ _

end TensorEngine.Rates
