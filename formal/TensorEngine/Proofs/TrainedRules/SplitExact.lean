/- The propagation split is exact for the canonical built part (claims.PROPAGATION_SPLIT, `CANONICAL_BUILT_PART`).

   For a p x m matrix Z of independent standard Gaussians, b = k Z^T v (v fixed) and e independent of Z, mean zero, in L^2,
   in expected mean squares over the coordinates (`transpose_reuse_mixed` at s = 1, mu4 = 3):
       E ms(b + e) = E ms(b) + E ms(e),  so E ms(b) <= E ms(b + e): the built share's base is at most 1;
       E ms(z) = k^2 ((1 + 1/m) (m^2/p) E ms(b) + m E ms(b + e)),  z = `Ops.linear` k Z (b + e):
   the coherent term with constant 1 + 1/m in [1, 2] and the CLT term with constant 1. -/
import Mathlib.Probability.Distributions.Gaussian.Real
import TensorEngine.Proofs.Limits.Gaussian
import TensorEngine.Proofs.TrainedRules.GaussFields
import TensorEngine.Proofs.TrainedRules.SplitTight

set_option linter.unusedSectionVars false

open MeasureTheory ProbabilityTheory

namespace TensorEngine.Rules.Trained

variable {Ω : Type} [MeasureSpace Ω] [IsProbabilityMeasure (volume : Measure Ω)]

theorem integral_pow_four_of_stdGauss {X : Ω → ℝ} (h : HasLaw X (gaussianReal 0 1)) : ∫ ω, (X ω) ^ 4 = 3 := by
  have h1 : ∫ ω, (X ω) ^ 4 = ∫ x : ℝ, x ^ 4 ∂(gaussianReal 0 1) :=
    h.integral_comp (f := fun x : ℝ => x ^ 4) (by fun_prop)
  rw [h1, Limits.integral_pow_four_gaussianReal]
  norm_num

theorem propagation_split_exact {m p : ℕ} (hm : 0 < m) (hp : 0 < p) (k : ℝ) (Z : Fin p → Fin m → Ω → ℝ)
    (hZind : iIndepFun (fun q : Fin p × Fin m => Z q.1 q.2)) (hZlaw : ∀ i j, HasLaw (Z i j) (gaussianReal 0 1))
    (v : Fin p → ℝ) (e : Fin m → Ω → ℝ) (he : ∀ j, MemLp (e j) 2)
    (hind : IndepFun (fun ω (q : Fin p × Fin m) => Z q.1 q.2 ω) (fun ω j => e j ω))
    (hemean : ∀ j, ∫ ω, e j ω = 0) :
    (∑ j, ∫ ω, (Ops.linearT k (fun i' j' => Z i' j' ω) v j + e j ω) ^ 2) / m
        = (∑ j, ∫ ω, (Ops.linearT k (fun i' j' => Z i' j' ω) v j) ^ 2) / m + (∑ j, ∫ ω, (e j ω) ^ 2) / m ∧
    (∑ j, ∫ ω, (Ops.linearT k (fun i' j' => Z i' j' ω) v j) ^ 2) / m
        ≤ (∑ j, ∫ ω, (Ops.linearT k (fun i' j' => Z i' j' ω) v j + e j ω) ^ 2) / m ∧
    (∑ i, ∫ ω, (Ops.linear k (fun i' j => Z i' j ω)
          (fun j => Ops.linearT k (fun i' j' => Z i' j' ω) v j + e j ω) i) ^ 2) / p
      = k ^ 2 * ((1 + 1 / (m : ℝ)) * ((m : ℝ) ^ 2 / p)
            * ((∑ j, ∫ ω, (Ops.linearT k (fun i' j' => Z i' j' ω) v j) ^ 2) / m)
          + (m : ℝ) * ((∑ j, ∫ ω, (Ops.linearT k (fun i' j' => Z i' j' ω) v j + e j ω) ^ 2) / m)) := by
  have hW4 : ∀ i j, MemLp (Z i j) 4 := fun i j => (hZlaw i j).memLp (memLp_id_gaussianReal' 4 (by norm_num))
  have hmean : ∀ i j, ∫ ω, Z i j ω = 0 := fun i j => integral_of_stdGauss (hZlaw i j)
  have hvar : ∀ i j, ∫ ω, (Z i j ω) ^ 2 = 1 ^ 2 := fun i j => by rw [integral_sq_of_stdGauss (hZlaw i j)]; norm_num
  have h4 : ∀ i j, ∫ ω, (Z i j ω) ^ 4 = 3 := fun i j => integral_pow_four_of_stdGauss (hZlaw i j)
  have hmix := transpose_reuse_mixed_identity_holds m p k 1 3 Z v e hW4 hZind hmean hvar h4 he hind hemean
  have hb := (propagation_split_tight m p k 1 3 Z v e hW4 hZind hmean hvar h4 (by norm_num) he hind hemean).1
  have hE : 0 ≤ ∑ j, ∫ ω, (e j ω) ^ 2 := Finset.sum_nonneg fun j _ => integral_nonneg fun ω => sq_nonneg _
  have hm' : (0 : ℝ) < m := by exact_mod_cast hm
  have hp' : (0 : ℝ) < p := by exact_mod_cast hp
  rw [hmix.1, hmix.2, hb]
  refine ⟨by ring, by gcongr; linarith, ?_⟩
  field_simp
  ring

end TensorEngine.Rules.Trained
