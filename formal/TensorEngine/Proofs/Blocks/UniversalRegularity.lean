/- Smoothness of rectangular block programs under the exact square-block embedding. -/
import TensorEngine.Proofs.Blocks.PL
import TensorEngine.Proofs.Programs.Univ.Apriori.PolyOps

open MeasureTheory ProbabilityTheory
open scoped ContDiff

noncomputable section

namespace TensorEngine.Blocks

open Programs Programs.GenX Programs.Univ

/-- Polynomial bounds on all derivatives are preserved by a fixed linear change of coordinates. -/
lemma polySmooth_comp_linear {a b : ℕ} {f : (Fin a → ℝ) → ℝ} (hf : PolySmooth f)
    (A : (Fin b → ℝ) →L[ℝ] (Fin a → ℝ)) : PolySmooth (fun u => f (A u)) := by
  refine ⟨hf.1.comp A.contDiff, fun r => ?_⟩
  obtain ⟨C, p, hC⟩ := hf.2 r
  let c : ℝ := 1 + ‖A‖
  have hc : 0 ≤ c := by dsimp [c]; positivity
  refine ⟨|C| * c ^ p * ‖A‖ ^ r, p, fun u => ?_⟩
  have hbound : 1 + ‖A u‖ ≤ c * (1 + ‖u‖) := by
    have := A.le_opNorm u
    dsimp [c]
    nlinarith [norm_nonneg u, norm_nonneg A]
  have hcomp := A.iteratedFDeriv_comp_right hf.1 u (i := r) (by simp)
  calc ‖iteratedFDeriv ℝ r (fun u => f (A u)) u‖
      = ‖(iteratedFDeriv ℝ r f (A u)).compContinuousLinearMap fun _ => A‖ := hcomp ▸ rfl
    _ ≤ ‖iteratedFDeriv ℝ r f (A u)‖ * ∏ _ : Fin r, ‖A‖ :=
        ContinuousMultilinearMap.norm_compContinuousLinearMap_le _ _
    _ = ‖iteratedFDeriv ℝ r f (A u)‖ * ‖A‖ ^ r := by simp
    _ ≤ (|C| * (c * (1 + ‖u‖)) ^ p) * ‖A‖ ^ r := by
        gcongr
        exact (hC (A u)).trans (by
          gcongr
          exact le_abs_self C)
    _ = (|C| * c ^ p * ‖A‖ ^ r) * (1 + ‖u‖) ^ p := by
        rw [mul_pow]
        ring

/-- A padded coordinate projection as a continuous linear map. -/
def rdLinear (N e : ℕ) : (Fin N → ℝ) →L[ℝ] ℝ :=
  if h : e < N then ContinuousLinearMap.proj ⟨e, h⟩ else 0

@[simp] lemma rdLinear_apply (N e : ℕ) (u : Fin N → ℝ) : rdLinear N e u = rd u e := by
  simp only [rdLinear, rd]
  split_ifs <;> rfl

/-- Flatten the assembled block history, a fixed linear map for every embedded instruction. -/
def asmInputLinear (D k a : ℕ) : (Fin a → ℝ) →L[ℝ] (Fin (k * D) → ℝ) :=
  ContinuousLinearMap.pi fun q => ∑ b : Fin D,
    rdLinear a ((finProdFinEquiv.symm q).1 * (D * D) + ((b : ℕ) + D * (finProdFinEquiv.symm q).2))

lemma asmInputLinear_apply {D k a : ℕ} (u : Fin a → ℝ) (t : Fin k) (b : Fin D) :
    asmInputLinear D k a u (finProdFinEquiv (t, b)) = asmRow D u t b := by
  simp only [asmInputLinear, ContinuousLinearMap.pi_apply, ContinuousLinearMap.sum_apply,
    Equiv.symm_apply_apply, rdLinear_apply, asmRow]

variable {D : ℕ} (S : Spec D)

/-- Each input channel is smooth with polynomially bounded derivatives in its block history.
    Used with `BlockMomentFree`; no regularity is imposed on unused moment arguments here. -/
def BlockPolySmooth : Prop := ∀ k (b : Fin D),
  PolySmooth (blockFlat (fun u : Fin k → Fin D → ℝ => S.Φ k 0 u b))

lemma polySmooth_eφ (h : BlockPolySmooth S) (a : ℕ) : PolySmooth (fun u => eφ S a 0 u) := by
  by_cases hv : (S.sub a).1.val < S.outD (a / (D * D)) ∧ (S.sub a).2.val < S.inD (a / (D * D))
  · have hp := polySmooth_comp_linear (h (a / (D * D)) (S.sub a).2)
      (asmInputLinear D (a / (D * D)) a)
    convert hp using 1
    funext u
    simp only [eφ, ite_eq_left hv, blockFlat, asmInputLinear_apply]
    congr 2
    funext t
    simp [mrect, rd]
  · simpa only [eφ, ite_eq_right hv] using (polySmooth_const (k := a) 0)

end TensorEngine.Blocks
