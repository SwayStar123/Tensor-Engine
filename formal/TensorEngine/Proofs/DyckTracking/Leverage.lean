/- P484 (49)-(50): the leverage of the fitted projection from the empirical fourth moment and Gram value. -/
import TensorEngine.Proofs.DyckTracking.Coefficients

open Finset Real
open scoped Classical

noncomputable section

namespace TensorEngine.DyckTracking

open BorelFeedback BorelFeedback.VarDim Programs Programs.Measurable VardimReal VardimReal.Forward

variable {C : Type} [Fintype C] [DecidableEq C] [Nonempty C] {M K k t : ℕ} {R : ℝ} {U : Usage C M}
  {x : Sample U K R k} {l E : ℝ}
local notation "outC" => U.skeleton.outputClass k
local notation "nW" => (width x.i outC : ℝ)

/-- Every diagonal entry is at most `√E / (l √n)`, deterministically. -/
lemma proj_diag_le (hl : 0 < l) (hD : l ≤ empiricalD x t)
    (hE : emp x outC (fun u => (feature U k t u ^ 2)^2) ≤ E)
    (j : Fin (width x.i outC)) :
    proj x t j j ≤ √E / (l * √(width x.i outC)) := by
  have hn := width_pos x.i outC
  have hz : (feature U k t (rows x (Fin.castLE (le_outerWidth _ _) j)) ^ 2)^2 ≤ nW * E := by
    unfold emp at hE
    rw [winAvg_eq (le_outerWidth _ _), inv_mul_le_iff₀ hn] at hE
    exact (single_le_sum (f := fun i : Fin (width x.i outC) =>
      (feature U k t (rows x (Fin.castLE (le_outerWidth _ _) i)) ^ 2)^2) (fun _ _ => sq_nonneg _)
      (mem_univ j)).trans hE
  rw [proj_D]
  set z := feature U k t (rows x (Fin.castLE (le_outerWidth _ _) j))
  have hs : 0 < √nW := sqrt_pos.mpr hn
  have hsq : z ^ 2 ≤ √nW * √E := by
    rw [← sqrt_mul hn.le]
    exact le_sqrt_of_sq_le (by simpa using hz)
  rw [div_le_div_iff₀ (mul_pos hn (hl.trans_le hD)) (mul_pos hl hs)]
  have h2 : √nW * √nW = nW := mul_self_sqrt hn.le
  calc z ^ 2 * (l * √nW)
      ≤ (√nW * √E) * (l * √nW) := mul_le_mul_of_nonneg_right hsq (by positivity)
    _ = √E * l * (√nW * √nW) := by ring
    _ = √E * (nW * l) := by
        rw [h2]
        ring
    _ ≤ √E * (nW * empiricalD x t) :=
        mul_le_mul_of_nonneg_left (mul_le_mul_of_nonneg_left hD hn.le) (sqrt_nonneg _)

/-- Leverage at most one half once the output width is large enough (P484 (50)). -/
lemma proj_half_of (hl : 0 < l) (hD : l ≤ empiricalD x t)
    (hE : emp x outC (fun u => (feature U k t u ^ 2)^2) ≤ E)
    (hw : 4 * E ≤ l ^ 2 * width x.i outC) (j) : proj x t j j ≤ 1/2 := by
  refine (proj_diag_le hl hD hE j).trans ?_
  have hn := width_pos x.i outC
  have hs : 0 < √nW := sqrt_pos.mpr hn
  rw [div_le_iff₀ (mul_pos hl hs)]
  have : √E ≤ √((l ^ 2 * width x.i outC) / 4) :=
    sqrt_le_sqrt (by linarith)
  rw [sqrt_div' _ (by norm_num), sqrt_mul (sq_nonneg l), sqrt_sq hl.le] at this
  have h4 : √(4 : ℝ) = 2 := by
    rw [show (4 : ℝ) = 2^2 by norm_num, sqrt_sq (by norm_num)]
  rw [h4] at this
  linarith

end TensorEngine.DyckTracking
