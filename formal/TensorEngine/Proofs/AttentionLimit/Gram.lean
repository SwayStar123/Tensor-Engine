/- The limit row map of a linear-coefficient program (any `Numbering`, any `Spec` that is `Regular` and `WellOrdered`)
   at tag level: decomposition of a G-var, its directions, the Cholesky entries and the Gram of the inputs, all in terms
   of tags (positions are eliminated with `Classes`). -/
import Mathlib.Probability.Moments.Basic
import TensorEngine.Proofs.AttentionLimit.Classes
import TensorEngine.Proofs.AttentionLimit.RowEval

open MeasureTheory ProbabilityTheory Finset Filter Topology

noncomputable section

namespace TensorEngine.Programs.AttnNet.Gm

open Heads.Fz RE

variable {Tag : Type} [Fintype Tag] (N : Numbering Tag) {W : ℕ} (sp : Spec Tag W)

/-- The G-var row of the horizon stage. -/
abbrev ZRow (ζ : Fin (nIns N) → ℝ) : Fin (nIns N) → ℝ :=
  GenX.zG (pMat N sp) (pTr N sp) (fun _ => 1) (phiF N sp) (nIns N) (thF N sp (nIns N)) ζ

/-- The Cholesky entry of tags a, b at the horizon stage. -/
abbrev LA (a b : Tag) : ℝ := GenX.pg (thF N sp (nIns N)) 0 (N.idx a) (N.idx b)

/-- The direction of tag b (Gram-Schmidt direction of its input) at the horizon stage. -/
abbrev DA (b : Tag) (ζ : Fin (nIns N) → ℝ) : ℝ :=
  sg (GenX.stG (pMat N sp) (pTr N sp) (fun _ => 1) (phiF N sp) (nIns N) (thF N sp (nIns N)) ζ) 1 (N.idx b)

/-- The covariance of the coordinate of b with the whole input of a. -/
abbrev cxA (a b : Tag) : ℝ :=
  GenX.cxU (pMat N sp) (pTr N sp) (fun _ => 1) (phiF N sp) (pPsi N sp) (nIns N) (nIns N) (N.idx a) (N.idx b)

/-- The limit Gram of the inputs of two tags. -/
abbrev GamA (a b : Tag) : ℝ :=
  GenX.gramG (pMat N sp) (pTr N sp) (fun _ => 1) (phiF N sp) (nIns N) (thF N sp (nIns N)) (N.idx a) (N.idx b)

variable {N sp} (hR : Regular (N := N) sp)
include hR

/-- **The decomposition of a G-var at tag level.** -/
theorem ZA_decomp (a : Tag) (ζ : Fin (nIns N) → ℝ) :
    ZF N sp a ζ
      = (∑ b ∈ sameBefore N sp a, LA N sp a b * Xc (N := N) b ζ) + LA N sp a a * Xc (N := N) a ζ
        + ∑ b ∈ oppBefore N sp a, cxA N sp a b * DA N sp b ζ := by
  have h := GenX.zG_decomp (pMat N sp) (pTr N sp) (fun _ => 1) (phiF N sp) (pPsi N sp) (jointPL_phiF hR)
    (K := nIns N) (u := nIns N) le_rfl (N.lt_card a) (k := N.idx a) ζ
  rw [sameSum_eq N sp a (fun s => GenX.pg (thF N sp (nIns N)) 0 (N.idx a) s * eg ζ s)] at h
  rw [oppSum_eq N sp a (fun t => GenX.cxU _ _ _ _ _ _ _ (N.idx a) t * sg (GenX.stG _ _ _ _ _ _ ζ) 1 t)] at h
  exact h

/-- The Cholesky entries at the horizon stage are the Cholesky recursion of the limit Gram. -/
lemma LA_chol {s t : ℕ} (hs : s < nIns N) (ht : t ≤ s) :
    GenX.pg (thF N sp (nIns N)) 0 s t
      = cholRec (cls (pMat N sp) (pTr N sp))
        (GenX.gramG (pMat N sp) (pTr N sp) (fun _ => 1) (phiF N sp) (nIns N) (thF N sp (nIns N))) s t :=
  GenX.pg_star_chol (pMat N sp) (pTr N sp) (fun _ => 1) (pPsi N sp) (jointPL_phiF hR) hs ht

/-- The Cholesky off-diagonal entry. -/
theorem LA_off (a b : Tag) (hb : b ∈ sameBefore N sp a) :
    LA N sp a b = (GamA N sp a b - ∑ c ∈ sameBefore N sp b, LA N sp b c * LA N sp a c) / LA N sp b b := by
  have hb' := (Finset.mem_filter.1 hb).2
  have hsum : (∑ t : Fin (N.idx b), if cls (pMat N sp) (pTr N sp) t = cls (pMat N sp) (pTr N sp) (N.idx a) then
        cholRec (cls (pMat N sp) (pTr N sp))
          (GenX.gramG (pMat N sp) (pTr N sp) (fun _ => 1) (phiF N sp) (nIns N) (thF N sp (nIns N))) (N.idx b) t
        * cholRec (cls (pMat N sp) (pTr N sp))
          (GenX.gramG (pMat N sp) (pTr N sp) (fun _ => 1) (phiF N sp) (nIns N) (thF N sp (nIns N))) (N.idx a) t
        else 0)
      = ∑ c ∈ sameBefore N sp b, LA N sp b c * LA N sp a c := by
    rw [← hb'.2, sameSum_eq N sp b (fun t => cholRec (cls (pMat N sp) (pTr N sp))
      (GenX.gramG (pMat N sp) (pTr N sp) (fun _ => 1) (phiF N sp) (nIns N) (thF N sp (nIns N))) (N.idx b) t
      * cholRec (cls (pMat N sp) (pTr N sp))
        (GenX.gramG (pMat N sp) (pTr N sp) (fun _ => 1) (phiF N sp) (nIns N) (thF N sp (nIns N))) (N.idx a) t)]
    refine Finset.sum_congr rfl fun c hc => ?_
    have hc' := (Finset.mem_filter.1 hc).2
    unfold LA
    rw [LA_chol hR (N.lt_card b) hc'.1.le, LA_chol hR (N.lt_card a) (hc'.1.trans hb'.1).le]
  unfold LA GamA
  rw [LA_chol hR (N.lt_card a) hb'.1.le, LA_chol hR (N.lt_card b) le_rfl, cholRec_lt_same _ _ hb'.1 hb'.2, hsum]

/-- The Cholesky diagonal entry. -/
theorem LA_diag (a : Tag) :
    LA N sp a a = Real.sqrt (GamA N sp a a - ∑ c ∈ sameBefore N sp a, (LA N sp a c) ^ 2) := by
  unfold LA GamA
  rw [LA_chol hR (N.lt_card a) le_rfl, cholRec_diag]
  have hsum : (∑ t : Fin (N.idx a), if cls (pMat N sp) (pTr N sp) t = cls (pMat N sp) (pTr N sp) (N.idx a) then
        cholRec (cls (pMat N sp) (pTr N sp))
          (GenX.gramG (pMat N sp) (pTr N sp) (fun _ => 1) (phiF N sp) (nIns N) (thF N sp (nIns N))) (N.idx a) t ^ 2
        else 0)
      = ∑ c ∈ sameBefore N sp a, (GenX.pg (thF N sp (nIns N)) 0 (N.idx a) (N.idx c)) ^ 2 := by
    rw [sameSum_eq N sp a (fun t => cholRec (cls (pMat N sp) (pTr N sp))
      (GenX.gramG (pMat N sp) (pTr N sp) (fun _ => 1) (phiF N sp) (nIns N) (thF N sp (nIns N))) (N.idx a) t ^ 2)]
    refine Finset.sum_congr rfl fun c hc => ?_
    rw [LA_chol hR (N.lt_card a) (Finset.mem_filter.1 hc).2.1.le]
  rw [hsum]

variable (hW : WellOrdered N sp)
include hW

/-- **The direction recursion at tag level.** -/
theorem DA_eq (b : Tag) (ζ : Fin (nIns N) → ℝ) :
    DA N sp b ζ
      = GenX.pg (thF N sp (nIns N)) 3 (N.idx b) (N.idx b)
        * (sp.cst b (mstar N sp) + ∑ c, sp.inp b (mstar N sp) c * ZF N sp c ζ
          - ∑ v ∈ sameBefore N sp b, LA N sp b v * DA N sp v ζ) := by
  have h := GenX.sg_eq_lam_resU (pMat N sp) (pTr N sp) (fun _ => 1) (phiF N sp) (pPsi N sp) (jointPL_phiF hR)
    (K := nIns N) (u := nIns N) (s := N.idx b) (N.lt_card b) ζ
  unfold GenX.resU at h
  rw [inpM_eq hW b ζ, sameSum_eq N sp b (fun v => GenX.pg (thF N sp (nIns N)) 0 (N.idx b) v
    * sg (GenX.stG _ _ _ _ _ _ ζ) 1 v)] at h
  exact h

/-- The covariance of a coordinate with the input of a use (constant part zero). -/
theorem cxA_eq (a b : Tag) (hc : sp.cst a (mstar N sp) = 0) :
    cxA N sp a b = ∑ c, sp.inp a (mstar N sp) c * ∫ ζ, Xc (N := N) b ζ * ZF N sp c ζ ∂(stdPi (nIns N)) := by
  unfold cxA GenX.cxU
  have hpt : ∀ ζ : Fin (nIns N) → ℝ,
      eg ζ (N.idx b) * GenX.inpM (fun _ => 1) (phiF N sp) (thF N sp (nIns N)) (nIns N) (N.idx a) (ZRow N sp ζ)
      = ∑ c, sp.inp a (mstar N sp) c * (Xc (N := N) b ζ * ZF N sp c ζ) := by
    intro ζ
    rw [inpM_eq hW a ζ, hc, zero_add, Finset.mul_sum]
    refine Finset.sum_congr rfl fun c _ => ?_
    simp only [Xc]
    ring
  simp_rw [hpt]
  rw [integral_finsetSum _ fun c _ => ((GenX.integrable_mul_plx (plx_Xc (N := N) b) (plx_ZF hR hW c)).const_mul _)]
  refine Finset.sum_congr rfl fun c _ => ?_
  rw [integral_const_mul]

/-- The Gram of the inputs of two uses (constant parts zero) is the bilinear form of their input forms. -/
theorem GamA_eq (a b : Tag) (ha : sp.cst a (mstar N sp) = 0) (hb : sp.cst b (mstar N sp) = 0) :
    GamA N sp a b = bil N sp (sp.inp a (mstar N sp)) (sp.inp b (mstar N sp)) := by
  unfold GamA GenX.gramG
  have hpt : ∀ ζ : Fin (nIns N) → ℝ,
      GenX.inpM (fun _ => 1) (phiF N sp) (thF N sp (nIns N)) (nIns N) (N.idx a) (ZRow N sp ζ)
      * GenX.inpM (fun _ => 1) (phiF N sp) (thF N sp (nIns N)) (nIns N) (N.idx b) (ZRow N sp ζ)
      = (∑ c, sp.inp a (mstar N sp) c * ZF N sp c ζ) * (∑ c, sp.inp b (mstar N sp) c * ZF N sp c ζ) := by
    intro ζ
    rw [inpM_eq hW a ζ, inpM_eq hW b ζ, ha, hb, zero_add, zero_add]
  simp_rw [hpt]
  exact int_bil hR hW _ _

omit hR in
/-- The Gram of the input of a placeholder (constant input 1, no linear part) with itself is 1. -/
theorem GamA_ph (a : Tag) (hc : sp.cst a (mstar N sp) = 1) (hi : ∀ c, sp.inp a (mstar N sp) c = 0) :
    GamA N sp a a = 1 := by
  unfold GamA GenX.gramG
  have hpt : ∀ ζ : Fin (nIns N) → ℝ,
      GenX.inpM (fun _ => 1) (phiF N sp) (thF N sp (nIns N)) (nIns N) (N.idx a) (ZRow N sp ζ)
      * GenX.inpM (fun _ => 1) (phiF N sp) (thF N sp (nIns N)) (nIns N) (N.idx a) (ZRow N sp ζ) = 1 := by
    intro ζ
    rw [inpM_eq hW a ζ, hc]
    simp [hi]
  simp_rw [hpt]
  simp

end TensorEngine.Programs.AttnNet.Gm

end
