/- The limit row map of the attention program at tag level: decomposition of a G-var, its directions, the Cholesky
   entries and the Gram of the inputs, all in terms of tags (positions are eliminated with `Pos`). -/
import Mathlib.Analysis.Real.Sqrt
import Mathlib.MeasureTheory.Integral.Bochner.Basic
import Mathlib.Probability.Moments.Basic
import Mathlib.Algebra.BigOperators.Ring.Finset
import TensorEngine.Proofs.AttentionLimit.FormsPl
import TensorEngine.Proofs.AttentionLimit.Pos
import TensorEngine.Proofs.AttentionLimit.RowEval

open MeasureTheory ProbabilityTheory Finset Filter Topology

noncomputable section

namespace TensorEngine.Programs.AttnNet.Gm

open Heads.Fz RE

section Gen

variable {S d T : ℕ} (x : Fin S → Fin d → ℝ) (η : ℝ) (dl : Fin S → ℝ → ℝ)

abbrev NN : Numbering (Tag S d T) := numbering S d T
abbrev KK : ℕ := nIns (numbering S d T)

/-- The G-var of tag a on the horizon stage. -/
abbrev ZA (a : Tag S d T) : (Fin (nIns (numbering S d T)) → ℝ) → ℝ := ZF (numbering S d T) (attnSpec x η dl) a

/-- The G-var row of the horizon stage. -/
abbrev ZRow (ζ : Fin (nIns (numbering S d T)) → ℝ) : Fin (nIns (numbering S d T)) → ℝ :=
  GenX.zG (pMat (numbering S d T) (attnSpec x η dl)) (pTr (numbering S d T) (attnSpec x η dl)) (fun _ => 1)
    (phiF (numbering S d T) (attnSpec x η dl)) (nIns (numbering S d T))
    (thF (numbering S d T) (attnSpec x η dl) (nIns (numbering S d T))) ζ

/-- The row-map state (G-var and direction) of the horizon stage. -/
abbrev SRow (ζ : Fin (nIns (numbering S d T)) → ℝ) : Fin (nIns (numbering S d T)) → Fin 2 → ℝ :=
  GenX.stG (pMat (numbering S d T) (attnSpec x η dl)) (pTr (numbering S d T) (attnSpec x η dl)) (fun _ => 1)
    (phiF (numbering S d T) (attnSpec x η dl)) (nIns (numbering S d T))
    (thF (numbering S d T) (attnSpec x η dl) (nIns (numbering S d T))) ζ

/-- The limit Cholesky entry L_ab. -/
abbrev LA (a b : Tag S d T) : ℝ :=
  GenX.pg (thF (numbering S d T) (attnSpec x η dl) (nIns (numbering S d T))) 0 ((numbering S d T).idx a)
    ((numbering S d T).idx b)

/-- The direction of tag b (Gram-Schmidt direction of its input) at the horizon stage. -/
abbrev DA (b : Tag S d T) (ζ : Fin (nIns (numbering S d T)) → ℝ) : ℝ :=
  sg (GenX.stG (pMat (numbering S d T) (attnSpec x η dl)) (pTr (numbering S d T) (attnSpec x η dl)) (fun _ => 1)
    (phiF (numbering S d T) (attnSpec x η dl)) (nIns (numbering S d T))
    (thF (numbering S d T) (attnSpec x η dl) (nIns (numbering S d T))) ζ) 1 ((numbering S d T).idx b)

/-- The covariance of the coordinate of b with the whole input of a. -/
abbrev cxA (a b : Tag S d T) : ℝ :=
  GenX.cxU (pMat (numbering S d T) (attnSpec x η dl)) (pTr (numbering S d T) (attnSpec x η dl)) (fun _ => 1)
    (phiF (numbering S d T) (attnSpec x η dl)) (pPsi (numbering S d T) (attnSpec x η dl))
    (nIns (numbering S d T)) (nIns (numbering S d T)) ((numbering S d T).idx a) ((numbering S d T).idx b)

/-- The limit Gram of the inputs of two tags. -/
abbrev GamA (a b : Tag S d T) : ℝ :=
  GenX.gramG (pMat (numbering S d T) (attnSpec x η dl)) (pTr (numbering S d T) (attnSpec x η dl)) (fun _ => 1)
    (phiF (numbering S d T) (attnSpec x η dl)) (nIns (numbering S d T))
    (thF (numbering S d T) (attnSpec x η dl) (nIns (numbering S d T))) ((numbering S d T).idx a)
    ((numbering S d T).idx b)

variable (hl : ∀ p, GenX.Lip (dl p))
include hl

lemma hR_A : Regular (N := numbering S d T) (attnSpec x η dl) := attn_regular hl x
omit hl in
lemma hW_A : WellOrdered (numbering S d T) (attnSpec x η dl) := attn_wellOrdered x

/-- **The decomposition of a G-var at tag level.** -/
theorem ZA_decomp (a : Tag S d T) (ζ : Fin (nIns (numbering S d T)) → ℝ) :
    ZA x η dl a ζ
      = (∑ b ∈ sameBefore x η dl a, LA x η dl a b * Xc (N := numbering S d T) b ζ)
        + LA x η dl a a * Xc (N := numbering S d T) a ζ
        + ∑ b ∈ oppBefore x η dl a, cxA x η dl a b * DA x η dl b ζ := by
  have hφ := jointPL_phiF (hR_A (T := T) x η dl hl)
  have h := GenX.zG_decomp (pMat (numbering S d T) (attnSpec x η dl)) (pTr (numbering S d T) (attnSpec x η dl))
    (fun _ => 1) (phiF (numbering S d T) (attnSpec x η dl)) (pPsi (numbering S d T) (attnSpec x η dl)) hφ
    (K := nIns (numbering S d T)) (u := nIns (numbering S d T)) le_rfl ((numbering S d T).lt_card a)
    (k := (numbering S d T).idx a) ζ
  rw [sameSum_eq x η dl a (fun s => GenX.pg (thF (numbering S d T) (attnSpec x η dl) (nIns (numbering S d T))) 0
      ((numbering S d T).idx a) s * eg ζ s)] at h
  rw [oppSum_eq x η dl a (fun t => GenX.cxU _ _ _ _ _ _ _ ((numbering S d T).idx a) t * sg (GenX.stG _ _ _ _ _ _ ζ) 1 t)] at h
  exact h


/-- **The direction recursion at tag level.** -/
theorem DA_eq (b : Tag S d T) (ζ : Fin (nIns (numbering S d T)) → ℝ) :
    DA x η dl b ζ
      = GenX.pg (thF (numbering S d T) (attnSpec x η dl) (nIns (numbering S d T))) 3 ((numbering S d T).idx b)
          ((numbering S d T).idx b)
        * ((attnSpec x η dl).cst b (mstar (numbering S d T) (attnSpec x η dl))
          + ∑ c, (attnSpec x η dl).inp b (mstar (numbering S d T) (attnSpec x η dl)) c * ZA x η dl c ζ
          - ∑ v ∈ sameBefore x η dl b, LA x η dl b v * DA x η dl v ζ) := by
  have hφ := jointPL_phiF (hR_A (T := T) x η dl hl)
  have hW := hW_A (T := T) x η dl
  have h := GenX.sg_eq_lam_resU (pMat (numbering S d T) (attnSpec x η dl)) (pTr (numbering S d T) (attnSpec x η dl))
    (fun _ => 1) (phiF (numbering S d T) (attnSpec x η dl)) (pPsi (numbering S d T) (attnSpec x η dl)) hφ
    (K := nIns (numbering S d T)) (u := nIns (numbering S d T)) (s := (numbering S d T).idx b)
    ((numbering S d T).lt_card b) ζ
  unfold GenX.resU at h
  rw [inpM_eq hW b ζ,
    sameSum_eq x η dl b (fun v => GenX.pg (thF (numbering S d T) (attnSpec x η dl) (nIns (numbering S d T))) 0
      ((numbering S d T).idx b) v * sg (GenX.stG _ _ _ _ _ _ ζ) 1 v)] at h
  exact h

/-- The covariance of a coordinate with the input of a use (constant part zero). -/
theorem cxA_eq (a b : Tag S d T) (hc : (attnSpec x η dl).cst a (mstar (numbering S d T) (attnSpec x η dl)) = 0) :
    cxA x η dl a b = ∑ c, (attnSpec x η dl).inp a (mstar (numbering S d T) (attnSpec x η dl)) c
      * ∫ ζ, Xc (N := numbering S d T) b ζ * ZA x η dl c ζ ∂(stdPi (nIns (numbering S d T))) := by
  have hR := hR_A (T := T) x η dl hl
  have hW := hW_A (T := T) x η dl
  unfold cxA GenX.cxU
  have hpt : ∀ ζ : Fin (nIns (numbering S d T)) → ℝ,
      eg ζ ((numbering S d T).idx b) * GenX.inpM (fun _ => 1) (phiF (numbering S d T) (attnSpec x η dl))
        (thF (numbering S d T) (attnSpec x η dl) (nIns (numbering S d T))) (nIns (numbering S d T))
        ((numbering S d T).idx a) (ZRow x η dl ζ)
      = ∑ c, (attnSpec x η dl).inp a (mstar (numbering S d T) (attnSpec x η dl)) c
          * (Xc (N := numbering S d T) b ζ * ZA x η dl c ζ) := by
    intro ζ
    rw [inpM_eq hW a ζ, hc, zero_add, Finset.mul_sum]
    refine Finset.sum_congr rfl fun c _ => ?_
    simp only [Xc]
    ring
  simp_rw [hpt]
  rw [integral_finset_sum _ fun c _ => ((GenX.integrable_mul_plx (plx_Xc (N := numbering S d T) b) (plx_ZF hR hW c)).const_mul _)]
  refine Finset.sum_congr rfl fun c _ => ?_
  rw [integral_const_mul]

/-- The Gram of the inputs of two uses (constant parts zero) is the bilinear form of their input forms. -/
theorem GamA_eq (a b : Tag S d T) (ha : (attnSpec x η dl).cst a (mstar (numbering S d T) (attnSpec x η dl)) = 0)
    (hb : (attnSpec x η dl).cst b (mstar (numbering S d T) (attnSpec x η dl)) = 0) :
    GamA x η dl a b = bil (numbering S d T) (attnSpec x η dl)
      ((attnSpec x η dl).inp a (mstar (numbering S d T) (attnSpec x η dl)))
      ((attnSpec x η dl).inp b (mstar (numbering S d T) (attnSpec x η dl))) := by
  have hR := hR_A (T := T) x η dl hl
  have hW := hW_A (T := T) x η dl
  unfold GamA GenX.gramG
  have hpt : ∀ ζ : Fin (nIns (numbering S d T)) → ℝ,
      GenX.inpM (fun _ => 1) (phiF (numbering S d T) (attnSpec x η dl))
        (thF (numbering S d T) (attnSpec x η dl) (nIns (numbering S d T))) (nIns (numbering S d T))
        ((numbering S d T).idx a) (ZRow x η dl ζ)
      * GenX.inpM (fun _ => 1) (phiF (numbering S d T) (attnSpec x η dl))
        (thF (numbering S d T) (attnSpec x η dl) (nIns (numbering S d T))) (nIns (numbering S d T))
        ((numbering S d T).idx b) (ZRow x η dl ζ)
      = (∑ c, (attnSpec x η dl).inp a (mstar (numbering S d T) (attnSpec x η dl)) c * ZA x η dl c ζ)
        * (∑ c, (attnSpec x η dl).inp b (mstar (numbering S d T) (attnSpec x η dl)) c * ZA x η dl c ζ) := by
    intro ζ
    rw [inpM_eq hW a ζ, inpM_eq hW b ζ, ha, hb, zero_add, zero_add]
  simp_rw [hpt]
  exact int_bil hR hW _ _

/-- The Gram of the input of a placeholder with itself is 1 (the input is the constant 1). -/
theorem GamA_ph (a : Tag S d T) (ha : attnUse a = none) : GamA x η dl a a = 1 := by
  have hR := hR_A (T := T) x η dl hl
  have hW := hW_A (T := T) x η dl
  unfold GamA GenX.gramG
  have hc : (attnSpec x η dl).cst a (mstar (numbering S d T) (attnSpec x η dl)) = 1 := by
    simp [attnSpec, attnCst, ha]
  have hi : ∀ c, (attnSpec x η dl).inp a (mstar (numbering S d T) (attnSpec x η dl)) c = 0 := by
    intro c
    cases a <;> simp_all [attnUse, attnInp, attnSpec]
  have hpt : ∀ ζ : Fin (nIns (numbering S d T)) → ℝ,
      GenX.inpM (fun _ => 1) (phiF (numbering S d T) (attnSpec x η dl))
        (thF (numbering S d T) (attnSpec x η dl) (nIns (numbering S d T))) (nIns (numbering S d T))
        ((numbering S d T).idx a) (ZRow x η dl ζ)
      * GenX.inpM (fun _ => 1) (phiF (numbering S d T) (attnSpec x η dl))
        (thF (numbering S d T) (attnSpec x η dl) (nIns (numbering S d T))) (nIns (numbering S d T))
        ((numbering S d T).idx a) (ZRow x η dl ζ)
      = 1 := by
    intro ζ
    rw [inpM_eq hW a ζ, hc]
    simp [hi]
  simp_rw [hpt]
  simp

/-- The Cholesky off-diagonal entry. -/
theorem LA_off (a b : Tag S d T) (hb : b ∈ sameBefore x η dl a) :
    LA x η dl a b = (GamA x η dl a b - ∑ c ∈ sameBefore x η dl b, LA x η dl b c * LA x η dl a c) / LA x η dl b b := by
  have hφ := jointPL_phiF (hR_A (T := T) x η dl hl)
  have hb' := (Finset.mem_filter.1 hb).2
  have hL : ∀ s t, s < nIns (numbering S d T) → t ≤ s →
      GenX.pg (thF (numbering S d T) (attnSpec x η dl) (nIns (numbering S d T))) 0 s t
        = cholRec (cls (pMat (numbering S d T) (attnSpec x η dl)) (pTr (numbering S d T) (attnSpec x η dl)))
          (GenX.gramG (pMat (numbering S d T) (attnSpec x η dl)) (pTr (numbering S d T) (attnSpec x η dl)) (fun _ => 1)
            (phiF (numbering S d T) (attnSpec x η dl)) (nIns (numbering S d T))
            (thF (numbering S d T) (attnSpec x η dl) (nIns (numbering S d T)))) s t :=
    fun s t hs ht => GenX.pg_star_chol (pMat (numbering S d T) (attnSpec x η dl)) (pTr (numbering S d T) (attnSpec x η dl))
      (fun _ => 1) (pPsi (numbering S d T) (attnSpec x η dl)) hφ hs ht
  have hsum : (∑ t : Fin ((numbering S d T).idx b), if cls (pMat (numbering S d T) (attnSpec x η dl))
        (pTr (numbering S d T) (attnSpec x η dl)) t = cls (pMat (numbering S d T) (attnSpec x η dl))
        (pTr (numbering S d T) (attnSpec x η dl)) ((numbering S d T).idx a) then
        cholRec (cls (pMat (numbering S d T) (attnSpec x η dl)) (pTr (numbering S d T) (attnSpec x η dl)))
          (GenX.gramG (pMat (numbering S d T) (attnSpec x η dl)) (pTr (numbering S d T) (attnSpec x η dl)) (fun _ => 1)
            (phiF (numbering S d T) (attnSpec x η dl)) (nIns (numbering S d T))
            (thF (numbering S d T) (attnSpec x η dl) (nIns (numbering S d T)))) ((numbering S d T).idx b) t
        * cholRec (cls (pMat (numbering S d T) (attnSpec x η dl)) (pTr (numbering S d T) (attnSpec x η dl)))
          (GenX.gramG (pMat (numbering S d T) (attnSpec x η dl)) (pTr (numbering S d T) (attnSpec x η dl)) (fun _ => 1)
            (phiF (numbering S d T) (attnSpec x η dl)) (nIns (numbering S d T))
            (thF (numbering S d T) (attnSpec x η dl) (nIns (numbering S d T)))) ((numbering S d T).idx a) t else 0)
      = ∑ c ∈ sameBefore x η dl b, LA x η dl b c * LA x η dl a c := by
    rw [← hb'.2]
    rw [sameSum_eq x η dl b (fun t => cholRec (cls (pMat (numbering S d T) (attnSpec x η dl))
      (pTr (numbering S d T) (attnSpec x η dl))) (GenX.gramG (pMat (numbering S d T) (attnSpec x η dl))
        (pTr (numbering S d T) (attnSpec x η dl)) (fun _ => 1) (phiF (numbering S d T) (attnSpec x η dl))
        (nIns (numbering S d T)) (thF (numbering S d T) (attnSpec x η dl) (nIns (numbering S d T))))
        ((numbering S d T).idx b) t
      * cholRec (cls (pMat (numbering S d T) (attnSpec x η dl)) (pTr (numbering S d T) (attnSpec x η dl)))
        (GenX.gramG (pMat (numbering S d T) (attnSpec x η dl)) (pTr (numbering S d T) (attnSpec x η dl)) (fun _ => 1)
          (phiF (numbering S d T) (attnSpec x η dl)) (nIns (numbering S d T))
          (thF (numbering S d T) (attnSpec x η dl) (nIns (numbering S d T)))) ((numbering S d T).idx a) t)]
    refine Finset.sum_congr rfl fun c hc => ?_
    have hc' := (Finset.mem_filter.1 hc).2
    unfold LA
    rw [hL _ _ ((numbering S d T).lt_card b) hc'.1.le,
      hL _ _ ((numbering S d T).lt_card a) (hc'.1.trans hb'.1).le]
  unfold LA GamA
  rw [hL _ _ ((numbering S d T).lt_card a) hb'.1.le, hL _ _ ((numbering S d T).lt_card b) le_rfl,
    cholRec_lt_same _ _ hb'.1 hb'.2, hsum]

/-- The Cholesky diagonal entry. -/
theorem LA_diag (a : Tag S d T) :
    LA x η dl a a = Real.sqrt (GamA x η dl a a - ∑ c ∈ sameBefore x η dl a, (LA x η dl a c) ^ 2) := by
  have hφ := jointPL_phiF (hR_A (T := T) x η dl hl)
  have hL : ∀ s t, s < nIns (numbering S d T) → t ≤ s →
      GenX.pg (thF (numbering S d T) (attnSpec x η dl) (nIns (numbering S d T))) 0 s t
        = cholRec (cls (pMat (numbering S d T) (attnSpec x η dl)) (pTr (numbering S d T) (attnSpec x η dl)))
          (GenX.gramG (pMat (numbering S d T) (attnSpec x η dl)) (pTr (numbering S d T) (attnSpec x η dl)) (fun _ => 1)
            (phiF (numbering S d T) (attnSpec x η dl)) (nIns (numbering S d T))
            (thF (numbering S d T) (attnSpec x η dl) (nIns (numbering S d T)))) s t :=
    fun s t hs ht => GenX.pg_star_chol (pMat (numbering S d T) (attnSpec x η dl)) (pTr (numbering S d T) (attnSpec x η dl))
      (fun _ => 1) (pPsi (numbering S d T) (attnSpec x η dl)) hφ hs ht
  unfold LA GamA
  rw [hL _ _ ((numbering S d T).lt_card a) le_rfl, cholRec_diag]
  have hsum : (∑ t : Fin ((numbering S d T).idx a), if cls (pMat (numbering S d T) (attnSpec x η dl))
        (pTr (numbering S d T) (attnSpec x η dl)) t = cls (pMat (numbering S d T) (attnSpec x η dl))
        (pTr (numbering S d T) (attnSpec x η dl)) ((numbering S d T).idx a) then
        cholRec (cls (pMat (numbering S d T) (attnSpec x η dl)) (pTr (numbering S d T) (attnSpec x η dl)))
          (GenX.gramG (pMat (numbering S d T) (attnSpec x η dl)) (pTr (numbering S d T) (attnSpec x η dl)) (fun _ => 1)
            (phiF (numbering S d T) (attnSpec x η dl)) (nIns (numbering S d T))
            (thF (numbering S d T) (attnSpec x η dl) (nIns (numbering S d T)))) ((numbering S d T).idx a) t ^ 2
        else 0)
      = ∑ c ∈ sameBefore x η dl a, (GenX.pg (thF (numbering S d T) (attnSpec x η dl) (nIns (numbering S d T))) 0
          ((numbering S d T).idx a) ((numbering S d T).idx c)) ^ 2 := by
    rw [sameSum_eq x η dl a (fun t => cholRec (cls (pMat (numbering S d T) (attnSpec x η dl))
      (pTr (numbering S d T) (attnSpec x η dl))) (GenX.gramG (pMat (numbering S d T) (attnSpec x η dl))
        (pTr (numbering S d T) (attnSpec x η dl)) (fun _ => 1) (phiF (numbering S d T) (attnSpec x η dl))
        (nIns (numbering S d T)) (thF (numbering S d T) (attnSpec x η dl) (nIns (numbering S d T))))
        ((numbering S d T).idx a) t ^ 2)]
    refine Finset.sum_congr rfl fun c hc => ?_
    have hc' := (Finset.mem_filter.1 hc).2
    rw [hL _ _ ((numbering S d T).lt_card a) hc'.1.le]
  rw [hsum]

end Gen

end TensorEngine.Programs.AttnNet.Gm

end
