/- The empirical kernel on the retained basis. The regression and innovation
   scale use the sampled columns, not their population limits. -/
import TensorEngine.Proofs.Programs.Measurable.ACStep
import TensorEngine.Proofs.DyckTracking.EmpProjection
import TensorEngine.Proofs.BorelFeedback.VarDim.ClassFactor

open MeasureTheory Finset Real Matrix
open scoped Classical

noncomputable section

namespace TensorEngine.DyckTracking.Empirical

open BorelFeedback BorelFeedback.VarDim Programs Programs.Measurable VardimReal.Forward GenX AllRoots

variable {C : Type} [Fintype C] [DecidableEq C] [Nonempty C] {M K k : ℕ}
  {R : WithTop ℝ} {U : Usage C M 0} {x : Sample U K R k}

local notation "outC" => U.skeleton.outputClass k
local notation "cl" => cls U.skeleton.mat U.skeleton.tr

def center (x : Sample U K R k) (u : Row k) : ℝ :=
  (∑ j ∈ prev U x.i.val k, cReg (inputCols x) (prev U x.i.val k) k j * eg u j) +
    ∑ t ∈ basisAt U x.i.val k,
      dReg (inputCols x) (colOf (rows x)) (prev U x.i.val k) (basisAt U x.i.val k) k t *
        (√((Width x.i.val : ℝ) / width x.i outC) * feature U k t (thetaHat x) u)

def sigma (x : Sample U K R k) := gsNrm cl (inputCols x) k

lemma center_reads (x : Sample U K R k) : Reads U outC (center x) := by
  intro u v huv
  unfold center
  refine congrArg₂ (· + ·) (sum_congr rfl fun j hj => ?_) (sum_congr rfl fun t ht => ?_)
  · obtain ⟨hl, he, _⟩ := mem_retained_iff.mp hj
    rw [GenX.eg_fin _ hl, GenX.eg_fin _ hl, huv _ (outputClass_eq_of_same (P := U.skeleton) he)]
  · have h : Link U k t := Or.inr (U.mem_partners.mp (basis_subset ht))
    rw [h.read (thetaHat x) u v huv]

lemma center_eq (x : Sample U K R k) (i : Fin (width x.i outC)) :
    let j := Fin.castLE (le_outerWidth x.i.val.val outC) i
    condMean U.skeleton.mat U.skeleton.tr (U.skeleton.paddedWith .input x.i.val (fun _ => none))
      (prev U x.i.val k) (basisAt U x.i.val k) x.e j = center x (rows x j) := by
  intro j
  rw [condMean, Pi.add_apply]
  refine congrArg₂ (· + ·) ?_ ?_
  · rw [Finset.sum_apply]
    exact sum_congr rfl fun _ _ => rfl
  · rw [Finset.sum_apply]
    refine sum_congr rfl fun t ht => ?_
    have ht' := U.mem_partners.mp (basis_subset ht)
    have hcol : inputCols x t j =
        √((Width x.i.val : ℝ) / width x.i outC) * feature U k t (thetaHat x) (rows x j) := by
      rw [inputCols_eq x ht'.1.le, (opp_classes ht').1, block, ite_eq_left (show j.val < _ from i.isLt),
        feature, dite_eq_left ht'.1]
    exact congrArg (_ * ·) hcol

lemma Basis.column (hb : Basis x) (z : Row (Width x.i.val)) (i : Fin (width x.i outC)) :
    let j := Fin.castLE (le_outerWidth x.i.val.val outC) i
    colOf (rows (push x z)) k j =
      center x (rows x j) + sigma x * ((1 - restrictP x) *ᵥ trim (le_outerWidth _ _) z) i := by
  intro j
  let X : GenX.InMap := U.skeleton.paddedWith .input x.i.val (fun _ => none)
  have he : resGen U.skeleton.mat U.skeleton.tr X k (initCol (snocCol (x.e,z))) = rows x := by
    rw [initCol_snocCol]
    rfl
  have H := resGen_basis_event U.skeleton.mat U.skeleton.tr X (snocCol (x.e,z)) he
    (SX := prev U x.i.val k) (SU := basisAt U x.i.val k)
    (fun _ hj => mem_keep_lt hj) (fun _ ht => U.mem_partners.mp (basis_subset ht))
    hb.same hb.opposite hb.same_det hb.opp_det
  have hw : (fun i => snocCol (x.e,z) i (Fin.last k)) = z := by
    ext l
    simp [snocCol]
  rw [hw, sum_solveOn_eq_projU] at H
  refine (congrFun H j).trans ?_
  rw [Pi.add_apply, Pi.add_apply, Pi.smul_apply, smul_eq_mul, ← restrictP_apply, sub_mulVec, one_mulVec]
  exact congrArg (· + _) (center_eq x i)

lemma Basis.active (hb : Basis x) (z : Row (Width x.i.val)) (i : Fin (width x.i outC)) :
    let j := Fin.castLE (le_outerWidth x.i.val.val outC) i
    rows (push x z) j = append (rows x j)
      (center x (rows x j) + sigma x * ((1 - restrictP x) *ᵥ trim (le_outerWidth _ _) z) i) := by
  intro j
  exact (rows_next x z j).trans (congrArg (append _) (hb.column z i))

end TensorEngine.DyckTracking.Empirical
