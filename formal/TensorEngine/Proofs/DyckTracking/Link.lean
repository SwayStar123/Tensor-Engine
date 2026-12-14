/- One link records either the opening instruction of a return, or k itself at a fresh use. -/
import TensorEngine.Proofs.DyckTracking.Active
import TensorEngine.Proofs.DyckTracking.Tracking

open MeasureTheory ProbabilityTheory Finset Filter Real
open scoped ENNReal Topology Classical

noncomputable section

namespace TensorEngine.DyckTracking

open BorelFeedback BorelFeedback.VarDim Programs Programs.Measurable VardimReal VardimReal.Forward

open Matrix GenX
variable {C : Type} [Fintype C] [DecidableEq C] [Nonempty C] {M K k t : ℕ} {R : ℝ} {U : Usage C M}

local notation "outC" => U.skeleton.outputClass k
local notation "inC" => U.skeleton.inputClass k

def Link (U : Usage C M) (k t : ℕ) := (t = k ∧ U.partners k = ∅) ∨ U.Opp t k

def feature (U : Usage C M) (k t : ℕ) (u : Row k) : ℝ :=
  if ht : t < k then gate U t (restrRow ht.le u) else 0

def slope (U : Usage C M) (k t : ℕ) (n : PosProfile C) : ℝ :=
  if t < k then stein U n k t else 0

def empiricalD (x : Sample U K R k) (t : ℕ) :=
  emp x outC (fun u => feature U k t u ^ 2)

def slopeHat (x : Sample U K R k) (t : ℕ) :=
  U.edgeRatio k x.i.val * emp x inC (tag t (gate U k)) / empiricalD x t

def scaleHat (x : Sample U K R k) := √(emp x inC (fun u => gate U k u ^ 2))

def scale (i : Region U K R) (k : ℕ) := √(pivot U i.val k)

def proj (x : Sample U K R k) (t : ℕ) :=
  project (trim (le_outerWidth x.i.val.val outC) (fun j => feature U k t (rows x j)))

def push (x : Sample U K R k) (z : Row (Width x.i.val)) : Sample U K R (k+1) :=
  ⟨x.i,snocCol (x.e,z)⟩

omit [Fintype C] [Nonempty C] [DecidableEq C] in
lemma opp_classes (h : U.Opp t k) :
    U.skeleton.inputClass t = outC ∧ U.skeleton.outputClass t = inC := by
  obtain ⟨hm,ht⟩ := (cls_eq_opp_iff _ _).mp h.2
  cases h₁ : U.skeleton.tr t <;> cases h₂ : U.skeleton.tr k <;> simp_all [inputClass_eq,outputClass_eq]

omit [Fintype C] [Nonempty C] in
lemma Link.read (ht : Link U k t) : Reads U outC (feature U k t) := by
  intro u v huv
  rcases ht with ⟨rfl,_⟩ | ht
  · simp [feature]
  rw [feature,feature,dite_eq_left ht.1,dite_eq_left ht.1]
  apply gate_reads
  intro j hj
  exact huv (Fin.castLE ht.1.le j) (hj.trans (opp_classes ht).1)

lemma Link.mean (ht : Link U k t) (h : Admissible U K) (hk : k < K) (n : PosProfile C) :
    meanAt U n k = fun u => slope U k t n * feature U k t u := by
  rcases ht with ⟨rfl,he⟩ | ht
  · simp [h.first_mean n hk he, slope]
    rfl
  funext u
  rw [h.return_mean n hk ht,slope,ite_eq_left ht.1,feature,dite_eq_left ht.1]

omit [Fintype C] [Nonempty C] in
lemma Link.transfer (ht : Link U k t) (h : Admissible U K) (hk : k < K) (n : PosProfile C) (j) :
    transfer U n k j = U.refocusSum n k t * touched U t j := by
  rcases ht with ⟨rfl,he⟩ | ht
  · have : IsEmpty (Refocusing U t t) := ⟨fun T => T.root.1.false⟩
    simp [DyckTracking.transfer, DyckTracking.transferWith, he, Usage.refocusSum]
  exact transfer_single n (partner_unique U h.simple hk ht) j

omit [Fintype C] [Nonempty C] in
lemma Link.unique (ht : Link U k t) (h : Admissible U K) (hk : k < K) {j} (hj : U.Opp j k) : j = t := by
  rcases ht with ⟨rfl,he⟩ | ht
  · exact (notMem_empty _ (he ▸ U.mem_partners.mpr hj)).elim
  exact h.simple (hj.1.trans hk) (ht.1.trans hk) (hj.2.trans ht.2.symm)

def inputCols (x : Sample U K R k) :=
  xin (U.skeleton.paddedWith .input x.i.val (fun _ => none)) (rows x)

lemma inputCols_eq (x : Sample U K R k) {j} (hj : j ≤ k) :
    inputCols x j = block (width x.i (U.skeleton.inputClass j))
      (fun l => gate U j (restrRow hj (rows x l))) := by
  funext l
  unfold inputCols
  rw [window_xin_eq _ _ _ hj,Subsingleton.elim (U.skeleton.scalarsWith _ _ _) 0]
  rfl

lemma rows_next (x : Sample U K R k) (z : Row (Width x.i.val)) (i) :
    rows (push x z) i = append (rows x i) (colOf (rows (push x z)) k i) := by
  have H := resGen_succ_row (mat := U.skeleton.mat) (tr := U.skeleton.tr)
    (X := U.skeleton.paddedWith .input x.i.val (fun _ => none)) (snocCol (x.e,z)) i
  rw [initCol_snocCol] at H
  exact H

lemma column_link (ht : Link U k t) (h : Admissible U K) (hk : k < K) (x : Sample U K R k)
    (z : Row (Width x.i.val)) :
    let Y := block (width x.i outC) (fun l => feature U k t (rows x l))
    let g := block (width x.i inC) (fun l => gate U k (rows x l))
    colOf (rows (push x z)) k = (ip (colOf (rows x) t) g / ip Y Y) • Y +
      √(ip g g) • (z - (ip Y z / ip Y Y) • Y) := by
  intro Y g
  have hx : inputCols x k = g := inputCols_eq x le_rfl
  have hy (j) (hj : U.Opp j k) : j = t ∧ inputCols x j = Y := by
    have he := ht.unique h hk hj
    subst j
    refine ⟨rfl,?_⟩
    rw [inputCols_eq x hj.1.le,(opp_classes hj).1]
    simp only [Y,feature,dite_eq_left hj.1]
  have hg (hz : Y ≠ 0) : U.Opp t k := by
    rcases ht with ⟨rfl,_⟩ | ht
    · exact (hz (by
      funext i
      simp [Y,block,feature])).elim
    exact ht
  have H := one_basis (mat := U.skeleton.mat) (tr := U.skeleton.tr) (k := k) (t := t)
    (U.skeleton.paddedWith .input x.i.val (fun _ => none)) (snocCol (x.e,z)) (rows x)
    (by
      rw [initCol_snocCol]
      rfl)
    (fun j hj he => hj.ne (h.simple (hj.trans hk) hk he)) Y (fun j hj he => hy j ⟨hj,he⟩) hg
  have hl : lastCol (snocCol (x.e,z)) = z := by
    funext j
    simp [lastCol,snocCol]
  rw [hl] at H
  rw [← hx]
  exact H

lemma active_link (ht : Link U k t) (h : Admissible U K) (hk : k < K) (x : Sample U K R k)
    (z : Row (Width x.i.val)) (j : Fin (width x.i outC)) :
    let hN := le_outerWidth x.i.val.val outC
    let l := Fin.castLE hN j
    rows (push x z) l = append (rows x l)
      (slopeHat x t * feature U k t (rows x l) + scaleHat x * ((1 - proj x t) *ᵥ trim hN z) j) := by
  intro hN l
  have hi := x.i.val.property inC
  have ho := x.i.val.property outC
  have hI := le_outerWidth x.i.val.val inC
  have hw : (0 : ℝ) < Width x.i.val := Nat.cast_pos.mpr (ho.trans_le hN)
  have he : √((width x.i inC : ℝ)/Width x.i.val) * √((Width x.i.val : ℝ)/width x.i outC) =
      U.edgeRatio k x.i.val := by
    rw [← sqrt_mul (by positivity), div_mul_div_cancel₀ hw.ne']
    rfl
  erw [rows_next x z l,column_link ht h hk]
  simp only [Pi.add_apply,Pi.smul_apply,smul_eq_mul,Pi.sub_apply,sub_mulVec,one_mulVec]
  erw [block_project ho hN, block_ip hi hI, block_cross hi hI, block_ip ho hN]
  simp only [l,block,Fin.val_castLE,ite_eq_left j.isLt]
  unfold scaleHat slopeHat empiricalD emp proj
  congr 2
  rw [← he]
  simp only [tag, eg, colOf,width]
  ring

end TensorEngine.DyckTracking
