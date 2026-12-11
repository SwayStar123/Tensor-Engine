/- The hand-written transformer `tfNet` and the generated network of its forward `tfF` have the same outer
   gradients (`mOuterW_eq`, `vOuterW_eq`) and hence the same Adam runs (`tfNet_run_eq`).

   Every adjoint of the generated network (`FNet.reW_ad`, `momW_ad_list`: a sum over the instructions that read it) is
   `tfNet`'s backward row: first the top (`row_ad_z`, `row_ad_x_last`), then block l from the adjoint of the stream
   x (l + 1) (`AdX`): MLP (`dn` `hid` `b`), norm moment `msy`, `y`, attention (`o` `A`, the score moments `s`, `v`
   `q` `k`, `a`), `msx`, x l. The stream adjoints follow by reverse induction (`adX_all`). The gradients are then
   sums over the uses of each parameter. The sums over instructions go through `FTag.sum_univ_succ`; `ad_simp` evaluates
   the pushes of one instruction. -/
import TensorEngine.Proofs.AdamNet.Congr
import TensorEngine.Proofs.AdamNet.FwdLists
import TensorEngine.Proofs.Transformer.Fwd

open Finset

noncomputable section

namespace TensorEngine.Programs.Transformer

open AdamNet GenX Ops

namespace FTag

variable {L H S O : ℕ}

/-- A sum over all tags is the sum over the constructors. -/
lemma sum_univ {M : Type} [AddCommMonoid M] (g : FTag L H S O → M) : ∑ t, g t =
    (∑ l, ∑ p, g (x l p)) + ((∑ l, ∑ p, g (msx l p)) + ((∑ l, ∑ p, g (a l p)) +
    ((∑ l, ∑ h, ∑ p, g (q l h p)) + ((∑ l, ∑ h, ∑ p, g (k l h p)) + ((∑ l, ∑ h, ∑ p, g (v l h p)) +
    ((∑ l, ∑ h, ∑ p, ∑ r, g (s l h p r)) + ((∑ l, ∑ h, ∑ p, g (A l h p)) + ((∑ l, ∑ h, ∑ p, g (o l h p)) +
    ((∑ l, ∑ p, g (y l p)) + ((∑ l, ∑ p, g (msy l p)) + ((∑ l, ∑ p, g (b l p)) + ((∑ l, ∑ p, g (hid l p)) +
    ((∑ l, ∑ p, g (dn l p)) + ((∑ p, g (z p)) + ∑ p, ∑ u, g (f p u))))))))))))))) := by
  simp only [Finset.univ, Fintype.elems, Finset.sum_map, Finset.sum_disjSum, Finset.sum_sigma']
  rfl

/-- `sum_univ` with the stream x split into its input x 0 and its block outputs x (l + 1). -/
lemma sum_univ_succ {M : Type} [AddCommMonoid M] (g : FTag L H S O → M) : ∑ t, g t =
    (∑ p, g (x 0 p)) + ((∑ l : Fin L, ∑ p, g (x l.succ p)) + ((∑ l, ∑ p, g (msx l p)) + ((∑ l, ∑ p, g (a l p)) +
    ((∑ l, ∑ h, ∑ p, g (q l h p)) + ((∑ l, ∑ h, ∑ p, g (k l h p)) + ((∑ l, ∑ h, ∑ p, g (v l h p)) +
    ((∑ l, ∑ h, ∑ p, ∑ r, g (s l h p r)) + ((∑ l, ∑ h, ∑ p, g (A l h p)) + ((∑ l, ∑ h, ∑ p, g (o l h p)) +
    ((∑ l, ∑ p, g (y l p)) + ((∑ l, ∑ p, g (msy l p)) + ((∑ l, ∑ p, g (b l p)) + ((∑ l, ∑ p, g (hid l p)) +
    ((∑ l, ∑ p, g (dn l p)) + ((∑ p, g (z p)) + ∑ p, ∑ u, g (f p u)))))))))))))))) := by
  rw [sum_univ, Fin.sum_univ_succ (f := fun l => ∑ p, g (x l p))]
  simp only [add_assoc]

end FTag


variable {c : Cfg} {n : ℕ} (W : Mat c.L c.H → Fin n → Fin n → ℝ) (w : Vec c.L c.d c.O → Fin n → ℝ)

lemma tfF_ins_eq : (tfF c).ins = tfFins c := rfl

lemma tfF_loss (q : Fin (tfF c).K) :
    (tfF c).loss q = .f ((lossIdx c).symm q).1 ((lossIdx c).symm q).2 := rfl

lemma tfF_dℓ (q : Fin (tfF c).K) (m : Fin (tfF c).K → ℝ) : (tfF c).dℓ q m =
    c.dl ((lossIdx c).symm q).1 (fun o => m (lossIdx c (((lossIdx c).symm q).1, o))) ((lossIdx c).symm q).2 := rfl

local notation "𝓡" => Net.reW (FNet.net (tfF c)) W w
local notation "𝓜" => Net.momW (FNet.net (tfF c)) W w

local notation "ℛ" => Net.reW (tfNet c) W w
local notation "ℳ" => Net.momW (tfNet c) W w

lemma reW_ite (P : Prop) [Decidable P] (e e' : RE (FNet.GTag (tfF c)) (Vec c.L c.d c.O)) (i : Fin n) :
    𝓡 (if P then e else e') i = if P then 𝓡 e i else 𝓡 e' i := apply_ite (fun e => 𝓡 e i) P e e'

lemma reW_lip {G : Type} [Fintype G] (N : Net G (Mat c.L c.H) (Vec c.L c.d c.O)) (g : ℝ → ℝ) (e : RE G _)
    (i : Fin n) : N.reW W w (.lip g e) i = g (N.reW W w e i) := rfl

lemma row_fw (a : FTag c.L c.H c.S c.O) (i : Fin n) : 𝓡 (.row (.inl (.fw a))) i = ℛ (.row a.toTag) i :=
  (tfF_pass W w a).2 i

lemma mom_fw (a : FTag c.L c.H c.S c.O) : 𝓜 (.inl (.fw a)) = ℳ a.toTag := tfF_momW W w a

lemma last_ne_castSucc (l : Fin c.L) : Fin.last c.L ≠ l.castSucc := (Fin.castSucc_lt_last l).ne'

/-- The simp set evaluating the pushes of the generated adjoints. -/
local macro "ad_simp" : tactic => `(tactic| simp [FNet.cots, FNet.momTerms, tfF_ins_eq, tfFins,
  fgnorm, fnrm, fsmul, FE.vjpRow, FE.vjpMom, FE.vjpVec, tfF_loss, tfF_dℓ, List.map_ofFn, Function.comp_def, RE.map,
  FE.toRE, reW_ite, Net.reW_cst, Net.reW_sum, Net.reW_scl, Net.reW_vmul, Net.reW_bmul, reW_lip, row_fw, mom_fw,
  FTag.toTag, ite_and, Finset.sum_add_distrib, List.sum_ofFn, last_ne_castSucc])

lemma mom_ad_f (hn : 0 < n) (p : Fin c.S) (o : Fin c.O) :
    𝓜 (.inl (.ad (FTag.f p o))) = c.dl p (fun o' => ℳ (.f p o')) o := by
  rw [FNet.momW_ad_list W w tfF_wf hn (b := FTag.f p o) (e := .vpar (.rd o)) (e' := .row (.z p)) rfl,
    FTag.sum_univ_succ]
  ad_simp
  refine (Equiv.sum_comp (lossIdx c) _).symm.trans ?_
  simp [Fintype.sum_prod_type]

lemma row_ad_z (hn : 0 < n) (p : Fin c.S) (i : Fin n) :
    𝓡 (.row (.inl (.ad (FTag.z p)))) i = ℛ (.row (.dz p)) i := by
  rw [FNet.reW_ad W w tfF_wf (by simp [tfF_ins_eq, tfFins]) i, FTag.sum_univ_succ,
    Net.reW_row_row W w tfNet_wf (a := .dz p) rfl]
  ad_simp
  exact Finset.sum_congr rfl fun o _ => by
    rw [mom_ad_f W w hn]
    rfl

lemma mom_ad_msx_last (hn : 0 < n) (p : Fin c.S) :
    𝓜 (.inl (.ad (FTag.msx (Fin.last c.L) p))) = sNd c.εN (ℳ (.msx (Fin.last c.L) p)) * ℳ (.rF p) := by
  rw [FNet.momW_ad_list W w tfF_wf hn (b := FTag.msx (Fin.last c.L) p) (e := .row (.x (Fin.last c.L) p))
    (e' := .row (.x (Fin.last c.L) p)) rfl, FTag.sum_univ_succ,
    Net.momW_mom W w tfNet_wf (a := .rF p) rfl]
  ad_simp
  refine Or.inl (congrArg (· / (n : ℝ)) (Finset.sum_congr rfl fun i _ => ?_))
  rw [row_ad_z W w hn]
  ring

lemma ins_x_ne_mom (l : Fin (c.L + 1)) (p : Fin c.S) (e e' : FE (FTag c.L c.H c.S c.O) (Vec c.L c.d c.O)) :
    (tfF c).ins (.x l p) ≠ .mom e e' := by
  rw [tfF_ins_eq]
  cases l using Fin.cases <;> simp [tfFins]

lemma ins_dx_last (p : Fin c.S) : (tfNet c).ins (.dx (Fin.last c.L) p) =
    .row (normBack c.εN (.msx (Fin.last c.L) p) (.rF p) .gF (.row (.dz p)) (.row (.x (Fin.last c.L) p))) := by
  simp only [tfNet, tfIns, Fin.lastCases_last]

lemma row_ad_x_last (hn : 0 < n) (p : Fin c.S) (i : Fin n) :
    𝓡 (.row (.inl (.ad (FTag.x (Fin.last c.L) p)))) i = ℛ (.row (.dx (Fin.last c.L) p)) i := by
  rw [FNet.reW_ad W w tfF_wf (a := .x (Fin.last c.L) p) (fun e e' => ins_x_ne_mom _ _ e e') i, FTag.sum_univ_succ,
    Net.reW_row_row W w tfNet_wf (ins_dx_last p)]
  ad_simp
  simp only [mom_ad_msx_last W w hn, row_ad_z W w hn, normBack, nrm, nbScale, Net.reW_sum2, Net.reW_scl, Net.reW_vmul,
    Matrix.cons_val_zero, Matrix.cons_val_one, sNd]
  ring

/-- The adjoint of the stream x l is `tfNet`'s backward row dx l. -/
def AdX (l : Fin (c.L + 1)) : Prop :=
  ∀ (p : Fin c.S) (i : Fin n), 𝓡 (.row (.inl (.ad (FTag.x l p)))) i = ℛ (.row (.dx l p)) i

lemma row_ad_dn {l : Fin c.L} (hx : AdX W w l.succ) (p : Fin c.S) (i : Fin n) :
    𝓡 (.row (.inl (.ad (FTag.dn l p)))) i = ℛ (smul c.res (.row (.dx l.succ p))) i := by
  rw [FNet.reW_ad W w tfF_wf (a := .dn l p) (by simp [tfF_ins_eq, tfFins]) i, FTag.sum_univ_succ]
  ad_simp
  rw [hx]
  rfl

lemma row_tu_dn {l : Fin c.L} (hx : AdX W w l.succ) (p : Fin c.S) (i : Fin n) :
    𝓡 (.row (.inl (.tu (FTag.dn l p)))) i = ℛ (.row (.dd l p)) i := by
  rw [FNet.reW_tu W w tfF_wf (k := .down l) rfl, Net.reW_row_bwd W w tfNet_wf (a := .dd l p) rfl]
  exact congrFun (congrArg (Ops.linearT (1 / Real.sqrt n) (W (.down l))) (funext (row_ad_dn W w hx p))) i

lemma row_ad_hid {l : Fin c.L} (hx : AdX W w l.succ) (p : Fin c.S) (i : Fin n) :
    𝓡 (.row (.inl (.ad (FTag.hid l p)))) i = ℛ (.row (.dh l p)) i := by
  rw [FNet.reW_ad W w tfF_wf (a := .hid l p) (by simp [tfF_ins_eq, tfFins]) i, FTag.sum_univ_succ,
    Net.reW_row_row W w tfNet_wf (a := .dh l p) rfl]
  ad_simp
  simp [row_tu_dn W w hx]

lemma row_tu_hid {l : Fin c.L} (hx : AdX W w l.succ) (p : Fin c.S) (i : Fin n) :
    𝓡 (.row (.inl (.tu (FTag.hid l p)))) i = ℛ (.row (.db l p)) i := by
  rw [FNet.reW_tu W w tfF_wf (k := .up l) rfl, Net.reW_row_bwd W w tfNet_wf (a := .db l p) rfl]
  exact congrFun (congrArg (Ops.linearT (1 / Real.sqrt n) (W (.up l))) (funext (row_ad_hid W w hx p))) i

lemma row_ad_b {l : Fin c.L} (hx : AdX W w l.succ) (p : Fin c.S) (i : Fin n) :
    𝓡 (.row (.inl (.ad (FTag.b l p)))) i = ℛ (.row (.db l p)) i := by
  rw [FNet.reW_ad W w tfF_wf (a := .b l p) (by simp [tfF_ins_eq, tfFins]) i, FTag.sum_univ_succ]
  ad_simp
  rw [row_tu_hid W w hx]

lemma mom_ad_msy {l : Fin c.L} (hn : 0 < n) (hx : AdX W w l.succ) (p : Fin c.S) :
    𝓜 (.inl (.ad (FTag.msy l p))) = sNd c.εN (ℳ (.msy l p)) * ℳ (.rM l p) := by
  rw [FNet.momW_ad_list W w tfF_wf hn (b := FTag.msy l p) (e := .row (.y l p)) (e' := .row (.y l p)) rfl,
    FTag.sum_univ_succ, Net.momW_mom W w tfNet_wf (a := .rM l p) rfl]
  ad_simp
  refine Or.inl (congrArg (· / (n : ℝ)) (Finset.sum_congr rfl fun i _ => ?_))
  rw [row_ad_b W w hx]
  ring

lemma row_ad_y {l : Fin c.L} (hn : 0 < n) (hx : AdX W w l.succ) (p : Fin c.S) (i : Fin n) :
    𝓡 (.row (.inl (.ad (FTag.y l p)))) i = ℛ (.row (.dy l p)) i := by
  rw [FNet.reW_ad W w tfF_wf (a := .y l p) (by simp [tfF_ins_eq, tfFins]) i, FTag.sum_univ_succ,
    Net.reW_row_row W w tfNet_wf (a := .dy l p) rfl]
  ad_simp
  simp only [mom_ad_msy W w hn hx, row_ad_b W w hx, hx p i, normBack, nrm, nbScale, Net.reW_sum2, Net.reW_scl,
    Net.reW_vmul, Matrix.cons_val_zero, Matrix.cons_val_one, sNd]
  ring

lemma row_ad_o {l : Fin c.L} (hn : 0 < n) (hx : AdX W w l.succ) (h : Fin c.H) (p : Fin c.S) (i : Fin n) :
    𝓡 (.row (.inl (.ad (FTag.o l h p)))) i = ℛ (smul c.res (.row (.dy l p))) i := by
  rw [FNet.reW_ad W w tfF_wf (a := .o l h p) (by simp [tfF_ins_eq, tfFins]) i, FTag.sum_univ_succ]
  ad_simp
  rw [row_ad_y W w hn hx]
  rfl

lemma row_tu_o {l : Fin c.L} (hn : 0 < n) (hx : AdX W w l.succ) (h : Fin c.H) (p : Fin c.S) (i : Fin n) :
    𝓡 (.row (.inl (.tu (FTag.o l h p)))) i = ℛ (.row (.dA l h p)) i := by
  rw [FNet.reW_tu W w tfF_wf (k := .o l h) rfl, Net.reW_row_bwd W w tfNet_wf (a := .dA l h p) rfl]
  exact congrFun (congrArg (Ops.linearT (1 / Real.sqrt n) (W (.o l h))) (funext (row_ad_o W w hn hx h p))) i

lemma row_ad_A {l : Fin c.L} (hn : 0 < n) (hx : AdX W w l.succ) (h : Fin c.H) (p : Fin c.S) (i : Fin n) :
    𝓡 (.row (.inl (.ad (FTag.A l h p)))) i = ℛ (.row (.dA l h p)) i := by
  rw [FNet.reW_ad W w tfF_wf (a := .A l h p) (by simp [tfF_ins_eq, tfFins]) i, FTag.sum_univ_succ]
  ad_simp
  rw [row_tu_o W w hn hx]

lemma smPartial_sum {S : ℕ} (p : Fin S) (u d : Fin S → ℝ) (j : Fin S) :
    ∑ r, d r * smPartial p r j u = causalSoftmaxBackRow p u d j := by
  simp only [smPartial, causalSoftmaxBackRow, Ops.sumFin_eq_sum, ite_mul, one_mul, zero_mul, Finset.sum_ite_eq',
    Finset.mem_univ, ite_true, mul_sub, Finset.sum_sub_distrib, mul_ite, mul_one, mul_zero]
  have h : ∑ x, d x * (causalSoftmaxRow p u x * causalSoftmaxRow p u j) =
      causalSoftmaxRow p u j * ∑ x, d x * causalSoftmaxRow p u x := by
    rw [Finset.mul_sum]
    exact Finset.sum_congr rfl fun x _ => by ring
  rw [h]
  ring

lemma mom_ad_s {l : Fin c.L} (hn : 0 < n) (hx : AdX W w l.succ) (h : Fin c.H) (p r : Fin c.S) :
    𝓜 (.inl (.ad (FTag.s l h p r))) =
      causalSoftmaxBackRow p (fun j => ℳ (.s l h p j)) (fun j => ℳ (.dP l h p j)) r := by
  rw [FNet.momW_ad_list W w tfF_wf hn (b := FTag.s l h p r) (e := .row (.q l h p)) (e' := .row (.k l h r)) rfl,
    FTag.sum_univ_succ]
  ad_simp
  rw [← smPartial_sum]
  refine Finset.sum_congr rfl fun x _ => ?_
  rw [Net.momW_mom W w tfNet_wf (a := .dP l h p x) rfl, mul_comm]
  simp only [row_ad_A W w hn hx, mul_comm]

lemma sBack_append {l : Fin c.L} (h : Fin c.H) (p r : Fin c.S) :
    (sBack p r fun j => ℳ (Fin.append (Tag.s l h p) (Tag.dP l h p) j)) =
      causalSoftmaxBackRow p (fun j => ℳ (.s l h p j)) (fun j => ℳ (.dP l h p j)) r := by
  simp [sBack, Fin.append_left, Fin.append_right, -Fin.natAdd_eq_addNat]

lemma row_ad_v {l : Fin c.L} (hn : 0 < n) (hx : AdX W w l.succ) (h : Fin c.H) (r : Fin c.S) (i : Fin n) :
    𝓡 (.row (.inl (.ad (FTag.v l h r)))) i = ℛ (.row (.dv l h r)) i := by
  rw [FNet.reW_ad W w tfF_wf (a := .v l h r) (by simp [tfF_ins_eq, tfFins]) i, FTag.sum_univ_succ,
    Net.reW_row_row W w tfNet_wf (a := .dv l h r) rfl]
  ad_simp
  exact Finset.sum_congr rfl fun x _ => by rw [row_ad_A W w hn hx]

lemma row_ad_q {l : Fin c.L} (hn : 0 < n) (hx : AdX W w l.succ) (h : Fin c.H) (p : Fin c.S) (i : Fin n) :
    𝓡 (.row (.inl (.ad (FTag.q l h p)))) i = ℛ (.row (.dq l h p)) i := by
  rw [FNet.reW_ad W w tfF_wf (a := .q l h p) (by simp [tfF_ins_eq, tfFins]) i, FTag.sum_univ_succ,
    Net.reW_row_row W w tfNet_wf (a := .dq l h p) rfl]
  ad_simp
  exact Finset.sum_congr rfl fun x _ => by rw [sBack_append, mom_ad_s W w hn hx]

lemma row_ad_k {l : Fin c.L} (hn : 0 < n) (hx : AdX W w l.succ) (h : Fin c.H) (r : Fin c.S) (i : Fin n) :
    𝓡 (.row (.inl (.ad (FTag.k l h r)))) i = ℛ (.row (.dk l h r)) i := by
  rw [FNet.reW_ad W w tfF_wf (a := .k l h r) (by simp [tfF_ins_eq, tfFins]) i, FTag.sum_univ_succ,
    Net.reW_row_row W w tfNet_wf (a := .dk l h r) rfl]
  ad_simp
  exact Finset.sum_congr rfl fun x _ => by rw [sBack_append, mom_ad_s W w hn hx]

lemma row_tu_q {l : Fin c.L} (hn : 0 < n) (hx : AdX W w l.succ) (h : Fin c.H) (p : Fin c.S) (i : Fin n) :
    𝓡 (.row (.inl (.tu (FTag.q l h p)))) i = ℛ (.row (.bq l h p)) i := by
  rw [FNet.reW_tu W w tfF_wf (k := .q l h) rfl, Net.reW_row_bwd W w tfNet_wf (a := .bq l h p) rfl]
  exact congrFun (congrArg (Ops.linearT (1 / Real.sqrt n) (W (.q l h))) (funext (row_ad_q W w hn hx h p))) i

lemma row_tu_k {l : Fin c.L} (hn : 0 < n) (hx : AdX W w l.succ) (h : Fin c.H) (p : Fin c.S) (i : Fin n) :
    𝓡 (.row (.inl (.tu (FTag.k l h p)))) i = ℛ (.row (.bk l h p)) i := by
  rw [FNet.reW_tu W w tfF_wf (k := .k l h) rfl, Net.reW_row_bwd W w tfNet_wf (a := .bk l h p) rfl]
  exact congrFun (congrArg (Ops.linearT (1 / Real.sqrt n) (W (.k l h))) (funext (row_ad_k W w hn hx h p))) i

lemma row_tu_v {l : Fin c.L} (hn : 0 < n) (hx : AdX W w l.succ) (h : Fin c.H) (p : Fin c.S) (i : Fin n) :
    𝓡 (.row (.inl (.tu (FTag.v l h p)))) i = ℛ (.row (.bv l h p)) i := by
  rw [FNet.reW_tu W w tfF_wf (k := .v l h) rfl, Net.reW_row_bwd W w tfNet_wf (a := .bv l h p) rfl]
  exact congrFun (congrArg (Ops.linearT (1 / Real.sqrt n) (W (.v l h))) (funext (row_ad_v W w hn hx h p))) i

lemma row_ad_a {l : Fin c.L} (hn : 0 < n) (hx : AdX W w l.succ) (p : Fin c.S) (i : Fin n) :
    𝓡 (.row (.inl (.ad (FTag.a l p)))) i = ℛ (.row (.da l p)) i := by
  rw [FNet.reW_ad W w tfF_wf (a := .a l p) (by simp [tfF_ins_eq, tfFins]) i, FTag.sum_univ_succ,
    Net.reW_row_row W w tfNet_wf (a := .da l p) rfl]
  ad_simp
  simp only [row_tu_q W w hn hx, row_tu_k W w hn hx, row_tu_v W w hn hx]
  simp [Fin.sum_univ_succ, Finset.sum_add_distrib]

lemma mom_ad_msx_cs {l : Fin c.L} (hn : 0 < n) (hx : AdX W w l.succ) (p : Fin c.S) :
    𝓜 (.inl (.ad (FTag.msx l.castSucc p))) = sNd c.εN (ℳ (.msx l.castSucc p)) * ℳ (.rA l p) := by
  rw [FNet.momW_ad_list W w tfF_wf hn (b := FTag.msx l.castSucc p) (e := .row (.x l.castSucc p))
    (e' := .row (.x l.castSucc p)) rfl, FTag.sum_univ_succ, Net.momW_mom W w tfNet_wf (a := .rA l p) rfl]
  ad_simp
  simp only [row_ad_a W w hn hx]
  refine Or.inl (congrArg (· / (n : ℝ)) (Finset.sum_congr rfl fun i _ => ?_))
  ring

lemma ins_dx_castSucc (l : Fin c.L) (p : Fin c.S) : (tfNet c).ins (.dx l.castSucc p) =
    .row (.sum ![.row (.dy l p), normBack c.εN (.msx l.castSucc p) (.rA l p) (.gA l) (.row (.da l p))
      (.row (.x l.castSucc p))]) := by
  simp only [tfNet, tfIns, Fin.lastCases_castSucc]

lemma row_ad_x_cs {l : Fin c.L} (hn : 0 < n) (hx : AdX W w l.succ) (p : Fin c.S) (i : Fin n) :
    𝓡 (.row (.inl (.ad (FTag.x l.castSucc p)))) i = ℛ (.row (.dx l.castSucc p)) i := by
  rw [FNet.reW_ad W w tfF_wf (a := .x l.castSucc p) (fun e e' => ins_x_ne_mom _ _ e e') i, FTag.sum_univ_succ,
    Net.reW_row_row W w tfNet_wf (ins_dx_castSucc l p)]
  ad_simp
  simp only [mom_ad_msx_cs W w hn hx, row_ad_a W w hn hx, row_ad_y W w hn hx, normBack, nrm, nbScale, Net.reW_sum2,
    Net.reW_scl, Net.reW_vmul, Matrix.cons_val_zero, Matrix.cons_val_one, sNd]
  ring

lemma tfNet_mgrad : (tfNet c).mgrad = tfMgrad c := rfl

lemma tfNet_vgrad : (tfNet c).vgrad = tfVgrad c := rfl

lemma adX_castSucc {l : Fin c.L} (hn : 0 < n) (hx : AdX W w l.succ) : AdX W w l.castSucc :=
  row_ad_x_cs W w hn hx

lemma adX_last (hn : 0 < n) : AdX W w (Fin.last c.L) :=
  row_ad_x_last W w hn

/-- Every stream's adjoint is `tfNet`'s backward row. -/
theorem adX_all (hn : 0 < n) (l : Fin (c.L + 1)) : AdX W w l :=
  Fin.reverseInduction (adX_last W w hn) (fun _ hx => adX_castSucc W w hn hx) l

theorem mOuterW_eq (k : Mat c.L c.H) (i j : Fin n) :
    (tfNet c).mOuterW W w k i j = (tfF c).net.mOuterW W w k i j := by
  have hn : 0 < n := Fin.pos i
  have hX : ∀ l : Fin c.L, AdX W w l.succ := fun l => adX_all W w hn l.succ
  have hq := fun l h p i => row_ad_q W w hn (hX l) h p i
  have hk := fun l h p i => row_ad_k W w hn (hX l) h p i
  have hv := fun l h p i => row_ad_v W w hn (hX l) h p i
  have ho := fun l h p i => row_ad_o W w hn (hX l) h p i
  have hh := fun l p i => row_ad_hid W w (hX l) p i
  have hd := fun l p i => row_ad_dn W w (hX l) p i
  rw [FNet.mOuterW_eq, FTag.sum_univ_succ]
  cases k <;>
  simp [Net.mOuterW, tfNet_mgrad, tfMgrad, tfF_ins_eq, tfFins, ite_and, row_fw, FE.toRE, FTag.toTag, reW_lip,
    hq, hk, hv, ho, hh, hd] <;>
  rfl

theorem vOuterW_eq (v : Vec c.L c.d c.O) (i : Fin n) :
    (tfNet c).vOuterW W w v i = (tfF c).net.vOuterW W w v i := by
  have hn : 0 < n := Fin.pos i
  have hx := adX_all W w hn 0
  have hz := row_ad_z W w hn
  have hf := mom_ad_f W w hn
  have ha := fun l p i => row_ad_a W w hn (adX_all W w hn (Fin.succ l)) p i
  have hb := fun l p i => row_ad_b W w (adX_all W w hn (Fin.succ l)) p i
  rw [FNet.vOuterW_eq, FTag.sum_univ_succ]
  cases v <;>
  simp [Net.vOuterW, tfNet_vgrad, tfVgrad, tfF_ins_eq, tfFins, FNet.cots, fgnorm, fnrm, fsmul, FE.vjpVec, row_fw,
    mom_fw, FE.toRE, RE.map, FTag.toTag, Net.reW_scl, Net.reW_cst, List.map_ofFn, List.sum_ofFn, Function.comp_def,
    FNet.sum_ite_list, nrm, Net.reW_bmul, hx _ i, hz, hf, ha, hb]
  all_goals first
    | rfl
    | exact Finset.sum_congr rfl fun p _ => mul_comm _ _

/-- `tfNet` and the generated network have the same Adam data. -/
lemma sameAdam : (tfNet c).SameAdam (tfF c).net := ⟨rfl, rfl, rfl, rfl, rfl, rfl, rfl⟩

/-- The hand-written transformer and the generated one take the same Adam steps from every state. -/
theorem tfNet_step_eq (s : ℕ) (S : State (Mat c.L c.H) (Vec c.L c.d c.O) n) :
    (tfNet c).step s S = (tfF c).net.step s S :=
  Net.step_congr sameAdam (mOuterW_eq (c := c)) (vOuterW_eq (c := c)) s S

/-- The hand-written transformer and the generated one have the same Adam runs. -/
theorem tfNet_run_eq (W₀ : Mat c.L c.H → Fin n → Fin n → ℝ) (g : Vec c.L c.d c.O → Fin n → ℝ) (t : ℕ) :
    (tfNet c).run W₀ g t = (tfF c).net.run W₀ g t :=
  Net.run_congr sameAdam (mOuterW_eq (c := c)) (vOuterW_eq (c := c)) W₀ g t

end TensorEngine.Programs.Transformer
