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

lemma reW_lip {G : Type} [Fintype G] (N : Net G (Mat c.L c.H) (Vec c.L c.d c.O)) (g : ℝ → ℝ) (e : RE G _) (i : Fin n) :
    N.reW W w (.lip g e) i = g (N.reW W w e i) := rfl

lemma row_fw (a : FTag c.L c.H c.S c.O) (i : Fin n) : 𝓡 (.row (.inl (.fw a))) i = ℛ (.row a.toTag) i :=
  (tfF_pass W w a).2 i

lemma mom_fw (a : FTag c.L c.H c.S c.O) : 𝓜 (.inl (.fw a)) = ℳ a.toTag := tfF_momW W w a

/-- The simp set evaluating the pushes of the generated adjoints. -/
local macro "ad_simp" : tactic => `(tactic| simp [FNet.cots, FNet.momTerms, tfF_ins_eq, tfFins,
  fgnorm, fnrm, fsmul, FE.vjpRow, FE.vjpMom, FE.vjpVec, tfF_loss, tfF_dℓ, List.map_ofFn, Function.comp_def, RE.map,
  FE.toRE, reW_ite, Net.reW_cst, Net.reW_sum, Net.reW_scl, Net.reW_vmul, Net.reW_bmul, reW_lip, row_fw, mom_fw,
  FTag.toTag, ite_and, Finset.sum_add_distrib])

lemma mom_ad_f (hn : 0 < n) (p : Fin c.S) (o : Fin c.O) :
    𝓜 (.inl (.ad (FTag.f p o))) = c.dl p (fun o' => ℳ (.f p o')) o := by
  rw [FNet.momW_ad_list W w tfF_wf hn (b := FTag.f p o) (e := .vpar (.rd o)) (e' := .row (.z p)) rfl, FTag.sum_univ_succ]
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

lemma mom_ad_msx_last (hn : 0 < n) (hz : ∀ p i, 𝓡 (.row (.inl (.ad (FTag.z p)))) i = ℛ (.row (.dz p)) i)
    (p : Fin c.S) : 𝓜 (.inl (.ad (FTag.msx (Fin.last c.L) p))) = sNd c.εN (ℳ (.msx (Fin.last c.L) p)) * ℳ (.rF p) := by
  rw [FNet.momW_ad_list W w tfF_wf hn (b := FTag.msx (Fin.last c.L) p) (e := .row (.x (Fin.last c.L) p))
    (e' := .row (.x (Fin.last c.L) p)) rfl, FTag.sum_univ_succ,
    Net.momW_mom W w tfNet_wf (a := .rF p) rfl]
  ad_simp
  refine Or.inl (congrArg (· / (n : ℝ)) (Finset.sum_congr rfl fun i _ => ?_))
  rw [hz]
  ring

lemma ins_x_ne_mom (l : Fin (c.L + 1)) (p : Fin c.S) (e e' : FE (FTag c.L c.H c.S c.O) (Vec c.L c.d c.O)) :
    (tfF c).ins (.x l p) ≠ .mom e e' := by
  rw [tfF_ins_eq]
  cases l using Fin.cases <;> simp [tfFins]

lemma ins_dx_last (p : Fin c.S) : (tfNet c).ins (.dx (Fin.last c.L) p) =
    .row (normBack c.εN (.msx (Fin.last c.L) p) (.rF p) .gF (.row (.dz p)) (.row (.x (Fin.last c.L) p))) := by
  simp only [tfNet, tfIns, Fin.lastCases_last]

lemma row_ad_x_last (hn : 0 < n) (hz : ∀ p i, 𝓡 (.row (.inl (.ad (FTag.z p)))) i = ℛ (.row (.dz p)) i)
    (p : Fin c.S) (i : Fin n) : 𝓡 (.row (.inl (.ad (FTag.x (Fin.last c.L) p)))) i = ℛ (.row (.dx (Fin.last c.L) p)) i := by
  rw [FNet.reW_ad W w tfF_wf (a := .x (Fin.last c.L) p) (fun e e' => ins_x_ne_mom _ _ e e') i, FTag.sum_univ_succ,
    Net.reW_row_row W w tfNet_wf (ins_dx_last p)]
  ad_simp
  simp only [mom_ad_msx_last W w hn hz, hz, normBack, nrm, nbScale, Net.reW_sum2, Net.reW_scl, Net.reW_vmul,
    Matrix.cons_val_zero, Matrix.cons_val_one, sNd]
  ring

end TensorEngine.Programs.Transformer
