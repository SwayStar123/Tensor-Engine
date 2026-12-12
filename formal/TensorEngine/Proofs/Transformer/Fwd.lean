/- The transformer's forward pass as a forward network (`tfF`, `FNet`): the forward instructions with the derivatives
   of their maps, and the loss Σ_p ℓ_p(f_p) of the output moments. The backward and the gradients are those generated
   by `FNet.net`.

   Derivatives: the RMS scale sN has dσ = −sN³/2 (the derivative within m ≥ 0, which the moments ms ≥ 0 never
   leave), the causal softmax row r has ∂P_r/∂u_j = P_r (δ_rj − P_j) (`causalSoftmaxBackRow` at e_j). -/
import TensorEngine.Proofs.AdamNet.FwdReg
import TensorEngine.Proofs.AttentionLimit.SoftmaxPlx
import TensorEngine.Proofs.NormLimit.ScaleFn
import TensorEngine.Proofs.Transformer.Cfg
import TensorEngine.Proofs.Transformer.Tags

open Finset

noncomputable section

namespace TensorEngine.Programs.Transformer

open AdamNet GenX Ops
open Limits (PseudoLipschitz)

/-! ### Forward expressions with derivatives -/

section Helpers

variable {Tg Vc : Type}

/-- r e for a constant r. -/
def fsmul (r : ℝ) (e : FE Tg Vc) : FE Tg Vc := .lip (fun z => r * z) (fun _ => r) e

/-- The derivative −sN³/2 of the RMS scale sN (for m > 0). -/
def sNd (ε m : ℝ) : ℝ := -1 / 2 * (NormNet.sN ε m * NormNet.sN ε m * NormNet.sN ε m)

/-- The RMS norm scale sN(ms) times e, ms the mean-square moment instruction (row expression). -/
def nrm (ε : ℝ) (ms : Tg) (e : RE Tg Vc) : RE Tg Vc := .scl (fun u : Fin 1 → ℝ => NormNet.sN ε (u 0)) (fun _ => ms) e

/-- `rmsnormGain ε γ x` (row expression). -/
def gnorm (ε : ℝ) (γ : Vc) (ms : Tg) (e : RE Tg Vc) : RE Tg Vc := .vmul γ (nrm ε ms e)

/-- The RMS norm scale sN(ms) times e, ms the mean-square moment instruction. -/
def fnrm (ε : ℝ) (ms : Tg) (e : FE Tg Vc) : FE Tg Vc :=
  .scl (fun u : Fin 1 → ℝ => NormNet.sN ε (u 0)) (fun _ u => sNd ε (u 0)) (fun _ => ms) e

/-- `rmsnormGain ε γ x`. -/
def fgnorm (ε : ℝ) (γ : Vc) (ms : Tg) (e : FE Tg Vc) : FE Tg Vc := .vmul γ (fnrm ε ms e)

end Helpers

/-- ∂P_r/∂u_j of the causal softmax row p: P_r (δ_rj − P_j). -/
def smPartial {S : ℕ} (p r j : Fin S) (u : Fin S → ℝ) : ℝ :=
  causalSoftmaxBackRow p u (fun j' => if j' = j then 1 else 0) r

variable (c : Cfg)

/-- The group of a vector parameter. -/
def Vec.group : Vec c.L c.d c.O → Group c.L c.H
  | .emb _ => .embed
  | .rd _ => .readout
  | .gA l => .gainA l
  | .gM l => .gainM l
  | .gF => .gainF

/-- The forward instructions, with derivatives. -/
def tfFins : FTag c.L c.H c.S c.O →
    FIns (FTag c.L c.H c.S c.O) (Mat c.L c.H) (Vec c.L c.d c.O)
  | .x l p => Fin.cases (motive := fun _ => FIns (FTag c.L c.H c.S c.O) (Mat c.L c.H) (Vec c.L c.d c.O))
      (.row (.sum fun a => fsmul (c.x p a) (.vpar (.emb a))))
      (fun l => .row (.sum ![.row (.y l p), fsmul c.res (.row (.dn l p))])) l
  | .msx l p => .mom (.row (.x l p)) (.row (.x l p))
  | .a l p => .row (fgnorm c.εN (.gA l) (.msx l.castSucc p) (.row (.x l.castSucc p)))
  | .q l h p => .fwd (.q l h) (.row (.a l p))
  | .k l h p => .fwd (.k l h) (.row (.a l p))
  | .v l h p => .fwd (.v l h) (.row (.a l p))
  | .s l h p r => .mom (.row (.q l h p)) (.row (.k l h r))
  | .A l h p => .row (.sum fun r => .scl (fun u => causalSoftmaxRow p u r) (fun j => smPartial p r j)
      (FTag.s l h p) (.row (.v l h r)))
  | .o l h p => .fwd (.o l h) (.row (.A l h p))
  | .y l p => .row (.sum ![.row (.x l.castSucc p), fsmul c.res (.sum fun h => .row (.o l h p))])
  | .msy l p => .mom (.row (.y l p)) (.row (.y l p))
  | .b l p => .row (fgnorm c.εN (.gM l) (.msy l p) (.row (.y l p)))
  | .hid l p => .fwd (.up l) (.row (.b l p))
  | .dn l p => .fwd (.down l) (.lip c.act c.dact (.row (.hid l p)))
  | .z p => .row (fgnorm c.εN .gF (.msx (Fin.last c.L) p) (.row (.x (Fin.last c.L) p)))
  | .f p o => .mom (.vpar (.rd o)) (.row (.z p))

/-- The output moment f_po as the index of the loss's argument. -/
def lossIdx : Fin c.S × Fin c.O ≃ Fin (c.S * c.O) := finProdFinEquiv

/-- The block groups' epsilons carry the depth factor 1/L (`Cfg.epsN`). -/
def tfFveps : Vec c.L c.d c.O → ℝ
  | .gA l => c.eps (.gainA l) / c.L
  | .gM l => c.eps (.gainM l) / c.L
  | v => c.eps (Vec.group c v)

/-- The transformer's forward network: the loss Σ_p ℓ_p(f_p) of the K = S O output moments f_po, with the partials
    ℓ_p'(f_p)_o (`Cfg.dl`); gains start at 1, embedding columns and readout rows iid N(0, 1). -/
def tfF : FNet (FTag c.L c.H c.S c.O) (Mat c.L c.H) (Vec c.L c.d c.O) where
  N := fnumbering c.L c.H c.S c.O
  ins := tfFins c
  K := c.S * c.O
  loss i := .f ((lossIdx c).symm i).1 ((lossIdx c).symm i).2
  ℓ m := ∑ p, c.loss p fun o => m (lossIdx c (p, o))
  dℓ i m := c.dl ((lossIdx c).symm i).1 (fun o => m (lossIdx c (((lossIdx c).symm i).1, o))) ((lossIdx c).symm i).2
  vinit := fun
    | .emb _ => none
    | .rd _ => none
    | _ => some 1
  β₁ := c.β₁
  β₂ := c.β₂
  mlr k := c.lr (.mat k)
  meps k := c.eps (.mat k) / c.L
  vlr v := c.lr (Vec.group c v)
  veps := tfFveps c

variable {c}

lemma tfF_ins_eq : (tfF c).ins = tfFins c := rfl

lemma tfF_loss (q : Fin (tfF c).K) :
    (tfF c).loss q = .f ((lossIdx c).symm q).1 ((lossIdx c).symm q).2 := rfl

lemma tfF_dℓ (q : Fin (tfF c).K) (m : Fin (tfF c).K → ℝ) : (tfF c).dℓ q m =
    c.dl ((lossIdx c).symm q).1 (fun o => m (lossIdx c (((lossIdx c).symm q).1, o))) ((lossIdx c).symm q).2 := rfl

/-! ### The gauge: the IR's width-n rates are `Cfg.lrN` / `Cfg.epsN` -/

lemma tfF_mlr_gauge (n : ℕ) (k : Mat c.L c.H) : (tfF c).mlr k / Real.sqrt n = c.lrN n (.mat k) := rfl

lemma tfF_meps_gauge (n : ℕ) (k : Mat c.L c.H) :
    (tfF c).meps k / (n * Real.sqrt n) = c.epsN n (.mat k) := by
  simp only [tfF, Cfg.epsN, div_div, mul_assoc]

lemma tfF_vlr_gauge (n : ℕ) (v : Vec c.L c.d c.O) : (tfF c).vlr v = c.lrN n (Vec.group c v) := by
  cases v <;> rfl

lemma tfF_veps_gauge (n : ℕ) (v : Vec c.L c.d c.O) : (tfF c).veps v / n = c.epsN n (Vec.group c v) := by
  cases v <;> simp only [tfF, tfFveps, Vec.group, Cfg.epsN, div_div]

/-! ### Well-formedness -/

/-- Unfold the reads and ranks of a forward instruction, then compare ranks. -/
local macro "wf_tac" : tactic => `(tactic| (
  simp [tfF, tfFins, FIns.Reads, FE.Reads, fgnorm, fnrm, fsmul, FTag.rk, Fin.forall_fin_succ] <;>
  (repeat' (first | intro _ | apply And.intro)) <;> (try split_ifs) <;> omega))

theorem tfF_wf : (tfF c).WF := by
  intro t
  cases t
  case x l p => cases l using Fin.cases <;> wf_tac
  all_goals wf_tac

/-! ### Regularity -/

lemma plx_sN {ε : ℝ} (hε : 0 < ε) : Plx fun u : Fin 1 → ℝ => NormNet.sN ε (u 0) :=
  (plx_coord 0).comp (NormNet.sN_lip hε)

lemma pl_sN {ε : ℝ} (hε : 0 < ε) : ∃ L p, PseudoLipschitz (fun u : Fin 1 → ℝ => NormNet.sN ε (u 0)) L p :=
  (plx_sN hε).pl

lemma pl_softmax {S : ℕ} (p r : Fin S) : ∃ L q, PseudoLipschitz (fun u => causalSoftmaxRow p u r) L q :=
  ⟨2, 0, AttnNet.softmaxRow_pl p r⟩

lemma pl_dl (hc : Reg c) (p : Fin c.S) (o : Fin c.O) : ∃ L q, PseudoLipschitz (fun u => c.dl p u o) L q := by
  obtain ⟨K, hK⟩ := hc.dl p
  refine ⟨K, 0, fun u u' => ?_⟩
  rw [pow_zero, mul_one, ← Real.norm_eq_abs, ← Pi.sub_apply]
  exact (norm_le_pi_norm _ o).trans (hK.norm_sub_le u u')

lemma Mat.L_pos {L H : ℕ} : Mat L H → 0 < L
  | .q l _ | .k l _ | .v l _ | .o l _ | .up l | .down l => l.pos

lemma pl_smPartial {S : ℕ} (p r j : Fin S) : ∃ L q, PseudoLipschitz (smPartial p r j) L q :=
  (AttnNet.plx_softmaxBack (sc := fun j (u : Fin S → ℝ) => u j) (dp := fun j' _ => if j' = j then 1 else 0)
    (fun _ => plx_coord _) (fun _ => plx_const _) p r).pl

lemma pl_sNd {ε : ℝ} (hε : 0 < ε) : ∃ L p, PseudoLipschitz (fun u : Fin 1 → ℝ => sNd ε (u 0)) L p := by
  have hs : Plx fun u : Fin 1 → ℝ => NormNet.sN ε (u 0) := (plx_coord 0).comp (NormNet.sN_lip hε)
  exact ((plx_const (-1 / 2)).mul ((hs.mul hs).mul hs)).pl

lemma reg_const (r : ℝ) : (∃ B, |r| ≤ B) ∧ Lip fun _ : ℝ => r :=
  ⟨⟨_, le_rfl⟩, 0, le_rfl, fun x y => by simp⟩

/-- Unfold the regularity of a forward instruction; every map is regular under `Reg`. -/
local macro "freg_tac" hc:term : tactic => `(tactic| (
  simp [tfF, tfFins, FNet.Bdd, FIns.Reg, FE.Reg, fgnorm, fnrm, fsmul, Fin.forall_fin_succ, lip_const_mul, reg_const,
    pl_sN ($hc).εN, pl_sNd ($hc).εN, pl_softmax, pl_smPartial, ($hc).act, ($hc).dact, ($hc).dactB]))

theorem tfF_reg (hc : Reg c) : (tfF c).Reg where
  β₂pos := hc.β₂pos
  β₂lt := hc.β₂lt
  meps k := div_pos (hc.eps _) (Nat.cast_pos.2 k.L_pos)
  veps v := by
    cases v
    case gA l => exact div_pos (hc.eps _) (Nat.cast_pos.2 l.pos)
    case gM l => exact div_pos (hc.eps _) (Nat.cast_pos.2 l.pos)
    all_goals exact hc.eps _
  ins a := by
    cases a
    case x l p => cases l using Fin.cases <;> freg_tac hc
    all_goals freg_tac hc
  dℓ i := by
    obtain ⟨L, q, h⟩ := pl_dl hc ((lossIdx c).symm i).1 ((lossIdx c).symm i).2
    exact Plx.pl (LocPL.comp_pl h (F := fun o (_ : ℝ) (m : Fin (c.S * c.O) → ℝ) =>
      m (lossIdx c (((lossIdx c).symm i).1, o))) fun o => plx_coord _)

theorem tfF_netWf : (tfF c).net.WF := FNet.net_wf tfF_wf

/-- The forward network at zero lr: step-0 limit rows are those of this network. -/
abbrev tfZ (c : Cfg) := (tfF c).scaleLr 0

lemma tfZ_ins_eq : (tfZ c).ins = tfFins c := rfl

theorem tfZ_wf : (tfZ c).WF := tfF_wf

theorem tfZ_netWf : (tfZ c).net.WF := FNet.net_wf tfZ_wf

theorem tfZ_netReg (hc : Reg c) : (tfZ c).net.Reg := FNet.net_reg (F := tfZ c) (let h := tfF_reg hc; ⟨h.β₂pos, h.β₂lt,
  h.meps, h.veps, h.ins, h.dℓ⟩)

theorem tfF_netReg (hc : Reg c) : (tfF c).net.Reg := FNet.net_reg (tfF_reg hc)

end TensorEngine.Programs.Transformer
