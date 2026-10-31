/- The transformer of `Transformer/Net.lean` as an AdamNet network (`tfNet`): its instructions (labels `Tag`, plan
   §3.2), gradients, inits and per-group Adam rates. Backward rows are n times the network's loss gradients.

   Row expressions of the ops (finite width, coordinate i):
   * `rmsnormGain ε γ x` = γ ⊙ sN(ms) x with ms = ⟨x, x⟩_n a moment and sN(m) = 1/√(max m 0 + ε) (`NormNet.sN`,
     Lipschitz; equal to 1/√(m + ε) at ms ≥ 0) (`gnorm`); its backward to x for the gradient g is
     γ ⊙ g sN(ms) − x τ sN(ms)³, τ = ⟨γ ⊙ g, x⟩_n the radial moment (`normBack`);
   * `attendMap (causalSoftmax s) V`, `attendBackV`, `contractBackA` / `B`: sums over positions of rows scaled by the
     softmax (or its backward `sBack`) of the score moments s and the moments dP = ⟨n dA, V⟩_n = `attendBackP`;
   * the readout f_po = ⟨R_o, z_p⟩_n (R iid N(0, 1), multiplier 1/n) and n ∂L/∂z_p = Σ_o ℓ_p'(f_p)_o R_o;
   * the residual factor c₀/L and the embedding inputs x_pa as constant multipliers (`smul`).
   Gradients (`Outer`): matrix W with forward use W in/√n on inputs in_p and output gradients δ_p has
   Σ_p (n δ_p) ⊗ in_p / (n√n); a vector parameter Σ_p (n δ_p) ⊙ in_p / n (gains: in = rmsnorm; embedding column a:
   in = x_pa; readout: n δ = ℓ_p'(f_p)_o, in = z_p).
   Gauge: the IR's rates (matrices lr mlr/√n, eps meps/(n√n); vectors lr vlr, eps veps/n) are `Cfg.lrN` / `Cfg.epsN`
   with the depth factor 1/L of the block epsilons in the data (`mlr_gauge` ... `veps_gauge`). -/
import TensorEngine.Proofs.Transformer.Tags
import TensorEngine.Proofs.Transformer.Cfg
import TensorEngine.Proofs.AdamNet.Defs
import TensorEngine.Proofs.AttentionLimit.Softmax
import TensorEngine.Proofs.NormLimit.Scale
import TensorEngine.Proofs.Programs.Adam.IdealPL
import TensorEngine.OpsReal.Attention

open Finset

noncomputable section

namespace TensorEngine.Programs.Transformer

open AdamNet GenX Ops
open Limits (PseudoLipschitz)

/-! ### Row-expression helpers -/

section Helpers

variable {Tg Vc : Type}

/-- r e for a constant r. -/
def smul (r : ℝ) (e : RE Tg Vc) : RE Tg Vc := .lip (fun z => r * z) e

/-- The RMS norm scale sN(ms) times e, ms the mean-square moment instruction. -/
def nrm (ε : ℝ) (ms : Tg) (e : RE Tg Vc) : RE Tg Vc := .scl (fun u : Fin 1 → ℝ => NormNet.sN ε (u 0)) (fun _ => ms) e

/-- `rmsnormGain ε γ x`. -/
def gnorm (ε : ℝ) (γ : Vc) (ms : Tg) (e : RE Tg Vc) : RE Tg Vc := .vmul γ (nrm ε ms e)

/-- The radial term's scale −τ sN(ms)³ of the RMS norm backward (u 0 = ms, u 1 = τ). -/
def nbScale (ε : ℝ) (u : Fin 2 → ℝ) : ℝ := -(u 1 * (NormNet.sN ε (u 0) * NormNet.sN ε (u 0) * NormNet.sN ε (u 0)))

/-- `rmsnormGainVjp ε γ g x`: γ ⊙ g sN(ms) − x τ sN(ms)³, τ = ⟨γ ⊙ g, x⟩_n the radial moment instruction. -/
def normBack (ε : ℝ) (ms τ : Tg) (γ : Vc) (g e : RE Tg Vc) : RE Tg Vc :=
  .sum ![nrm ε ms (.vmul γ g), .scl (nbScale ε) ![ms, τ] e]

end Helpers

/-- The causal softmax backward weight of query p, key r from the scores (u ∘ castAdd) and the moments dP
    (u ∘ natAdd) of row p. -/
def sBack {S : ℕ} (p r : Fin S) (u : Fin (S + S) → ℝ) : ℝ :=
  causalSoftmaxBackRow p (fun j => u (Fin.castAdd S j)) (fun j => u (Fin.natAdd S j)) r

/-! ### The network -/

variable (c : Cfg)

/-- The group of a vector parameter. -/
def Vec.group : Vec c.L c.d c.O → Group c.L c.H
  | .emb _ => .embed
  | .rd _ => .readout
  | .gA l => .gainA l
  | .gM l => .gainM l
  | .gF => .gainF

/-- The instructions. -/
def ins : Tag c.L c.H c.S c.O → Ins (Tag c.L c.H c.S c.O) (Mat c.L c.H) (Vec c.L c.d c.O)
  | .x l p => Fin.cases (motive := fun _ => Ins (Tag c.L c.H c.S c.O) (Mat c.L c.H) (Vec c.L c.d c.O))
      (.row (.sum fun a => smul (c.x p a) (.vpar (.emb a))))
      (fun l => .row (.sum ![.row (.y l p), smul c.res (.row (.dn l p))])) l
  | .msx l p => .mom (.row (.x l p)) (.row (.x l p))
  | .a l p => .row (gnorm c.εN (.gA l) (.msx l.castSucc p) (.row (.x l.castSucc p)))
  | .q l h p => .fwd (.q l h) (.row (.a l p))
  | .k l h p => .fwd (.k l h) (.row (.a l p))
  | .v l h p => .fwd (.v l h) (.row (.a l p))
  | .s l h p r => .mom (.row (.q l h p)) (.row (.k l h r))
  | .A l h p => .row (.sum fun r => .scl (fun u => causalSoftmaxRow p u r) (Tag.s l h p) (.row (.v l h r)))
  | .o l h p => .fwd (.o l h) (.row (.A l h p))
  | .y l p => .row (.sum ![.row (.x l.castSucc p), smul c.res (.sum fun h => .row (.o l h p))])
  | .msy l p => .mom (.row (.y l p)) (.row (.y l p))
  | .b l p => .row (gnorm c.εN (.gM l) (.msy l p) (.row (.y l p)))
  | .hid l p => .fwd (.up l) (.row (.b l p))
  | .dn l p => .fwd (.down l) (.lip c.act (.row (.hid l p)))
  | .z p => .row (gnorm c.εN .gF (.msx (Fin.last c.L) p) (.row (.x (Fin.last c.L) p)))
  | .f p o => .mom (.vpar (.rd o)) (.row (.z p))
  | .dz p => .row (.sum fun o => .scl (fun u => c.dl p u o) (Tag.f p) (.vpar (.rd o)))
  | .rF p => .mom (.vmul .gF (.row (.dz p))) (.row (.x (Fin.last c.L) p))
  | .dx l p => Fin.lastCases (motive := fun _ => Ins (Tag c.L c.H c.S c.O) (Mat c.L c.H) (Vec c.L c.d c.O))
      (.row (normBack c.εN (.msx (Fin.last c.L) p) (.rF p) .gF (.row (.dz p)) (.row (.x (Fin.last c.L) p))))
      (fun l => .row (.sum ![.row (.dy l p),
        normBack c.εN (.msx l.castSucc p) (.rA l p) (.gA l) (.row (.da l p)) (.row (.x l.castSucc p))])) l
  | .dd l p => .bwd (.down l) (smul c.res (.row (.dx l.succ p)))
  | .dh l p => .row (.bmul c.dact (.row (.hid l p)) (.row (.dd l p)))
  | .db l p => .bwd (.up l) (.row (.dh l p))
  | .rM l p => .mom (.vmul (.gM l) (.row (.db l p))) (.row (.y l p))
  | .dy l p => .row (.sum ![.row (.dx l.succ p),
      normBack c.εN (.msy l p) (.rM l p) (.gM l) (.row (.db l p)) (.row (.y l p))])
  | .dA l h p => .bwd (.o l h) (smul c.res (.row (.dy l p)))
  | .dP l h p r => .mom (.row (.dA l h p)) (.row (.v l h r))
  | .dv l h r => .row (.sum fun p => .scl (fun u => causalSoftmaxRow p u r) (Tag.s l h p) (.row (.dA l h p)))
  | .dq l h p => .row (.sum fun r => .scl (sBack p r) (Fin.append (Tag.s l h p) (Tag.dP l h p)) (.row (.k l h r)))
  | .dk l h r => .row (.sum fun p => .scl (sBack p r) (Fin.append (Tag.s l h p) (Tag.dP l h p)) (.row (.q l h p)))
  | .bq l h p => .bwd (.q l h) (.row (.dq l h p))
  | .bk l h p => .bwd (.k l h) (.row (.dk l h p))
  | .bv l h p => .bwd (.v l h) (.row (.dv l h p))
  | .da l p => .row (.sum fun h => .sum ![.row (.bq l h p), .row (.bk l h p), .row (.bv l h p)])
  | .rA l p => .mom (.vmul (.gA l) (.row (.da l p))) (.row (.x l.castSucc p))

/-- The matrix gradients (`Weights.gradW`): Σ_p (n δ_p) ⊗ in_p. -/
def mgrad : Mat c.L c.H → Outer (Tag c.L c.H c.S c.O) (Vec c.L c.d c.O)
  | .q l h => ⟨c.S, fun p => .row (.dq l h p), fun p => .row (.a l p)⟩
  | .k l h => ⟨c.S, fun p => .row (.dk l h p), fun p => .row (.a l p)⟩
  | .v l h => ⟨c.S, fun p => .row (.dv l h p), fun p => .row (.a l p)⟩
  | .o l h => ⟨c.S, fun p => smul c.res (.row (.dy l p)), fun p => .row (.A l h p)⟩
  | .up l => ⟨c.S, fun p => .row (.dh l p), fun p => .row (.b l p)⟩
  | .down l => ⟨c.S, fun p => smul c.res (.row (.dx l.succ p)), fun p => .lip c.act (.row (.hid l p))⟩

/-- The vector gradients (`State.step`): Σ_p (n δ_p) ⊙ in_p. -/
def vgrad : Vec c.L c.d c.O → Outer (Tag c.L c.H c.S c.O) (Vec c.L c.d c.O)
  | .emb a => ⟨c.S, fun p => .row (.dx 0 p), fun p => .cst (c.x p a)⟩
  | .rd o => ⟨c.S, fun p => .scl (fun u => c.dl p u o) (Tag.f p) (.cst 1), fun p => .row (.z p)⟩
  | .gA l => ⟨c.S, fun p => .row (.da l p), fun p => nrm c.εN (.msx l.castSucc p) (.row (.x l.castSucc p))⟩
  | .gM l => ⟨c.S, fun p => .row (.db l p), fun p => nrm c.εN (.msy l p) (.row (.y l p))⟩
  | .gF => ⟨c.S, fun p => .row (.dz p), fun p => nrm c.εN (.msx (Fin.last c.L) p) (.row (.x (Fin.last c.L) p))⟩

/-- The block groups' epsilons carry the depth factor 1/L (`Cfg.epsN`). -/
def veps : Vec c.L c.d c.O → ℝ
  | .gA l => c.eps (.gainA l) / c.L
  | .gM l => c.eps (.gainM l) / c.L
  | v => c.eps (Vec.group c v)

/-- The transformer as an AdamNet network: gains start at 1, embedding columns and readout rows iid N(0, 1). -/
def tfNet : Net (Tag c.L c.H c.S c.O) (Mat c.L c.H) (Vec c.L c.d c.O) where
  N := numbering c.L c.H c.S c.O
  ins := ins c
  mgrad := mgrad c
  vgrad := vgrad c
  vinit := fun
    | .emb _ => none
    | .rd _ => none
    | _ => some 1
  β₁ := c.β₁
  β₂ := c.β₂
  mlr := fun k => c.lr (.mat k)
  meps := fun k => c.eps (.mat k) / c.L
  vlr := fun v => c.lr (Vec.group c v)
  veps := veps c

/-! ### The gauge: the IR's width-n rates are `Cfg.lrN` / `Cfg.epsN` -/

variable {c}

lemma mlr_gauge (n : ℕ) (k : Mat c.L c.H) : (tfNet c).mlr k / Real.sqrt n = c.lrN n (.mat k) := rfl

lemma meps_gauge (n : ℕ) (k : Mat c.L c.H) : (tfNet c).meps k / (n * Real.sqrt n) = c.epsN n (.mat k) := by
  simp only [tfNet, Cfg.epsN, div_div, mul_assoc]

lemma vlr_gauge (n : ℕ) (v : Vec c.L c.d c.O) : (tfNet c).vlr v = c.lrN n (Vec.group c v) := by
  cases v <;> rfl

lemma veps_gauge (n : ℕ) (v : Vec c.L c.d c.O) : (tfNet c).veps v / n = c.epsN n (Vec.group c v) := by
  cases v <;> simp only [tfNet, veps, Vec.group, Cfg.epsN, div_div]

/-! ### Well-formedness: every instruction reads earlier ranks -/

/-- Unfold the reads and ranks of an instruction, then compare ranks. -/
local macro "wf_tac" : tactic => `(tactic| (
  simp [tfNet, ins, Ins.Reads, RE.Reads, gnorm, normBack, nrm, smul, Tag.rk, Tag.bw, Fin.forall_fin_succ,
    Fin.forall_fin_add, Fin.append_left, Fin.append_right, -Fin.natAdd_eq_addNat] <;>
  (repeat' (first | intro _ | apply And.intro)) <;> (try split_ifs) <;> omega))

theorem tfNet_wf : (tfNet c).WF := by
  intro t
  cases t
  case x l p => cases l using Fin.cases <;> wf_tac
  case dx l p => cases l using Fin.lastCases <;> wf_tac
  all_goals wf_tac

/-! ### Regularity -/

lemma lip_const_mul (r : ℝ) : Lip fun z => r * z :=
  ⟨|r|, abs_nonneg r, fun x y => by rw [← mul_sub, abs_mul]⟩

lemma lip_neg : Lip fun z : ℝ => -z :=
  ⟨1, zero_le_one, fun x y => by rw [neg_sub_neg, abs_sub_comm, one_mul]⟩

section PL

variable {ε : ℝ} (hε : 0 < ε)
include hε

lemma plx_sN : Plx fun u : Fin 1 → ℝ => NormNet.sN ε (u 0) := (plx_coord 0).comp (NormNet.sN_lip hε)

lemma pl_sN : ∃ L p, PseudoLipschitz (fun u : Fin 1 → ℝ => NormNet.sN ε (u 0)) L p := (plx_sN hε).pl

lemma pl_nbScale : ∃ L p, PseudoLipschitz (nbScale ε) L p := by
  have hs : Plx fun u : Fin 2 → ℝ => NormNet.sN ε (u 0) := (plx_coord 0).comp (NormNet.sN_lip hε)
  exact (((plx_coord 1).mul ((hs.mul hs).mul hs)).comp lip_neg).pl

end PL

lemma pl_softmax {S : ℕ} (p r : Fin S) : ∃ L q, PseudoLipschitz (fun u => causalSoftmaxRow p u r) L q :=
  ⟨2, 0, AttnNet.softmaxRow_pl p r⟩

lemma pl_sBack {S : ℕ} (p r : Fin S) : ∃ L q, PseudoLipschitz (sBack p r) L q := by
  have hP : ∀ k, Plx fun u : Fin (S + S) → ℝ => causalSoftmaxRow p (fun j => u (Fin.castAdd S j)) k := fun k =>
    AdamMlp.Plx.comp_vec (AttnNet.softmaxRow_pl p k) fun j => plx_coord _
  have he : sBack p r = fun u => causalSoftmaxRow p (fun j => u (Fin.castAdd S j)) r *
      (u (Fin.natAdd S r) - ∑ j, u (Fin.natAdd S j) * causalSoftmaxRow p (fun j => u (Fin.castAdd S j)) j) :=
    funext fun u => causalSoftmaxBackRow_apply _ _ _ _
  rw [he]
  exact ((hP r).mul ((plx_coord _).sub (AdamMlp.Plx.sum _ fun j _ => (plx_coord _).mul (hP j)))).pl

lemma pl_dl (hc : Reg c) (p : Fin c.S) (o : Fin c.O) : ∃ L q, PseudoLipschitz (fun u => c.dl p u o) L q := by
  obtain ⟨K, hK⟩ := hc.dl p
  refine ⟨K, 0, fun u u' => ?_⟩
  rw [pow_zero, mul_one, ← Real.norm_eq_abs, ← Pi.sub_apply]
  exact (norm_le_pi_norm _ o).trans (hK.norm_sub_le u u')

lemma Mat.L_pos {L H : ℕ} : Mat L H → 0 < L
  | .q l _ | .k l _ | .v l _ | .o l _ | .up l | .down l => l.pos

/-- Unfold the regularity of an instruction or gradient; every map is regular under `Reg`. -/
local macro "reg_tac" hc:term : tactic => `(tactic| (
  simp [tfNet, ins, mgrad, vgrad, Ins.Reg, RE.Reg, Outer.Reg, Net.Bdd, gnorm, normBack, nrm, smul, Fin.forall_fin_succ,
    lip_const_mul, pl_sN ($hc).εN, pl_nbScale ($hc).εN, pl_softmax, pl_sBack, pl_dl $hc, ($hc).act, ($hc).dact,
    ($hc).dactB]))

theorem tfNet_reg (hc : Reg c) : (tfNet c).Reg where
  β₁nonneg := hc.β₁nonneg
  β₁lt := hc.β₁lt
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
    case x l p => cases l using Fin.cases <;> reg_tac hc
    case dx l p => cases l using Fin.lastCases <;> reg_tac hc
    all_goals reg_tac hc
  mgrad k := by cases k <;> reg_tac hc
  vgrad v := by cases v <;> reg_tac hc

end TensorEngine.Programs.Transformer
