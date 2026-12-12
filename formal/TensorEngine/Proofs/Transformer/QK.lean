/- W_Q, W_K and the attention pattern do not move at step 1 (G3): the executed AdamNet run of the
   transformer (`(tfF c).net`), by two sign flips of the frozen ideal program (`AdamNet.Parity`).

   (1) R → −R (the readout rows' free inits): at step 0 the forward rows and their moments are even, the outputs f
       odd, the adjoints of the rows and the transposed uses and pair moments odd (`parityR`; the loss partials, the
       adjoint of f, are even constants), so every dP₀ = ⟨dA₀, v₀⟩_n, the adjoint of the score moment, has limit 0
       (`dP0_zero`).
   (2) W_Q^{lh} → −W_Q^{lh}: with dP₀* = 0 the pushes of the score moments' adjoints vanish in the frozen program,
       so the step-0 adjoints of q and k and the uses bq, bk are zero; the step-1 uses of W_Q and W_K have zero own
       factors, and the step-1 query of head (l, h) is odd, everything else up to its scores even (`parityQ`). So
       the step-1 own updates of W_Q and W_K have mean square → 0, the step-1 scores → 0 and the step-1 attention →
       causal-uniform (continuity of the causal softmax) (`transformer_adam_qk_step1`). -/
import TensorEngine.Proofs.AdamNet.FwdParity
import TensorEngine.Proofs.Transformer.Fwd
import TensorEngine.Proofs.AttentionLimit.Limit

open Finset

noncomputable section

namespace TensorEngine.Programs.Transformer

open AdamNet GenX InProb

variable (c : Cfg)

/-! ### R → −R -/

/-- The classes at step 0 under R → −R: forward rows and their moments even, the outputs odd; the adjoints,
    transposed uses and pair moments odd, but the adjoint of f (the loss partial, a constant) even. -/
def rhoR : (tfF c).GTag → SignType
  | .inl (.fw (.f ..)) => -1
  | .inl (.fw _) | .inl (.ad (.f ..)) => 1
  | _ => -1

/-- The readout rows are odd, the other vector parameters even. -/
def rhoRv : Vec c.L c.d c.O → SignType
  | .rd _ => -1
  | _ => 1

/-- The flip of the readout rows' free inits. -/
def flipR : Vec c.L c.d c.O → Bool
  | .rd _ => true
  | _ => false

/-- The step-0 slots. -/
abbrev J0 : ℕ := Fintype.card (Vec c.L c.d c.O) + Fintype.card (tfF c).GTag

variable {c}

lemma imp_not_imp (P Q R : Prop) : ((¬P → Q) → R) ↔ (P → R) ∧ (Q → R) := by tauto

local macro "cots_tac" : tactic => `(tactic| simp [FNet.cots, tfF_ins_eq, tfFins, fgnorm, fnrm, fsmul, FE.Tame, FE.toRE,
  FE.Avoids, FE.NoScl, RE.HasPar, rhoR, rhoRv, Refines, Fin.forall_fin_succ, GPar.one, Function.comp_def, RE.map, FNet.fw, imp_not_imp, forall_and, forall_eq, forall_eq'])

theorem tame_R : (tfF c).Tame (rhoR c) (rhoRv c) := fun c' => by
  cases c'
  case x l q => cases l using Fin.cases <;> cots_tac
  all_goals cots_tac

theorem cot_R : ∀ c', ∀ p ∈ (tfF c).cots c', ∀ a, ¬ p.1.Avoids a →
    p.2.HasPar (rhoR c ∘ Sum.inl) (rhoRv c) (rhoR c (.inl (.ad a))) := fun c' => by
  cases c'
  case x l q => cases l using Fin.cases <;> cots_tac
  all_goals cots_tac

theorem pm_R : ∀ c', ∀ p ∈ (tfF c).cots c', p.1.NoScl ∨ p.2.HasPar (rhoR c ∘ Sum.inl) (rhoRv c) (-1) := fun c' => by
  cases c'
  case x l q => cases l using Fin.cases <;> cots_tac
  all_goals cots_tac

lemma gpar_smul (r : ℝ) (q : SignType) : GPar (fun z => r * z) q q := GPar.odd (fun x => by ring) q

lemma rhoR_ad {a : FTag c.L c.H c.S c.O} (h : ∀ p o, a ≠ .f p o) : rhoR c (.inl (.ad a)) = -1 := by
  cases a <;> simp_all [rhoR]

/-- Unfold the class conditions of a forward instruction. -/
local macro "fw_tac" : tactic => `(tactic| (
  simp (config := { contextual := true }) [Net.InsPar, Net.UsePar, Net.OwnPar, FNet.net, FNet.gins, tfF_ins_eq, tfFins,
    FE.toRE, fgnorm, fnrm, fsmul, RE.HasPar, rhoR, rhoRv, flipR, flipSign, Refines, Function.comp_def, exists_sign,
    gpar_smul, GPar.one, Fin.forall_fin_succ]))

/-- **R → −R is a parity of the frozen program at step 0.** -/
theorem parityR (T : ℕ) :
    (tfF c).net.Parity T (fun _ => false) (flipR c) (fun _ => rhoR c) (fun _ => rhoRv c) (J0 c) := by
  refine ⟨?_, fun a t ha => ?_, fun a t v ha => ?_⟩
  · unfold Net.K
    nlinarith
  · obtain rfl := Net.step_zero ha
    rcases a with (a | a | a) | ⟨a, j⟩
    · cases a
      case x l p => cases l using Fin.cases <;> fw_tac
      all_goals fw_tac
    · rcases hm : (tfF c).ins a with ⟨k, e⟩ | e | ⟨e, e'⟩
      · exact FNet.insPar_ad_row tame_R cot_R (by simp [hm])
      · exact FNet.insPar_ad_row tame_R cot_R (by simp [hm])
      · cases a
        case x l p => cases l using Fin.cases <;> simp [tfF_ins_eq, tfFins] at hm
        case f p o => exact FNet.insPar_ad_mom hm (FNet.adMom_par_one _)
        all_goals exact FNet.insPar_ad_mom hm (FNet.adMom_par _ (fun i => by simp [tfF]) fun _ _ _ => by simp [rhoR])
    · refine FNet.insPar_tu fun k e h => ?_
      have : ∀ p o, a ≠ .f p o := fun p o ha => by simp [ha, tfF_ins_eq, tfFins] at h
      rw [rhoR_ad this]
      simp [rhoR, flipSign, Refines]
    · exact FNet.insPar_pm tame_R (pm_R _) j (by simp [rhoR, Refines])
  · obtain rfl := Net.step_zero ha
    refine ⟨?_, fun r hr => absurd hr (Nat.not_lt_zero r)⟩
    cases v <;> simp [Net.initSign, FNet.net, tfF, flipR, rhoRv, flipSign, Refines]

lemma slot_lt_J0 (a : (tfF c).GTag) : (tfF c).net.slot a 0 < J0 c := Net.slot_zero_lt _ _

/-- **The step-0 dP moments have limit 0** (R → −R): ⟨dA₀, v₀⟩_n is odd in R in the frozen program. -/
theorem dP0_zero (hc : Reg c) (T : ℕ) (l : Fin c.L) (h : Fin c.H) (p r : Fin c.S) :
    (tfF c).net.mStar T ((tfF c).net.Ostar T) ((tfF c).net.slot (.inl (.ad (.s l h p r))) 0) = 0 := by
  have hs : (tfF c).ins (.s l h p r) = .mom (.row (.q l h p)) (.row (.k l h r)) := rfl
  have h := Net.mStar_odd (tfF_netReg hc) tfF_netWf (parityR T) (a := .inl (.ad (.s l h p r))) (t := 0) (slot_lt_J0 _)
    (by simp [rhoR])
  simpa only [Net.momR, FNet.ins_ad_mom hs] using h

end TensorEngine.Programs.Transformer
