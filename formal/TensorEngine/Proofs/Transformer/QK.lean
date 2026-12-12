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

local macro "cots_tac " "[" ts:Lean.Parser.Tactic.simpLemma,* "]" : tactic => `(tactic| simp [FNet.cots, tfF_ins_eq,
  tfFins, fgnorm, fnrm, fsmul, FE.Tame, FE.toRE,
  FE.Avoids, FE.NoScl, RE.HasPar, Refines, Fin.forall_fin_succ, GPar.one, Function.comp_def, RE.map, FNet.fw,
    imp_not_imp, forall_and, forall_eq, forall_eq', $ts,*])

theorem tame_R : (tfF c).Tame (rhoR c) (rhoRv c) := fun c' => by
  cases c'
  case x l q => cases l using Fin.cases <;> cots_tac [rhoR, rhoRv]
  all_goals cots_tac [rhoR, rhoRv]

theorem cot_R : ∀ c', ∀ p ∈ (tfF c).cots c', ∀ a, ¬ p.1.Avoids a →
    p.2.HasPar (rhoR c ∘ Sum.inl) (rhoRv c) (rhoR c (.inl (.ad a))) := fun c' => by
  cases c'
  case x l q => cases l using Fin.cases <;> cots_tac [rhoR, rhoRv]
  all_goals cots_tac [rhoR, rhoRv]

theorem pm_R : ∀ c', ∀ p ∈ (tfF c).cots c', p.1.NoScl ∨ p.2.HasPar (rhoR c ∘ Sum.inl) (rhoRv c) (-1) := fun c' => by
  cases c'
  case x l q => cases l using Fin.cases <;> cots_tac [rhoR, rhoRv]
  all_goals cots_tac [rhoR, rhoRv]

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

/-! ### W_Q^{l₀h₀} → −W_Q^{l₀h₀} -/

variable (c) (l₀ : Fin c.L) (h₀ : Fin c.H)

/-- The classes under W_Q^{l₀h₀} → −W_Q^{l₀h₀} at step t ≤ 1 (with dP₀* = 0): the query and the scores of head (l₀, h₀)
    odd; at step 0 the adjoints of q, k and the scores and the transposed uses of q, k zero; everything else even. -/
def rhoQ (t : ℕ) : (tfF c).GTag → SignType
  | .inl (.fw (.q l h _)) | .inl (.fw (.s l h _ _)) => if l = l₀ ∧ h = h₀ then -1 else 1
  | .inl (.ad (.q ..)) | .inl (.ad (.k ..)) | .inl (.ad (.s ..)) | .inl (.tu (.q ..)) | .inl (.tu (.k ..)) =>
      if t = 0 then 0 else 1
  | _ => 1

/-- The slots up to the step-1 score of (l₀, h₀) at positions p, r. -/
abbrev JQ (p r : Fin c.S) : ℕ := (tfF c).net.slot ((tfF c).fw (.s l₀ h₀ p r)) 1 + 1

variable {c l₀ h₀}

theorem tame_Q : (tfF c).Tame (rhoQ c l₀ h₀ 0) fun _ => 1 := fun c' => by
  cases c'
  case x l q => cases l using Fin.cases <;> cots_tac [rhoQ]
  all_goals cots_tac [rhoQ]

/-- Every cotangent has class 1 or is zero at step 0. -/
theorem cot_Q1 : ∀ c', ∀ p ∈ (tfF c).cots c', p.2.HasPar (rhoQ c l₀ h₀ 0 ∘ Sum.inl) (fun _ => 1) 1 := fun c' => by
  cases c'
  case x l q => cases l using Fin.cases <;> cots_tac [rhoQ]
  all_goals cots_tac [rhoQ]

theorem cot_Q : ∀ c', ∀ p ∈ (tfF c).cots c', ∀ a, ¬ p.1.Avoids a →
    p.2.HasPar (rhoQ c l₀ h₀ 0 ∘ Sum.inl) (fun _ => 1) (rhoQ c l₀ h₀ 0 (.inl (.ad a))) := fun c' => by
  cases c'
  case x l q => cases l using Fin.cases <;> cots_tac [rhoQ]
  all_goals cots_tac [rhoQ]

lemma rhoQ_ad_refines (a : FTag c.L c.H c.S c.O) : Refines (rhoQ c l₀ h₀ 0 (.inl (.ad a))) 1 := by
  cases a <;> simp [rhoQ, Refines]

/-- At step 1 every matrix has even own factors, and W_Q, W_K zero ones (the step-0 adjoints of q and k vanish). -/
lemma ownQ1 (k : Mat c.L c.H) : (tfF c).net.OwnPar (rhoQ c l₀ h₀) (fun _ _ => 1) k false 1 1 :=
  FNet.ownPar_l fun r hr a _ _ => by
    obtain rfl : r = 0 := by omega
    exact rhoQ_ad_refines a

lemma ownQ0_q (l : Fin c.L) (h : Fin c.H) :
    (tfF c).net.OwnPar (rhoQ c l₀ h₀) (fun _ _ => 1) (.q l h) false 1 0 :=
  FNet.ownPar_l fun r hr a e hi => by
    obtain rfl : r = 0 := by omega
    cases a
    case x l' p => cases l' using Fin.cases <;> simp [tfF_ins_eq, tfFins] at hi
    all_goals first | (simp [rhoQ, Refines]; done) | simp [tfF_ins_eq, tfFins] at hi

lemma ownQ0_k (l : Fin c.L) (h : Fin c.H) :
    (tfF c).net.OwnPar (rhoQ c l₀ h₀) (fun _ _ => 1) (.k l h) false 1 0 :=
  FNet.ownPar_l fun r hr a e hi => by
    obtain rfl : r = 0 := by omega
    cases a
    case x l' p => cases l' using Fin.cases <;> simp [tfF_ins_eq, tfFins] at hi
    all_goals first | (simp [rhoQ, Refines]; done) | simp [tfF_ins_eq, tfFins] at hi

/-- Unfold the class conditions of a forward instruction. -/
local macro "fwq_tac" : tactic => `(tactic| (
  simp (config := { contextual := true }) [Net.InsPar, Net.UsePar, FNet.net_ins, FNet.gins, tfF_ins_eq, tfFins, FE.toRE,
    fgnorm, fnrm, fsmul, RE.HasPar, rhoQ, flipSign, Refines, Function.comp_def, exists_sign, gpar_smul, GPar.one,
    Fin.forall_fin_succ, ownQ1, ownQ0_q, ownQ0_k]))

/-- **W_Q^{l₀h₀} → −W_Q^{l₀h₀} is a parity of the frozen program up to the step-1 scores of (l₀, h₀).** -/
theorem parityQ (hc : Reg c) {T : ℕ} (hT : 1 ≤ T) (p₀ r₀ : Fin c.S) :
    (tfF c).net.Parity T (fun k => decide (k = .q l₀ h₀)) (fun _ => false) (rhoQ c l₀ h₀) (fun _ _ => 1)
      (JQ c l₀ h₀ p₀ r₀) := by
  have hC := (tfF c).net.N.lt_card ((tfF c).fw (.s l₀ h₀ p₀ r₀))
  have hstep : ∀ {a t}, (tfF c).net.slot a t < JQ c l₀ h₀ p₀ r₀ → t ≤ 1 := fun {a t} h => by
    by_contra ht
    have h1 : 2 * Fintype.card (tfF c).GTag ≤ t * Fintype.card (tfF c).GTag := Nat.mul_le_mul_right _ (by omega)
    unfold JQ Net.slot at h
    omega
  refine ⟨Nat.succ_le_of_lt (Net.slot_lt_K hT _), fun a t ha => ?_, fun a t v ha => ?_⟩
  · rcases Nat.le_one_iff_eq_zero_or_eq_one.1 (hstep ha) with rfl | rfl
    · rcases a with (a | a | a) | ⟨a, j⟩
      · cases a
        case x l p => cases l using Fin.cases <;> fwq_tac
        all_goals fwq_tac
      · rcases hm : (tfF c).ins a with ⟨k, e⟩ | e | ⟨e, e'⟩
        · exact FNet.insPar_ad_row tame_Q cot_Q (by simp [hm])
        · exact FNet.insPar_ad_row tame_Q cot_Q (by simp [hm])
        · cases a
          case x l p => cases l using Fin.cases <;> simp [tfF_ins_eq, tfFins] at hm
          case s l h p r =>
            rw [Net.InsPar, FNet.ins_ad_mom hm]
            exact Or.inr ⟨by simp [rhoQ], dP0_zero hc T l h p r⟩
          all_goals first
            | exact FNet.insPar_ad_mom hm (FNet.adMom_par_one _)
            | simp [tfF_ins_eq, tfFins] at hm
      · refine FNet.insPar_tu fun k e h => ?_
        cases a
        case x l p => cases l using Fin.cases <;> simp [tfF_ins_eq, tfFins] at h
        all_goals (simp [tfF_ins_eq, tfFins] at h; try (obtain ⟨rfl, -⟩ := h; simp [rhoQ, flipSign, Refines]))
      · exact FNet.insPar_pm tame_Q (fun p hp => Or.inr (cot_Q1 _ p hp)) j (by simp [rhoQ, Refines])
    · have hs : (tfF c).net.N.rk ((tfF c).fw (.s l₀ h₀ p₀ r₀)) = 12 * l₀ + 4 := rfl
      obtain ⟨a, rfl⟩ : ∃ a', a = (tfF c).fw a' := by
        by_contra h
        push Not at h
        have := Net.slot_lt_slot_rk (net := (tfF c).net) (a := a) (b := (tfF c).fw (.s l₀ h₀ p₀ r₀))
          (show (tfF c).net.N.rk ((tfF c).fw (.s l₀ h₀ p₀ r₀)) < (tfF c).net.N.rk a from (tfF c).rk_lt_grk h (.s l₀ h₀
            p₀ r₀)) 1
        unfold JQ at ha
        omega
      have hrk : FTag.rk a ≤ 12 * l₀ + 4 := by
        by_contra hlt
        have := Net.slot_lt_slot_rk (net := (tfF c).net) (a := (tfF c).fw a) (b := (tfF c).fw (.s l₀ h₀ p₀ r₀))
          (show (tfF c).net.N.rk ((tfF c).fw (.s l₀ h₀ p₀ r₀)) < (tfF c).net.N.rk ((tfF c).fw a) by
            rw [hs]; exact Nat.lt_of_not_le hlt) 1
        unfold JQ at ha
        omega
      cases a
      case x l p => cases l using Fin.cases <;> fwq_tac
      all_goals first
        | (simp only [FTag.rk] at hrk; omega)
        | fwq_tac
  · have hv : ∀ t, t ≤ 1 → (tfF c).net.VecPar (fun _ => false) (rhoQ c l₀ h₀) (fun _ _ => 1) t v := fun t ht => by
      refine ⟨?_, ?_⟩
      · cases v <;> simp [Net.initSign, FNet.net, tfF, flipSign, Refines]
      · rcases Nat.le_one_iff_eq_zero_or_eq_one.1 ht with rfl | rfl
        · exact fun r hr => absurd hr (Nat.not_lt_zero r)
        · exact FNet.vecPar_grad v (fun r hr => by rw [Nat.lt_one_iff.1 hr]; exact tame_Q)
            fun r hr c' p hp => by rw [Nat.lt_one_iff.1 hr]; exact Or.inr (cot_Q1 c' p hp)
    exact hv t (hstep ha)

/-! ### The executed network at step 1 -/

variable (c) in
/-- The executed own update of matrix m after one step at the row e: (W_1 − W_0) e_1/√n. -/
def own1 (T : ℕ) (m : Mat c.L c.H) (e : RE (tfF c).GTag (Vec c.L c.d c.O)) {n : ℕ}
    (Ws : Idx ((tfF c).net.nMat T) n → ℝ) : Fin n → ℝ :=
  Ops.linear (1 / Real.sqrt n) (fun i j => ((tfF c).net.exRun T Ws 1).W m i j - (tfF c).net.W0 T Ws m i j)
    ((tfF c).net.reW ((tfF c).net.exRun T Ws 1).W ((tfF c).net.exRun T Ws 1).w e)

/-- The uses of W_Q^{l₀h₀} and W_K^{l₀h₀} at step 1 precede the scores. -/
lemma slot_qk_lt (p r : Fin c.S) {a : FTag c.L c.H c.S c.O} (ha : FTag.rk a = 12 * l₀ + 3) :
    (tfF c).net.slot ((tfF c).fw a) 1 < JQ c l₀ h₀ p r :=
  Nat.lt_succ_of_lt (Net.slot_lt_slot_rk (net := (tfF c).net) (a := (tfF c).fw (.s l₀ h₀ p r)) (b := (tfF c).fw a)
    (show FTag.rk a < FTag.rk (.s l₀ h₀ p r : FTag c.L c.H c.S c.O) by
      have : FTag.rk (.s l₀ h₀ p r : FTag c.L c.H c.S c.O) = 12 * l₀ + 4 := rfl
      omega) 1)

/-- **W_Q, W_K and the attention pattern do not move at step 1** (G3), for the executed AdamNet run of the
    transformer: in every layer l and head h, Σ_p ms of the step-1 own updates (W_1 − W_0) a_1p/√n of W_Q^{lh} and
    W_K^{lh} → 0, the step-1 scores ⟨q_1p, k_1r⟩_n → 0 and the step-1 attention weights → causal-uniform. -/
theorem transformer_adam_qk_step1 (hc : Reg c) {T : ℕ} (hT : 1 ≤ T) (l : Fin c.L) (h : Fin c.H) :
    ToConst (M := (tfF c).net.nMat T)
      (fun _ Ws => ∑ p, Stab.ms (own1 c T (.q l h) (.row ((tfF c).fw (.a l p))) Ws)) 0 ∧
    ToConst (M := (tfF c).net.nMat T)
      (fun _ Ws => ∑ p, Stab.ms (own1 c T (.k l h) (.row ((tfF c).fw (.a l p))) Ws)) 0 ∧
    ∀ p q, ToConst (M := (tfF c).net.nMat T) (fun _ Ws => (tfF c).net.momW ((tfF c).net.exRun T Ws 1).W
        ((tfF c).net.exRun T Ws 1).w ((tfF c).fw (.s l h p q))) 0 ∧
      ToConst (M := (tfF c).net.nMat T) (fun _ Ws => Ops.causalSoftmaxRow p (fun r => (tfF c).net.momW
          ((tfF c).net.exRun T Ws 1).W ((tfF c).net.exRun T Ws 1).w ((tfF c).fw (.s l h p r))) q)
        (if q ≤ p then 1 / ((p : ℝ) + 1) else 0) := by
  have hown : ∀ (m : Mat c.L c.H) (a : Fin c.S → FTag c.L c.H c.S c.O) (hrk : ∀ p, FTag.rk (a p) = 12 * l + 3)
      (hi : ∀ p, (tfF c).net.ins ((tfF c).fw (a p)) = .fwd m (.row ((tfF c).fw (.a l p))))
      (h0 : (tfF c).net.OwnPar (rhoQ c l h) (fun _ _ => 1) m false 1 0),
      ToConst (M := (tfF c).net.nMat T)
        (fun _ Ws => ∑ p, Stab.ms (own1 c T m (.row ((tfF c).fw (.a l p))) Ws)) 0 := by
    intro m a hrk hi h0
    have hp : ∀ p, ToZero (M := (tfF c).net.nMat T) fun _ Ws =>
        Stab.ms (own1 c T m (.row ((tfF c).fw (.a l p))) Ws) := fun p => by
      have h1 := Net.own_ms_zero (tfF_netReg hc) tfF_netWf (parityQ hc hT p p) (slot_qk_lt p p (hrk p)) (hi p) h0
      simpa [ToConst, own1] using h1
    simpa [ToConst] using toZero_sum Finset.univ fun p _ => hp p
  have hsc : ∀ p q, ToConst (M := (tfF c).net.nMat T) (fun _ Ws => (tfF c).net.momW ((tfF c).net.exRun T Ws 1).W
      ((tfF c).net.exRun T Ws 1).w ((tfF c).fw (.s l h p q))) 0 := fun p q =>
    Net.mom_limit_odd (tfF_netReg hc) tfF_netWf (parityQ hc hT p q) (Nat.lt_succ_self _) (by simp [rhoQ])
  refine ⟨hown (.q l h) (fun p => .q l h p) (fun _ => rfl) (fun p => FNet.ins_fw_fwd (a := FTag.q l h p) (e := .row (.a
    l p)) rfl) (ownQ0_q l h),
    hown (.k l h) (fun p => .k l h p) (fun _ => rfl) (fun p => FNet.ins_fw_fwd (a := FTag.k l h p) (e := .row (.a l p))
      rfl) (ownQ0_k l h), fun p q => ⟨hsc p q, ?_⟩⟩
  have h1 := GenX.cvp_comp_vec (fun r => hsc p r) (c := fun s => Ops.causalSoftmaxRow p s q)
    (AttnNet.softmaxRow_continuous p q).continuousAt
  rw [causalSoftmaxRow_const] at h1
  exact h1

end TensorEngine.Programs.Transformer
