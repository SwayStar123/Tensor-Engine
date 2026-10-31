/- W_Q, W_K and the attention pattern do not move at step 1 (plan §2.1, G3): the executed AdamNet run of the
   transformer (`tfNet`), by two sign flips of the frozen ideal program (`AdamNet.Parity`).

   (1) R → −R (the readout rows' free inits): at step 0 the forward rows and their moments are even, the outputs f and
       every backward row odd (`parityR`), so every dP₀ = ⟨dA₀, v₀⟩_n has limit 0 (`dP0_zero`).
   (2) W_Q^{lh} → −W_Q^{lh}: with dP₀* = 0 the softmax backward vanishes in the frozen program, so the step-0 rows dq,
       dk and the uses bq, bk are zero; the step-1 uses of W_Q and W_K have zero own factors, and the step-1 query of
       head (l, h) is odd, everything else up to its scores even (`parityQ`). So the step-1 own updates of W_Q and W_K
       have mean square → 0, the step-1 scores → 0 and the step-1 attention → causal-uniform (continuity of the causal
       softmax) (`transformer_adam_qk_step1`). -/
import TensorEngine.Proofs.AdamNet.Parity
import TensorEngine.Proofs.Transformer.Spec
import TensorEngine.Proofs.AttentionLimit.Limit

open Finset

noncomputable section

namespace TensorEngine.Programs.Transformer

open AdamNet GenX InProb

/-! ### Sign-class helpers -/

lemma exists_sign {P : SignType → Prop} : (∃ q, P q) ↔ P 0 ∨ P (-1) ∨ P 1 := by
  refine ⟨fun ⟨q, hq⟩ => ?_, fun h => ?_⟩
  · rcases SignType.trichotomy q with rfl | rfl | rfl
    · exact Or.inr (Or.inl hq)
    · exact Or.inl hq
    · exact Or.inr (Or.inr hq)
  · rcases h with h | h | h
    · exact ⟨_, h⟩
    · exact ⟨_, h⟩
    · exact ⟨_, h⟩

lemma gpar_smul (r : ℝ) (q : SignType) : GPar (fun z => r * z) q q := GPar.odd (fun x => by ring) q

/-- The softmax backward vanishes with the moments dP. -/
lemma sBack_vanish {Tg : Type} {ρ : Tg → SignType} {S : ℕ} (p r : Fin S) {sc dP : Fin S → Tg}
    (hdP : ∀ j, ρ (dP j) ≠ 1) :
    ∀ u : Fin (S + S) → ℝ, (∀ j, ρ (Fin.append sc dP j) ≠ 1 → u j = 0) → sBack p r u = 0 := fun u hu => by
  have h0 : ∀ j, u (Fin.natAdd S j) = 0 := fun j => hu _ (by simpa only [Fin.append_right] using hdP j)
  simp only [sBack, Ops.causalSoftmaxBackRow_apply, h0, zero_mul, Finset.sum_const_zero, sub_zero, mul_zero]

variable (c : Cfg)

/-! ### The two flips -/

/-- The classes at step 0 under R → −R: forward rows and their moments even, outputs and backward odd. -/
def rhoR : Tag c.L c.H c.S c.O → SignType
  | .x .. | .msx .. | .a .. | .q .. | .k .. | .v .. | .s .. | .A .. | .o .. | .y .. | .msy .. | .b .. | .hid ..
  | .dn .. | .z .. => 1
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
abbrev J0 : ℕ := Fintype.card (Vec c.L c.d c.O) + Fintype.card (Tag c.L c.H c.S c.O)

variable (l₀ : Fin c.L) (h₀ : Fin c.H)

/-- The classes under W_Q^{l₀h₀} → −W_Q^{l₀h₀} at step t ≤ 1 (with dP₀* = 0): the query and the scores of head (l₀, h₀)
    odd; at step 0 the moments dP, the rows dq, dk and the uses bq, bk zero; everything else even. -/
def rhoQ (t : ℕ) : Tag c.L c.H c.S c.O → SignType
  | .q l h _ | .s l h _ _ => if l = l₀ ∧ h = h₀ then -1 else 1
  | .dq .. | .dk .. | .bq .. | .bk .. | .dP .. => if t = 0 then 0 else 1
  | _ => 1

/-- The slots up to the step-1 score of (l₀, h₀) at positions p, r. -/
abbrev JQ (p r : Fin c.S) : ℕ := (tfNet c).slot (.s l₀ h₀ p r) 1 + 1

variable {c}

lemma step_zero {a : Tag c.L c.H c.S c.O} {t : ℕ} (h : (tfNet c).slot a t < J0 c) : t = 0 := by
  by_contra ht
  have h1 : Fintype.card (Tag c.L c.H c.S c.O) ≤ t * Fintype.card (Tag c.L c.H c.S c.O) :=
    Nat.le_mul_of_pos_left _ (Nat.pos_of_ne_zero ht)
  unfold Net.slot J0 at h
  omega

/-- Unfold the class conditions of an instruction or a vector parameter. -/
local macro "par_tac" : tactic => `(tactic| (
  simp (config := { contextual := true }) [Net.InsPar, Net.UsePar, Net.OwnPar, Net.VecPar, Net.initSign, tfNet, tfIns,
    tfMgrad, tfVgrad, RE.HasPar, gnorm, nrm, normBack, nbScale, smul, rhoR, rhoRv, flipR, rhoQ, flipSign, Refines,
    exists_sign, gpar_smul, GPar.one, Fin.forall_fin_succ]))

/-! ### R → −R -/

/-- **R → −R is a parity of the frozen program at step 0.** -/
theorem parityR (T : ℕ) :
    (tfNet c).Parity T (fun _ => false) (flipR c) (fun _ => rhoR c) (fun _ => rhoRv c) (J0 c) := by
  refine ⟨?_, fun a t ha => ?_, fun a t v ha => ?_⟩
  · unfold Net.K
    nlinarith
  · obtain rfl := step_zero ha
    cases a
    case x l p => cases l using Fin.cases <;> par_tac
    case dx l p => cases l using Fin.lastCases <;> par_tac
    case dq l h p =>
      simp only [Net.InsPar, tfNet, tfIns, RE.HasPar]
      exact fun r => Or.inr (sBack_vanish (ρ := rhoR c) p r (dP := Tag.dP l h p) fun j => by simp [rhoR])
    case dk l h r =>
      simp only [Net.InsPar, tfNet, tfIns, RE.HasPar]
      exact fun p => Or.inr (sBack_vanish (ρ := rhoR c) p r (dP := Tag.dP l h p) fun j => by simp [rhoR])
    all_goals par_tac
  · obtain rfl := step_zero ha
    refine ⟨?_, fun r hr => absurd hr (Nat.not_lt_zero r)⟩
    cases v <;> simp [Net.initSign, tfNet, flipR, rhoRv, flipSign, Refines]

lemma slot_lt_J0 (a : Tag c.L c.H c.S c.O) : (tfNet c).slot a 0 < J0 c := by
  have := (tfNet c).N.lt_card a
  unfold Net.slot J0
  omega

/-- **The step-0 dP moments have limit 0** (R → −R): ⟨dA₀, v₀⟩_n is odd in R in the frozen program. -/
theorem dP0_zero (hc : Reg c) (T : ℕ) (l : Fin c.L) (h : Fin c.H) (p r : Fin c.S) :
    (tfNet c).mStar T ((tfNet c).Ostar T) ((tfNet c).slot (.dP l h p r) 0) = 0 := by
  have h := Net.mStar_odd (tfNet_reg hc) tfNet_wf (parityR T) (slot_lt_J0 (.dP l h p r)) (by simp [rhoR])
  simpa [Net.momR, tfNet, tfIns] using h

/-! ### W_Q^{l₀h₀} → −W_Q^{l₀h₀} -/

variable {l₀ h₀}

/-- **W_Q^{l₀h₀} → −W_Q^{l₀h₀} is a parity of the frozen program up to the step-1 scores of (l₀, h₀).** -/
theorem parityQ (hc : Reg c) {T : ℕ} (hT : 1 ≤ T) (p₀ r₀ : Fin c.S) :
    (tfNet c).Parity T (fun k => decide (k = .q l₀ h₀)) (fun _ => false) (rhoQ c l₀ h₀) (fun _ _ => 1)
      (JQ c l₀ h₀ p₀ r₀) := by
  have hC := (tfNet c).N.lt_card (Tag.s l₀ h₀ p₀ r₀ : Tag c.L c.H c.S c.O)
  have hstep : ∀ {a : Tag c.L c.H c.S c.O} {t : ℕ}, (tfNet c).slot a t < JQ c l₀ h₀ p₀ r₀ → t ≤ 1 := fun {a t} h => by
    by_contra ht
    have h1 : 2 * Fintype.card (Tag c.L c.H c.S c.O) ≤ t * Fintype.card (Tag c.L c.H c.S c.O) :=
      Nat.mul_le_mul_right _ (by omega)
    unfold JQ Net.slot at h
    omega
  refine ⟨?_, fun a t ha => ?_, fun a t v ha => ?_⟩
  · have h2 : 2 * Fintype.card (Tag c.L c.H c.S c.O) ≤ (T + 1) * Fintype.card (Tag c.L c.H c.S c.O) :=
      Nat.mul_le_mul_right _ (by omega)
    unfold JQ Net.slot Net.K
    omega
  · rcases Nat.le_one_iff_eq_zero_or_eq_one.1 (hstep ha) with rfl | rfl
    · cases a
      case x l p => cases l using Fin.cases <;> par_tac
      case dx l p => cases l using Fin.lastCases <;> par_tac
      case dP l h p r =>
        unfold Net.InsPar
        exact Or.inr ⟨by simp [rhoQ], dP0_zero hc T l h p r⟩
      case dq l h p =>
        simp only [Net.InsPar, tfNet, tfIns, RE.HasPar]
        exact fun r => Or.inr (sBack_vanish p r (dP := Tag.dP l h p) fun j => by simp [rhoQ])
      case dk l h r =>
        simp only [Net.InsPar, tfNet, tfIns, RE.HasPar]
        exact fun p => Or.inr (sBack_vanish p r (dP := Tag.dP l h p) fun j => by simp [rhoQ])
      all_goals par_tac
    · have hrk : Tag.rk a ≤ 12 * (l₀ : ℕ) + 4 := by
        by_contra hlt
        have hs : Tag.rk (Tag.s l₀ h₀ p₀ r₀ : Tag c.L c.H c.S c.O) = 12 * l₀ + 4 := rfl
        have := Net.slot_lt_slot_rk (net := tfNet c) (a := a) (b := .s l₀ h₀ p₀ r₀)
          (show Tag.rk (Tag.s l₀ h₀ p₀ r₀ : Tag c.L c.H c.S c.O) < Tag.rk a by omega) 1
        unfold JQ at ha
        omega
      have hl₀ := l₀.isLt
      cases a
      case x l p => cases l using Fin.cases <;> par_tac
      all_goals first
        | (simp only [Tag.rk, Tag.bw] at hrk; (try split_ifs at hrk) <;> omega)
        | par_tac
  · rcases Nat.le_one_iff_eq_zero_or_eq_one.1 (hstep ha) with rfl | rfl <;> cases v <;> par_tac

/-! ### The executed network at step 1 -/

variable (c) in
/-- The executed own update of matrix m after one step at the row e: (W_1 − W_0) e_1/√n. -/
def own1 (T : ℕ) (m : Mat c.L c.H) (e : RE (Tag c.L c.H c.S c.O) (Vec c.L c.d c.O)) {n : ℕ}
    (Ws : Idx ((tfNet c).nMat T) n → ℝ) : Fin n → ℝ :=
  Ops.linear (1 / Real.sqrt n) (fun i j => ((tfNet c).exRun T Ws 1).W m i j - (tfNet c).W0 T Ws m i j)
    ((tfNet c).reW ((tfNet c).exRun T Ws 1).W ((tfNet c).exRun T Ws 1).w e)

/-- The uses of W_Q^{l₀h₀} and W_K^{l₀h₀} at step 1 precede the scores. -/
lemma slot_qk_lt (p r : Fin c.S) {a : Tag c.L c.H c.S c.O} (ha : Tag.rk a = 12 * l₀ + 3) :
    (tfNet c).slot a 1 < JQ c l₀ h₀ p r :=
  Nat.lt_succ_of_lt (Net.slot_lt_slot_rk (net := tfNet c) (a := .s l₀ h₀ p r) (b := a)
    (show Tag.rk a < Tag.rk (Tag.s l₀ h₀ p r : Tag c.L c.H c.S c.O) by
      have hs : Tag.rk (Tag.s l₀ h₀ p r : Tag c.L c.H c.S c.O) = 12 * l₀ + 4 := rfl
      omega) 1)

/-- **W_Q, W_K and the attention pattern do not move at step 1** (G3), for the executed AdamNet run of the
    transformer: in every layer l and head h, Σ_p ms of the step-1 own updates (W_1 − W_0) a_1p/√n of W_Q^{lh} and
    W_K^{lh} → 0, the step-1 scores ⟨q_1p, k_1r⟩_n → 0 and the step-1 attention weights → causal-uniform. -/
theorem transformer_adam_qk_step1 (hc : Reg c) {T : ℕ} (hT : 1 ≤ T) (l : Fin c.L) (h : Fin c.H) :
    ToConst (M := (tfNet c).nMat T) (fun _ Ws => ∑ p, Stab.ms (own1 c T (.q l h) (.row (.a l p)) Ws)) 0 ∧
    ToConst (M := (tfNet c).nMat T) (fun _ Ws => ∑ p, Stab.ms (own1 c T (.k l h) (.row (.a l p)) Ws)) 0 ∧
    ∀ p q, ToConst (M := (tfNet c).nMat T)
        (fun _ Ws => (tfNet c).momW ((tfNet c).exRun T Ws 1).W ((tfNet c).exRun T Ws 1).w (.s l h p q)) 0 ∧
      ToConst (M := (tfNet c).nMat T) (fun _ Ws => Ops.causalSoftmaxRow p
          (fun r => (tfNet c).momW ((tfNet c).exRun T Ws 1).W ((tfNet c).exRun T Ws 1).w (.s l h p r)) q)
        (if q ≤ p then 1 / ((p : ℝ) + 1) else 0) := by
  have hown : ∀ (m : Mat c.L c.H) (a : Fin c.S → Tag c.L c.H c.S c.O) (hrk : ∀ p, Tag.rk (a p) = 12 * l + 3)
      (hi : ∀ p, (tfNet c).ins (a p) = .fwd m (.row (.a l p)))
      (h0 : (tfNet c).OwnPar (rhoQ c l h) (fun _ _ => 1) m false 1 0),
      ToConst (M := (tfNet c).nMat T) (fun _ Ws => ∑ p, Stab.ms (own1 c T m (.row (.a l p)) Ws)) 0 := by
    intro m a hrk hi h0
    have hp : ∀ p, ToZero (M := (tfNet c).nMat T) fun _ Ws => Stab.ms (own1 c T m (.row (.a l p)) Ws) := fun p => by
      have h1 := Net.own_ms_zero (tfNet_reg hc) tfNet_wf (parityQ hc hT p p) (slot_qk_lt p p (hrk p)) (hi p) h0
      simpa [ToConst, own1] using h1
    simpa [ToConst] using toZero_sum Finset.univ fun p _ => hp p
  have hsc : ∀ p q, ToConst (M := (tfNet c).nMat T)
      (fun _ Ws => (tfNet c).momW ((tfNet c).exRun T Ws 1).W ((tfNet c).exRun T Ws 1).w (.s l h p q)) 0 :=
    fun p q => Net.mom_limit_odd (tfNet_reg hc) tfNet_wf (parityQ hc hT p q) (Nat.lt_succ_self _) (by simp [rhoQ])
  refine ⟨hown _ (fun p => .q l h p) (fun _ => rfl) (fun _ => rfl) fun r hr p => ?_,
    hown _ (fun p => .k l h p) (fun _ => rfl) (fun _ => rfl) fun r hr p => ?_, fun p q => ⟨hsc p q, ?_⟩⟩
  · obtain rfl : r = 0 := by omega
    simp [tfNet, tfMgrad, RE.HasPar, rhoQ, Refines]
  · obtain rfl : r = 0 := by omega
    simp [tfNet, tfMgrad, RE.HasPar, rhoQ, Refines]
  · have h1 := GenX.cvp_comp_vec (fun r => hsc p r) (c := fun s => Ops.causalSoftmaxRow p s q)
      (AttnNet.softmaxRow_continuous p q).continuousAt
    rw [causalSoftmaxRow_const] at h1
    exact h1

end TensorEngine.Programs.Transformer
