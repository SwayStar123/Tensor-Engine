/- The executed AdamNet program: its events and G-vars read from the program's arrays.

   `execZ` is the event of every slot computed from the G-vars A of all rows (recursion on the slot: an event reads the
   earlier events only, `execZ_congr`): the outer average of a matrix use (`oQ` of the outer rows, `oQ_fwd`/`oQ_bwd`),
   the average `psiR` of a moment. `Xexec` is the program's input map, `aA` its G-vars on the arrays Ws and `aZ` its
   events. Every G-var is the executed op of its matrix on its input read from the full rows and events (`aA_col`). -/
import TensorEngine.Proofs.AdamNet.Exec
import TensorEngine.Proofs.Programs.General.X.MlpNet

open Finset

noncomputable section

namespace TensorEngine.Programs.AdamNet

open GenX AttentionAdam

variable {Tag Mat Vec : Type} [Fintype Tag] [Fintype Vec] (net : Net Tag Mat Vec)

namespace Net

variable {net}

/-! ### Slots and their labels -/

lemma idx_of_lab {N : AttnNet.Numbering Tag} {k : ℕ} {a : Tag} (h : N.lab k = some a) : N.idx a = k := by
  classical
  unfold AttnNet.Numbering.lab at h
  split_ifs at h with hk
  rw [← Option.some_inj.1 h]
  exact hk.choose_spec

/-- The slot of the label of j is j. -/
lemma slot_of_lab {j : ℕ} {a : Tag} {t : ℕ} (h : net.lab j = some (a, t)) : net.slot a t = j := by
  have hC : 0 < Fintype.card Tag := lt_of_le_of_lt (Nat.zero_le _) (net.N.lt_card a)
  unfold lab at h
  split_ifs at h with hV
  rcases hl : net.N.lab ((j - Fintype.card Vec) % Fintype.card Tag) with _ | a'
  · simp only [hl, Option.map_none] at h
    exact absurd h (by simp)
  · simp only [hl, Option.map_some, Option.some.injEq, Prod.mk.injEq] at h
    obtain ⟨rfl, rfl⟩ := h
    have hi := idx_of_lab hl
    have hd := Nat.div_add_mod (j - Fintype.card Vec) (Fintype.card Tag)
    unfold slot
    rw [hi]
    rw [mul_comm] at hd
    omega

/-! ### Causality of the row functions of one program row -/

section Congr

variable {u u' z z' : ℕ → ℝ} {J : ℕ}

lemma initR_congr (hu : ∀ i < J, u i = u' i) (hv : ∀ v, net.vslot v < J) (v : Vec) :
    net.initR u v = net.initR u' v := by
  unfold initR
  split
  · rfl
  · exact hu _ (hv v)

lemma fbR_congr {t : ℕ} {b : Tag} (hu : ∀ i < J, u i = u' i) (hz : ∀ i < J, z i = z' i) (hb : net.slot b t < J) :
    net.fbR u z t b = net.fbR u' z' t b := by
  unfold fbR
  split <;> simp only [hu _ hb, hz _ hb]

lemma momR_congr {t : ℕ} {b : Tag} (hz : ∀ i < J, z i = z' i) (hb : net.slot b t < J) :
    net.momR z t b = net.momR z' t b := by
  unfold momR
  split <;> simp only [hz _ hb]

/-- The vector parameters at step t read the slots of the earlier steps and the inits. -/
lemma vparR_congr (hu : ∀ i < J, u i = u' i) (hz : ∀ i < J, z i = z' i) (hv : ∀ v, net.vslot v < J) (v : Vec) :
    ∀ t, (∀ b r, r < t → net.slot b r < J) → net.vparR u z v t = net.vparR u' z' v t := by
  intro t
  induction t using Nat.strong_induction_on generalizing v with
  | _ t ih =>
  intro hJ
  rw [vparR_eq, vparR_eq, initR_congr hu hv]
  congr 2
  refine accUpd_congr _ fun r hr => ?_
  have hw : (fun v' => net.vparR u z v' r) = fun v' => net.vparR u' z' v' r :=
    funext fun v' => ih r hr v' fun b r' hr' => hJ b r' (by omega)
  have hr' : ∀ e, net.reR u z r e = net.reR u' z' r e := fun e => by
    unfold reR
    have hf : net.fbR u z r = net.fbR u' z' r := funext fun b => fbR_congr hu hz (hJ b r hr)
    have hm : net.momR z r = net.momR z' r := funext fun b => momR_congr hz (hJ b r hr)
    rw [hf, hm, hw]
  simp only [vOuterR, hr']

/-- Every row expression of step t reads the slots of the steps ≤ t and the inits. -/
lemma reR_congr_all (hu : ∀ i < J, u i = u' i) (hz : ∀ i < J, z i = z' i) (hv : ∀ v, net.vslot v < J) (t : ℕ)
    (hJ : ∀ b r, r ≤ t → net.slot b r < J) (e : RE Tag Vec) : net.reR u z t e = net.reR u' z' t e := by
  have hw : (fun v => net.vparR u z v t) = fun v => net.vparR u' z' v t :=
    funext fun v => vparR_congr hu hz hv v t fun b r hr => hJ b r hr.le
  have hf : net.fbR u z t = net.fbR u' z' t := funext fun b => fbR_congr hu hz (hJ b t le_rfl)
  have hm : net.momR z t = net.momR z' t := funext fun b => momR_congr hz (hJ b t le_rfl)
  unfold reR
  rw [hf, hm, hw]

/-- A row expression of instruction a at step t reading ranks below a reads the slots below `slot a t`. -/
lemma reR_congr (hwf : net.WF) {a : Tag} {t : ℕ} (hu : ∀ i < net.slot a t, u i = u' i)
    (hz : ∀ i < net.slot a t, z i = z' i) {e : RE Tag Vec} (he : e.Reads fun b => net.N.rk b < net.N.rk a) :
    net.reR u z t e = net.reR u' z' t e := by
  have hw : (fun v => net.vparR u z v t) = fun v => net.vparR u' z' v t :=
    funext fun v => vparR_congr hu hz (fun v => vslot_lt_slot v a t) v t fun b r hr => slot_lt_slot_step hr a b
  unfold reR
  rw [hw]
  refine ev_congr hwf _ (r := net.N.rk a) (fun b hb => ?_) (fun b hb => ?_) he
  · exact fbR_congr hu hz (slot_lt_slot_rk hb t)
  · exact momR_congr hz (slot_lt_slot_rk hb t)

/-- The input of a slot reads the slots below it. -/
lemma phiR_congr (hwf : net.WF) {j : ℕ} (hu : ∀ i < j, u i = u' i) (hz : ∀ i < j, z i = z' i) :
    net.phiR u z j = net.phiR u' z' j := by
  rcases h : net.lab j with _ | ⟨a, t⟩
  · simp only [phiR, h]
  · obtain rfl := slot_of_lab h
    have hR := hwf a
    simp only [phiR, h]
    rcases hi : net.ins a with ⟨k, e⟩ | ⟨k, e⟩ | e | ⟨e, e'⟩
    · rw [hi] at hR
      exact reR_congr hwf hu hz hR
    · rw [hi] at hR
      exact reR_congr hwf hu hz hR
    all_goals rfl

/-- The summand of a moment reads the slots below it. -/
lemma psiR_congr (hwf : net.WF) {j : ℕ} (hu : ∀ i < j, u i = u' i) (hz : ∀ i < j, z i = z' i) :
    net.psiR u z j = net.psiR u' z' j := by
  rcases h : net.lab j with _ | ⟨a, t⟩
  · simp only [psiR, h]
  · obtain rfl := slot_of_lab h
    have hR := hwf a
    simp only [psiR, h]
    rcases hi : net.ins a with ⟨k, e⟩ | ⟨k, e⟩ | e | ⟨e, e'⟩
    · rfl
    · rfl
    · rfl
    · rw [hi] at hR
      exact congrArg₂ (· * ·) (reR_congr hwf hu hz hR.1) (reR_congr hwf hu hz hR.2)

/-- The outer row of a use of instruction a reads the slots below it. -/
lemma oRow_congr (hwf : net.WF) {a : Tag} {t : ℕ} (k : Mat) (tr : Bool) {e : RE Tag Vec}
    (he : e.Reads fun b => net.N.rk b < net.N.rk a) (hu : ∀ i < net.slot a t, u i = u' i)
    (hz : ∀ i < net.slot a t, z i = z' i) : net.oRow k tr e t u z = net.oRow k tr e t u' z' := by
  have hr : ∀ r (e' : RE Tag Vec), r < t → net.reR u z r e' = net.reR u' z' r e' := fun r e' hr =>
    reR_congr_all hu hz (fun v => vslot_lt_slot v a t) r
      (fun b r' hr' => slot_lt_slot_step (lt_of_le_of_lt hr' hr) a b) e'
  funext c
  refine Fin.addCases (fun c => ?_) (fun c => ?_) c
  · refine Fin.addCases (fun c => ?_) (fun c => ?_) c
    · simp only [oRow, Fin.append_left]
      exact hr _ _ (Fin.isLt _)
    · simp only [oRow, Fin.append_left, Fin.append_right]
      exact hr _ _ (Fin.isLt _)
  · simp only [oRow, Fin.append_right]
    exact reR_congr hwf hu hz he

end Congr

/-! ### The executed events -/

section Exec

variable (net) {n : ℕ}

/-- The event of slot e at every row, from the G-vars A and the events Z of all rows: a matrix use is its outer
    average, a moment its average, any other slot has event 0. -/
def evExec (A Z : Fin n → ℕ → ℝ) (e : ℕ) : Fin n → ℝ :=
  match net.lab e with
  | some (a, t) =>
    match net.ins a with
    | .fwd k e₀ => fun i =>
        (∑ j, net.oQ k t (net.oRow k false e₀ t (A i) (Z i)) (net.oRow k false e₀ t (A j) (Z j))) / n
    | .bwd k e₀ => fun i =>
        (∑ l, net.oQ k t (net.oRow k true e₀ t (A i) (Z i)) (net.oRow k true e₀ t (A l) (Z l))) / n
    | .mom _ _ => fun _ => (∑ l, net.psiR (A l) (Z l) e) / n
    | .row _ => 0
  | none => 0

/-- The executed events (each reads the earlier ones only). -/
def execZ (A : Fin n → ℕ → ℝ) (e : ℕ) : Fin n → ℝ :=
  net.evExec A (fun i e' => if _h : e' < e then execZ A e' i else 0) e
termination_by e
decreasing_by exact _h

variable {net} {A A' Z Z' : Fin n → ℕ → ℝ}

lemma evExec_congr (hwf : net.WF) (e : ℕ) (hA : ∀ l b, b < e → A l b = A' l b)
    (hZ : ∀ l b, b < e → Z l b = Z' l b) : net.evExec A Z e = net.evExec A' Z' e := by
  rcases h : net.lab e with _ | ⟨a, t⟩
  · simp only [evExec, h]
  · obtain rfl := slot_of_lab h
    have hR := hwf a
    simp only [evExec, h]
    rcases hi : net.ins a with ⟨k, e₀⟩ | ⟨k, e₀⟩ | e₀ | ⟨e₀, e₁⟩
    · rw [hi] at hR
      funext i
      refine congrArg (· / (n : ℝ)) (Finset.sum_congr rfl fun j _ => ?_)
      rw [oRow_congr hwf k false hR (hA i) (hZ i), oRow_congr hwf k false hR (hA j) (hZ j)]
    · rw [hi] at hR
      funext i
      refine congrArg (· / (n : ℝ)) (Finset.sum_congr rfl fun j _ => ?_)
      rw [oRow_congr hwf k true hR (hA i) (hZ i), oRow_congr hwf k true hR (hA j) (hZ j)]
    · rfl
    · funext i
      exact congrArg (· / (n : ℝ)) (Finset.sum_congr rfl fun l _ => psiR_congr hwf (hA l) (hZ l))

lemma execZ_unfold (A : Fin n → ℕ → ℝ) (e : ℕ) :
    net.execZ A e = net.evExec A (fun i e' => if e' < e then net.execZ A e' i else 0) e := by
  rw [execZ]
  simp only [dite_eq_ite]

/-- Event e of the executed program reads the columns below e only. -/
lemma execZ_congr (hwf : net.WF) : ∀ e, (∀ l b, b < e → A l b = A' l b) → net.execZ A e = net.execZ A' e := by
  intro e
  induction e using Nat.strong_induction_on with
  | _ e ih =>
  intro hA
  rw [execZ_unfold, execZ_unfold]
  refine evExec_congr hwf e hA fun l e' he => ?_
  simp only [he, ↓reduceIte, ih e' he fun l b hb => hA l b (by omega)]

/-- The executed events in terms of the full event array. -/
lemma execZ_eq (hwf : net.WF) (A : Fin n → ℕ → ℝ) (e : ℕ) :
    net.execZ A e = net.evExec A (fun i e' => net.execZ A e' i) e := by
  rw [execZ_unfold]
  exact evExec_congr hwf e (fun _ _ _ => rfl) fun l e' he => by simp only [he, ↓reduceIte]

end Exec

/-! ### Slots of the instructions -/

section Slot

variable {u z : ℕ → ℝ} {a : Tag} {t : ℕ}

lemma pTr_fwd {k : Mat} {e : RE Tag Vec} (h : net.ins a = .fwd k e) : net.pTr (net.slot a t) = false := by
  simp only [pTr, lab_slot, h]

lemma pTr_bwd {k : Mat} {e : RE Tag Vec} (h : net.ins a = .bwd k e) : net.pTr (net.slot a t) = true := by
  simp only [pTr, lab_slot, h]

lemma phiR_fwd {k : Mat} {e : RE Tag Vec} (h : net.ins a = .fwd k e) :
    net.phiR u z (net.slot a t) = net.reR u z t e := by
  simp only [phiR, lab_slot, h]

lemma phiR_bwd {k : Mat} {e : RE Tag Vec} (h : net.ins a = .bwd k e) :
    net.phiR u z (net.slot a t) = net.reR u z t e := by
  simp only [phiR, lab_slot, h]

lemma psiR_mom {e e' : RE Tag Vec} (h : net.ins a = .mom e e') :
    net.psiR u z (net.slot a t) = net.reR u z t e * net.reR u z t e' := by
  simp only [psiR, lab_slot, h]

end Slot

/-! ### The executed program's G-vars and events -/

section Arrays

variable (net) [Fintype Mat]

/-- The executed program's input map: slot a reads the rows of the first a G-vars and their events. -/
def Xexec : GenX.InMap := fun {_} a G j => net.phiR (eg (G j)) (fun e => net.execZ (fun i => eg (G i)) e j) a

variable (T : ℕ) {n : ℕ} (Ws : Idx (net.nMat T) n → ℝ)

/-- The executed program's G-vars. -/
abbrev aA : Fin n → ℕ → ℝ := fun i => eg (GenX.gvarsT (net.pMat T) net.pTr net.Xexec n (net.K T) Ws i)

/-- The executed program's events. -/
abbrev aZ : Fin n → ℕ → ℝ := fun i e => net.execZ (net.aA T Ws) e i

variable {net}

/-- The input of slot k ≤ K, computed from the stage-k array, is phiR read from the full rows and events. -/
lemma xin_Xexec (hwf : net.WF) {k : ℕ} (hk : k ≤ net.K T) (j : Fin n) :
    GenX.xin net.Xexec (GenX.gvarsT (net.pMat T) net.pTr net.Xexec n k Ws) k j =
      net.phiR (net.aA T Ws j) (net.aZ T Ws j) k := by
  have hres := GenX.gvarsT_restrict (net.pMat T) net.pTr net.Xexec Ws hk
  have hrow : ∀ i b, b < k → eg (GenX.gvarsT (net.pMat T) net.pTr net.Xexec n k Ws i) b = net.aA T Ws i b := by
    intro i b hb
    rw [← hres]
    simp only [eg, hb, lt_of_lt_of_le hb hk, ↓reduceDIte]
    rfl
  unfold GenX.xin
  simp only [le_refl, ↓reduceDIte]
  refine phiR_congr hwf (hrow j) fun e he => ?_
  exact congrFun (execZ_congr hwf e fun l b hb => hrow l b (by omega)) j

/-- G-var k is the executed op of its matrix on its input. -/
theorem aA_col (hwf : net.WF) {k : ℕ} (hk : k < net.K T) (i : Fin n) :
    net.aA T Ws i k = (if net.pTr k then
        Ops.linearT (1 / Real.sqrt n) (blk Ws (net.pMat T k)) (fun j => net.phiR (net.aA T Ws j) (net.aZ T Ws j) k)
      else Ops.linear (1 / Real.sqrt n) (blk Ws (net.pMat T k)) (fun j => net.phiR (net.aA T Ws j) (net.aZ T Ws j) k))
      i := by
  show eg (GenX.gvarsT (net.pMat T) net.pTr net.Xexec n (net.K T) Ws i) k = _
  simp only [eg, hk, ↓reduceDIte]
  rw [GenX.gvarsT_col (net.pMat T) net.pTr net.Xexec Ws hk i, funext (xin_Xexec T Ws hwf hk.le)]

section Use

variable {a : Tag} {t : ℕ}

lemma pMat_fwd (T : ℕ) {k : Mat} {e : RE Tag Vec} (h : net.ins a = .fwd k e) :
    net.pMat T (net.slot a t) = net.matIdx T k := by
  simp only [pMat, lab_slot, h]

lemma pMat_bwd (T : ℕ) {k : Mat} {e : RE Tag Vec} (h : net.ins a = .bwd k e) :
    net.pMat T (net.slot a t) = net.matIdx T k := by
  simp only [pMat, lab_slot, h]

end Use

variable {T}

/-- A forward use at step t ≤ T: the executed op of the initial matrix on its input. -/
lemma aA_fwd (hwf : net.WF) {a : Tag} {k : Mat} {e : RE Tag Vec} {t : ℕ} (h : net.ins a = .fwd k e) (ht : t ≤ T)
    (i : Fin n) : net.aA T Ws i (net.slot a t) =
      Ops.linear (1 / Real.sqrt n) (net.W0 T Ws k) (fun l => net.reR (net.aA T Ws l) (net.aZ T Ws l) t e) i := by
  rw [aA_col T Ws hwf (slot_lt_K ht a) i, pTr_fwd h, pMat_fwd T h]
  simp only [phiR_fwd h, Bool.false_eq_true, ↓reduceIte]
  rfl

/-- A transposed use at step t ≤ T: the executed transposed op of the initial matrix on its input. -/
lemma aA_bwd (hwf : net.WF) {a : Tag} {k : Mat} {e : RE Tag Vec} {t : ℕ} (h : net.ins a = .bwd k e) (ht : t ≤ T)
    (i : Fin n) : net.aA T Ws i (net.slot a t) =
      Ops.linearT (1 / Real.sqrt n) (net.W0 T Ws k) (fun l => net.reR (net.aA T Ws l) (net.aZ T Ws l) t e) i := by
  rw [aA_col T Ws hwf (slot_lt_K ht a) i, pTr_bwd h, pMat_bwd T h]
  simp only [phiR_bwd h, ↓reduceIte]
  rfl

/-- The free vector inits are the placeholder G-vars. -/
theorem aA_vslot (net : Net Tag Mat Vec) (T : ℕ) {n : ℕ} (Ws : Idx (net.nMat T) n → ℝ) (v : Vec) (i : Fin n) :
    net.aA T Ws i (net.vslot v) = net.g0 T Ws v i := by
  have hk := vslot_lt_K (net := net) T v
  have hx : GenX.xin net.Xexec (GenX.gvarsT (net.pMat T) net.pTr net.Xexec n (net.vslot v) Ws) (net.vslot v) =
      fun _ => 1 := by
    funext j
    unfold GenX.xin
    simp only [le_refl, ↓reduceDIte]
    show net.phiR _ _ (net.vslot v) = 1
    simp only [phiR, lab_vslot]
  show eg (GenX.gvarsT (net.pMat T) net.pTr net.Xexec n (net.K T) Ws i) (net.vslot v) = _
  simp only [eg, hk, ↓reduceDIte]
  rw [GenX.gvarsT_col (net.pMat T) net.pTr net.Xexec Ws hk i, hx]
  simp only [pTr, pMat, lab_vslot, Bool.false_eq_true, ↓reduceIte]
  rfl

/-! ### Events of the executed program -/

variable (T)

theorem aZ_fwd (hwf : net.WF) {a : Tag} {k : Mat} {e₀ : RE Tag Vec} {t : ℕ} (h : net.ins a = .fwd k e₀)
    (i : Fin n) : net.aZ T Ws i (net.slot a t) = (∑ j, net.oQ k t
      (net.oRow k false e₀ t (net.aA T Ws i) (net.aZ T Ws i))
      (net.oRow k false e₀ t (net.aA T Ws j) (net.aZ T Ws j))) / n := by
  show net.execZ _ _ i = _
  rw [execZ_eq hwf]
  simp only [evExec, lab_slot, h]

theorem aZ_bwd (hwf : net.WF) {a : Tag} {k : Mat} {e₀ : RE Tag Vec} {t : ℕ} (h : net.ins a = .bwd k e₀)
    (i : Fin n) : net.aZ T Ws i (net.slot a t) = (∑ l, net.oQ k t
      (net.oRow k true e₀ t (net.aA T Ws i) (net.aZ T Ws i))
      (net.oRow k true e₀ t (net.aA T Ws l) (net.aZ T Ws l))) / n := by
  show net.execZ _ _ i = _
  rw [execZ_eq hwf]
  simp only [evExec, lab_slot, h]

theorem aZ_mom (hwf : net.WF) {a : Tag} {e e' : RE Tag Vec} {t : ℕ} (h : net.ins a = .mom e e') (i : Fin n) :
    net.aZ T Ws i (net.slot a t) = (∑ l, net.psiR (net.aA T Ws l) (net.aZ T Ws l) (net.slot a t)) / n := by
  show net.execZ _ _ i = _
  rw [execZ_eq hwf]
  simp only [evExec, lab_slot, h]

end Arrays

end Net

end TensorEngine.Programs.AdamNet
