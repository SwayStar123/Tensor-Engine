/- Exact NE⊗OR⊤ execution of AdamNet. Unlike the scalar events in Outer.kernM, the Adam
   registers can depend on BOTH rows of a pair. Keep the same draw even at a transpose. -/
import TensorEngine.Proofs.AdamNet.ExecEq
import TensorEngine.Proofs.Programs.Outer.Embed

open Finset

noncomputable section

namespace TensorEngine.Programs.AdamNet.Net

open GenX
open TensorEngine.Programs.Outer (Kern ordM matM trM sigM xO reg row)

variable {Tag Mat Vec : Type} [Fintype Tag] [Fintype Vec] (net : Net Tag Mat Vec)

/-- The summand of the event at slot j, with the current row first and summed row second. -/
def pair (j : ℕ) (u z v w : ℕ → ℝ) : ℝ :=
  match net.lab j with
  | none => 0
  | some (a, t) =>
    match net.ins a with
    | .fwd k e => net.oQ k t (net.oRow k false e t u z) (net.oRow k false e t v w)
    | .bwd k e => net.oQ k t (net.oRow k true e t u z) (net.oRow k true e t v w)
    | .mom _ _ => net.psiR v w j
    | .row _ => 0

private lemma evExec_pair {n : ℕ} (A Z : Fin n → ℕ → ℝ) (j : ℕ) (i : Fin n) :
    (∑ l, net.pair j (A i) (Z i) (A l) (Z l)) / n = net.evExec A Z j i := by
  rcases h : net.lab j with _ | ⟨a, t⟩
  · simp [pair, evExec, h]
  cases hi : net.ins a <;> simp [pair, evExec, h, hi]

/-- At stage b decode the b/2 completed slots: odd G-vars, even registers. -/
def cols (b : ℕ) (x : Fin (b + b) → ℝ) (j : ℕ) : ℝ :=
  if _h : j < b / 2 then x ⟨2 * j + 1, by omega⟩ else 0

def events (b : ℕ) (x : Fin (b + b) → ℝ) (j : ℕ) : ℝ :=
  if _h : j < b / 2 then x ⟨b + 2 * j, by omega⟩ else 0

/-- Line 2j computes the event, 2j+1 the input of matrix use j. -/
def productKern : Kern ordM := fun b x y =>
  if h : 0 < ordM b then
    net.pair (b / 2) (cols b x) (events b x) (cols b (y ⟨0, h⟩)) (events b (y ⟨0, h⟩))
  else net.phiR (cols b x) (events b x) (b / 2)

private lemma reg_even {n a j : ℕ} (G : Fin n → Fin a → ℝ) (h : 2 * j ≤ a) (i : Fin n) :
    let R := row ordM net.productKern G (2 * j) h
    reg ordM net.productKern G (2 * j) i =
      net.evExec (fun l => cols (2 * j) (R l)) (fun l => events (2 * j) (R l)) j i := by
  intro R
  have he : ordM (2 * j) = 1 := ite_eq_left (by omega)
  rw [← evExec_pair, Outer.reg_of_le _ _ G h]
  have hs (β : Fin (ordM (2 * j)) → Fin n) : net.productKern (2 * j) (R i) (fun l => R (β l)) =
      net.pair j (cols (2 * j) (R i)) (events (2 * j) (R i))
        (cols (2 * j) (R (β ⟨0, by omega⟩))) (events (2 * j) (R (β ⟨0, by omega⟩))) := by
    rw [productKern, dite_eq_left (by omega), show 2 * j / 2 = j by omega]
  simp only [R] at hs
  simp only [hs]
  rw [Outer.sum_fin_one he (fun l => net.pair j (cols (2 * j) (R i)) (events (2 * j) (R i))
    (cols (2 * j) (R l)) (events (2 * j) (R l))), he, pow_one]

private lemma reg_odd {n a j : ℕ} (G : Fin n → Fin a → ℝ) (h : 2 * j + 1 ≤ a) (i : Fin n) :
    let b := 2 * j + 1
    let x := row ordM net.productKern G b h i
    reg ordM net.productKern G b i = net.phiR (cols b x) (events b x) j := by
  intro b x
  have he : ordM (2 * j + 1) = 0 := ite_eq_right (by omega)
  rw [Outer.reg_of_le _ _ G h]
  simp only [productKern, dite_eq_right (lt_irrefl (0 : ℕ)),
    show (2 * j + 1) / 2 = j by omega, he, pow_zero, div_one, sum_const, card_univ,
    Fintype.card_unique, one_smul]
  rfl

variable [Fintype Mat] (T : ℕ) {n : ℕ} (Ws : Idx (net.nMat T) n → ℝ)

/-- The interleaved array on the program's own initialization. -/
abbrev productG := GenX.gvarsT (matM (net.pMat T)) (trM net.pTr)
    (xO ordM net.productKern (sigM fun _ => 1)) n (2 * net.K T) Ws

variable {net}

/-- The odd columns and even registers are exactly the executed columns and events. -/
theorem product_slots (hwf : net.WF) : ∀ j (hj : j < net.K T) (i : Fin n),
    net.productG T Ws i ⟨2 * j + 1, by omega⟩ = net.aA T Ws i j ∧
    reg ordM net.productKern (net.productG T Ws) (2 * j) i = net.aZ T Ws i j := by
  intro j
  induction j using Nat.strong_induction_on with
  | _ j ih =>
  intro hj i
  let G := net.productG T Ws
  have earlier (b : ℕ) (hb : b ≤ 2 * net.K T) (hd : b / 2 = j) (l : Fin n) (d : ℕ) (hdj : d < j) :
      cols b (row ordM net.productKern G b hb l) d = net.aA T Ws l d ∧
      events b (row ordM net.productKern G b hb l) d = net.aZ T Ws l d := by
    have hh := ih d hdj (hdj.trans hj) l
    have ha : 2 * d + 1 < b := by omega
    have hz : 2 * d < b := by omega
    simp only [cols, events, dite_eq_left (hdj.trans_eq hd.symm), row]
    constructor
    · exact (Fin.append_left _ _ (⟨2 * d + 1, ha⟩ : Fin b)).trans hh.1
    · exact (Fin.append_right _ _ (⟨2 * d, hz⟩ : Fin b)).trans hh.2
  constructor
  · rw [aA_col T Ws hwf hj i]
    have h : 2 * j + 1 < 2 * net.K T := by omega
    have hd : (2 * j + 1) / 2 = j := by omega
    unfold productG
    rw [gvarsT_col _ _ _ Ws h i, ← gvarsT_restrict _ _ _ Ws h.le,
      Outer.xin_xO _ _ le_rfl, Outer.reg_restrict _ h.le _ le_rfl]
    have hin (l : Fin n) : reg ordM net.productKern G (2 * j + 1) l =
        net.phiR (net.aA T Ws l) (net.aZ T Ws l) j := by
      rw [reg_odd _ _ h.le l]
      exact phiR_congr hwf (fun d hdj => (earlier _ h.le hd l d hdj).1)
        (fun d hdj => (earlier _ h.le hd l d hdj).2)
    simp only [trM, matM, sigM, hd, ite_eq_right (show ¬(2 * j + 1) % 2 = 0 by omega), one_mul]
    simp only [G, productG] at hin
    simp only [hin]
  · have h : 2 * j ≤ 2 * net.K T := by omega
    rw [reg_even _ _ h i, aZ, execZ_eq hwf]
    exact congrFun (evExec_congr hwf j
      (fun l d hdj => (earlier _ h (by omega) l d hdj).1)
      (fun l d hdj => (earlier _ h (by omega) l d hdj).2)) i

/-- Evaluate any row from the interleaved array. -/
def decode (net : Net Tag Mat Vec) (T t : ℕ) (e : RE Tag Vec)
    (x : Fin (2 * net.K T + 2 * net.K T) → ℝ) : ℝ :=
  net.reR (cols (2 * net.K T) x) (events (2 * net.K T) x) t e

/-- This is the executed Adam run, including updates on the matrix whose transpose is read. -/
theorem decode_exec (hwf : net.WF) {t : ℕ} (ht : t ≤ T) (e : RE Tag Vec) (i : Fin n) :
    net.decode T t e (row ordM net.productKern (net.productG T Ws) (2 * net.K T) le_rfl i) =
      net.reW (net.exRun T Ws t).W (net.exRun T Ws t).w e i := by
  rw [reW_exRun hwf ht]
  unfold decode
  refine reR_congr_all (J := net.K T) ?_ ?_ (vslot_lt_K T) t
    (fun b r hr => slot_lt_K (hr.trans ht) b) e
  · intro j hj
    have h : 2 * j + 1 < 2 * net.K T := by omega
    rw [cols, dite_eq_left (by omega), row]
    exact (Fin.append_left _ _ (⟨2 * j + 1, h⟩ : Fin (2 * net.K T))).trans
      (product_slots T Ws hwf j hj i).1
  · intro j hj
    have h : 2 * j < 2 * net.K T := by omega
    rw [events, dite_eq_left (by omega), row]
    exact (Fin.append_right _ _ (⟨2 * j, h⟩ : Fin (2 * net.K T))).trans
      (product_slots T Ws hwf j hj i).2

end TensorEngine.Programs.AdamNet.Net
