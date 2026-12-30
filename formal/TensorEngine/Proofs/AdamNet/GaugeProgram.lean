/- The AdamW tape. Reuse Net's layout and its interleaved Outer registers.
   The odd column stores the original draw on the input (also needed
   for own-update tests); retain it at read time. The even register
   averages the separately retained Adam displacements. -/
import TensorEngine.Proofs.AdamNet.GaugeRun
import TensorEngine.Proofs.AdamNet.ProductExec

open Finset

noncomputable section

namespace TensorEngine.Programs.AdamNet.Net

open GenX
open TensorEngine.Programs.Outer (Kern ordM matM trM sigM xO reg row)

abbrev Tape := (ℕ → ℝ) × (ℕ → ℝ)

def tape (b : ℕ) (x : Fin (b + b) → ℝ) : Tape := (cols b x, events b x)

variable {Tag Mat Vec : Type} [Fintype Tag] [Fintype Vec]
  (net : Net Tag Mat Vec) (s : Schedule Mat Vec)

def outputW (x : Tape) (t : ℕ) (a : Tag) :=
  match net.ins a with
  | .fwd k _ | .bwd k _ =>
    (s.mat k).retain (net.mlr k) t * x.1 (net.slot a t) - net.mlr k * x.2 (net.slot a t)
  | _ => 0

def vecW (x : Tape) (v : Vec) (t : ℕ) : ℝ :=
  (s.vec v).retain (net.vlr v) t * net.initR x.1 v -
    net.vlr v * (s.vec v).offset (net.vlr v) (net.acfg (net.veps v)) (fun r =>
      if _h : r < t then
        let eval := net.ev (net.outputW s x r) (net.momR x.2 r) (fun w => vecW x w r)
        ∑ p, eval ((net.vgrad v).l p) * eval ((net.vgrad v).r p)
      else 0) t
termination_by t

def readW (x : Tape) (t : ℕ) :=
  net.ev (net.outputW s x t) (net.momR x.2 t) (fun v => net.vecW s x v t)

/-- Both gradients use the same decoder, even in a transposed read. -/
def gradW (x y : Tape) (g : Outer Tag Vec) (r : ℕ) :=
  ∑ p, net.readW s x r (g.l p) * net.readW s y r (g.r p)

lemma vecW_eq (x : Tape) (v : Vec) (t : ℕ) :
    net.vecW s x v t = (s.vec v).retain (net.vlr v) t * net.initR x.1 v -
      net.vlr v * (s.vec v).offset (net.vlr v) (net.acfg (net.veps v))
        (net.gradW s x x (net.vgrad v)) t := by
  rw [vecW]
  congr 2
  exact Clock.offset_congr _ _ _ fun r hr => by simp only [hr, ↓reduceDIte, gradW, readW]

def shiftW (k : Mat) (t : ℕ) (x y : Tape) :=
  (s.mat k).offset (net.mlr k) (net.acfg (net.meps k)) (net.gradW s x y (net.mgrad k)) t

def pairW (j : ℕ) (x y : Tape) : ℝ :=
  match net.lab j with
  | none => 0
  | some (a,t) =>
    match net.ins a with
    | .fwd k e => net.shiftW s k t x y * net.readW s y t e
    | .bwd k e => net.shiftW s k t y x * net.readW s y t e
    | .mom e f => net.readW s y t e * net.readW s y t f
    | .row _ => 0

def inputW (j : ℕ) (x : Tape) : ℝ :=
  match net.lab j with
  | none => 1
  | some (a,t) =>
    match net.ins a with
    | .fwd _ e | .bwd _ e => net.readW s x t e
    | _ => 1

def kernelW : Kern ordM := fun b x y =>
  if h : 0 < ordM b then net.pairW s (b / 2) (tape b x) (tape b (y ⟨0,h⟩))
  else net.inputW s (b / 2) (tape b x)

variable [Fintype Mat] (T : ℕ) {n : ℕ} (W : Idx (net.nMat T) n → ℝ)

abbrev gvarsW :=
  GenX.gvarsT (matM (net.pMat T)) (trM net.pTr) (xO ordM (net.kernelW s) (sigM fun _ => 1))
    n (2 * net.K T) W

/-- Prefix available just before line b. -/
def beforeW (b : ℕ) (hb : b ≤ 2 * net.K T) (i : Fin n) :=
  tape b (row ordM (net.kernelW s) (net.gvarsW s T W) b hb i)

variable {net T} {b j : ℕ}

lemma beforeW_event (hb : b ≤ 2 * net.K T) (hj : j < b / 2) (i : Fin n) :
    (net.beforeW s T W b hb i).2 j =
      (∑ l, net.pairW s j (net.beforeW s T W (2*j) (by omega) i)
        (net.beforeW s T W (2*j) (by omega) l)) / n := by
  have he : ordM (2*j) = 1 := ite_eq_left (by omega)
  let G := net.gvarsW s T W
  have hz : (net.beforeW s T W b hb i).2 j = reg ordM (net.kernelW s) G (2*j) i := by
    simp only [beforeW, tape, events, dite_eq_left hj, row]
    exact Fin.append_right _ _ (⟨2*j, by omega⟩ : Fin b)
  rw [hz, Outer.reg_of_le _ _ G (by omega)]
  simp only [kernelW, dite_eq_left (show 0 < ordM (2*j) by omega), show 2*j/2 = j by omega]
  have eq := Outer.sum_fin_one he (fun l => net.pairW s j (net.beforeW s T W (2*j) (by omega) i)
    (net.beforeW s T W (2*j) (by omega) l))
  rw [show (n : ℝ) ^ ordM (2*j) = n by rw [he, pow_one]]
  exact congrArg (fun z : ℝ => z / n) eq

lemma beforeW_col (hb : b ≤ 2 * net.K T) (hj : j < b / 2) (i : Fin n) :
    (net.beforeW s T W b hb i).1 j =
      let X := fun l => net.inputW s j (net.beforeW s T W (2*j+1) (by omega) l)
      let B := blk W (net.pMat T j)
      (if net.pTr j then Ops.linearT (1 / Real.sqrt n) B X
        else Ops.linear (1 / Real.sqrt n) B X) i := by
  have h : 2*j+1 < 2 * net.K T := by omega
  have hc : (net.beforeW s T W b hb i).1 j = net.gvarsW s T W i ⟨2*j+1,h⟩ := by
    simp only [beforeW, tape, cols, dite_eq_left hj, row]
    exact Fin.append_left _ _ (⟨2*j+1, by omega⟩ : Fin b)
  rw [hc]
  unfold gvarsW
  rw [GenX.gvarsT_col _ _ _ W h i, ← GenX.gvarsT_restrict _ _ _ W h.le,
    Outer.xin_xO _ _ le_rfl, Outer.reg_restrict _ h.le _ le_rfl]
  have hi (l : Fin n) : reg ordM (net.kernelW s) (net.gvarsW s T W) (2*j+1) l =
      net.inputW s j (net.beforeW s T W (2*j+1) h.le l) := by
    have he : ordM (2*j+1) = 0 := ite_eq_right (by omega)
    rw [Outer.reg_of_le _ _ _ h.le]
    simp only [kernelW, dite_eq_right (lt_irrefl (0 : ℕ)),
      show (2*j+1)/2 = j by omega, he, pow_zero, div_one, sum_const, card_univ,
      Fintype.card_unique, one_smul]
    rfl
  unfold gvarsW at hi
  simp only [trM, matM, sigM, show (2*j+1)/2 = j by omega,
    ite_eq_right (show ¬(2*j+1)%2 = 0 by omega), hi, one_mul]

end TensorEngine.Programs.AdamNet.Net
