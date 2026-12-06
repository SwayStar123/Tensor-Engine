/- The executed Adam run IS the executed program (exact, every width, every weight value).

   Starting from the program's arrays as weights (`init`: U = [g0, 0], W = W_0, v = g1, moments 0), after t ≤ T
   executed Adam steps (`run`, gradients `netGradU/W/V` = the derivatives of the loss): the first layer is h1_t,
   the readout weights are v_t, the hidden matrix acts as
     W_t x/√n = W_0 x/√n − η (1/n) Σ_j (Σ_(s<t) qW_ij(s)) x_j          (and its transpose),
   the Adam moments of every entry are the EMAs of its (scaled) gradient history, the second layer is h2_t, the
   output is the event f_t = (1/n) Σ_l v_t,l act(h2_t,l), the backprop signals are δh2_t and δx1_t, all read
   from the rows and events of the executed program `Xexec` (`run_identity`). The program's G-vars are the
   executed ops on these inputs (`aA_fI`, `aA_bI`). -/
import TensorEngine.Proofs.Programs.Adam.History
import TensorEngine.Proofs.Programs.UpdateMap.Action
import Mathlib.Analysis.Real.Sqrt
import Mathlib.Algebra.BigOperators.Ring.Finset
import TensorEngine.Proofs.Programs.Adam.Congr
import TensorEngine.Proofs.Programs.General.X.MlpNet

open Finset

set_option linter.deprecated false

noncomputable section

namespace TensorEngine.Programs.AdamMlp

open GenX

/-! ### Layout facts -/

section Layout

variable {T : ℕ}

lemma isW_fI (t : ℕ) : IsW (fI t) := by unfold IsW fI; omega
lemma isW_bI (t : ℕ) : IsW (bI t) := by unfold IsW bI; omega
lemma aMat_fI (t : ℕ) : aMat T (fI t) = 0 := by unfold aMat; rw [if_pos (isW_fI t)]
lemma aMat_bI (t : ℕ) : aMat T (bI t) = 0 := by unfold aMat; rw [if_pos (isW_bI t)]
lemma aTr_fI (t : ℕ) : aTr (fI t) = false := by unfold aTr fI; simp
lemma aTr_bI (t : ℕ) : aTr (bI t) = true := by unfold aTr bI; simp; omega
lemma fI_lt_K {t : ℕ} (h : t ≤ T) : fI t < K T := by unfold fI K; omega
lemma oI_lt_K {t : ℕ} (h : t ≤ T) : oI t < K T := by unfold oI K; omega
lemma bI_lt_K {t : ℕ} (h : t < T) : bI t < K T := by unfold bI K; omega

lemma phiRow_fI (c : Cfg) [Plan c] (t : ℕ) (u z : ℕ → ℝ) : phiRow c (fI t) u z = x1 c u z t := by
  unfold phiRow fI
  rw [if_pos (by omega)]
  congr 1
  omega

lemma phiRow_bI (c : Cfg) [Plan c] (t : ℕ) (u z : ℕ → ℝ) : phiRow c (bI t) u z = dd c u z t := by
  unfold phiRow bI
  rw [if_neg (by omega), if_pos (by omega)]
  congr 1
  omega

lemma psiRow_oI (c : Cfg) [Plan c] (t : ℕ) (u z : ℕ → ℝ) : psiRow c (oI t) u z = vv c u z t * c.act (h2 c u z t) := by
  unfold psiRow oI
  rw [if_pos (by omega), show (3 + 3 * t - 2) / 3 = t by omega]

end Layout

/-! ### The executed program's columns -/

section Prog

variable (c : Cfg) [Plan c] (T : ℕ) {n : ℕ} (Ws : Idx (K T + 1) n → ℝ)

local notation "Aa" => aA c T Ws
local notation "Zz" => aZ c T Ws

/-- The input of instruction k ≤ K T, computed from the stage-k array, is phiRow read from the full rows and
    events. -/
lemma xin_Xexec {k : ℕ} (hk : k ≤ K T) (j : Fin n) :
    GenX.xin (Xexec c) (GenX.gvarsT (aMat T) aTr (Xexec c) n k Ws) k j = phiRow c k (Aa j) (Zz j) := by
  refine GenX.xin_eventInput (aMat T) aTr Ws (fun {_} => evExec c) (phiRow c) hk j ?_
  intro A A' hA
  exact phiRow_congr k _ _ _ _ (hA j) fun e he =>
    congrFun (execZ_congr _ _ e fun l b hb => hA l b (by omega)) j

lemma aA_col {k : ℕ} (hk : k < K T) (i : Fin n) :
    Aa i k = (if aTr k then Ops.linearT (1 / Real.sqrt n) (blk Ws (aMat T k)) (fun j => phiRow c k (Aa j) (Zz j))
      else Ops.linear (1 / Real.sqrt n) (blk Ws (aMat T k)) (fun j => phiRow c k (Aa j) (Zz j))) i := by
  exact GenX.eventInput_col (aMat T) aTr Ws (fun {_} => evExec c) (phiRow c) hk
    (xin_Xexec c T Ws hk.le) i

/-- The forward use at step t ≤ T: g^(fI t) = W_0 x1_t/√n. -/
lemma aA_fI {t : ℕ} (ht : t ≤ T) (i : Fin n) :
    Aa i (fI t) = (∑ j, blk Ws 0 i j * x1 c (Aa j) (Zz j) t) * (1 / Real.sqrt n) := by
  rw [aA_col c T Ws (fI_lt_K ht) i, aTr_fI, aMat_fI]
  simp only [Bool.false_eq_true, if_false, Ops.linear_apply, phiRow_fI]

/-- The transposed use at step t < T: g^(bI t) = W_0ᵀ δh2_t/√n. -/
lemma aA_bI {t : ℕ} (ht : t < T) (j : Fin n) :
    Aa j (bI t) = (∑ l, dd c (Aa l) (Zz l) t * blk Ws 0 l j) * (1 / Real.sqrt n) := by
  rw [aA_col c T Ws (bI_lt_K ht) j, aTr_bI, aMat_bI]
  simp only [if_true, Ops.linearT_apply, phiRow_bI]

/-- The events in terms of the rows and events. -/
lemma aZ_fwd (i : Fin n) (t : ℕ) :
    Zz i (3 * t) = (∑ j, (∑ s : Fin t, mCarry c (t - 1 - s) (qW c Aa Zz i j s)) * x1 c (Aa j) (Zz j) t) / n := by
  show execZ c Aa (3 * t) i = _
  rw [execZ_eq]
  unfold evExec
  rw [if_pos (by omega), show 3 * t / 3 = t by omega]

lemma aZ_out (i : Fin n) (t : ℕ) :
    Zz i (3 * t + 1) = (∑ l, vv c (Aa l) (Zz l) t * c.act (h2 c (Aa l) (Zz l) t)) / n := by
  show execZ c Aa (3 * t + 1) i = _
  rw [execZ_eq]
  unfold evExec
  rw [if_neg (by omega), if_pos (by omega), show (3 * t + 1) / 3 = t by omega]

lemma aZ_bwd (j : Fin n) (t : ℕ) :
    Zz j (3 * t + 2) = (∑ l, (∑ s : Fin t, mCarry c (t - 1 - s) (qW c Aa Zz l j s)) * dd c (Aa l) (Zz l) t) / n := by
  show execZ c Aa (3 * t + 2) j = _
  rw [execZ_eq]
  unfold evExec
  rw [if_neg (by omega), if_neg (by omega), show (3 * t + 2) / 3 = t by omega]

end Prog

/-! ### T executed Adam steps -/

section Run

variable (c : Cfg) (T : ℕ) {n : ℕ} (Ws : Idx (K T + 1) n → ℝ)

local notation "Aa" => aA c T Ws
local notation "Zz" => aZ c T Ws
local notation "Sx" => run c (init c T Ws)

/-- The scaled gradient history of U_i0, of v_i and of W_ij. -/
abbrev gUh (i : Fin n) (r : ℕ) : ℝ := d1 c (Aa i) (Zz i) r * c.dact (h1 c (Aa i) (Zz i) r)
abbrev gVh (i : Fin n) (r : ℕ) : ℝ := gV c (Aa i) (Zz i) r
abbrev pWh (i j : Fin n) (r : ℕ) : ℝ := dd c (Aa i) (Zz i) r * x1 c (Aa j) (Zz j) r

/-- The invariant after t executed steps. -/
def Inv (t : ℕ) : Prop :=
  (∀ i, (Sx t).U i 0 = h1 c (Aa i) (Zz i) t) ∧
  (∀ i, (Sx t).v i = vv c (Aa i) (Zz i) t) ∧
  (∀ (x : Fin n → ℝ) i, (∑ j, (Sx t).W i j * x j) * (1 / Real.sqrt n)
      = (∑ j, blk Ws 0 i j * x j) * (1 / Real.sqrt n)
        - c.η * ((∑ j, (∑ s : Fin t, qW c Aa Zz i j s) * x j) / n)) ∧
  (∀ (y : Fin n → ℝ) j, (∑ l, y l * (Sx t).W l j) * (1 / Real.sqrt n)
      = (∑ l, y l * blk Ws 0 l j) * (1 / Real.sqrt n)
        - c.η * ((∑ l, (∑ s : Fin t, qW c Aa Zz l j s) * y l) / n))

variable {c T Ws}

lemma inv_h1 {t : ℕ} (hI : Inv c T Ws t) (i : Fin n) : netH1 (Sx t).U x0 i = h1 c (Aa i) (Zz i) t := by
  rw [netH1_apply, Fin.sum_univ_two]
  simp [hI.1 i]

lemma inv_h2 {t : ℕ} (ht : t ≤ T) (hI : Inv c T Ws t) (i : Fin n) :
    netH2 c.act (Sx t).W (Sx t).U x0 i = h2 c (Aa i) (Zz i) t := by
  rw [netH2_apply]
  simp_rw [inv_h1 hI]
  rw [hI.2.2.1 _ i, h2, aZ_fwd c T Ws i t, aA_fI c T Ws ht i]
  rfl

lemma inv_out {t : ℕ} (ht : t ≤ T) (hI : Inv c T Ws t) :
    netOut c.act (Sx t).W (Sx t).U (Sx t).v x0
      = (∑ l, vv c (Aa l) (Zz l) t * c.act (h2 c (Aa l) (Zz l) t)) / n := by
  rw [netOut_apply, mul_one_div]
  congr 1
  refine Finset.sum_congr rfl fun i _ => ?_
  rw [hI.2.1 i, inv_h2 ht hI i]

lemma inv_delta2 {t : ℕ} (ht : t ≤ T) (hI : Inv c T Ws t) (i : Fin n) :
    netDelta2 c.act c.dact c.dl (Sx t).W (Sx t).U (Sx t).v x0 i = dd c (Aa i) (Zz i) t := by
  unfold netDelta2 dd
  rw [inv_out ht hI, hI.2.1 i, inv_h2 ht hI i, ← aZ_out c T Ws i t]

lemma inv_dx1 {t : ℕ} (ht : t < T) (hI : Inv c T Ws t) (j : Fin n) :
    netDx1 c.act c.dact c.dl (Sx t).W (Sx t).U (Sx t).v x0 j = d1 c (Aa j) (Zz j) t := by
  rw [netDx1_apply]
  simp_rw [inv_delta2 ht.le hI]
  rw [hI.2.2.2 _ j, ← aA_bI c T Ws ht j, d1, aZ_bwd c T Ws j t]
  simp only [mCarry_adam]

lemma sqrt_n_pos (i : Fin n) : 0 < Real.sqrt n := Real.sqrt_pos.2 (Nat.cast_pos.2 (Fin.pos i))
lemma n_pos (i : Fin n) : (0 : ℝ) < n := Nat.cast_pos.2 (Fin.pos i)

/-- The actual gradients agree with the program histories at this step. -/
def GradAt (t : ℕ) : Prop :=
  (∀ i, netGradU c.act c.dact c.dl (Sx t).W (Sx t).U (Sx t).v x0 i 0 = gUh c T Ws i t / n) ∧
  (∀ i, netGradV c.act c.dl (Sx t).W (Sx t).U (Sx t).v x0 i = gVh c T Ws i t / n) ∧
  (∀ i j, netGradW c.act c.dact c.dl (Sx t).W (Sx t).U (Sx t).v x0 i j
    = pWh c T Ws i j t / (n * Real.sqrt n))

lemma gradients {t : ℕ} (ht : t < T) (hI : Inv c T Ws t) : GradAt (c := c) (T := T) (Ws := Ws) t := by
  have hgU : ∀ i, netGradU c.act c.dact c.dl (Sx t).W (Sx t).U (Sx t).v x0 i 0 = gUh c T Ws i t / n := by
    intro i
    simp only [netGradU, inv_dx1 ht hI i, inv_h1 hI i]
    simp
    ring
  have hgV : ∀ i, netGradV c.act c.dl (Sx t).W (Sx t).U (Sx t).v x0 i = gVh c T Ws i t / n := by
    intro i
    simp only [netGradV, inv_out ht.le hI, inv_h2 ht.le hI i, gVh, gV]
    rw [← aZ_out c T Ws i t]
    ring
  have hgW : ∀ i j, netGradW c.act c.dact c.dl (Sx t).W (Sx t).U (Sx t).v x0 i j
      = pWh c T Ws i j t / (n * Real.sqrt n) := by
    intro i j
    simp only [netGradW, inv_delta2 ht.le hI i, inv_h1 hI j, pWh, x1]
    field_simp
  exact ⟨hgU, hgV, hgW⟩

private lemma h1_history (i : Fin n) (t : ℕ) :
    h1 c (Aa i) (Zz i) t = (Sx 0).U i 0 - c.η * ∑ s : Fin t,
      adS c (fun r : Fin (s + 1) => gUh c T Ws i r) := by
  induction t with
  | zero => simp [h1_zero, run, init]
  | succ t ih =>
    rw [h1_succ, ih, Fin.sum_univ_castSucc]
    simp only [Fin.val_castSucc, Fin.val_last, uCarry_adam, uDir_adam]
    change _ - c.η * adS c (fun r : Fin (t + 1) => gUh c T Ws i r) = _
    ring

private theorem inv_of_grad {t : ℕ} (h : ∀ r < t, GradAt (c := c) (T := T) (Ws := Ws) r) : Inv c T Ws t := by
  have hW : ∀ i j, (Sx t).W i j = blk Ws 0 i j - c.η / Real.sqrt n * ∑ s : Fin t, qW c Aa Zz i j s := by
    intro i j
    exact entryWeight c (c.η / Real.sqrt n) (mul_pos (n_pos i) (sqrt_n_pos i))
      (fun r => (Sx r).W i j) (fun r => (Sx r).mW i j) (fun r => (Sx r).wW i j)
      (fun r => netGradW c.act c.dact c.dl (Sx r).W (Sx r).U (Sx r).v x0 i j) (fun r => pWh c T Ws i j r)
      rfl rfl (fun _ => rfl) (fun _ => rfl) (fun _ => rfl) (fun r hr => (h r hr).2.2 i j)
  refine ⟨fun i => ?_, fun i => ?_, act_of_entry c.η hW, actT_of_entry c.η hW⟩
  · rw [h1_history i t]
    exact entryWeight c c.η (n_pos i)
      (fun r => (Sx r).U i 0) (fun r => (Sx r).mU i 0) (fun r => (Sx r).wU i 0)
      (fun r => netGradU c.act c.dact c.dl (Sx r).W (Sx r).U (Sx r).v x0 i 0) (fun r => gUh c T Ws i r)
      rfl rfl (fun _ => rfl) (fun _ => rfl) (fun _ => rfl) (fun r hr => (h r hr).1 i)
  · unfold vv
    exact entryWeight c c.η (n_pos i)
      (fun r => (Sx r).v i) (fun r => (Sx r).mv i) (fun r => (Sx r).wv i)
      (fun r => netGradV c.act c.dl (Sx r).W (Sx r).U (Sx r).v x0 i) (fun r => gVh c T Ws i r)
      rfl rfl (fun _ => rfl) (fun _ => rfl) (fun _ => rfl) (fun r hr => (h r hr).2.1 i)

theorem inv_all : ∀ t ≤ T, Inv c T Ws t := by
  intro t
  induction t using Nat.strong_induction_on with
  | _ t ih =>
    intro ht
    exact inv_of_grad (fun r hr => gradients (hr.trans_le ht) (ih r hr (hr.le.trans ht)))

/-- **T executed Adam steps are the executed program.** After t ≤ T steps: the output on x0 is the event
    f_t = (1/n) Σ_l v_t,l act(h2_t,l), the first and second layers are h1_t and h2_t, the readout weights v_t,
    the backprop signal at h2 is δh2_t and (t < T) at act(h1) is δx1_t, every one read from the rows and events
    of the executed program. -/
theorem run_identity {t : ℕ} (ht : t ≤ T) :
    netOut c.act (Sx t).W (Sx t).U (Sx t).v x0
        = (∑ l, vv c (Aa l) (Zz l) t * c.act (h2 c (Aa l) (Zz l) t)) / n ∧
      (∀ i, netH1 (Sx t).U x0 i = h1 c (Aa i) (Zz i) t) ∧
      (∀ i, netH2 c.act (Sx t).W (Sx t).U x0 i = h2 c (Aa i) (Zz i) t) ∧
      (∀ i, (Sx t).v i = vv c (Aa i) (Zz i) t) ∧
      (∀ i, netDelta2 c.act c.dact c.dl (Sx t).W (Sx t).U (Sx t).v x0 i = dd c (Aa i) (Zz i) t) ∧
      (t < T → ∀ j, netDx1 c.act c.dact c.dl (Sx t).W (Sx t).U (Sx t).v x0 j = d1 c (Aa j) (Zz j) t) := by
  have hI := inv_all (c := c) (Ws := Ws) t ht
  exact ⟨inv_out ht hI, inv_h1 hI, inv_h2 ht hI, hI.2.1, inv_delta2 ht hI, fun h => inv_dx1 h hI⟩

end Run

end TensorEngine.Programs.AdamMlp
