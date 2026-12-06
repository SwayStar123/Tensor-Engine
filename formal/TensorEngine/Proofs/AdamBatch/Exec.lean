/- The executed batch Adam run IS the executed program (exact, every width, every weight value).

   Starting from the program's arrays as weights (`init`: U = [g_0, ..., g_(d−1)], W = W_0, v = g_d, moments 0), after
   t ≤ T executed Adam steps (`run`, batch-mean gradients `meanGradU/W/V`): the first layer is U_t = `hh t`, the readout
   weights are v_t, the hidden matrix acts as
     W_t x/√n = W_0 x/√n − η (1/n) Σ_j (Σ_(s<t) qW_ij(s)) x_j          (and its transpose),
   the Adam moments of every entry are the EMAs of its (scaled) batch-mean gradient history, and for every sample
   b < B the second layer is h2_(t,b), the output is the event f_(t,b) = (1/n) Σ_l v_t,l act(h2_(t,b),l), the
   backprop signals are δh2_(t,b) and δx1_(t,b), all read from the rows and events of the executed program
   `Xexec` (`run_identity`). The program's G-vars are the executed ops on these inputs (`aA_fI`, `aA_bI`). -/
import TensorEngine.Proofs.Programs.UpdateMap.Action
import Mathlib.Analysis.Real.Sqrt
import TensorEngine.Proofs.AdamBatch.Congr
import TensorEngine.Proofs.AdamBatch.History
import TensorEngine.Proofs.Programs.Adam.Exec

open Finset

set_option linter.deprecated false

noncomputable section

namespace TensorEngine.Programs.AdamBatch

open GenX
open TensorEngine.BatchLimit (meanGradU meanGradV meanGradW batchMean_range)

variable {d : ℕ}


variable (c : Cfg d)

/-! ### The executed program's columns -/

section Prog

variable [AdamMlp.Plan c.ad]

variable (T : ℕ) {n : ℕ} (Ws : Idx (K c.B d T + 1) n → ℝ)

local notation "Aa" => aA c T Ws
local notation "Zz" => aZ c T Ws

/-- The input of instruction k ≤ K, computed from the stage-k array, is phiRow read from the full rows and
    events. -/
lemma xin_Xexec {k : ℕ} (hk : k ≤ K c.B d T) (j : Fin n) :
    GenX.xin (Xexec c) (GenX.gvarsT (aMat c.B d T) (aTr d) (Xexec c) n k Ws) k j = phiRow c k (Aa j) (Zz j) := by
  refine GenX.xin_eventInput (aMat c.B d T) (aTr d) Ws (fun {_} => evExec c) (phiRow c) hk j ?_
  intro A A' hA
  exact phiRow_congr k _ _ _ _ (hA j) fun e he =>
    congrFun (execZ_congr _ _ e fun l b hb => hA l b (by omega)) j

lemma aA_col {k : ℕ} (hk : k < K c.B d T) (i : Fin n) :
    Aa i k = (if aTr d k then Ops.linearT (1 / Real.sqrt n) (blk Ws (aMat c.B d T k)) (fun j => phiRow c k (Aa j) (Zz j))
      else Ops.linear (1 / Real.sqrt n) (blk Ws (aMat c.B d T k)) (fun j => phiRow c k (Aa j) (Zz j))) i := by
  exact GenX.eventInput_col (aMat c.B d T) (aTr d) Ws (fun {_} => evExec c) (phiRow c) hk
    (xin_Xexec c T Ws hk.le) i

/-- The forward use at slot (t, b), t ≤ T: g^(fI t b) = W_0 x1_(t,b)/√n. -/
lemma aA_fI {t b : ℕ} (ht : t ≤ T) (hb : b < c.B) (i : Fin n) :
    Aa i (fI c.B d t b) = (∑ j, blk Ws 0 i j * x1 c (Aa j) (Zz j) t b) * (1 / Real.sqrt n) := by
  rw [aA_col c T Ws (fI_lt_K ht hb) i, aTr_fI, aMat_fI]
  simp only [Bool.false_eq_true, if_false, Ops.linear_apply, phiRow_fI c hb]

/-- The transposed use at slot (t, b), t ≤ T: g^(bI t b) = W_0ᵀ δh2_(t,b)/√n. -/
lemma aA_bI {t b : ℕ} (ht : t ≤ T) (hb : b < c.B) (j : Fin n) :
    Aa j (bI c.B d t b) = (∑ l, dd c (Aa l) (Zz l) t b * blk Ws 0 l j) * (1 / Real.sqrt n) := by
  rw [aA_col c T Ws (bI_lt_K ht hb) j, aTr_bI, aMat_bI]
  simp only [if_true, Ops.linearT_apply, phiRow_bI c hb]

/-- The events in terms of the rows and events. -/
lemma aZ_fwd (i : Fin n) {t b : ℕ} (hb : b < c.B) :
    Zz i (eF c.B t b) = (∑ j, (∑ s : Fin t, AdamMlp.mCarry c.ad (t - 1 - s) (qW c Aa Zz i j s)) * x1 c (Aa j) (Zz j) t b) / n := by
  show execZ c Aa (eF c.B t b) i = _
  rw [execZ_eq]
  unfold evExec eF
  rw [if_pos (by omega), show 3 * (t * c.B + b) / 3 = t * c.B + b by omega, tOf_slot hb, bOf_slot hb]

lemma aZ_out (i : Fin n) {t b : ℕ} (hb : b < c.B) :
    Zz i (eO c.B t b) = (∑ l, vv c (Aa l) (Zz l) t * c.act (h2 c (Aa l) (Zz l) t b)) / n := by
  show execZ c Aa (eO c.B t b) i = _
  rw [execZ_eq]
  unfold evExec eO
  rw [if_neg (by omega), if_pos (by omega), show (3 * (t * c.B + b) + 1) / 3 = t * c.B + b by omega, tOf_slot hb,
    bOf_slot hb]

lemma aZ_bwd (j : Fin n) {t b : ℕ} (hb : b < c.B) :
    Zz j (eB c.B t b) = (∑ l, (∑ s : Fin t, AdamMlp.mCarry c.ad (t - 1 - s) (qW c Aa Zz l j s)) * dd c (Aa l) (Zz l) t b) / n := by
  show execZ c Aa (eB c.B t b) j = _
  rw [execZ_eq]
  unfold evExec eB
  rw [if_neg (by omega), if_neg (by omega), show (3 * (t * c.B + b) + 2) / 3 = t * c.B + b by omega, tOf_slot hb,
    bOf_slot hb]

end Prog

/-! ### T executed Adam steps -/

section Run

variable (T : ℕ) {n : ℕ} (Ws : Idx (K c.B d T + 1) n → ℝ)

local notation "Aa" => aA c T Ws
local notation "Zz" => aZ c T Ws
local notation "Sx" => run c (init c T Ws)

/-- The scaled gradient history of U_ij, of v_i and of W_ij. -/
abbrev gUh (i : Fin n) (j : Fin d) (r : ℕ) : ℝ :=
  (∑ b ∈ range c.B, d1 c (Aa i) (Zz i) r b * c.dact (h1of c (hh c (Aa i) (Zz i) r) b) * c.xs b j) / c.B
abbrev gVh (i : Fin n) (r : ℕ) : ℝ := gV c (Aa i) (Zz i) r
abbrev pWh (i j : Fin n) (r : ℕ) : ℝ :=
  (∑ b ∈ range c.B, dd c (Aa i) (Zz i) r b * x1 c (Aa j) (Zz j) r b) / c.B

/-- The invariant after t executed steps. -/
def Inv (t : ℕ) : Prop :=
  (∀ i (j : Fin d), (Sx t).U i j = hh c (Aa i) (Zz i) t j) ∧
  (∀ i, (Sx t).v i = vv c (Aa i) (Zz i) t) ∧
  (∀ (x : Fin n → ℝ) i, (∑ j, (Sx t).W i j * x j) * (1 / Real.sqrt n)
      = (∑ j, blk Ws 0 i j * x j) * (1 / Real.sqrt n)
        - c.η * ((∑ j, (∑ s : Fin t, qW c Aa Zz i j s) * x j) / n)) ∧
  (∀ (y : Fin n → ℝ) j, (∑ l, y l * (Sx t).W l j) * (1 / Real.sqrt n)
      = (∑ l, y l * blk Ws 0 l j) * (1 / Real.sqrt n)
        - c.η * ((∑ l, (∑ s : Fin t, qW c Aa Zz l j s) * y l) / n))

variable {c T Ws}

lemma inv_h1 {t : ℕ} (hI : Inv c T Ws t) (b : ℕ) (i : Fin n) :
    BatchLimit.netH1 (Sx t).U (c.xs b) i = h1 c (Aa i) (Zz i) t b := by
  rw [BatchLimit.netH1_apply]
  unfold h1 h1of
  exact sum_congr rfl fun j _ => by rw [hI.1 i j, mul_comm]

lemma inv_h2 {t b : ℕ} (ht : t ≤ T) (hb : b < c.B) (hI : Inv c T Ws t) (i : Fin n) :
    BatchLimit.netH2 c.act (Sx t).W (Sx t).U (c.xs b) i = h2 c (Aa i) (Zz i) t b := by
  rw [BatchLimit.netH2_apply]
  simp_rw [inv_h1 hI b]
  rw [hI.2.2.1 _ i, h2, aZ_fwd c T Ws i hb, aA_fI c T Ws ht hb i]
  rfl

lemma inv_out {t b : ℕ} (ht : t ≤ T) (hb : b < c.B) (hI : Inv c T Ws t) :
    BatchLimit.netOut c.act (Sx t).W (Sx t).U (Sx t).v (c.xs b)
      = (∑ l, vv c (Aa l) (Zz l) t * c.act (h2 c (Aa l) (Zz l) t b)) / n := by
  rw [BatchLimit.netOut_apply, mul_one_div]
  congr 1
  refine Finset.sum_congr rfl fun i _ => ?_
  rw [hI.2.1 i, inv_h2 ht hb hI i]

lemma inv_delta2 {t b : ℕ} (ht : t ≤ T) (hb : b < c.B) (hI : Inv c T Ws t) (i : Fin n) :
    BatchLimit.netDelta2 c.act c.dact (c.dl b) (Sx t).W (Sx t).U (Sx t).v (c.xs b) i = dd c (Aa i) (Zz i) t b := by
  unfold BatchLimit.netDelta2 dd
  rw [inv_out ht hb hI, hI.2.1 i, inv_h2 ht hb hI i, ← aZ_out c T Ws i hb]

lemma inv_dx1 {t b : ℕ} (ht : t ≤ T) (hb : b < c.B) (hI : Inv c T Ws t) (j : Fin n) :
    BatchLimit.netDx1 c.act c.dact (c.dl b) (Sx t).W (Sx t).U (Sx t).v (c.xs b) j = d1 c (Aa j) (Zz j) t b := by
  rw [BatchLimit.netDx1_apply]
  simp_rw [inv_delta2 ht hb hI]
  rw [hI.2.2.2 _ j, ← aA_bI c T Ws ht hb j, d1, aZ_bwd c T Ws j hb]
  simp only [AdamMlp.mCarry_adam]

lemma sqrt_n_pos (i : Fin n) : 0 < Real.sqrt n := Real.sqrt_pos.2 (Nat.cast_pos.2 (Fin.pos i))
lemma n_pos (i : Fin n) : (0 : ℝ) < n := Nat.cast_pos.2 (Fin.pos i)

lemma sum_range_div_mul {α : Type*} (S : Finset α) (f : α → ℝ) (a B : ℝ) :
    (∑ x ∈ S, a * f x) / B = a * ((∑ x ∈ S, f x) / B) := by
  rw [← Finset.mul_sum]; ring

/-- The actual gradients agree with the program histories at this step. -/
def GradAt (t : ℕ) : Prop :=
  (∀ i (j : Fin d), meanGradU c.act c.dact c.B c.xs c.dl (Sx t).W (Sx t).U (Sx t).v i j
    = gUh c T Ws i j t / n) ∧
  (∀ i, meanGradV c.act c.B c.xs c.dl (Sx t).W (Sx t).U (Sx t).v i = gVh c T Ws i t / n) ∧
  (∀ i j, meanGradW c.act c.dact c.B c.xs c.dl (Sx t).W (Sx t).U (Sx t).v i j
    = pWh c T Ws i j t / (n * Real.sqrt n))

lemma gradients {t : ℕ} (ht : t < T) (hI : Inv c T Ws t) : GradAt (c := c) (T := T) (Ws := Ws) t := by
  have hgU : ∀ i (j : Fin d), meanGradU c.act c.dact c.B c.xs c.dl (Sx t).W (Sx t).U (Sx t).v i j
      = gUh c T Ws i j t / n := by
    intro i j
    simp only [meanGradU, BatchLimit.netGradU, batchMean_range]
    have hn : (n : ℝ) ≠ 0 := Nat.cast_ne_zero.2 (Fin.pos i).ne'
    have hs : ∀ b ∈ range c.B, 1 / (n : ℝ) * BatchLimit.netDx1 c.act c.dact (c.dl b) (Sx t).W (Sx t).U (Sx t).v (c.xs b) i
        * c.dact (BatchLimit.netH1 (Sx t).U (c.xs b) i) * c.xs b j
        = 1 / (n : ℝ) * (d1 c (Aa i) (Zz i) t b * c.dact (h1of c (hh c (Aa i) (Zz i) t) b) * c.xs b j) := by
      intro b hb
      have hbB := mem_range.1 hb
      rw [inv_dx1 ht.le hbB hI i, inv_h1 hI b i]
      unfold h1
      ring
    rw [Finset.sum_congr rfl hs, sum_range_div_mul]
    field_simp
  have hgV : ∀ i, meanGradV c.act c.B c.xs c.dl (Sx t).W (Sx t).U (Sx t).v i = gVh c T Ws i t / n := by
    intro i
    simp only [meanGradV, BatchLimit.netGradV, batchMean_range]
    have hn : (n : ℝ) ≠ 0 := Nat.cast_ne_zero.2 (Fin.pos i).ne'
    have hs : ∀ b ∈ range c.B, c.dl b (BatchLimit.netOut c.act (Sx t).W (Sx t).U (Sx t).v (c.xs b)) * (1 / (n : ℝ))
        * c.act (BatchLimit.netH2 c.act (Sx t).W (Sx t).U (c.xs b) i)
        = 1 / (n : ℝ) * (c.dl b (Zz i (eO c.B t b)) * c.act (h2 c (Aa i) (Zz i) t b)) := by
      intro b hb
      have hbB := mem_range.1 hb
      rw [inv_out ht.le hbB hI, inv_h2 ht.le hbB hI i, aZ_out c T Ws i hbB]
      ring
    rw [Finset.sum_congr rfl hs, sum_range_div_mul]
    unfold gVh gV
    field_simp
  have hgW : ∀ i j, meanGradW c.act c.dact c.B c.xs c.dl (Sx t).W (Sx t).U (Sx t).v i j
      = pWh c T Ws i j t / (n * Real.sqrt n) := by
    intro i j
    simp only [meanGradW, BatchLimit.netGradW, batchMean_range]
    have hn : (n : ℝ) ≠ 0 := Nat.cast_ne_zero.2 (Fin.pos i).ne'
    have hsn : Real.sqrt n ≠ 0 := (sqrt_n_pos i).ne'
    have hs : ∀ b ∈ range c.B, 1 / (n : ℝ) * BatchLimit.netDelta2 c.act c.dact (c.dl b) (Sx t).W (Sx t).U (Sx t).v (c.xs b) i
        * c.act (BatchLimit.netH1 (Sx t).U (c.xs b) j) * (1 / Real.sqrt n)
        = 1 / ((n : ℝ) * Real.sqrt n) * (dd c (Aa i) (Zz i) t b * x1 c (Aa j) (Zz j) t b) := by
      intro b hb
      have hbB := mem_range.1 hb
      rw [inv_delta2 ht.le hbB hI i, inv_h1 hI b j]
      unfold x1
      field_simp
    rw [Finset.sum_congr rfl hs, sum_range_div_mul]
    unfold pWh
    field_simp
  exact ⟨hgU, hgV, hgW⟩

private lemma hh_history (i : Fin n) (j : Fin d) (t : ℕ) :
    hh c (Aa i) (Zz i) t j = (Sx 0).U i j - c.η * ∑ s : Fin t,
      AdamMlp.adS c.ad (fun r : Fin (s + 1) => gUh c T Ws i j r) := by
  induction t with
  | zero => simp [hh_zero, run, init]
  | succ t ih =>
    rw [hh_succ, ih, Fin.sum_univ_castSucc]
    simp only [Fin.val_castSucc, Fin.val_last, AdamMlp.uCarry_adam, AdamMlp.uDir_adam]
    change _ - c.η * AdamMlp.adS c.ad (fun r : Fin (t + 1) => gUh c T Ws i j r) = _
    ring

private theorem inv_of_grad {t : ℕ} (h : ∀ r < t, GradAt (c := c) (T := T) (Ws := Ws) r) : Inv c T Ws t := by
  have hW : ∀ i j, (Sx t).W i j = blk Ws 0 i j - c.η / Real.sqrt n * ∑ s : Fin t, qW c Aa Zz i j s := by
    intro i j
    exact AdamMlp.entryWeight c.ad (c.η / Real.sqrt n) (mul_pos (n_pos i) (sqrt_n_pos i))
      (fun r => (Sx r).W i j) (fun r => (Sx r).mW i j) (fun r => (Sx r).wW i j)
      (fun r => meanGradW c.act c.dact c.B c.xs c.dl (Sx r).W (Sx r).U (Sx r).v i j) (fun r => pWh c T Ws i j r)
      rfl rfl (fun _ => rfl) (fun _ => rfl) (fun _ => rfl) (fun r hr => (h r hr).2.2 i j)
  refine ⟨fun i j => ?_, fun i => ?_, act_of_entry c.η hW, actT_of_entry c.η hW⟩
  · rw [hh_history i j t]
    exact AdamMlp.entryWeight c.ad c.η (n_pos i)
      (fun r => (Sx r).U i j) (fun r => (Sx r).mU i j) (fun r => (Sx r).wU i j)
      (fun r => meanGradU c.act c.dact c.B c.xs c.dl (Sx r).W (Sx r).U (Sx r).v i j) (fun r => gUh c T Ws i j r)
      rfl rfl (fun _ => rfl) (fun _ => rfl) (fun _ => rfl) (fun r hr => (h r hr).1 i j)
  · unfold vv
    exact AdamMlp.entryWeight c.ad c.η (n_pos i)
      (fun r => (Sx r).v i) (fun r => (Sx r).mv i) (fun r => (Sx r).wv i)
      (fun r => meanGradV c.act c.B c.xs c.dl (Sx r).W (Sx r).U (Sx r).v i) (fun r => gVh c T Ws i r)
      rfl rfl (fun _ => rfl) (fun _ => rfl) (fun _ => rfl) (fun r hr => (h r hr).2.1 i)

theorem inv_all : ∀ t ≤ T, Inv c T Ws t := by
  intro t
  induction t using Nat.strong_induction_on with
  | _ t ih =>
    intro ht
    exact inv_of_grad (fun r hr => gradients (hr.trans_le ht) (ih r hr (hr.le.trans ht)))

/-- **T executed batch Adam steps are the executed program.** After t ≤ T steps, for every sample b < B: the
    output on x_b is the event f_(t,b) = (1/n) Σ_l v_t,l act(h2_(t,b),l), the first and second layers are h1_(t,b)
    and h2_(t,b), the backprop signals at h2 and at act(h1) are δh2_(t,b) and δx1_(t,b); the first-layer weights
    are `hh t` and the readout weights v_t; every one read from the rows and events of the executed program. -/
theorem run_identity {t : ℕ} (ht : t ≤ T) :
    (∀ i (j : Fin d), (Sx t).U i j = hh c (Aa i) (Zz i) t j) ∧ (∀ i, (Sx t).v i = vv c (Aa i) (Zz i) t) ∧
    ∀ b < c.B,
      BatchLimit.netOut c.act (Sx t).W (Sx t).U (Sx t).v (c.xs b)
        = (∑ l, vv c (Aa l) (Zz l) t * c.act (h2 c (Aa l) (Zz l) t b)) / n ∧
      (∀ i, BatchLimit.netH1 (Sx t).U (c.xs b) i = h1 c (Aa i) (Zz i) t b) ∧
      (∀ i, BatchLimit.netH2 c.act (Sx t).W (Sx t).U (c.xs b) i = h2 c (Aa i) (Zz i) t b) ∧
      (∀ i, BatchLimit.netDelta2 c.act c.dact (c.dl b) (Sx t).W (Sx t).U (Sx t).v (c.xs b) i = dd c (Aa i) (Zz i) t b) ∧
      (∀ j, BatchLimit.netDx1 c.act c.dact (c.dl b) (Sx t).W (Sx t).U (Sx t).v (c.xs b) j = d1 c (Aa j) (Zz j) t b) := by
  have hI := inv_all (c := c) (Ws := Ws) t ht
  exact ⟨hI.1, hI.2.1, fun b hb => ⟨inv_out ht hb hI, inv_h1 hI b, inv_h2 ht hb hI, inv_delta2 ht hb hI,
    inv_dx1 ht hb hI⟩⟩

end Run

end TensorEngine.Programs.AdamBatch
