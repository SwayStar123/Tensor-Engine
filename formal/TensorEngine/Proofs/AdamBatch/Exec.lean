/- The executed batch Adam run IS the executed program (exact, every width, every weight value).

   Starting from the program's arrays as weights (`init`: U = [g_0, ..., g_(d−1)], W = W_0, v = g_d, moments 0), after
   t ≤ T executed Adam steps (`run`, batch-mean gradients `gradU/W/V`): the first layer is U_t = `hh t`, the readout
   weights are v_t, the hidden matrix acts as
     W_t x/√n = W_0 x/√n − η (1/n) Σ_j (Σ_(s<t) qW_ij(s)) x_j          (and its transpose),
   the Adam moments of every entry are the EMAs of its (scaled) batch-mean gradient history, and for every sample
   b < B the second layer is h2_(t,b), the output is the event f_(t,b) = (1/n) Σ_l v_t,l act(h2_(t,b),l), the
   backprop signals are δh2_(t,b) and δx1_(t,b), all read from the rows and events of the executed program
   `Xexec` (`run_identity`). The program's G-vars are the executed ops on these inputs (`aA_fI`, `aA_bI`). -/
import Mathlib.Analysis.Real.Sqrt
import Mathlib.Algebra.BigOperators.Ring.Finset
import TensorEngine.Proofs.AdamBatch.Congr
import TensorEngine.Proofs.Programs.Adam.Exec

open Finset

set_option linter.deprecated false

noncomputable section

namespace TensorEngine.Programs.AdamBatch

open GenX

variable {d : ℕ}

/-! ### Network coordinates -/

section Coord

variable {n : ℕ} {act dact : ℝ → ℝ}

lemma bH1_apply (U : Fin n → Fin d → ℝ) (x : Fin d → ℝ) (i : Fin n) : bH1 U x i = ∑ j, U i j * x j := by
  simp [bH1]

lemma bH2_apply (W : Fin n → Fin n → ℝ) (U : Fin n → Fin d → ℝ) (x : Fin d → ℝ) (i : Fin n) :
    bH2 act W U x i = (∑ j, W i j * act (bH1 U x j)) * (1 / Real.sqrt n) := by
  simp [bH2]

lemma bOut_apply (W : Fin n → Fin n → ℝ) (U : Fin n → Fin d → ℝ) (v : Fin n → ℝ) (x : Fin d → ℝ) :
    bOut act W U v x = (∑ i, v i * act (bH2 act W U x i)) * (1 / (n : ℝ)) := by
  simp [bOut]

lemma bDx1_apply (dlb : ℝ → ℝ) (W : Fin n → Fin n → ℝ) (U : Fin n → Fin d → ℝ) (v : Fin n → ℝ) (x : Fin d → ℝ)
    (i : Fin n) :
    bDx1 act dact dlb W U v x i = (∑ l, bDelta2 act dact dlb W U v x l * W l i) * (1 / Real.sqrt n) := by
  simp [bDx1]

end Coord

variable (c : Cfg d)

/-! ### The executed program's columns -/

section Prog

variable (T : ℕ) {n : ℕ} (Ws : Idx (K c.B d T + 1) n → ℝ)

local notation "Aa" => aA c T Ws
local notation "Zz" => aZ c T Ws

/-- The input of instruction k ≤ K, computed from the stage-k array, is phiRow read from the full rows and
    events. -/
lemma xin_Xexec {k : ℕ} (hk : k ≤ K c.B d T) (j : Fin n) :
    GenX.xin (Xexec c) (GenX.gvarsT (aMat c.B d T) (aTr d) (Xexec c) n k Ws) k j = phiRow c k (Aa j) (Zz j) := by
  have hres := gvarsT_restrict (aMat c.B d T) (aTr d) (Xexec c) Ws hk
  have hrow : ∀ i b, b < k → eg (GenX.gvarsT (aMat c.B d T) (aTr d) (Xexec c) n k Ws i) b = Aa i b := by
    intro i b hb
    rw [← hres]
    simp only [eg, dif_pos hb, dif_pos (lt_of_lt_of_le hb hk)]
    rfl
  unfold GenX.xin
  rw [dif_pos le_rfl]
  show phiRow c k (eg _) (fun e => execZ c (fun i => eg _) e j) = _
  refine phiRow_congr k _ _ _ _ (fun b hb => ?_) (fun e he => ?_)
  · exact hrow j b hb
  · show execZ c (fun i => eg (GenX.gvarsT (aMat c.B d T) (aTr d) (Xexec c) n k Ws i)) e j = execZ c Aa e j
    rw [execZ_congr _ _ e fun i b hb => hrow i b (by omega)]

lemma aA_col {k : ℕ} (hk : k < K c.B d T) (i : Fin n) :
    Aa i k = (if aTr d k then Ops.linearT (1 / Real.sqrt n) (blk Ws (aMat c.B d T k)) (fun j => phiRow c k (Aa j) (Zz j))
      else Ops.linear (1 / Real.sqrt n) (blk Ws (aMat c.B d T k)) (fun j => phiRow c k (Aa j) (Zz j))) i := by
  show eg (GenX.gvarsT (aMat c.B d T) (aTr d) (Xexec c) n (K c.B d T) Ws i) k = _
  simp only [eg, dif_pos hk]
  rw [gvarsT_col (aMat c.B d T) (aTr d) (Xexec c) Ws hk i]
  have hx : GenX.xin (Xexec c) (GenX.gvarsT (aMat c.B d T) (aTr d) (Xexec c) n k Ws) k
      = fun j => phiRow c k (Aa j) (Zz j) := funext (xin_Xexec c T Ws hk.le)
  rw [hx]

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
    Zz i (eF c.B t b) = (∑ j, (∑ s : Fin t, qW c Aa Zz i j s) * x1 c (Aa j) (Zz j) t b) / n := by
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
    Zz j (eB c.B t b) = (∑ l, (∑ s : Fin t, qW c Aa Zz l j s) * dd c (Aa l) (Zz l) t b) / n := by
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
        - c.η * ((∑ l, (∑ s : Fin t, qW c Aa Zz l j s) * y l) / n)) ∧
  (∀ i (j : Fin d), (Sx t).mU i j = AdamMlp.ema c.β₁ (fun r : Fin t => gUh c T Ws i j r) / n ∧
    (Sx t).wU i j = AdamMlp.ema c.β₂ (fun r : Fin t => gUh c T Ws i j r * gUh c T Ws i j r) / n ^ 2) ∧
  (∀ i j, (Sx t).mW i j = AdamMlp.ema c.β₁ (fun r : Fin t => pWh c T Ws i j r) / (n * Real.sqrt n) ∧
    (Sx t).wW i j = AdamMlp.ema c.β₂ (fun r : Fin t => pWh c T Ws i j r * pWh c T Ws i j r) / (n * Real.sqrt n) ^ 2) ∧
  (∀ i, (Sx t).mv i = AdamMlp.ema c.β₁ (fun r : Fin t => gVh c T Ws i r) / n ∧
    (Sx t).wv i = AdamMlp.ema c.β₂ (fun r : Fin t => gVh c T Ws i r * gVh c T Ws i r) / n ^ 2)

lemma inv_zero : Inv c T Ws 0 := by
  refine ⟨fun i j => ?_, fun i => ?_, fun x i => ?_, fun y j => ?_, fun i j => ?_, fun i j => ?_, fun i => ?_⟩
  · simp [run, init, hh_zero]
  · simp [run, init, vv]
  · simp [run, init]
  · simp [run, init]
  · simp [run, init, AdamMlp.ema]
  · simp [run, init, AdamMlp.ema]
  · simp [run, init, AdamMlp.ema]

variable {c T Ws}

lemma inv_h1 {t : ℕ} (hI : Inv c T Ws t) (b : ℕ) (i : Fin n) :
    bH1 (Sx t).U (c.xs b) i = h1 c (Aa i) (Zz i) t b := by
  rw [bH1_apply]
  unfold h1 h1of
  exact sum_congr rfl fun j _ => by rw [hI.1 i j, mul_comm]

lemma inv_h2 {t b : ℕ} (ht : t ≤ T) (hb : b < c.B) (hI : Inv c T Ws t) (i : Fin n) :
    bH2 c.act (Sx t).W (Sx t).U (c.xs b) i = h2 c (Aa i) (Zz i) t b := by
  rw [bH2_apply]
  simp_rw [inv_h1 hI b]
  rw [hI.2.2.1 _ i, h2, aZ_fwd c T Ws i hb, aA_fI c T Ws ht hb i]
  rfl

lemma inv_out {t b : ℕ} (ht : t ≤ T) (hb : b < c.B) (hI : Inv c T Ws t) :
    bOut c.act (Sx t).W (Sx t).U (Sx t).v (c.xs b)
      = (∑ l, vv c (Aa l) (Zz l) t * c.act (h2 c (Aa l) (Zz l) t b)) / n := by
  rw [bOut_apply, mul_one_div]
  congr 1
  refine Finset.sum_congr rfl fun i _ => ?_
  rw [hI.2.1 i, inv_h2 ht hb hI i]

lemma inv_delta2 {t b : ℕ} (ht : t ≤ T) (hb : b < c.B) (hI : Inv c T Ws t) (i : Fin n) :
    bDelta2 c.act c.dact (c.dl b) (Sx t).W (Sx t).U (Sx t).v (c.xs b) i = dd c (Aa i) (Zz i) t b := by
  unfold bDelta2 dd
  rw [inv_out ht hb hI, hI.2.1 i, inv_h2 ht hb hI i, ← aZ_out c T Ws i hb]

lemma inv_dx1 {t b : ℕ} (ht : t ≤ T) (hb : b < c.B) (hI : Inv c T Ws t) (j : Fin n) :
    bDx1 c.act c.dact (c.dl b) (Sx t).W (Sx t).U (Sx t).v (c.xs b) j = d1 c (Aa j) (Zz j) t b := by
  rw [bDx1_apply]
  simp_rw [inv_delta2 ht hb hI]
  rw [hI.2.2.2.1 _ j, ← aA_bI c T Ws ht hb j, d1, aZ_bwd c T Ws j hb]

lemma sqrt_n_pos (i : Fin n) : 0 < Real.sqrt n := Real.sqrt_pos.2 (Nat.cast_pos.2 (Fin.pos i))
lemma n_pos (i : Fin n) : (0 : ℝ) < n := Nat.cast_pos.2 (Fin.pos i)

lemma sum_range_div_mul {α : Type*} (S : Finset α) (f : α → ℝ) (a B : ℝ) :
    (∑ x ∈ S, a * f x) / B = a * ((∑ x ∈ S, f x) / B) := by
  rw [← Finset.mul_sum]; ring

/-- One executed step preserves the invariant. -/
theorem inv_succ {t : ℕ} (ht : t < T) (hI : Inv c T Ws t) : Inv c T Ws (t + 1) := by
  obtain ⟨hU, hv, hF, hB, hmU, hmW, hmv⟩ := hI
  have hI : Inv c T Ws t := ⟨hU, hv, hF, hB, hmU, hmW, hmv⟩
  have hBc : (c.B : ℝ) ≠ 0 := Nat.cast_ne_zero.2 c.Bpos.ne'
  have hgU : ∀ i (j : Fin d), gradU c.act c.dact c.B c.xs c.dl (Sx t).W (Sx t).U (Sx t).v i j
      = gUh c T Ws i j t / n := by
    intro i j
    simp only [gradU]
    have hn : (n : ℝ) ≠ 0 := Nat.cast_ne_zero.2 (Fin.pos i).ne'
    have hs : ∀ b ∈ range c.B, 1 / (n : ℝ) * bDx1 c.act c.dact (c.dl b) (Sx t).W (Sx t).U (Sx t).v (c.xs b) i
        * c.dact (bH1 (Sx t).U (c.xs b) i) * c.xs b j
        = 1 / (n : ℝ) * (d1 c (Aa i) (Zz i) t b * c.dact (h1of c (hh c (Aa i) (Zz i) t) b) * c.xs b j) := by
      intro b hb
      have hbB := mem_range.1 hb
      rw [inv_dx1 ht.le hbB hI i, inv_h1 hI b i]
      unfold h1
      ring
    rw [Finset.sum_congr rfl hs, sum_range_div_mul]
    field_simp
  have hgV : ∀ i, gradV c.act c.B c.xs c.dl (Sx t).W (Sx t).U (Sx t).v i = gVh c T Ws i t / n := by
    intro i
    simp only [gradV]
    have hn : (n : ℝ) ≠ 0 := Nat.cast_ne_zero.2 (Fin.pos i).ne'
    have hs : ∀ b ∈ range c.B, c.dl b (bOut c.act (Sx t).W (Sx t).U (Sx t).v (c.xs b)) * (1 / (n : ℝ))
        * c.act (bH2 c.act (Sx t).W (Sx t).U (c.xs b) i)
        = 1 / (n : ℝ) * (c.dl b (Zz i (eO c.B t b)) * c.act (h2 c (Aa i) (Zz i) t b)) := by
      intro b hb
      have hbB := mem_range.1 hb
      rw [inv_out ht.le hbB hI, inv_h2 ht.le hbB hI i, aZ_out c T Ws i hbB]
      ring
    rw [Finset.sum_congr rfl hs, sum_range_div_mul]
    unfold gVh gV
    field_simp
  have hgW : ∀ i j, gradW c.act c.dact c.B c.xs c.dl (Sx t).W (Sx t).U (Sx t).v i j
      = pWh c T Ws i j t / (n * Real.sqrt n) := by
    intro i j
    simp only [gradW]
    have hn : (n : ℝ) ≠ 0 := Nat.cast_ne_zero.2 (Fin.pos i).ne'
    have hsn : Real.sqrt n ≠ 0 := (sqrt_n_pos i).ne'
    have hs : ∀ b ∈ range c.B, 1 / (n : ℝ) * bDelta2 c.act c.dact (c.dl b) (Sx t).W (Sx t).U (Sx t).v (c.xs b) i
        * c.act (bH1 (Sx t).U (c.xs b) j) * (1 / Real.sqrt n)
        = 1 / ((n : ℝ) * Real.sqrt n) * (dd c (Aa i) (Zz i) t b * x1 c (Aa j) (Zz j) t b) := by
      intro b hb
      have hbB := mem_range.1 hb
      rw [inv_delta2 ht.le hbB hI i, inv_h1 hI b j]
      unfold x1
      field_simp
    rw [Finset.sum_congr rfl hs, sum_range_div_mul]
    unfold pWh
    field_simp
  have hSU : ∀ i (j : Fin d), (Sx (t + 1)).U i j = (Sx t).U i j - c.η * Training.adamUpd c.β₁ c.β₂ (c.ε / n) (t + 1)
      (c.β₁ * (Sx t).mU i j + (1 - c.β₁) * gradU c.act c.dact c.B c.xs c.dl (Sx t).W (Sx t).U (Sx t).v i j)
      (c.β₂ * (Sx t).wU i j + (1 - c.β₂) * (gradU c.act c.dact c.B c.xs c.dl (Sx t).W (Sx t).U (Sx t).v i j
        * gradU c.act c.dact c.B c.xs c.dl (Sx t).W (Sx t).U (Sx t).v i j)) := fun i j => rfl
  have hSv : ∀ i, (Sx (t + 1)).v i = (Sx t).v i - c.η * Training.adamUpd c.β₁ c.β₂ (c.ε / n) (t + 1)
      (c.β₁ * (Sx t).mv i + (1 - c.β₁) * gradV c.act c.B c.xs c.dl (Sx t).W (Sx t).U (Sx t).v i)
      (c.β₂ * (Sx t).wv i + (1 - c.β₂) * (gradV c.act c.B c.xs c.dl (Sx t).W (Sx t).U (Sx t).v i
        * gradV c.act c.B c.xs c.dl (Sx t).W (Sx t).U (Sx t).v i)) := fun i => rfl
  have hSW : ∀ i j, (Sx (t + 1)).W i j = (Sx t).W i j - c.η / Real.sqrt n
      * Training.adamUpd c.β₁ c.β₂ (c.ε / (n * Real.sqrt n)) (t + 1)
      (c.β₁ * (Sx t).mW i j + (1 - c.β₁) * gradW c.act c.dact c.B c.xs c.dl (Sx t).W (Sx t).U (Sx t).v i j)
      (c.β₂ * (Sx t).wW i j + (1 - c.β₂) * (gradW c.act c.dact c.B c.xs c.dl (Sx t).W (Sx t).U (Sx t).v i j
        * gradW c.act c.dact c.B c.xs c.dl (Sx t).W (Sx t).U (Sx t).v i j)) := fun i j => rfl
  -- the new moments
  have mU1 : ∀ i (j : Fin d), c.β₁ * (Sx t).mU i j
      + (1 - c.β₁) * gradU c.act c.dact c.B c.xs c.dl (Sx t).W (Sx t).U (Sx t).v i j
      = AdamMlp.ema c.β₁ (fun r : Fin (t + 1) => gUh c T Ws i j r) / n := by
    intro i j; rw [AdamMlp.ema_succ, (hmU i j).1, hgU i j]; simp only [Fin.coe_castSucc, Fin.val_last]; ring
  have wU1 : ∀ i (j : Fin d), c.β₂ * (Sx t).wU i j
      + (1 - c.β₂) * (gradU c.act c.dact c.B c.xs c.dl (Sx t).W (Sx t).U (Sx t).v i j
        * gradU c.act c.dact c.B c.xs c.dl (Sx t).W (Sx t).U (Sx t).v i j)
      = AdamMlp.ema c.β₂ (fun r : Fin (t + 1) => gUh c T Ws i j r * gUh c T Ws i j r) / n ^ 2 := by
    intro i j; rw [AdamMlp.ema_succ, (hmU i j).2, hgU i j]; simp only [Fin.coe_castSucc, Fin.val_last]; ring
  have mv1 : ∀ i, c.β₁ * (Sx t).mv i + (1 - c.β₁) * gradV c.act c.B c.xs c.dl (Sx t).W (Sx t).U (Sx t).v i
      = AdamMlp.ema c.β₁ (fun r : Fin (t + 1) => gVh c T Ws i r) / n := by
    intro i; rw [AdamMlp.ema_succ, (hmv i).1, hgV i]; simp only [Fin.coe_castSucc, Fin.val_last]; ring
  have wv1 : ∀ i, c.β₂ * (Sx t).wv i + (1 - c.β₂) * (gradV c.act c.B c.xs c.dl (Sx t).W (Sx t).U (Sx t).v i
      * gradV c.act c.B c.xs c.dl (Sx t).W (Sx t).U (Sx t).v i)
      = AdamMlp.ema c.β₂ (fun r : Fin (t + 1) => gVh c T Ws i r * gVh c T Ws i r) / n ^ 2 := by
    intro i; rw [AdamMlp.ema_succ, (hmv i).2, hgV i]; simp only [Fin.coe_castSucc, Fin.val_last]; ring
  have mW1 : ∀ i j, c.β₁ * (Sx t).mW i j
      + (1 - c.β₁) * gradW c.act c.dact c.B c.xs c.dl (Sx t).W (Sx t).U (Sx t).v i j
      = AdamMlp.ema c.β₁ (fun r : Fin (t + 1) => pWh c T Ws i j r) / (n * Real.sqrt n) := by
    intro i j; rw [AdamMlp.ema_succ, (hmW i j).1, hgW i j]; simp only [Fin.coe_castSucc, Fin.val_last]; ring
  have wW1 : ∀ i j, c.β₂ * (Sx t).wW i j
      + (1 - c.β₂) * (gradW c.act c.dact c.B c.xs c.dl (Sx t).W (Sx t).U (Sx t).v i j
        * gradW c.act c.dact c.B c.xs c.dl (Sx t).W (Sx t).U (Sx t).v i j)
      = AdamMlp.ema c.β₂ (fun r : Fin (t + 1) => pWh c T Ws i j r * pWh c T Ws i j r) / (n * Real.sqrt n) ^ 2 := by
    intro i j; rw [AdamMlp.ema_succ, (hmW i j).2, hgW i j]; simp only [Fin.coe_castSucc, Fin.val_last]; ring
  -- the W update entry is qW
  have hWq : ∀ i j, (Sx (t + 1)).W i j = (Sx t).W i j - c.η / Real.sqrt n * qW c Aa Zz i j t := by
    intro i j
    have hp : 0 < (n : ℝ) * Real.sqrt n := mul_pos (n_pos i) (sqrt_n_pos i)
    rw [hSW, mW1, wW1, AdamMlp.adamUpd_scale' _ _ _ _ hp]
    rfl
  refine ⟨fun i j => ?_, fun i => ?_, fun x i => ?_, fun y j => ?_, fun i j => ⟨?_, ?_⟩, fun i j => ⟨?_, ?_⟩,
    fun i => ⟨?_, ?_⟩⟩
  · rw [hSU, mU1, wU1, AdamMlp.adamUpd_scale' _ _ _ _ (n_pos i), hU i j, hh_succ]
    rfl
  · rw [hSv, mv1, wv1, AdamMlp.adamUpd_scale' _ _ _ _ (n_pos i), hv i]
    unfold vv
    rw [Fin.sum_univ_castSucc]
    simp only [Fin.coe_castSucc, Fin.val_last]
    have hq : adS c (fun r : Fin (t + 1) => gV c (Aa i) (Zz i) r) = Training.adamUpd c.β₁ c.β₂ c.ε (t + 1)
        (AdamMlp.ema c.β₁ fun r : Fin (t + 1) => gVh c T Ws i r)
        (AdamMlp.ema c.β₂ fun r : Fin (t + 1) => gVh c T Ws i r * gVh c T Ws i r) := rfl
    rw [hq]
    ring
  · have hsplit : (∑ j, (Sx (t + 1)).W i j * x j)
        = (∑ j, (Sx t).W i j * x j) - c.η / Real.sqrt n * ∑ j, qW c Aa Zz i j t * x j := by
      simp_rw [hWq, Finset.mul_sum, ← Finset.sum_sub_distrib]
      exact Finset.sum_congr rfl fun j _ => by ring
    rw [hsplit, sub_mul, hF x i]
    simp only [Fin.sum_univ_castSucc, Fin.coe_castSucc, Fin.val_last, add_mul, Finset.sum_add_distrib]
    linear_combination (-(c.η * ∑ j, qW c Aa Zz i j t * x j)) * inv_sqrt_mul_inv_sqrt n
  · have hsplit : (∑ l, y l * (Sx (t + 1)).W l j)
        = (∑ l, y l * (Sx t).W l j) - c.η / Real.sqrt n * ∑ l, qW c Aa Zz l j t * y l := by
      simp_rw [hWq, Finset.mul_sum, ← Finset.sum_sub_distrib]
      exact Finset.sum_congr rfl fun l _ => by ring
    rw [hsplit, sub_mul, hB y j]
    simp only [Fin.sum_univ_castSucc, Fin.coe_castSucc, Fin.val_last, add_mul, Finset.sum_add_distrib]
    linear_combination (-(c.η * ∑ l, qW c Aa Zz l j t * y l)) * inv_sqrt_mul_inv_sqrt n
  · exact mU1 i j
  · exact wU1 i j
  · exact mW1 i j
  · exact wW1 i j
  · exact mv1 i
  · exact wv1 i

theorem inv_all : ∀ t ≤ T, Inv c T Ws t
  | 0, _ => inv_zero c T Ws
  | t + 1, h => inv_succ (Nat.lt_of_succ_le h) (inv_all t (Nat.le_of_succ_le h))

/-- **T executed batch Adam steps are the executed program.** After t ≤ T steps, for every sample b < B: the
    output on x_b is the event f_(t,b) = (1/n) Σ_l v_t,l act(h2_(t,b),l), the first and second layers are h1_(t,b)
    and h2_(t,b), the backprop signals at h2 and at act(h1) are δh2_(t,b) and δx1_(t,b); the first-layer weights
    are `hh t` and the readout weights v_t; every one read from the rows and events of the executed program. -/
theorem run_identity {t : ℕ} (ht : t ≤ T) :
    (∀ i (j : Fin d), (Sx t).U i j = hh c (Aa i) (Zz i) t j) ∧ (∀ i, (Sx t).v i = vv c (Aa i) (Zz i) t) ∧
    ∀ b < c.B,
      bOut c.act (Sx t).W (Sx t).U (Sx t).v (c.xs b)
        = (∑ l, vv c (Aa l) (Zz l) t * c.act (h2 c (Aa l) (Zz l) t b)) / n ∧
      (∀ i, bH1 (Sx t).U (c.xs b) i = h1 c (Aa i) (Zz i) t b) ∧
      (∀ i, bH2 c.act (Sx t).W (Sx t).U (c.xs b) i = h2 c (Aa i) (Zz i) t b) ∧
      (∀ i, bDelta2 c.act c.dact (c.dl b) (Sx t).W (Sx t).U (Sx t).v (c.xs b) i = dd c (Aa i) (Zz i) t b) ∧
      (∀ j, bDx1 c.act c.dact (c.dl b) (Sx t).W (Sx t).U (Sx t).v (c.xs b) j = d1 c (Aa j) (Zz j) t b) := by
  have hI := inv_all (c := c) (Ws := Ws) t ht
  exact ⟨hI.1, hI.2.1, fun b hb => ⟨inv_out ht hb hI, inv_h1 hI b, inv_h2 ht hb hI, inv_delta2 ht hb hI,
    inv_dx1 ht hb hI⟩⟩

end Run

end TensorEngine.Programs.AdamBatch
