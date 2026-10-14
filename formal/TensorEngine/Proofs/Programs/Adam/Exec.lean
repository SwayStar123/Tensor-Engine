/- The executed Adam run IS the executed program (exact, every width, every weight value).

   Starting from the program's arrays as weights (`init`: U = [g0, 0], W = W_0, v = g1, moments 0), after t ≤ T
   executed Adam steps (`run`, gradients `netGradU/W/V` = the derivatives of the loss): the first layer is h1_t,
   the readout weights are v_t, the hidden matrix acts as
     W_t x/√n = W_0 x/√n − η (1/n) Σ_j (Σ_(s<t) qW_ij(s)) x_j          (and its transpose),
   the Adam moments of every entry are the EMAs of its (scaled) gradient history, the second layer is h2_t, the
   output is the event f_t = (1/n) Σ_l v_t,l act(h2_t,l), the backprop signals are δh2_t and δx1_t, all read
   from the rows and events of the executed program `Xexec` (`run_identity`). The program's G-vars are the
   executed ops on these inputs (`aA_fI`, `aA_bI`). -/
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

lemma phiRow_fI (c : Cfg) (t : ℕ) (u z : ℕ → ℝ) : phiRow c (fI t) u z = x1 c u z t := by
  unfold phiRow fI
  rw [if_pos (by omega)]
  congr 1
  omega

lemma phiRow_bI (c : Cfg) (t : ℕ) (u z : ℕ → ℝ) : phiRow c (bI t) u z = dd c u z t := by
  unfold phiRow bI
  rw [if_neg (by omega), if_pos (by omega)]
  congr 1
  omega

lemma psiRow_oI (c : Cfg) (t : ℕ) (u z : ℕ → ℝ) : psiRow c (oI t) u z = vv c u z t * c.act (h2 c u z t) := by
  unfold psiRow oI
  rw [if_pos (by omega), show (3 + 3 * t - 2) / 3 = t by omega]

end Layout

/-! ### Adam's update: scaling and the EMA recursion -/

lemma adamUpd_scale' (β₁ β₂ ε : ℝ) (t : ℕ) {C : ℝ} (hC : 0 < C) (m w : ℝ) :
    Training.adamUpd β₁ β₂ (ε / C) t (m / C) (w / C ^ 2) = Training.adamUpd β₁ β₂ ε t m w := by
  unfold Training.adamUpd
  have h1 : w / C ^ 2 / (1 - β₂ ^ t) = (w / (1 - β₂ ^ t)) / C ^ 2 := by ring
  rw [h1, Real.sqrt_div' _ (sq_nonneg C), Real.sqrt_sq hC.le, ← add_div,
    show m / C / (1 - β₁ ^ t) = (m / (1 - β₁ ^ t)) / C by ring, div_div_div_cancel_right₀ hC.ne']

lemma ema_succ (β : ℝ) {t : ℕ} (g : Fin (t + 1) → ℝ) :
    ema β g = β * ema β (fun r : Fin t => g (Fin.castSucc r)) + (1 - β) * g (Fin.last t) := by
  unfold ema
  rw [Fin.sum_univ_castSucc, Finset.mul_sum]
  simp only [Fin.coe_castSucc, Fin.val_last, Nat.add_sub_cancel, Nat.sub_self, pow_zero, mul_one]
  congr 1
  refine Finset.sum_congr rfl fun r _ => ?_
  have hr := r.isLt
  rw [show t - (r : ℕ) = (t - 1 - (r : ℕ)) + 1 by omega, pow_succ]
  ring

/-! ### The executed program's columns -/

section Prog

variable (c : Cfg) (T : ℕ) {n : ℕ} (Ws : Idx (K T + 1) n → ℝ)

local notation "Aa" => aA c T Ws
local notation "Zz" => aZ c T Ws

/-- The input of instruction k ≤ K T, computed from the stage-k array, is phiRow read from the full rows and
    events. -/
lemma xin_Xexec {k : ℕ} (hk : k ≤ K T) (j : Fin n) :
    GenX.xin (Xexec c) (GenX.gvarsT (aMat T) aTr (Xexec c) n k Ws) k j = phiRow c k (Aa j) (Zz j) := by
  have hres := gvarsT_restrict (aMat T) aTr (Xexec c) Ws hk
  have hrow : ∀ i b, b < k → eg (GenX.gvarsT (aMat T) aTr (Xexec c) n k Ws i) b = Aa i b := by
    intro i b hb
    rw [← hres]
    simp only [eg, dif_pos hb, dif_pos (lt_of_lt_of_le hb hk)]
    rfl
  unfold GenX.xin
  rw [dif_pos le_rfl]
  show phiRow c k (eg _) (fun e => execZ c (fun i => eg _) e j) = _
  refine phiRow_congr k _ _ _ _ (fun b hb => ?_) (fun e he => ?_)
  · exact hrow j b hb
  · show execZ c (fun i => eg (GenX.gvarsT (aMat T) aTr (Xexec c) n k Ws i)) e j = execZ c Aa e j
    rw [execZ_congr _ _ e fun i b hb => hrow i b (by omega)]

lemma aA_col {k : ℕ} (hk : k < K T) (i : Fin n) :
    Aa i k = (if aTr k then Ops.linearT (1 / Real.sqrt n) (blk Ws (aMat T k)) (fun j => phiRow c k (Aa j) (Zz j))
      else Ops.linear (1 / Real.sqrt n) (blk Ws (aMat T k)) (fun j => phiRow c k (Aa j) (Zz j))) i := by
  show eg (GenX.gvarsT (aMat T) aTr (Xexec c) n (K T) Ws i) k = _
  simp only [eg, dif_pos hk]
  rw [gvarsT_col (aMat T) aTr (Xexec c) Ws hk i]
  have hx : GenX.xin (Xexec c) (GenX.gvarsT (aMat T) aTr (Xexec c) n k Ws) k = fun j => phiRow c k (Aa j) (Zz j) :=
    funext (xin_Xexec c T Ws hk.le)
  rw [hx]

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
    Zz i (3 * t) = (∑ j, (∑ s : Fin t, qW c Aa Zz i j s) * x1 c (Aa j) (Zz j) t) / n := by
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
    Zz j (3 * t + 2) = (∑ l, (∑ s : Fin t, qW c Aa Zz l j s) * dd c (Aa l) (Zz l) t) / n := by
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
        - c.η * ((∑ l, (∑ s : Fin t, qW c Aa Zz l j s) * y l) / n)) ∧
  (∀ i, (Sx t).mU i 0 = ema c.β₁ (fun r : Fin t => gUh c T Ws i r) / n ∧
    (Sx t).wU i 0 = ema c.β₂ (fun r : Fin t => gUh c T Ws i r * gUh c T Ws i r) / n ^ 2) ∧
  (∀ i j, (Sx t).mW i j = ema c.β₁ (fun r : Fin t => pWh c T Ws i j r) / (n * Real.sqrt n) ∧
    (Sx t).wW i j = ema c.β₂ (fun r : Fin t => pWh c T Ws i j r * pWh c T Ws i j r) / (n * Real.sqrt n) ^ 2) ∧
  (∀ i, (Sx t).mv i = ema c.β₁ (fun r : Fin t => gVh c T Ws i r) / n ∧
    (Sx t).wv i = ema c.β₂ (fun r : Fin t => gVh c T Ws i r * gVh c T Ws i r) / n ^ 2)

lemma inv_zero : Inv c T Ws 0 := by
  refine ⟨fun i => ?_, fun i => ?_, fun x i => ?_, fun y j => ?_, fun i => ?_, fun i j => ?_, fun i => ?_⟩
  · simp [run, init, h1_zero]
  · simp [run, init, vv]
  · simp [run, init]
  · simp [run, init]
  · simp [run, init, ema]
  · simp [run, init, ema]
  · simp [run, init, ema]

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
  rw [hI.2.2.2.1 _ j, ← aA_bI c T Ws ht j, d1, aZ_bwd c T Ws j t]

lemma sqrt_n_pos (i : Fin n) : 0 < Real.sqrt n := Real.sqrt_pos.2 (Nat.cast_pos.2 (Fin.pos i))
lemma n_pos (i : Fin n) : (0 : ℝ) < n := Nat.cast_pos.2 (Fin.pos i)

/-- One executed step preserves the invariant. -/
theorem inv_succ {t : ℕ} (ht : t < T) (hI : Inv c T Ws t) : Inv c T Ws (t + 1) := by
  obtain ⟨hU, hv, hF, hB, hmU, hmW, hmv⟩ := hI
  have hI : Inv c T Ws t := ⟨hU, hv, hF, hB, hmU, hmW, hmv⟩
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
  have hSU : ∀ i j, (Sx (t + 1)).U i j = (Sx t).U i j - c.η * Training.adamUpd c.β₁ c.β₂ (c.ε / n) (t + 1)
      (c.β₁ * (Sx t).mU i j + (1 - c.β₁) * netGradU c.act c.dact c.dl (Sx t).W (Sx t).U (Sx t).v x0 i j)
      (c.β₂ * (Sx t).wU i j + (1 - c.β₂) * (netGradU c.act c.dact c.dl (Sx t).W (Sx t).U (Sx t).v x0 i j
        * netGradU c.act c.dact c.dl (Sx t).W (Sx t).U (Sx t).v x0 i j)) := fun i j => rfl
  have hSv : ∀ i, (Sx (t + 1)).v i = (Sx t).v i - c.η * Training.adamUpd c.β₁ c.β₂ (c.ε / n) (t + 1)
      (c.β₁ * (Sx t).mv i + (1 - c.β₁) * netGradV c.act c.dl (Sx t).W (Sx t).U (Sx t).v x0 i)
      (c.β₂ * (Sx t).wv i + (1 - c.β₂) * (netGradV c.act c.dl (Sx t).W (Sx t).U (Sx t).v x0 i
        * netGradV c.act c.dl (Sx t).W (Sx t).U (Sx t).v x0 i)) := fun i => rfl
  have hSW : ∀ i j, (Sx (t + 1)).W i j = (Sx t).W i j - c.η / Real.sqrt n
      * Training.adamUpd c.β₁ c.β₂ (c.ε / (n * Real.sqrt n)) (t + 1)
      (c.β₁ * (Sx t).mW i j + (1 - c.β₁) * netGradW c.act c.dact c.dl (Sx t).W (Sx t).U (Sx t).v x0 i j)
      (c.β₂ * (Sx t).wW i j + (1 - c.β₂) * (netGradW c.act c.dact c.dl (Sx t).W (Sx t).U (Sx t).v x0 i j
        * netGradW c.act c.dact c.dl (Sx t).W (Sx t).U (Sx t).v x0 i j)) := fun i j => rfl
  -- the new moments
  have mU1 : ∀ i, c.β₁ * (Sx t).mU i 0 + (1 - c.β₁) * netGradU c.act c.dact c.dl (Sx t).W (Sx t).U (Sx t).v x0 i 0
      = ema c.β₁ (fun r : Fin (t + 1) => gUh c T Ws i r) / n := by
    intro i; rw [ema_succ, (hmU i).1, hgU i]; simp only [Fin.coe_castSucc, Fin.val_last]; ring
  have wU1 : ∀ i, c.β₂ * (Sx t).wU i 0 + (1 - c.β₂) * (netGradU c.act c.dact c.dl (Sx t).W (Sx t).U (Sx t).v x0 i 0
      * netGradU c.act c.dact c.dl (Sx t).W (Sx t).U (Sx t).v x0 i 0)
      = ema c.β₂ (fun r : Fin (t + 1) => gUh c T Ws i r * gUh c T Ws i r) / n ^ 2 := by
    intro i; rw [ema_succ, (hmU i).2, hgU i]; simp only [Fin.coe_castSucc, Fin.val_last]; ring
  have mv1 : ∀ i, c.β₁ * (Sx t).mv i + (1 - c.β₁) * netGradV c.act c.dl (Sx t).W (Sx t).U (Sx t).v x0 i
      = ema c.β₁ (fun r : Fin (t + 1) => gVh c T Ws i r) / n := by
    intro i; rw [ema_succ, (hmv i).1, hgV i]; simp only [Fin.coe_castSucc, Fin.val_last]; ring
  have wv1 : ∀ i, c.β₂ * (Sx t).wv i + (1 - c.β₂) * (netGradV c.act c.dl (Sx t).W (Sx t).U (Sx t).v x0 i
      * netGradV c.act c.dl (Sx t).W (Sx t).U (Sx t).v x0 i)
      = ema c.β₂ (fun r : Fin (t + 1) => gVh c T Ws i r * gVh c T Ws i r) / n ^ 2 := by
    intro i; rw [ema_succ, (hmv i).2, hgV i]; simp only [Fin.coe_castSucc, Fin.val_last]; ring
  have mW1 : ∀ i j, c.β₁ * (Sx t).mW i j
      + (1 - c.β₁) * netGradW c.act c.dact c.dl (Sx t).W (Sx t).U (Sx t).v x0 i j
      = ema c.β₁ (fun r : Fin (t + 1) => pWh c T Ws i j r) / (n * Real.sqrt n) := by
    intro i j; rw [ema_succ, (hmW i j).1, hgW i j]; simp only [Fin.coe_castSucc, Fin.val_last]; ring
  have wW1 : ∀ i j, c.β₂ * (Sx t).wW i j
      + (1 - c.β₂) * (netGradW c.act c.dact c.dl (Sx t).W (Sx t).U (Sx t).v x0 i j
        * netGradW c.act c.dact c.dl (Sx t).W (Sx t).U (Sx t).v x0 i j)
      = ema c.β₂ (fun r : Fin (t + 1) => pWh c T Ws i j r * pWh c T Ws i j r) / (n * Real.sqrt n) ^ 2 := by
    intro i j; rw [ema_succ, (hmW i j).2, hgW i j]; simp only [Fin.coe_castSucc, Fin.val_last]; ring
  -- the W update entry is qW
  have hWq : ∀ i j, (Sx (t + 1)).W i j = (Sx t).W i j - c.η / Real.sqrt n * qW c Aa Zz i j t := by
    intro i j
    have hp : 0 < (n : ℝ) * Real.sqrt n := mul_pos (n_pos i) (sqrt_n_pos i)
    rw [hSW, mW1, wW1, adamUpd_scale' _ _ _ _ hp]
    rfl
  refine ⟨fun i => ?_, fun i => ?_, fun x i => ?_, fun y j => ?_, fun i => ⟨?_, ?_⟩, fun i j => ⟨?_, ?_⟩,
    fun i => ⟨?_, ?_⟩⟩
  · rw [hSU, mU1, wU1, adamUpd_scale' _ _ _ _ (n_pos i), hU i, h1_succ]
    rfl
  · rw [hSv, mv1, wv1, adamUpd_scale' _ _ _ _ (n_pos i), hv i]
    unfold vv
    rw [Fin.sum_univ_castSucc]
    simp only [Fin.coe_castSucc, Fin.val_last]
    unfold adS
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
  · exact mU1 i
  · exact wU1 i
  · exact mW1 i j
  · exact wW1 i j
  · exact mv1 i
  · exact wv1 i

theorem inv_all : ∀ t ≤ T, Inv c T Ws t
  | 0, _ => inv_zero c T Ws
  | t + 1, h => inv_succ (Nat.lt_of_succ_le h) (inv_all t (Nat.le_of_succ_le h))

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
